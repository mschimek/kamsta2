#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/tree_rooting/bits.hpp"
#include "kamsta/algorithms/tree_rooting/distribution.hpp"
#include "kamsta/algorithms/tree_rooting/tree_rooting.hpp"
#include "kamsta/parlay/warnings_guard/hash_table.hpp"
#include "kamsta/utils/hash_table_dispatcher.hpp"
#include "kamsta/utils/measurements.hpp"
#include "kamsta/utils/mpi/request_reply_patterns.hpp"

namespace kamsta::tree_rooting {

namespace {

using idx_t = VId;
namespace rank64 {

constexpr std::uint64_t RANK_MASK = 0x7FFFFULL;       // 19 bits
constexpr std::uint64_t LOW_MASK  = (1ULL << 44) - 1; // bits 0..43
constexpr std::uint64_t TOP_MASK  = 1ULL << 63;       // preserve MSB
constexpr int           SHIFT     = 44;

[[nodiscard]]
constexpr auto store_rank(std::uint64_t base, std::uint32_t rank) -> std::uint64_t {
    KASSERT(rank < (1U << 19));

    return (base & (TOP_MASK | LOW_MASK)) | ((static_cast<std::uint64_t>(rank) & RANK_MASK) << SHIFT);
}
[[nodiscard]]
constexpr auto clear_rank(std::uint64_t base) -> std::uint64_t {
    return base & (TOP_MASK | LOW_MASK);
}

[[nodiscard]]
constexpr auto get_rank(std::uint64_t base) -> std::uint32_t {
    return static_cast<std::uint32_t>((base >> SHIFT) & RANK_MASK);
}
} // namespace rank64

template <typename Dist>
class DoublingStrategy {
public:
    DoublingStrategy(TreeRootingConfig config, AlltoallConfig alltoall_config, mpi::CommCtxView ctx)
        : config_{config},
          alltoall_config_{alltoall_config},
          ctx_{ctx} {}
    virtual auto
    execute_doubling_step(std::span<parent_rank_t> root_array, std::span<idx_t> local_request_array, Dist const& dist)
        -> std::span<idx_t>     = 0;
    virtual ~DoublingStrategy() = default;

protected:
    TreeRootingConfig config_;
    AlltoallConfig    alltoall_config_;
    mpi::CommCtxView  ctx_;
};

auto make_aggregated_requests(std::span<parent_rank_t> root_array, std::span<idx_t> local_request_array) {
    parlay::hashtable<parlay::hash_numeric<idx_t>> request_buffer(root_array.size(), parlay::hash_numeric<idx_t>{});
    parallel_for(0, local_request_array.size(), [&](std::size_t idx) {
        auto [parent, parent_rank] = root_array[local_request_array[idx]];
        KASSERT(!bits::has_root_flag(parent), "Do not continue on already finised elements.");
        parent = rank64::store_rank(parent, parent_rank);
        request_buffer.insert(parent);
    });
    return request_buffer;
}

auto make_requests(std::span<parent_rank_t> root_array, std::span<idx_t> local_request_array) {
    default_init_vector<idx_t> request_buffer(local_request_array.size());
    parallel_for(0, local_request_array.size(), [&](std::size_t idx) {
        auto [parent, parent_rank] = root_array[local_request_array[idx]];
        KASSERT(!bits::has_root_flag(parent), "Do not continue on already finised elements.");
        parent              = rank64::store_rank(parent, parent_rank);
        request_buffer[idx] = parent;
    });
    return request_buffer;
}
auto update_via_lookup(
    std::ranges::forward_range auto const& recv_replies,
    std::span<parent_rank_t>               root_array,
    std::span<idx_t>                       local_request_array
) -> std::size_t {
    double                                             load_threshold_factor = 1.1;
    HashTableWrapper<HashBackend::Growt, idx_t, idx_t> lookup_table(
        static_cast<std::size_t>(static_cast<double>(recv_replies.size()) * load_threshold_factor)
    );
    parallel_for(0, recv_replies.size(), [&](std::size_t idx) {
        auto const& [req_succ, succ] = recv_replies[idx];
        lookup_table.insert(req_succ, succ);
    });
    parallel_for(0, local_request_array.size(), [&](std::size_t idx) {
        auto& local_elem_idx = local_request_array[idx];
        // local index
        auto cur_succ = root_array[local_elem_idx].parent;
        auto it       = lookup_table.find(cur_succ);
        // KASSERT(it != lookup_table.end());
        auto const& succ                       = (*it).second;
        auto        succ_rank                  = rank64::get_rank(succ);
        auto        succ_value                 = rank64::clear_rank(succ);
        root_array[local_elem_idx].parent      = succ_value;
        root_array[local_elem_idx].parent_rank = succ_rank;
    });
    auto is_unfinished_elem = parlay::delayed_tabulate(local_request_array.size(), [&](std::size_t i) noexcept {
        return !bits::has_root_flag(root_array[local_request_array[i]].parent);
    });
    auto unfinished_elems   = parlay::pack(local_request_array, is_unfinished_elem);
    parallel_for(0, unfinished_elems.size(), [&](std::size_t idx) {
        local_request_array[idx] = unfinished_elems[idx];
    });
    return unfinished_elems.size();
}

auto update_via_read_offsets(
    std::ranges::forward_range auto const& recv_replies,
    std::span<parent_rank_t>               root_array,
    std::span<idx_t>                       local_request_array,
    std::vector<int> const&                write_offsets,
    std::size_t                            num_threads
) -> std::size_t {
    auto const comm_size = write_offsets.size();
    auto       tasks     = kamsta::mpi::create_tasks(local_request_array.size(), num_threads, comm_size);

    // Phase 1: parallel counting: each chunk counts how many elements target each rank
    parallel_for(0, tasks.size(), [&](std::size_t t) {
        auto& task = tasks[t];
        for (std::size_t j = task.idx_begin_; j < task.idx_end_; ++j) {
            auto target =
                root_array[local_request_array[j]].parent_rank; // dist.get_owner(root_array[local_request_array[j]]);
            ++task.send_counts_[target];
        }
    });

    // Phase 2: sequential prefix sum: turns per-chunk counts into per-chunk offsets
    kamsta::mpi::compute_send_counts_displs(tasks, comm_size);

    // Phase 3: parallel write-back:  each chunk consumes replies from its computed offsets
    parallel_for(0, tasks.size(), [&](std::size_t t) {
        auto& task = tasks[t];
        for (std::size_t j = task.idx_begin_; j < task.idx_end_; ++j) {
            auto local_idx = local_request_array[j];
            auto target    = root_array[local_idx].parent_rank; // dist.get_owner(root_array[local_idx]);
            auto pos       = static_cast<std::size_t>(write_offsets[target]) + task.send_counts_[target];
            ++task.send_counts_[target];
            auto succ = recv_replies[pos];

            auto succ_rank                    = rank64::get_rank(succ);
            auto succ_value                   = rank64::clear_rank(succ);
            root_array[local_idx].parent      = succ_value;
            root_array[local_idx].parent_rank = succ_rank;
        }
    });

    // Phase 4: parallel stream compaction
    auto is_unfinished = parlay::delayed_tabulate(local_request_array.size(), [&](std::size_t i) noexcept {
        return !bits::has_root_flag(root_array[local_request_array[i]].parent);
    });
    auto unfinished    = parlay::pack(local_request_array, is_unfinished);
    parallel_for(0, unfinished.size(), [&](std::size_t idx) { local_request_array[idx] = unfinished[idx]; });
    return unfinished.size();
}

template <typename Dist>
class DoublingWithAggregation : public DoublingStrategy<Dist> {
public:
    using DoublingStrategy<Dist>::DoublingStrategy;
    DoublingWithAggregation(TreeRootingConfig config, AlltoallConfig alltoall_config, mpi::CommCtxView ctx)
        : DoublingStrategy<Dist>(config, alltoall_config, ctx) {}

    auto
    execute_doubling_step(std::span<parent_rank_t> root_array, std::span<idx_t> local_request_array, Dist const& dist)
        -> std::span<idx_t> final {
        struct Reply {
            idx_t req_succ;
            idx_t succ;
        };

        kamping::measurements::timer().synchronize_and_start("make-aggregated-requests");
        auto request_map = make_aggregated_requests(root_array, local_request_array);
        kamping::measurements::timer().stop_and_append();
        auto request_buffer = request_map.entries();
        kamping::measurements::counter().append(
            "parent-array-pointer-jumping-actual-requests",
            static_cast<std::int64_t>(request_buffer.size()),
            kamsta::measurements::min_max_sum_agg_ops()
        );

        auto get_target_rank = [](idx_t const& request) {
            return static_cast<PEID>(rank64::get_rank(request));
        };

        auto make_reply = [&](idx_t const& request) {
            auto local_idx             = dist.get_local_id(rank64::clear_rank(request));
            auto [parent, parent_rank] = root_array[local_idx];
            return Reply{.req_succ = rank64::clear_rank(request), .succ = rank64::store_rank(parent, parent_rank)};
        };

        auto const ctx    = this->ctx_;
        auto [replies, _] = kamsta::mpi::request_reply<Reply>(
            request_buffer,
            get_target_rank,
            make_reply,
            ctx.num_threads(),
            ctx,
            this->alltoall_config_
        );

        kamping::measurements::timer().start("update-via-lookup");
        std::size_t const num_remaining_elems = update_via_lookup(replies, root_array, local_request_array);
        kamping::measurements::timer().stop_and_append();
        return local_request_array.first(num_remaining_elems);
    }
};

template <typename Dist>
class DoublingWithoutAggregation : public DoublingStrategy<Dist> {
public:
    using DoublingStrategy<Dist>::DoublingStrategy;
    DoublingWithoutAggregation(TreeRootingConfig config, AlltoallConfig alltoall_config, mpi::CommCtxView ctx)
        : DoublingStrategy<Dist>(config, alltoall_config, ctx) {}

    auto
    execute_doubling_step(std::span<parent_rank_t> root_array, std::span<idx_t> local_request_array, Dist const& dist)
        -> std::span<idx_t> final {
        auto request_buffer = make_requests(root_array, local_request_array);

        auto get_target_rank = [](idx_t const& request) {
            return static_cast<PEID>(rank64::get_rank(request));
        };

        auto make_reply = [&](idx_t const& request) {
            auto local_idx             = dist.get_local_id(rank64::clear_rank(request));
            auto [parent, parent_rank] = root_array[local_idx];
            return rank64::store_rank(parent, parent_rank);
        };

        auto const ctx                = this->ctx_;
        auto [replies, write_offsets] = kamsta::mpi::request_reply<idx_t>(
            request_buffer,
            get_target_rank,
            make_reply,
            ctx.num_threads(),
            ctx,
            this->alltoall_config_
        );

        std::size_t const num_remaining_elems =
            update_via_read_offsets(replies, root_array, local_request_array, write_offsets, ctx.num_threads());
        return local_request_array.first(num_remaining_elems);
    }
};

template <typename Dist>
auto select_doubling_strategy(
    TreeRootingConfig const& config, AlltoallConfig const& alltoall_config, mpi::CommCtxView ctx
) -> std::unique_ptr<DoublingStrategy<Dist>> {
    if (config.use_aggregation) {
        return std::make_unique<DoublingWithAggregation<Dist>>(config, alltoall_config, ctx);
    }
    return std::make_unique<DoublingWithoutAggregation<Dist>>(config, alltoall_config, ctx);
}

template <typename Dist>
auto initialize(std::span<parent_rank_t> local_parent_array, Dist const& dist, std::size_t rank) {
    parallel_for(0ULL, local_parent_array.size(), [&](std::size_t idx) {
        if (local_parent_array[idx].parent == dist.get_global_id(idx, rank)) {
            local_parent_array[idx].parent = bits::set_root_flag(local_parent_array[idx].parent);
        }
    });
    auto is_not_root = parlay::delayed_tabulate(local_parent_array.size(), [&](std::size_t i) noexcept {
        return !bits::has_root_flag(local_parent_array[i].parent);
    });
    return parlay::pack_index(is_not_root);
}

auto initialize(std::span<parent_rank_t> local_parent_array, std::span<std::uint8_t const> is_finished) {
    KASSERT(local_parent_array.size() == is_finished.size());
    parallel_for(0ULL, local_parent_array.size(), [&](std::size_t idx) {
        if (static_cast<bool>(is_finished[idx])) {
            local_parent_array[idx].parent = bits::set_root_flag(local_parent_array[idx].parent);
        }
    });
    auto is_not_root = parlay::delayed_tabulate(is_finished.size(), [&](std::size_t idx) noexcept {
        return !static_cast<bool>(is_finished[idx]);
    });
    return parlay::pack_index(is_not_root);
}

template <typename Communicator>
auto is_finished(std::size_t unfinished_elems, Communicator const& comm) -> bool {
    namespace kmp = kamping::params;
    size_t const global_unfinished_elems =
        comm.allreduce_single(kmp::send_buf(unfinished_elems), kmp::op(std::plus<>{}));
    return global_unfinished_elems == 0U;
}

template <typename Dist>
void pointer_doubling_impl(
    TreeRootingConfig const& config,
    AlltoallConfig const&    alltoall_config,
    std::span<parent_rank_t> parent_array,
    std::span<VId>           active_vertices,
    Dist const&              dist,
    mpi::CommCtxView         ctx
) {
    auto doubling_strategy = select_doubling_strategy<Dist>(config, alltoall_config, ctx);
    while (!is_finished(active_vertices.size(), ctx.comm())) {
        kamping::measurements::counter().append(
            "parent-array-pointer-jumping-requests",
            static_cast<std::int64_t>(active_vertices.size()),
            kamsta::measurements::min_max_sum_agg_ops()
        );
        kamping::measurements::timer().synchronize_and_start("pointer_doubling_step");
        active_vertices = doubling_strategy->execute_doubling_step(parent_array, active_vertices, dist);
        kamping::measurements::timer().stop_and_append();
    }
    parallel_for(0, parent_array.size(), [&](std::size_t idx) {
        parent_array[idx].parent = bits::clear_root_flag(parent_array[idx].parent);
    });
}

} // namespace

void pointer_jumping(
    TreeRootingConfig const&      config,
    AlltoallConfig const&         alltoall_config,
    std::span<parent_rank_t>      parent_array,
    std::span<std::uint8_t const> is_entry_finished,
    mpi::CommCtxView              ctx
) {
    Distribution   dist(parent_array.size(), ctx.comm());
    auto           active_vertices_storage = initialize(parent_array, is_entry_finished);
    std::span<VId> active_vertices(active_vertices_storage.data(), active_vertices_storage.size());
    pointer_doubling_impl(config, alltoall_config, parent_array, active_vertices, dist, ctx);
}

void pointer_jumping(
    TreeRootingConfig const&                   config,
    AlltoallConfig const&                      alltoall_config,
    std::span<parent_rank_t>                   parent_array,
    std::span<std::uint8_t const>              is_entry_finished,
    kamsta::CompactedLocalVertexStorage const& locator,
    mpi::CommCtxView                           ctx
) {
    auto           active_vertices_storage = initialize(parent_array, is_entry_finished);
    std::span<VId> active_vertices(active_vertices_storage.data(), active_vertices_storage.size());
    pointer_doubling_impl(config, alltoall_config, parent_array, active_vertices, locator, ctx);
}

void pointer_jumping(
    TreeRootingConfig const&            config,
    AlltoallConfig const&               alltoall_config,
    std::span<parent_rank_t>            parent_array,
    std::span<std::uint8_t const>       is_entry_finished,
    kamsta::TrivialVertexStorage const& locator,
    mpi::CommCtxView                    ctx
) {
    auto           active_vertices_storage = initialize(parent_array, is_entry_finished);
    std::span<VId> active_vertices(active_vertices_storage.data(), active_vertices_storage.size());
    pointer_doubling_impl(config, alltoall_config, parent_array, active_vertices, locator, ctx);
}

void pointer_jumping(
    TreeRootingConfig const& config,
    AlltoallConfig const&    alltoall_config,
    std::span<VId>           parent_array,
    mpi::CommCtxView         ctx
) {
    default_init_vector<parent_rank_t> augmented_parent_array(parent_array.size());
    Distribution                       dist(parent_array.size(), ctx.comm());
    parallel_for(0, parent_array.size(), [&](std::size_t idx) {
        augmented_parent_array[idx].parent      = parent_array[idx];
        augmented_parent_array[idx].parent_rank = static_cast<std::uint32_t>(dist.get_owner(parent_array[idx]));
    });
    pointer_jumping(config, alltoall_config, augmented_parent_array, ctx);
    parallel_for(0, parent_array.size(), [&](std::size_t idx) {
        parent_array[idx] = augmented_parent_array[idx].parent;
    });
}

void pointer_jumping(
    TreeRootingConfig const& config,
    AlltoallConfig const&    alltoall_config,
    std::span<parent_rank_t> parent_array,
    mpi::CommCtxView         ctx
) {
    Distribution   dist(parent_array.size(), ctx.comm());
    auto           active_vertices_storage = initialize(parent_array, dist, ctx.comm().rank());
    std::span<VId> active_vertices(active_vertices_storage.data(), active_vertices_storage.size());
    pointer_doubling_impl(config, alltoall_config, parent_array, active_vertices, dist, ctx);
}

} // namespace kamsta::tree_rooting
