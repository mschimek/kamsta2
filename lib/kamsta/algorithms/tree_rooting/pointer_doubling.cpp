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

using idx_t = std::uint64_t;
template <typename Communicator>
class DoublingStrategy {
public:
    DoublingStrategy(TreeRootingConfig config, Communicator const& comm) : config_{config}, comm_{&comm} {}
    virtual auto
    execute_doubling_step(std::span<idx_t> root_array, std::span<idx_t> local_request_array, Distribution const& dist)
        -> std::span<idx_t>     = 0;
    virtual ~DoublingStrategy() = default;

protected:
    TreeRootingConfig   config_;
    Communicator const* comm_;
};

auto make_aggregated_requests(std::span<idx_t> root_array, std::span<idx_t> local_request_array) {
    parlay::hashtable<parlay::hash_numeric<idx_t>> request_buffer(root_array.size(), parlay::hash_numeric<idx_t>{});
    parallel_for(0, local_request_array.size(), [&](std::size_t idx) {
        auto succ = root_array[local_request_array[idx]];
        // KASSERT(!bits::has_root_flag(succ), "Do not continue on already finised elements.");
        request_buffer.insert(succ);
    });
    return request_buffer;
}
auto update_via_lookup(
    std::ranges::forward_range auto const& recv_replies,
    std::span<idx_t>                       root_array,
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
        auto cur_succ = root_array[local_elem_idx];
        auto it       = lookup_table.find(cur_succ);
        // KASSERT(it != lookup_table.end());
        auto const& succ           = (*it).second;
        root_array[local_elem_idx] = succ;
    });
    auto is_unfinished_elem = parlay::delayed_tabulate(local_request_array.size(), [&](std::size_t i) noexcept {
        return !bits::has_root_flag(root_array[local_request_array[i]]);
    });
    auto unfinished_elems   = parlay::pack(local_request_array, is_unfinished_elem);
    parallel_for(0, unfinished_elems.size(), [&](std::size_t idx) {
        local_request_array[idx] = unfinished_elems[idx];
    });
    return unfinished_elems.size();
}

template <typename Communicator>
class DoublingWithAggregation : public DoublingStrategy<Communicator> {
public:
    using DoublingStrategy<Communicator>::DoublingStrategy;
    DoublingWithAggregation(TreeRootingConfig config, Communicator const& comm)
        : DoublingStrategy<Communicator>(config, comm) {}

    auto
    execute_doubling_step(std::span<idx_t> root_array, std::span<idx_t> local_request_array, Distribution const& dist)
        -> std::span<idx_t> final {
        struct Reply {
            idx_t req_succ;
            idx_t succ;
        };

        auto request_map    = make_aggregated_requests(root_array, local_request_array);
        auto request_buffer = request_map.entries();

        auto get_target_rank = [&](idx_t const& request) {
            return dist.get_owner_signed(request);
        };

        auto make_reply = [&](idx_t const& request) {
            auto local_idx = dist.get_local_idx(request, this->comm_->rank());
            return Reply{.req_succ = request, .succ = root_array[local_idx]};
        };

        default_init_vector<Reply> replies;
        auto&                      comm = *(this->comm_);
        replies =
            kamsta::mpi::request_reply<Reply>(request_buffer, get_target_rank, make_reply, comm.thread_size(), comm);

        std::size_t const num_remaining_elems = update_via_lookup(replies, root_array, local_request_array);
        return local_request_array.first(num_remaining_elems);
    }

private:
};

template <typename Communicator>
auto select_doubling_strategy(TreeRootingConfig const& config, Communicator const& comm)
    -> std::unique_ptr<DoublingStrategy<Communicator>> {
    if (config.use_aggregation) {
        return std::make_unique<DoublingWithAggregation<Communicator>>(config, comm);
    }
    return nullptr;
}

auto initialize(std::span<VId> local_parent_array, Distribution const& dist, std::size_t rank) {
    parallel_for(0ULL, local_parent_array.size(), [&](std::size_t idx) {
        if (local_parent_array[idx] == dist.get_global_idx(idx, rank)) {
            local_parent_array[idx] = bits::set_root_flag(local_parent_array[idx]);
        }
    });
    auto is_not_root = parlay::delayed_tabulate(local_parent_array.size(), [&](std::size_t i) noexcept {
        return !bits::has_root_flag(local_parent_array[i]);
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

} // namespace

void pointer_jumping(TreeRootingConfig const& config, std::span<VId> parent_array, mpi::MultithreadComm const& comm) {
    Distribution   dist(parent_array.size(), comm);
    auto           doubling_strategy       = select_doubling_strategy(config, comm);
    auto           active_vertices_storage = initialize(parent_array, dist, comm.rank());
    std::span<VId> active_vertices(active_vertices_storage.data(), active_vertices_storage.size());
    // auto active_values =	std::views::transform(active_vertices, [&](auto active_idx) noexcept {  return
    // parent_array[active_idx]; }) | std::ranges::to<std::vector>(); spdlog::get("gather")->info("new pointer doubling
    // {}\n active values {}", parent_array, active_values);

    while (!is_finished(active_vertices.size(), comm)) {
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
        parent_array[idx] = bits::clear_root_flag(parent_array[idx]);
    });
}

} // namespace kamsta::tree_rooting
