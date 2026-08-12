#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>

#include <kamping/collectives/allgather.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <kassert/kassert.hpp>

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/measurements.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/sorting/sorting.hpp"

namespace kamsta {

namespace internal {

/// @brief The source vertices bounding a rank's edges, both undefined if it holds no edge.
struct SrcRange {
    VId  v_min = VID_UNDEFINED;
    VId  v_max = VID_UNDEFINED;
    bool is_empty() const {
        return !is_defined(v_min);
    }
};

/// @brief The first rank holding an edge with source `src_ranges[rank].v_min`.
inline auto first_rank_with_min_src(std::span<SrcRange const> src_ranges, PEID rank) -> PEID {
    VId const v_min = src_ranges[static_cast<std::size_t>(rank)].v_min;
    PEID      owner = rank;
    for (PEID r = rank - 1; r >= 0; --r) {
        auto const& range = src_ranges[static_cast<std::size_t>(r)];
        if (range.is_empty()) {
            continue;
        }
        if (range.v_max != v_min) {
            break;
        }
        owner = r;
    }
    return owner;
}

} // namespace internal

/// @brief Sends the edges of every split vertex to the first rank storing one of them.
template <typename EdgeType>
auto unsplit_neighborhoods(
    default_init_vector<EdgeType>&& edges, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config
) -> default_init_vector<EdgeType> {
    using kamping::measurements::counter;
    using kamping::measurements::timer;
    auto const& comm = ctx.comm();
    KASSERT(
        is_sorted(std::span<EdgeType const>{edges}, comm, SrcOrder<EdgeType>{}),
        "unsplit_neighborhoods requires globally sorted edges."
    );

    timer().synchronize_and_start("unsplit_neighborhoods");
    internal::SrcRange local;
    if (!edges.empty()) {
        local = internal::SrcRange{edges.front().get_src(), edges.back().get_src()};
    }
    auto const src_ranges = comm.allgather(kamping::send_buf(local));

    PEID const rank  = comm.rank_signed();
    PEID const owner = local.is_empty() ? rank : internal::first_rank_with_min_src(src_ranges, rank);
    // the edges of v_min, which the owner is missing
    std::size_t num_send = 0u;
    if (owner != rank) {
        auto const block_end =
            std::upper_bound(edges.begin(), edges.end(), local.v_min, [](VId v, EdgeType const& edge) {
                return v < edge.get_src();
            });
        num_send = static_cast<std::size_t>(std::distance(edges.begin(), block_end));
    }
    KASSERT(num_send <= static_cast<std::size_t>(std::numeric_limits<int>::max()), kamping::assert::light);

    default_init_vector<int> send_counts(comm.size(), 0);
    send_counts[static_cast<std::size_t>(owner)] = static_cast<int>(num_send);
    default_init_vector<int> send_displs(comm.size());
    std::exclusive_scan(send_counts.begin(), send_counts.end(), send_displs.begin(), 0);

    auto recv = dispatch_alltoallv_with_layout(
        alltoall_config,
        ctx,
        edges,
        std::span<int const>{send_counts},
        std::span<int const>{send_displs}
    );
    counter().add("edges_moved_to_min_pe", static_cast<std::int64_t>(num_send), measurements::min_max_sum_agg_ops());

    // the received edges all share this rank's largest source vertex and arrive ordered by their
    // sender, i.e. appending them keeps the array sorted
    edges.erase(edges.begin(), edges.begin() + static_cast<std::ptrdiff_t>(num_send));
    edges.insert(edges.end(), recv.data.begin(), recv.data.end());
    timer().stop_and_append();
    return std::move(edges);
}

/// @brief Redistributes \p edges by sorting them globally with \p comp and, if
/// \ref AlgoParameters::unsplit_neighborhoods is set, moving each vertex's edges onto a single rank
/// afterwards.
template <typename EdgeType, typename Comp>
auto redistribute_edges(
    AlgoParameters const& algo_params, default_init_vector<EdgeType>&& edges, Comp&& comp, mpi::CommCtxView ctx
) -> default_init_vector<EdgeType> {
    auto sorted_edges = sorting::sort_dispatch(
        std::move(edges),
        ctx,
        std::forward<Comp>(comp),
        algo_params.enable_multilevel_sorting,
        algo_params.twolevel_sorting_threshold,
        algo_params.alltoall_config,
        algo_params.memory_log_level
    );
    if (!algo_params.unsplit_neighborhoods) {
        return sorted_edges;
    }
    return unsplit_neighborhoods(std::move(sorted_edges), ctx, algo_params.alltoall_config);
}

} // namespace kamsta
