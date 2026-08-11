#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include <ips4o/ips4o.hpp>
#include <kamping/collectives/allgather.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <kamping/p2p/isend.hpp>
#include <kamping/p2p/probe.hpp>
#include <kamping/p2p/recv.hpp>
#include <kassert/kassert.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mst_edges.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta::merging {

inline constexpr int kEdgeTag = 1911;

/// @brief What a rank does in a round whose active ranks are the multiples of \p stride.
///
/// The active ranks of round `r` are those with `rank % group_size^r == 0`, and a group is
/// `group_size` *consecutive* active ranks led by its smallest member. That keeps the union of a
/// group's edge arrays a contiguous chunk of the globally src-sorted array, which is what the local
/// reductions rely on.
struct GroupRole {
    bool             is_active = false;
    bool             is_leader = false;
    int              leader    = 0;
    /// The other group members, ascending. Only non-empty for a leader; clipped at the rank count.
    std::vector<int> members;
};

inline GroupRole
group_role(std::size_t stride, std::size_t group_size, std::size_t rank, std::size_t size) {
    KASSERT(group_size >= 2u, "a group of one rank would never fold anything");
    GroupRole role;
    if (rank % stride != 0u) {
        return role; // folded into a leader in an earlier round
    }
    role.is_active               = true;
    std::size_t const group_span = stride * group_size;
    std::size_t const leader     = rank - (rank % group_span);
    role.leader                  = static_cast<int>(leader);
    role.is_leader               = leader == rank;
    if (role.is_leader) {
        for (std::size_t member = rank + stride; member < std::min(rank + group_span, size); member += stride) {
            role.members.push_back(static_cast<int>(member));
        }
    }
    return role;
}

/// @brief Whether the global edge array is sorted by `src`, i.e. whether a vertex strictly inside a
/// rank's vertex range has all of its edges on that rank. Collective, so only ever evaluated inside
/// a `KASSERT` of a communicating assertion level.
template <typename EdgeType>
bool is_globally_sorted_by_src(std::span<EdgeType const> edges, mpi::CommCtxView ctx) {
    if (!parlay::is_sorted(edges, SrcOrder<EdgeType>{})) {
        return false;
    }
    std::array<VId, 2> const local_bounds =
        edges.empty() ? std::array<VId, 2>{VID_UNDEFINED, VID_UNDEFINED}
                      : std::array<VId, 2>{edges.front().get_src(), edges.back().get_src()};
    auto const bounds       = ctx.comm().allgather(kamping::send_buf(local_bounds));
    VId        previous_max = 0;
    bool       seen         = false;
    for (std::size_t i = 0; i < bounds.size(); i += 2u) {
        if (bounds[i] == VID_UNDEFINED) {
            continue;
        }
        // adjacent ranks may share the vertex they are split over, hence no strict increase
        if (seen && bounds[i] < previous_max) {
            return false;
        }
        previous_max = bounds[i + 1u];
        seen         = true;
    }
    return true;
}

/// @brief The reduction applied at the beginning of a round. \p edges may be empty - an inactive
/// rank runs the round body too, so that the collectives inside the reduction and the timer
/// hierarchy stay uniform over the communicator.
template <typename EdgeType>
default_init_vector<EdgeType> local_reduce(
    AlgoParameters const&           algo_params,
    default_init_vector<EdgeType>&& edges,
    MstEdges&                       mst_edges,
    mpi::CommCtxView                ctx
) {
    switch (algo_params.repeated_merging.reduction) {
        case MergingReduction::none:
            break;
        case MergingReduction::filter_only:
            // keeps the mst edges it finds in the array, so nothing is reported here
            edges = discard_local_non_mst_edges(EdgeView<EdgeType>{std::span<EdgeType const>{edges}, true});
            break;
        case MergingReduction::contraction: {
            EdgeView<EdgeType> const view{std::span<EdgeType const>{edges}, true};
            // called directly rather than through `preprocessing_inplace`: its edge-ratio heuristic
            // is a per-run decision and meaningless on the empty input of an inactive rank
            auto [remaining_edges, local_mst_edges] =
                local_vertex_contraction(std::span{edges}, view.vertex_range(), algo_params, ctx);
            for (auto const& edge: local_mst_edges) {
                mst_edges.add(edge);
            }
            edges.resize(remaining_edges.size());
            break;
        }
    }
    return std::move(edges);
}

/// @brief Folds the group's edges into its leader. The only communication of a round, and pure
/// point-to-point: with a handful of ranks per group a communicator would cost more than it saves.
///
/// Receiving in ascending rank order concatenates the members' arrays in src order, so the sort
/// following this is a merge of `group_size` runs.
template <typename EdgeType>
default_init_vector<EdgeType>
merge_into_leader(GroupRole const& role, default_init_vector<EdgeType>&& edges, mpi::CommCtxView ctx) {
    // no `using namespace kamping` here: it makes the `kassert` KASSERT expands to ambiguous with
    // the copy of KAssert kamping vendors
    auto const& comm = ctx.comm();
    if (!role.is_active) {
        return std::move(edges);
    }
    if (!role.is_leader) {
        KASSERT(
            edges.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "an MPI message holds at most INT_MAX elements"
        );
        comm.isend(
                kamping::send_buf(std::span<EdgeType const>{edges}),
                kamping::destination(role.leader),
                kamping::tag(kEdgeTag)
        )
            .wait();
        dump(std::move(edges));
        return default_init_vector<EdgeType>{};
    }
    // probing first lets the merged array be grown once instead of once per member
    std::vector<std::size_t> counts(role.members.size());
    for (std::size_t i = 0; i < role.members.size(); ++i) {
        auto const status =
            comm.probe(kamping::source(role.members[i]), kamping::tag(kEdgeTag), kamping::status_out())
                .extract_status();
        counts[i] = status.template count<EdgeType>();
    }
    std::size_t offset = edges.size();
    edges.resize(offset + std::reduce(counts.begin(), counts.end(), std::size_t{0}));
    for (std::size_t i = 0; i < role.members.size(); ++i) {
        comm.recv(
            kamping::recv_buf(std::span{edges}.subspan(offset, counts[i])),
            kamping::source(role.members[i]),
            kamping::tag(kEdgeTag),
            kamping::recv_count(static_cast<int>(counts[i]))
        );
        offset += counts[i];
    }
    return std::move(edges);
}

/// @brief Whether the round has to compactify the vertices itself.
///
/// `MergingReduction::contraction` publishes compact names as part of its own name exchange (see
/// `internal::compactify_parent_array`), so a second pass would only pay for another one. The
/// reductions that do not rename at all have no such seam to ride on.
inline bool needs_explicit_compactification(AlgoParameters const& algo_params) {
    return algo_params.local_reduction.compactify_vertices
           && algo_params.repeated_merging.reduction != MergingReduction::contraction;
}

/// @brief Renames the vertices to a globally consecutive id space, so that a leader enters the next
/// round with a vertex range as large as its vertex count instead of as large as the id interval it
/// happens to span. Collective.
template <typename EdgeType>
default_init_vector<EdgeType>
compactify_vertices(AlgoParameters const& algo_params, default_init_vector<EdgeType>&& edges, mpi::CommCtxView ctx) {
    // no lookup table: its constructor allgathers the whole mapping to every rank, and nothing here
    // identifies an edge by its endpoints
    DistributedGraph<EdgeType, false> graph(std::move(edges));
    CompactVertices::execute_without_lookup_table(graph, ctx, algo_params.alltoall_config);
    return std::move(graph.edges());
}

/// @brief Number of distinct sources in \p edges, which is sorted by `src`. Together with the span
/// of the vertex range this shows whether the compactification keeps the range dense.
template <typename EdgeType>
std::size_t count_distinct_sources(std::span<EdgeType const> edges) {
    auto starts_new_vertex = parlay::delayed_tabulate(edges.size(), [&](std::size_t i) {
        return i == 0u || edges[i].get_src() != edges[i - 1u].get_src();
    });
    return parlay::count_if(starts_new_vertex, [](bool is_new) { return is_new; });
}

/// @brief Span of the vertex range \p edges induces, i.e. the size of the arrays the local
/// reduction has to allocate.
template <typename EdgeType>
std::size_t vertex_range_span(std::span<EdgeType const> edges) {
    return edges.empty() ? 0u : edges.back().get_src() - edges.front().get_src() + 1u;
}

/// @brief One merging round on \p edges (possibly empty): reduce locally, fold the group into its
/// leader, and re-establish the sorted, optionally compact vertex space the next round expects.
///
/// Returns the surviving edges - the merged union on a leader, empty on everyone else - and appends
/// the mst edges found to \p mst_edges.
template <typename EdgeType>
default_init_vector<EdgeType> merging_round(
    AlgoParameters const&           algo_params,
    default_init_vector<EdgeType>&& edges,
    std::size_t                     stride,
    MstEdges&                       mst_edges,
    mpi::CommCtxView                ctx
) {
    using namespace kamping::measurements;
    auto const agg_ops = {GlobalAggregationMode::sum, GlobalAggregationMode::max, GlobalAggregationMode::min};
    auto const report  = [&](char const* key, std::size_t value) {
        counter().append(key, static_cast<std::int64_t>(value), agg_ops);
    };

    KASSERT(
        is_globally_sorted_by_src(std::span<EdgeType const>{edges}, ctx),
        "the local reductions are only sound while the global edge array is sorted by src",
        kamping::assert::light_communication
    );
    std::size_t const num_edges_before    = edges.size();
    std::size_t const num_vertices_before = count_distinct_sources(std::span<EdgeType const>{edges});
    report("merging_edges_before_round", num_edges_before);
    report("merging_vertices_before_round", num_vertices_before);

    timer().synchronize_and_start("merging_local_reduction");
    edges = local_reduce(algo_params, std::move(edges), mst_edges, ctx);
    timer().stop_and_append();
    std::size_t const num_edges_after_reduction    = edges.size();
    std::size_t const num_vertices_after_reduction = count_distinct_sources(std::span<EdgeType const>{edges});
    report("merging_edges_after_reduction", num_edges_after_reduction);
    report("merging_vertices_after_reduction", num_vertices_after_reduction);

    timer().synchronize_and_start("merging_exchange");
    auto const role =
        group_role(stride, algo_params.repeated_merging.group_size, ctx.comm().rank(), ctx.comm().size());
    edges = merge_into_leader(role, std::move(edges), ctx);
    timer().stop_and_append();

    timer().synchronize_and_start("merging_sort");
    if (!parlay::is_sorted(edges, SrcDstIdOrder<EdgeType>{})) {
        ips4o::parallel::sort(edges.begin(), edges.end(), SrcDstIdOrder<EdgeType>{});
    }
    timer().stop_and_append();

    timer().synchronize_and_start("merging_compactification");
    if (needs_explicit_compactification(algo_params)) {
        edges = compactify_vertices(algo_params, std::move(edges), ctx);
    }
    timer().stop_and_append();

    report("merging_edges_after_round", edges.size());
    report("merging_vertex_range_span", vertex_range_span(std::span<EdgeType const>{edges}));
    report("merging_distinct_vertices", count_distinct_sources(std::span<EdgeType const>{edges}));
    // a reduction that shrinks nothing turns the round into a plain gather - the failure mode of the
    // whole approach on graphs where nearly every edge is a cut edge
    auto const& merging_params = algo_params.repeated_merging;
    if (merging_params.reduction != MergingReduction::none && num_edges_before > 0u
        && num_edges_after_reduction == num_edges_before) {
        spdlog::warn(
            "merging round with stride {}: the local reduction did not discard any of the {} edges",
            stride,
            num_edges_before
        );
    }
    // only the contraction can shrink the vertex set; without that the next round's reduction works
    // on arrays as large as before, which is what makes a leader run out of memory
    if (merging_params.reduction == MergingReduction::contraction && num_vertices_before > 0u
        && num_vertices_after_reduction == num_vertices_before) {
        spdlog::warn(
            "merging round with stride {}: the local contraction did not contract any of the {} vertices",
            stride,
            num_vertices_before
        );
    }
    return std::move(edges);
}

} // namespace kamsta::merging
