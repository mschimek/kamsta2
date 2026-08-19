#pragma once

#include <algorithm>
#include <span>
#include <string>
#include <vector>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "ips4o/ips4o.hpp"
#include "kamsta/algorithms/local_mst_algorithms/utils.hpp"
#include "kamsta/datastructures/union_find.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/measurements.hpp"
#include "kamsta/utils/utils.hpp"

/// @brief The sequential/shared-memory Kruskal alongside the local Boruvkas of \ref
/// local_boruvka.hpp and \ref filter_boruvka.hpp: it sorts its input in place and unites the
/// endpoints of the surviving edges in a union-find. \ref filter_kruskal is its filtering
/// counterpart, the Filter-Kruskal the \ref filter_boruvka.hpp recursion is modelled on.
///
/// The partitioning substeps both share live in \ref utils.hpp, in the `local_boruvka` namespace the
/// Boruvkas brought them in under.
namespace kamsta {

struct return_edge_ids_t {
    explicit return_edge_ids_t() = default;
};
inline constexpr return_edge_ids_t return_edge_ids_tag{};

namespace internal {

/// @brief Sorts \param edges and commits those joining two components of \param uf to \param
/// mst_edges. The sort is parallel, the scan behind it is not.
template <typename EdgeType, typename GetMSTEdge, typename Compare, typename ReturnType>
void kruskal_scan(
    std::span<EdgeType>      edges,
    UnionFind&               uf,
    GetMSTEdge const&        get_mst_edge_object,
    Compare const&           comp,
    std::vector<ReturnType>& mst_edges
) {
    using namespace kamping::measurements;
    timer().start("local_kruskal_sorting");
    ips4o::parallel::sort(edges.begin(), edges.end(), comp);
    timer().stop_and_add();
    timer().start("local_kruskal_mst_edges");
    for (auto& elem: edges) {
        if (uf.find(elem.get_src()) == uf.find(elem.get_dst()))
            continue;
        mst_edges.push_back(get_mst_edge_object(elem));
        uf.unite(elem.get_src(), elem.get_dst());
    }
    timer().stop_and_append();
}

/// @brief Drops the edges whose endpoints \param uf already has in one component, i.e. the ones the
/// scan would skip. Compacts \param edges, so the survivors are its prefix. Sequential, as the path
/// compression of UnionFind::find() rules out doing this in parallel.
template <typename EdgeType>
std::span<EdgeType> filter_by_components(std::span<EdgeType> edges, UnionFind& uf) {
    auto const surviving_end = std::remove_if(edges.begin(), edges.end(), [&uf](EdgeType const& edge) {
        return uf.find(edge.get_src()) == uf.find(edge.get_dst());
    });
    return edges.first(static_cast<std::size_t>(surviving_end - edges.begin()));
}

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename GetMSTEdge, typename Compare>
inline auto local_kruskal(
    std::span<EdgeType> edges,
    GetMSTEdge&&        get_mst_edge_object,
    Compare&&           comp                  = Compare{},
    bool                discard_reverse_edges = false
) {
    using namespace kamping::measurements;
    using ReturnType = std::invoke_result_t<GetMSTEdge, EdgeType>;
    std::vector<ReturnType> mst_edges;
    for (auto const& phase:
         {"local_kruskal_discard_reverse_edges",
          "local_kruskal_init",
          "local_kruskal_sorting",
          "local_kruskal_mst_edges"}) {
        timer().start(phase);
        timer().stop_and_add();
    }
    timer().start("local_kruskal_discard_reverse_edges");
    if (discard_reverse_edges) {
        edges = local_boruvka::discard_reverse_edges(edges);
    }
    timer().stop_and_add();
    if (edges.empty()) {
        return mst_edges;
    }
    timer().start("local_kruskal_init");
    VId const   max_vertex = get_maximum_vertex(edges);
    std::size_t n          = static_cast<std::size_t>(max_vertex) + 1;
    UnionFind   uf(n);
    timer().stop_and_add();
    mst_edges.reserve(n - 1);
    kruskal_scan(edges, uf, get_mst_edge_object, comp, mst_edges);
    return mst_edges;
}

/// @brief Filter-Kruskal style recursion around \ref kruskal_scan: commit the light edges first,
/// then drop the heavy ones both of whose endpoints they already joined before recursing on the
/// rest. Every light edge is lighter than every heavy one, so the scans see the edges in exactly the
/// order the plain Kruskal of \ref local_kruskal would have sorted them into.
template <typename EdgeType, typename GetMSTEdge, typename Compare, typename ReturnType>
void filter_kruskal_rec(
    std::span<EdgeType>      edges,
    UnionFind&               uf,
    GetMSTEdge const&        get_mst_edge_object,
    Compare const&           comp,
    std::vector<ReturnType>& mst_edges,
    double                   basecase_edge_threshold,
    double                   balance_ratio,
    std::string const&       recursion_level = ""
) {
    using namespace kamping::measurements;
    auto const& agg_ops = kamsta::measurements::min_max_sum_agg_ops();
    auto        count   = [&agg_ops](std::string const& key, std::size_t value) {
        counter().add(key, static_cast<std::int64_t>(value), agg_ops);
    };
    auto scan = [&](std::span<EdgeType> edges_of_phase) {
        count("local_filter_kruskal_num_scanned_edges", edges_of_phase.size());
        kruskal_scan(edges_of_phase, uf, get_mst_edge_object, comp, mst_edges);
    };

    if (edges.empty()) {
        return;
    }
    // too few edges left to amortize partitioning and filtering
    if (static_cast<double>(edges.size()) < basecase_edge_threshold) {
        return scan(edges);
    }

    timer().start("filter_kruskal_partition");
    auto [light_range, heavy_range, is_balanced, pivot] =
        local_boruvka::partition(edges, balance_ratio, recursion_level);
    timer().stop_and_append();
    counter().add("local_filter_kruskal_partitions", 1, agg_ops);
    count("local_filter_kruskal_num_partitioned_edges", edges.size());
    if (!is_balanced) {
        return scan(edges);
    }
    count("local_filter_kruskal_num_light_edges", light_range.size());
    count("local_filter_kruskal_num_heavy_edges", heavy_range.size());

    filter_kruskal_rec(
        light_range,
        uf,
        get_mst_edge_object,
        comp,
        mst_edges,
        basecase_edge_threshold,
        balance_ratio,
        recursion_level + "L"
    );

    timer().start("filter_kruskal_filter");
    // cannot be done in parallel (unless thread-safe union-find is used)
    heavy_range = filter_by_components(heavy_range, uf);
    timer().stop_and_add();
    // how much of the heavy half the light phase made redundant
    count("local_filter_kruskal_num_surviving_heavy_edges", heavy_range.size());
    filter_kruskal_rec(
        heavy_range,
        uf,
        get_mst_edge_object,
        comp,
        mst_edges,
        basecase_edge_threshold,
        balance_ratio,
        recursion_level + "R"
    );
}

/// @brief Filtering counterpart of \ref local_kruskal, returning the same mst edges in the same
/// order. Note that the partitioning reorders \param edges.
template <typename EdgeType, typename GetMSTEdge, typename Compare>
inline auto filter_kruskal(
    std::span<EdgeType> edges,
    GetMSTEdge&&        get_mst_edge_object,
    Compare&&           comp                      = Compare{},
    double              basecase_degree_threshold = 3.0,
    double              balance_ratio             = 0.25,
    bool                discard_reverse_edges     = false
) {
    using namespace kamping::measurements;
    using ReturnType = std::invoke_result_t<GetMSTEdge, EdgeType>;
    std::vector<ReturnType> mst_edges;
    // a recursion that bails out early never reaches some of the phases, so their keys are created
    // here - kamping requires the timer tree to be identical across the ranks
    for (auto const& phase:
         {"local_kruskal_discard_reverse_edges",
          "local_kruskal_init",
          "local_kruskal_sorting",
          "local_kruskal_mst_edges",
          "filter_kruskal_partition",
          "filter_kruskal_filter"}) {
        timer().start(phase);
        timer().stop_and_add();
    }
    for (auto const& key:
         {"local_filter_kruskal_partitions",
          "local_filter_kruskal_num_partitioned_edges",
          "local_filter_kruskal_num_light_edges",
          "local_filter_kruskal_num_heavy_edges",
          "local_filter_kruskal_num_surviving_heavy_edges",
          "local_filter_kruskal_num_scanned_edges"}) {
        counter().add(key, 0, kamsta::measurements::min_max_sum_agg_ops());
    }

    timer().start("local_kruskal_discard_reverse_edges");
    if (discard_reverse_edges) {
        edges = local_boruvka::discard_reverse_edges(edges);
    }
    timer().stop_and_add();
    if (edges.empty()) {
        return mst_edges;
    }
    timer().start("local_kruskal_init");
    VId const   max_vertex = get_maximum_vertex(edges);
    std::size_t n          = static_cast<std::size_t>(max_vertex) + 1;
    UnionFind   uf(n);
    timer().stop_and_add();
    mst_edges.reserve(n - 1);
    // the vertices are the ones the whole recursion works on, the partitioning only splits edges
    double const basecase_edge_threshold = basecase_degree_threshold * static_cast<double>(n);
    filter_kruskal_rec(edges, uf, get_mst_edge_object, comp, mst_edges, basecase_edge_threshold, balance_ratio);
    return mst_edges;
}

} // namespace internal

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<GlobalEdgeId>
local_kruskal(std::span<EdgeType> edges, return_edge_ids_t /*tag*/, bool discard_reverse_edges = false) {
    auto get_edge_id = [](auto const& edge) {
        return edge.get_global_id();
    };
    return internal::local_kruskal(edges, get_edge_id, Compare{}, discard_reverse_edges);
}

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 *
 * \param discard_reverse_edges drops the edges (u, v) with u >= v beforehand, for an input holding
 * each undirected edge in both directions. It compacts \param edges.
 */
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<EdgeType> local_kruskal(std::span<EdgeType> edges, bool discard_reverse_edges = false) {
    auto get_edge_id = [](auto const& edge) {
        return edge;
    };
    return internal::local_kruskal(edges, get_edge_id, Compare{}, discard_reverse_edges);
}

/// @brief Filtering counterpart of \ref local_kruskal, see \ref internal::filter_kruskal. Takes the
/// parameters of \ref local_boruvka::filter_boruvka, whose recursion it is the Kruskal counterpart
/// of: \param basecase_degree_threshold is the average degree below which partitioning and filtering
/// no longer amortize and the remaining edges are scanned directly, \param balance_ratio the
/// fraction of the edges the pivot puts on the light side, see \ref local_boruvka::get_pivot.
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<GlobalEdgeId> filter_kruskal(
    std::span<EdgeType> edges,
    return_edge_ids_t /*tag*/,
    double basecase_degree_threshold = 3.0,
    double balance_ratio             = 0.25,
    bool   discard_reverse_edges     = false
) {
    auto get_edge_id = [](auto const& edge) {
        return edge.get_global_id();
    };
    return internal::filter_kruskal(
        edges,
        get_edge_id,
        Compare{},
        basecase_degree_threshold,
        balance_ratio,
        discard_reverse_edges
    );
}

/// @brief Filtering counterpart of \ref local_kruskal, see there and the overload above.
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<EdgeType> filter_kruskal(
    std::span<EdgeType> edges,
    double              basecase_degree_threshold = 3.0,
    double              balance_ratio             = 0.25,
    bool                discard_reverse_edges     = false
) {
    auto get_edge_id = [](auto const& edge) {
        return edge;
    };
    return internal::filter_kruskal(
        edges,
        get_edge_id,
        Compare{},
        basecase_degree_threshold,
        balance_ratio,
        discard_reverse_edges
    );
}

} // namespace kamsta
