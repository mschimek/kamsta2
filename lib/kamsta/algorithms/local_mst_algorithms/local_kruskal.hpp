#pragma once

#include <span>
#include <vector>

#include <kamping/measurements/timer.hpp>

#include "ips4o/ips4o.hpp"

#include "kamsta/datastructures/union_find.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/utils.hpp"

/// @brief The sequential/shared-memory Kruskal alongside the local Boruvkas of \ref
/// local_boruvka.hpp and \ref filter_boruvka.hpp: it sorts its input in place and unites the
/// endpoints of the surviving edges in a union-find.
namespace kamsta {

struct return_edge_ids_t {
    explicit return_edge_ids_t() = default;
};
inline constexpr return_edge_ids_t return_edge_ids_tag{};

namespace internal {
/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename GetMSTEdge, typename Compare>
inline auto local_kruskal(std::span<EdgeType> edges, GetMSTEdge&& get_mst_edge_object, Compare&& comp = Compare{}) {
    using namespace kamping::measurements;
    using ReturnType = std::invoke_result_t<GetMSTEdge, EdgeType>;
    std::vector<ReturnType> mst_edges;
    for (auto const& phase: {"local_kruskal_init", "local_kruskal_sorting", "local_kruskal_mst_edges"}) {
        timer().start(phase);
        timer().stop_and_add();
    }
    if (edges.empty()) {
        return mst_edges;
    }
    timer().start("local_kruskal_init");
    VId const   max_vertex = get_maximum_vertex(edges);
    std::size_t n          = static_cast<std::size_t>(max_vertex) + 1;
    UnionFind   uf(n);
    timer().stop_and_add();
    timer().start("local_kruskal_sorting");
    ips4o::parallel::sort(edges.begin(), edges.end(), comp);
    timer().stop_and_add();
    timer().start("local_kruskal_mst_edges");
    mst_edges.reserve(n - 1);
    for (auto& elem: edges) {
        if (uf.find(elem.get_src()) == uf.find(elem.get_dst()))
            continue;
        mst_edges.push_back(get_mst_edge_object(elem));
        uf.unite(elem.get_src(), elem.get_dst());
    }
    timer().stop_and_add();
    return mst_edges;
}
} // namespace internal

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<GlobalEdgeId> local_kruskal(std::span<EdgeType> edges, return_edge_ids_t /*tag*/) {
    auto get_edge_id = [](auto const& edge) {
        return edge.get_global_id();
    };
    return internal::local_kruskal(edges, get_edge_id, Compare{});
}

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<EdgeType> local_kruskal(std::span<EdgeType> edges) {
    auto get_edge_id = [](auto const& edge) {
        return edge;
    };
    return internal::local_kruskal(edges, get_edge_id, Compare{});
}

} // namespace kamsta
