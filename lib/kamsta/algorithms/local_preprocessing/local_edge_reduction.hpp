#pragma once

#include "kamsta/algorithms/local_mst_algorithms/local_kruskal.hpp"
#include "kamsta/algorithms/local_preprocessing/misc.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {
/// @brief Computes an MST based on the locally owned edges.
/// A locally owned edge is an edge (u,v) whose endpoints are surely unsplit,
/// i.e. v_min < u,v < v_max. We then compute an MST defined by the locally
/// owned of G and remove all non-MST edges of G. The remaining edges are sorted
/// by src,dst and then returned.
template <typename EdgeType>
void discard_local_non_mst_edges(
    std::span<EdgeType>& edges, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
) {
    // extract local edges
    std::size_t const num_local_edges =
        parlay::count_if(edges, [&](auto const& edge) { return owned_vertex_range.is_contained(edge); });
    default_init_vector<EdgeType> local_edges(num_local_edges);
    parlay::filter_into_uninitialized(edges, local_edges, [&](auto const& edge) {
        return owned_vertex_range.is_contained(edge);
    });
    parallel_for(0U, local_edges.size(), [&](std::size_t idx) {
        auto& edge      = local_edges[idx];
        auto  local_src = owned_vertex_range.to_local_index(edge.get_src());
        auto  local_dst = owned_vertex_range.to_local_index(edge.get_dst());
        auto  is_valid  = [&](auto id) {
            KASSERT(id >= 0);
            KASSERT(id < vertex_range.size());
        };
        is_valid(local_src);
        is_valid(local_dst);
        edge.set_src(local_src);
        edge.set_dst(local_dst);
    });

    auto mst_edges = local_kruskal(std::span{local_edges});
    dump(std::move(local_edges));

    std::size_t num_surviving_local_edges = mst_edges.size();
    std::size_t num_surviving_edges       = edges.size() - num_local_edges + (num_surviving_local_edges * 2);
    KASSERT(num_surviving_edges <= edges.size());
    default_init_vector<EdgeType> surviving_edges(num_surviving_edges);

    std::size_t const num_non_local_edges =
        parlay::filter_into_uninitialized(edges, surviving_edges, [&](auto const& edge) {
            return !owned_vertex_range.is_contained(edge);
        });

    parallel_for(0U, mst_edges.size(), [&](std::size_t idx) {
        auto edge       = mst_edges[idx];
        auto global_src = owned_vertex_range.to_global_index(static_cast<LocalVId>(edge.get_src()));
        auto global_dst = owned_vertex_range.to_global_index(static_cast<LocalVId>(edge.get_dst()));
        edge.set_src(global_src);
        edge.set_dst(global_dst);
        surviving_edges[num_non_local_edges + (2U * idx)] = edge;
        auto flipped_edge                                 = edge;
        flipped_edge.set_src(edge.get_dst());
        flipped_edge.set_dst(edge.get_src());
        surviving_edges[num_non_local_edges + (2U * idx) + 1U] = flipped_edge;
    });

    parallel_for(0U, surviving_edges.size(), [&](std::size_t idx) { edges[idx] = surviving_edges[idx]; });
    dump(std::move(surviving_edges));
    edges = edges.first(num_surviving_edges);
    if (sort_output) {
        ips4o::parallel::sort(edges.begin(), edges.end(), SrcDstOrder<EdgeType>{});
    }
}
} // namespace kamsta
