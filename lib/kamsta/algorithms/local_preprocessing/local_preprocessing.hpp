#pragma once

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {
template <typename EdgeType>
void discard_local_non_mst_edges(
    std::span<EdgeType>& edges, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);

/// @brief Turns \param edges into \p EdgeType, tagging each with its own index.
///
/// The index names the edge for as long as it stays put, i.e. until the reduction that follows
/// renames and compacts it. \ref rewrite_edge_ids turns the indices into global edge ids afterwards.
template <typename EdgeType, typename Edges>
default_init_vector<EdgeType> augment_with_local_ids(Edges const& edges) {
    default_init_vector<EdgeType> augmented(edges.size());
    parallel_for(0u, augmented.size(), [&](std::size_t i) {
        auto const& edge           = edges[i];
        auto&       augmented_edge = augmented[i];
        augmented_edge.set_src(edge.get_src());
        augmented_edge.set_dst(edge.get_dst());
        augmented_edge.set_weight_and_edge_id(edge.get_weight(), i);
    });
    return augmented;
}

/// @brief The result of a local contraction: the edges it kept, renamed, each tagged with the index
/// of the \ref reference_edges entry it came from; those reference edges, which still carry the
/// original endpoints; the mst edges the contraction found itself; and the ranges describing the
/// vertices the kept edges are named by.
template <typename RefEdgeType, typename EdgeType>
struct LocalContractionResult {
    default_init_vector<EdgeType>    edges;
    default_init_vector<RefEdgeType> reference_edges;
    default_init_vector<RefEdgeType> mst_edges;
    VertexRange                      vertex_range;
    VertexRange                      owned_vertex_range;
};

template <typename RefEdgeType, typename EdgeType>
LocalContractionResult<RefEdgeType, EdgeType> local_vertex_contraction(
    default_init_vector<RefEdgeType>&& edges,
    VertexRange                        vertex_range,
    AlgoParameters const&              algo_params,
    mpi::CommCtxView                   ctx
);

/// @brief Drops the \ref LocalContractionResult::reference_edges no edge refers to any more and
/// renumbers the ids to the entries that remain.
///
/// The mapping is not injective: \ref discard_local_non_mst_edges writes each edge it keeps twice,
/// once flipped, and both copies carry the same id - so an entry duplicated here is expected. Both
/// name the same undirected input edge, which is what the resolution needs.
template <typename RefEdgeType, typename EdgeType>
void compact_reference_edges(
    default_init_vector<EdgeType>& edges, default_init_vector<RefEdgeType>& reference_edges
) {
    if (edges.size() == reference_edges.size()) {
        return;
    }
    default_init_vector<RefEdgeType> compacted(edges.size());
    parallel_for(0u, edges.size(), [&](std::size_t i) {
        auto const id = edges[i].get_edge_id();
        KASSERT(id < reference_edges.size());
        compacted[i] = reference_edges[id];
        edges[i].set_weight_and_edge_id(edges[i].get_weight(), i);
    });
    reference_edges = std::move(compacted);
}

// explicit instantiations elsewhere, for the narrow reference types and the augmented ones: the
// reduction discards the former and renames the latter
extern template void discard_local_non_mst_edges(
    std::span<WEdge>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);
extern template void discard_local_non_mst_edges(
    std::span<SmallWEdge>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);
extern template void discard_local_non_mst_edges(
    std::span<WEdgeId>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);
extern template void discard_local_non_mst_edges(
    std::span<SmallWEdgeId>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);

extern template LocalContractionResult<WEdge, WEdgeId> local_vertex_contraction(
    default_init_vector<WEdge>&& edges,
    VertexRange                  vertex_range,
    AlgoParameters const&        algo_params,
    mpi::CommCtxView             ctx
);
extern template LocalContractionResult<SmallWEdge, SmallWEdgeId> local_vertex_contraction(
    default_init_vector<SmallWEdge>&& edges,
    VertexRange                       vertex_range,
    AlgoParameters const&             algo_params,
    mpi::CommCtxView                  ctx
);

} // namespace kamsta
