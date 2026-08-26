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

/// @brief The remaining edges of a local contraction, the mst edges it found, and the ranges
/// describing the vertices the remaining edges are named by.
template <typename EdgeType>
struct LocalContractionResult {
    std::span<EdgeType>           edges;
    default_init_vector<EdgeType> mst_edges;
    VertexRange                   vertex_range;
    VertexRange                   owned_vertex_range;
};

template <typename EdgeType>
LocalContractionResult<EdgeType> local_vertex_contraction(
    std::span<EdgeType>   edges,
    VertexRange           vertex_range,
    AlgoParameters const& algo_params,
    mpi::CommCtxView      ctx
);

// explicit instantiations elsewhere. Only for the augmented edge types: the preprocessing renames
// the edges it keeps, so they have to carry an id naming the original edge
extern template void discard_local_non_mst_edges(
    std::span<WEdgeId>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);
extern template void discard_local_non_mst_edges(
    std::span<SmallWEdgeId>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);
// std::span<EdgeType>& edges, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output

extern template LocalContractionResult<WEdgeId> local_vertex_contraction(
    std::span<WEdgeId>    edges,
    VertexRange           vertex_range,
    AlgoParameters const& algo_params,
    mpi::CommCtxView      ctx
);
extern template LocalContractionResult<SmallWEdgeId> local_vertex_contraction(
    std::span<SmallWEdgeId> edges,
    VertexRange             vertex_range,
    AlgoParameters const&   algo_params,
    mpi::CommCtxView        ctx
);

} // namespace kamsta
