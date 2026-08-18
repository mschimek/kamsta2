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

// explicit instantiations elsewhere
extern template void discard_local_non_mst_edges(
    std::span<WEdge>&, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output
);
// std::span<EdgeType>& edges, VertexRange vertex_range, VertexRange owned_vertex_range, bool sort_output

extern template LocalContractionResult<WEdge> local_vertex_contraction(
    std::span<WEdge>      edges,
    VertexRange           vertex_range,
    AlgoParameters const& algo_params,
    mpi::CommCtxView      ctx
);

} // namespace kamsta
