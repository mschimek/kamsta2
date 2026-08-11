#pragma once

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {
template <typename EdgeType>
default_init_vector<EdgeType>
discard_local_non_mst_edges(EdgeView<EdgeType> edges_view);

template <typename EdgeType>
std::pair<std::span<EdgeType>, default_init_vector<EdgeType>>
local_vertex_contraction(std::span<EdgeType> edges,
                         VertexRange vertex_range,
                         AlgoParameters const &algo_params,
                         mpi::CommCtxView ctx);

// explicit instantiations elsewhere
extern template default_init_vector<WEdgeId>
    discard_local_non_mst_edges(EdgeView<WEdgeId>);

extern template std::pair<std::span<WEdge>, default_init_vector<WEdge>>
local_vertex_contraction(std::span<WEdge> edges,
                         VertexRange vertex_range,
                         AlgoParameters const &algo_params,
                         mpi::CommCtxView ctx);

} // namespace kamsta
