#pragma once

#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {
template <typename EdgeType>
default_init_vector<EdgeType>
discard_local_non_mst_edges(EdgeView<EdgeType> edges_view);

template <typename EdgeType>
std::pair<default_init_vector<EdgeType>, default_init_vector<EdgeType>>
local_vertex_contraction(default_init_vector<EdgeType> edges,
                         VertexRange vertex_range,
                         bool use_filtering, mpi::CommCtxView ctx,
                         AlltoallConfig const &alltoall_config);

// explicit instantiations elsewhere
extern template default_init_vector<WEdgeId>
    discard_local_non_mst_edges(EdgeView<WEdgeId>);

extern template std::pair<default_init_vector<WEdge>, default_init_vector<WEdge>>
local_vertex_contraction(default_init_vector<WEdge> edges,
                         VertexRange vertex_range,
                         bool use_filtering, mpi::CommCtxView ctx,
                         AlltoallConfig const &alltoall_config);

} // namespace kamsta
