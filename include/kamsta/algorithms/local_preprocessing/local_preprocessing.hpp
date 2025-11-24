#pragma once

#include "datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"
#include "utils/mpi_utils.hpp"

namespace kamsta {
template <typename EdgeType>
default_init_vector<EdgeType>
discard_local_non_mst_edges(EdgeView<EdgeType> edges_view);

template <typename EdgeType>
default_init_vector<EdgeType>
local_vertex_contraction(default_init_vector<EdgeType> edges,
                         VertexRange vertex_range,
                         default_init_vector<GlobalEdgeId> &mst_edges,
                         bool use_filtering, mpi::MultithreadComm const &comm);

// explicit instantiations elsewhere
extern template default_init_vector<WEdgeId>
    discard_local_non_mst_edges(EdgeView<WEdgeId>);

extern template default_init_vector<WEdgeId>
local_vertex_contraction(default_init_vector<WEdgeId> edges,
                         VertexRange vertex_range,
                         default_init_vector<GlobalEdgeId> &mst_edges,
                         bool use_filtering, mpi::MultithreadComm const &comm);

} // namespace kamsta
