#pragma once

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi_utils.hpp"
namespace kamsta {
template <typename EdgeType, typename Comm>
std::pair<default_init_vector<EdgeType>, default_init_vector<EdgeType>>
partition_edges(default_init_vector<EdgeType>edges, Comm const &comm);

extern template std::pair<default_init_vector<WEdgeId>,
                          default_init_vector<WEdgeId>>
partition_edges(default_init_vector<WEdgeId>edges,
                mpi::MultithreadComm const &comm);

extern template std::pair<default_init_vector<SmallWEdgeId>,
                          default_init_vector<SmallWEdgeId>>
partition_edges(default_init_vector<SmallWEdgeId>edges,
                mpi::MultithreadComm const &comm);

} // namespace kamsta
