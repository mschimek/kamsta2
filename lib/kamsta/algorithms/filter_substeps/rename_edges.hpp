#pragma once

#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
namespace kamsta {

template <typename EdgeType>
default_init_vector<EdgeType> rename_edges(
    default_init_vector<EdgeType>                      edges,
    ParentArray const&                                 parent_array,
    mpi::GridCommunicator<mpi::MultithreadComm> const& grid_comm,
    AlltoallConfig const&                              alltoall_config
);

extern template default_init_vector<WEdgeId> rename_edges(
    default_init_vector<WEdgeId>                       edges,
    ParentArray const&                                 parent_array,
    mpi::GridCommunicator<mpi::MultithreadComm> const& grid_comm,
    AlltoallConfig const&                              alltoall_config
);

} // namespace kamsta
