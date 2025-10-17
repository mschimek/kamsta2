#include "kamsta/algorithms/filter_substeps/edge_partitioning.hpp"
#include "kamsta/algorithms/filter_substeps/detail/edge_partitioning.hpp"

namespace kamsta {
template std::pair<default_init_vector<WEdgeId>, default_init_vector<WEdgeId>>
partition_edges(default_init_vector<WEdgeId> &&edges,
                mpi::MultithreadComm const &comm);
}
