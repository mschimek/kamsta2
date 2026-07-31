#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template std::pair<default_init_vector<WEdge>, default_init_vector<WEdge>>
local_vertex_contraction(default_init_vector<WEdge> edges,
                         VertexRange vertex_range,
                         bool use_filtering, mpi::MultithreadComm const &comm,
                         AlltoallConfig const &alltoall_config);
}
