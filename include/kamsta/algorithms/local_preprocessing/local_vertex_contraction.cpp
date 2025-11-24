#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template default_init_vector<WEdgeId>
local_vertex_contraction(default_init_vector<WEdgeId> edges,
                         VertexRange vertex_range,
                         default_init_vector<GlobalEdgeId> &mst_edges, bool use_filtering,
                         mpi::MultithreadComm const &comm);
}
