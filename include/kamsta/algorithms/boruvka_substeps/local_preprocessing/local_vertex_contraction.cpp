#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template default_init_vector<WEdgeId>
local_vertex_contraction(default_init_vector<WEdgeId> edges,
                         VertexRange vertex_range,
                         default_init_vector<GlobalEdgeId> &mst_edges,
                         mpi::MultithreadComm const &comm);
}
