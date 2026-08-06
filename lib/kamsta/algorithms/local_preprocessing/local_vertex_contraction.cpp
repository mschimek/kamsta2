#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template std::pair<std::span<WEdge>, default_init_vector<WEdge>>
local_vertex_contraction(std::span<WEdge> edges,
                         VertexRange vertex_range,
                         bool use_filtering, mpi::CommCtxView ctx,
                         AlltoallConfig const &alltoall_config,
                         DuplicateRemovalMode duplicate_removal,
                         std::size_t target_set_size);
}
