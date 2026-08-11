#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template std::pair<std::span<WEdge>, default_init_vector<WEdge>>
local_vertex_contraction(std::span<WEdge> edges,
                         VertexRange vertex_range,
                         AlgoParameters const &algo_params,
                         mpi::CommCtxView ctx);

// the merging algorithm reduces edges that already carry their global id
template std::pair<std::span<WEdgeId>, default_init_vector<WEdgeId>>
local_vertex_contraction(std::span<WEdgeId> edges,
                         VertexRange vertex_range,
                         AlgoParameters const &algo_params,
                         mpi::CommCtxView ctx);

template std::pair<std::span<SmallWEdgeId>, default_init_vector<SmallWEdgeId>>
local_vertex_contraction(std::span<SmallWEdgeId> edges,
                         VertexRange vertex_range,
                         AlgoParameters const &algo_params,
                         mpi::CommCtxView ctx);
}
