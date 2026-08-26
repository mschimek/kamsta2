#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template LocalContractionResult<WEdge, WEdgeId> local_vertex_contraction(
    default_init_vector<WEdge>&& edges,
    VertexRange                  vertex_range,
    AlgoParameters const&        algo_params,
    mpi::CommCtxView             ctx
);
template LocalContractionResult<SmallWEdge, SmallWEdgeId> local_vertex_contraction(
    default_init_vector<SmallWEdge>&& edges,
    VertexRange                       vertex_range,
    AlgoParameters const&             algo_params,
    mpi::CommCtxView                  ctx
);
}
