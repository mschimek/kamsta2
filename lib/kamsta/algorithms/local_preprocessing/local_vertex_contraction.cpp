#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template LocalContractionResult<WEdgeId> local_vertex_contraction(
    std::span<WEdgeId>    edges,
    VertexRange           vertex_range,
    AlgoParameters const& algo_params,
    mpi::CommCtxView      ctx
);
template LocalContractionResult<SmallWEdgeId> local_vertex_contraction(
    std::span<SmallWEdgeId> edges,
    VertexRange             vertex_range,
    AlgoParameters const&   algo_params,
    mpi::CommCtxView        ctx
);
}
