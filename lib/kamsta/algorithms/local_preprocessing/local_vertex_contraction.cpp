#include "kamsta/algorithms/local_preprocessing/local_vertex_contraction.hpp"

namespace kamsta {
template LocalContractionResult<WEdge> local_vertex_contraction(
    std::span<WEdge>      edges,
    VertexRange           vertex_range,
    AlgoParameters const& algo_params,
    mpi::CommCtxView      ctx
);
}
