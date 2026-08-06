#include "kamsta/algorithms/detail/filter_boruvka_impl.hpp"

namespace kamsta::internal {

template auto filter_boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<SmallWEdgeId> augmented_edges,
    MstEdges                          mst_edges,
    mpi::CommCtxView                  ctx
) -> MstEdges;

} // namespace kamsta::internal
