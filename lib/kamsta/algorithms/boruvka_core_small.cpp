#include "kamsta/algorithms/detail/boruvka_core_impl.hpp"

namespace kamsta::internal {

template auto boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<SmallWEdgeId> augmented_edges,
    MstEdges                          mst_edges,
    ParentArray*                      parent_array,
    mpi::CommCtxView                  ctx,
    std::string                       recursion_level
) -> MstEdges;

} // namespace kamsta::internal
