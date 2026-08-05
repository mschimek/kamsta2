#include "kamsta/algorithms/detail/boruvka_core_impl.hpp"

namespace kamsta::internal {

template auto boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<WEdgeId>      augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    ParentArray*                      parent_array,
    mpi::CommCtxView                  ctx,
    std::string                       recursion_level
) -> default_init_vector<GlobalEdgeId>;

} // namespace kamsta::internal
