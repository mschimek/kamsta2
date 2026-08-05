#include "kamsta/algorithms/detail/filter_boruvka_impl.hpp"

namespace kamsta::internal {

template auto filter_boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<WEdgeId>      augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    mpi::CommCtxView                  ctx
) -> default_init_vector<GlobalEdgeId>;

} // namespace kamsta::internal
