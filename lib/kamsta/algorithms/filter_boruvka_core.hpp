#pragma once

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

namespace kamsta::internal {

/// @brief Filter-Boruvka: recursively splits the edges at a sampled pivot weight, runs Boruvka on
/// the light half and filters the heavy half against the resulting components. Returns the global
/// ids of the MST edges found (appended to \p mst_edge_ids).
///
/// Definition in `algorithms/detail/filter_boruvka_impl.hpp`, instantiated once per edge type in
/// its own translation unit, so including this header does not pull in the substeps.
template <typename EdgeType>
auto filter_boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<EdgeType>     augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    mpi::CommCtxView                  ctx
) -> default_init_vector<GlobalEdgeId>;

extern template auto filter_boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<WEdgeId>      augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    mpi::CommCtxView                  ctx
) -> default_init_vector<GlobalEdgeId>;

extern template auto filter_boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<SmallWEdgeId> augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    mpi::CommCtxView                  ctx
) -> default_init_vector<GlobalEdgeId>;

} // namespace kamsta::internal
