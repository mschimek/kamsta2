#pragma once

#include <string>

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mst_edges.hpp"

namespace kamsta {

namespace internal {

/// @brief Runs distributed Boruvka rounds on \p augmented_edges until the graph is small enough for
/// the dense base case, and returns the MST edges found (appended to \p mst_edges).
///
/// If \p parent_array is non-null, every vertex-to-representative contraction is recorded in it.
/// Callers reach this through the two \ref kamsta::boruvka_core wrappers below.
///
/// Definition in `algorithms/detail/boruvka_core_impl.hpp`, instantiated once per edge type in its
/// own translation unit, so including this header does not pull in the substeps.
template <typename EdgeType>
auto boruvka_core(
    AlgoParameters const&         algo_params,
    default_init_vector<EdgeType> augmented_edges,
    MstEdges                      mst_edges,
    ParentArray*                  parent_array,
    mpi::CommCtxView              ctx,
    std::string                   recursion_level
) -> MstEdges;

extern template auto boruvka_core(
    AlgoParameters const&        algo_params,
    default_init_vector<WEdgeId> augmented_edges,
    MstEdges                     mst_edges,
    ParentArray*                 parent_array,
    mpi::CommCtxView             ctx,
    std::string                  recursion_level
) -> MstEdges;

extern template auto boruvka_core(
    AlgoParameters const&             algo_params,
    default_init_vector<SmallWEdgeId> augmented_edges,
    MstEdges                          mst_edges,
    ParentArray*                      parent_array,
    mpi::CommCtxView                  ctx,
    std::string                       recursion_level
) -> MstEdges;

} // namespace internal

/// @brief Boruvka without contraction bookkeeping.
template <typename EdgeType>
auto boruvka_core(
    AlgoParameters const&         algo_params,
    default_init_vector<EdgeType> augmented_edges,
    MstEdges                      mst_edges,
    mpi::CommCtxView              ctx,
    std::string                   recursion_level = ""
) -> MstEdges {
    return internal::boruvka_core(
        algo_params,
        std::move(augmented_edges),
        std::move(mst_edges),
        nullptr,
        ctx,
        std::move(recursion_level)
    );
}

/// @brief Boruvka that records each contraction in \p parent_array. Filter-Boruvka needs this to
/// rename its heavy edges once the light-edge recursion returns.
template <typename EdgeType>
auto boruvka_core(
    AlgoParameters const&         algo_params,
    default_init_vector<EdgeType> augmented_edges,
    MstEdges                      mst_edges,
    ParentArray&                  parent_array,
    mpi::CommCtxView              ctx,
    std::string                   recursion_level = ""
) -> MstEdges {
    return internal::boruvka_core(
        algo_params,
        std::move(augmented_edges),
        std::move(mst_edges),
        &parent_array,
        ctx,
        std::move(recursion_level)
    );
}

} // namespace kamsta
