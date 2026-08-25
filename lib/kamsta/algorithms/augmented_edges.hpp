#pragma once

#include <functional>
#include <span>
#include <vector>

#include <kamping/collectives/exscan.hpp>
#include <kamping/communicator.hpp>

#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mst_edges.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {

/// @brief Turns \param edges into the edge type the distributed phases work on, attaching a global
/// edge id as requested by \param encoding.
///
/// \c positional numbers the edges globally in [0, m), which requires an exscan and keeps
/// \param edges alive until the mst edge ids are resolved. \c packed_endpoints stores the endpoints
/// in the id instead, so \param edges can be dropped right away.
template <typename EdgeType, typename Edges>
default_init_vector<EdgeType> make_augmented_edges(Edges const& edges, EdgeIdEncoding encoding) {
    using namespace kamping;
    GlobalEdgeId const offset =
        encoding == EdgeIdEncoding::positional
            ? comm_world().exscan_single(send_buf(edges.size()), op(std::plus<>{}), values_on_rank_0(0ull))
            : GlobalEdgeId{0};

    default_init_vector<EdgeType> augmented_edges(edges.size());
    parallel_for(0ull, augmented_edges.size(), [&](std::size_t i) {
        auto const&  edge = edges[i];
        GlobalEdgeId id   = encoding == EdgeIdEncoding::packed_endpoints
                                ? pack_endpoints(edge.get_src(), edge.get_dst())
                                : offset + i;
        auto&        augmented_edge = augmented_edges[i];
        augmented_edge.set_src(edge.get_src());
        augmented_edge.set_dst(edge.get_dst());
        augmented_edge.set_weight_and_edge_id(edge.get_weight(), id);
    });
    return augmented_edges;
}

/// @brief Turns the collected mst edges into the actual edges.
///
/// With packed endpoints every record already describes its edge. With positional ids each id has
/// to be sent back to the rank owning that position in \param reference_edges.
template <typename RefEdgeType>
std::vector<WEdge> resolve_mst_edges(
    MstEdges const&             mst_edges,
    std::span<RefEdgeType const> reference_edges,
    mpi::CommCtxView            ctx,
    AlltoallConfig const&       alltoall_config
) {
    if (mst_edges.stores_edges()) {
        return mst_edges.edges_as_std_vector();
    }
    auto resolved =
        RedistributeMstEdges{ctx, alltoall_config}.execute(reference_edges, std::span<GlobalEdgeId const>{mst_edges.ids()});
    if constexpr (std::is_same_v<RefEdgeType, WEdge>) {
        return resolved;
    } else {
        std::vector<WEdge> widened(resolved.size());
        parallel_for(0u, widened.size(), [&](std::size_t i) { widened[i] = static_cast<WEdge>(resolved[i]); });
        return widened;
    }
}

} // namespace kamsta
