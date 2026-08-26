#pragma once

#include <functional>
#include <ranges>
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
///
/// Runs before the local reduction, which renames the edges it keeps.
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

/// @brief The vertex range each rank covers in the input, which \c packed_endpoints routes its mst
/// edges home by. Empty for \c positional, which resolves against the input itself.
template <typename Edges>
VertexRange input_vertex_range(Edges const& edges, EdgeIdEncoding encoding) {
    using EdgeType = std::ranges::range_value_t<Edges>;
    if (encoding != EdgeIdEncoding::packed_endpoints) {
        return {};
    }
    return VertexRange{std::span<EdgeType const>{edges}};
}

/// @brief Appends \param edges to \param mst_edges, narrowing them to \ref WEdge.
template <typename EdgeType>
void append_as_wedges(std::vector<WEdge>& mst_edges, default_init_vector<EdgeType> const& edges) {
    std::size_t const offset = mst_edges.size();
    mst_edges.resize(offset + edges.size());
    parallel_for(0u, edges.size(), [&](std::size_t i) {
        mst_edges[offset + i] = WEdge{edges[i].get_src(), edges[i].get_dst(), edges[i].get_weight()};
    });
}

/// @brief Turns the collected mst edges into the actual edges, distributed as the input was.
///
/// With packed endpoints every record already describes its edge and is only routed back to the rank
/// whose \param input_range holds its source. With positional ids each id is sent back to the rank
/// owning that position in \param input_edges, which has to be the input the ids were assigned over.
inline std::vector<WEdge> resolve_mst_edges(
    MstEdges const&        mst_edges,
    std::span<WEdge const> input_edges,
    VertexRange            input_range,
    mpi::CommCtxView       ctx,
    AlltoallConfig const&  alltoall_config
) {
    if (mst_edges.stores_edges()) {
        return redistribute_packed_mst_edges(
            std::span<WEdge const>{mst_edges.edges()},
            input_range,
            ctx,
            alltoall_config
        );
    }
    return RedistributeMstEdges{ctx, alltoall_config}.execute(
        input_edges,
        std::span<GlobalEdgeId const>{mst_edges.ids()}
    );
}

} // namespace kamsta
