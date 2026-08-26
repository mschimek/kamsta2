#pragma once

#include <array>
#include <cstddef>

#include <ips4o/ips4o.hpp>
#include <kamping/collectives/allgather.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/exscan.hpp>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/vertex_locator.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mst_edges.hpp"

namespace kamsta {

struct GlobalGraphSize {
    /// The vertex ranges the ranks work on, which are contiguous id intervals: this counts an id
    /// that carries no edge, and a vertex whose edges are split across ranks once per rank.
    std::size_t num_vertices;
    std::size_t num_edges;
    /// \ref num_vertices without the vertices counted twice at a rank boundary.
    std::size_t num_owned_vertices;
    /// The vertices that actually carry an edge, counted once - the only one of the three that
    /// measures how far the graph has been contracted.
    std::size_t num_non_isolated_vertices;
};

/// @brief Global vertex and edge counts, obtained in a single allreduce.
template <typename Graph, typename Communicator>
auto global_graph_size(Graph const& graph, Communicator const& comm) -> GlobalGraphSize {
    using namespace kamping::params;
    std::array<std::size_t, 4> const local{
        graph.local_n(),
        graph.edges().size(),
        graph.num_owned_vertices(),
        graph.num_owned_non_isolated_vertices()
    };
    auto const global = comm.allreduce(send_buf(local), op(kamping::ops::plus<>{}));
    return {global[0], global[1], global[2], global[3]};
}

inline bool stop_distributed_boruvka(std::size_t global_num_vertices, AlgoParameters const& params) {
    return global_num_vertices <= params.distributed_boruvka_vertex_threshold;
}

template <typename EdgeType>
void add_mst_edges(
    MstEdges&                    mst_edges,
    VertexRepresentatives const& vertex_representatives,
    std::span<LocalEdgeId const> min_edge_idx,
    std::span<EdgeType const>    edges
) {
    KASSERT(min_edge_idx.size() == vertex_representatives.size());

    // predicate to check whether a vertex with local index i is incident to an MST edge
    auto incident_to_mst_edge = [&](LocalVId local_vertex) {
        auto const& rep = vertex_representatives[local_vertex];
        if (rep.is_isolated_vertex()) {
            return false;
        }
        if (rep.is_root()) {
            return false;
        }
        return true;
    };
    for (LocalVId i = 0u; i < vertex_representatives.size(); ++i) {
        if (incident_to_mst_edge(i)) {
            KASSERT(is_defined<LocalEdgeId>(min_edge_idx[i]));
            KASSERT(min_edge_idx[i] < edges.size());
            EdgeType const& mst_edge = edges[min_edge_idx[i]];
            mst_edges.add(mst_edge);
        }
    }
}

class EdgeIndexLocator {
    struct GlobalIdInterval {
        GlobalIdInterval() noexcept = default;
        GlobalIdInterval(GlobalEdgeId global_id_param, PEID rank_param) noexcept
            : global_id{global_id_param},
              rank{rank_param} {}
        GlobalEdgeId global_id;
        PEID         rank;
        bool         is_empty() const {
            return !::kamsta::is_defined<GlobalEdgeId>(global_id);
        }
    };

public:
    /// @brief We assume that the global edge ids are globally sorted (increasing order)
    template <typename Communicator>
    EdgeIndexLocator(GlobalEdgeId max_edge_id, Communicator const& comm) {
        using namespace kamping::params;
        global_distribution_ = comm.allgather(send_buf(GlobalIdInterval{max_edge_id, comm.rank_signed()}));
        auto it = std::remove_if(global_distribution_.begin(), global_distribution_.end(), [](auto const& interval) {
            return interval.is_empty();
        });
        global_distribution_.erase(it, global_distribution_.end());

        KASSERT(
            std::is_sorted(
                global_distribution_.begin(),
                global_distribution_.end(),
                [](auto const& lhs, auto const& rhs) { return lhs.global_id < rhs.global_id; }
            )
        );
    }

    PEID get_rank(GlobalEdgeId id) {
        auto const it = std::lower_bound(
            global_distribution_.begin(),
            global_distribution_.end(),
            id,
            [](GlobalIdInterval const& interval, GlobalEdgeId const& edge_id_internal) {
                return interval.global_id < edge_id_internal;
            }
        );
        KASSERT(it != global_distribution_.end());
        return it->rank;
    }

private:
    default_init_vector<GlobalIdInterval> global_distribution_;
};

class RedistributeMstEdges {
public:
    RedistributeMstEdges(mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config)
        : ctx_{ctx},
          alltoall_config_{alltoall_config} {}

    template <typename WEdgeType>
    std::vector<WEdgeType>
    execute(std::span<WEdgeType const> reference_edges, std::span<GlobalEdgeId const> mst_edge_global_ids) &&;

private:
    // `RedistributeMstEdges` is no longer a class template, so this deduced return type must already be
    // known where `execute` (defined out of line below) calls it.
    auto exchange_global_ids(GlobalEdgeId max_id, std::span<GlobalEdgeId const> mst_edge_global_ids) const {
        using namespace kamping::params;
        EdgeIndexLocator locator(max_id, ctx_.comm());
        auto             generate = [&](std::size_t index) {
            return mst_edge_global_ids[index];
        };
        auto get_destination = [&](std::size_t index) {
            return locator.get_rank(mst_edge_global_ids[index]);
        };

        auto [s_buffer, s_counts, s_displs] = kamsta::mpi::prepare_send_buf(
            mst_edge_global_ids.size(),
            generate,
            get_destination,
            ctx_.num_threads(),
            ctx_.comm()
        );
        // Each received id is resolved against the local edge range, so the recv order is irrelevant.
        return dispatch_alltoallv(alltoall_config_, ctx_, s_buffer, s_counts, s_displs);
    }

    template <typename WEdgeType>
    auto write_mst_edges(
        GlobalEdgeId min_id, std::span<WEdgeType const> reference_edges, std::span<GlobalEdgeId const> recv_edge_ids
    ) const {
        std::vector<WEdgeType> mst_edges(recv_edge_ids.size());

        // iterate over all received global edge ids which refer to local edges and write them out
        parallel_for(0u, recv_edge_ids.size(), [&](std::size_t index) {
            KASSERT(index < recv_edge_ids.size());
            GlobalEdgeId const global_id        = recv_edge_ids[index];
            std::size_t const  local_edge_index = global_id - min_id;
            KASSERT(local_edge_index < reference_edges.size());
            mst_edges[index] = reference_edges[local_edge_index];
        });
        return mst_edges;
    }

private:
    mpi::CommCtxView ctx_;
    AlltoallConfig   alltoall_config_;
};

template <typename WEdgeType>
std::vector<WEdgeType> RedistributeMstEdges::execute(
    std::span<WEdgeType const> reference_edges, std::span<GlobalEdgeId const> mst_edge_global_ids
) && {
    using namespace kamping::params;
    // compute global edge offsets
    GlobalEdgeId min_id =
        ctx_.comm().exscan_single(send_buf(reference_edges.size()), op(std::plus<>{}), values_on_rank_0(0ull));
    GlobalEdgeId max_id = reference_edges.empty() ? GLOBAL_EDGEID_UNDEFINED : (min_id + reference_edges.size() - 1);
    // send information about MST edge to rank originally owning the edge
    auto const recv_mst_edge_ids = exchange_global_ids(max_id, mst_edge_global_ids);
    return write_mst_edges(min_id, reference_edges, recv_mst_edge_ids);
}

/// @brief Sends every mst edge back to the rank whose \param input_range held its source.
///
/// The packed-id counterpart of \ref RedistributeMstEdges: the records already describe their edge,
/// so nothing has to be looked up. The input is not sorted, only block-distributed by source vertex,
/// which is what \ref VertexLocator needs.
inline std::vector<WEdge> redistribute_packed_mst_edges(
    std::span<WEdge const> mst_edges,
    VertexRange            input_range,
    mpi::CommCtxView       ctx,
    AlltoallConfig const&  alltoall_config
) {
    Edge const max_input_edge = input_range.size() == 0u ? Edge{VID_UNDEFINED, VID_UNDEFINED}
                                                        : Edge{input_range.end() - 1u, VID_MAX};
    VertexLocator const input_locator{max_input_edge, kamping::comm_world()};

    auto generate = [&](std::size_t index) {
        return mst_edges[index];
    };
    auto get_destination = [&](std::size_t index) {
        auto const& edge = mst_edges[index];
        auto const  rank = input_locator.get_pe(edge.get_src(), edge.get_dst());
        KASSERT(rank != mpi::NO_TARGET_RANK, "no input rank holds the source of mst edge " << edge);
        return rank;
    };
    auto [s_buffer, s_counts, s_displs] =
        kamsta::mpi::prepare_send_buf(mst_edges.size(), generate, get_destination, ctx.num_threads(), ctx.comm());
    auto const recv = dispatch_alltoallv(alltoall_config, ctx, s_buffer, s_counts, s_displs);
    return std::vector<WEdge>(recv.begin(), recv.end());
}

} // namespace kamsta
