#pragma once

#include <kamping/collectives/allgather.hpp>
#include <kamping/collectives/exscan.hpp>

#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"

namespace kamsta {

class VertexLookupTable {
public:
    VertexLookupTable() = default;
    template <typename Graph, typename Comm>
    VertexLookupTable(VId compactified_begin, Graph const& graph, Comm const& comm)
        : begin_owned_compatified_id_{compactified_begin},
          num_owned_vertices_(graph.num_owned_vertices()) {
        compactified_to_original_.resize(num_owned_vertices_);
        parallel_for(0u, num_owned_vertices_, [&](std::size_t i) {
            compactified_to_original_[i] = graph.get_global_id(static_cast<LocalVId>(i + !graph.owns_min_vertex()));
        });
        compactified_to_original_ = comm.allgatherv(kamping::send_buf(compactified_to_original_));
    }
    VId get_original(VId compactified_id) const {
        return compactified_to_original_[compactified_id];
    }
    VId begin_owned_compactified_id() const {
        return begin_owned_compatified_id_;
    }
    std::size_t num_owned_vertices() const {
        return num_owned_vertices_;
    }

private:
    VId                      begin_owned_compatified_id_;
    std::size_t              num_owned_vertices_;
    default_init_vector<VId> compactified_to_original_;
};

struct CompactNameRange {
    /// id given to the rank's smallest vertex. Lies below \ref first_owned_id iff that vertex is
    /// shared with the preceding rank, which has already named it.
    VId first_local_id = VID_UNDEFINED;
    /// id given to the rank's smallest vertex that no preceding rank names, i.e. where the ids this
    /// rank contributes to the global numbering begin.
    VId first_owned_id = VID_UNDEFINED;
};

class CompactVertices {
public:
    template <typename Graph>
    static auto execute(Graph& graph, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config) {
        auto const [prefix, compact_local_names] = compute_compact_names(graph, ctx);
        VertexLookupTable lookup_table(prefix, graph, ctx.comm());
        rename(graph, compact_local_names, ctx, alltoall_config);
        return lookup_table;
    }

    template <typename Graph>
    static void
    execute_without_lookup_table(Graph& graph, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config) {
        auto const [prefix, compact_local_names] = compute_compact_names(graph, ctx);
        rename(graph, compact_local_names, ctx, alltoall_config);
    }

    static CompactNameRange
    compute_compact_name_range(std::size_t num_local_vertices, bool owns_min_vertex, mpi::CommCtxView ctx) {
        // a rank without vertices holds none it could share with its predecessor either
        bool const        shares_min_vertex  = !owns_min_vertex && num_local_vertices > 0u;
        std::size_t const num_owned_vertices = num_local_vertices - (shares_min_vertex ? 1u : 0u);
        VId const         first_owned_id     = ctx.comm().exscan_single(
            kamping::send_buf(num_owned_vertices),
            kamping::op(std::plus<>{}),
            kamping::values_on_rank_0(0ull)
        );
        if (num_local_vertices == 0u) {
            return CompactNameRange{};
        }
        // if the min vertex is not owned: e.g., PE_0=[0,1,2], PE_1=[2,3,4],
        // PE 1 starts one id below the ones it owns
        KASSERT(
            !(first_owned_id == 0u && shares_min_vertex),
            "nobody precedes the rank starting the global numbering, so it cannot share its "
            "smallest vertex - and the id below its first owned one does not exist"
        );
        VId const first_local_id = first_owned_id - (shares_min_vertex ? 1u : 0u);
        KASSERT(first_owned_id >= first_local_id, "a rank names at most the shared vertex below the ids it owns");
        return CompactNameRange{first_local_id, first_owned_id};
    }

private:
    template <typename Graph>
    static auto compute_compact_names(Graph const& graph, mpi::CommCtxView ctx)
        -> std::pair<VId, default_init_vector<VId>> {
        auto const               name_range = compute_compact_name_range(graph.local_n(), graph.owns_min_vertex(), ctx);
        default_init_vector<VId> compact_local_names(graph.local_n());
        parallel_init(compact_local_names, [&](std::size_t index) { return name_range.first_local_id + index; });
        // the lookup table covers the owned vertices only
        return std::pair{name_range.first_owned_id, std::move(compact_local_names)};
    }

    template <typename Graph>
    static void rename(
        Graph&                          graph,
        default_init_vector<VId> const& compact_local_names,
        mpi::CommCtxView                ctx,
        AlltoallConfig const&           alltoall_config
    ) {
        auto remote_vertex_names = ExchangeVertexNames{graph, ctx, alltoall_config}.execute(compact_local_names);
        edge_processing::rename_edges(
            std::span{graph.edges()},
            graph.local_vertex_handler(),
            compact_local_names,
            remote_vertex_names
        );
        graph.edges() = edge_processing::remove_self_loops(std::move(graph.edges()));
    }
};
} // namespace kamsta
