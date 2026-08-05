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
  VertexLookupTable(VId compactified_begin, Graph const &graph,
                    Comm const &comm)
      : begin_owned_compatified_id_{compactified_begin},
        num_owned_vertices_(graph.num_owned_vertices()) {
    compactified_to_original_.resize(num_owned_vertices_);
    parallel_for(0u, num_owned_vertices_, [&](std::size_t i) {
      compactified_to_original_[i] = graph.get_global_id(
          static_cast<LocalVId>(i + !graph.owns_min_vertex()));
    });
    compactified_to_original_ =
        comm.allgatherv(kamping::send_buf(compactified_to_original_));
  }
  VId get_original(VId compactified_id) const {
    return compactified_to_original_[compactified_id];
  }
  VId begin_owned_compactified_id() const {
    return begin_owned_compatified_id_;
  }
  std::size_t num_owned_vertices() const { return num_owned_vertices_; }

private:
  VId begin_owned_compatified_id_;
  std::size_t num_owned_vertices_;
  default_init_vector<VId> compactified_to_original_;
};

class CompactVertices {
public:
  template <typename Graph>
  static auto execute(Graph &graph, mpi::CommCtxView ctx,
                      AlltoallConfig const &alltoall_config) {
    using namespace kamping;
    std::size_t const num_owned_vertices = graph.num_owned_vertices();
    std::size_t const prefix = ctx.comm().exscan_single(
        send_buf(num_owned_vertices), op(std::plus<>{}),
        values_on_rank_0(0ull));

    bool const owns_min_vertex = graph.owns_min_vertex();
    std::size_t const adjusted_prefix = [&]() {
      // if min vertex is not owned, e.g., we have PE_0=[0,1,2], PE_1=[2,3,4],
      // then PE 1 needs to decrement the prefix by one to assign its v_min to
      // the same value as v_max on PE 0
      if (owns_min_vertex) {
        return prefix;
      } else {
        return prefix - 1u;
      }
    }();
    default_init_vector<VId> compact_local_names(graph.local_n());
    parallel_init(compact_local_names,
                  [&](std::size_t index) { return adjusted_prefix + index; });
    VertexLookupTable lookup_table(prefix, graph, ctx.comm());

    auto remote_vertex_names =
        ExchangeVertexNames{graph, ctx, alltoall_config}.execute(
            compact_local_names);
    edge_processing::rename_edges(std::span{graph.edges()},
                                  graph.local_vertex_handler(),
                                  compact_local_names, remote_vertex_names);
    graph.edges() =
        edge_processing::remove_self_loops(std::move(graph.edges()));
    // std::size_t num_compact_vertices =
    //     comm.allreduce_single(send_buf(num_owned_vertices),
    //     op(std::plus<>{}));
    return lookup_table;
  }
};
} // namespace kamsta
