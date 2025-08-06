#pragma once

#include <kamping/collectives/exscan.hpp>

#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"

namespace kamsta {

class CompactVertices {
public:
  template <typename Graph, typename Communicator>
  static std::size_t execute(Graph &graph, Communicator const &comm) {
    using namespace kamping;
    std::size_t const num_owned_vertices = graph.num_owned_vertices();
    std::size_t const prefix =
        comm.exscan_single(send_buf(num_owned_vertices), op(std::plus<>{}),
                           values_on_rank_0(0ull));

    std::size_t const adjusted_prefix = [&]() {
      // if min vertex is not owned, e.g., we have PE_0=[0,1,2], PE_1=[2,3,4],
      // then PE 1 needs to decrement the prefix by one to assign its v_min to
      // the same value as v_max on PE 0
      if (graph.owns_min_vertex()) {
        return prefix;
      } else {
        return prefix - 1u;
      }
    }();
    default_init_vector<VId> compact_local_names(graph.local_n());
    parallel_init(compact_local_names,
                  [&](std::size_t index) { return adjusted_prefix + index; });

    auto remote_vertex_names =
        ExchangeVertexNames{graph, comm}.execute(compact_local_names);
    EdgeProcessor edge_processor{graph};
    edge_processor.rename_edges(compact_local_names, remote_vertex_names);
    edge_processor.remove_self_loops();
    return comm.allreduce_single(send_buf(num_owned_vertices),
                                 op(std::plus<>{}));
  }
};
} // namespace kamsta
