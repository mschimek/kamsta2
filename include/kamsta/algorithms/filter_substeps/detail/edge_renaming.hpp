#pragma once

#include "algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <parlay/hash_table.h>
#include <parlay/primitives.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace kamsta::internal {
template <typename T> auto get_max_num_local_vertices(std::span<T> edges) {
  if (edges.empty()) {
    return 0ull;
  }
  const auto [min_it, max_it] = parlay::minmax_element(edges, SrcOrder<T>{});
  return (max_it->get_src() - min_it->get_src()) + 1ull;
}

inline std::size_t get_table_size(const std::size_t num_elements) {
  std::size_t min_size = 5'000;
  return std::max(min_size, ((num_elements + 10u) * 3u) / 2u);
}
template <typename T> auto get_src_vertices(std::span<T> edges) {
  const std::size_t num_local_vertices = get_max_num_local_vertices(edges);
  const std::size_t table_size = get_table_size(num_local_vertices);
  parlay::hashtable<parlay::hash_numeric<VId>> table(
      table_size, parlay::hash_numeric<VId>{});
  parallel_for(0, edges.size(), [&](const std::size_t &i) {
    auto &edge = edges[i];
    table.insert(edge.get_src());
  });
  auto entries = table.entries();
  return entries;
}

template <typename Graph>
static default_init_vector<VId>
flatten_vertex_parent_pairs(std::span<IndexValue<VId> const> vertex_parent_v,
                            Graph const &graph) {
  default_init_vector<VId> parents(graph.local_n());
  parallel_for(0, vertex_parent_v.size(), [&](const std::size_t &i) {
    auto const [v, parent] = vertex_parent_v[i];
    LocalVId const local_id = graph.get_local_id(v);
    KASSERT(local_id < graph.local_n());
    parents[graph.get_local_id(v)] = parent;
  });
  return parents;
}

} // namespace kamsta::internal
namespace kamsta {

template <typename EdgeType>
default_init_vector<EdgeType> rename_edges(
    default_init_vector<EdgeType> edges, ParentArray const &parent_array,
    mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> const &grid_comm) {

  constexpr bool compactify_vertices = false;
  DistributedGraph<WEdgeId, compactify_vertices> graph(std::move(edges));
  auto src_vertices = internal::get_src_vertices(std::span{graph.edges()});
  const auto v_parents = parent_array.get_parents(src_vertices);
  const auto vertex_representatives =
      internal::flatten_vertex_parent_pairs(v_parents, graph);
  auto remote_vertex_representatives =
      ExchangeVertexNames{graph, grid_comm.global_comm()}.execute(
          vertex_representatives);
  EdgeProcessor edge_processor{graph};
  edge_processor.rename_edges(vertex_representatives,
                              remote_vertex_representatives);
  edge_processor.remove_self_loops();
  return std::move(graph.edges());
}

} // namespace kamsta
