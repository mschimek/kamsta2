#pragma once

#include <kamping/collectives/allreduce.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/misc.hpp"

namespace kamsta {

template <typename Edges> double count_surely_local_edges(Edges const &edges) {
  VertexRange const vertex_range(edges, false);
  return parlay::count_if(edges, [&](auto const &edge) {
    return local_preprocessing::is_surely_local(edge, vertex_range);
  });
}

template <typename Edges>
double compute_local_edge_ratio(Edges const &edges,
                                std::size_t num_local_edges) {
  using namespace kamping;
  std::size_t const total_num_local_edges =
      comm_world().allreduce_single(send_buf(num_local_edges), op(std::plus{}));
  std::size_t const total_num_edges =
      comm_world().allreduce_single(send_buf(edges.size()), op(std::plus{}));

  return static_cast<double>(total_num_local_edges) /
         static_cast<double>(total_num_edges);
}

/// @brief Computes an MST based on the locally owned edges.
template <typename EdgeType>
default_init_vector<EdgeType>
discard_local_non_mst_edges(std::span<EdgeType const> edges) {
  auto gather_root_logger = spdlog::get("gather-root");
  VertexRange vertex_range(edges,
                           false); // check whether edges are usually sorted
  GlobalEdgeId const first_edge_id =
      edges.empty() ? GLOBAL_EDGEID_UNDEFINED : edges.front().get_edge_id();

  // extract local edges
  std::size_t num_local_edges = count_surely_local_edges(edges);
  default_init_vector<EdgeType> local_edges(num_local_edges);
  parlay::filter_into_uninitialized(edges, local_edges, [&](const auto &edge) {
    return local_preprocessing::is_surely_local(edge, vertex_range);
  });

  auto get_mst_id = [](auto const &edge) { return edge.get_edge_id(); };
  auto mst_edge_ids = internal::local_kruskal(
      std::span{local_edges}, get_mst_id, WeightSrcDstOrder<EdgeType>{});
  ips4o::parallel::sort(mst_edge_ids.begin(), mst_edge_ids.end());

  std::size_t num_surviving_local_edges = mst_edge_ids.size();
  std::size_t num_surviving_edges =
      edges.size() - num_local_edges + num_surviving_local_edges * 2;
  KASSERT(num_surviving_edges <= edges.size());
  default_init_vector<EdgeType> surviving_edges(num_surviving_edges);

  std::size_t const num_non_local_edges = parlay::filter_into_uninitialized(
      edges, surviving_edges, [&](const auto &edge) {
        return !local_preprocessing::is_surely_local(edge, vertex_range);
      });

  gather_root_logger->info("mst_edge_ids: {}", mst_edge_ids);
  parallel_for(0u, mst_edge_ids.size(), [&](std::size_t i) {
    std::size_t const edge_index = mst_edge_ids[i] - first_edge_id;
    KASSERT(edge_index < edges.size());
    auto const &edge = edges[edge_index];
    surviving_edges[num_non_local_edges + 2u * i] = edge;
    auto flipped = edge;
    flipped.set_src(edge.get_dst());
    flipped.set_dst(edge.get_src());
    flipped.set_weight_and_edge_id(edge.get_weight(), edge.get_edge_id());
    surviving_edges[num_non_local_edges + 2u * i + 1u] = flipped;
  });
  gather_root_logger->info("surviving edges: {}", surviving_edges);
  ips4o::parallel::sort(surviving_edges.begin(), surviving_edges.end(),
                        SrcDstOrder<EdgeType>{});
  gather_root_logger->info("num non local edges: {}", num_non_local_edges);
  return surviving_edges;
}
// parlay::hashtable<parlay::hash_numeric<VId>> ids(
//     static_cast<std::size_t>(static_cast<double>(mst_edge_ids.size()) * 1.1),
//     parlay::hash_numeric<VId>{}
//);

// parallel_for(0, mst_edge_ids.size(), [&](std::size_t i) {
// ids.insert(mst_edge_ids[i]); }); std::size_t        mst_edges     =
// parlay::count_if(compact_edges.local_edges(), [&](auto const& edge) {
//     return edge.get_edge_id() == ids.find(edge.get_edge_id());
// });
// default_init_vector<EdgeType> reduced_edges((mst_edges.size() * 2ull) +
//                   renamed_non_local_edges.size());

// return default_init_vector<EdgeType>{};
// }
} // namespace kamsta
