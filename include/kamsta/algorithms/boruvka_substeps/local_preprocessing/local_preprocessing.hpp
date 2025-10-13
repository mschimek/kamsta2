#pragma once

#include <kamping/collectives/allreduce.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/misc.hpp"
#include "kamsta/datastructures/edge_view.hpp"

namespace kamsta {

struct EdgeStats {
  double local_edge_ratio() const {
    if (total_num_edges == 0) {
      return 0.0;
    }
    return static_cast<double>(total_num_surely_local_edges) /
           static_cast<double>(total_num_edges);
  }
  std::uint64_t total_num_surely_local_edges;
  std::uint64_t total_num_edges;
};

inline EdgeStats compute_edge_stats(std::uint64_t num_edges,
                             std::uint64_t num_surely_local_edges) {
  using namespace kamping;
  EdgeStats stats;
  stats.total_num_surely_local_edges = comm_world().allreduce_single(
      send_buf(num_surely_local_edges), op(std::plus{}));
  stats.total_num_edges =
      comm_world().allreduce_single(send_buf(num_edges), op(std::plus{}));
  return stats;
}

/// @brief Computes an MST based on the locally owned edges.
/// A locally owned edge is an edge (u,v) whose endpoints are surely unsplit,
/// i.e. v_min < u,v < v_max. We then compute an MST defined by the locally
/// owned of G and remove all non-MST edges of G. The remaining edges are sorted
/// by src,dst and then returned.
template <typename EdgeType>
default_init_vector<EdgeType>
discard_local_non_mst_edges(EdgeView<EdgeType> edges_view) {
  auto gather_root_logger = spdlog::get("gather");
  auto edges = edges_view.edges();
  auto vertex_range = edges_view.vertex_range();
  GlobalEdgeId const first_edge_id =
      edges.empty() ? GLOBAL_EDGEID_UNDEFINED : edges.front().get_edge_id();

  // extract local edges
  std::size_t const num_local_edges =
      edges_view.get_num_strictly_contained_edges();
  default_init_vector<EdgeType> local_edges(num_local_edges);
  parlay::filter_into_uninitialized(edges, local_edges, [&](const auto &edge) {
    return vertex_range.is_strictly_contained(edge);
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
        return !vertex_range.is_strictly_contained(edge);
      });

  SPDLOG_LOGGER_INFO(gather_root_logger, "mst_edge_ids: {}", mst_edge_ids);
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
  SPDLOG_LOGGER_INFO(gather_root_logger, "surviving edges: {}",
                     surviving_edges);
  ips4o::parallel::sort(surviving_edges.begin(), surviving_edges.end(),
                        SrcDstOrder<EdgeType>{});
  SPDLOG_LOGGER_INFO(gather_root_logger, "num non local edges: {}",
                     num_non_local_edges);
  return surviving_edges;
}
} // namespace kamsta
