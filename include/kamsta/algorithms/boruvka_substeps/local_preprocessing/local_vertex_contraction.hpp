#pragma once

#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_reduction_boruvka.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include <kamping/measurements/timer.hpp>

namespace kamsta {

namespace min_cut_weight {
template <typename Comp>
void write_min(std::atomic<EdgeIdWeight> &a, EdgeIdWeight const &new_a,
               Comp &&comp = Comp{}) {
  static_assert(std::atomic<EdgeIdWeight>::is_always_lock_free);
  auto curr = a.load();
  while (comp(new_a, curr) &&
         !a.compare_exchange_weak(curr, new_a, std::memory_order_relaxed)) {
  }
}
} // namespace min_cut_weight

template <typename EdgeType>
default_init_vector<std::atomic<EdgeIdWeight>>
compute_min_cut_weights(EdgeView<EdgeType> edgeview) {
  const auto comp = [](const EdgeIdWeight &lhs, const EdgeIdWeight &rhs) {
    return std::tie(lhs.weight, lhs.edge_id) <
           std::tie(rhs.weight, rhs.edge_id);
  };
  auto const &range = edgeview.vertex_range();
  auto const &edges = edgeview.edges();
  default_init_vector<std::atomic<EdgeIdWeight>> min_cut_weights(range.size());
  parallel_for(0, range.size(), [&](size_t i) {
    min_cut_weights[i] = EdgeIdWeight{LOCAL_EDGEID_UNDEFINED, WEIGHT_MAX};
  });

  auto normalize = [&](VId v) { return range.to_local_index(v); };

  parallel_for(0, edges.size(), [&](std::size_t i) {
    const auto &edge = edges[i];
    if (range.is_strictly_contained(edge))
      return;
    const LocalEdgeId e_id = i;
    const EdgeIdWeight id_weight{e_id, edge.get_weight()};
    min_cut_weight::write_min(min_cut_weights[normalize(edge.get_src())],
                              id_weight, comp);
  });
  return min_cut_weights;
}

template <typename EdgeType>
auto get_relevant_local_edges(
    EdgeView<EdgeType> view,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights) {
  auto const &range = view.vertex_range();
  auto normalize = [&](VId v) { return range.to_local_index(v); };
  auto local_relevant_edges =
      parlay::filter(view.edges(), [&](auto const &edge) {
        if (!range.is_strictly_contained(edge) ||
            (edge.get_src() > edge.get_dst())) {
          return false;
        }
        const auto w = edge.get_weight();
        const bool is_heavier_than_cut_edge_src =
            min_cut_weights[normalize(edge.get_src())]
                .load(std::memory_order::relaxed)
                .weight < w;
        const bool is_heavier_than_cut_edge_dst =
            min_cut_weights[normalize(edge.get_dst())]
                .load(std::memory_order::relaxed)
                .weight < w;
        const bool is_not_heavier_than_cut_edges =
            !is_heavier_than_cut_edge_src || !is_heavier_than_cut_edge_dst;
        return is_not_heavier_than_cut_edges;
      });
  return local_relevant_edges;
}

template <typename EdgeType>
default_init_vector<EdgeType>
local_vertex_contraction(EdgeView<EdgeType> edge_view,
                         default_init_vector<GlobalEdgeId> &mst_edges) {
  using namespace kamping::measurements;

  timer().synchronize_and_start("local_vertex_contraction_preprocessing");
  auto min_cut_weights = compute_min_cut_weights(edge_view);
  auto relevant_local_edges =
      get_relevant_local_edges(edge_view, std::span{min_cut_weights});
  timer().stop_and_append();
  timer().synchronize_and_start("local_vertex_contraction_boruvka");
  timer().stop_and_append();
  return default_init_vector<EdgeType>{};
}

} // namespace kamsta
