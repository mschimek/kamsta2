#pragma once

#include <span>

#include "kamsta/algorithms/local_preprocessing/boruvka_data_handling.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "spdlog/spdlog.h"

namespace kamsta {
namespace local_boruvka {

inline bool is_unbalanced(std::size_t num_edges, std::size_t num_light_edges) {
  const std::int64_t difference =
      std::abs(std::int64_t(num_edges) - std::int64_t(num_light_edges));
  const double ratio =
      static_cast<double>(difference) / static_cast<double>(num_edges);
  return std::abs(0.5 - ratio) > 0.4;
}

template <typename EdgeType>
Weight get_pivot(std::span<EdgeType> edges, double balance_ratio = 0.25) {
  if (edges.size() == 0) {
    return 1;
  }
  if (edges.size() <= 2) {
    return edges[0].get_weight();
  }
  std::mt19937 gen(0u);
  std::uniform_int_distribution<std::size_t> distrib(0u, edges.size() - 1u);
  const std::size_t num_samples =
      32u * static_cast<std::size_t>(std::ceil(std::log2(edges.size())));
  std::vector<EdgeType> samples(num_samples);
  for (std::size_t i = 0; i < num_samples; ++i) {
    samples[i] = edges[distrib(gen)];
  }
  std::sort(samples.begin(), samples.end(), WeightOrder<EdgeType>{});
  std::size_t const sample_idx = static_cast<std::size_t>(
      static_cast<double>(num_samples) * balance_ratio);
  return samples[sample_idx].get_weight();
}

template <typename EdgeType>
auto partition(std::span<EdgeType> edges, double balance_ratio = 0.25) {
  Weight pivot = get_pivot(edges, balance_ratio);
  const auto is_light = [&](const auto &edge) noexcept {
    return edge.get_weight() <= pivot;
  };
  const std::size_t num_edges = edges.size();
  const std::size_t num_light_edges = parlay::count_if(edges, is_light);
  KASSERT(num_light_edges <= num_edges);
  if (is_unbalanced(num_edges, num_light_edges)) {
    return std::make_tuple(std::span<EdgeType>{}, std::span<EdgeType>{}, false,
                           Weight{0});
  }
  std::span<EdgeType> light_range = edges.first(num_light_edges);
  std::span<EdgeType> heavy_range = edges.subspan(num_light_edges);
  default_init_vector<EdgeType> light_edges(num_light_edges);
  default_init_vector<EdgeType> heavy_edges(edges.size() - num_light_edges);
  parlay::filter_into_uninitialized(edges, light_edges, is_light);
  parlay::filter_into_uninitialized(edges, heavy_edges, std::not_fn(is_light));
  parallel_for(0, heavy_edges.size(),
               [&](std::size_t i) { heavy_range[i] = heavy_edges[i]; });
  parallel_for(0, light_edges.size(),
               [&](std::size_t i) { light_range[i] = light_edges[i]; });

  return std::make_tuple(light_range, heavy_range, true, pivot);
}

template <typename EdgeType>
std::span<EdgeType> filter(std::span<EdgeType> edges,
                           std::span<std::atomic<VId>> parents,
                           VertexRange vertex_range, Weight pivot) {
  auto vertex_normalizer = [&](VId v) {
    return vertex_range.to_local_index(v);
  };
  // spdlog::get("gather")->debug("range: {}", vertex_range);
  // spdlog::get("gather")->debug("edges: {}", vertex_range);
  // spdlog::get("gather")->debug("parents: {}", parents);
  parallel_for(0, edges.size(), [&](size_t i) {
    auto &e = edges[i];
    const VId u = vertex_normalizer(e.get_src());
    const VId v = vertex_normalizer(e.get_dst());
    const bool is_light = e.get_weight() <= pivot; // will be filtered out
    const VId new_u =
        is_light ? VId{0u} : parents[u].load(std::memory_order_relaxed);
    const VId new_v =
        is_light ? VId{0u} : parents[v].load(std::memory_order_relaxed);
    e.set_src(new_u);
    e.set_dst(new_v);
  });
  auto is_self_loop = [](const auto &edge) noexcept {
    return edge.get_dst() == edge.get_src();
  };
  auto filtered_edges = parlay::filter(edges, std::not_fn(is_self_loop));
  parallel_for(0, filtered_edges.size(),
               [&](std::size_t i) { edges[i] = filtered_edges[i]; });
  return std::span(edges.data(), filtered_edges.size());
}

template <typename EdgeType>
void filter_boruvka_respecting_cutedges_rec(LocalBoruvkaData &data,
                                            EdgeData<EdgeType> &edge_data,
                                            BoruvkaResult &result,
                                            VertexRange const &vertex_range) {
  
  spdlog::get("root")->critical("initial_n: {} edge_data: {}", data.get_initial_n(), edge_data.edges().size());
  if (edge_data.edges().size() < 3 * data.get_initial_n()) {
    data.reset();
    return boruvka_respecting_cutedges(data, edge_data, result, vertex_range);
  }

  auto [light_range, heavy_range, is_balanced, pivot] =
      partition(edge_data.edges());
  spdlog::get("root")->critical("light: {} heavy: {}", light_range.size(), heavy_range.size());

  // spdlog::get("gather")->debug("pivot: {}", pivot);
  // spdlog::get("gather")->debug("light edges: {}", light_range);
  // spdlog::get("gather")->debug("heavy edges: {}", heavy_range);
  // spdlog::get("gather")->debug("is balanced: {}", is_balanced);
  if (!is_balanced) {
    data.reset();
    return boruvka_respecting_cutedges(data, edge_data, result, vertex_range);
  }
  {
    EdgeData<EdgeType> light_edges_data(light_range);
    data.reset();
    filter_boruvka_respecting_cutedges_rec(data, light_edges_data, result,
                                           vertex_range);
  }
  {
    heavy_range = filter(heavy_range, data.parents(), vertex_range, pivot);

    spdlog::get("root")->critical("after filter: heavy: {}", heavy_range.size());
    EdgeData<EdgeType> heavy_edges_data(heavy_range);
    data.reset();
    boruvka_respecting_cutedges(data, heavy_edges_data, result, vertex_range);
  }
}

template <typename EdgeType>
default_init_vector<GlobalEdgeId> filter_boruvka_respecting_cutedges(
    std::span<EdgeType> local_edges_, VertexRange const &vertex_range,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights_,
    std::span<std::atomic<VId>> parents_) {
  size_t m = local_edges_.size();
  size_t n = vertex_range.size();

  // spdlog::get("gather")->critical("edges initial: {}", local_edges_);
  [[maybe_unused]] size_t const m_initial = m;
  [[maybe_unused]] size_t const n_initial = n;
  local_boruvka::LocalBoruvkaData data(n_initial, vertex_range, parents_,
                                       min_cut_weights_);
  local_boruvka::EdgeData edge_data(local_edges_);
  local_boruvka::BoruvkaResult result(n_initial);
  filter_boruvka_respecting_cutedges_rec(data, edge_data, result, vertex_range);

  auto mst_edge_ids = std::move(result.underlying_storage());
  mst_edge_ids.resize(result.size());
  return mst_edge_ids;
}
} // namespace local_boruvka

} // namespace kamsta
