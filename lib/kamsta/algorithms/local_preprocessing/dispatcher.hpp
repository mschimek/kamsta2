#pragma once

#include "kamsta/algorithms/local_preprocessing/local_edge_statistics.hpp"
#include "kamsta/algorithms/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"
#include <kamping/measurements/counter.hpp>

namespace kamsta {
/// @brief Applies the configured local reduction to \param edges in place. Returns the prefix of
/// \param edges holding the remaining edges, plus the locally computed mst edges.
inline std::pair<std::span<WEdge>, default_init_vector<WEdge>>
preprocessing_inplace(AlgoParameters const &algo_params, std::span<WEdge> edges,
                      mpi::CommCtxView ctx) {
  using namespace kamping::measurements;
  auto report_number_mst_edges = [](std::size_t num) {
    auto const agg_ops = {GlobalAggregationMode::sum,
                          GlobalAggregationMode::max,
                          GlobalAggregationMode::min};
    counter().append("locally_computed_mst_edges",
                     static_cast<std::int64_t>(num), agg_ops);
  };
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt ::runtime("graph input: {}"),
                      edges);
  default_init_vector<WEdge> mst_edges;
  if (algo_params.local_reduction_level == LocalReductionLevel::none) {
    report_number_mst_edges(0u);
    return std::make_pair(edges, std::move(mst_edges));
  }
  EdgeView<WEdge> edge_view(std::span<WEdge const>{edges}, false);
  // execute local preprocessing only if the graph is sufficiently local
  auto const edge_stats = compute_edge_stats(
      edge_view.edges().size(), edge_view.get_num_strictly_contained_edges());
  if (edge_stats.local_edge_ratio() <
      algo_params.local_reduction_edge_threshold) {
    report_number_mst_edges(0u);
    return std::make_pair(edges, std::move(mst_edges));
  }

  switch (algo_params.local_reduction_level) {
  case kamsta::LocalReductionLevel::local_edge_reduction: {
    // edges = discard_local_non_mst_edges(edge_view);
    break;
  }
  case kamsta::LocalReductionLevel::local_contraction: {
    auto vertex_range = edge_view.vertex_range();
    // edges is contracted in place, only its prefix remains
    auto [remaining_edges, local_mst_edges] = local_vertex_contraction(
        edges, vertex_range, algo_params.filtering_in_local_reduction, ctx,
        algo_params.alltoall_config, algo_params.duplicate_removal,
        algo_params.duplicate_removal_target_set_size);
    edges = remaining_edges;
    mst_edges = std::move(local_mst_edges);
    break;
  }
  case kamsta::LocalReductionLevel::local_contraction_then_kruskal: {
    // auto vertex_range = edge_view.vertex_range();
    // edges = local_vertex_contraction(
    //     std::move(edges), vertex_range, mst_edge_ids,
    //     algo_params.filtering_in_local_reduction, comm);
    // edge_view = EdgeView<WEdgeId>(std::span{edges}, false);
    // edges = discard_local_non_mst_edges(edge_view);
    break;
  }
  case kamsta::LocalReductionLevel::none: {
    break;
  }
  default:
    break;
  }
  report_number_mst_edges(mst_edges.size());
  return std::make_pair(edges, std::move(mst_edges));
}
} // namespace kamsta
