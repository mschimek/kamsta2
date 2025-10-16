#pragma once

#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_edge_statistics.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {
inline std::pair<default_init_vector<WEdgeId>,
                 default_init_vector<GlobalEdgeId>>
preprocessing(AlgoParameters const &algo_params,
              default_init_vector<WEdgeId> edges,
              mpi::MultithreadComm const &comm) {

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt ::runtime("graph input: {}"),
                      edges);
  default_init_vector<GlobalEdgeId> mst_edge_ids;
  if (algo_params.local_reduction_level == LocalReductionLevel::none) {
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }

  EdgeView<WEdgeId> edge_view(std::span{edges}, false);
  // execute local preprocessing only if the graph is sufficiently local
  auto const edge_stats = compute_edge_stats(
      edge_view.edges().size(), edge_view.get_num_strictly_contained_edges());
  if (edge_stats.local_edge_ratio() <
      algo_params.local_reduction_edge_threshold) {
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }

  switch (algo_params.local_reduction_level) {
  case kamsta::LocalReductionLevel::local_edge_reduction: {
    return std::make_pair(discard_local_non_mst_edges(edge_view),
                          std::move(mst_edge_ids));
  }
  case kamsta::LocalReductionLevel::local_contraction: {
    auto res = local_vertex_contraction(
        std::move(edges), edge_view.vertex_range(), mst_edge_ids, comm);
    return std::make_pair(std::move(res), std::move(mst_edge_ids));
  }
  case kamsta::LocalReductionLevel::none: {
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }
  default:
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }
}
} // namespace kamsta
