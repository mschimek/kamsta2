#pragma once

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"

#include <vector>

namespace kamsta {
struct BoruvkaResult {
  std::vector<WEdge> mst_edges;
  default_init_vector<GlobalEdgeId> mst_edge_ids;
};

std::vector<WEdge> boruvka(AlgoParameters const &algo_params,
                           std::vector<WEdge> &&edges);

BoruvkaResult boruvka_debug(AlgoParameters const &algo_params,
                            std::vector<WEdge> &&edges);

std::vector<WEdge> filter_boruvka(AlgoParameters const &algo_params,
                                  std::vector<WEdge> &&edges);

BoruvkaResult filter_boruvka_debug(AlgoParameters const &algo_params,
                                   std::vector<WEdge> &&edges);
} // namespace kamsta
