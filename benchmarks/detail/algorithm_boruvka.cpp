#include "./algorithm.hpp"

#include "kamsta/algorithms/mst_algorithms.hpp"
void Boruvka::run() {
  mst_edges_ = kamsta::boruvka(params_.algo_params, std::move(input_edges_));
}

void BoruvkaDebug::run() {
  auto result =
      kamsta::boruvka_debug(params_.algo_params, std::move(input_edges_));
  mst_edges_ = std::move(result.mst_edges);
  mst_edge_ids_ = std::move(result.mst_edge_ids);
}
