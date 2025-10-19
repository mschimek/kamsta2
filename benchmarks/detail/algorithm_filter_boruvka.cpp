#include "./algorithm.hpp"

#include "kamsta/algorithms/mst_algorithms.hpp"
void FilterBoruvka::run() {
  mst_edges_ =
      kamsta::filter_boruvka(params_.algo_params, std::move(input_edges_));
}
