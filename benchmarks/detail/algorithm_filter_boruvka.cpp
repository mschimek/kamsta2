#include "./algorithm.hpp"

#include "kamsta/algorithms/filter_boruvka.hpp"
void FilterBoruvka::run() {
  mst_edges_ =
      kamsta::filter_boruvka(params_.algo_params, std::move(input_edges_));
}
