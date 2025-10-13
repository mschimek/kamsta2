#include "./algorithm.hpp"

#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"

void BoruvkaAllreduce::run() {
  mst_edges_ = kamsta::dense_boruvka_allreduce(params_.algo_params,
                                               std::move(input_edges_));
}
