#include "./algorithm.hpp"

#include "kamsta/algorithms/base_mst_algorithms.hpp"

void GatheringKruskal::run() {
  mst_edges_ = kamsta::gather_mst(std::move(input_edges_));
}
