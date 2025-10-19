#include "./algorithm.hpp"

#include "kamsta/algorithms/mst_algorithms.hpp"
void Boruvka::run() {
    mst_edges_ = kamsta::boruvka(params_.algo_params, std::move(input_edges_));
}

