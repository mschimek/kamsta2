#include "./algorithm.hpp"

#include "kamsta/algorithms/boruvka.hpp"
void Boruvka::run() {
    mst_edges_ = kamsta::boruvka(params_.algo_params, std::move(input_edges_));
}

