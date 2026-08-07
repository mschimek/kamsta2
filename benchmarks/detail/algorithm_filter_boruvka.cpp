#include "detail/algorithm.hpp"

#include "kamsta/algorithms/mst_algorithms.hpp"

namespace mst::benchmark {

void FilterBoruvka::run() {
    mst_edges_ = kamsta::filter_boruvka(config_.algo_params, std::move(input_edges_));
}

void FilterBoruvkaDebug::run() {
    auto result   = kamsta::filter_boruvka_debug(config_.algo_params, std::move(input_edges_));
    mst_edges_    = std::move(result.mst_edges);
    mst_edge_ids_ = std::move(result.mst_edge_ids);
}

} // namespace mst::benchmark
