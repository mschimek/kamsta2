#include "detail/algorithm.hpp"

#include "kamsta/algorithms/dense_mst_algorithms/repeated_merging.hpp"

namespace mst::benchmark {

void RepeatedMerging::run() {
    mst_edges_ = kamsta::repeated_merging(config_.algo_params, std::move(input_edges_));
}

} // namespace mst::benchmark
