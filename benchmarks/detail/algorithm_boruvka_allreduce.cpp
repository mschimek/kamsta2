#include "detail/algorithm.hpp"

#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"

namespace mst::benchmark {

void BoruvkaAllreduce::run() {
    mst_edges_ = kamsta::dense_boruvka_allreduce(config_.algo_params, std::move(input_edges_));
}

} // namespace mst::benchmark
