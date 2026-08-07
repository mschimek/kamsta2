#include "detail/algorithm.hpp"

#include "kamsta/algorithms/base_mst_algorithms.hpp"

namespace mst::benchmark {

void GatheringKruskal::run() {
    mst_edges_ = kamsta::gather_mst(std::move(input_edges_));
}

} // namespace mst::benchmark
