#include "detail/algorithm.hpp"

namespace mst::benchmark {

void KamstaAlgorithm::process_input(std::vector<kamsta::WEdge> edges) {
    input_edges_ = std::move(edges);
}

} // namespace mst::benchmark
