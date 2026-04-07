
#include "detail/algorithm.hpp"

#include <algorithm>

#include "kamsta/edge_comparators.hpp"

void KamstaAlgorithm::process_input(std::vector<kamsta::WEdge> edges) {
    input_edges_ = std::move(edges);
    std::ranges::sort(input_edges_, kamsta::SrcDstOrder<kamsta::WEdge>{});
}
