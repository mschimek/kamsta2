#include "./algorithm.hpp"

#include "kamsta/edge_comparators.hpp"
#include <ips4o/ips4o.hpp>

void KamstaAlgorithm::process_input(std::vector<kamsta::WEdge> edges) {
  input_edges_ = std::move(edges);
  ips4o::parallel::sort(input_edges_.begin(), input_edges_.end(),
                        kamsta::SrcOrder<kamsta::WEdge>{});
}
