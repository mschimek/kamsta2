#pragma once

#include "kamsta/definitions.hpp"
#include <vector>

namespace mst::benchmark {
bool check_result(std::vector<kamsta::WEdge> const mst_edges,
                  std::vector<kamsta::WEdge> const &input_edges);
}
