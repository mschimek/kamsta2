#pragma once

#include <vector>

#include "kamsta/definitions.hpp"

namespace mst::benchmark {

/// Reference check against kamsta's own Kruskal. Supplied to run_experiments as its Verifier.
bool check_result(std::vector<kamsta::WEdge> const& mst_edges, std::vector<kamsta::WEdge> const& input_edges);

} // namespace mst::benchmark
