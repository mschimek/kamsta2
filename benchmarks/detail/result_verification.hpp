#pragma once

#include "kamsta/definitions.hpp"
#include <vector>

namespace mst::benchmark {
bool check_result(std::vector<kamsta::WEdge> const mst_edges,
                  std::vector<kamsta::WEdge> const &input_edges);

bool check_mst_edge_ids(
    std::vector<
        std::optional<kamsta::default_init_vector<kamsta::GlobalEdgeId>>> const
        &mst_edges_ids_per_iter);
} // namespace mst::benchmark
