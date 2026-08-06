#pragma once

#include <vector>

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {
struct BoruvkaResult {
    std::vector<WEdge> mst_edges;
    /// positions in [0, m) with positional edge ids, endpoint pairs with packed ones
    default_init_vector<GlobalEdgeId> mst_edge_ids;
};

auto boruvka(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) -> std::vector<WEdge>;

auto boruvka_debug(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) -> BoruvkaResult;

std::vector<WEdge> filter_boruvka(AlgoParameters const& algo_params, std::vector<WEdge>&& edges);

BoruvkaResult filter_boruvka_debug(AlgoParameters const& algo_params, std::vector<WEdge>&& edges);
} // namespace kamsta
