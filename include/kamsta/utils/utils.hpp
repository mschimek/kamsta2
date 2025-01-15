#pragma once

#include <numeric>

#include "kamsta/definitions.hpp"

namespace kamsta {

template <typename Edges>
VId get_maximum_vertex(Edges const& edges) {
    if (edges.empty()) {
        return kamsta::VID_UNDEFINED;
    }
    VId max_vertex = 0;
    for (auto const& edge: edges) {
        max_vertex = edge.get_src() > max_vertex ? edge.get_src() : max_vertex;
        max_vertex = edge.get_dst() > max_vertex ? edge.get_dst() : max_vertex;
    }
    return max_vertex;
}

template <typename Edges>
std::uint64_t accumulate_edge_weights(Edges const& edges) {
    return std::accumulate(edges.begin(), edges.end(), std::uint64_t{0u}, [](std::uint64_t sum, auto const& edge) {
        return static_cast<std::uint64_t>(sum + edge.get_weight());
    });
}

} // namespace kamsta

