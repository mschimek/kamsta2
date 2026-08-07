#pragma once

#include <cstdint>
#include <numeric>

namespace mst::benchmark {

template <typename Edges>
auto accumulate_edge_weights(Edges const& edges) -> std::uint64_t {
    return std::accumulate(edges.begin(), edges.end(), std::uint64_t{0u}, [](std::uint64_t sum, auto const& edge) {
        return static_cast<std::uint64_t>(sum + edge.get_weight());
    });
}

} // namespace mst::benchmark
