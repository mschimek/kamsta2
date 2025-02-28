#pragma once

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <parlay/primitives.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"

namespace kamsta {
template <typename Container>
inline auto find_min_max(Container const& edges) {
    using EdgeType = typename Container::value_type;
    if (edges.empty()) {
        return std::make_pair(edges.end(), edges.end());
    }
    auto comp = SrcDstWeightOrder<EdgeType>{};
    return parlay::minmax_element(edges, [&](EdgeType const& lhs, EdgeType const& rhs) { return comp(lhs, rhs); });
}
} // namespace kamsta
