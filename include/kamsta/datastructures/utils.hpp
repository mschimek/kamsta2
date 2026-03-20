#pragma once

#include "kamsta/edge_comparators.hpp"

#include "kamsta/parlay/warnings_guard/primitives.hpp"

#include <span>

namespace kamsta {
template <typename Container> inline auto find_min_max(Container const &edges) {
  using EdgeType = typename Container::value_type;
  if (edges.empty()) {
    return std::make_pair(edges.end(), edges.end());
  }
  auto comp = SrcDstWeightOrder<EdgeType>{};
  return parlay::minmax_element(
      edges,
      [&](EdgeType const &lhs, EdgeType const &rhs) { return comp(lhs, rhs); });
}

} // namespace kamsta
