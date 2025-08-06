#pragma once

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <parlay/primitives.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"

namespace kamsta {

template <typename EdgeType> class EdgeView {
public:
  EdgeView(std::span<EdgeType const> edges, bool is_sorted = false)
      : _edges{edges}, _range{_edges, is_sorted}, _is_sorted{is_sorted} {}
  VertexRange vertex_range() const { return _range; }
  std::span<EdgeType const> edges() const { return _edges; }
  bool is_sorted() const { return _is_sorted; }
  std::uint64_t get_num_strictly_contained_edges() const {
    if (!_num_strictly_contained_edges) {
      _num_strictly_contained_edges =
          parlay::count_if(_edges, [&](auto const &edge) {
            return _range.is_strictly_contained(edge);
          });
    }
    return _num_strictly_contained_edges.value();
  }

private:
  std::span<EdgeType const> _edges;
  VertexRange _range;
  bool _is_sorted;
  mutable std::optional<std::uint64_t> _num_strictly_contained_edges;
};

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
