#pragma once

#include "kamsta/datastructures/utils.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include <kassert/kassert.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <parlay/primitives.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

namespace kamsta {

class VertexRange {
public:
  VertexRange() : _begin{VID_UNDEFINED}, _end{VID_UNDEFINED} {}
  VertexRange(VId begin, VId end) : _begin{begin}, _end{end} {}
  template <typename EdgeType>
  VertexRange(std::span<EdgeType const> edges, bool is_sorted = false)
      : _begin{VID_UNDEFINED}, _end{VID_UNDEFINED} {
    if (!edges.empty()) {
      auto min_it = edges.begin();
      auto max_it = std::prev(edges.end());
      if (!is_sorted) {
        std::tie(min_it, max_it) = find_min_max(edges);
      } else {
        KASSERT(std::is_sorted(edges.begin(), edges.end(),
                               SrcDstOrder<EdgeType>{}));
      }
      KASSERT(min_it != edges.end());
      KASSERT(max_it != edges.end());
      _begin = min_it->get_src();
      _end = max_it->get_src() + 1;
    }
  }
  VId begin() const { return _begin; }
  VId end() const { return _end; }
  std::size_t size() const { return _end - _begin; }
  bool is_contained(VId v) const { return (begin() <= v) && (v < end()); }
  bool is_strictly_contained(VId v) const {
    return ((begin() < v) && ((v + 1) < end()));
  }
  template <typename Edge> bool is_strictly_contained(Edge const &e) const {
    return is_strictly_contained(e.get_src()) &&
           is_strictly_contained(e.get_dst());
  }
  VId to_local_index(VId v) const {
    KASSERT(is_contained(v));
    return v - begin();
  }

  friend std::ostream &operator<<(std::ostream &out, VertexRange const &range) {
    return out << "[" << range.begin() << ", " << range.end() << ")";
  }

private:
private:
  VId _begin;
  VId _end;
};
} // namespace kamsta
