#pragma once

#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"

namespace kamsta {

template <typename EdgeType>
class EdgeView {
public:
    EdgeView(std::span<EdgeType const> edges, bool is_sorted = false)
        : _edges{edges},
          _range{_edges, is_sorted},
          _is_sorted{is_sorted} {}
    EdgeView(std::span<EdgeType const> edges, VertexRange const& vertex_range, bool is_sorted = false)
        : _edges{edges},
          _range{vertex_range},
          _is_sorted{is_sorted} {}

    auto vertex_range() const -> VertexRange {
        return _range;
    }
    auto edges() const -> std::span<EdgeType const> {
        return _edges;
    }
    auto is_sorted() const -> bool {
        return _is_sorted;
    }
    auto get_num_strictly_contained_edges() const -> std::uint64_t {
        if (!_num_strictly_contained_edges) {
            _num_strictly_contained_edges =
                parlay::count_if(_edges, [&](auto const& edge) { return _range.is_strictly_contained(edge); });
        }
        return _num_strictly_contained_edges.value();
    }

private:
    std::span<EdgeType const>            _edges;
    VertexRange                          _range;
    bool                                 _is_sorted;
    mutable std::optional<std::uint64_t> _num_strictly_contained_edges;
};

} // namespace kamsta
