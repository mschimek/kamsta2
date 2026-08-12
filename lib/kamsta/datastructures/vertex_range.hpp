#pragma once

#include <kassert/kassert.hpp>

#include "kamsta/datastructures/utils.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"

namespace kamsta {

class VertexRange {
public:
    VertexRange() : _begin{VID_UNDEFINED}, _end{VID_UNDEFINED} {}
    VertexRange(VId begin, VId end) : _begin{begin}, _end{end} {}
    template <typename EdgeType>
    VertexRange(std::span<EdgeType const> edges, bool is_sorted = false) : _begin{VID_UNDEFINED},
                                                                           _end{VID_UNDEFINED} {
        if (!edges.empty()) {
            auto min_it = edges.begin();
            auto max_it = std::prev(edges.end());
            if (!is_sorted) {
                std::tie(min_it, max_it) = find_min_max(edges);
            } else {
                KASSERT(std::is_sorted(edges.begin(), edges.end(), SrcDstOrder<EdgeType>{}));
            }
            KASSERT(min_it != edges.end());
            KASSERT(max_it != edges.end());
            _begin = min_it->get_src();
            _end   = max_it->get_src() + 1;
        }
    }
    [[nodiscard]] auto begin() const -> VId {
        return _begin;
    }
    [[nodiscard]] auto end() const -> VId {
        return _end;
    }
    [[nodiscard]] auto size() const -> std::size_t {
        return _end - _begin;
    }
    [[nodiscard]] auto is_contained(VId v) const -> bool {
        return (begin() <= v) && (v < end());
    }
    template <typename Edge>
    auto is_contained(Edge const& edge) const -> bool {
        return is_contained(edge.get_src()) && is_contained(edge.get_dst());
    }
    [[nodiscard]] auto is_strictly_contained(VId v) const -> bool {
        return ((begin() < v) && ((v + 1) < end()));
    }
    template <typename Edge>
    auto is_strictly_contained(Edge const& edge) const -> bool {
        return is_strictly_contained(edge.get_src()) && is_strictly_contained(edge.get_dst());
    }
    [[nodiscard]] auto to_local_index(VId v) const -> VId {
        KASSERT(is_contained(v), "vertex " << v << " is not contained in range [" << begin() << ", " << end() << "]");
        return v - begin();
    }
    [[nodiscard]] auto to_global_index(LocalVId v) const -> VId {
        return v + begin();
    }

    friend auto operator<<(std::ostream& out, VertexRange const& range) -> std::ostream& {
        return out << "[" << range.begin() << ", " << range.end() << ")";
    }

private:
    VId _begin;
    VId _end;
};
} // namespace kamsta
