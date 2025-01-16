#pragma once

#include "kamsta/datastructures/distributed_graph_utils.hpp"
#include "kamsta/datastructures/vertex_locator.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {

class VertexRange {
public:
    VertexRange() : _begin{VID_UNDEFINED}, _end{VID_UNDEFINED} {}
    VertexRange(VId begin, VId end) : _begin{begin}, _end{end} {}
    VId begin() const {
        return _begin;
    }
    VId end() const {
        return _end;
    }
    std::size_t size() const {
        return _end - _begin;
    }
    bool contained_in_range(VId v) const {
        return _begin <= v && v < _end;
    }

private:
    VId _begin;
    VId _end;
};

template <typename EdgeType>
class DistributedGraph {
public:
    DistributedGraph(default_init_vector<EdgeType>&& edges) : _edges{std::move(edges)} {
        Edge min_edge{VID_UNDEFINED, VID_UNDEFINED};
        Edge max_edge{VID_UNDEFINED, VID_UNDEFINED};
        if (!_edges.empty()) {
            auto [min_it, max_it] = find_min_max(_edges);
            KASSERT(min_it != _edges.end());
            KASSERT(max_it != _edges.end());
            _vertex_range   = VertexRange{min_it->get_src(), max_it->get_src()};
            _vertex_locator = VertexLocator{get_unweighted_edge(*max_it), kamping::comm_world()};
        }
    }

    [[nodiscard]] bool is_local(VId v) const {
        return _vertex_range.contained_in_range(v);
    }

    [[nodiscard]] LocalVId get_local_id(VId v) const {
        return v - _vertex_range.begin();
    }

    [[nodiscard]] VId get_global_id(LocalVId v) const {
        return v + _vertex_range.begin();
    }

    [[nodiscard]] default_init_vector<EdgeType> const& get_edges() const {
        return _edges;
    }

    [[nodiscard]] default_init_vector<EdgeType>& get_edges() {
        return _edges;
    }

    [[nodiscard]] VertexRange get_range() const {
        return _vertex_range;
    }

    friend std::ostream& operator<<(std::ostream& out, DistributedGraph<EdgeType> const& graph) {
        out << "[" << graph._vertex_range.begin() << ", " << graph._vertex_range.end() << ")";
        out << " #edges=" << graph._edges.size();
        return out;
    }

private:
    default_init_vector<EdgeType> _edges;
    VertexRange                   _vertex_range;
    std::size_t                   _num_local_vertices;
    VertexLocator                 _vertex_locator;
};
} // namespace kamsta
