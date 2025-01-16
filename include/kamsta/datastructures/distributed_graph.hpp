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
    DistributedGraph(default_init_vector<EdgeType>&& edges) : edges_{std::move(edges)} {
        Edge min_edge{VID_UNDEFINED, VID_UNDEFINED};
        Edge max_edge{VID_UNDEFINED, VID_UNDEFINED};
        if (!edges_.empty()) {
            auto [min_it, max_it] = find_min_max(edges_);
            KASSERT(min_it != edges_.end());
            KASSERT(max_it != edges_.end());
            vertex_range_   = VertexRange{min_it->get_src(), max_it->get_src()};
            vertex_locator_ = VertexLocator{get_unweighted_edge(*max_it), kamping::comm_world()};
        }
    }
    [[nodiscard]] std::size_t local_n() const {
        return vertex_range_.size();
    }

    [[nodiscard]] bool is_local(VId v) const {
        return vertex_range_.contained_in_range(v);
    }

    [[nodiscard]] LocalVId get_local_id(VId v) const {
        return v - vertex_range_.begin();
    }

    [[nodiscard]] VId get_global_id(LocalVId v) const {
        return v + vertex_range_.begin();
    }

    [[nodiscard]] default_init_vector<EdgeType> const& edges() const {
        return edges_;
    }

    [[nodiscard]] default_init_vector<EdgeType>& edges() {
        return edges_;
    }

    [[nodiscard]] VertexRange get_range() const {
        return vertex_range_;
    }

    friend std::ostream& operator<<(std::ostream& out, DistributedGraph<EdgeType> const& graph) {
        out << "[" << graph.vertex_range_.begin() << ", " << graph.vertex_range_.end() << ")";
        out << " #edges=" << graph.edges_.size();
        return out;
    }

private:
    default_init_vector<EdgeType> edges_;
    VertexRange                   vertex_range_;
    std::size_t                   num_local_vertices_;
    VertexLocator                 vertex_locator_;
};
} // namespace kamsta
