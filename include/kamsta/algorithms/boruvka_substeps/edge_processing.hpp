#pragma once

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {
template <typename Graph>
class EdgeProcessor {
public:
    EdgeProcessor(Graph& graph) : graph_{graph} {}
    /// @brief Renames the edges e = (src, dst) in \ref graph_ with the new names of src and dst given with \param
    /// local_vertex_representatives (for \c src or \c dst) or \param remote_vertex_representatives (for \c dst).
    template <typename Map>
    void rename_edges(VertexRepresentatives& local_vertex_representatives, Map const& remote_vertex_representatives) {

        spdlog::info("before renaming {}", graph_.edges());
        parallel_for(0, graph_.edges().size(), [&](std::size_t i) {
            auto&          edge         = graph_.edges()[i];
            VId const      src          = edge.get_src();
            VId const      dst          = edge.get_dst();
            LocalVId const src_local_id = graph_.get_local_id(src);
            VId const      src_new_name = local_vertex_representatives[src_local_id].get_vertex_value();
            if (graph_.is_local(dst)) {
                LocalVId const dst_local_id = graph_.get_local_id(dst);
                VId const      dst_new_name = local_vertex_representatives[dst_local_id].get_vertex_value();
                edge.set_dst(dst_new_name);
            } else {
                auto it = remote_vertex_representatives.find(dst + 1);
                // should only point to end if a parallel edge is split between two
                // processor in this case the edge with the higher weight is not needed
                // ==> set as self-loop
                VId const dst_new_name = (it == remote_vertex_representatives.end()) ? src_new_name : (*it).second;
                edge.set_dst(dst_new_name);
            }
        });
        spdlog::info("after renaming {}", graph_.edges());
    }

    void remove_self_loops() {
        auto& edges         = graph_.edges();
        auto  regular_edges = parlay::filter(edges, [&](auto const& edge) { return edge.get_src() != edge.get_dst(); });
        parallel_for(0, regular_edges.size(), [&](auto const& i) { edges[i] = regular_edges[i]; });
        edges.erase(edges.begin() + regular_edges.size(), edges.end());
    }

private:
    Graph& graph_;
};
} // namespace kamsta
