#pragma once

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/mpi/shift_communication_patterns.hpp"

namespace kamsta {
template <typename Graph>
class EdgeProcessor {
public:
    EdgeProcessor(Graph& graph) : graph_{graph} {}
    /// @brief Renames the edges e = (src, dst) in \ref graph_ with the new names of src and dst given with \param
    /// local_vertex_representatives (for \c src or \c dst) or \param remote_vertex_representatives (for \c dst).
    template <typename Map>
    void rename_edges(VertexRepresentatives& local_vertex_representatives, Map const& remote_vertex_representatives) {
        auto get_vertex_representative = [&](std::size_t local_id) {
            return local_vertex_representatives[local_id].get_vertex_value();
        };
        return rename_edges_impl(get_vertex_representative, remote_vertex_representatives);
    }

    /// @brief Renames the edges e = (src, dst) in \ref graph_ with the new names of src and dst given with \param
    /// local_vertex_representatives (for \c src or \c dst) or \param remote_vertex_representatives (for \c dst).
    template <typename Map>
    void rename_edges(std::span<VId const> local_vertex_representatives, Map const& remote_vertex_representatives) {
        auto get_vertex_representative = [&](std::size_t local_id) {
            return local_vertex_representatives[local_id];
        };
        return rename_edges_impl(get_vertex_representative, remote_vertex_representatives);
    }
    /// @brief Renames the edges e = (src, dst) in \ref graph_ with the new names of src and dst given with \param
    /// local_vertex_representatives (for \c src or \c dst) or \param remote_vertex_representatives (for \c dst).
    template <typename Map>
    void rename_edges(std::span<std::atomic<VId> const> local_vertex_representatives, Map const& remote_vertex_representatives) {
        auto get_vertex_representative = [&](std::size_t local_id) {
            return local_vertex_representatives[local_id].load(std::memory_order_relaxed);
        };
        return rename_edges_impl(get_vertex_representative, remote_vertex_representatives);
    }

    void remove_self_loops() {
        auto& edges = graph_.edges();
        // keep regular edges, i.e. non self loops
        auto regular_edges = parlay::filter(edges, [&](auto const& edge) { return edge.get_src() != edge.get_dst(); });
        KASSERT(regular_edges.size() <= edges.size());
        parallel_for(0, regular_edges.size(), [&](auto const& i) { edges[i] = regular_edges[i]; });
        edges.resize(regular_edges.size());
    }

private:
    template <typename Op, typename Map>
    void rename_edges_impl(Op&& get_local_vertex_representative, Map const& remote_vertex_representatives) {
        spdlog::debug("before renaming {}", graph_.edges());
        parallel_for(0, graph_.edges().size(), [&](std::size_t i) {
            auto&          edge         = graph_.edges()[i];
            VId const      src          = edge.get_src();
            VId const      dst          = edge.get_dst();
            LocalVId const src_local_id = graph_.get_local_id(src);
            VId const      src_new_name = get_local_vertex_representative(src_local_id);
            edge.set_src(src_new_name);
            if (graph_.is_local(dst)) {
                LocalVId const dst_local_id = graph_.get_local_id(dst);
                VId const      dst_new_name = get_local_vertex_representative(dst_local_id);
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
        spdlog::debug("after renaming {}", graph_.edges());
    }

private:
    Graph& graph_;
};

class DuplicateRemoval {
public:
    template <typename Edge, typename Communicator>
    static default_init_vector<Edge> execute(std::span<Edge const> edges, Communicator const& comm) {
        auto const                less = SrcDstOrder<Edge>{};
        default_init_vector<Edge> min_edge;
        default_init_vector<Edge> max_edge;
        if (!edges.empty()) {
            if (comm.rank() != 0) {
                min_edge.push_back(edges.front());
            }
            if (comm.rank() + 1 != comm.size()) {
                max_edge.push_back(edges.back());
            }
        }
        auto [left_edge, right_edge] = mpi::one_dimensional_neighbor_exchange(min_edge, max_edge, comm);
        spdlog::info("left_edges: {}, right_edge: {}", left_edge, right_edge);
        auto begin = edges.begin();
        auto end   = edges.end();
        if (!left_edge.empty()) {
            begin = std::upper_bound(edges.begin(), edges.end(), left_edge.front(), less);
        }
        if (!right_edge.empty()) {
            end = std::lower_bound(edges.begin(), edges.end(), right_edge.front(), less);
            if (end != edges.end()) {
                // if [end, edges.end()) share the sources and destinations with right_edge, then keep the last such
                // edge
                auto const& end_edge    = *end;
                auto const& right_edge_ = right_edge.front();
                KASSERT(
                    end_edge.get_src() == right_edge_.get_src() && end_edge.get_dst() == right_edge_.get_dst()
                    && end_edge.get_weight() <= right_edge_.get_weight()
                );
                std::advance(end, 1);
            }
        }
        edges = std::span<Edge const>(begin, end);
        if (edges.empty()) {
            return default_init_vector<Edge>{};
        }
        default_init_vector<std::uint8_t> is_unique(edges.size());
        is_unique.front() = 1;
        parallel_for(1, is_unique.size(), [&](std::size_t index) {
            // since edges are sorted this !less <==> equal
            is_unique[index] = less(edges[index - 1], edges[index]);
        });
        std::size_t               num_unique_edges = parlay::count(is_unique, 1);
        default_init_vector<Edge> unique_edges(num_unique_edges);
        auto                      elements_packed = parlay::pack_into_uninitialized(edges, is_unique, unique_edges);
        KASSERT(elements_packed == unique_edges.size());
        return unique_edges;
    }
};
} // namespace kamsta
