#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <parlay/primitives.h>
#include <parlay/sequence.h>
#include <spdlog/spdlog.h>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

/**
 * @brief For each local vertex this class contains either the root of the component to which it belongs or its
 * predecessor in the tree spanned by the components root.
 *
 * root
 * |      \
 * pred(v) prev(u)
 * |       |
 * v       u
 * */
class VertexRepresentatives {
public:
    VertexRepresentatives(std::size_t n) : predecessors_(n), predecessors_owning_ranks_(n) {
        // zero first two bits in predecessors
        parallel_init(predecessors_, [](std::size_t) {
            VId value = VID_UNDEFINED;
            VertexRepresentatives::clear_marks(value);
            return value;
        });
        parallel_init(predecessors_owning_ranks_, [](std::size_t) { return PEID_UNDEFINED; });
    }

    void clear_marks() {
        parallel_for(0, predecessors_.size(), [&](std::size_t i) { clear_marks(predecessors_[i]); });
    }

    auto compute_vertices_with_nonfinal_representatives() const {
        auto nonfinal_representatives = parlay::tabulate<std::uint8_t>(predecessors_.size(), [&](std::size_t const& i) {
            return static_cast<std::uint8_t>(!is_root(predecessors_[i]));
        });
        return parlay::pack_index(nonfinal_representatives);
    }

    bool is_representative_final(std::size_t i) const {
        return is_root(predecessors_[i]);
    }

    bool is_representative_root(std::size_t i, VId v) const {
        auto pred = predecessors_[i];
        if (!is_root(pred)) {
            return false;
        }
        clear_marks(pred);
        return pred == v;
    }

    void set_as_final_representative(std::size_t i, VId representative, PEID owning_rank) {
        predecessors_[i]              = representative;
        predecessors_owning_ranks_[i] = owning_rank; // not required?
        set_as_root(predecessors_[i]);
    }

    void set_as_nonfinal_representative(std::size_t i, VId representative, PEID owning_rank) {
        predecessors_[i]              = representative;
        predecessors_owning_ranks_[i] = owning_rank;
    }

    auto& predecessors() {
        return predecessors_;
    }

    auto& predecessors_home_rank() {
        return predecessors_owning_ranks_;
    }

private:
    static constexpr void clear_marks(VId& v) {
        v = clear_bit(v, 0);
    }
    static constexpr void set_as_root(VId& v) {
        v = set_bit(v, 0);
    }
    static constexpr bool is_root(VId v) {
        return is_bit_set(v, 0);
    }

private:
    default_init_vector<VId> predecessors_;
    default_init_vector<int> predecessors_owning_ranks_;
};

template <typename Graph, typename Communicator>
class ComputeComponentRoots {
public:
    ComputeComponentRoots(
        default_init_vector<LocalEdgeId> const& min_edges,
        Graph const&                            graph,
        Communicator const&                     comm,
        std::size_t                             num_threads
    )
        : min_edges_{min_edges},
          graph_{graph},
          comm_{comm},
          num_threads_{num_threads} {
        KASSERT(graph.local_n() == min_edges.size(), "There is not exactly one minimum weight edge for each vertex.");
    }

    /// @brief Compute the roots of the components induced by the minimum edges incident to each vertex.
    /// Additionally, split vertices are set as component roots to avoid additional communication (and -- to some extent
    /// -- to handle (very) high-degree vertices, which are likely to span more than one rank).
    /// The function does the following:
    /// 1. Mark split vertices as roots
    /// 2. For each non-root vertex v with min edge (v,u) set u as its predecessor/(temporary) representative.
    /// 3. Communicate for each non-root vertex v along its min edge (v,u), to check whether min_edge(v) = min_edge(u).
    ///    If so, do some tie breaking (without further communication) to determine the actual root of the boruvka
    ///    pseudo root {v,u}.
    VertexRepresentatives execute() {
        VertexRepresentatives vertex_representatives(graph_.local_n());

        // set each split vertex locally as component root
        set_split_vertices_as_roots(vertex_representatives);

        // for each unsplit vertex v with min edge (v,u), set u as (temporary representative/predecessor)
        set_predecessors_without_communication(vertex_representatives);

        // communicate along min edges to determine root of boruvka pseudo trees
        compute_nonsplit_component_roots(vertex_representatives);
        return vertex_representatives;
    }

private:
    /// @brief A (local) vertex v is part of a pseudo root iff the dest vertex u of its minimum incident edge
    /// (v,u) has the minimum weight edge (u,v)
    template <typename T, typename U>
    static bool is_local_src_part_of_pseudo_root(T const& local_edge, U const& remote_edge) {
        return local_edge.get_dst() == remote_edge.get_src();
    }

    template <typename ET1, typename ET2>
    static bool is_local_src_root(const ET1& local_edge, const ET2& remote_edge) {
        if (!is_local_src_part_of_pseudo_root(local_edge, remote_edge)) {
            return false;
        }
        // do somewhat balanced tie-breaking
        bool const is_sum_even = (local_edge.get_src() + local_edge.get_dst()) % 2 == 0;
        return is_sum_even == (local_edge.get_src() < local_edge.get_dst());
    }

    /// @brief Set split vertices as component roots
    void set_split_vertices_as_roots(VertexRepresentatives& vertex_representatives) {
        auto const& vertex_locator = graph_.vertex_locator();
        if (graph_.local_n() != 0) {
            VId const v_min = vertex_locator.get_v_min(comm_.rank_signed());
            VId const v_max = vertex_locator.get_v_max(comm_.rank_signed());
            KASSERT(v_min != VID_UNDEFINED);
            KASSERT(v_max != VID_UNDEFINED);
            if (vertex_locator.is_vertex_split(v_min)) {
                VId const local_id = graph_.get_local_id(v_min);
                vertex_representatives.set_as_final_representative(local_id, v_min, comm_.rank_signed());
            }
            if (vertex_locator.is_vertex_split(v_max)) {
                VId const local_id = graph_.get_local_id(v_max);
                vertex_representatives.set_as_final_representative(local_id, v_max, comm_.rank_signed());
            }
        }
    }

    /// @brief Set predecessors of non-root vertices (and also set isolated vertices as roots)
    void set_predecessors_without_communication(VertexRepresentatives& vertex_representatives) {
        // set final representative/predecessor without communication
        auto const& vertex_locator = graph_.vertex_locator();
        parallel_for(0, graph_.local_n(), [&](std::size_t local_vertex_id) {
            LocalEdgeId const min_edge_local_id = min_edges_[local_vertex_id];
            if (!is_defined<LocalEdgeId>(min_edge_local_id)) {
                // mark isolated vertices as final
                vertex_representatives.set_as_final_representative(local_vertex_id, VID_UNDEFINED, comm_.rank_signed());
                return;
            }
            if (vertex_representatives.is_representative_final(local_vertex_id)) {
                // do not process split vertices, these have been set before
                return;
            }
            // set predecesor of non isolated, unsplit vertices
            auto const& edge         = get_unweighted_edge(graph_.edges()[min_edge_local_id]);
            Edge const  flipped_edge = flip_edge(edge);
            bool const  is_dst_split = vertex_locator.is_vertex_split(edge.get_dst());
            const PEID  dst_rank     = vertex_locator.get_min_pe(flipped_edge);
            if (is_dst_split) {
                vertex_representatives.set_as_final_representative(local_vertex_id, edge.get_dst(), dst_rank);
            } else {
                vertex_representatives.set_as_nonfinal_representative(local_vertex_id, edge.get_dst(), dst_rank);
            }
        });
    }

    /// @brief For each unsplit/non-isolated vertex v communicate its minimum edge (v, u) to the owning rank of (u, v).
    /// Then locally determine whether v (or u) is the root a boruvka component.
    void compute_nonsplit_component_roots(VertexRepresentatives& vertex_representatives) {
        using namespace kamping;
        // communicate for each vertex
        auto get_destination = [&](std::size_t i) {
            if (vertex_representatives.is_representative_final(i)) {
                return -1;
            }
            return vertex_representatives.predecessors_home_rank()[i];
        };

        auto elem_generator = [&](std::size_t i) {
            return Edge{graph_.get_global_id(static_cast<LocalVId>(i)), vertex_representatives.predecessors()[i]};
        };
        auto [s_buffer, s_counts, s_displs] =
            kamsta::mpi::prepare_send_buf(graph_.local_n(), elem_generator, get_destination, num_threads_, comm_);
        auto recv_buf = comm_.alltoallv(send_buf(s_buffer), send_counts(s_counts), send_displs(s_displs));

        parallel_for(0, recv_buf.size(), [&](std::size_t i) {
            auto const& remote_edge = recv_buf[i];
            VId const   local_id    = graph_.get_local_id(remote_edge.get_dst());
            KASSERT(local_id < graph_.local_n());
            LocalEdgeId const min_edge_id = min_edges_[local_id];
            KASSERT(min_edge_id < graph_.edges().size());
            auto const& local_edge = graph_.edges()[min_edge_id];
            if (!is_local_src_part_of_pseudo_root(local_edge, remote_edge)) {
                return;
            }
            if (is_local_src_root(local_edge, remote_edge)) {
                vertex_representatives.set_as_final_representative(local_id, local_edge.get_src(), comm_.rank_signed());
            } else {
                vertex_representatives.set_as_final_representative(
                    local_id,
                    local_edge.get_dst(),
                    vertex_representatives.predecessors_home_rank()[local_id]
                );
            }
        });
    }

private:
    default_init_vector<LocalEdgeId> const& min_edges_;
    Graph const&                            graph_;
    Communicator const&                     comm_;
    std::size_t const                       num_threads_;
};
} // namespace kamsta
