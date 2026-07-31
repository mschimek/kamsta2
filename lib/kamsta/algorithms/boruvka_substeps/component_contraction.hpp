#pragma once

#include <cstddef>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/exscan.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/algorithms/tree_rooting/tree_rooting.hpp"

namespace kamsta {
template <typename Graph, typename Communicator>
void compute_representatives(
    AlgoParameters const&  params,
    Graph const&           graph_,
    VertexRepresentatives& vertex_representatives_,
    Communicator const&    comm_
) {
    kamping::measurements::timer().synchronize_and_start("compute_non_final_representatives");
    default_init_vector<tree_rooting::parent_rank_t> parents_with_rank(vertex_representatives_.size());
    default_init_vector<std::uint8_t>                is_finished(vertex_representatives_.size());
    parallel_for(0, parents_with_rank.size(), [&](std::size_t idx) {
        parents_with_rank[idx].parent = vertex_representatives_[idx].get_vertex_value();
        auto rank                     = vertex_representatives_[idx].rank;
        KASSERT(rank >= 0 || vertex_representatives_.is_representative_final(idx));
        parents_with_rank[idx].parent_rank = static_cast<std::uint32_t>(rank);
        is_finished[idx]                   = vertex_representatives_.is_representative_final(idx);
    });
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("pointer_doubling");
    tree_rooting::pointer_jumping(
        params.tree_rooting_config,
        params.alltoall_config,
        parents_with_rank,
        is_finished,
        graph_.local_vertex_handler(),
        comm_
    );
    kamping::measurements::timer().stop_and_append();
    parallel_for(0, parents_with_rank.size(), [&](std::size_t idx) {
        if (!is_finished[idx]) {
            vertex_representatives_[idx].v    = parents_with_rank[idx].parent;
            vertex_representatives_[idx].rank = static_cast<PEID>(parents_with_rank[idx].parent_rank);
        }
    });
}
} // namespace kamsta
