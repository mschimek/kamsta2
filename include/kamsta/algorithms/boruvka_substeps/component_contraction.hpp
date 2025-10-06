#pragma once

#include <cstddef>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/exscan.hpp>
#include <kamping/communicator.hpp>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/contraction/pointer_doubling.hpp"

namespace kamsta {
template <typename Graph, typename Communicator>
class ComponentContraction : public ConstructOnly {
public:
    ComponentContraction(
        Graph const&           graph,
        VertexRepresentatives& vertex_representatives,
        Communicator const&    comm,
        std::size_t            num_threads
    )
        : graph_{graph},
          vertex_representatives_{vertex_representatives},
          comm_{comm},
          num_threads_{num_threads} {}

    void compute_representatives() && {

	kamping::measurements::timer().synchronize_and_start("compute_non_final_representatives");
        auto unfinished_local_vertices = vertex_representatives_.compute_vertices_with_nonfinal_representatives();
	kamping::measurements::timer().stop_and_append();
	kamping::measurements::timer().synchronize_and_start("pointer_doubling");
        PointerDoubling{std::move(unfinished_local_vertices), vertex_representatives_, graph_, comm_, num_threads_}
            .execute();
	kamping::measurements::timer().stop_and_append();
    }

private:
    inline std::size_t compute_consecutive_ids_for_roots() {
        // TODO Problem: for split vertices new vertex ids have to be queried again ...
        return 0;

        // using namespace kamping;
        // std::size_t num_roots = vertex_representatives_.count_non_isolated_roots();
        // if (num_roots == 0) {
        //     // return directly as we do not contribute any roots
        //     comm_.exscan_single(send_buf(num_roots), values_on_rank_0(std::size_t{0}), op(ops::plus<>{}));
        //     return comm_.allreduce_single(send_buf(num_roots), op(ops::plus<>{}));
        // }
        ////  do not count split vertices multiple times
        // auto&      locator        = graph_.vertex_locator();
        // bool const is_v_min_split = locator.is_vertex_split(locator.get_v_min(comm_.rank_signed()));
        // if (is_v_min_split) {
        //     --num_roots;
        // }
        // std::size_t const prefix_num_roots =
        //     comm_.exscan_single(send_buf(num_roots), values_on_rank_0(std::size_t{0}), op(ops::plus<>{}));
        // return comm_.allreduce_single(send_buf(num_roots), op(ops::plus<>{}));

        //// mpi::MPIContext ctx;
        //// std::size_t num_reps = parlay::count_if(
        ////     is_rep, [](const std::uint8_t& i) { return (i == 1); });
        //// if (is_rep.size() == 0) {
        ////   mpi::exscan_sum(num_reps, ctx);
        ////   return mpi::allreduce_sum(num_reps);
        //// }
        //// if (!locator.is_home_of_v_min)
        ////   --num_reps;
        //// std::size_t global_prefix = mpi::exscan_sum(num_reps, ctx);
        //// const VId new_num_vertices = mpi::allreduce_sum(num_reps);
        //// if (ctx.rank() == 0)
        ////   global_prefix = 0;
        ////// treat first vertex specially
        //// predecessors[0] = global_prefix;
        //// if (const VId local_id_v_min = graph.get_local_id(locator.v_min);
        ////     !locator.is_home_of_v_min) {

        ////  predecessors[local_id_v_min] = global_prefix - 1;
        ////} else if(is_rep[local_id_v_min] == 1) {
        ////  predecessors[local_id_v_min] = global_prefix++;
        ////}

        ////// SEQ_EX(ctx, PRINT_VECTOR_WITH_INDEX(predecessors););
        //// assign_initialize(predecessors.begin() + 1, predecessors.end(),
        ////                   [&](const std::size_t& i) {
        ////                     return (is_rep[i + 1] == 1) ? 1ull : 0ull;
        ////                   });
        ////// SEQ_EX(ctx, PRINT_VECTOR_WITH_INDEX(predecessors););
        ////// SEQ_EX(ctx, PRINT_VECTOR_WITH_INDEX(is_rep););
        //// auto s = parlay::slice(predecessors.begin() + 1, predecessors.end());
        //// parlay::scan_inplace(s);
        ////// SEQ_EX(ctx, PRINT_VECTOR_WITH_INDEX(predecessors););
        //// map(predecessors.begin() + 1, predecessors.end(),
        ////     [&](VId& v, const std::size_t&) { v += global_prefix; });
        ////// SEQ_EX(ctx, PRINT_VECTOR_WITH_INDEX(predecessors););
        //////  predecessors = predecessors2;

        //// return new_num_vertices;
        // return 0;
    }

private:
    Graph const&           graph_;
    VertexRepresentatives& vertex_representatives_;
    Communicator const&    comm_;
    std::size_t            num_threads_;
};
} // namespace kamsta
