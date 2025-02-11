#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/boruvka_substeps/component_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/boruvka_substeps/retrieve_vertex_names.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/mpi/multithread_communicator.hpp"
#include "kamsta/utils/mpi/shift_communication_patterns.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/twolevel_samplesort.hpp"
#include "kamsta/utils/statistics.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

// #define REORDERING_BARRIER asm volatile("" ::: "memory");

inline std::vector<WEdge> boruvka(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) {
    using namespace kamping;
    using namespace kamping::measurements;
    using MultithreadComm = Communicator<default_init_vector, kamsta::mpi::MultithreadSupport>;
    MultithreadComm                                    comm;
    mpi::MemoryAwareGridCommmunicator<MultithreadComm> grid_comm(comm, algo_params.max_ranks_per_compute_node);
    comm.set_thread_size(algo_params.num_threads);

    stats::BoruvkaStats stats;
    auto                gather_root_logger = spdlog::get("gather-root");

    auto augmented_edges = parallel_copy(edges);
    dump(std::move(edges));

    for (std::size_t boruvka_iteration = 0; /*true*/; ++boruvka_iteration) {
        stats.distributed_boruvka_iterations++;
        auto with_graph = [&](auto& graph) {
            spdlog::get("gather-root")->debug(fmt::runtime("after graph init: {}"), graph.edges());
            stats.num_edges_at_start.push_back(graph.edges().size());
            stats.num_vertices_at_start.push_back(graph.local_n());
            bool const break_loop = stop_distributed_boruvka(graph, comm, algo_params);
            if (break_loop) {
                // TODO make vertices consecutive
                return false;
            }

            timer().synchronize_and_start("compute_min_edges");
            auto const& min_edge_idxs = FindMinimumEdgeInParallel::execute(graph);
            timer().stop();

            timer().synchronize_and_start("compute_component_roots");
            auto vertex_representatives =
                ComputeComponentRoots{min_edge_idxs, graph, comm_world(), algo_params.num_threads}.execute();
            timer().stop();
            gather_root_logger->debug("vertex repres: {}", vertex_representatives.to_string(graph));

            timer().synchronize_and_start("contract_components");
            spdlog::debug("contract components");
            ComponentContraction{graph, vertex_representatives, comm_world(), algo_params.num_threads}
                .compute_representatives();

            spdlog::get("gather-root")
                ->debug("vertex repres after pointer doubling:\n{}", vertex_representatives.to_string(graph));
            vertex_representatives.clear_marks();
            timer().stop();

            timer().synchronize_and_start("exchange_component_roots");
            spdlog::debug("before exchange component roots");
            auto remote_vertex_representatives = ExchangeComponentRoots{vertex_representatives, graph, comm}.execute();
            timer().stop();

            timer().synchronize_and_start("rename_edges");
            EdgeProcessor edge_processor{graph};
            edge_processor.rename_edges(vertex_representatives, remote_vertex_representatives);
            timer().stop();

            timer().synchronize_and_start("remove_self_loops");
            spdlog::debug("before remove self loops");
            edge_processor.remove_self_loops();
            spdlog::debug("after remove_self_loops");
            timer().stop();

            spdlog::debug("before sort");
            augmented_edges = sort(std::span<WEdge const>{graph.edges()}, grid_comm, SrcDstWeightOrder<WEdge>{});
            stats.num_edges_after_redistribution.push_back(augmented_edges.size());
            spdlog::debug("after sort");

            spdlog::debug("num_edges after sort {}", augmented_edges.size());
            spdlog::debug(fmt::runtime("edges after sort {}"), augmented_edges);
            spdlog::debug("before duplicate removal");
            augmented_edges = DuplicateRemoval::execute(std::span<WEdge const>{augmented_edges}, comm);
            spdlog::debug("num_edges after duplicate {}", augmented_edges.size());
            spdlog::debug("after duplicate removal");
            stats.num_edges_after_duplicate_removal.push_back(augmented_edges.size());
            spdlog::debug("num_edges {}", augmented_edges.size());
            return true;
        };

        gather_root_logger
            ->debug(fmt::runtime("in iteration: {} edges size: {}"), boruvka_iteration, augmented_edges.size());
        bool continue_boruvka_computation = true;
        if (boruvka_iteration == 0) {
            timer().synchronize_and_start("graph_construction");
            constexpr bool                            compact_vertices = false;
            DistributedGraph<WEdge, compact_vertices> graph(std::move(augmented_edges));
            timer().stop_and_append();
            continue_boruvka_computation = with_graph(graph);
        } else {
            timer().synchronize_and_start("graph_construction");
            constexpr bool                            compact_vertices = true;
            DistributedGraph<WEdge, compact_vertices> graph(std::move(augmented_edges));
            timer().stop_and_append();
            continue_boruvka_computation = with_graph(graph);
        }
        if (!continue_boruvka_computation) {
            break;
        }
    }
    stats.commit();

    // VertexRepresentatives representatives(graph.local_n());

    // auto& locator                          = graph.vertex_locator();
    // auto [send_buffer, s_counts, s_displs] = mpi::prepare_send_buf(
    //     graph.edges(),
    //     [&](auto const&, auto const&) { return true; },
    //     [&](auto const& elem, std::size_t) { return flip_edge(elem); },
    //     [&](auto const& elem, std::size_t) { return locator.get_min_pe(kamsta::Edge(elem.get_dst(), elem.get_src()));
    //     }, algo_params.num_threads, kamping::comm_world()
    //);
    // auto recv_buffer = comm_world().alltoallv(send_buf(send_buffer), send_counts(s_counts), send_displs(s_displs));

    // std::set<WEdge> edge_map;
    // for (auto const& e: graph.edges()) {
    //     edge_map.insert(e);
    // }
    // for (auto const& elem: recv_buffer) {
    //     if (edge_map.find(elem) == edge_map.end()) {
    //         std::cout << elem << " not found" << std::endl;
    //     }
    // }
    // KASSERT(recv_buffer.size() == edge_map.size());

    // spdlog::debug("edges: {}\n min edge ids: {}", graph.edges(), min_edge_idxs);

    // main loop of the algorithm
    // while(true) {

    //}
    return std::vector<WEdge>{};
}
} // namespace kamsta
