#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/boruvka_substeps/component_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

#define REORDERING_BARRIER asm volatile("" ::: "memory");

inline std::vector<WEdge> boruvka(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) {
    using namespace kamping;
    using namespace kamping::measurements;
    timer().synchronize_and_start("graph_construction");
    REORDERING_BARRIER
    spdlog::debug("before graph: #edges: {}", edges.size());
    DistributedGraph<WEdge> graph(parallel_copy(edges));
    REORDERING_BARRIER
    timer().stop_and_append();
    REORDERING_BARRIER
    spdlog::debug("graph: {}", graph.vertex_locator());

    REORDERING_BARRIER
    timer().synchronize_and_start("compute_min_edges");
    REORDERING_BARRIER
    auto const& min_edge_idxs = FindMinimumEdgeInParallel::execute(graph);
    spdlog::debug(fmt::runtime("min_edges: {}"), min_edge_idxs);
    auto vertex_representatives =
        ComputeComponentRoots{min_edge_idxs, graph, comm_world(), algo_params.num_threads}.execute();
    ComponentContraction{graph, vertex_representatives, comm_world(), algo_params.num_threads}.compute_representatives(
    );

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
