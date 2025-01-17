#pragma once

#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

#define REORDERING_BARRIER asm volatile("" ::: "memory");

inline std::vector<WEdge> boruvka(std::vector<WEdge>&& edges) {
    using namespace kamping::measurements;
    timer().synchronize_and_start("graph_construction");
    REORDERING_BARRIER
    DistributedGraph<WEdge> graph(parallel_copy(edges));
    REORDERING_BARRIER
    timer().stop_and_append();
    REORDERING_BARRIER
    spdlog::debug("graph: {}", graph.vertex_locator());

    REORDERING_BARRIER
    timer().synchronize_and_start("compute_min_edges");
    REORDERING_BARRIER
    auto const& min_edge_idxs = FindMinimumEdgeInParallel::execute(graph);
    //spdlog::debug("edges: {}\n min edge ids: {}", graph.edges(), min_edge_idxs);

    // main loop of the algorithm
    // while(true) {

    //}
    return std::vector<WEdge>{};
}
} // namespace kamsta
