#pragma once

#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

inline std::vector<WEdge> boruvka(std::vector<WEdge>&& edges) {
    using namespace kamping::measurements;
    timer().synchronize_and_start("graph_init");
    DistributedGraph<WEdge> graph(parallel_init(edges));
    timer().stop_and_add();
    std::cout << graph << std::endl;

    auto const& min_edge_idxs = FindMinimumEdgeInParallel::execute(graph);

    // main loop of the algorithm
    // while(true) {

    //}
    return std::vector<WEdge>{};
}
} // namespace kamsta
