#pragma once

#include <stdexcept>
#include <vector>

#include <kagen/kagen.h>
#include <kamping/communicator.hpp>

#include "mst_benchmark/configuration.hpp"
#include "mst_benchmark/edge.hpp"

namespace mst::benchmark {

template <EdgeLike Edge>
auto generate_graph(Parameters const& params) -> std::vector<Edge> {
    if (params.kagen_option_string.empty()) {
        return {};
    }

    kamping::Communicator comm;
    kagen::KaGen          gen(comm.mpi_communicator());
    gen.UseEdgeListRepresentation();
    gen.EnableBasicStatistics();

    auto graph = gen.GenerateFromOptionString(params.kagen_option_string);
    if (graph.edge_weights.size() != graph.NumberOfLocalEdges()) {
        throw std::runtime_error("Number of edge weights does not match number of edges");
    }

    std::vector<Edge> edges;
    edges.reserve(graph.NumberOfLocalEdges());
    for (std::size_t i = 0; i < graph.NumberOfLocalEdges(); ++i) {
        edges.emplace_back(graph.edges[i].first, graph.edges[i].second, graph.edge_weights[i]);
    }
    return edges;
}

} // namespace mst::benchmark
