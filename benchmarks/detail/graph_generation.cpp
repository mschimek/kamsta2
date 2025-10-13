#include "detail/graph_generation.hpp"
#include <kagen/context.h>

std::vector<kamsta::WEdge> mst::benchmark::generate_graph(Parameters &params) {
  kamping::Communicator comm;
  kagen::KaGen gen(comm.mpi_communicator());
  gen.UseEdgeListRepresentation();
  gen.EnableBasicStatistics();
  kagen::Graph graph;

  // transform the edges in the requested edge representation, i.e. list of
  // (src, dst, weight)
  auto postprocess_kagen_graphs = [&](auto &&g) {
    params.num_edges = g.NumberOfGlobalEdges();
    params.num_vertices = g.NumberOfGlobalVertices();
    std::vector<kamsta::WEdge> wedges;
    wedges.reserve(g.NumberOfLocalEdges());
    for (std::size_t i = 0; i < g.NumberOfLocalEdges(); ++i) {
      wedges.emplace_back(g.edges[i].first, g.edges[i].second,
                          g.edge_weights[i]);
    }
    return wedges;
  };

  if (!params.kagen_option_string.empty()) {
    gen.ConfigureEdgeWeightGeneration(
        kagen::EdgeWeightGeneratorType::UNIFORM_RANDOM, 1u,
        static_cast<kagen::SInt>(
            params.maximum_weight)); // use this setting as default if not
                                     // specified otherwise in the option string
    graph = gen.GenerateFromOptionString(params.kagen_option_string);
    return postprocess_kagen_graphs(std::move(graph));
  } else {
    return std::vector<kamsta::WEdge>{};
  }
}
