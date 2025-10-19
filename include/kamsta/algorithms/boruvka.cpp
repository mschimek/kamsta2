#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include <kamping/spdlog_adapter/logging.hpp>

#include "algorithms/boruvka_substeps/compact_vertices.hpp"
#include "algorithms/boruvka_substeps/local_preprocessing/dispatcher.hpp"

#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/statistics.hpp"

namespace internal {
template <typename F>
bool construct_graph_and_run_step(
    kamsta::AlgoParameters const &algo_params,
    kamsta::default_init_vector<kamsta::WEdgeId> &augmented_edges,
    std::size_t iteration, F &&run_step) {

  using namespace kamping;
  using namespace kamping::measurements;
  using namespace kamsta;
  if (iteration == 0) {
    timer().synchronize_and_start("graph_construction");
    if (algo_params.vertex_compaction_level ==
        VertexCompactificationLevel::compact_in_first_round) {
      ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end());
      constexpr bool compact_vertices = true;
      DistributedGraph<WEdgeId, compact_vertices> graph(
          std::move(augmented_edges));
      timer().stop_and_append();
      return run_step(graph);
    } else {
      constexpr bool compact_vertices = false;
      DistributedGraph<WEdgeId, compact_vertices> graph(
          std::move(augmented_edges));
      timer().stop_and_append();
      return run_step(graph);
    }

  } else {
    timer().synchronize_and_start("graph_construction");
    constexpr bool compact_vertices = true;
    DistributedGraph<WEdgeId, compact_vertices> graph(
        std::move(augmented_edges));
    timer().stop_and_append();
    return run_step(graph);
  }
}

} // namespace internal

namespace kamsta {
default_init_vector<GlobalEdgeId>
boruvka_core(AlgoParameters const &algo_params,
             default_init_vector<WEdgeId> augmented_edges,
             default_init_vector<GlobalEdgeId> mst_edge_ids,
             mpi::MultithreadComm const &comm) {
  using namespace kamping;
  using namespace kamping::measurements;
  mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> grid_comm(
      comm, algo_params.max_ranks_per_compute_node);

  stats::BoruvkaStats stats;

  // some boilerplate for running one boruvka step/round
  VertexLookupTable vertex_table;
  auto do_boruvka_step_with_graph = [&](auto &graph) {
    bool const stop_boruvka =
        stop_distributed_boruvka(graph, grid_comm.global_comm(), algo_params);
    if (stop_boruvka) {
      vertex_table = CompactVertices::execute(graph, grid_comm.global_comm());
      augmented_edges = std::move(graph.edges());
      return false;
    }
    std::tie(augmented_edges, mst_edge_ids) = boruvka_step(
        graph, std::move(mst_edge_ids), grid_comm, nullptr, algo_params, stats);
    return true;
  };

  // do boruvka iterations
  for (std::size_t boruvka_iteration = 0; /*true*/; ++boruvka_iteration) {
    stats.distributed_boruvka_iterations++;

    timer().synchronize_and_start("boruvka_iteration--" +
                                  std::to_string(boruvka_iteration));
    // distinguishin which graph type should actual be run
    bool const continue_boruvka_computation =
        ::internal::construct_graph_and_run_step(algo_params, augmented_edges,
                                                 boruvka_iteration,
                                                 do_boruvka_step_with_graph);
    timer().stop_and_append();
    if (!continue_boruvka_computation) {
      break;
    }
  }
  mst_edge_ids = boruvka_basecase(augmented_edges, std::move(mst_edge_ids),
                                  grid_comm.global_comm(), stats);
  return mst_edge_ids;
}

std::vector<WEdge> boruvka(AlgoParameters const &algo_params,
                           std::vector<WEdge> &&edges) {
  auto gather_root_logger = spdlog::get("gather");
  using namespace kamping;
  using namespace kamping::measurements;
  mpi::MultithreadComm comm;
  comm.set_thread_size(algo_params.num_threads);

  switch (algo_params.compression_level) {
  case CompressionLevel::do_not_compress: {
    timer().synchronize_and_start("input_compression");
    UncompressedGraph<WEdge, WEdgeId> input_data(std::move(edges));
    timer().stop_and_append();
    timer().synchronize_and_start("local_graph_reduction");
    auto [reduced_edges, mst_edge_ids] =
        preprocessing(algo_params, input_data.get_wedges_with_id(), comm);

    timer().stop_and_append();
    counter().add("edges_after_discard",
                  static_cast<std::int64_t>(reduced_edges.size()));
    timer().synchronize_and_start("boruvka_core");
    mst_edge_ids = boruvka_core(algo_params, std::move(reduced_edges),
                                std::move(mst_edge_ids), comm);
    timer().stop_and_append();
    auto input_edges = input_data.extract_wedges();
    return RedistributeMstEdges{comm}.execute(
        std::span<WEdge const>{input_edges},
        std::span<GlobalEdgeId const>{mst_edge_ids});
  }
  default: {
    return {};
  }
  }
}

} // namespace kamsta
