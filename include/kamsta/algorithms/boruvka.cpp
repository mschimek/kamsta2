#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif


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

namespace kamsta {
std::vector<WEdge> boruvka(AlgoParameters const &algo_params,
                           std::vector<WEdge> &&edges) {
  auto gather_root_logger = spdlog::get("gather");
  using namespace kamping;
  using namespace kamping::measurements;
  mpi::MultithreadComm comm;
  mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> grid_comm(
      comm, algo_params.max_ranks_per_compute_node);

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
                                std::move(mst_edge_ids), grid_comm);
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
