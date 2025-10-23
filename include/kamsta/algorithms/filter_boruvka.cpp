#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "algorithms/boruvka_substeps/misc.hpp"
#include "algorithms/filter_substeps/rename_edges.hpp"
#include "datastructures/edge_view.hpp"
#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/filter_substeps/edge_partitioning.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"

#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"

#include <spdlog/fmt/bundled/ranges.h>
#include <vector>

namespace kamsta {
template <typename Comm>
std::size_t global_number_vertices(Comm const &comm,
                                   std::span<WEdgeId const> edges) {
  using namespace kamping;

  VId max_vertex = edges.empty() ? 0u : edges.back().get_src();
  if (comm.allreduce_single(send_buf(edges.empty()),
                            op(ops::logical_and<>{}))) {
    return 0;
  }
  VId n = 1 + comm.allreduce_single(send_buf(max_vertex), op(ops::max<>{}));
  return static_cast<std::size_t>(n);
}

inline default_init_vector<GlobalEdgeId>
filter_boruvka_core(AlgoParameters const &algo_params,
                    default_init_vector<WEdgeId> augmented_edges,
                    default_init_vector<GlobalEdgeId> mst_edge_ids,
                    mpi::MultithreadComm const &comm) {
  using namespace kamping;
  mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> grid_comm(
      comm, algo_params.max_ranks_per_compute_node);

  auto gather_root_logger = spdlog::get("gather");
  std::size_t const global_n =
      global_number_vertices(grid_comm.global_comm(), augmented_edges);
  std::size_t const global_m = grid_comm.global_comm().allreduce_single(
      send_buf(augmented_edges.size()), op(std::plus<>{}));
  ParentArray parent_array(grid_comm, global_n);

  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("initial edges {}"),
                      augmented_edges);
  auto [light_edges, heavy_edges] =
      partition_edges(std::move(augmented_edges), grid_comm.global_comm());

  SPDLOG_LOGGER_DEBUG(gather_root_logger,
                      fmt::runtime("light size {} heavy {}"),
                      light_edges.size(), heavy_edges.size());

  mst_edge_ids = boruvka_core(algo_params, std::move(light_edges),
                              std::move(mst_edge_ids), parent_array, grid_comm);

  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("light mst edges {}"),
                      mst_edge_ids);
  parent_array.shortcut();
  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("parent array {}"),
                      parent_array.get_local_array());

  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("heavy edges {}"),
                      heavy_edges);
  heavy_edges = rename_edges(std::move(heavy_edges), parent_array, grid_comm);
  SPDLOG_LOGGER_DEBUG(gather_root_logger,
                      fmt::runtime("filtered heavy edges {}"),
                      heavy_edges.size());

  SPDLOG_LOGGER_DEBUG(gather_root_logger,
                      fmt::runtime("heavy edges renamed {}"), heavy_edges);
  heavy_edges = sort(std::span<WEdgeId const>{heavy_edges}, grid_comm,
                     SrcDstWeightIdOrder<WEdgeId>{});
  mst_edge_ids = boruvka_core(algo_params, std::move(heavy_edges),
                              std::move(mst_edge_ids), parent_array, grid_comm);

  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("all mst edges {}"),
                      mst_edge_ids);

  return mst_edge_ids;
}

std::vector<WEdge> filter_boruvka(AlgoParameters const &algo_params,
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
    timer().synchronize_and_start("filter_boruvka_core");
    mst_edge_ids = filter_boruvka_core(algo_params, std::move(reduced_edges),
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
