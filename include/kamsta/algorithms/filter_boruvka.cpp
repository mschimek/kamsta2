#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "algorithms/boruvka_substeps/misc.hpp"
#include "datastructures/edge_view.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/filter_boruvka.hpp"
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

  std::size_t const n =
      global_number_vertices(grid_comm.global_comm(), augmented_edges);
  ParentArray parent_array(grid_comm, n);

  auto gather_root_logger = spdlog::get("gather");
  gather_root_logger->critical(fmt::runtime("edges: {}"), augmented_edges);
  std::size_t const slice_size = n / comm_world().size();
  std::vector<IndexValue<VId>> parent_updates(slice_size);
  for (std::size_t i = 0; i < slice_size; ++i) {
    parent_updates[i].index = i + comm_world().rank() * slice_size;
    parent_updates[i].value = 4;
  }
  if (comm_world().rank() == 0) {
    parent_updates[4].value = 2;
    parent_updates[3].value = 3;
    parent_updates[2].value = 1;
    parent_updates[1].value = 0;
    parent_updates[0].value = 0;
  }

  gather_root_logger->critical(fmt::runtime("parent array: {}"),
                               parent_array.get_local_array());
  parent_array.update(parent_updates);
  gather_root_logger->critical(fmt::runtime("parent array: {}"),
                               parent_array.get_local_array());
  parent_array.shortcut();
  gather_root_logger->critical(fmt::runtime("parent array: {}"),
                               parent_array.get_local_array());
  return {};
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
    mst_edge_ids = {}; // boruvka_core(algo_params, std::move(reduced_edges),
                       //           std::move(mst_edge_ids), comm);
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
