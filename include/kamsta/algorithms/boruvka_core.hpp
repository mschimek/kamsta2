#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include <kamping/spdlog_adapter/logging.hpp>


#include "kamsta/algorithms/boruvka_substeps/component_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/twolevel_samplesort.hpp"
#include "kamsta/utils/statistics.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

// #define REORDERING_BARRIER asm volatile("" ::: "memory");

template <typename Graph, typename Comm>
auto boruvka_step(Graph &graph, default_init_vector<GlobalEdgeId> mst_edge_ids,
                  Comm const &grid_comm, ParentArray *parent_array,
                  AlgoParameters const &algo_params,
                  stats::BoruvkaStats &stats) {
  using namespace kamping;
  using namespace kamping::measurements;

  auto gather_root_logger = spdlog::get("gather");
  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("after graph init: {}"),
                      graph.edges());

  stats.num_edges_at_start.push_back(graph.edges().size());
  stats.num_vertices_at_start.push_back(graph.local_n());

  timer().synchronize_and_start("compute_min_edges");
  auto const &min_edge_idxs = FindMinimumEdgeInParallel::execute(graph);
  timer().stop_and_append();

  timer().synchronize_and_start("compute_component_roots");
  auto vertex_representatives =
      ComputeComponentRoots{min_edge_idxs, graph, comm_world(),
                            algo_params.num_threads}
          .execute();
  timer().stop_and_append();

  SPDLOG_LOGGER_DEBUG(gather_root_logger, "vertex repres: {}",
                      vertex_representatives.to_string(graph));

  timer().synchronize_and_start("add_mst_edges");
  add_mst_edges(mst_edge_ids, vertex_representatives,
                std::span<LocalEdgeId const>{min_edge_idxs},
                std::span<WEdgeId const>{graph.edges()});
  timer().stop_and_append();

  timer().synchronize_and_start("contract_components");
  SPDLOG_DEBUG("contract components");
  ComponentContraction{graph, vertex_representatives, comm_world(),
                       algo_params.num_threads}
      .compute_representatives();

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      "vertex repres after pointer doubling:\n{}",
                      vertex_representatives.to_string(graph));
  vertex_representatives.clear_marks();
  timer().stop_and_append();

  if (parent_array) {
    // update parent array
  }

  timer().synchronize_and_start("exchange_component_roots");
  SPDLOG_DEBUG("before exchange component roots");
  auto remote_vertex_representatives =
      ExchangeVertexNames{graph, grid_comm.global_comm()}.execute(
          vertex_representatives);
  timer().stop_and_append();

  timer().synchronize_and_start("rename_edges");
  EdgeProcessor edge_processor{graph};
  edge_processor.rename_edges(vertex_representatives,
                              remote_vertex_representatives);
  timer().stop_and_append();

  timer().synchronize_and_start("remove_self_loops");
  SPDLOG_DEBUG("before remove self loops");
  edge_processor.remove_self_loops();
  SPDLOG_DEBUG("after remove_self_loops");
  timer().stop_and_append();

  timer().synchronize_and_start("global_sort_edges");
  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("before sort: {}"),
                      graph.edges());
  auto recv_edges = sort(std::span<WEdgeId const>{graph.edges()}, grid_comm,
                         SrcDstWeightIdOrder<WEdgeId>{});
  SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("after sort: {}"),
                      recv_edges);
  KASSERT(is_sorted(std::span<WEdgeId const>{recv_edges},
                    grid_comm.global_comm(), SrcDstWeightIdOrder<WEdgeId>{}));
  stats.num_edges_after_redistribution.push_back(recv_edges.size());
  timer().stop_and_append();

  timer().synchronize_and_start("duplicate_removal");
  SPDLOG_DEBUG("before duplicate removal");
  recv_edges = DuplicateRemoval::execute(std::span<WEdgeId const>{recv_edges},
                                         grid_comm.global_comm());
  SPDLOG_DEBUG("num_edges after duplicate {}", augmented_edges.size());
  SPDLOG_DEBUG("after duplicate removal");
  stats.num_edges_after_duplicate_removal.push_back(recv_edges.size());
  SPDLOG_DEBUG("num_edges {}", augmented_edges.size());
  timer().stop_and_append();
  return std::make_tuple(std::move(recv_edges), std::move(mst_edge_ids));
}

auto boruvka_basecase(default_init_vector<WEdgeId> augmented_edges,
                      default_init_vector<GlobalEdgeId> mst_edge_ids,
                      mpi::MultithreadComm const &comm,
                      stats::BoruvkaStats &stats) {
  using namespace kamping;
  using namespace kamping::measurements;
  timer().synchronize_and_start("base_case");
  ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(),
                        SrcDstWeightOrder<WEdgeId>{});
  VId const max_vertex =
      get_maximum_source_vertex(is_sorted_tag, augmented_edges);
  [[maybe_unused]] std::size_t const n =
      comm.allreduce_single(send_buf(max_vertex + 1ull), op(ops::max<>{}));
  auto base_case_mst_edge_ids =
      dense_boruvka_allreduce(n, std::span{augmented_edges});
  stats.commit();
  mst_edge_ids.insert(mst_edge_ids.end(), base_case_mst_edge_ids.begin(),
                      base_case_mst_edge_ids.end());
  timer().stop_and_append();
  return mst_edge_ids;
}
} // namespace kamsta
