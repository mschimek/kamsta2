#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/spdlog.h>

#include <kamping/spdlog_adapter/logging.hpp>

#include "ips4o.hpp"

#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_edge_statistics.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_edge_reduction.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/local_vertex_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/misc.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/mpi/multithread_communicator.hpp"
#include "kamsta/utils/mpi/shift_communication_patterns.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/twolevel_samplesort.hpp"
#include "kamsta/utils/statistics.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

// #define REORDERING_BARRIER asm volatile("" ::: "memory");

inline default_init_vector<GlobalEdgeId>
boruvka_core(AlgoParameters const &algo_params,
             default_init_vector<WEdgeId> augmented_edges,
             default_init_vector<GlobalEdgeId> mst_edge_ids,
             mpi::MultithreadComm const &comm) {
  using namespace kamping;
  using namespace kamping::measurements;
  mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> grid_comm(
      comm, algo_params.max_ranks_per_compute_node);

  stats::BoruvkaStats stats;

  auto gather_root_logger = spdlog::get("gather");

  for (std::size_t boruvka_iteration = 0; /*true*/; ++boruvka_iteration) {
    stats.distributed_boruvka_iterations++;
    auto with_graph = [&](auto &graph) {
      SPDLOG_LOGGER_DEBUG(gather_root_logger,
                          fmt::runtime("after graph init: {}"), graph.edges());

      stats.num_edges_at_start.push_back(graph.edges().size());
      stats.num_vertices_at_start.push_back(graph.local_n());
      bool const break_loop =
          stop_distributed_boruvka(graph, comm, algo_params);
      if (break_loop) {
        CompactVertices::execute(graph, comm);
        return std::make_pair(std::move(graph.edges()), false);
      }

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

      timer().synchronize_and_start("exchange_component_roots");
      SPDLOG_DEBUG("before exchange component roots");
      auto remote_vertex_representatives =
          ExchangeVertexNames{graph, comm}.execute(vertex_representatives);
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
      augmented_edges = sort(std::span<WEdgeId const>{graph.edges()}, grid_comm,
                             SrcDstWeightIdOrder<WEdgeId>{});
      SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("after sort: {}"),
                          augmented_edges);
      KASSERT(is_sorted(std::span<WEdgeId const>{augmented_edges}, comm,
                        SrcDstWeightIdOrder<WEdgeId>{}));
      stats.num_edges_after_redistribution.push_back(augmented_edges.size());
      timer().stop_and_append();

      timer().synchronize_and_start("duplicate_removal");
      SPDLOG_DEBUG("before duplicate removal");
      augmented_edges = DuplicateRemoval::execute(
          std::span<WEdgeId const>{augmented_edges}, comm);
      SPDLOG_DEBUG("num_edges after duplicate {}", augmented_edges.size());
      SPDLOG_DEBUG("after duplicate removal");
      stats.num_edges_after_duplicate_removal.push_back(augmented_edges.size());
      SPDLOG_DEBUG("num_edges {}", augmented_edges.size());
      timer().stop_and_append();
      return std::make_pair(std::move(augmented_edges), true);
    };

    SPDLOG_LOGGER_DEBUG(gather_root_logger,
                        fmt::runtime("in iteration: {} edges size: {}"),
                        boruvka_iteration, augmented_edges.size());

    timer().synchronize_and_start("boruvka_iteration--" +
                                  std::to_string(boruvka_iteration)); //quick hack to get distinguishable timer output
    bool continue_boruvka_computation = true;
    if (boruvka_iteration == 0) {
      timer().synchronize_and_start("graph_construction");
      if (algo_params.vertex_compaction_level ==
          VertexCompactificationLevel::compact_in_first_round) {
        ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end());
        constexpr bool compact_vertices = true;
        DistributedGraph<WEdgeId, compact_vertices> graph(
            std::move(augmented_edges));
        timer().stop_and_append();
        std::tie(augmented_edges, continue_boruvka_computation) =
            with_graph(graph);
      } else {
        constexpr bool compact_vertices = false;
        DistributedGraph<WEdgeId, compact_vertices> graph(
            std::move(augmented_edges));
        timer().stop_and_append();
        std::tie(augmented_edges, continue_boruvka_computation) =
            with_graph(graph);
      }

    } else {
      timer().synchronize_and_start("graph_construction");
      constexpr bool compact_vertices = true;
      DistributedGraph<WEdgeId, compact_vertices> graph(
          std::move(augmented_edges));
      timer().stop_and_append();
      std::tie(augmented_edges, continue_boruvka_computation) =
          with_graph(graph);
    }

    timer().stop_and_append();
    if (!continue_boruvka_computation) {
      break;
    }
  }
  timer().synchronize_and_start("base_case");
  ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(),
                        SrcDstWeightOrder<WEdgeId>{});
  VId const max_vertex =
      get_maximum_source_vertex(is_sorted_tag, augmented_edges);
  [[maybe_unused]] std::size_t const n =
      comm.allreduce_single(send_buf(max_vertex + 1ull), op(ops::max<>{}));
  // auto base_case_mst_edge_ids          = gather_mst(std::span<WEdgeId
  // const>{augmented_edges}, return_edge_ids_tag);
  auto base_case_mst_edge_ids2 =
      dense_boruvka_allreduce(n, std::span{augmented_edges});
  stats.commit();
  mst_edge_ids.insert(mst_edge_ids.end(), base_case_mst_edge_ids2.begin(),
                      base_case_mst_edge_ids2.end());
  timer().stop_and_append();

  return mst_edge_ids;
}

// inline std::vector<WEdge> boruvka_preprocessing(AlgoParameters const&
// algo_params, std::vector<WEdge>&& edges) {}

inline std::pair<default_init_vector<WEdgeId>,
                 default_init_vector<GlobalEdgeId>>
preprocessing(AlgoParameters const &algo_params,
              default_init_vector<WEdgeId> edges,
              mpi::MultithreadComm const &comm) {

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt ::runtime("graph input: {}"),
                      edges);
  default_init_vector<GlobalEdgeId> mst_edge_ids;
  if (algo_params.local_reduction_level == LocalReductionLevel::none) {
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }

  EdgeView<WEdgeId> edge_view(std::span{edges}, false);
  // execute local preprocessing only if the graph is sufficiently local
  auto const edge_stats = compute_edge_stats(
      edge_view.edges().size(), edge_view.get_num_strictly_contained_edges());
  if (edge_stats.local_edge_ratio() <
      algo_params.local_reduction_edge_threshold) {
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }

  switch (algo_params.local_reduction_level) {
  case kamsta::LocalReductionLevel::local_edge_reduction: {
    return std::make_pair(discard_local_non_mst_edges(edge_view),
                          std::move(mst_edge_ids));
  }
  case kamsta::LocalReductionLevel::local_contraction: {
    auto res = local_vertex_contraction(
        std::move(edges), edge_view.vertex_range(), mst_edge_ids, comm);
    return std::make_pair(std::move(res), std::move(mst_edge_ids));
  }
  case kamsta::LocalReductionLevel::none: {
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }
  default:
    return std::make_pair(std::move(edges), std::move(mst_edge_ids));
  }
}

inline std::vector<WEdge> boruvka(AlgoParameters const &algo_params,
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
