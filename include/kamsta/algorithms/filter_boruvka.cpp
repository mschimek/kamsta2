#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "algorithms/boruvka_substeps/misc.hpp"
#include "datastructures/edge_view.hpp"
#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/filter_substeps/edge_partitioning.hpp"
#include "kamsta/algorithms/filter_substeps/filtering.hpp"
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
filter_boruvka_core2(AlgoParameters const &algo_params,
                     default_init_vector<WEdgeId> augmented_edges,
                     default_init_vector<GlobalEdgeId> mst_edge_ids,
                     mpi::MultithreadComm const &comm) {
  using namespace kamping;
  using namespace kamping::measurements;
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

  timer().synchronize_and_start("filter-boruvka-left");
  mst_edge_ids = boruvka_core(algo_params, std::move(light_edges),
                              std::move(mst_edge_ids), parent_array, grid_comm);
  timer().stop_and_append();

  timer().synchronize_and_start("filter-edges");
  heavy_edges = do_global_edge_filtering(parent_array, grid_comm,
                                         std::move(heavy_edges), {});
  timer().stop_and_append();

  timer().synchronize_and_start("filter-boruvka-right");
  mst_edge_ids = boruvka_core(algo_params, std::move(heavy_edges),
                              std::move(mst_edge_ids), parent_array, grid_comm);
  timer().stop_and_append();

  return mst_edge_ids;
}

struct Result {
  default_init_vector<GlobalEdgeId> mst_edge_ids;
  default_init_vector<WEdgeId> leftover_edges;
};

struct GraphParams {
  template <typename Comm>
  GraphParams(std::size_t local_num_vertices, std::size_t local_num_edges,
              Comm const &comm) {
    using namespace kamping;
    initial_global_num_vertices =
        comm.allreduce_single(send_buf(local_num_vertices), op(std::plus<>{}));
    initial_global_num_edges =
        comm.allreduce_single(send_buf(local_num_edges), op(std::plus<>{}));
  }
  std::size_t initial_global_num_edges;
  std::size_t initial_global_num_vertices;
};

class RecursionTracker {
public:
  void descend_left() { computational_path.push_back('L'); }
  void descend_right() { computational_path.push_back('R'); }
  void return_back() {
    KASSERT(computational_path.size() > 0);
    computational_path.resize(computational_path.size() - 1);
  }
  std::string get_path() const { return computational_path; }

private:
  std::string computational_path;
};

RecursionTracker &get_recursion_tracker() {
  static RecursionTracker tracker;
  return tracker;
}

bool stop_recursion(AlgoParameters const &algo_params,
                    GraphParams const &graph_params,
                    std::size_t local_num_edges,
                    mpi::MultithreadComm const &comm) {
  using namespace kamping;
  std::size_t const num_global_edges =
      comm.allreduce_single(send_buf(local_num_edges), op(std::plus<>{}));
  const bool graph_is_empty = (num_global_edges == 0u);

  const std::size_t threshold_size_edges =
      10'000u * comm.size() * comm.thread_size();
  const bool graph_is_small = (num_global_edges < threshold_size_edges);
  const double avg_degree =
      num_global_edges /
      static_cast<double>(graph_params.initial_global_num_vertices);
  const bool graph_is_sparse =
      (avg_degree < algo_params.filter_parameters.basecase_degree_threshold);

  const bool stop_recursion_flag =
      graph_is_empty || graph_is_small || graph_is_sparse;
  return stop_recursion_flag;
}

bool stop_right_recursion(AlgoParameters const &algo_params,
                          GraphParams const &graph_params,
                          std::size_t local_num_heavy_edges,
                          mpi::MultithreadComm const &comm) {
  using namespace kamping;
  std::size_t const global_num_heavy_edges =
      comm.allreduce_single(send_buf(local_num_heavy_edges), op(std::plus<>{}));

  const std::size_t threshold_size_edges =
      algo_params.filter_parameters.stop_right_recursion_threshold_per_pe *
      comm.size() * comm.thread_size();
  const bool graph_is_small = (global_num_heavy_edges < threshold_size_edges);

  const bool stop_rirecursion_flag = graph_is_small;
  return graph_is_small;
}

Result recursive_call(
    AlgoParameters const &algo_params, GraphParams const &graph_params,
    default_init_vector<WEdgeId> edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids, ParentArray &parent_array,
    mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> const &grid_comm) {
  using namespace kamping;
  using namespace kamping::measurements;
  auto &recursion_tracker = get_recursion_tracker();
  auto const agg_ops = {GlobalAggregationMode::sum, GlobalAggregationMode::max,
                        GlobalAggregationMode::min};

  measurements::counter().add("edges--" + recursion_tracker.get_path(),
                              static_cast<std::int64_t>(edges.size()), agg_ops);

  if (stop_recursion(algo_params, graph_params, edges.size(),
                     grid_comm.global_comm())) {

    timer().synchronize_and_start("basecase-dist-boruvka");
    Result r{.mst_edge_ids = boruvka_core(
                 algo_params, std::move(edges), std::move(mst_edge_ids),
                 parent_array, grid_comm, recursion_tracker.get_path()),
             .leftover_edges = {}};
    timer().stop_and_append();
    return r;
  }

  auto [light_edges, heavy_edges] =
      partition_edges(std::move(edges), grid_comm.global_comm());

  measurements::counter().add("light_edges--" + recursion_tracker.get_path(),
                              static_cast<std::int64_t>(light_edges.size()),
                              agg_ops);
  measurements::counter().add("heavy_edges--" + recursion_tracker.get_path(),
                              static_cast<std::int64_t>(heavy_edges.size()),
                              agg_ops);

  timer().synchronize_and_start("filter-boruvka-left");
  recursion_tracker.descend_left();
  Result result =
      recursive_call(algo_params, graph_params, std::move(light_edges),
                     std::move(mst_edge_ids), parent_array, grid_comm);
  recursion_tracker.return_back();
  timer().stop_and_append();

  timer().synchronize_and_start("filter-edges");
  measurements::counter().add(
      "leftover_edges--" + recursion_tracker.get_path(),
      static_cast<std::int64_t>(result.leftover_edges.size()), agg_ops);
  heavy_edges =
      do_global_edge_filtering(parent_array, grid_comm, std::move(heavy_edges),
                               std::move(result.leftover_edges));
  result.leftover_edges.clear();
  timer().stop_and_append();

  if (!stop_right_recursion(algo_params, graph_params, heavy_edges.size(),
                            grid_comm.global_comm())) {
    timer().synchronize_and_start("filter-boruvka-right");
    {
      timer().synchronize_and_start("redistribute-edges-before-recursion");
      heavy_edges = sort(std::span<WEdgeId const>{heavy_edges}, grid_comm,
                         SrcDstWeightIdOrder<WEdgeId>{});
      timer().stop_and_append();
    }
    recursion_tracker.descend_right();
    result =
        recursive_call(algo_params, graph_params, std::move(heavy_edges),
                       std::move(result.mst_edge_ids), parent_array, grid_comm);
    recursion_tracker.return_back();
    timer().stop_and_append();
  } else {
    result.leftover_edges = std::move(heavy_edges);
  }
  return result;
}

std::size_t get_num_local_vertices(std::span<WEdgeId> edges) {
  if (edges.empty()) {
    return 0u;
  }
  auto [min_it, max_it] = find_min_max(edges);
  return 1u + (max_it->get_src() - min_it->get_src());
}

auto filter_boruvka_impl(AlgoParameters const &algo_params,
                         default_init_vector<WEdgeId> augmented_edges,
                         default_init_vector<GlobalEdgeId> mst_edge_ids,
                         mpi::MultithreadComm const &comm) {
  using namespace kamping;
  using namespace kamping::measurements;
  mpi::MemoryAwareGridCommmunicator<mpi::MultithreadComm> grid_comm(
      comm, algo_params.max_ranks_per_compute_node);

  GraphParams const graph_params{get_num_local_vertices(augmented_edges),
                                 augmented_edges.size(), comm};

  auto gather_root_logger = spdlog::get("gather");
  std::size_t const global_n =
      global_number_vertices(grid_comm.global_comm(), augmented_edges);
  std::size_t const global_m = grid_comm.global_comm().allreduce_single(
      send_buf(augmented_edges.size()), op(std::plus<>{}));
  ParentArray parent_array(grid_comm, global_n);

  Result r =
      recursive_call(algo_params, graph_params, std::move(augmented_edges),
                     std::move(mst_edge_ids), parent_array, grid_comm);
  if (!r.leftover_edges.empty()) {
    timer().synchronize_and_start("leftover-mst-call");
    timer().synchronize_and_start("redistribute-edges");
    r.leftover_edges = sort(std::span<WEdgeId const>{r.leftover_edges},
                            grid_comm, SrcDstWeightIdOrder<WEdgeId>{});
    timer().stop_and_append();

    r.mst_edge_ids = boruvka_core(algo_params, std::move(r.leftover_edges),
                                  std::move(r.mst_edge_ids), grid_comm);
    timer().stop_and_append();
  }
  return r.mst_edge_ids;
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
    mst_edge_ids = filter_boruvka_impl(algo_params, std::move(reduced_edges),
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
