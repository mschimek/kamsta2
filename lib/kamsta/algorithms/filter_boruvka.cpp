#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/filter_substeps/edge_partitioning.hpp"
#include "kamsta/algorithms/filter_substeps/filtering.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"

#include "kamsta/parlay/warnings_guard/hash_table.hpp"

#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"

#include <spdlog/fmt/bundled/ranges.h>
#include <vector>

namespace kamsta {

namespace {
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
      algo_params.filter_parameters.local_edge_threshold_number *
      comm.size() * comm.thread_size();
  const bool graph_is_small = (num_global_edges < threshold_size_edges);
  const double avg_degree =
      static_cast<double>(num_global_edges) /
      static_cast<double>(graph_params.initial_global_num_vertices);
  const bool graph_is_sparse =
      (avg_degree < algo_params.filter_parameters.basecase_degree_threshold);

  spdlog::get("root")->critical("Stop recursion: {} {} {}", graph_is_empty, graph_is_small, graph_is_sparse);
  const bool stop_recursion_flag =
      graph_is_empty || graph_is_small || graph_is_sparse;
  return stop_recursion_flag;
}

bool stop_right_recursion(AlgoParameters const &algo_params,
                          std::size_t local_num_heavy_edges,
                          mpi::MultithreadComm const &comm) {
  using namespace kamping;
  std::size_t const global_num_heavy_edges =
      comm.allreduce_single(send_buf(local_num_heavy_edges), op(std::plus<>{}));

  const std::size_t threshold_size_edges =
      algo_params.filter_parameters.stop_right_recursion_threshold_per_pe *
      comm.size() * comm.thread_size();
  const bool graph_is_small = (global_num_heavy_edges < threshold_size_edges);
  return graph_is_small;
}

Result recursive_call(
    AlgoParameters const &algo_params, GraphParams const &graph_params,
    default_init_vector<WEdgeId> edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids, ParentArray &parent_array,
    mpi::GridCommunicator<mpi::MultithreadComm> const &grid_comm) {
  using namespace kamping;
  using namespace kamping::measurements;
  auto &recursion_tracker = get_recursion_tracker();
  auto const agg_ops = measurements::min_max_sum_agg_ops();

  counter().add("edges--" + recursion_tracker.get_path(),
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

  counter().add("light_edges--" + recursion_tracker.get_path(),
                static_cast<std::int64_t>(light_edges.size()), agg_ops);
  counter().add("heavy_edges--" + recursion_tracker.get_path(),
                static_cast<std::int64_t>(heavy_edges.size()), agg_ops);

  timer().synchronize_and_start("filter-boruvka-left");
  recursion_tracker.descend_left();
  Result result =
      recursive_call(algo_params, graph_params, std::move(light_edges),
                     std::move(mst_edge_ids), parent_array, grid_comm);
  recursion_tracker.return_back();
  timer().stop_and_append();

  timer().synchronize_and_start("filter-edges");
  counter().add("leftover_edges--" + recursion_tracker.get_path(),
                static_cast<std::int64_t>(result.leftover_edges.size()),
                agg_ops);
  heavy_edges =
      do_global_edge_filtering(parent_array, grid_comm, std::move(heavy_edges),
                               std::move(result.leftover_edges));
  result.leftover_edges.clear();
  timer().stop_and_append();
  {
      std::size_t global_num_vertices          = parent_array.global_num_vertices();
      std::size_t global_num_isolated_vertices = parent_array.global_num_isolated_vertices();
      SPDLOG_LOGGER_INFO(
          spdlog::get("root"),
          "global number remaining vertices {} isolated vertices {}",
          global_num_vertices,
          global_num_isolated_vertices
      );
  }

  if (!stop_right_recursion(algo_params, heavy_edges.size(),
                            grid_comm.global_comm())) {
    timer().synchronize_and_start("filter-boruvka-right");
    {
      timer().synchronize_and_start("redistribute-edges-before-recursion");
      heavy_edges = sorting::sort_dispatch(
          std::move(heavy_edges), grid_comm, SrcDstWeightIdOrder<WEdgeId>{},
          algo_params.twolevel_sorting_threshold,
          algo_params.memory_log_level);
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
  {
      std::size_t global_num_vertices          = parent_array.global_num_vertices();
      std::size_t global_num_isolated_vertices = parent_array.global_num_isolated_vertices();
      SPDLOG_LOGGER_INFO(
          spdlog::get("root"),
          "before returning global number remaining vertices {} isolated vertices {}",
          global_num_vertices,
          global_num_isolated_vertices
      );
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

template <typename Edges>
auto compute_isolated_vertices(Edges const& edges) -> default_init_vector<IndexValue<std::uint8_t>> {
    VertexRange                       vertex_range(std::span{edges}, false);
    default_init_vector<std::uint8_t> is_isolated(vertex_range.size());
    parallel_for(0, is_isolated.size(), [&](std::size_t idx) { is_isolated[idx] = 1; });

    if (!edges.empty()) {
        {
            // handle first edge
            auto local_src         = vertex_range.to_local_index(edges.front().get_src());
            is_isolated[local_src] = 0;
        }
        parallel_for(1, edges.size(), [&](std::size_t idx) {
            if (edges[idx - 1].get_src() != edges[idx].get_src()) {
                auto local_src         = vertex_range.to_local_index(edges[idx].get_src());
                is_isolated[local_src] = 0;
            }
        });
    }
    default_init_vector<IndexValue<std::uint8_t>> is_isolated_with_index;
    for (LocalVId i = 0; i < is_isolated.size(); ++i) {
        if (is_isolated[i]) {
            is_isolated_with_index.emplace_back(vertex_range.to_global_index(i), 1);
        }
    }
    return is_isolated_with_index;
}

auto filter_boruvka_impl(AlgoParameters const &algo_params,
                         default_init_vector<WEdgeId> augmented_edges,
                         default_init_vector<GlobalEdgeId> mst_edge_ids,
                         mpi::MultithreadComm const &comm) {
  using namespace kamping;
  using namespace kamping::measurements;
  mpi::GridCommunicator<mpi::MultithreadComm> grid_comm(
      comm, algo_params.max_ranks_per_compute_node);

  GraphParams const graph_params{get_num_local_vertices(augmented_edges),
                                 augmented_edges.size(), comm};

  auto gather_root_logger = spdlog::get("gather");
  std::size_t const global_n =
      global_number_vertices(grid_comm.global_comm(), augmented_edges);
  auto isolated_vertices = compute_isolated_vertices(augmented_edges);
  ParentArray parent_array(grid_comm, isolated_vertices, global_n);

  Result r =
      recursive_call(algo_params, graph_params, std::move(augmented_edges),
                     std::move(mst_edge_ids), parent_array, grid_comm);
  std::size_t const global_num_leftover_edges =
      grid_comm.global_comm().allreduce_single(
          send_buf(r.leftover_edges.size()), op(std::plus{}));
  if (global_num_leftover_edges > 0u) {
    timer().synchronize_and_start("leftover-mst-call");
    timer().synchronize_and_start("redistribute-edges");
    r.leftover_edges = sorting::sort_dispatch(
        std::move(r.leftover_edges), grid_comm, SrcDstWeightIdOrder<WEdgeId>{},
        algo_params.twolevel_sorting_threshold,
        algo_params.memory_log_level);
    timer().stop_and_append();

    r.mst_edge_ids = boruvka_core(algo_params, std::move(r.leftover_edges),
                                  std::move(r.mst_edge_ids), grid_comm);
    timer().stop_and_append();
  }
  return r.mst_edge_ids;
}
BoruvkaResult filter_boruvka_setup(AlgoParameters const &algo_params,
                                   std::vector<WEdge> &&edges,
                                   mpi::MultithreadComm &comm) {
  auto gather_root_logger = spdlog::get("gather");
  using namespace kamping;
  using namespace kamping::measurements;
  comm.set_thread_size(algo_params.num_threads);
  timer().synchronize_and_start("local_converting");
  default_init_vector<WEdge> d_edges(edges.size());
  parallel_for(0u, edges.size(),
               [&](std::size_t i) { d_edges[i] = std::move(edges[i]); });
  edges.clear();
  dump(std::move(edges));
  timer().stop_and_append();

  timer().synchronize_and_start("local_graph_reduction");
  auto [reduced_edges, mst_edges] =
      preprocessing_new(algo_params, std::move(d_edges), comm);
  timer().stop_and_append();

  BoruvkaResult result_object;
  switch (algo_params.compression_level) {
  case CompressionLevel::do_not_compress: {
    timer().synchronize_and_start("input_compression");
    counter().add("edges_after_discard",
                  static_cast<std::int64_t>(reduced_edges.size()));
    UncompressedGraph<WEdge, WEdgeId> input_data(reduced_edges);
    dump(std::move(reduced_edges));
    timer().stop_and_append();
    timer().synchronize_and_start("filter_boruvka_core");
    default_init_vector<GlobalEdgeId> mst_edge_ids;
    mst_edge_ids =
        filter_boruvka_impl(algo_params, input_data.get_wedges_with_id(),
                            std::move(mst_edge_ids), comm);
    timer().stop_and_append();
    auto input_edges = input_data.extract_wedges();
    result_object.mst_edges = RedistributeMstEdges{comm}.execute(
        std::span<WEdge const>{input_edges},
        std::span<GlobalEdgeId const>{mst_edge_ids});
    result_object.mst_edge_ids = std::move(mst_edge_ids);
    result_object.mst_edges.insert(result_object.mst_edges.end(), mst_edges.begin(), mst_edges.end());
    break;
  }
  default: {
    std::abort();
  }
  }
  return result_object;
}
} // namespace

BoruvkaResult filter_boruvka_debug(AlgoParameters const &algo_params,
                                   std::vector<WEdge> &&edges) {
  mpi::MultithreadComm comm;
  return filter_boruvka_setup(algo_params, std::move(edges), comm);
}

std::vector<WEdge> filter_boruvka(AlgoParameters const &algo_params,
                                  std::vector<WEdge> &&edges) {
  mpi::MultithreadComm comm;
  return filter_boruvka_setup(algo_params, std::move(edges), comm).mst_edges;
}
} // namespace kamsta
