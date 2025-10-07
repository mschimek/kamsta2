#include "kagen/context.h"
#include <map>
#include <string>

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <backward.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/alltoall.hpp>
#include <kamping/collectives/reduce.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/printer.hpp>
#include <kamping/measurements/timer.hpp>
#include <kamping/nlohmann_json_adapter/printer.hpp>
#include <kamping/spdlog_adapter/logging.hpp>
#include <kassert/kassert.hpp>
#include <magic_enum/magic_enum.hpp>
#include <nlohmann/json.hpp>

#include "CLI_mpi.hpp"
#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/boruvka.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"

#include "benchmark_config.hpp"
#include "serialization.hpp"

#include <parlay/hash_table.h>

namespace mst {

namespace benchmark {

auto generate_graph(Parameters &params) {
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

bool check_result(std::vector<kamsta::WEdge> const _mst_edges,
                  std::vector<kamsta::WEdge> const &input_edges) {
  using namespace kamping;
  auto const expected_mst_edges =
      kamsta::gather_mst(std::span<kamsta::WEdge const>{input_edges});
  auto const expected_local_mst_weight =
      kamsta::accumulate_edge_weights(expected_mst_edges);
  auto const local_mst_weight = kamsta::accumulate_edge_weights(_mst_edges);
  auto const expected_mst_weight_sum = comm_world().allreduce_single(
      send_buf(expected_local_mst_weight), op(ops::plus<std::uint64_t>{}));
  auto const mst_weight_sum = comm_world().allreduce_single(
      send_buf(local_mst_weight), op(ops::plus<std::uint64_t>{}));
  if (expected_mst_weight_sum != mst_weight_sum) {
    spdlog::get("gather")->error("actual weight: {}, expected weight {}",
                                 mst_weight_sum, expected_mst_weight_sum);
    spdlog::get("gather")->critical("actual mst edges {}", _mst_edges);
  }
  comm_world().barrier();
  return expected_mst_weight_sum == mst_weight_sum;
}

std::vector<kamsta::WEdge>
run_algorithm(Parameters const &params, std::vector<kamsta::WEdge> &&edgelist) {
  kamsta::AlgoParameters algo_params = params.algo_params;
  // following parameters are not really (?) algo parameters, think about where
  // to place them
  algo_params.num_threads = params.num_threads;
  algo_params.max_ranks_per_compute_node = params.max_ranks_per_compute_node;
  switch (params.algorithm) {
  case Algorithm::gather_kruskal: {
    return kamsta::gather_mst(std::span<kamsta::WEdge const>{edgelist});
  }
  case Algorithm::boruvka: {
    return kamsta::boruvka(algo_params, std::move(edgelist));
  }
  case Algorithm::filter_boruvka: {
  }
  case Algorithm::boruvka_allreduce: {
    return kamsta::dense_boruvka_allreduce(algo_params, std::move(edgelist));
  }
  }
  return std::vector<kamsta::WEdge>{};
}

inline void print_as_jsonlist_to_file(std::vector<std::string> objects,
                                      std::string filename) {
  std::ofstream outstream(filename);
  outstream << "[" << std::endl;
  for (std::size_t i = 0; i < objects.size(); ++i) {
    if (i > 0) {
      outstream << "," << std::endl;
    }
    outstream << objects[i];
  }
  outstream << std::endl << "]" << std::endl;
}

struct Stats {
  template <typename T> void set_config(T const &config) { config_ = config; }
  void add_timer_output(nlohmann::ordered_json const &output) {
    timer_output_.push_back(output);
  }
  void add_counter_output(nlohmann::ordered_json const &output) {
    counter_output_.push_back(output);
  }
  void print(std::ostream &out) {
    if (kamping::comm_world().is_root()) {
      nlohmann::ordered_json json;
      json["config"] = config_;
      json["timer"] = timer_output_;
      json["counter"] = counter_output_;
      out << json.dump(2) << '\n';
    }
  }
  nlohmann::ordered_json config_;
  std::vector<nlohmann::ordered_json> timer_output_;
  std::vector<nlohmann::ordered_json> counter_output_;
};

void run_experiments(Parameters const &params,
                     std::vector<kamsta::WEdge> const &edgelist) {
  using namespace kamping;
  using namespace kamping::measurements;
  auto const &comm = kamping::comm_world();

  std::vector<std::string> timer_output;
  std::vector<std::string> counter_output;
  Stats stats;
  stats.set_config(params);
  for (std::size_t i = 0; i < params.num_iterations; ++i) {
    auto edgelist_copy = edgelist;
    timer().clear();
    counter().clear();
    timer().synchronize_and_start("overall_algorithm");
    auto const mst_edges = run_algorithm(params, std::move(edgelist_copy));
    timer().stop_and_append();
    auto const mst_weight = kamsta::accumulate_edge_weights(mst_edges);
    auto const total_weight =
        comm.allreduce_single(send_buf(mst_weight), op(ops::plus<>{}));
    auto const total_num_edges =
        comm.allreduce_single(send_buf(mst_edges.size()), op(ops::plus<>{}));
    if (comm.is_root()) {
      std::cout << "MSTWeight=" << total_weight << " #edges=" << total_num_edges
                << std::endl;
    }
    counter().add("mst_weight", mst_weight,
                  {GlobalAggregationMode::min, GlobalAggregationMode::max,
                   GlobalAggregationMode::sum});
    counter().add("mst_edges", mst_edges.size(),
                  {GlobalAggregationMode::min, GlobalAggregationMode::max,
                   GlobalAggregationMode::sum});

    //  evaluate time measurements and other statistics
    {
      {
        kamping::measurements::NLohmannJsonPrinter<double> printer;
        kamping::measurements::timer().aggregate_and_print(printer);
        stats.add_timer_output(printer.json());
      }
      {
        kamping::measurements::NLohmannJsonPrinter<std::int64_t> printer;
        kamping::measurements::counter().aggregate_and_print(printer);
        stats.add_counter_output(printer.json());
      }
    }

    if (params.check_level == benchmark::CheckLevel::check_result) {
      bool const is_ok = check_result(mst_edges, edgelist);
      if (!is_ok) {
        MPI_Abort(kamping::comm_world().mpi_communicator(),
                  1); // TODO lookup error code
      }
    }
  }

  if (kamping::comm_world().is_root()) {
    auto remove_extension_if_present = [](std::string const &path) {
      auto pos = path.find(".json");
      return path.substr(0, pos);
    };
    std::string const output_path =
        remove_extension_if_present(params.json_output_path);
    std::ofstream outstream(output_path + "_stats.json");
    stats.print(outstream);
  }
}
void run_experiments(Parameters params) {
  auto edgelist = generate_graph(params);
  run_experiments(params, edgelist);
}

} // namespace benchmark

} // namespace mst
//

int main(int argc, char **argv) {
  using namespace mst::benchmark;
  kamping::Environment env;
  kamping::logging::setup_logging();

  // enable the custom MPI error handler
  // the handler will be freed upon destruction of this object
  backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
  // enable backward for non-MPI failures
  backward::SignalHandling sh;

  kamping::Communicator comm;

  mst::benchmark::Parameters params = parse(argc, argv);
  // setup some parameters which cannot be inferred previously
  spdlog::set_level(params.spdlog_level);
  params.num_pe = comm.size();
  params.num_threads = read_omp_num_threads();
  omp_set_num_threads(static_cast<int>(params.num_threads));
  run_experiments(params);
}
