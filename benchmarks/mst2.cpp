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
#include <kassert/kassert.hpp>
#include <magic_enum/magic_enum.hpp>

#include "CLI_mpi.hpp"
#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/boruvka.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/logging.hpp"

#include <parlay/hash_table.h>

namespace mst {

namespace benchmark {

enum class Graphtype { gnm, rgg2d, rgg3d, rhg, rmat, grid2d };
enum class CheckLevel { no_checks, check_result };
enum class Algorithm {
  boruvka,
  filter_boruvka,
  boruvka_allreduce,
  gather_kruskal
};

template <typename Enum> auto string_map() -> std::map<std::string, Enum> {
  std::map<std::string, Enum> result;
  auto entries = magic_enum::enum_entries<Enum>();
  for (auto const &entry : entries) {
    result.emplace(entry.second, entry.first);
  }
  return result;
}

template <typename Value>
std::string get_first_key(std::map<std::string, Value> const &string_value_map,
                          Value const &value) {
  for (auto const &[cur_key, cur_value] : string_value_map) {
    if (value == cur_value) {
      return cur_key;
    }
  }
  return "NOT_FOUND";
}

std::map<std::string, Algorithm> string_algorithm{
    {"boruvka", Algorithm::boruvka},
    {"filter-boruvka", Algorithm::filter_boruvka},
    {"gather-kruskal", Algorithm::gather_kruskal}};

std::map<std::string, CheckLevel> string_check_level{
    {"no_checks", CheckLevel::no_checks},
    {"check_result", CheckLevel::check_result}};

std::map<std::string, spdlog::level::level_enum> string_spdlog_level{
    {"trace", spdlog::level::trace}, {"debug", spdlog::level::debug},
    {"info", spdlog::level::info},   {"warn", spdlog::level::warn},
    {"error", spdlog::level::err},   {"critical", spdlog::level::critical},
    {"off", spdlog::level::off}};

int read_omp_num_threads() {
  std::string const env_var = "OMP_NUM_THREADS";
  char const *value = std::getenv(env_var.c_str());
  int num_threads = 1;
  if (value) {
    try {
      num_threads = std::stoi(value);
    } catch (std::invalid_argument const &e) {
      std::cerr << "Error: " << env_var << " is not a valid integer."
                << std::endl;
    } catch (std::out_of_range const &e) {
      std::cerr << "Error: " << env_var << " is out of range for an integer."
                << std::endl;
    }
  }
  return num_threads;
}

struct Parameters {
  // general setup parameter like input config, check level etc.
  std::string kagen_option_string = "";
  Graphtype graphtype = Graphtype::gnm;
  std::size_t num_vertices = 1'000;
  std::size_t num_edges = 10'000;
  std::size_t num_iterations = 1;
  std::size_t maximum_weight = 1u << 15;
  std::size_t num_pe = 1;
  std::size_t num_threads = 1;
  std::size_t max_ranks_per_compute_node = 1;
  std::string infile_directory = "";
  std::string output_file = "stdcout";
  std::string json_output_path = "";
  CheckLevel check_level = CheckLevel::no_checks;
  Algorithm algorithm = Algorithm::boruvka;
  kamsta::AlgoParameters algo_params;

  std::vector<std::pair<std::string, std::string>> config() const {
    std::vector<std::pair<std::string, std::string>> config_vector;
    if (kagen_option_string.empty()) {
      config_vector.emplace_back("num_vertices", std::to_string(num_vertices));
      config_vector.emplace_back("num_edges", std::to_string(num_edges));
      // config_vector.emplace_back("graphtype", get_first_key(string_graphtype,
      // graphtype));
    } else {
      kagen::PGeneratorConfig kagen_config;
      kagen_config =
          kagen::CreateConfigFromString(kagen_option_string, kagen_config);
      if (kagen_config.generator == kagen::GeneratorType::FILE) {
        // kagen option string has no information about number vertices/edges
        // for graphs read from a file
        config_vector.emplace_back("num_vertices",
                                   std::to_string(num_vertices));
        config_vector.emplace_back("num_edges", std::to_string(num_edges));
      } else {
        config_vector.emplace_back("num_vertices",
                                   std::to_string(kagen_config.n));
        config_vector.emplace_back("num_edges", std::to_string(kagen_config.m));
      }

      std::stringstream sstream;
      sstream << kagen_config.generator;
      config_vector.emplace_back("graphtype", sstream.str());
    }
    config_vector.emplace_back("num_iterations",
                               std::to_string(num_iterations));
    config_vector.emplace_back("num_pe", std::to_string(num_pe));
    config_vector.emplace_back("num_threads", std::to_string(num_threads));
    config_vector.emplace_back("max_ranks_per_compute_node",
                               std::to_string(max_ranks_per_compute_node));
    config_vector.emplace_back("kagen_option_string", kagen_option_string);
    config_vector.emplace_back("check_level",
                               magic_enum::enum_name(check_level));
    config_vector.emplace_back("algorithm", magic_enum::enum_name(algorithm));
    config_vector.emplace_back("max_weight", std::to_string(maximum_weight));

    // algo parameters
    config_vector.emplace_back(
        "distributed_boruvka_vertex_threshold",
        std::to_string(algo_params.distributed_boruvka_vertex_threshold));
    config_vector.emplace_back(
        "compression_level",
        magic_enum::enum_name(algo_params.compression_level));
    config_vector.emplace_back(
        "local_reduction_level",
        magic_enum::enum_name(algo_params.local_reduction_level));
    config_vector.emplace_back(
        "local_reduction_edge_threshold",
        std::to_string(algo_params.local_reduction_edge_threshold));
    config_vector.emplace_back(
        "vertex_compaction_level",
        magic_enum::enum_name(algo_params.vertex_compaction_level));
    return config_vector;
  }

  friend std::ostream &operator<<(std::ostream &out, Parameters const &params) {
    for (auto const &config_entry : params.config()) {
      out << config_entry.first << "=" << config_entry.second << " ";
    }
    return out;
  }
};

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
    spdlog::get("gather-root")
        ->critical("actual weight: {}, expected weight {}", mst_weight_sum,
                   expected_mst_weight_sum);
    spdlog::get("gather-root")->critical("actual mst edges {}", _mst_edges);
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

void run_experiments(Parameters const &params,
                     std::vector<kamsta::WEdge> const &edgelist) {
  using namespace kamping;
  using namespace kamping::measurements;
  auto const &comm = kamping::comm_world();

  std::vector<std::string> timer_output;
  std::vector<std::string> counter_output;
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
      auto config = params.config();
      config.emplace(config.begin(), "iteration", std::to_string(i));
      std::stringstream sstream_counter;
      std::stringstream sstream_timer;
      std::stringstream sstream_time_stamps;
      kamping::measurements::SimpleJsonPrinter<std::int64_t> printer_counter(
          sstream_counter, config);
      kamping::measurements::SimpleJsonPrinter<double> printer_timer(
          sstream_timer, config);

      kamping::measurements::counter().aggregate_and_print(printer_counter);
      kamping::measurements::timer().aggregate_and_print(printer_timer);
      timer_output.push_back(sstream_timer.str());
      counter_output.push_back(sstream_counter.str());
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
    print_as_jsonlist_to_file(timer_output, output_path + "_timer.json");
    print_as_jsonlist_to_file(counter_output, output_path + "_counter.json");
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
  kamsta::logging::setup_spd_logging();

  // enable the custom MPI error handler
  // the handler will be freed upon destruction of this object
  backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
  // enable backward for non-MPI failures
  backward::SignalHandling sh;

  kamping::Communicator comm;
  auto spd_log_level = spdlog::level::info; // default level to log

  mst::benchmark::Parameters params;
  CLI::App app{"MST Benchmark"};
  app.add_option("--kagen-option-string", params.kagen_option_string,
                 "Options passed verbatim to KaGen.");
  app.add_option("--kagen_option_string", params.kagen_option_string,
                 "Options passed verbatim to KaGen.");
  app.add_option("--algorithm", params.algorithm,
                 "algorithm to use for mst computation")
      ->transform(
          CLI::CheckedTransformer(string_map<Algorithm>(), CLI::ignore_case));
  app.add_option("--num-iterations", params.num_iterations,
                 "number of iterations to execute");
  app.add_option("--checks-level", params.check_level,
                 "level of checks to perform")
      ->transform(
          CLI::CheckedTransformer(string_map<CheckLevel>(), CLI::ignore_case));
  app.add_option("--log-level", spd_log_level, "level of logging")
      ->transform(
          CLI::CheckedTransformer(string_spdlog_level, CLI::ignore_case));
  app.add_option("--compression-level", params.algo_params.compression_level,
                 "level of compression to apply to the input before the actual "
                 "algorithm starts.")
      ->transform(CLI::CheckedTransformer(
          string_map<kamsta::CompressionLevel>(), CLI::ignore_case));
  app.add_option("--local-reduction-level",
                 params.algo_params.local_reduction_level,
                 "level of local reduction to apply to the input before the "
                 "actual algorithm starts.")
      ->transform(CLI::CheckedTransformer(
          string_map<kamsta::LocalReductionLevel>(), CLI::ignore_case));
  app.add_option("--local-reduction-edge-threshold",
                 params.algo_params.local_reduction_edge_threshold,
                 "Ratio of local to to total number of edges to apply local "
                 "data reduction preprocessing");
  app.add_option("--compactification-level",
                 params.algo_params.vertex_compaction_level,
                 "Compact vertices in first round.")
      ->transform(CLI::CheckedTransformer(
          string_map<kamsta::VertexCompactificationLevel>(), CLI::ignore_case));
  app.add_option("--output-file", params.output_file, "path to output file");
  app.add_option("--json-output-path", params.json_output_path,
                 "path to json output");
  app.add_option("--json_output_path", params.json_output_path,
                 "path to json output");
  app.add_option("--max-weight", params.maximum_weight,
                 "maximum weight of an edge");
  app.add_option("--max-ranks-per-compute-node",
                 params.max_ranks_per_compute_node,
                 "number of ranks residing on one compute node");
  //app.add_option("--threads", params.num_threads,
  //               "number of threads per mpi process. This number must match "
  //               "the number of OpenMP threads specificed via OMP_NUM_THREADS");
  app.add_option("--distributed-boruvka-vertex-threshold",
                 params.algo_params.distributed_boruvka_vertex_threshold,
                 "Threshold when to switch from distributed 'sparse' boruvka "
                 "algorithm to a base case");

  // parse arguments
  CLI11_PARSE_MPI(app, argc, argv);
  // setup some parameters which cannot be inferred previously
  spdlog::set_level(spd_log_level);
  params.num_pe = comm.size();
  params.num_threads = read_omp_num_threads();
  omp_set_num_threads(static_cast<int>(params.num_threads));
  run_experiments(params);
}
