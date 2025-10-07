#pragma once

#include "CLI_mpi.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include <CLI/App.hpp>
#include <context.h>
#include <kamping/spdlog_adapter/logging.hpp>
#include <magic_enum/magic_enum.hpp>
#include <map>
#include <string>

namespace mst::benchmark {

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

inline std::map<std::string, Algorithm> string_algorithm{
    {"boruvka", Algorithm::boruvka},
    {"filter-boruvka", Algorithm::filter_boruvka},
    {"gather-kruskal", Algorithm::gather_kruskal}};

inline std::map<std::string, CheckLevel> string_check_level{
    {"no_checks", CheckLevel::no_checks},
    {"check_result", CheckLevel::check_result}};

inline std::map<std::string, spdlog::level::level_enum> string_spdlog_level{
    {"trace", spdlog::level::trace}, {"debug", spdlog::level::debug},
    {"info", spdlog::level::info},   {"warn", spdlog::level::warn},
    {"error", spdlog::level::err},   {"critical", spdlog::level::critical},
    {"off", spdlog::level::off}};

inline int read_omp_num_threads() {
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
  std::string kagen_option_string = "";
  Graphtype graphtype = Graphtype::gnm;
  std::size_t num_vertices = 1'000;
  std::size_t num_edges = 10'000;
  std::size_t num_iterations = 1;
  std::size_t maximum_weight = 1u << 15;
  std::size_t num_pe = 1;
  std::size_t num_threads = 1;
  std::size_t max_ranks_per_compute_node = 1;
  std::string output_file = "stdcout";
  std::string json_output_path = "";
  spdlog::level::level_enum spdlog_level = spdlog::level::level_enum::critical;
  CheckLevel check_level = CheckLevel::no_checks;
  Algorithm algorithm = Algorithm::boruvka;
  kamsta::AlgoParameters algo_params;
};
inline Parameters parse(int argc, char **argv) {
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
  app.add_option("--log-level", params.spdlog_level, "level of logging")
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
  // app.add_option("--threads", params.num_threads,
  //                "number of threads per mpi process. This number must match "
  //                "the number of OpenMP threads specificed via
  //                OMP_NUM_THREADS");
  app.add_option("--distributed-boruvka-vertex-threshold",
                 params.algo_params.distributed_boruvka_vertex_threshold,
                 "Threshold when to switch from distributed 'sparse' boruvka "
                 "algorithm to a base case");

  // parse arguments
  CLI11_PARSE_MPI(app, argc, argv);
  return params;
}
} // namespace mst::benchmark
