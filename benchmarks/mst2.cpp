#include <cstdint>
#include <string>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/printer.hpp>
#include <kamping/measurements/timer.hpp>

#include <backward.hpp>

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include "CLI_mpi.hpp"

namespace mst {

namespace benchmark {

enum class Graphtype { gnm, rgg2d, rgg3d, rhg, rmat, grid2d };
enum class CheckLevel { no_checks, check_result };

enum class Algorithm { boruvka, filter_boruvka, sequential_kruskal };

std::map<std::string, Algorithm> string_algorithm{
    {"boruvka", Algorithm::boruvka},
    {"filter_boruvka", Algorithm::filter_boruvka},
    {"filter-boruvka", Algorithm::filter_boruvka},
    {"sequential_kruskal", Algorithm::sequential_kruskal},
    {"sequential-kruskal", Algorithm::sequential_kruskal}};

std::map<std::string, CheckLevel> string_check_level{
    {"no_checks", CheckLevel::no_checks},
    {"check_result", CheckLevel::check_result}};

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
  std::string infile_directory = "";
  std::string output_file = "stdcout";
  std::string json_output_path = "";
  CheckLevel check_level = CheckLevel::no_checks;
  Algorithm algorithm = Algorithm::boruvka;
};

}  // namespace benchmark

}  // namespace mst
//
int main(int argc, char** argv) {
  using namespace mst::benchmark;
  kamping::Environment env;

  // enable the custom MPI error handler
  // the handler will be freed upon destruction of this object
  backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
  // enable backward for non-MPI failures
  backward::SignalHandling sh;

  kamping::Communicator comm;

  mst::benchmark::Parameters params;
  CLI::App app{"MST Benchmark"};
  app.add_option("--kagen-option-string", params.kagen_option_string,
                 "Options passed verbatim to KaGen.");
  app.add_option("--algorithm", params.algorithm,
                 "algorithm to use for mst computation")
      ->transform(CLI::CheckedTransformer(string_algorithm, CLI::ignore_case));
  app.add_option("--num-iterations", params.num_iterations,
                 "number of iterations to execute");
  app.add_option("--checks-level", params.check_level,
                 "level of checks to perform")
      ->transform(
          CLI::CheckedTransformer(string_check_level, CLI::ignore_case));
  app.add_option("--output-file", params.output_file, "path to output file");
  app.add_option("--json-output-path", params.json_output_path,
                 "path to json output");
  app.add_option("--json_output_path", params.json_output_path,
                 "path to json output");
  app.add_option("--max-weight", params.maximum_weight,
                 "maximum weight of an edge");
  app.add_option("--max_weight", params.maximum_weight,
                 "maximum weight of an edge");

  CLI11_PARSE_MPI(app, argc, argv);
  params.num_pe = comm.size();
}
