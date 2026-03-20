#include "kamsta/utils/memory_monitoring.hpp"
#include <map>
#include <string>

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <backward.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <kamping/nlohmann_json_adapter/printer.hpp>
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include <kassert/kassert.hpp>
#include <magic_enum/magic_enum.hpp>
#include <nlohmann/json.hpp>

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"

#include "detail/algorithm_factory.hpp"
#include "detail/graph_generation.hpp"
#include "detail/result_verification.hpp"

#include "detail/parsing.hpp"
#include "detail/serialization.hpp"
#include "kamsta/utils/utils.hpp"

namespace mst {

namespace benchmark {

auto run_algorithm(Parameters const &params,
                   std::vector<kamsta::WEdge> &&edgelist) {
  using namespace kamping::measurements;
  auto algo = get_algorithm(params);
  timer().synchronize_and_start("process_input");
  algo->process_input(std::move(edgelist));
  timer().stop_and_append();
  timer().synchronize_and_start("overall_algorithm");
  algo->run();
  timer().stop_and_append();
  return algo;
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

  Stats stats;
  stats.set_config(params);
  std::vector<std::optional<kamsta::default_init_vector<kamsta::GlobalEdgeId>>>
      mst_edge_ids_per_iteration;
  for (std::size_t i = 0; i < params.num_iterations; ++i) {
    auto edgelist_copy = edgelist;
    timer().clear();
    counter().clear();
    auto algo = run_algorithm(params, std::move(edgelist_copy));
    auto const mst_edges = algo->get_mst_edges();
    mst_edge_ids_per_iteration.push_back(algo->get_mst_edge_ids());
    auto const mst_weight = kamsta::accumulate_edge_weights(mst_edges);
    auto const total_weight =
        comm.allreduce_single(send_buf(mst_weight), op(ops::plus<>{}));
    auto const total_num_edges =
        comm.allreduce_single(send_buf(mst_edges.size()), op(ops::plus<>{}));
    if (comm.is_root()) {
      std::cout << "mst-weight=" << total_weight
                << " num-mst-edges=" << total_num_edges << " instance='"
                << params.kagen_option_string << "'" << std::endl;
    }
    counter().add("mst_weight", static_cast<std::int64_t>(mst_weight),
                  {GlobalAggregationMode::min, GlobalAggregationMode::max,
                   GlobalAggregationMode::sum});
    counter().add("mst_edges", static_cast<std::int64_t>(mst_edges.size()),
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

  if (params.check_level == benchmark::CheckLevel::check_result ||
      params.check_level == benchmark::CheckLevel::check_consistency) {
    bool const is_ok = check_mst_edge_ids(mst_edge_ids_per_iteration);
    if (!is_ok) {
      MPI_Abort(kamping::comm_world().mpi_communicator(),
                1); // TODO lookup error code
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
  spdlog::get("gather")->critical("memory after graph generation {}",
                                  kamsta::get_max_memory_mb());
  run_experiments(params, edgelist);
}

} // namespace benchmark

} // namespace mst
//

int main(int argc, char **argv) {
  const auto entry_memory_consumption = kamsta::get_max_memory_mb();
  using namespace mst::benchmark;
  kamping::Environment env;
  kamping::logging::setup_logging();
  // enable the custom MPI error handler
  // the handler will be freed upon destruction of this object
  backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
  // enable backward for non-MPI failures
  backward::SignalHandling sh;

  kamping::Communicator comm;

  mst::benchmark::Parameters params =
      parse(std::span{argv, static_cast<std::size_t>(argc)});
  // setup some parameters which cannot be inferred previously
  spdlog::set_level(params.spdlog_level);
  params.num_pe = comm.size();
  // todo somewhat redundant information, try to find better place for them
  params.algo_params.num_threads = params.num_threads;
  params.algo_params.max_ranks_per_compute_node =
      params.max_ranks_per_compute_node;
  omp_set_num_threads(static_cast<int>(params.num_threads));
  spdlog::get("gather")->critical(
      "memory at entry {} and after initialization{}", entry_memory_consumption,
      kamsta::get_max_memory_mb());

  run_experiments(params);
}
