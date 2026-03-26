#include <string>

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <backward.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/utils/memory_monitoring.hpp"

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <kamping/nlohmann_json_adapter/printer.hpp>
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif
#include "spdlog/stopwatch.h"

#include <kassert/kassert.hpp>
#include <magic_enum/magic_enum.hpp>
#include <nlohmann/json.hpp>

#include "detail/algorithm_factory.hpp"
#include "detail/graph_generation.hpp"
#include "detail/parsing.hpp"
#include "detail/reporting.hpp"
#include "detail/result_verification.hpp"
#include "detail/serialization.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace mst::benchmark {
namespace {

auto run_algorithm(Parameters const& params, std::vector<kamsta::WEdge>&& edgelist) {
    using namespace kamping::measurements;
    spdlog::stopwatch stopwatch;
    auto              algo = get_algorithm(params);
    timer().synchronize_and_start("process_input");
    algo->process_input(std::move(edgelist));
    timer().stop_and_append();
    timer().synchronize_and_start("overall_algorithm");
    algo->run();
    timer().stop_and_append();
    SPDLOG_LOGGER_INFO(spdlog::get("root"), "Finished run in {} secs.", stopwatch);
    return algo;
}

void run_experiments(Parameters const& params) {
    using namespace kamping;
    using namespace kamping::measurements;
    auto aggregators = std::vector<GlobalAggregationMode>{
        GlobalAggregationMode::min,
        GlobalAggregationMode::max,
        GlobalAggregationMode::sum
    };
    auto const& comm = kamping::comm_world();

    auto generate_edgelist = [&] {
        spdlog::stopwatch sw;
        auto              edges = generate_graph(params);
        SPDLOG_LOGGER_INFO(spdlog::get("root"), "Finished graph generation in {} secs.", sw);
        kamsta::log_memory(params.algo_params.memory_log_level, "after graph generation", kamsta::get_max_memory_mb());
        return edges;
    };

    auto edgelist = generate_edgelist();

    Report                                                                        report;
    std::vector<std::optional<kamsta::default_init_vector<kamsta::GlobalEdgeId>>> mst_edge_ids_per_iteration;
    for (std::size_t i = 0; i < params.num_iterations; ++i) {
        std::vector<kamsta::WEdge> edgelist_for_iteration;
        if (params.regenerate_input) {
            edgelist_for_iteration = (i == 0) ? std::move(edgelist) : generate_edgelist();
        } else {
            edgelist_for_iteration = edgelist;
        }
        auto algo = run_algorithm(params, std::move(edgelist_for_iteration));
        auto const mst_edges     = algo->get_mst_edges();
        mst_edge_ids_per_iteration.push_back(algo->get_mst_edge_ids());
        auto const                  mst_weight   = kamsta::accumulate_edge_weights(mst_edges);
        [[maybe_unused]] auto const total_weight = comm.allreduce_single(send_buf(mst_weight), op(ops::plus<>{}));
        [[maybe_unused]] auto const total_num_edges =
            comm.allreduce_single(send_buf(mst_edges.size()), op(ops::plus<>{}));
        SPDLOG_LOGGER_INFO(
            spdlog::get("root"),
            "MST-weight={}, #MST-edges={} instance={}",
            total_weight,
            total_num_edges,
            params.kagen_option_string
        );

        counter().add("mst_weight", static_cast<std::int64_t>(mst_weight), aggregators);
        counter().add("mst_edges", static_cast<std::int64_t>(mst_edges.size()), aggregators);

        //  evaluate time measurements and other statistics
        if (params.check_level == benchmark::CheckLevel::check_result) {
            auto const& check_edgelist = params.regenerate_input ? generate_edgelist() : edgelist;
            bool const  is_ok          = check_result(mst_edges, check_edgelist);
            if (!is_ok) {
                MPI_Abort(kamping::comm_world().mpi_communicator(),
                          1); // TODO lookup error code
            }
        }
        report.step_iteration();
    }

    if (params.check_level == benchmark::CheckLevel::check_result
        || params.check_level == benchmark::CheckLevel::check_consistency) {
        bool const is_ok = check_mst_edge_ids(mst_edge_ids_per_iteration);
        if (!is_ok) {
            MPI_Abort(kamping::comm_world().mpi_communicator(),
                      1); // TODO lookup error code
        }
    }

    // Print our results
    if (kamping::comm_world().is_root()) {
        auto out = make_output_stream(params.json_output_path);
        report.push_config(params);
        report.print(*out);
    }
}
} // namespace

} // namespace mst::benchmark

int main(int argc, char** argv) {
    auto const entry_memory_consumption = kamsta::get_max_memory_mb();
    using namespace mst::benchmark;
    kamping::Environment env;
    kamping::logging::setup_logging();
    // enable the custom MPI error handler
    // the handler will be freed upon destruction of this object
    backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
    // enable backward for non-MPI failures
    backward::SignalHandling sh;

    kamping::Communicator comm;

    mst::benchmark::Parameters params = parse(std::span{argv, static_cast<std::size_t>(argc)});
    // setup some parameters which cannot be inferred previously
    spdlog::set_level(params.spdlog_level);
    params.num_pe = comm.size();
    // todo somewhat redundant information, try to find better place for them
    params.algo_params.num_threads                = params.num_threads;
    params.algo_params.max_ranks_per_compute_node = params.max_ranks_per_compute_node;
    omp_set_num_threads(static_cast<int>(params.num_threads));
    kamsta::log_memory(params.algo_params.memory_log_level, "at entry", entry_memory_consumption);
    kamsta::log_memory(params.algo_params.memory_log_level, "after initialization", kamsta::get_max_memory_mb());

    run_experiments(params);
}
