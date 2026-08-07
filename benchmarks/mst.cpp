#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <backward.hpp>
#include <kamping/communicator.hpp>

#include <mst_benchmark/memory_monitoring.hpp>
#include <mst_benchmark/parsing.hpp>
#include <mst_benchmark/run_experiments.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "detail/algorithm_factory.hpp"
#include "detail/kamsta_options.hpp"
#include "detail/result_verification.hpp"

int main(int argc, char** argv) {
    using namespace mst::benchmark;
    auto const entry_memory_consumption = get_max_memory_mb();

    kamping::Environment env;
    kamping::logging::setup_logging();
    // the handler is freed upon destruction of this object
    backward::MPIErrorHandler mpi_error_handler(MPI_COMM_WORLD);
    // enable backward for non-MPI failures
    backward::SignalHandling sh;

    CLI::App     app{"MST Benchmark"};
    Parameters   params;
    KamstaConfig config;
    add_common_options(app, params);
    auto const validate_kamsta_options = add_kamsta_options(app, config);
    try {
        app.parse(argc, argv);
    } catch (CLI::ParseError const& e) {
        return app.exit(e);
    }
    finalize(params);
    validate_kamsta_options();
    apply_common_parameters(params, config);

    log_memory(params.memory_log_level, "at entry", entry_memory_consumption);
    log_memory(params.memory_log_level, "after initialization", get_max_memory_mb());

    AlgorithmFactory<kamsta::WEdge> const factory = [&config](Parameters const&) { return get_algorithm(config); };
    Verifier<kamsta::WEdge> const         verifier =
        [](std::vector<kamsta::WEdge> const& mst, std::vector<kamsta::WEdge> const& input) {
            return check_result(mst, input);
        };

    run_experiments<kamsta::WEdge>(params, factory, verifier);
}
