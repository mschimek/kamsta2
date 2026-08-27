// Standalone kamsta benchmark. Everything below the CLI lives in kamsta::benchmark_adapter, so the
// mst_benchmark repo builds the same binary from its own copy of this file.

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>
#include <mst_benchmark/environment.hpp>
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

#include "mst_algo/kamsta.hpp"

int main(int argc, char** argv) {
    using namespace mst::benchmark;
    using Algo                          = mst_algo::Kamsta;
    auto const entry_memory_consumption = get_max_memory_mb();

    MpiEnvironment env{argc, argv};
    kamping::logging::setup_logging();
    env.warn_if_below_requested();

    CLI::App      app{"MST Benchmark"};
    Parameters    params;
    Algo::Options options;
    add_common_options(app, params);
    auto const validate_algorithm_options = Algo::add_options(app, options);
    try {
        app.parse(argc, argv);
    } catch (CLI::ParseError const& e) {
        return app.exit(e);
    }
    finalize(params);
    Algo::setup(argc, argv, params, options);
    validate_algorithm_options();

    log_memory(params.memory_log_level, "at entry", entry_memory_consumption);
    log_memory(params.memory_log_level, "after initialization", get_max_memory_mb());

    run_experiments<Algo::Edge>(params, Algo::factory(options), Algo::verifier());

    Algo::teardown();
}
