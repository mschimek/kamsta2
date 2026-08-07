#include "mst_benchmark/parsing.hpp"

#include <cstdlib>
#include <iostream>
#include <map>
#include <string>

#include <omp.h>

#include <kamping/communicator.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "mst_benchmark/enum_map.hpp"

namespace mst::benchmark {

namespace {

std::map<std::string, spdlog::level::level_enum> const string_spdlog_level{
    {"trace", spdlog::level::trace},
    {"debug", spdlog::level::debug},
    {"info", spdlog::level::info},
    {"warn", spdlog::level::warn},
    {"error", spdlog::level::err},
    {"critical", spdlog::level::critical},
    {"off", spdlog::level::off}
};

std::map<std::string, MemoryLogLevel> const string_memory_log_level{
    {"no", MemoryLogLevel::none},
    {"on_root", MemoryLogLevel::root_only},
    {"all", MemoryLogLevel::all},
    {"min_max_avg", MemoryLogLevel::min_max_avg}
};

auto read_omp_num_threads() -> std::size_t {
    std::string const env_var     = "OMP_NUM_THREADS";
    char const*       value       = std::getenv(env_var.c_str());
    int               num_threads = 1;
    if (value) {
        try {
            num_threads = std::stoi(value);
        } catch (std::invalid_argument const&) {
            std::cerr << "Error: " << env_var << " is not a valid integer." << std::endl;
        } catch (std::out_of_range const&) {
            std::cerr << "Error: " << env_var << " is out of range for an integer." << std::endl;
        }
    }
    if (num_threads <= 0) {
        std::cerr << "Error: " << env_var << " is negative." << std::endl;
    }
    return static_cast<std::size_t>(num_threads);
}

} // namespace

void add_common_options(CLI::App& app, Parameters& params) {
    // Group everything added here, then restore so the client's own options are unaffected.
    auto*       option_defaults = app.option_defaults();
    auto const  previous_group  = option_defaults->get_group();
    option_defaults->group("common_options");

    app.add_option("--kagen-option-string", params.kagen_option_string, "Options passed verbatim to KaGen.");
    app.add_option("--kagen_option_string", params.kagen_option_string, "Options passed verbatim to KaGen.");
    app.add_option("--num-iterations", params.num_iterations, "number of iterations to execute");
    app.add_option("--checks-level", params.check_level, "level of checks to perform")
        ->transform(CLI::CheckedTransformer(string_map<CheckLevel>(), CLI::ignore_case));
    app.add_option("--log-level", params.spdlog_level, "level of logging")
        ->transform(CLI::CheckedTransformer(string_spdlog_level, CLI::ignore_case));
    app.add_option(
           "--debug-memory-consumption-level",
           params.memory_log_level,
           "Level of memory consumption logging [no, on_root, all, min_max_avg]."
    )
        ->transform(CLI::CheckedTransformer(string_memory_log_level, CLI::ignore_case));
    app.add_flag(
        "--regenerate-input",
        params.regenerate_input,
        "Regenerate the graph in each iteration instead of copying "
        "the initial graph. Saves memory for large inputs."
    );
    app.add_option("--json-output-path", params.json_output_path, "path to json output");

    option_defaults->group(previous_group);
}

void finalize(Parameters& params) {
    spdlog::set_level(params.spdlog_level);
    params.num_pe      = kamping::comm_world().size();
    params.num_threads = read_omp_num_threads();
    omp_set_num_threads(static_cast<int>(params.num_threads));
}

auto parse(std::span<char*> args) -> Parameters {
    Parameters params;
    CLI::App   app{"MST Benchmark"};
    add_common_options(app, params);
    try {
        app.parse(static_cast<int>(args.size()), args.data());
    } catch (CLI::ParseError const& e) {
        std::exit(app.exit(e));
    }
    finalize(params);
    return params;
}

} // namespace mst::benchmark
