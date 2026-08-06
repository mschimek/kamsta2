#include "detail/parsing.hpp"

#include <map>
#include <string>

#include <CLI/CLI.hpp>
#include <context.h>
#include <kamping/spdlog_adapter/logging.hpp>
#include <magic_enum/magic_enum.hpp>

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"

namespace mst::benchmark {

namespace {
auto get_max_ranks_per_node() -> std::size_t {
    auto const& comm                       = kamping::comm_world();
    std::size_t max_ranks_per_compute_node = kamsta::mpi::get_ranks_per_node(kamping::comm_world());
    return comm.allreduce_single(kamping::send_buf(max_ranks_per_compute_node), kamping::op(kamping::ops::max<>{}));
}

template <typename Enum>
auto string_map() -> std::map<std::string, Enum> {
    std::map<std::string, Enum> result;
    auto                        entries = magic_enum::enum_entries<Enum>();
    for (auto const& entry: entries) {
        result.emplace(entry.second, entry.first);
    }
    return result;
}

inline std::map<std::string, Algorithm> string_algorithm{
    {"boruvka", Algorithm::boruvka},
    {"boruvka-debug", Algorithm::boruvka_debug},
    {"filter-boruvka", Algorithm::filter_boruvka},
    {"filter-boruvka-debug", Algorithm::filter_boruvka_debug},
    {"gather-kruskal", Algorithm::gather_kruskal}
};

inline std::map<std::string, CheckLevel> string_check_level{
    {"no_checks", CheckLevel::no_checks}, {"check_result", CheckLevel::check_result}
};

inline std::map<std::string, kamsta::MemoryConsumptionLogLevel> string_memory_log_level{
    {"no", kamsta::MemoryConsumptionLogLevel::none},
    {"on_root", kamsta::MemoryConsumptionLogLevel::root_only},
    {"all", kamsta::MemoryConsumptionLogLevel::all},
    {"min_max_avg", kamsta::MemoryConsumptionLogLevel::min_max_avg}
};

inline std::map<std::string, spdlog::level::level_enum> string_spdlog_level{
    {"trace", spdlog::level::trace},
    {"debug", spdlog::level::debug},
    {"info", spdlog::level::info},
    {"warn", spdlog::level::warn},
    {"error", spdlog::level::err},
    {"critical", spdlog::level::critical},
    {"off", spdlog::level::off}
};

inline std::size_t read_omp_num_threads() {
    std::string const env_var     = "OMP_NUM_THREADS";
    char const*       value       = std::getenv(env_var.c_str());
    int               num_threads = 1;
    if (value) {
        try {
            num_threads = std::stoi(value);
        } catch (std::invalid_argument const& e) {
            std::cerr << "Error: " << env_var << " is not a valid integer." << std::endl;
        } catch (std::out_of_range const& e) {
            std::cerr << "Error: " << env_var << " is out of range for an integer." << std::endl;
        }
    }
    if (num_threads <= 0) {
        std::cerr << "Error: " << env_var << " is negative." << std::endl;
    }
    return static_cast<std::size_t>(num_threads);
}
} // namespace
//
Parameters parse(std::span<char*> args) {
    mst::benchmark::Parameters params;
    CLI::App                   app{"MST Benchmark"};
    app.add_option("--kagen-option-string", params.kagen_option_string, "Options passed verbatim to KaGen.");
    app.add_option("--kagen_option_string", params.kagen_option_string, "Options passed verbatim to KaGen.");
    auto normalize_hyphens = [](std::string s) {
        std::replace(s.begin(), s.end(), '-', '_');
        return s;
    };
    app.add_option("--algorithm", params.algorithm, "algorithm to use for mst computation")
        ->transform(CLI::CheckedTransformer(string_map<Algorithm>(), CLI::ignore_case, normalize_hyphens));
    app.add_option("--num-iterations", params.num_iterations, "number of iterations to execute");
    app.add_option("--checks-level", params.check_level, "level of checks to perform")
        ->transform(CLI::CheckedTransformer(string_map<CheckLevel>(), CLI::ignore_case));
    app.add_option("--log-level", params.spdlog_level, "level of logging")
        ->transform(CLI::CheckedTransformer(string_spdlog_level, CLI::ignore_case));
    app.add_option(
           "--compression-level",
           params.algo_params.compression_level,
           "level of compression to apply to the input before the actual "
           "algorithm starts."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::CompressionLevel>(), CLI::ignore_case));
    app.add_option(
           "--local-reduction-level",
           params.algo_params.local_reduction.level,
           "level of local reduction to apply to the input before the "
           "actual algorithm starts."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::LocalReductionLevel>(), CLI::ignore_case));
    app.add_option(
        "--local-reduction-edge-threshold",
        params.algo_params.local_reduction.edge_threshold,
        "Ratio of local to to total number of edges to apply local "
        "data reduction preprocessing"
    );
    app.add_flag(
        "--use-filtering-in-local-reduction",
        params.algo_params.local_reduction.use_filtering,
        "Use filtering in local reduction. Currently only support for "
        "local boruvka"
    );
    app.add_option(
        "--local-filter-boruvka-basecase-degree-threshold",
        params.algo_params.local_reduction.filter_basecase_degree_threshold,
        "Avg. degree below which the local filter-Boruvka stops partitioning and contracts the "
        "remaining edges directly."
    );
    app.add_option(
           "--compactification-level",
           params.algo_params.vertex_compaction_level,
           "Compact vertices in first round."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::VertexCompactificationLevel>(), CLI::ignore_case));

    app.add_option(
        "--filter-boruvka-basecase-degree-threshold",
        params.algo_params.filter_parameters.basecase_degree_threshold,
        "Avg. degree when to stop partitioning."
    );
    app.add_option(
        "--filter-boruvka-stop-right-recursion",
        params.algo_params.filter_parameters.stop_right_recursion_threshold_per_pe,
        "Num edges per pe when to actually not do right recursion but return "
        "directly."
    );
    app.add_option(
        "--filter-boruvka-local-edge-threshold-number",
        params.algo_params.filter_parameters.local_edge_threshold_number,
        "Num edges per pe * thread below which recursion stops and base case "
        "Boruvka is used."
    );
    app.add_option(
           "--alltoallv-algorithm",
           params.algo_params.alltoall_config.algorithm,
           "algorithm used for the alltoallv exchanges of the distributed sample sort [builtin, pairwise]"
    )
        ->transform(
            CLI::CheckedTransformer(string_map<kamsta::AlltoallAlgorithm>(), CLI::ignore_case, normalize_hyphens)
        );
    app.add_option(
           "--alltoallv-mode",
           params.algo_params.alltoall_config.mode,
           "whether alltoallv exchanges are performed directly or routed over the process grid "
           "[direct, grid]"
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::AlltoallMode>(), CLI::ignore_case, normalize_hyphens));
    app.add_option(
        "--alltoallv-grid-threshold",
        params.algo_params.alltoall_config.grid_threshold,
        "Average point-to-point message size in bytes (total bytes of an exchange divided by p^2) "
        "above which --alltoallv-mode=grid exchanges directly instead. Determining the volume costs "
        "an allreduce per exchange; 0 disables the check and skips it."
    );
    app.add_flag(
        "--disable-multilevel-sorting{false}",
        params.algo_params.enable_multilevel_sorting,
        "Always sort in one level, regardless of --sorting-threshold. Also skips building the process "
        "grid unless the alltoallv mode needs it."
    );
    app.add_option(
        "--sorting-threshold",
        params.algo_params.twolevel_sorting_threshold,
        "Average point-to-point message size in bytes (total bytes to sort divided by p^2) below "
        "which two level sorting is used."
    );
    app.add_option(
           "--edge-width",
           params.algo_params.edge_width,
           "Edge record used by the distributed phases [adaptive, bits32, bits64]. bits32 stores "
           "vertex ids in 32 bits (20 byte edges instead of 32) and requires all vertex ids to fit; "
           "adaptive picks it whenever the input allows."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::EdgeWidth>(), CLI::ignore_case, normalize_hyphens));
    app.add_option(
           "--edge-id-encoding",
           params.algo_params.edge_id_encoding,
           "How the global edge ids are derived [positional, packed_endpoints]. packed_endpoints "
           "stores the original endpoints in the id, which makes keeping the input edges and the "
           "final exchange resolving the mst edge ids unnecessary, but requires 32 bit vertex ids."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::EdgeIdEncoding>(), CLI::ignore_case, normalize_hyphens)
        );
    app.add_option(
           "--duplicate-removal",
           params.algo_params.local_reduction.duplicate_removal,
           "How parallel edges are removed in the local reduction [sorting, sampling]. sampling "
           "prefilters the local parallel edges through a hash set before the sort."
    )
        ->transform(CLI::CheckedTransformer(
            string_map<kamsta::DuplicateRemovalMode>(),
            CLI::ignore_case,
            normalize_hyphens
        ));
    app.add_option(
        "--duplicate-removal-target-set-size",
        params.algo_params.local_reduction.duplicate_removal_target_set_size,
        "Number of edges the hash set of --duplicate-removal=sampling should hold. Realized via a "
        "sampled pivot weight, so it is a guess, not a bound. The approach only pays off while the "
        "set fits into cache."
    );
    app.add_option(
           "--debug-memory-consumption-level",
           params.algo_params.memory_log_level,
           "Level of memory consumption logging [no, on_root, all]."
    )
        ->transform(CLI::CheckedTransformer(string_memory_log_level, CLI::ignore_case));

    app.add_flag(
        "--regenerate-input",
        params.regenerate_input,
        "Regenerate the graph in each iteration instead of copying "
        "the initial graph. Saves memory for large inputs."
    );

    app.add_option(
           "--grid-comm-mode",
           params.algo_params.grid_comm_mode,
           "grid communicator mode [topology_aware, balanced, manual]"
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::GridCommMode>(), CLI::ignore_case, normalize_hyphens));
    app.add_option("--json-output-path", params.json_output_path, "path to json output");
    app.add_option("--max-weight", params.maximum_weight, "maximum weight of an edge");

    params.algo_params.innermost_communicator_size = get_max_ranks_per_node();
    auto* innermost_comm_size_opt                  = app.add_option(
        "--innermost-communicator-size",
        params.algo_params.innermost_communicator_size,
        "size (number ranks) of the innermost communicator. Only valid with --grid-comm-mode manual."
    );
    // app.add_option("--threads", params.num_threads,
    //                "number of threads per mpi process. This number must match "
    //                "the number of OpenMP threads specificed via
    //                OMP_NUM_THREADS");
    app.add_flag(
        "--tree-rooting-use-local-aggregation,!--tree-rooting-use-no-local-aggregation",
        params.algo_params.tree_rooting_config.use_aggregation,
        "Use local aggregation during tree rooting pointer doubling."
    );

    app.add_option(
           "--distributed-boruvka-vertex-threshold",
           params.algo_params.distributed_boruvka_vertex_threshold,
           "Threshold when to switch from distributed 'sparse' boruvka "
           "algorithm to a base case"
    )
        ->transform([](std::string const& value) -> std::string {
            auto threshold     = std::stoull(value);
            auto min_threshold = 2 * kamping::world_size();
            if (threshold < min_threshold) {
                std::cerr << "Warning: --distributed-boruvka-vertex-threshold (" << threshold
                          << ") is less than 2 * comm.size() (" << min_threshold << "). Setting it to " << min_threshold
                          << ".\n";
                return std::to_string(min_threshold);
            }
            return value;
        });

    // parse arguments
    try {
        app.parse(static_cast<int>(args.size()), args.data());
    } catch (CLI ::ParseError const& e) {
        int errcode = app.exit(e);
        std::exit(errcode);
    };
    if (*innermost_comm_size_opt && params.algo_params.grid_comm_mode != kamsta::GridCommMode::manual) {
        std::cerr << "Error: --innermost-communicator-size is only valid with --grid-comm-mode manual.\n";
        std::exit(1);
    }
    if (params.algo_params.grid_comm_mode == kamsta::GridCommMode::manual && !*innermost_comm_size_opt) {
        std::cerr << "Error: --grid-comm-mode manual requires --innermost-communicator-size to be specified.\n";
        std::exit(1);
    }
    params.num_threads = read_omp_num_threads();
    return params;
}
} // namespace mst::benchmark
