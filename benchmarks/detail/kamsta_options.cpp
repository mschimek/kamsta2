#include "detail/kamsta_options.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <numeric>
#include <string>

#include <kamping/communicator.hpp>
#include <mst_benchmark/enum_map.hpp>

#include "kamsta/utils/mpi/grid_communicators.hpp"

namespace mst::benchmark {

namespace {

auto get_max_ranks_per_node() -> std::size_t {
    auto const& comm                       = kamping::comm_world();
    std::size_t max_ranks_per_compute_node = kamsta::mpi::get_ranks_per_node(kamping::comm_world());
    return comm.allreduce_single(kamping::send_buf(max_ranks_per_compute_node), kamping::op(kamping::ops::max<>{}));
}

std::map<std::string, Algorithm> const string_algorithm{
    {"boruvka", Algorithm::boruvka},
    {"boruvka-debug", Algorithm::boruvka_debug},
    {"filter-boruvka", Algorithm::filter_boruvka},
    {"filter-boruvka-debug", Algorithm::filter_boruvka_debug},
    {"boruvka-allreduce", Algorithm::boruvka_allreduce},
    {"gather-kruskal", Algorithm::gather_kruskal}
};

} // namespace

auto add_kamsta_options(CLI::App& app, KamstaConfig& config) -> std::function<void()> {
    auto*      option_defaults = app.option_defaults();
    auto const previous_group  = option_defaults->get_group();

    auto& algo_params = config.algo_params;

    option_defaults->group("kamsta");
    app.add_option("--algorithm", config.algorithm, "algorithm to use for mst computation")
        ->transform(CLI::CheckedTransformer(string_algorithm, CLI::ignore_case, normalize_hyphens));

    option_defaults->group("kamsta.algo_params");
    app.add_option(
           "--compression-level",
           algo_params.compression_level,
           "level of compression to apply to the input before the actual "
           "algorithm starts."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::CompressionLevel>(), CLI::ignore_case));
    app.add_option("--compactification-level", algo_params.vertex_compaction_level, "Compact vertices in first round.")
        ->transform(CLI::CheckedTransformer(string_map<kamsta::VertexCompactificationLevel>(), CLI::ignore_case));
    app.add_option(
           "--edge-width",
           algo_params.edge_width,
           "Edge record used by the distributed phases [adaptive, bits32, bits64]. bits32 stores "
           "vertex ids in 32 bits (20 byte edges instead of 32) and requires all vertex ids to fit; "
           "adaptive picks it whenever the input allows."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::EdgeWidth>(), CLI::ignore_case, normalize_hyphens));
    app.add_option(
           "--edge-id-encoding",
           algo_params.edge_id_encoding,
           "How the global edge ids are derived [positional, packed_endpoints]. packed_endpoints "
           "stores the original endpoints in the id, which makes keeping the input edges and the "
           "final exchange resolving the mst edge ids unnecessary, but requires 32 bit vertex ids."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::EdgeIdEncoding>(), CLI::ignore_case, normalize_hyphens));
    app.add_flag(
        "--disable-multilevel-sorting{false}",
        algo_params.enable_multilevel_sorting,
        "Always sort in one level, regardless of --sorting-threshold. Also skips building the process "
        "grid unless the alltoallv mode needs it."
    );
    app.add_option(
        "--sorting-threshold",
        algo_params.twolevel_sorting_threshold,
        "Average point-to-point message size in bytes (total bytes to sort divided by p^2) below "
        "which two level sorting is used."
    );
    app.add_flag(
        "--unsplit-neighborhoods",
        algo_params.unsplit_neighborhoods,
        "After each global redistribution, hand the edges of a vertex spanning multiple ranks to the "
        "first of them, so that no neighborhood is split. Balances nothing: the neighborhood of a "
        "high-degree vertex ends up on a single rank."
    );
    app.add_option("--grid-comm-mode", algo_params.grid_comm_mode, "grid communicator mode [topology_aware, balanced, manual]")
        ->transform(CLI::CheckedTransformer(string_map<kamsta::GridCommMode>(), CLI::ignore_case, normalize_hyphens));

    algo_params.innermost_communicator_size = get_max_ranks_per_node();
    auto* innermost_comm_size_opt           = app.add_option(
        "--innermost-communicator-size",
        algo_params.innermost_communicator_size,
        "size (number ranks) of the innermost communicator. Only valid with --grid-comm-mode manual."
    );
    auto* grid_dims_opt = app.add_option(
        "--grid-dims",
        algo_params.grid_dims,
        "Comma-separated size of each grid level, outermost (largest stride) first, e.g. 8,4,2. Must "
        "multiply to the number of ranks. Only valid with --grid-comm-mode manual, and mutually "
        "exclusive with --innermost-communicator-size. Levels beyond the first and the last are only "
        "used by --alltoallv-mode grid."
    );
    grid_dims_opt->delimiter(',');
    app.add_option(
           "--distributed-boruvka-vertex-threshold",
           algo_params.distributed_boruvka_vertex_threshold,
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

    option_defaults->group("kamsta.algo_params.local_reduction");
    app.add_option(
           "--local-reduction-level",
           algo_params.local_reduction.level,
           "level of local reduction to apply to the input before the "
           "actual algorithm starts."
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::LocalReductionLevel>(), CLI::ignore_case));
    app.add_option(
        "--local-reduction-edge-threshold",
        algo_params.local_reduction.edge_threshold,
        "Ratio of local to to total number of edges to apply local "
        "data reduction preprocessing"
    );
    app.add_flag(
        "--use-filtering-in-local-reduction",
        algo_params.local_reduction.use_filtering,
        "Use filtering in local reduction. Currently only support for "
        "local boruvka"
    );
    app.add_flag(
        "--compactify-vertices-in-local-reduction",
        algo_params.local_reduction.compactify_vertices,
        "Rename the vertices surviving the local contraction to a globally consecutive id space, "
        "so that a rank's vertex range is as large as its number of vertices."
    );
    app.add_option(
        "--local-filter-boruvka-basecase-degree-threshold",
        algo_params.local_reduction.filter_basecase_degree_threshold,
        "Avg. degree below which the local filter-Boruvka stops partitioning and contracts the "
        "remaining edges directly."
    );
    app.add_option(
           "--duplicate-removal",
           algo_params.local_reduction.duplicate_removal,
           "How parallel edges are removed in the local reduction [sorting, sampling]. sampling "
           "prefilters the local parallel edges through a hash set before the sort."
    )
        ->transform(
            CLI::CheckedTransformer(string_map<kamsta::DuplicateRemovalMode>(), CLI::ignore_case, normalize_hyphens)
        );
    app.add_option(
        "--duplicate-removal-target-set-size",
        algo_params.local_reduction.duplicate_removal_target_set_size,
        "Number of edges the hash set of --duplicate-removal=sampling should hold. Realized via a "
        "sampled pivot weight, so it is a guess, not a bound. The approach only pays off while the "
        "set fits into cache."
    );

    option_defaults->group("kamsta.algo_params.filter_parameters");
    app.add_option(
        "--filter-boruvka-basecase-degree-threshold",
        algo_params.filter_parameters.basecase_degree_threshold,
        "Avg. degree when to stop partitioning."
    );
    app.add_option(
        "--filter-boruvka-stop-right-recursion",
        algo_params.filter_parameters.stop_right_recursion_threshold_per_pe,
        "Num edges per pe when to actually not do right recursion but return "
        "directly."
    );
    app.add_option(
        "--filter-boruvka-local-edge-threshold-number",
        algo_params.filter_parameters.local_edge_threshold_number,
        "Num edges per pe * thread below which recursion stops and base case "
        "Boruvka is used."
    );

    option_defaults->group("kamsta.algo_params.alltoall_config");
    app.add_option(
           "--alltoallv-algorithm",
           algo_params.alltoall_config.algorithm,
           "algorithm used for the alltoallv exchanges of the distributed sample sort [builtin, pairwise]"
    )
        ->transform(
            CLI::CheckedTransformer(string_map<kamsta::AlltoallAlgorithm>(), CLI::ignore_case, normalize_hyphens)
        );
    app.add_option(
           "--alltoallv-mode",
           algo_params.alltoall_config.mode,
           "whether alltoallv exchanges are performed directly or routed over the process grid "
           "[direct, grid]"
    )
        ->transform(CLI::CheckedTransformer(string_map<kamsta::AlltoallMode>(), CLI::ignore_case, normalize_hyphens));
    app.add_option(
        "--alltoallv-grid-threshold",
        algo_params.alltoall_config.grid_threshold,
        "Average point-to-point message size in bytes (total bytes of an exchange divided by p^2) "
        "above which --alltoallv-mode=grid exchanges directly instead. Determining the volume costs "
        "an allreduce per exchange; 0 disables the check and skips it."
    );

    option_defaults->group("kamsta.algo_params.tree_rooting_config");
    app.add_flag(
        "--tree-rooting-use-local-aggregation,!--tree-rooting-use-no-local-aggregation",
        algo_params.tree_rooting_config.use_aggregation,
        "Use local aggregation during tree rooting pointer doubling."
    );

    option_defaults->group(previous_group);

    return [&config, innermost_comm_size_opt, grid_dims_opt] {
        bool const given      = static_cast<bool>(*innermost_comm_size_opt);
        bool const dims_given = static_cast<bool>(*grid_dims_opt);
        bool const manual     = config.algo_params.grid_comm_mode == kamsta::GridCommMode::manual;
        if ((given || dims_given) && !manual) {
            std::cerr << "Error: --innermost-communicator-size and --grid-dims are only valid with "
                         "--grid-comm-mode manual.\n";
            std::exit(1);
        }
        if (given && dims_given) {
            std::cerr << "Error: --innermost-communicator-size and --grid-dims are mutually exclusive.\n";
            std::exit(1);
        }
        if (manual && !given && !dims_given) {
            std::cerr << "Error: --grid-comm-mode manual requires --innermost-communicator-size or --grid-dims to be "
                         "specified.\n";
            std::exit(1);
        }
        if (dims_given) {
            auto const& dims = config.algo_params.grid_dims;
            auto const  product =
                std::accumulate(dims.begin(), dims.end(), std::size_t{1}, std::multiplies<std::size_t>{});
            if (std::ranges::any_of(dims, [](std::size_t d) { return d == 0; })
                || product != kamping::comm_world().size()) {
                std::cerr << "Error: --grid-dims must be positive and multiply to the number of ranks ("
                          << kamping::comm_world().size() << "), got " << product << ".\n";
                std::exit(1);
            }
        }
    };
}

void apply_common_parameters(Parameters const& params, KamstaConfig& config) {
    config.algo_params.num_threads = params.num_threads;
    switch (params.memory_log_level) {
        case MemoryLogLevel::none:
            config.algo_params.memory_log_level = kamsta::MemoryConsumptionLogLevel::none;
            break;
        case MemoryLogLevel::root_only:
            config.algo_params.memory_log_level = kamsta::MemoryConsumptionLogLevel::root_only;
            break;
        case MemoryLogLevel::all:
            config.algo_params.memory_log_level = kamsta::MemoryConsumptionLogLevel::all;
            break;
        case MemoryLogLevel::min_max_avg:
            config.algo_params.memory_log_level = kamsta::MemoryConsumptionLogLevel::min_max_avg;
            break;
    }
}

} // namespace mst::benchmark
