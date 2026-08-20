#pragma once

#include <nlohmann/detail/macro_scope.hpp>
#include <nlohmann/json.hpp>

#include "kamsta/algorithms/parameters.hpp"

namespace kamsta::tree_rooting {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(TreeRootingConfig, use_aggregation)
} // namespace kamsta::tree_rooting

namespace kamsta::mpi {
// Must live in the namespace GridCommMode is declared in, not in `kamsta`, or ADL misses it and the
// mode is serialized as an integer.
NLOHMANN_JSON_SERIALIZE_ENUM(
    GridCommMode,
    {{GridCommMode::topology_aware, "topology_aware"},
     {GridCommMode::balanced, "balanced"},
     {GridCommMode::manual, "manual"}}
)
} // namespace kamsta::mpi

namespace kamsta {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    FilterBoruvkaParamters,
    basecase_degree_threshold,
    stop_right_recursion_threshold_per_pe,
    local_edge_threshold_number
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    AlltoallAlgorithm,
    {{AlltoallAlgorithm::builtin, "builtin"}, {AlltoallAlgorithm::pairwise, "pairwise"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(AlltoallMode, {{AlltoallMode::direct, "direct"}, {AlltoallMode::grid, "grid"}})

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(AlltoallConfig, algorithm, mode, grid_threshold)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    LocalReductionParameters,
    level,
    edge_threshold,
    duplicate_removal,
    duplicate_removal_target_set_size,
    use_filtering,
    filter_basecase_degree_threshold,
    compactify_vertices
)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    AlgoParameters,
    distributed_boruvka_vertex_threshold,
    compression_level,
    local_reduction,
    vertex_compaction_level,
    enable_multilevel_sorting,
    twolevel_sorting_threshold,
    filter_parameters,
    edge_width,
    edge_id_encoding,
    vertex_name_exchange,
    output_largest_component,
    memory_log_level,
    tree_rooting_config,
    grid_comm_mode,
    grid_dims,
    grid_comm_num_dims,
    alltoall_config
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    EdgeWidth,
    {{EdgeWidth::adaptive, "adaptive"}, {EdgeWidth::bits32, "bits32"}, {EdgeWidth::bits64, "bits64"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    EdgeIdEncoding,
    {{EdgeIdEncoding::positional, "positional"}, {EdgeIdEncoding::packed_endpoints, "packed_endpoints"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    VertexNameExchangeMode,
    {{VertexNameExchangeMode::push, "push"}, {VertexNameExchangeMode::pull, "pull"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    DuplicateRemovalMode,
    {{DuplicateRemovalMode::sorting, "sorting"}, {DuplicateRemovalMode::sampling, "sampling"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    MemoryConsumptionLogLevel,
    {{MemoryConsumptionLogLevel::none, "none"},
     {MemoryConsumptionLogLevel::root_only, "root_only"},
     {MemoryConsumptionLogLevel::all, "all"},
     {MemoryConsumptionLogLevel::min_max_avg, "min_max_avg"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    LocalReductionLevel,
    {{LocalReductionLevel::none, "none"},
     {LocalReductionLevel::local_edge_reduction, "local_edge_contraction"},
     {LocalReductionLevel::local_contraction, "local_contraction"},
     {LocalReductionLevel::local_contraction_then_kruskal, "local_contraction_then_kruskal"},
     {LocalReductionLevel::reduce_edges_then_contract, "reduce_edges_then_contract"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    VertexCompactificationLevel,
    {{VertexCompactificationLevel::do_not_compact_in_first_round, "do_not_compact_in_first_round"},
     {VertexCompactificationLevel::compact_in_first_round, "compact_in_first_round"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(CompressionLevel, {{CompressionLevel::do_not_compress, "do_not_compress"}})

} // namespace kamsta

namespace mst::benchmark {

enum class Algorithm {
    boruvka,
    boruvka_debug,
    filter_boruvka,
    filter_boruvka_debug,
    boruvka_allreduce,
    gather_kruskal,
    /// the shared-memory kernels of the local reduction, which communicate not at all and therefore
    /// only compute an mst on a single rank
    local_boruvka,
    local_filter_boruvka,
    local_kruskal,
    local_filter_kruskal
};

/// @brief Knobs of the single-rank kernels (local_boruvka, local_filter_boruvka, local_kruskal,
/// local_filter_kruskal), which the local reduction calls with parameters of its own. The two
/// filtering variants share the parameters of their common recursion.
struct LocalAlgorithmsConfig {
    bool   discard_reverse_edges            = true;
    double filter_basecase_degree_threshold = 3.0;
    double filter_balance_ratio             = 0.25;
};

/// kamsta's algorithm selection and knobs. Reaches the report through
/// AbstractAlgorithm::config_json(), the same seam a competitor binary uses.
struct KamstaConfig {
    Algorithm              algorithm = Algorithm::boruvka;
    kamsta::AlgoParameters algo_params;
    LocalAlgorithmsConfig  local_algorithms_config;
};

NLOHMANN_JSON_SERIALIZE_ENUM(
    Algorithm,
    {{Algorithm::boruvka, "Boruvka"},
     {Algorithm::boruvka_debug, "Boruvka-Debug"},
     {Algorithm::filter_boruvka, "Filter-Boruvka"},
     {Algorithm::filter_boruvka_debug, "Filter-Boruvka-Debug"},
     {Algorithm::boruvka_allreduce, "Boruvka-Allreduce"},
     {Algorithm::gather_kruskal, "Gather-Kruskal"},
     {Algorithm::local_boruvka, "Local-Boruvka"},
     {Algorithm::local_filter_boruvka, "Local-Filter-Boruvka"},
     {Algorithm::local_kruskal, "Local-Kruskal"},
     {Algorithm::local_filter_kruskal, "Local-Filter-Kruskal"}}
)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    LocalAlgorithmsConfig,
    discard_reverse_edges,
    filter_basecase_degree_threshold,
    filter_balance_ratio
)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(KamstaConfig, algorithm, algo_params, local_algorithms_config)

} // namespace mst::benchmark
