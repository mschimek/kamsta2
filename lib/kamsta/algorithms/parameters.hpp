#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <kamping/communicator.hpp>
#include <kassert/kassert.hpp>
#include <mpi.h>

#include "kamsta/algorithms/edge_width.hpp"
#include "kamsta/algorithms/tree_rooting/tree_rooting.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

namespace kamsta {
enum class CompressionLevel : std::uint8_t { do_not_compress };
enum class LocalReductionLevel : std::uint8_t {
    none,
    local_edge_reduction,
    local_contraction,
    local_contraction_with_filtering,
    local_contraction_then_kruskal,
    reduce_edges_then_contract
};
enum class VertexCompactificationLevel { do_not_compact_in_first_round, compact_in_first_round };
enum class DuplicateRemovalMode : std::uint8_t { sorting, sampling };
enum class VertexNameExchangeMode : std::uint8_t { push, pull };
using mpi::GridCommMode;

/// @brief Everything controlling the local reduction applied before the distributed phases.
struct LocalReductionParameters {
    LocalReductionLevel  level                             = LocalReductionLevel::none;
    double               edge_threshold                    = 0.5;
    DuplicateRemovalMode duplicate_removal                 = DuplicateRemovalMode::sorting;
    std::size_t          duplicate_removal_target_set_size = 100'000;
    bool                 use_filtering                     = false;
    double               filter_basecase_degree_threshold  = 3.0;
    bool                 compactify_vertices               = false;
};

struct FilterBoruvkaParamters {
    double      basecase_degree_threshold             = 6.0;
    std::size_t stop_right_recursion_threshold_per_pe = 5'000;
    std::size_t local_edge_threshold_number           = 10'000;
};

struct AlgoParameters {
    AlgoParameters() {
        KASSERT(kamping::mpi_env.initialized());
        if (!kamping::mpi_env.initialized()) {
            spdlog::error("world size not known when initializing parameters ...");
        }
        distributed_boruvka_vertex_threshold = std::max(35'000ull, 2ull * kamping::world_size());
    }
    std::size_t                 num_threads                           = 1;
    GridCommMode                grid_comm_mode                        = GridCommMode::topology_aware;
    std::vector<std::size_t>    grid_dims;
    std::size_t                 grid_comm_num_dims                    = 2;
    std::size_t                 distributed_boruvka_vertex_threshold  = 35'000;
    bool                        enable_multilevel_sorting             = true;
    std::size_t                 twolevel_sorting_threshold            = 1'000'000;
    bool                        unsplit_neighborhoods                 = false;
    FilterBoruvkaParamters      filter_parameters;
    LocalReductionParameters    local_reduction;
    CompressionLevel            compression_level        = CompressionLevel::do_not_compress;
    VertexCompactificationLevel vertex_compaction_level  = VertexCompactificationLevel::do_not_compact_in_first_round;
    MemoryConsumptionLogLevel   memory_log_level         = MemoryConsumptionLogLevel::none;
    EdgeWidth                   edge_width               = EdgeWidth::adaptive;
    EdgeIdEncoding              edge_id_encoding         = EdgeIdEncoding::positional;
    VertexNameExchangeMode      vertex_name_exchange     = VertexNameExchangeMode::push;
    bool                        output_largest_component = false;
    tree_rooting::TreeRootingConfig tree_rooting_config;
    AlltoallConfig                  alltoall_config;
};

/// @brief Builds the communication context for a run.
///
/// Lives here because `mpi::CommCtx` must not include `parameters.hpp` (include cycle through
/// `alltoall_dispatch.hpp`). A grid is built only if something uses it: grid-mode alltoallv or the
/// two-level sample sort.
inline auto make_comm_ctx(AlgoParameters const& algo_params, MPI_Comm comm) -> mpi::CommCtx {
    bool const needs_grid =
        algo_params.enable_multilevel_sorting || algo_params.alltoall_config.mode == AlltoallMode::grid;
    std::optional<mpi::GridSpec> grid_spec;
    if (needs_grid) {
        grid_spec.emplace(algo_params.grid_comm_mode, algo_params.grid_dims, algo_params.grid_comm_num_dims);
    }
    return mpi::CommCtx{comm, algo_params.num_threads, grid_spec};
}
} // namespace kamsta
