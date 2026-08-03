#pragma once

#include <cstddef>
#include <optional>

#include <kamping/communicator.hpp>
#include <kassert/kassert.hpp>
#include <mpi.h>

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
    local_contraction_then_kruskal
};
enum class VertexCompactificationLevel { do_not_compact_in_first_round, compact_in_first_round };
/// How the process grid is factored. Defined next to the grid itself; re-exported here because
/// `AlgoParameters` (and the benchmark CLI) name it unqualified.
using mpi::GridCommMode;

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
    std::size_t                 num_threads                          = 1;
    GridCommMode                grid_comm_mode                       = GridCommMode::topology_aware;
    std::size_t                 innermost_communicator_size          = 1;
    std::size_t                 distributed_boruvka_vertex_threshold = 35'000;
    std::size_t                 twolevel_sorting_threshold           = 1'000'000;
    double                      local_reduction_edge_threshold       = 0.5;
    FilterBoruvkaParamters      filter_parameters;
    CompressionLevel            compression_level            = CompressionLevel::do_not_compress;
    LocalReductionLevel         local_reduction_level        = LocalReductionLevel::none;
    bool                        filtering_in_local_reduction = false;
    VertexCompactificationLevel vertex_compaction_level = VertexCompactificationLevel::do_not_compact_in_first_round;
    MemoryConsumptionLogLevel   memory_log_level        = MemoryConsumptionLogLevel::none;
    tree_rooting::TreeRootingConfig tree_rooting_config;
    AlltoallConfig                  alltoall_config;
};

/// @brief Builds the communication context for a run.
///
/// Lives here rather than in `comm_ctx.hpp` because `mpi::CommCtx` deliberately does not know about
/// `AlgoParameters` — letting it include `parameters.hpp` would close an include cycle through
/// `alltoall_dispatch.hpp`.
///
/// A grid is built unless the run neither routes its alltoallvs over one nor sorts in two levels. The
/// latter matters because the two-level sample sort exchanges on the grid's two dimensions regardless
/// of `AlltoallMode`.
inline auto make_comm_ctx(AlgoParameters const& algo_params, MPI_Comm comm) -> mpi::CommCtx {
    std::optional<mpi::GridSpec> const grid_spec{
        mpi::GridSpec{algo_params.grid_comm_mode, algo_params.innermost_communicator_size}
    };
    KASSERT(
        algo_params.alltoall_config.mode != AlltoallMode::grid || grid_spec.has_value(),
        "AlltoallMode::grid was requested but no process grid is being built",
        kamping::assert::light
    );
    return mpi::CommCtx{comm, algo_params.num_threads, grid_spec};
}
} // namespace kamsta
