#pragma once

#include <cstddef>

#include <kamping/communicator.hpp>
#include <spdlog/spdlog.h>

namespace kamsta {
enum class CompressionLevel { do_not_compress };
enum class LocalReductionLevel { none, local_edge_reduction, local_contraction };
struct AlgoParameters {
    AlgoParameters() {
        KASSERT(kamping::mpi_env.initialized());
        if (!kamping::mpi_env.initialized()) {
            spdlog::error("world size not known when initializing parameters ...");
        }
        distributed_boruvka_vertex_threshold = std::max(35'000ull, 2ull * kamping::world_size());
    }
    std::size_t num_threads                          = 1;
    std::size_t max_ranks_per_compute_node           = 1;
    std::size_t distributed_boruvka_vertex_threshold = 35'000;
    double local_reduction_edge_threshold = 0.5;
    CompressionLevel compression_level = CompressionLevel::do_not_compress;
    LocalReductionLevel local_reduction_level = LocalReductionLevel::none;
};
} // namespace kamsta
