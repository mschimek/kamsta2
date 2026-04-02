#pragma once

#include <span>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi_utils.hpp"
namespace kamsta::tree_rooting {
struct TreeRootingConfig {
    bool use_aggregation = false;
};

struct parent_rank_t {
    std::uint64_t parent;
    std::uint32_t parent_rank;
};

void pointer_jumping(
    TreeRootingConfig const& config, std::span<parent_rank_t> parent_array, mpi::MultithreadComm const& comm
);
void pointer_jumping(
    TreeRootingConfig const& config, std::span<VId> parent_array, mpi::MultithreadComm const& comm
);
void pointer_jumping(
    TreeRootingConfig const&      config,
    std::span<parent_rank_t>      parent_array,
    std::span<std::uint8_t const> is_entry_finished,
    mpi::MultithreadComm const&   comm
);
} // namespace kamsta::tree_rooting
