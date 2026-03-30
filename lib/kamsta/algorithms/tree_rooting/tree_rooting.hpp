#pragma once

#include <span>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi_utils.hpp"
namespace kamsta::tree_rooting {
struct TreeRootingConfig {
    bool use_aggregation = false;
};
void pointer_jumping(TreeRootingConfig const& config, std::span<VId> parent_array, mpi::MultithreadComm const& comm);
} // namespace kamsta::tree_rooting
