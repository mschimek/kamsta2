#pragma once

#include <span>

#include "kamsta/datastructures/vertex_compactification.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/mpi_utils.hpp"
namespace kamsta::tree_rooting {
struct TreeRootingConfig {
    bool use_aggregation = false;
};

struct parent_rank_t {
    std::uint64_t parent;
    std::uint32_t parent_rank;
    friend auto   operator<<(std::ostream& out, parent_rank_t const& elem) -> std::ostream& {
        return out << "(parent=" << elem.parent << ", rank=" << elem.parent_rank << ")";
    }
};

void pointer_jumping(
    TreeRootingConfig const&    config,
    AlltoallConfig const&       alltoall_config,
    std::span<parent_rank_t>    parent_array,
    mpi::MultithreadComm const& comm
);
void pointer_jumping(
    TreeRootingConfig const&    config,
    AlltoallConfig const&       alltoall_config,
    std::span<VId>              parent_array,
    mpi::MultithreadComm const& comm
);
void pointer_jumping(
    TreeRootingConfig const&      config,
    AlltoallConfig const&         alltoall_config,
    std::span<parent_rank_t>      parent_array,
    std::span<std::uint8_t const> is_entry_finished,
    mpi::MultithreadComm const&   comm
);
void pointer_jumping(
    TreeRootingConfig const&                   config,
    AlltoallConfig const&                      alltoall_config,
    std::span<parent_rank_t>                   parent_array,
    std::span<std::uint8_t const>              is_entry_finished,
    kamsta::CompactedLocalVertexStorage const& locator,
    mpi::MultithreadComm const&                comm
);

void pointer_jumping(
    TreeRootingConfig const&            config,
    AlltoallConfig const&               alltoall_config,
    std::span<parent_rank_t>            parent_array,
    std::span<std::uint8_t const>       is_entry_finished,
    kamsta::TrivialVertexStorage const& locator,
    mpi::MultithreadComm const&         comm
);

} // namespace kamsta::tree_rooting

template <>
struct fmt::formatter<kamsta::tree_rooting::parent_rank_t> : fmt::ostream_formatter {};
