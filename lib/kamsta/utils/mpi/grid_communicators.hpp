#pragma once

#include <cstddef>
#include <utility>

#include <kamping/communicator.hpp>

#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta::mpi {

template <typename Communicator>
class GridCommunicator {
public:
    using GlobalCommunicator = Communicator;

    /// Auto-detect node topology via shared memory splitting.
    explicit GridCommunicator(Communicator const& global_comm);

    /// Explicit ranks-per-node constructor.
    GridCommunicator(Communicator const& global_comm, std::size_t ranks_per_compute_node);

    [[nodiscard]] auto global_comm() const -> Communicator const&;
    [[nodiscard]] auto inter_node_comm() const -> Communicator const&;
    [[nodiscard]] auto intra_node_comm() const -> Communicator const&;

    [[nodiscard]] auto global_rank(std::size_t intra_node_rank, std::size_t inter_node_rank) const -> std::size_t;
    [[nodiscard]] auto global_rank_signed(std::size_t intra_node_rank, std::size_t inter_node_rank) const -> int;
    [[nodiscard]] auto inter_node_rank(std::size_t global_rank) const -> std::size_t;
    [[nodiscard]] auto intra_node_rank(std::size_t global_rank) const -> std::size_t;
    [[nodiscard]] auto inter_node_rank_signed(std::size_t global_rank) const -> int;
    [[nodiscard]] auto intra_node_rank_signed(std::size_t global_rank) const -> int;

    [[nodiscard]] auto inter_node_rank() const -> std::size_t;
    [[nodiscard]] auto intra_node_rank() const -> std::size_t;
    [[nodiscard]] auto last_intra_node_comm_size() const -> std::size_t;
    [[nodiscard]] auto is_complete() const -> bool;
    [[nodiscard]] auto ranks_per_compute_node() const -> std::size_t;
    [[nodiscard]] auto in_last_intra_node_communicator(std::size_t global_rank) const -> bool;

private:
    Communicator const* global_comm_;
    Communicator        intra_node_comm_;
    std::size_t         ranks_per_compute_node_;
    std::size_t         num_inter_node_comm_;
    Communicator        inter_node_comm_;
};

template <typename Communicator>
class MemoryAwareGridRouting {
public:
    explicit MemoryAwareGridRouting(GridCommunicator<Communicator> const& grid_comm);

    auto is_next_hop_direct(std::size_t sender, std::size_t receiver) -> bool;

private:
    GridCommunicator<Communicator> const* grid_comm_;
};

auto get_ranks_per_node(kamping::Communicator<> const& comm) -> std::size_t;
auto compute_grid_dimensions(std::size_t comm_size) -> std::pair<std::size_t, std::size_t>;

} // namespace kamsta::mpi
