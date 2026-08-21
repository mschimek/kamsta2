#include "kamsta/utils/mpi/grid_communicators.hpp"

#include <numeric>
#include <ranges>

#include <kamping/collectives/allreduce.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta::mpi {

template <typename Communicator>
GridCommunicator<Communicator>::GridCommunicator(Communicator const& global_comm)
    : global_comm_{&global_comm},
      intra_node_comm_(global_comm_->split_to_shared_memory()),
      ranks_per_compute_node_{
          global_comm_->allreduce_single(kamping::send_buf(intra_node_comm_.size()), kamping::op(kamping::ops::max<>{}))
      },
      num_inter_node_comm_{ceil_div(global_comm.size(), ranks_per_compute_node_)} {
    // create inter-node communicator
    int  rank_within_inter_node_comm = static_cast<int>(global_comm.rank() % ranks_per_compute_node_);
    auto inter_node_group            = std::ranges::views::iota(rank_within_inter_node_comm, global_comm.size_signed())
                            | std::views::stride(static_cast<int>(ranks_per_compute_node_))
                            | std::ranges::to<std::vector<int>>();
    inter_node_comm_ = global_comm_->create_subcommunicators(inter_node_group);
}

template <typename Communicator>
GridCommunicator<Communicator>::GridCommunicator(Communicator const& global_comm, std::size_t ranks_per_compute_node)
    : global_comm_{&global_comm},
      ranks_per_compute_node_{ranks_per_compute_node},
      num_inter_node_comm_{ceil_div(global_comm.size(), ranks_per_compute_node)} {
    if (ranks_per_compute_node == 1) {
        intra_node_comm_ = Communicator(MPI_COMM_SELF);
        inter_node_comm_ = Communicator(global_comm.mpi_communicator());
        return;
    }
    // create intra-node communicator
    std::size_t first_rank_own_intra_node_group =
        (global_comm.rank() / ranks_per_compute_node) * ranks_per_compute_node;
    std::size_t size_own_intra_node_group =
        std::min(ranks_per_compute_node, global_comm.size() - first_rank_own_intra_node_group);
    std::vector<int> intra_node_group(size_own_intra_node_group);
    std::ranges::iota(intra_node_group, static_cast<int>(first_rank_own_intra_node_group));
    SPDLOG_DEBUG(fmt::runtime("intra_node_group: {}"), intra_node_group);
    intra_node_comm_ = global_comm_->create_subcommunicators(intra_node_group);

    // create inter-node communicator
    int  rank_within_inter_node_comm = static_cast<int>(global_comm.rank() % ranks_per_compute_node);
    auto inter_node_group            = std::ranges::views::iota(rank_within_inter_node_comm, global_comm.size_signed())
                            | std::views::stride(static_cast<int>(ranks_per_compute_node_))
                            | std::ranges::to<std::vector<int>>();
    SPDLOG_DEBUG(fmt::runtime("inter_node_group: {}"), inter_node_group);
    inter_node_comm_ = global_comm_->create_subcommunicators(inter_node_group);
}

template <typename Communicator>
auto GridCommunicator<Communicator>::global_comm() const -> Communicator const& {
    return *global_comm_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::inter_node_comm() const -> Communicator const& {
    return inter_node_comm_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::intra_node_comm() const -> Communicator const& {
    return intra_node_comm_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::global_rank(std::size_t intra_node_rank, std::size_t inter_node_rank) const
    -> std::size_t {
    return intra_node_rank + (inter_node_rank * ranks_per_compute_node_);
}

template <typename Communicator>
auto GridCommunicator<Communicator>::global_rank_signed(std::size_t intra_node_rank, std::size_t inter_node_rank) const
    -> int {
    return static_cast<int>(global_rank(intra_node_rank, inter_node_rank));
}

template <typename Communicator>
auto GridCommunicator<Communicator>::inter_node_rank(std::size_t global_rank) const -> std::size_t {
    return global_rank / ranks_per_compute_node_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::intra_node_rank(std::size_t global_rank) const -> std::size_t {
    return global_rank % ranks_per_compute_node_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::inter_node_rank_signed(std::size_t global_rank) const -> int {
    return static_cast<int>(inter_node_rank(global_rank));
}

template <typename Communicator>
auto GridCommunicator<Communicator>::intra_node_rank_signed(std::size_t global_rank) const -> int {
    return static_cast<int>(intra_node_rank(global_rank));
}

template <typename Communicator>
auto GridCommunicator<Communicator>::inter_node_rank() const -> std::size_t {
    return inter_node_comm_.rank();
}

template <typename Communicator>
auto GridCommunicator<Communicator>::intra_node_rank() const -> std::size_t {
    return intra_node_comm_.rank();
}

template <typename Communicator>
auto GridCommunicator<Communicator>::last_intra_node_comm_size() const -> std::size_t {
    return global_comm_->size() % ranks_per_compute_node_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::is_complete() const -> bool {
    return global_comm_->size() % ranks_per_compute_node_ == 0;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::ranks_per_compute_node() const -> std::size_t {
    return ranks_per_compute_node_;
}

template <typename Communicator>
auto GridCommunicator<Communicator>::in_last_intra_node_communicator(std::size_t global_rank) const -> bool {
    return inter_node_rank(global_rank) + 1 == num_inter_node_comm_;
}

// MemoryAwareGridRouting

template <typename Communicator>
MemoryAwareGridRouting<Communicator>::MemoryAwareGridRouting(GridCommunicator<Communicator> const& grid_comm)
    : grid_comm_{&grid_comm} {}

template <typename Communicator>
auto MemoryAwareGridRouting<Communicator>::is_next_hop_direct(std::size_t sender, std::size_t receiver) -> bool {
    if (sender >= receiver) {
        return true;
    }
    std::int64_t const inter_node_distance = static_cast<std::int64_t>(grid_comm_->inter_node_rank(receiver))
                                             - static_cast<std::int64_t>(grid_comm_->inter_node_rank(sender));
    auto const ranks_per_node = static_cast<std::int64_t>(grid_comm_->ranks_per_compute_node());
    auto receiver_proxy =
        static_cast<std::size_t>(static_cast<std::int64_t>(sender) + (inter_node_distance * ranks_per_node));
    return receiver_proxy < grid_comm_->global_comm().size();
}

template class GridCommunicator<MultithreadComm>;
template class MemoryAwareGridRouting<MultithreadComm>;

auto get_ranks_per_node(kamping::Communicator<> const& comm) -> std::size_t {
    GridCommunicator grid_comm{comm};
    return grid_comm.ranks_per_compute_node();
}
auto compute_grid_dimensions(std::size_t comm_size) -> std::pair<std::size_t, std::size_t> {
    std::array<int, 2> dims{0, 0};
    MPI_Dims_create(static_cast<int>(comm_size), 2, dims.data());
    if (dims[0] < dims[1]) {
        std::swap(dims[0], dims[1]);
    }
    return std::make_pair(static_cast<std::size_t>(dims[0]), static_cast<std::size_t>(dims[1]));
}

} // namespace kamsta::mpi
