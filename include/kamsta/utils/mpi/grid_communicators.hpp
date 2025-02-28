#pragma once

#include <cstddef>
#include <numeric>

#include <kamping/communicator.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/utils/utils.hpp"

namespace kamsta::mpi {

template <typename Communicator>
class MemoryAwareGridCommmunicator {
public:
    MemoryAwareGridCommmunicator(Communicator const& global_comm, std::size_t ranks_per_compute_node)
        : global_comm_{global_comm},
          ranks_per_compute_node_{ranks_per_compute_node},
          num_inter_node_comm_{ceil_div(global_comm.size(), ranks_per_compute_node)} {
        // create inter-node communicator
        std::vector<int> inter_node_group;
        int              rank_within_inter_node_comm = static_cast<int>(global_comm.rank() % ranks_per_compute_node);
        for (int i = rank_within_inter_node_comm; i < global_comm.size_signed();
             i += static_cast<int>(ranks_per_compute_node)) {
            inter_node_group.push_back(i);
        }
        spdlog::debug(fmt::runtime("inter_node_group: {}"), inter_node_group);
        inter_node_comm_ = global_comm.create_subcommunicators(inter_node_group);

        // create intra-node communicator
        std::size_t first_rank_own_intra_node_group =
            (global_comm.rank() / ranks_per_compute_node) * ranks_per_compute_node;
        std::size_t size_own_intra_node_group = std::min(
            ranks_per_compute_node,
            global_comm.size() - first_rank_own_intra_node_group
        ); // handle special case if own group is last incomplete group
        std::vector<int> intra_node_group(size_own_intra_node_group);
        std::iota(intra_node_group.begin(), intra_node_group.end(), first_rank_own_intra_node_group);
        spdlog::debug(fmt::runtime("intra_node_group: {}"), intra_node_group);
        intra_node_comm_ = global_comm.create_subcommunicators(intra_node_group);
    }

    Communicator const& global_comm() const {
        return global_comm_;
    }

    Communicator const& inter_node_comm() const {
        return inter_node_comm_;
    }

    Communicator const& intra_node_comm() const {
        return intra_node_comm_;
    }

    std::size_t inter_node_rank(std::size_t global_rank) const {
        return global_rank / ranks_per_compute_node_;
    }

    std::size_t intra_node_rank(std::size_t global_rank) const {
        return global_rank % ranks_per_compute_node_;
    }

    std::size_t inter_node_rank() const {
        return inter_node_comm_.rank();
    }

    std::size_t intra_node_rank() const {
        return intra_node_comm_.rank();
    }

    std::size_t last_intra_node_comm_size() const {
        return global_comm_.size() % ranks_per_compute_node_;
    }

    bool is_last_intra_node_comm_complete() const {
        global_comm_.size() % ranks_per_compute_node_ == 0;
    }

    std::size_t ranks_per_compute_node() const {
        return ranks_per_compute_node_;
    }

    bool is_part_of_last_intra_node_communicator(std::size_t global_rank) const {
        return inter_node_rank(global_rank) + 1 == num_inter_node_comm_;
    }

private:
    Communicator const& global_comm_;
    std::size_t         ranks_per_compute_node_;
    std::size_t         num_inter_node_comm_;
    Communicator        inter_node_comm_;
    Communicator        intra_node_comm_;
};

template <typename Communicator>
class MemoryAwareGridRouting {
public:
    MemoryAwareGridRouting(MemoryAwareGridCommmunicator<Communicator> const& grid_comm) : grid_comm_{grid_comm} {}

    bool is_next_hop_direct(std::size_t sender, std::size_t receiver) {
        if (sender >= receiver) {
            // only last intra node communicator may be incomplete
            return true;
        }
        std::int64_t const inter_node_distance = static_cast<std::int64_t>(grid_comm_.inter_node_rank(receiver))
                                                 - static_cast<std::int64_t>(grid_comm_.inter_node_rank(sender));
        std::size_t receiver_proxy = static_cast<std::size_t>(
            static_cast<int64_t>(sender) + inter_node_distance * grid_comm_.ranks_per_compute_node()
        );
        return receiver_proxy < grid_comm_.global_comm().size();
    }

private:
    MemoryAwareGridCommmunicator<Communicator> const& grid_comm_;
};

} // namespace kamsta::mpi
