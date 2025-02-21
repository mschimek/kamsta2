#pragma once

#include <kamping/collectives/allreduce.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/utils/mpi/shift_communication_patterns.hpp"

namespace kamsta {
template <typename T, typename Communicator, typename Comp>
bool is_sorted(std::span<T const> data, Communicator const& comm, Comp&& comp) {
    using namespace kamping;
    std::vector<T> front_back;
    if (!data.empty()) {
        front_back.push_back(data.front());
        front_back.push_back(data.back());
    }
    auto const global_borders     = comm.allgatherv(send_buf(front_back));
    if(comm.is_root()) {
        spdlog::debug("is sorted border overview: {}", global_borders);
    }
    bool const is_locally_sorted  = std::is_sorted(data.begin(), data.end(), comp);
    bool const is_globally_sorted = std::is_sorted(global_borders.begin(), global_borders.end(), comp);
    return comm.allreduce_single(send_buf(is_locally_sorted & is_globally_sorted), op(ops::logical_and<>{}));
}
} // namespace kamsta
