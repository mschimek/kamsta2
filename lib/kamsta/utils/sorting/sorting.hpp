#pragma once

#include "kamsta/utils/sorting/onelevel_samplesort.hpp"
#include "kamsta/utils/sorting/twolevel_samplesort.hpp"

namespace kamsta {
namespace sorting {

template <typename T, typename Communicator, typename Comp>
auto sort_dispatch(
    default_init_vector<T>&&                   elements,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    Comp&&                                     comp,
    std::size_t                                avg_elemes_threshold,
    AlltoallConfig const&                      alltoall_config,
    MemoryConsumptionLogLevel                  memory_log_level = MemoryConsumptionLogLevel::none
) -> default_init_vector<T> {
    std::size_t const total_num_elems =
        grid_comm.global_comm().allreduce_single(kamping::send_buf(elements.size()), kamping::op(std::plus<>{}));
    std::size_t const avg_num_elems = total_num_elems / grid_comm.global_comm().size();
    if (avg_num_elems >= avg_elemes_threshold) {
        return sorting::onelevel::sort(
            std::move(elements),
            grid_comm,
            std::forward<Comp>(comp),
            alltoall_config,
            memory_log_level
        );
    }
    return sorting::twolevel::sort(
        std::move(elements),
        grid_comm,
        std::forward<Comp>(comp),
        alltoall_config,
        memory_log_level
    );
}
} // namespace sorting
} // namespace kamsta
