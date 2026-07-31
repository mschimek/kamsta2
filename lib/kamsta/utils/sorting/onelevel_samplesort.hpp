#pragma once

#include <algorithm>
#include <random>
#include <span>
#include <vector>

#include <kamping/measurements/timer.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "RQuick/RQuick.hpp"
#include "kamping/collectives/allreduce.hpp"
#include "kamping/collectives/exscan.hpp"
#include "kamping/mpi_datatype.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/utils.hpp"

namespace kamsta::sorting::onelevel {
template <typename T, typename Communicator>
auto exchange(
    default_init_vector<T>&&   elements,
    default_init_vector<int>&& destinations,
    Communicator const&        comm,
    std::size_t                num_threads,
    AlltoallConfig const&      alltoall_config
) -> default_init_vector<T> {
    using namespace kamping::params;
    auto generate = [&](std::size_t index) {
        return elements[index];
    };

    auto destination = [&](std::size_t index) {
        return mlx::destination_t::to(destinations[index]);
    };

    auto packed = mlx::pack_by_rank(
        par_exec(num_threads),
        elements.size(),
        generate,
        destination,
        comm,
        mlx::recompute_destinations,
        default_init_allocator<T>{}
    );
    dump(std::move(elements));
    dump(std::move(destinations));
    return dispatch_alltoallv(
        alltoall_config,
        comm,
        send_buf(packed.data),
        send_counts(packed.counts),
        send_displs(packed.displs)
    );
}
template <typename Container, typename Communicator, typename Comp>
auto sort_impl(
    Container&&                                elements,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    Comp const&                                comp,
    AlltoallConfig const&                      alltoall_config,
    MemoryConsumptionLogLevel                  memory_log_level
) {
    using T = typename std::remove_cvref_t<Container>::value_type;
    std::span<T const> elements_view(elements.data(), elements.size());
    kamping::measurements::timer().synchronize_and_start("partition");
    auto partitions = sorting::partition(elements_view, grid_comm.global_comm(), 1U, comp);
    log_memory(memory_log_level, "after partition level 1", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("exchange");
    auto recv_elements = exchange(
        std::forward<Container>(elements),
        std::move(partitions),
        grid_comm.global_comm(),
        grid_comm.global_comm().thread_size(),
        alltoall_config
    );

    log_memory(memory_log_level, "after exchange", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "exchange level two num recv elems {}", recv_elements.size());

    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "recv_elements level 2 {}", recv_elements.size());
    kamping::measurements::timer().synchronize_and_start("local-sorting");
    ips4o::parallel::sort(recv_elements.begin(), recv_elements.end(), comp);
    kamping::measurements::timer().stop_and_append();
    return recv_elements;
}
template <typename T, typename Communicator, typename Comp>
auto sort(
    std::span<T const>                         elements,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    Comp&&                                     comp,
    AlltoallConfig const&                      alltoall_config,
    MemoryConsumptionLogLevel                  memory_log_level
) -> default_init_vector<T> {
    return sort_impl(elements, grid_comm, std::forward<Comp>(comp), alltoall_config, memory_log_level);
}

template <typename T, typename Communicator, typename Comp>
auto sort(
    default_init_vector<T>&&                   elements,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    Comp&&                                     comp,
    AlltoallConfig const&                      alltoall_config,
    MemoryConsumptionLogLevel                  memory_log_level
) -> default_init_vector<T> {
    return sort_impl(std::move(elements), grid_comm, std::forward<Comp>(comp), alltoall_config, memory_log_level);
}
} // namespace kamsta::sorting::onelevel
