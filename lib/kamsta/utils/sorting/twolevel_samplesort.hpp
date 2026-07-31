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

#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/utils.hpp"

namespace kamsta::sorting::twolevel {
template <typename T, typename Communicator, typename ReleaseCb>
auto exchange_level_one_impl(
    std::span<T const>                         elements,
    default_init_vector<int>&&                 destinations,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    AlltoallConfig const&                      alltoall_config,
    ReleaseCb const&                           release_cb
) -> default_init_vector<T> {
    using namespace kamping::params;

    kamping::measurements::timer().synchronize_and_start("prox-exchange");
    auto rerouted_elements = sorting::intra_node_proxy_exchange(
        elements,
        destinations,
        grid_comm,
        alltoall_config
    ); // also sets destinations to -1 for elements rerouted in proxy
       // exchange
       //
    kamping::measurements::timer().stop_and_append();
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "additional elements: {}", rerouted_elements);

    auto generate = [&](std::size_t index) {
        if (index < elements.size()) {
            return elements[index];
        } else {
            std::size_t const local_index = index - elements.size();
            KASSERT(local_index < rerouted_elements.size());
            return rerouted_elements[local_index];
        }
    };

    auto destination = [&](std::size_t index) {
        if (index < elements.size()) {
            return destinations[index];
        } else {
            // additional elements have last intra-node group as destination
            PEID const target_rank = static_cast<int>(grid_comm.inter_node_comm().size()) - 1;
            SPDLOG_DEBUG("index: {}, target rank {}", index, target_rank);
            return target_rank;
        }
    };

    kamping::measurements::timer().synchronize_and_start("prepare-send");
    auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
        elements.size() + rerouted_elements.size(),
        generate,
        destination,
        grid_comm.global_comm().thread_size(),
        grid_comm.inter_node_comm()
    );
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("dump");
    dump(std::move(destinations));
    dump(std::move(rerouted_elements));
    release_cb();
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("do-alltoallv");
    auto res = dispatch_alltoallv(
        alltoall_config,
        grid_comm.inter_node_comm(),
        send_buf(sbuf),
        send_counts(scounts),
        send_displs(sdispls)
    );
    kamping::measurements::timer().stop_and_append();
    return res;
}

template <typename T, typename Communicator>
auto exchange_level_one(
    std::span<T const>                         elements,
    default_init_vector<int>&&                 destinations,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    AlltoallConfig const&                      alltoall_config
) -> default_init_vector<T> {
    auto no_op = []() {
    };
    return exchange_level_one_impl(elements, std::move(destinations), grid_comm, alltoall_config, no_op);
}

template <typename T, typename Communicator>
auto exchange_level_one(
    default_init_vector<T>&&                   elements,
    default_init_vector<int>&&                 destinations,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    AlltoallConfig const&                      alltoall_config
) -> default_init_vector<T> {
    auto release_elements = [&]() {
        elements.clear();
        dump(std::move(elements));
    };
    return exchange_level_one_impl(
        std::span<T const>(elements),
        std::move(destinations),
        grid_comm,
        alltoall_config,
        release_elements
    );
}

template <typename T, typename Communicator>
auto exchange_level_two(
    default_init_vector<T>&&                   elements,
    default_init_vector<int>&&                 destinations,
    mpi::GridCommunicator<Communicator> const& grid_comm,
    AlltoallConfig const&                      alltoall_config
) -> default_init_vector<T> {
    using namespace kamping::params;
    auto generate = [&](std::size_t index) {
        return elements[index];
    };

    auto destination = [&](std::size_t index) {
        return destinations[index];
    };

    auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
        elements.size(),
        generate,
        destination,
        grid_comm.global_comm().thread_size(),
        grid_comm.intra_node_comm()
    );
    dump(std::move(elements));
    dump(std::move(destinations));
    return dispatch_alltoallv(
        alltoall_config,
        grid_comm.intra_node_comm(),
        send_buf(sbuf),
        send_counts(scounts),
        send_displs(sdispls)
    );
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<int>
partition_level_one(std::span<T const> elements, mpi::GridCommunicator<Communicator> const& grid_comm, Comp&& comp) {
    return sorting::partition(
        elements,
        grid_comm.global_comm(),
        grid_comm.ranks_per_compute_node(),
        std::forward<Comp>(comp)
    );
}

template <typename T, typename Communicator, typename Comp>
default_init_vector<int>
partition_level_two(std::span<T const> elements, mpi::GridCommunicator<Communicator> const& grid_comm, Comp&& comp) {
    return sorting::partition(elements, grid_comm.intra_node_comm(), 1U, std::forward<Comp>(comp));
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
    kamping::measurements::timer().synchronize_and_start("partition-level-one");
    auto partitions = partition_level_one(elements_view, grid_comm, comp);
    log_memory(memory_log_level, "after partition level 1", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("exchange-level-one");
    auto recv_elements =
        exchange_level_one(std::forward<Container>(elements), std::move(partitions), grid_comm, alltoall_config);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "recv_elements level 1 {}", recv_elements.size());

    log_memory(memory_log_level, "after exchange level 1", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "exchange level one");

    bool const nontrivial_second_level = grid_comm.intra_node_comm().size() > 1U;
    kamping::measurements::timer().synchronize_and_start("partition-level-two");
    if (nontrivial_second_level) {
        partitions = partition_level_two(std::span<T const>(recv_elements), grid_comm, comp);
    }
    log_memory(memory_log_level, "after partition level 2", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("exchange-level-two");
    if (nontrivial_second_level) {
        recv_elements = exchange_level_two(std::move(recv_elements), std::move(partitions), grid_comm, alltoall_config);
    }
    log_memory(memory_log_level, "after exchange level 2", get_max_memory_mb());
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
} // namespace kamsta::sorting::twolevel

//
