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
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/utils.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta::sorting::twolevel {
/// The grid is complete, so every rank has a direct level-two partner in its own intra-node
/// communicator and the elements can go straight to their level-one destination.
template <typename T, typename ReleaseCb>
auto exchange_level_one_impl(
    std::span<T const>         elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           ctx,
    AlltoallConfig const&      alltoall_config,
    ReleaseCb const&           release_cb
) -> default_init_vector<T> {
    using namespace kamping::params;

    auto generate = [&](std::size_t index) {
        return elements[index];
    };

    auto destination = [&](std::size_t index) {
        return destinations[index];
    };

    // This exchange is one dimension of the grid routing, so it must not be routed over a grid again.
    auto const            inter_node = ctx.inter_node();
    AlltoallConfig const  flat_config{alltoall_config.algorithm, AlltoallMode::direct};

    kamping::measurements::timer().synchronize_and_start("prepare-send");
    auto [sbuf, scounts, sdispls] =
        mpi::prepare_send_buf(elements.size(), generate, destination, ctx.num_threads(), inter_node.comm());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("dump");
    dump(std::move(destinations));
    release_cb();
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("do-alltoallv");
    auto res = dispatch_alltoallv(flat_config, inter_node, sbuf, scounts, sdispls);
    kamping::measurements::timer().stop_and_append();
    return res;
}

template <typename T>
auto exchange_level_one(
    std::span<T const>         elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           ctx,
    AlltoallConfig const&      alltoall_config
) -> default_init_vector<T> {
    auto no_op = []() {
    };
    return exchange_level_one_impl(elements, std::move(destinations), ctx, alltoall_config, no_op);
}

template <typename T>
auto exchange_level_one(
    default_init_vector<T>&&   elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           ctx,
    AlltoallConfig const&      alltoall_config
) -> default_init_vector<T> {
    auto release_elements = [&]() {
        elements.clear();
        dump(std::move(elements));
    };
    return exchange_level_one_impl(
        std::span<T const>(elements),
        std::move(destinations),
        ctx,
        alltoall_config,
        release_elements
    );
}

template <typename T>
auto exchange_level_two(
    default_init_vector<T>&&   elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           ctx,
    AlltoallConfig const&      alltoall_config
) -> default_init_vector<T> {
    using namespace kamping::params;
    auto generate = [&](std::size_t index) {
        return elements[index];
    };

    auto destination = [&](std::size_t index) {
        return destinations[index];
    };

    // The other dimension of the grid routing, so likewise not routed over a grid again.
    auto const           intra_node = ctx.intra_node();
    AlltoallConfig const flat_config{.algorithm=alltoall_config.algorithm, .mode=AlltoallMode::direct};

    auto [sbuf, scounts, sdispls] =
        mpi::prepare_send_buf(elements.size(), generate, destination, ctx.num_threads(), intra_node.comm());
    dump(std::move(elements));
    dump(std::move(destinations));
    return dispatch_alltoallv(flat_config, intra_node, sbuf, scounts, sdispls);
}

template <typename T, typename Comp>
default_init_vector<int> partition_level_one(std::span<T const> elements, mpi::CommCtxView ctx, Comp&& comp) {
    return sorting::partition(
        elements,
        ctx.comm(),
        ctx.grid().ranks_per_compute_node(),
        std::forward<Comp>(comp)
    );
}

template <typename T, typename Comp>
default_init_vector<int> partition_level_two(std::span<T const> elements, mpi::CommCtxView ctx, Comp&& comp) {
    return sorting::partition(elements, ctx.grid().intra_node_comm(), 1U, std::forward<Comp>(comp));
}

template <typename Container, typename Comp>
auto sort_impl(
    Container&&               elements,
    mpi::CommCtxView          ctx,
    Comp const&               comp,
    AlltoallConfig const&     alltoall_config,
    MemoryConsumptionLogLevel memory_log_level
) {
    using T = typename std::remove_cvref_t<Container>::value_type;
    std::span<T const> elements_view(elements.data(), elements.size());
    kamping::measurements::timer().synchronize_and_start("partition-level-one");
    auto partitions = partition_level_one(elements_view, ctx, comp);
    log_memory(memory_log_level, "after partition level 1", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("exchange-level-one");
    auto recv_elements =
        exchange_level_one(std::forward<Container>(elements), std::move(partitions), ctx, alltoall_config);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "recv_elements level 1 {}", recv_elements.size());

    log_memory(memory_log_level, "after exchange level 1", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "exchange level one");

    bool const nontrivial_second_level = ctx.grid().intra_node_comm().size() > 1U;
    kamping::measurements::timer().synchronize_and_start("partition-level-two");
    if (nontrivial_second_level) {
        partitions = partition_level_two(std::span<T const>(recv_elements), ctx, comp);
    }
    log_memory(memory_log_level, "after partition level 2", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("exchange-level-two");
    if (nontrivial_second_level) {
        recv_elements = exchange_level_two(std::move(recv_elements), std::move(partitions), ctx, alltoall_config);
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

template <typename T, typename Comp>
auto sort(
    std::span<T const>        elements,
    mpi::CommCtxView          ctx,
    Comp&&                    comp,
    AlltoallConfig const&     alltoall_config,
    MemoryConsumptionLogLevel memory_log_level
) -> default_init_vector<T> {
    return sort_impl(elements, ctx, std::forward<Comp>(comp), alltoall_config, memory_log_level);
}

template <typename T, typename Comp>
auto sort(
    default_init_vector<T>&&  elements,
    mpi::CommCtxView          ctx,
    Comp&&                    comp,
    AlltoallConfig const&     alltoall_config,
    MemoryConsumptionLogLevel memory_log_level
) -> default_init_vector<T> {
    return sort_impl(std::move(elements), ctx, std::forward<Comp>(comp), alltoall_config, memory_log_level);
}
} // namespace kamsta::sorting::twolevel

//
