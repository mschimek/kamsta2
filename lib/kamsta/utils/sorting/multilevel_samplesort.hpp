#pragma once

#include <algorithm>
#include <random>
#include <span>
#include <string>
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

namespace kamsta::sorting::multilevel {
/// @brief Exchanges the elements along one dimension of the grid, \p level_ctx being a view of that
/// dimension's subcommunicator and \p destinations holding a rank in it for every element.
///
/// The grid is complete -> each rank has a direct partner.
template <typename T, typename ReleaseCb>
auto exchange_level_impl(
    std::span<T const>         elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           level_ctx,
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
    AlltoallConfig const flat_config{
        .algorithm = alltoall_config.algorithm,
        .mode      = alltoall_config.mode == AlltoallMode::grid ? AlltoallMode::direct : alltoall_config.mode
    };

    kamping::measurements::timer().synchronize_and_start("prepare-send");
    auto [sbuf, scounts, sdispls] =
        mpi::prepare_send_buf(elements.size(), generate, destination, level_ctx.num_threads(), level_ctx.comm());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("dump");
    dump(std::move(destinations));
    release_cb();
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("do-alltoallv");
    auto res = dispatch_alltoallv(flat_config, level_ctx, sbuf, scounts, sdispls);
    kamping::measurements::timer().stop_and_append();
    return res;
}

template <typename T>
auto exchange_level(
    std::span<T const>         elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           level_ctx,
    AlltoallConfig const&      alltoall_config
) -> default_init_vector<T> {
    auto no_op = []() {
    };
    return exchange_level_impl(elements, std::move(destinations), level_ctx, alltoall_config, no_op);
}

template <typename T>
auto exchange_level(
    default_init_vector<T>&&   elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           level_ctx,
    AlltoallConfig const&      alltoall_config
) -> default_init_vector<T> {
    auto release_elements = [&]() {
        elements.clear();
        dump(std::move(elements));
    };
    return exchange_level_impl(
        std::span<T const>(elements),
        std::move(destinations),
        level_ctx,
        alltoall_config,
        release_elements
    );
}

/// @brief Splits the block of ranks that still share this rank's key range into the `dim_size(level)`
/// blocks of the next level, yielding each element's rank within the level's subcommunicator.
template <typename T, typename Comp>
auto partition_level(std::span<T const> elements, mpi::CommCtxView ctx, std::size_t level, Comp&& comp)
    -> default_init_vector<int> {
    auto const& grid       = ctx.grid().grid();
    auto const& group_comm = level == 0 ? ctx.comm() : ctx.grid().group_comm(level);
    return sorting::partition(elements, group_comm, grid.stride(level), std::forward<Comp>(comp));
}

template <typename Container, typename Comp>
auto sort_impl(
    Container&&               elements,
    mpi::CommCtxView          ctx,
    Comp const&               comp,
    AlltoallConfig const&     alltoall_config,
    MemoryConsumptionLogLevel memory_log_level
) {
    using T          = typename std::remove_cvref_t<Container>::value_type;
    auto const& grid = ctx.grid().grid();

    // The first level that runs consumes the caller's container, every later one the buffer its
    // predecessor produced.
    default_init_vector<T> recv_elements;
    bool                   consumed_input = false;
    for (std::size_t level = 0; level < grid.num_dims(); ++level) {
        // A dimension of size one leaves every element where it is, and `partition` returns no
        // splitters for it.
        if (grid.dim_size(level) <= 1U) {
            continue;
        }
        auto const suffix    = std::to_string(level);
        auto const level_ctx = ctx.with_comm(mpi::as_kamping_comm(grid.subcomm(level), ctx.num_threads()));
        auto const to_sort =
            consumed_input ? std::span<T const>(recv_elements) : std::span<T const>(elements.data(), elements.size());

        kamping::measurements::timer().synchronize_and_start("partition-level-" + suffix);
        auto partitions = partition_level(to_sort, ctx, level, comp);
        log_memory(memory_log_level, "after partition level " + suffix, get_max_memory_mb());
        kamping::measurements::timer().stop_and_append();

        kamping::measurements::timer().synchronize_and_start("exchange-level-" + suffix);
        recv_elements =
            consumed_input
                ? exchange_level(std::move(recv_elements), std::move(partitions), level_ctx, alltoall_config)
                : exchange_level(std::forward<Container>(elements), std::move(partitions), level_ctx, alltoall_config);
        consumed_input = true;
        log_memory(memory_log_level, "after exchange level " + suffix, get_max_memory_mb());
        kamping::measurements::timer().stop_and_append();
        SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "recv_elements level {} {}", level, recv_elements.size());
    }
    // Every dimension is trivial, i.e. the grid holds a single rank: nothing to exchange.
    if (!consumed_input) {
        recv_elements.resize(elements.size());
        parallel_for(std::size_t{0}, recv_elements.size(), [&](std::size_t i) { recv_elements[i] = elements[i]; });
    }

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
} // namespace kamsta::sorting::multilevel

//
