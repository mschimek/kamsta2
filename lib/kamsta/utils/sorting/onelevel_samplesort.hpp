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
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/utils.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta::sorting::onelevel {
/// The single exchange runs on the global communicator, so it takes the full context and can be
/// routed over the grid once `dispatch_alltoallv` honours `AlltoallMode::grid`.
template <typename T>
auto exchange(
    default_init_vector<T>&&   elements,
    default_init_vector<int>&& destinations,
    mpi::CommCtxView           ctx,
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

    kamping::measurements::timer().start("pack_by_rank");
    auto packed = mlx::pack_by_rank(
        par_exec(num_threads),
        elements.size(),
        generate,
        destination,
        ctx.comm(),
        mlx::recompute_destinations,
        default_init_allocator<T>{}
    );
    kamping::measurements::timer().stop_and_append();
    dump(std::move(elements));
    dump(std::move(destinations));
    kamping::measurements::timer().synchronize_and_start("alltoall");
    AlltoallConfig const flat_config{
        .algorithm = alltoall_config.algorithm,
        .mode      = alltoall_config.mode == AlltoallMode::grid ? AlltoallMode::direct : alltoall_config.mode
    };
    auto recv_data = dispatch_alltoallv(flat_config, ctx, packed.data, packed.counts, packed.displs);
    kamping::measurements::timer().stop_and_append();
    return recv_data;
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
    kamping::measurements::timer().synchronize_and_start("partition");
    auto partitions = sorting::partition(elements_view, ctx.comm(), 1U, comp);
    log_memory(memory_log_level, "after partition level 1", get_max_memory_mb());
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().synchronize_and_start("exchange");
    auto recv_elements =
        exchange(std::forward<Container>(elements), std::move(partitions), ctx, ctx.num_threads(), alltoall_config);

    log_memory(memory_log_level, "after exchange", get_max_memory_mb());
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
} // namespace kamsta::sorting::onelevel
