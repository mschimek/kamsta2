#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <ranges>
#include <span>
#include <utility>

#include <dstl/grid_alltoallv.hpp>
#include <dstl/tags.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/timer.hpp>
#include <kamping/mpi_datatype.hpp>
#include <kamping/named_parameters.hpp>
#include <kamping/v2/views.hpp>
#include <kassert/kassert.hpp>
#include <mlx/collectives/pairwise_alltoallv.hpp>
#include <mpi.h>
#include <spdlog/spdlog.h>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

namespace kamsta {

enum class AlltoallAlgorithm : std::uint8_t { builtin, pairwise };
enum class AlltoallMode : std::uint8_t { direct, grid };
struct AlltoallConfig {
    AlltoallAlgorithm algorithm      = AlltoallAlgorithm::builtin;
    AlltoallMode      mode           = AlltoallMode::direct;
    std::size_t       grid_threshold = 0U;
};

/// @brief Received elements together with the per-source layout they arrived in.
template <typename T>
struct AlltoallvResult {
    default_init_vector<T>   data;
    default_init_vector<int> recv_counts;
    default_init_vector<int> recv_displs;
};

namespace internal {

/// The per-source recv counts of a flat exchange.
inline auto exchange_send_counts(std::span<int const> send_counts, mpi::MultithreadComm const& comm)
    -> default_init_vector<int> {
    KASSERT(send_counts.size() >= comm.size(), "Send counts buffer is not large enough.", kamping::assert::light);
    default_init_vector<int> recv_counts(comm.size());
    comm.mpi_error_hook(
        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm.mpi_communicator()),
        "MPI_Alltoall"
    );
    return recv_counts;
}

inline auto exclusive_scan(std::span<int const> counts) -> default_init_vector<int> {
    default_init_vector<int> displs(counts.size());
    std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
    return displs;
}

/// Recv counts, displacements and a correctly sized recv buffer for a flat exchange.
template <typename T>
auto make_result(std::span<int const> send_counts, mpi::MultithreadComm const& comm) -> AlltoallvResult<T> {
    AlltoallvResult<T> result;
    kamping::measurements::timer().synchronize_and_start("exchange_recv_counts");
    result.recv_counts = exchange_send_counts(send_counts, comm);
    kamping::measurements::timer().stop_and_append();
    result.recv_displs = exclusive_scan(result.recv_counts);
    result.data.resize(
        static_cast<std::size_t>(result.recv_displs.back()) + static_cast<std::size_t>(result.recv_counts.back())
    );
    return result;
}

/// The bytes exchanged by all PEs together, divided by p^2, i.e. the average point-to-point message.
template <typename T>
auto bytes_per_message(std::span<int const> send_counts, mpi::MultithreadComm const& comm) -> std::size_t {
    KASSERT(send_counts.size() >= comm.size(), "Send counts buffer is not large enough.", kamping::assert::light);
    auto const local_elements = std::accumulate(
        send_counts.begin(),
        send_counts.begin() + static_cast<std::ptrdiff_t>(comm.size()),
        std::size_t{0},
        [](std::size_t sum, int count) { return sum + static_cast<std::size_t>(count); }
    );
    std::size_t const local_bytes = local_elements * sizeof(T);
    auto const        total_bytes = comm.allreduce_single(kamping::send_buf(local_bytes), kamping::op(std::plus<>{}));
    return total_bytes / (comm.size() * comm.size());
}

/// Whether the exchange is routed over the grid: grid mode and a message size at or below the
/// threshold. A threshold of zero disables the check, i.e. grid mode always routes over the grid.
template <typename T>
auto route_over_grid(AlltoallConfig const& config, mpi::CommCtxView ctx, std::span<int const> send_counts) -> bool {
    if (config.mode != AlltoallMode::grid) {
        return false;
    }
    KASSERT(ctx.has_grid(), "AlltoallMode::grid requires a process grid.", kamping::assert::light);
    if (config.grid_threshold == 0U) {
        return true;
    }
    return bytes_per_message<T>(send_counts, ctx.comm()) <= config.grid_threshold;
}

/// The send side of a grid exchange: the flat per-destination counts fully determine the routing.
template <std::ranges::contiguous_range SendBuf>
auto grid_send_view(
    SendBuf const& send_buf, std::span<int const> send_counts, std::span<int const> send_displs, MPI_Datatype dt
) {
    namespace v2views = kamping::v2::views;
    using T           = std::ranges::range_value_t<SendBuf>;
    return std::span<T const>{std::ranges::data(send_buf), std::ranges::size(send_buf)} | v2views::with_type(dt)
           | v2views::with_counts(send_counts) | v2views::with_displs(send_displs);
}

/// Routes the exchange over the grid. The recv buffer sizes itself, so unlike the flat path no
/// exchange of the send counts is needed.
///
/// \tparam Layout `dstl::layout::ordered_by_source` reproduces the layout of a flat alltoallv and fills
/// in the returned counts and displacements; `dstl::layout::unordered` only guarantees the correct
/// multiset — that is where the grid's speedup lives — and leaves them empty.
template <typename Layout, std::ranges::contiguous_range SendBuf>
auto grid_exchange(
    mpi::CommCtxView ctx, SendBuf const& send_buf, std::span<int const> send_counts, std::span<int const> send_displs
) -> AlltoallvResult<std::ranges::range_value_t<SendBuf>> {
    namespace v2views = kamping::v2::views;
    using T           = std::ranges::range_value_t<SendBuf>;

    MPI_Datatype const dt = kamping::mpi_datatype<T>();
    AlltoallvResult<T> result;
    auto               send_view = grid_send_view(send_buf, send_counts, send_displs, dt);

    if constexpr (std::is_same_v<Layout, dstl::layout::ordered_by_source>) {
        // Ordered output is a genuine alltoallv, so it needs a *variadic* recv buffer to carry the
        // per-source counts; `auto_recv_v` both sizes the buffer and fills them in.
        auto exchanged = dstl::grid_alltoallv(
            send_view,
            result.data | v2views::with_type(dt) | v2views::auto_recv_v,
            ctx.grid().grid(),
            Layout{}
        );
        auto const& counts = ::mpi::experimental::counts(exchanged.recv);
        auto const& displs = ::mpi::experimental::displs(exchanged.recv);
        result.recv_counts.assign(std::ranges::begin(counts), std::ranges::end(counts));
        result.recv_displs.assign(std::ranges::begin(displs), std::ranges::end(displs));
    } else {
        // Unordered has no per-source layout, so a plain resizable recv buffer is both sufficient and
        // required — `auto_recv_v` is rejected by dstl on this path.
        dstl::grid_alltoallv(
            send_view,
            result.data | v2views::with_type(dt) | v2views::resize,
            ctx.grid().grid(),
            Layout{}
        );
    }
    return result;
}

/// Performs a flat (single-step) exchange into the already sized \p result.
template <std::ranges::contiguous_range SendBuf>
void flat_exchange(
    AlltoallConfig const&                                 config,
    mpi::CommCtxView                                      ctx,
    SendBuf const&                                        send_buf,
    std::span<int const>                                  send_counts,
    std::span<int const>                                  send_displs,
    AlltoallvResult<std::ranges::range_value_t<SendBuf>>& result
) {
    using T                 = std::ranges::range_value_t<SendBuf>;
    auto const&        comm = ctx.comm();
    MPI_Datatype const dt   = kamping::mpi_datatype<T>();

    switch (config.algorithm) {
        case AlltoallAlgorithm::builtin: {
            comm.mpi_error_hook(
                MPI_Alltoallv(
                    std::ranges::data(send_buf),
                    send_counts.data(),
                    send_displs.data(),
                    dt,
                    result.data.data(),
                    result.recv_counts.data(),
                    result.recv_displs.data(),
                    dt,
                    comm.mpi_communicator()
                ),
                "MPI_Alltoallv"
            );
            return;
        }
        case AlltoallAlgorithm::pairwise: {
            comm.mpi_error_hook(
                mlx::pairwise_alltoallv(
                    std::ranges::data(send_buf),
                    send_counts.data(),
                    send_displs.data(),
                    dt,
                    result.data.data(),
                    result.recv_counts.data(),
                    result.recv_displs.data(),
                    dt,
                    comm.mpi_communicator()
                ),
                "mlx::pairwise_alltoallv"
            );
            return;
        }
    }
    std::unreachable();
}

} // namespace internal

/// @brief Performs an alltoallv exchange using the algorithm selected by \p config, returning the
/// received elements along with their per-source counts and displacements.
///
/// The recv counts are obtained via an alltoall of \p send_counts and the displacements as exclusive
/// prefix sums, i.e. the result is packed in increasing source-rank order. Grid routing therefore uses
/// `ordered_by_source`, which costs an extra source label per element and a final local sort — use
/// \ref dispatch_alltoallv unless the layout is actually needed.
template <std::ranges::contiguous_range SendBuf>
auto dispatch_alltoallv_with_layout(
    AlltoallConfig const& config,
    mpi::CommCtxView      ctx,
    SendBuf const&        send_buf,
    std::span<int const>  send_counts,
    std::span<int const>  send_displs
) -> AlltoallvResult<std::ranges::range_value_t<SendBuf>> {
    using T = std::ranges::range_value_t<SendBuf>;
    KASSERT(send_displs.size() >= ctx.comm().size(), "Send displs buffer is not large enough.", kamping::assert::light);
    auto logger = spdlog::get("root");
    if (internal::route_over_grid<T>(config, ctx, send_counts)) {
        if (logger) {
            SPDLOG_LOGGER_INFO(logger, "grid exchange with info");
        }
        return internal::grid_exchange<dstl::layout::ordered_by_source>(ctx, send_buf, send_counts, send_displs);
    }
    auto result = internal::make_result<T>(send_counts, ctx.comm());
    if (logger) {
        SPDLOG_LOGGER_INFO(logger, "flat exchange with info");
    }
    internal::flat_exchange(config, ctx, send_buf, send_counts, send_displs, result);
    return result;
}

/// @brief \ref dispatch_alltoallv_with_layout for callers that only need the received elements.
///
/// Because the recv layout is not observed, grid routing may deliver the elements grouped by routing
/// path (`dstl::layout::unordered`) rather than by source rank.
template <std::ranges::contiguous_range SendBuf>
auto dispatch_alltoallv(
    AlltoallConfig const& config,
    mpi::CommCtxView      ctx,
    SendBuf const&        send_buf,
    std::span<int const>  send_counts,
    std::span<int const>  send_displs
) -> default_init_vector<std::ranges::range_value_t<SendBuf>> {
    using T = std::ranges::range_value_t<SendBuf>;
    KASSERT(send_displs.size() >= ctx.comm().size(), "Send displs buffer is not large enough.", kamping::assert::light);
    auto logger = spdlog::get("root");
    if (internal::route_over_grid<T>(config, ctx, send_counts)) {
        if (logger) {
            SPDLOG_LOGGER_INFO(logger, "grid exchange");
        }
        return std::move(
            internal::grid_exchange<dstl::layout::unordered>(ctx, send_buf, send_counts, send_displs).data
        );
    }
    if (logger) {
        SPDLOG_LOGGER_INFO(logger, "flat exchange");
    }
    auto result = internal::make_result<T>(send_counts, ctx.comm());
    internal::flat_exchange(config, ctx, send_buf, send_counts, send_displs, result);
    return std::move(result.data);
}

} // namespace kamsta
