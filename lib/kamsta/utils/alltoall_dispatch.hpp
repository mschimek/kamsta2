#pragma once

#include <cstdint>
#include <numeric>
#include <ranges>
#include <span>
#include <utility>

#include <kamping/mpi_datatype.hpp>
#include <kassert/kassert.hpp>
#include <mlx/collectives/pairwise_alltoallv.hpp>
#include <mpi.h>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

namespace kamsta {

enum class AlltoallAlgorithm : std::uint8_t { builtin, pairwise };
enum class AlltoallMode : std::uint8_t { direct, grid };
struct AlltoallConfig {
    AlltoallAlgorithm algorithm = AlltoallAlgorithm::builtin;
    AlltoallMode      mode      = AlltoallMode::direct;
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

} // namespace internal

/// @brief Performs an alltoallv exchange using the algorithm selected by \p config, returning the
/// received elements along with their per-source counts and displacements.
///
/// The recv counts are obtained via an alltoall of \p send_counts and the displacements as exclusive
/// prefix sums, i.e. the result is packed in increasing source-rank order.
///
/// TODO: `AlltoallConfig::mode` is not interpreted yet; routing over `ctx.grid()` comes next.
template <std::ranges::contiguous_range SendBuf>
auto dispatch_alltoallv_with_layout(
    AlltoallConfig const& config,
    mpi::CommCtxView      ctx,
    SendBuf const&        send_buf,
    std::span<int const>  send_counts,
    std::span<int const>  send_displs
) -> AlltoallvResult<std::ranges::range_value_t<SendBuf>> {
    using T          = std::ranges::range_value_t<SendBuf>;
    auto const& comm = ctx.comm();
    KASSERT(send_displs.size() >= comm.size(), "Send displs buffer is not large enough.", kamping::assert::light);

    AlltoallvResult<T> result;
    result.recv_counts = internal::exchange_send_counts(send_counts, comm);
    result.recv_displs = internal::exclusive_scan(result.recv_counts);
    result.data.resize(
        static_cast<std::size_t>(result.recv_displs.back()) + static_cast<std::size_t>(result.recv_counts.back())
    );

    MPI_Datatype const dt = kamping::mpi_datatype<T>();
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
            return result;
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
            return result;
        }
    }
    std::unreachable();
}

/// @brief \ref dispatch_alltoallv_with_layout for callers that only need the received elements.
template <std::ranges::contiguous_range SendBuf>
auto dispatch_alltoallv(
    AlltoallConfig const& config,
    mpi::CommCtxView      ctx,
    SendBuf const&        send_buf,
    std::span<int const>  send_counts,
    std::span<int const>  send_displs
) -> default_init_vector<std::ranges::range_value_t<SendBuf>> {
    return dispatch_alltoallv_with_layout(config, ctx, send_buf, send_counts, send_displs).data;
}

} // namespace kamsta
