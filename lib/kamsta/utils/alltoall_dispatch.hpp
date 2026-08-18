#pragma once

#include <algorithm>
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
enum class AlltoallMode : std::uint8_t { direct, grid, two_phase };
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

/// The size of the \p k-th of \p num_pieces pieces a message of \p n elements is chopped into:
/// `n / num_pieces`, with the first `n % num_pieces` pieces one element larger.
inline auto piece_size(int n, std::size_t k, std::size_t num_pieces) -> int {
    auto const total = static_cast<std::size_t>(n);
    return static_cast<int>((total / num_pieces) + (k < (total % num_pieces) ? 1U : 0U));
}

/// Where the \p k-th piece begins inside a message of \p n elements, i.e. the prefix sum of \ref
/// piece_size.
inline auto piece_offset(int n, std::size_t k, std::size_t num_pieces) -> int {
    auto const total = static_cast<std::size_t>(n);
    return static_cast<int>((k * (total / num_pieces)) + std::min(k, total % num_pieces));
}

/// Exchanges one block of `p` ints per destination: `out[i * p + x]` is entry `x` of the block PE `i`
/// addressed to this PE.
inline auto exchange_int_blocks(std::span<int const> blocks, mpi::MultithreadComm const& comm)
    -> default_init_vector<int> {
    auto const p = comm.size();
    KASSERT(blocks.size() >= p * p, "Block buffer is not large enough.", kamping::assert::light);
    default_init_vector<int> out(p * p);
    comm.mpi_error_hook(
        MPI_Alltoall(
            blocks.data(),
            static_cast<int>(p),
            MPI_INT,
            out.data(),
            static_cast<int>(p),
            MPI_INT,
            comm.mpi_communicator()
        ),
        "MPI_Alltoall"
    );
    return out;
}

/// The \p p row sums of a `p x p` matrix stored row-major.
inline auto row_sums(std::span<int const> matrix, std::size_t p) -> default_init_vector<int> {
    KASSERT(matrix.size() >= p * p, "Matrix buffer is not large enough.", kamping::assert::light);
    default_init_vector<int> sums(p);
    for (std::size_t r = 0; r < p; ++r) {
        auto const row = matrix.subspan(r * p, p);
        sums[r]        = std::accumulate(row.begin(), row.end(), 0);
    }
    return sums;
}

/// @brief Two-phase alltoallv for nonuniform message sizes, after Sanders, Mehlhorn, Dietzfelbinger and
/// Dementiev, *Sequential and Parallel Algorithms and Data Structures*, §13.6.3.
///
/// Chops every message `m_ij` into `p` pieces and relays piece `k` through PE `k`. The largest message
/// either phase has to move is then `|m_i*k| = sum_j |m_ijk| <= (sum_j |m_ij|) / p + p`, i.e. it depends
/// only on the sending PE's *total* volume, never on how that volume is distributed over the
/// destinations. A single huge `m_ij` therefore no longer makes every other PE wait for it; the price is
/// two exchanges instead of one plus `p` piece sizes per destination.
///
/// Nothing here assumes a balanced h-relation. The book states the bound against a global `h` because it
/// assumes every PE sends and receives about the same amount; we do not, so both phases stay genuine
/// *alltoallv* exchanges with real per-destination counts, and every recv layout is exchanged rather than
/// inferred from the send side. Each PE's phase-1 volume is bounded by its own send volume, and its
/// phase-2 volume by what it was actually handed — the two may differ freely, and so may the totals
/// across PEs.
///
/// @param ordered Whether the result reproduces the flat `ordered_by_source` layout. That costs a second
/// block of piece sizes per destination and a local transpose of the received pieces.
template <std::ranges::contiguous_range SendBuf>
auto two_phase_exchange(
    AlltoallConfig const& config,
    mpi::CommCtxView      ctx,
    SendBuf const&        send_buf,
    std::span<int const>  send_counts,
    std::span<int const>  send_displs,
    bool                  ordered
) -> AlltoallvResult<std::ranges::range_value_t<SendBuf>> {
    using T           = std::ranges::range_value_t<SendBuf>;
    auto const& comm  = ctx.comm();
    auto const  p     = comm.size();
    auto const* input = std::ranges::data(send_buf);

    // Phase 1. `pieces[k * p + j] == |m_ijk|`: the block addressed to relay k, which is what lets it cut
    // the payload apart again.
    default_init_vector<int> pieces(p * p);
    for (std::size_t k = 0; k < p; ++k) {
        for (std::size_t j = 0; j < p; ++j) {
            pieces[(k * p) + j] = piece_size(send_counts[j], k, p);
        }
    }
    auto const send1_counts = row_sums(pieces, p);
    auto const send1_displs = exclusive_scan(send1_counts);

    default_init_vector<T> send1_buf(
        static_cast<std::size_t>(send1_displs.back()) + static_cast<std::size_t>(send1_counts.back())
    );
    {
        std::size_t out = 0;
        for (std::size_t k = 0; k < p; ++k) {
            for (std::size_t j = 0; j < p; ++j) {
                auto const count = pieces[(k * p) + j];
                auto const begin = send_displs[j] + piece_offset(send_counts[j], k, p);
                std::copy_n(input + begin, count, send1_buf.begin() + static_cast<std::ptrdiff_t>(out));
                out += static_cast<std::size_t>(count);
            }
        }
    }

    kamping::measurements::timer().synchronize_and_start("exchange_piece_sizes");
    // At the relay: `relay_pieces[i * p + j] == |m_ijk|` for this PE's k.
    auto const relay_pieces = exchange_int_blocks(pieces, comm);
    kamping::measurements::timer().stop_and_append();
    pieces = default_init_vector<int>{};

    AlltoallvResult<T> relayed;
    relayed.recv_counts = row_sums(relay_pieces, p);
    relayed.recv_displs = exclusive_scan(relayed.recv_counts);
    relayed.data.resize(
        static_cast<std::size_t>(relayed.recv_displs.back()) + static_cast<std::size_t>(relayed.recv_counts.back())
    );
    flat_exchange(config, ctx, send1_buf, send1_counts, send1_displs, relayed);
    send1_buf = default_init_vector<T>{};

    // Phase 2. The relay holds the pieces grouped by original source; regroup them by destination. The
    // pieces of one `m_ij` keep ascending relay order, so concatenating them at j restores the message.
    default_init_vector<int> send2_counts(p, 0);
    default_init_vector<int> piece_displs(p * p);
    for (std::size_t i = 0; i < p; ++i) {
        int offset = relayed.recv_displs[i];
        for (std::size_t j = 0; j < p; ++j) {
            auto const count           = relay_pieces[(i * p) + j];
            piece_displs[(i * p) + j]  = offset;
            offset                    += count;
            send2_counts[j]           += count;
        }
    }
    auto const send2_displs = exclusive_scan(send2_counts);

    default_init_vector<T> send2_buf(relayed.data.size());
    {
        std::size_t out = 0;
        for (std::size_t j = 0; j < p; ++j) {
            for (std::size_t i = 0; i < p; ++i) {
                auto const count = relay_pieces[(i * p) + j];
                std::copy_n(
                    relayed.data.begin() + piece_displs[(i * p) + j],
                    count,
                    send2_buf.begin() + static_cast<std::ptrdiff_t>(out)
                );
                out += static_cast<std::size_t>(count);
            }
        }
    }
    relayed = AlltoallvResult<T>{};

    // Only the ordered layout needs to know which source each piece came from.
    default_init_vector<int> source_pieces;
    if (ordered) {
        default_init_vector<int> pieces_by_dest(p * p);
        for (std::size_t i = 0; i < p; ++i) {
            for (std::size_t j = 0; j < p; ++j) {
                pieces_by_dest[(j * p) + i] = relay_pieces[(i * p) + j];
            }
        }
        kamping::measurements::timer().synchronize_and_start("exchange_piece_sizes");
        // At the destination: `source_pieces[k * p + i] == |m_ijk|` for this PE's j.
        source_pieces = exchange_int_blocks(pieces_by_dest, comm);
        kamping::measurements::timer().stop_and_append();
    }

    AlltoallvResult<T> delivered;
    if (ordered) {
        delivered.recv_counts = row_sums(source_pieces, p);
    } else {
        kamping::measurements::timer().synchronize_and_start("exchange_recv_counts");
        delivered.recv_counts = exchange_send_counts(send2_counts, comm);
        kamping::measurements::timer().stop_and_append();
    }
    delivered.recv_displs = exclusive_scan(delivered.recv_counts);
    delivered.data.resize(
        static_cast<std::size_t>(delivered.recv_displs.back()) + static_cast<std::size_t>(delivered.recv_counts.back())
    );
    flat_exchange(config, ctx, send2_buf, send2_counts, send2_displs, delivered);
    send2_buf = default_init_vector<T>{};

    if (!ordered) {
        // The counts are per *relay*, not per source, so they would misdescribe the layout — drop them,
        // as the unordered grid path does.
        delivered.recv_counts = default_init_vector<int>{};
        delivered.recv_displs = default_init_vector<int>{};
        return delivered;
    }

    // The pieces arrive grouped by relay, the flat layout groups them by source: transpose the `p x p`
    // block matrix. Within one source the relays stay in ascending order, which is the order the pieces
    // were cut in, so each `m_ij` comes out contiguous and unpermuted.
    AlltoallvResult<T> result;
    result.data.resize(delivered.data.size());
    result.recv_counts.resize(p, 0);
    default_init_vector<int> source_displs(p * p);
    for (std::size_t k = 0; k < p; ++k) {
        int offset = delivered.recv_displs[k];
        for (std::size_t i = 0; i < p; ++i) {
            auto const count            = source_pieces[(k * p) + i];
            source_displs[(k * p) + i]  = offset;
            offset                     += count;
            result.recv_counts[i]      += count;
        }
    }
    result.recv_displs = exclusive_scan(result.recv_counts);
    for (std::size_t i = 0; i < p; ++i) {
        auto out = static_cast<std::size_t>(result.recv_displs[i]);
        for (std::size_t k = 0; k < p; ++k) {
            auto const count = source_pieces[(k * p) + i];
            std::copy_n(
                delivered.data.begin() + source_displs[(k * p) + i],
                count,
                result.data.begin() + static_cast<std::ptrdiff_t>(out)
            );
            out += static_cast<std::size_t>(count);
        }
    }
    return result;
}

} // namespace internal

/// @brief Performs an alltoallv exchange using the algorithm selected by \p config, returning the
/// received elements along with their per-source counts and displacements.
///
/// The recv counts are obtained via an alltoall of \p send_counts and the displacements as exclusive
/// prefix sums, i.e. the result is packed in increasing source-rank order. Grid routing therefore uses
/// `ordered_by_source`, which costs an extra source label per element and a final local sort, and
/// two-phase routing pays a second metadata exchange plus a local transpose — use \ref
/// dispatch_alltoallv unless the layout is actually needed.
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
    if (config.mode == AlltoallMode::two_phase) {
        if (logger) {
            SPDLOG_LOGGER_INFO(logger, "two-phase exchange with info");
        }
        return internal::two_phase_exchange(config, ctx, send_buf, send_counts, send_displs, /*ordered=*/true);
    }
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
/// Because the recv layout is not observed, the routing modes may deliver the elements grouped by
/// routing path — by relay for two-phase, `dstl::layout::unordered` for the grid — rather than by source
/// rank, which is where their speedup lives.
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
    if (config.mode == AlltoallMode::two_phase) {
        if (logger) {
            SPDLOG_LOGGER_INFO(logger, "two-phase exchange");
        }
        return std::move(
            internal::two_phase_exchange(config, ctx, send_buf, send_counts, send_displs, /*ordered=*/false).data
        );
    }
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
