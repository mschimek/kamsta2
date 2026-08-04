#pragma once

#include <cstddef>

#include <kamping/collectives/alltoall.hpp>
#include <kamping/measurements/counter.hpp>

#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/measurements.hpp"

namespace kamsta::mpi {

/// @brief Sends each request to its target rank and returns the replies in the requests' order.
///
/// The reply exchange reuses the request exchange's recv counts/displs as its send counts/displs, so
/// both exchanges must deliver the flat, source-ordered layout of an `MPI_Alltoallv`.
template <typename Reply, typename Requests, typename GetTargetRankFn, typename MakeReplyFn>
auto request_reply(
    Requests&              requests,
    GetTargetRankFn const& get_target_rank,
    MakeReplyFn const&     make_reply,
    std::size_t            num_threads,
    CommCtxView            ctx,
    AlltoallConfig const&  alltoall_config
) {
    auto generate = [&](std::size_t idx) {
        return requests[idx];
    };
    auto destination = [&](std::size_t idx) {
        return get_target_rank(requests[idx]);
    };

    kamping::measurements::timer().start("prepare-send-buf");
    auto [send_buf, send_counts, send_displs] =
        kamsta::mpi::prepare_send_buf(requests.size(), generate, destination, num_threads, ctx.comm());
    kamping::measurements::timer().stop_and_append();

    kamping::measurements::timer().synchronize_and_start("exchange-requests");
    auto [recv_requests, recv_counts, recv_displs] =
        dispatch_alltoallv_with_layout(alltoall_config, ctx, send_buf, send_counts, send_displs);
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::counter().append(
        "parent-array-pointer-jumping-actual-recv-requests",
        static_cast<std::int64_t>(recv_requests.size()),
        kamsta::measurements::min_max_sum_agg_ops()
    );

    kamping::measurements::timer().start("make-replies");
    default_init_vector<Reply> replies(recv_requests.size());
    parallel_for(0, replies.size(), [&](std::size_t idx) { replies[idx] = make_reply(recv_requests[idx]); });
    kamping::measurements::timer().stop_and_append();
    // The caller indexes the replies positionally via the request `send_displs`, so this exchange must
    // deliver the flat, source-ordered layout too — an unordered exchange would scramble them.
    kamping::measurements::timer().synchronize_and_start("exchange-replies");
    auto recv_replies = dispatch_alltoallv_with_layout(alltoall_config, ctx, replies, recv_counts, recv_displs).data;
    kamping::measurements::timer().stop_and_append();

    // send_displs (for requests) have to be same as recv_displs for replies
    return std::make_pair(std::move(recv_replies), std::move(send_displs));
}

} // namespace kamsta::mpi
