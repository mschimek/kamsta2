#pragma once

#include <cstddef>

#include <kamping/collectives/alltoall.hpp>

#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/mpi_utils.hpp"
namespace kamsta::mpi {

template <typename Reply, typename Requests, typename GetTargetRankFn, typename MakeReplyFn, typename Communicator>
auto request_reply(
    Requests&              requests,
    GetTargetRankFn const& get_target_rank,
    MakeReplyFn const&     make_reply,
    std::size_t            num_threads,
    Communicator const&    comm,
    AlltoallConfig const&  alltoall_config
) {
    namespace kmp = kamping::params;
    auto generate = [&](std::size_t idx) {
        return requests[idx];
    };
    auto destination = [&](std::size_t idx) {
        return get_target_rank(requests[idx]);
    };
    auto [send_buf, send_counts, send_displs] =
        kamsta::mpi::prepare_send_buf(requests.size(), generate, destination, num_threads, comm);
    auto [recv_requests, recv_counts, recv_displs] = dispatch_alltoallv(
        alltoall_config,
        comm,
        kmp::send_buf(send_buf),
        kmp::send_counts(send_counts),
        kmp::send_displs(send_displs),
        kmp::recv_counts_out(),
        kmp::recv_displs_out()
    );

    default_init_vector<Reply> replies(recv_requests.size());
    parallel_for(0, replies.size(), [&](std::size_t idx) { replies[idx] = make_reply(recv_requests[idx]); });
    auto recv_replies = dispatch_alltoallv(
        alltoall_config,
        comm,
        kmp::send_buf(replies),
        kmp::send_counts(recv_counts),
        kmp::send_displs(recv_displs)
    );

    // send_displs (for requests) have to be same as recv_displs for replies
    return std::make_pair(std::move(recv_replies), std::move(send_displs));
}

} // namespace kamsta::mpi
