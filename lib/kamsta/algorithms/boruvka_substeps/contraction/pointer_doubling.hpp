#pragma once

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <span>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/measurements.hpp"

namespace kamsta {

namespace contraction::utils {
/// @brief Encapsulates a reply to a pointer doubling request asking for a vertex predecessor's predecessor.
struct Reply {
    VId  local_v;
    VId  pred_predecessor;
    PEID rank_pred_predecessor;

    friend std::ostream& operator<<(std::ostream& out, Reply const& reply) {
        return out << "(" << reply.local_v << ", " << reply.pred_predecessor << ", " << reply.rank_pred_predecessor
                   << ")";
    }
};

/// @brief Encapsulates a request asking for a vertex (local_v) predecessor's predecessor.
struct Request {
    VId  local_v;
    VId  predecessor;
    PEID rank_v;

    friend std::ostream& operator<<(std::ostream& out, Request const& request) {
        return out << "(" << request.local_v << ", " << request.predecessor << ", " << request.rank_v << ")";
    }
};
} // namespace contraction::utils

/// @brief Performs simple direct pointer doubling on non final representatives
template <typename Graph>
class PointerDoubling {
public:
    PointerDoubling(
        default_init_vector<std::size_t>&& unfinished_vertices,
        VertexRepresentatives&             vertex_representatives,
        Graph const&                       graph,
        mpi::CommCtxView                   ctx,
        std::size_t                        num_threads,
        AlltoallConfig const&              alltoall_config,
        bool                               local_preprocessing = false
    )
        : unfinished_vertices_{std::move(unfinished_vertices)},
          unfinished_vertices_swap_(unfinished_vertices_.size()),
          vertex_representatives_{vertex_representatives},
          graph_{graph},
          ctx_{ctx},
          num_threads_{num_threads},
          alltoall_config_{alltoall_config},
          local_preprocessing_{local_preprocessing} {}

    void execute() {
        if (local_preprocessing_) {
            // TODO implemet local preprocessing (should not have a large effect)
        }
        while (!has_finished()) {
            // TODO could also implement aggregation if multiple vertices have same predecessor
	    kamping::measurements::timer().synchronize_and_start("send_requests");
            auto recv_requests = send_requests();
	    kamping::measurements::timer().stop_and_append();
	    kamping::measurements::timer().synchronize_and_start("send_replies");
            auto recv_replies  = send_replies(recv_requests);
	    kamping::measurements::counter().add("recv_replies", static_cast<std::int64_t>(recv_replies.size()), measurements::min_max_sum_agg_ops());
	    kamping::measurements::timer().stop_and_append();
	    kamping::measurements::timer().synchronize_and_start("process_replies");
            process_replies(recv_replies);
	    kamping::measurements::timer().stop_and_append();
        }
    }

private:
    bool has_finished() {
        using namespace kamping;
        return ctx_.comm().allreduce_single(send_buf(unfinished_vertices_.size()), op(ops::plus<>{})) == 0u;
    }
    auto send_requests() {
        using namespace kamping;
        auto generate_request = [&](std::size_t i) {
            std::size_t                 unfinished_vertex = unfinished_vertices_[i];
            contraction::utils::Request req;
            req.local_v     = unfinished_vertex;
            req.predecessor = vertex_representatives_[unfinished_vertex].get_vertex_value();
            req.rank_v      = ctx_.comm().rank_signed();
            return req;
        };

        auto destination = [&](std::size_t i) {
            std::size_t unfinished_vertex = unfinished_vertices_[i];
            return vertex_representatives_[unfinished_vertex].rank;
        };

        auto [buffer, counts, displs] = mpi::
            prepare_send_buf(unfinished_vertices_.size(), generate_request, destination, num_threads_, ctx_.comm());
        // Requests carry `rank_v`, so replies are routed back explicitly and the recv order is irrelevant.
        return dispatch_alltoallv(
            alltoall_config_,
            ctx_.comm(),
            send_buf(buffer),
            send_counts(counts),
            send_displs(displs)
        );
    }

    auto send_replies(std::span<contraction::utils::Request const> recv_requests) {
        using namespace kamping;
        auto generate_reply = [&](std::size_t i) {
            auto const&               request = recv_requests[i];
            contraction::utils::Reply reply;
            std::size_t const         local_id_predecessor = graph_.get_local_id(request.predecessor);
            reply.local_v                                  = request.local_v;
            reply.pred_predecessor                         = vertex_representatives_[local_id_predecessor].v;
            reply.rank_pred_predecessor                    = vertex_representatives_[local_id_predecessor].rank;
            return reply;
        };

        auto destination = [&](std::size_t i) {
            return recv_requests[i].rank_v;
        };

        auto [buffer, counts, displs] =
            mpi::prepare_send_buf(recv_requests.size(), generate_reply, destination, num_threads_, ctx_.comm());
        return dispatch_alltoallv(
            alltoall_config_,
            ctx_.comm(),
            send_buf(buffer),
            send_counts(counts),
            send_displs(displs)
        );
    }

    void process_replies(std::span<contraction::utils::Reply const> recv_replies) {
        // update representatives with representative of representative
        parallel_for(0, recv_replies.size(), [&](std::size_t i) {
            auto const& reply = recv_replies[i];
            KASSERT(reply.local_v < vertex_representatives_.size());
            vertex_representatives_[reply.local_v].v    = reply.pred_predecessor;
            vertex_representatives_[reply.local_v].rank = reply.rank_pred_predecessor;
        });
        // remove vertices with final representatives
        KASSERT(unfinished_vertices_.size() <= unfinished_vertices_swap_.size());
        std::size_t const num_unfinished_vertices =
            parlay::filter_into_uninitialized(unfinished_vertices_, unfinished_vertices_swap_, [&](auto const& idx) {
                return !vertex_representatives_[idx].is_final_representative();
            });
        unfinished_vertices_swap_.resize(num_unfinished_vertices);
        std::swap(unfinished_vertices_swap_, unfinished_vertices_);
    }

private:
    default_init_vector<std::size_t> unfinished_vertices_;
    default_init_vector<std::size_t> unfinished_vertices_swap_;
    VertexRepresentatives&           vertex_representatives_;
    Graph const&                     graph_;
    mpi::CommCtxView                 ctx_;
    std::size_t                      num_threads_;
    AlltoallConfig                   alltoall_config_;
    bool const                       local_preprocessing_;
};
} // namespace kamsta

template <>
struct fmt::formatter<kamsta::contraction::utils::Request> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::contraction::utils::Reply> : fmt::ostream_formatter {};
