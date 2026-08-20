#pragma once

#include <span>

#include <ips4o/ips4o.hpp>
#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/datastructures/growt.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/parlay/warnings_guard/hash_table.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi/request_reply_patterns.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {

template <typename Graph>
class ExchangeVertexNames : public ConstructOnly {
  using EdgeType = typename Graph::EdgeType;
  struct Message {
    Message() noexcept = default;
    Message(VId name_param, VId new_name_param) noexcept
        : name{name_param}, new_name{new_name_param} {};
    VId name;
    VId new_name;
  };

public:
  ExchangeVertexNames(Graph &graph, mpi::CommCtxView ctx,
                      AlltoallConfig const &alltoall_config)
      : graph_{graph}, ctx_{ctx}, alltoall_config_{alltoall_config} {}

  auto execute(VertexRepresentatives const &vertex_representatives) && {
    auto get_vertex_representative = [&](std::size_t local_id) {
      return vertex_representatives[local_id].get_vertex_value();
    };
    return execute_impl(get_vertex_representative);
  }

  auto execute(std::span<VId const> vertex_representatives) && {
    auto get_vertex_representative = [&](std::size_t local_id) {
      KASSERT(local_id < vertex_representatives.size());
      return vertex_representatives[local_id];
    };
    return execute_impl(get_vertex_representative);
  }

  auto execute(std::span<std::atomic<VId> const> vertex_representatives) && {
    auto get_vertex_representative = [&](std::size_t local_id) {
      KASSERT(local_id < vertex_representatives.size());
      return vertex_representatives[local_id].load(std::memory_order_relaxed);
    };
    return execute_impl(get_vertex_representative);
  }

private:
  template <typename Op> auto execute_impl(Op &&get_vertex_representative) {
    using namespace kamping;
    default_init_vector<PEID> destination_ranks(graph_.edges().size());
    kamping::measurements::timer().start("local_sort_edges");
    auto const comp = SrcDstIdOrder<EdgeType>{};
    if (!parlay::is_sorted(graph_.edges(), comp)) {
      ips4o::parallel::sort(graph_.edges().begin(), graph_.edges().end(), comp);
    }
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().start("sort_edges_for_deduplication");
    parallel_for(0, ctx_.num_threads(), [&](std::size_t thread_index) {
      auto const [edges_chunk, ranks_chunk] =
          create_task(thread_index, destination_ranks);
      compute_destination_ranks(edges_chunk, ranks_chunk);
    });
    kamping::measurements::timer().stop_and_append();

    auto generate_msg = [&](std::size_t i) {
      VId const src = graph_.edges()[i].get_src();
      VId const local_id = graph_.get_local_id(src);
      auto const &representative = get_vertex_representative(local_id);
      return Message{src, representative};
    };
    auto destination = [&](std::size_t i) { return destination_ranks[i]; };
    auto [buffer, counts, displs] =
        mpi::prepare_send_buf(graph_.edges().size(), generate_msg, destination,
                              ctx_.num_threads(), ctx_.comm());

    kamping::measurements::timer().synchronize_and_start("do_exchange");
    // The received names go straight into a hash map, so the recv order is irrelevant.
    auto recv_buf =
        dispatch_alltoallv(alltoall_config_, ctx_, buffer, counts, displs);
    kamping::measurements::timer().stop_and_append();

    kamping::measurements::timer().start("write_to_map");
    std::size_t const map_size =
        static_cast<std::size_t>(static_cast<double>(recv_buf.size()) * 1.1);
    growt::GlobalVIdMap<VId> map{map_size};
    parallel_for(0, recv_buf.size(), [&](std::size_t i) {
      auto const &elem = recv_buf[i];
      static_assert(sizeof(VId) >= 8);
      map.insert(elem.name + 1, elem.new_name);
    });
    kamping::measurements::timer().stop_and_append();
    return map;
  }
  std::pair<std::span<EdgeType const>, std::span<PEID>>
  create_task(std::size_t task_index,
              default_init_vector<PEID> &destination_ranks) {
    std::size_t const size = graph_.edges().size();
    std::size_t const chunk_size = size / ctx_.num_threads();
    std::size_t const remainder = size % ctx_.num_threads();
    bool const is_last_task = ctx_.num_threads() == (1 + task_index);
    std::size_t const actual_chunk_size =
        chunk_size + (is_last_task ? remainder : 0ull);
    std::int64_t const begin_offset =
        static_cast<std::int64_t>(task_index * chunk_size);
    SPDLOG_DEBUG(
        "size: {}, chunk_size {}, remainder {}, is_last_task {}, threads: {}",
        size, chunk_size, remainder, is_last_task, ctx_.num_threads());
    auto edge_chunk =
        std::span(graph_.edges().begin() + begin_offset, actual_chunk_size);
    auto destination_rank_chunk =
        std::span(destination_ranks.begin() + begin_offset, actual_chunk_size);

    return std::make_pair(edge_chunk, destination_rank_chunk);
  }

  /// dst_pe[i] contains the destination pe for the information about the new
  /// src representative for the i-th edge or -1 if it is a duplicate or dst
  /// belongs to the same rank.
  /// TODO check this note, not sure that it really holds, is a problem
  /// Note that it is possible that the back edge to an input edge e does not
  /// exists if the input edge e = (u,v) is not the lightest edge among all
  /// edges from u to v and the filtering process has not discarded e (as the
  /// other (u,v) are located on another PE)
  void compute_destination_ranks(std::span<EdgeType const> chunk,
                                 std::span<PEID> destination_rank) {
    KASSERT(chunk.size() == destination_rank.size());
    KASSERT(std::is_sorted(chunk.begin(), chunk.end(),
                           kamsta::SrcDstOrder<EdgeType>{}));

    if (chunk.empty()) {
      return;
    }
    VId prev_vertex = chunk.begin()->get_src();
    const PEID sentinel = -1;
    PEID prev_rank = sentinel;

    for (std::size_t i = 0; i < chunk.size(); ++i) {
      auto const &cur_edge = chunk[i];
      if (prev_vertex != cur_edge.get_src()) {
        prev_rank = sentinel; // reset pe
      }
      Edge const back_edge = flip_edge(get_unweighted_edge(cur_edge));
      const PEID rank = graph_.vertex_locator().get_min_pe(back_edge);
      bool const is_duplicate_or_local_edge =
          prev_rank == rank || rank == ctx_.comm().rank_signed();
      if (is_duplicate_or_local_edge)
        destination_rank[i] = sentinel;
      else
        destination_rank[i] = rank;
      prev_rank = rank;
      prev_vertex = cur_edge.get_src();
    }
  }

private:
  Graph &graph_;
  mpi::CommCtxView ctx_;
  AlltoallConfig alltoall_config_;
};

/// @brief Pull counterpart of \ref ExchangeVertexNames returning the same lookup map.
///
/// Instead of pushing the new name of each local src vertex to the ranks holding the corresponding
/// back edges, each rank requests the new names of the dst vertices it does not own itself from
/// their owners. Every request is answered, so the map holds an entry for each such dst even where
/// the back edge does not exist.
template <typename Graph>
class ExchangeVertexNamesPull : public ConstructOnly {
    struct Reply {
        VId name;
        VId new_name;
    };

public:
    ExchangeVertexNamesPull(Graph& graph, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config)
        : graph_{graph},
          ctx_{ctx},
          alltoall_config_{alltoall_config} {}

    auto execute(VertexRepresentatives const& vertex_representatives) && {
        auto get_vertex_representative = [&](std::size_t local_id) {
            return vertex_representatives[local_id].get_vertex_value();
        };
        return execute_impl(get_vertex_representative);
    }

    auto execute(std::span<VId const> vertex_representatives) && {
        auto get_vertex_representative = [&](std::size_t local_id) {
            KASSERT(local_id < vertex_representatives.size());
            return vertex_representatives[local_id];
        };
        return execute_impl(get_vertex_representative);
    }

    auto execute(std::span<std::atomic<VId> const> vertex_representatives) && {
        auto get_vertex_representative = [&](std::size_t local_id) {
            KASSERT(local_id < vertex_representatives.size());
            return vertex_representatives[local_id].load(std::memory_order_relaxed);
        };
        return execute_impl(get_vertex_representative);
    }

private:
    template <typename Op>
    auto execute_impl(Op&& get_vertex_representative) {
        kamping::measurements::timer().start("make_aggregated_requests");
        auto request_table = make_aggregated_requests();
        auto requests      = request_table.entries();
        kamping::measurements::timer().stop_and_append();

        auto get_target_rank = [&](VId const& vertex) { return graph_.vertex_locator().get_min_pe(vertex); };
        auto make_reply      = [&](VId const& vertex) {
            KASSERT(graph_.is_local(vertex), "requested vertex " << vertex << " is not local");
            return Reply{vertex, get_vertex_representative(graph_.get_local_id(vertex))};
        };
        auto [replies, _] = mpi::request_reply<Reply>(
            requests,
            get_target_rank,
            make_reply,
            ctx_.num_threads(),
            ctx_,
            alltoall_config_
        );

        kamping::measurements::timer().start("write_to_map");
        std::size_t const        map_size = static_cast<std::size_t>(static_cast<double>(replies.size()) * 1.1);
        growt::GlobalVIdMap<VId> map{map_size};
        parallel_for(0, replies.size(), [&](std::size_t i) {
            auto const& reply = replies[i];
            static_assert(sizeof(VId) >= 8);
            map.insert(reply.name + 1, reply.new_name);
        });
        kamping::measurements::timer().stop_and_append();
        return map;
    }

    /// @brief The distinct dst vertices of the local edges whose new names this rank does not know
    /// itself, i.e. those outside its vertex range.
    auto make_aggregated_requests() {
        auto const&                                  edges = graph_.edges();
        parlay::hashtable<parlay::hash_numeric<VId>> request_buffer(edges.size(), parlay::hash_numeric<VId>{});
        auto const                                   range = graph_.get_range();
        parallel_for(0, edges.size(), [&](std::size_t i) {
            VId const dst = edges[i].get_dst();
            if (!range.is_contained(dst)) {
                request_buffer.insert(dst);
            }
        });
        return request_buffer;
    }

private:
    Graph&           graph_;
    mpi::CommCtxView ctx_;
    AlltoallConfig   alltoall_config_;
};

} // namespace kamsta
