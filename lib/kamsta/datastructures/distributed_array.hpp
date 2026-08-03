#pragma once

#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/indexed_data.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"

#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>

#include <kassert/kassert.hpp>

#include <span>
namespace kamsta {
class SenderMixin {
public:
  void set_sender(std::size_t sender) { sender_ = sender; }
  std::size_t get_sender() const { return sender_; }
  int get_sender_signed() const { return static_cast<int>(sender_); }

protected:
  std::size_t sender_{0u};
};

template <typename T> class Envelope : public SenderMixin {
public:
  Envelope() = default;
  template <typename... Args>
  Envelope(Args &&...args) : payload(std::forward<Args>(args)...) {}
  T payload;
};

/// @brief An array distributed as evenly as possible across the ranks of the global communicator.
///
/// Holds the communication context rather than a bare communicator so that the (index, value)
/// exchanges below can be routed over the process grid; everything else uses `ctx_.comm()`.
template <typename T> class DistributedArray {
public:
  /**
   * @brief Distributes `n` elements as evenly as possible across all MPI
   * processes.
   *
   * The distribution strategy aims for optimal load balance by ensuring that
   * the number of elements assigned to any two processes differs by at most
   * one.
   *
   * This is achieved by calculating a base slice size (`n / num_processes`) and
   * a remainder (`n % num_processes`). The first `remainder` processes are
   * assigned one extra element each (`base_slice_size + 1`), while the
   * remaining processes are assigned the base slice size.
   *
   * @par Example Distribution:
   * For n = 14 elements and p = 4 processes:
   * - Base slice size = 3, Remainder = 2.
   * - Process 0 gets 4 elements (indices 0-3).
   * - Process 1 gets 4 elements (indices 4-7).
   * - Process 2 gets 3 elements (indices 8-10).
   * - Process 3 gets 3 elements (indices 11-13).
   */
  DistributedArray(std::size_t n, mpi::CommCtxView ctx,
                   AlltoallConfig const &alltoall_config)
      : ctx_{ctx}, alltoall_config_{alltoall_config}, n_{n},
        remainder_{n_ % ctx_.comm().size()},
        small_slice_size_{n_ / ctx_.comm().size()} {
    begin_ = (ctx_.comm().rank() * small_slice_size_) +
             std::min(ctx_.comm().rank(), remainder_);
    end_ = begin_ + small_slice_size_ +
           static_cast<std::size_t>(ctx_.comm().rank() < remainder_);
    data_.resize(end_ - begin_);
  }

  template <typename Init>
  DistributedArray(std::size_t n, Init &&init, mpi::CommCtxView ctx,
                   AlltoallConfig const &alltoall_config)
      : DistributedArray(n, ctx, alltoall_config) {
    parallel_init(data_, [&](std::size_t i) { return init(i, begin_); });
  }

  std::size_t get_rank(std::size_t i) const {
    KASSERT(i < n_ && "global index out of range");
    std::size_t const bigger_slice_size = (small_slice_size_ + 1);
    std::size_t const bigger_slice_range = bigger_slice_size * remainder_;
    bool const in_bigger_slice_range = i < bigger_slice_range;
    if (in_bigger_slice_range)
      return i / (bigger_slice_size);
    i -= bigger_slice_range;
    return (i / small_slice_size_) + remainder_;
  }

  T &get_local_value(std::size_t global_index) {
    return data_[get_local_index(global_index)];
  }
  const T &get_local_value(std::size_t global_index) const {
    return data_[get_local_index(global_index)];
  }

  // Precondition: This function assumes that the indices in the (index, value)
  // pairs it receives are unique. Otherwise data races might occur.
  template <typename Container> void set_values(Container const &index_values) {
    using namespace kamping;
    auto destination = [&](const std::size_t i) {
      auto const &[index, value] = index_values[i];
      std::size_t const dest_rank = get_rank(index);
      if (dest_rank == ctx_.comm().rank()) {
        get_local_value(index) = value;
        return mpi::NO_TARGET_RANK;
      }
      return static_cast<int>(dest_rank);
    };
    auto generate = [&](std::size_t i) { return index_values[i]; };
    auto [sbuf, scounts, sdispls] =
        mpi::prepare_send_buf(index_values.size(), generate, destination,
                              ctx_.num_threads(), ctx_.comm());
    // Each element carries its own index, so the recv order is irrelevant.
    auto rbuf = dispatch_alltoallv(alltoall_config_, ctx_.comm(), send_buf(sbuf),
                                   send_counts(scounts), send_displs(sdispls));
    parallel_for(0, rbuf.size(), [&](std::size_t i) {
      auto const &[index, value] = rbuf[i];
      get_local_value(index) = value;
    });
  }

  /// @brief Returns (index, data[index]) pairs for a range of requested
  /// (global) indices.
  template <typename Request, typename GetIndex, typename ConstructReply>
  auto get_values(std::span<Request const> requests, GetIndex &&get_req_index,
                  ConstructReply &&construct_reply) const {
    using namespace kamping;
    auto do_request = [&]() {
      auto generate_req = [&](std::size_t i) {
        auto env = Envelope<Request>{requests[i]};
        env.set_sender(ctx_.comm().rank());
        return env;
      };
      auto destination_req = [&](std::size_t i) {
        return static_cast<int>(get_rank(get_req_index(requests[i])));
      };
      auto [sbuf, scounts, sdispls] =
          mpi::prepare_send_buf(requests.size(), generate_req, destination_req,
                                ctx_.num_threads(), ctx_.comm());
      // The envelope carries the sender, so the reply below is routed back
      // explicitly and neither exchange depends on the recv order.
      return dispatch_alltoallv(alltoall_config_, ctx_.comm(), send_buf(sbuf),
                                send_counts(scounts), send_displs(sdispls));
    };
    auto rbuf_req = do_request();
    auto do_reply = [&]() {
      auto generate_reply = [&](std::size_t i) {
        auto const index = get_req_index(rbuf_req[i].payload);
        return construct_reply(rbuf_req[i].payload, get_local_value(index));
      };
      auto destination_reply = [&](std::size_t i) {
        return rbuf_req[i].get_sender_signed();
      };
      auto [sbuf, scounts, sdispls] = mpi::prepare_send_buf(
          rbuf_req.size(), generate_reply, destination_reply,
          ctx_.num_threads(), ctx_.comm());
      dump(std::move(rbuf_req));
      return dispatch_alltoallv(alltoall_config_, ctx_.comm(), send_buf(sbuf),
                                send_counts(scounts), send_displs(sdispls));
    };

    return do_reply();
  }

  /// @brief Returns (index, data[index]) pairs for a range of requested
  /// (global) indices.
  template <typename IndexType>
  default_init_vector<IndexValue<IndexType>>
  get_values(std::span<IndexType const> global_indices) const {
    using namespace kamping;
    auto get_index = [](IndexType const &i) { return i; };
    auto construct_reply = [](IndexType const &i, T const &value) {
      return IndexValue<T>{i, value};
    };
    return get_values(global_indices, get_index, construct_reply);
  }

  auto &get_local_array() { return data_; }
  auto const &get_local_array() const { return data_; }

  std::size_t begin() const { return begin_; }
  std::size_t end() const { return end_; }

  std::size_t global_size() const { return n_; }

private:
  std::size_t get_local_index(std::size_t global_index) const {
    KASSERT((begin_ <= global_index && global_index < end_),
            "global_index: " << global_index << " not in range ");
    return global_index - begin_;
  }

private:
  mpi::CommCtxView ctx_;
  AlltoallConfig alltoall_config_;
  std::size_t n_;
  std::size_t remainder_;
  std::size_t small_slice_size_;
  std::size_t begin_;
  std::size_t end_;
  kamsta::default_init_vector<T> data_;
};
} // namespace kamsta
