#pragma once

#include <numeric>

#include <tbb/concurrent_vector.h>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/multithread_communicator.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta::mpi {

using MultithreadComm = kamping::Communicator<default_init_vector, MultithreadSupport>;

inline constexpr int NO_TARGET_RANK = -1;
/**
 * Represents a task in splitting up the send data and determining a destination
 * */
struct Task {
    Task() = default;
    Task(std::size_t task_id, std::size_t num_elements, std::size_t num_tasks, std::size_t num_destinations)
        : task_id_{task_id},
          idx_begin_{task_id * (num_elements / num_tasks)},
          idx_end_{
              ((task_id + 1) * (num_elements / num_tasks))
              + ((task_id_ + 1 == num_tasks) ? (num_elements % num_tasks) : 0)
          },
          send_counts_(num_destinations, 0ull) {}
    std::size_t              task_id_;
    std::size_t              idx_begin_;
    std::size_t              idx_end_;
    std::vector<std::size_t> send_counts_;

    friend std::ostream& operator<<(std::ostream& out, Task const& task) {
        return out << "(" << task.task_id_ << ", " << task.idx_begin_ << " " << task.idx_end_ << " "
                   << task.send_counts_.size() << ")";
    }
};

inline std::vector<Task, tbb::cache_aligned_allocator<Task>>
create_tasks(std::size_t num_elements, std::size_t num_tasks, std::size_t num_destinations) {
    using CacheAlignedVector = std::vector<Task, tbb::cache_aligned_allocator<Task>>;
    CacheAlignedVector tasks(num_tasks);
    parallel_for(0, num_tasks, [&](std::size_t i) { tasks[i] = Task(i, num_elements, num_tasks, num_destinations); });
    return tasks;
}

template <typename Tasks>
auto compute_send_counts_displs(Tasks& tasks, std::size_t comm_size) {
    std::vector<int> send_counts(comm_size, 0);
    std::vector<int> send_displs(comm_size, 0);
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        for (std::size_t j = 0; j < comm_size; ++j) {
            int const v = send_counts[j];
            send_counts[j] += static_cast<int>(tasks[i].send_counts_[j]);
            tasks[i].send_counts_[j] = static_cast<std::size_t>(v);
        }
    }
    std::exclusive_scan(send_counts.begin(), send_counts.end(), send_displs.begin(), 0ull);
    return std::make_pair(std::move(send_counts), std::move(send_displs));
}

template <typename T, typename Predicate, typename TransformOp, typename DestinationOp, typename Comm>
auto prepare_send_buf(
    default_init_vector<T> const& data,
    Predicate&&                   predicate,
    TransformOp&&                 transform,
    DestinationOp&&               destination,
    std::size_t                   num_threads,
    Comm const&                   comm
) {
    // using TransformedType = std::invoke_result_t<TransformOp, T const&, std::size_t const&>;
    auto tasks = create_tasks(data.size(), num_threads, comm.size());
    // iterate over data and count
    default_init_vector<PEID> destinations(data.size());
    parallel_for(0, tasks.size(), [&](std::size_t i) {
        auto& task = tasks[i];
        for (std::size_t j = task.idx_begin_; j < task.idx_end_; ++j) {
            auto const& elem = data[j];
            if (!predicate(elem, j)) {
                destinations[j] = NO_TARGET_RANK;
            } else {
                destinations[j] = destination(elem, j);
                ++task.send_counts_[static_cast<std::size_t>(destinations[j])];
            }
        }
    });
    auto [send_counts_tmp, send_displs_tmp] = compute_send_counts_displs(tasks, comm.size());
    auto send_counts                        = std::move(send_counts_tmp);
    auto send_displs                        = std::move(send_displs_tmp);
    // do this to silence warning, as Lambda/OpenMP not able to capture structured binding ...
    default_init_vector<T> transformed_send_buf(static_cast<std::size_t>(send_displs.back() + send_counts.back()));

    // iterate over data and transform/move elems to correct position in send buffer
    parallel_for(0, tasks.size(), [&](std::size_t i) {
        auto& task = tasks[i];
        for (std::size_t j = task.idx_begin_; j < task.idx_end_; ++j) {
            const PEID dest = destinations[j];
            if (dest == NO_TARGET_RANK) {
                continue;
            }
            auto const& elem         = data[j];
            auto const  write_offset = static_cast<std::size_t>(send_displs[static_cast<std::size_t>(dest)])
                                      + task.send_counts_[static_cast<std::size_t>(dest)];
            transformed_send_buf[write_offset] = transform(elem, j);
            ++task.send_counts_[dest]; // increment write pos
        }
    });
    return std::make_tuple(std::move(transformed_send_buf), std::move(send_counts), std::move(send_displs));
}

template <typename GeneratorOp, typename DestinationOp, typename Comm>
auto prepare_send_buf(
    std::size_t n, GeneratorOp& gen, DestinationOp&& destination, std::size_t num_threads, Comm const& comm
) {
    using T    = std::invoke_result_t<GeneratorOp, std::size_t>;
    auto tasks = create_tasks(n, num_threads, comm.size());
    // determine send counts
    default_init_vector<PEID> destinations(n);
    parallel_for(0, tasks.size(), [&](std::size_t i) {
        auto& task = tasks[i];
        for (std::size_t j = task.idx_begin_; j < task.idx_end_; ++j) {
            destinations[j] = destination(j);
            KASSERT(-1 <= destinations[j] && destinations[j] < comm.size_signed(), "Element has invalid rank");
            if (destinations[j] == NO_TARGET_RANK) {
                continue;
            }
            ++task.send_counts_[static_cast<std::size_t>(destinations[j])];
        }
    });
    auto [send_counts_tmp, send_displs_tmp] = compute_send_counts_displs(tasks, comm.size());
    auto send_counts                        = std::move(send_counts_tmp);
    auto send_displs                        = std::move(send_displs_tmp);
    // do this to silence warning, as Lambda/OpenMP not able to capture structured binding ...
    default_init_vector<T> transformed_send_buf(static_cast<std::size_t>(send_displs.back() + send_counts.back()));

    // iterate range and construct elements in correct position in send buffer
    parallel_for(0, tasks.size(), [&](std::size_t task_idx) {
        auto& task = tasks[task_idx];
        for (std::size_t i = task.idx_begin_; i < task.idx_end_; ++i) {
            const PEID dest = destinations[i];
            if (dest == NO_TARGET_RANK) {
                continue;
            }
            auto const write_offset = static_cast<std::size_t>(send_displs[static_cast<std::size_t>(dest)])
                                      + task.send_counts_[static_cast<std::size_t>(dest)];
            KASSERT(write_offset < transformed_send_buf.size());
            transformed_send_buf[write_offset] = gen(i);
            ++task.send_counts_[static_cast<std::size_t>(dest)]; // increment write pos
        }
    });
    return std::make_tuple(std::move(transformed_send_buf), std::move(send_counts), std::move(send_displs));
}


} // namespace kamsta::mpi
