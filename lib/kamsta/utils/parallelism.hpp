#pragma once

#include <atomic>
#include <span>

#include <omp.h>

#include <mlx/packing.hpp>

namespace kamsta {

template <typename F>
inline void parallel_for(std::size_t begin, std::size_t end, F&& f) {
#pragma omp parallel for schedule(static)
    for (std::size_t i = begin; i < end; ++i) {
        f(i);
    }
}

template <typename F>
inline void for_each(std::size_t begin, std::size_t end, F&& f) {
    for (std::size_t i = begin; i < end; ++i) {
        f(i);
    }
}

template <typename F>
inline void parallel_for(std::size_t begin, std::size_t end, std::size_t granularity, F&& f) {
#pragma omp parallel for schedule(static, granularity)
    for (std::size_t i = begin; i < end; ++i) {
        f(i);
    }
}

/// @brief Returns an mlx execution policy backed by OpenMP's static-schedule
/// parallel_for.  Pass the result directly to mlx::pack_by_rank instead of
/// the old (n, gen, dest, num_threads, comm) prepare_send_buf overload.
inline auto par_exec(std::size_t num_threads) {
    return mlx::parallel_policy{
        .num_tasks=num_threads,
        .for_each_task=[](std::size_t n_tasks, auto body) {
            parallel_for(std::size_t{0}, n_tasks, body);
        }
    };
}

template <typename Pred>
std::size_t count_if(std::size_t n, Pred&& pred) {
    std::atomic<std::size_t> global_count{0ull};
#pragma omp parallel
    {
        std::size_t local_count = 0;

#pragma omp for nowait
        for (std::size_t i = 0; i < n; i++) {
            local_count += static_cast<std::size_t>(pred(i));
        }
        global_count.fetch_add(local_count, std::memory_order_relaxed);
    }
    return global_count;
}
} // namespace kamsta
