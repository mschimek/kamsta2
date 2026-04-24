#pragma once

/// @file bucketing.hpp
///
/// Standalone bucketing utility for preparing \c MPI_Alltoallv send buffers.
/// The helpers here turn a sequence of elements, each tagged with a
/// destination, into a contiguous send buffer grouped by destination rank —
/// together with the \c send_counts and \c send_displs vectors that
/// \c MPI_Alltoallv expects.
///
/// This header is intentionally self-contained: it only depends on the C++
/// standard library, on \c kamping::mpi_type_traits (via
/// \c bucketing_types.hpp), and on the public concepts in
/// \c bucketing_concepts.hpp.
///
/// Public building blocks:
///   - \c destination_t — typed rank tag with explicit skip/to(rank)
///     factories (see \c bucketing_types.hpp)
///   - \c BucketedBuffer — result type modelling kamping v2's
///     \c send_buffer_v buffer protocol (see \c bucketing_types.hpp)
///   - \c sequenced_policy / \c parallel_chunked_policy / \c parallel_policy
///     — execution policies that either run everything in a single thread or
///     dispatch work to a caller-supplied parallel-for hook
///   - \c bucket_for_alltoallv — callback and range-based public entry
///     points

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <numeric>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include <mlx/packing_concepts.hpp>
#include <mlx/packing_types.hpp>

namespace mlx {

/// @brief Execution policy tag selecting the single-threaded backend.
///
/// The sequenced backend neither inspects nor needs any parallel-for hook.
struct sequenced_policy {};

/// @brief Inline instance of \c sequenced_policy for use as a call argument.
inline constexpr sequenced_policy seq{};

/// @brief Execution policy for the chunked parallel backend.
///
/// The input range is split into \c num_tasks evenly-sized chunks; each
/// chunk contributes a local histogram that is later fused into the global
/// \c send_counts.  The caller supplies the parallel-for implementation
/// through \c for_each_task, a callable compatible with
/// \code
/// for_each_task(std::size_t n_tasks, auto body);
/// \endcode
/// where \c body is invoked as \c body(task_id) with \c task_id in
/// <tt>[0, n_tasks)</tt>.  \c for_each_task may execute the body either
/// sequentially or in parallel — the bucketing logic does not rely on any
/// particular scheduling beyond "every task_id in [0,n_tasks) is invoked
/// exactly once".
template <typename ForEachFn>
struct parallel_chunked_policy {
    std::size_t num_tasks;
    ForEachFn   for_each_task;
};

template <typename ForEachFn>
parallel_chunked_policy(std::size_t, ForEachFn) -> parallel_chunked_policy<ForEachFn>;

/// @brief Shorthand for \c parallel_chunked_policy where the task count is
/// expressed as a desired thread count.  Semantically identical to
/// \c parallel_chunked_policy{num_threads, for_each_fn}.
template <typename ForEachFn>
struct parallel_policy {
    std::size_t num_threads;
    ForEachFn   for_each_task;
};

template <typename ForEachFn>
parallel_policy(std::size_t, ForEachFn) -> parallel_policy<ForEachFn>;

namespace detail {

template <typename P>
struct is_policy : std::false_type {};
template <>
struct is_policy<sequenced_policy> : std::true_type {};
template <typename F>
struct is_policy<parallel_chunked_policy<F>> : std::true_type {};
template <typename F>
struct is_policy<parallel_policy<F>> : std::true_type {};

template <typename P>
inline constexpr bool is_policy_v = is_policy<std::remove_cvref_t<P>>::value;

template <typename P>
inline constexpr bool is_chunked_policy_v = false;
template <typename F>
inline constexpr bool is_chunked_policy_v<parallel_chunked_policy<F>> = true;
template <typename F>
inline constexpr bool is_chunked_policy_v<parallel_policy<F>> = true;

} // namespace detail

/// @brief Concept satisfied by any of the three policy types
/// (\c sequenced_policy, \c parallel_chunked_policy, \c parallel_policy).
template <typename P>
concept execution_policy = detail::is_policy_v<P>;

namespace detail {

template <typename Alloc, typename U>
using rebind_alloc_t = typename std::allocator_traits<Alloc>::template rebind_alloc<U>;

/// @brief Extract the chunk count from either chunked policy variant.
template <typename Policy>
constexpr std::size_t policy_num_tasks(Policy const& p) {
    if constexpr (requires { p.num_tasks; }) {
        return p.num_tasks;
    } else {
        return p.num_threads;
    }
}

/// @brief Strategy tag: cache each destination inside the first pass so the
/// scatter pass can read it back without re-invoking the user's \c DestFn.
/// Chosen by the callback overload because \c DestFn may be expensive.
struct with_dest_cache_tag {};

/// @brief Strategy tag: do not materialise an internal destination cache —
/// the scatter pass re-reads from the same \c dest_access the first pass
/// used.  Chosen by the range overload, where \c dest_access is a
/// pointer-offset lookup into the caller's already-materialised destination
/// range and re-reading is cheaper than allocating a second identical buffer.
struct without_dest_cache_tag {};

/// @brief Single-threaded backend.
///
/// Performs two linear passes over the input: one to tally per-rank counts
/// (optionally caching destinations while doing so) and one to scatter
/// values into the output buffer at the offsets computed from the
/// exclusive-scan of the counts.  The relative order of elements targeting
/// the same rank is preserved.
///
/// The \c Strategy tag controls whether an internal \c destination_t cache
/// is allocated.  See \c with_dest_cache_tag / \c without_dest_cache_tag.
template <typename Strategy, typename T, element_generator Gen, typename DestAccess, communicator Comm, typename Alloc>
auto bucket_impl_seq(std::size_t n, Gen&& gen, DestAccess&& dest_access, Comm const& comm, Alloc const& alloc)
    -> DataBufferV<T, Alloc> {
    constexpr bool kSelfCache = std::is_same_v<Strategy, with_dest_cache_tag>;
    static_assert(kSelfCache || std::is_same_v<Strategy, without_dest_cache_tag>, "unknown caching strategy tag");

    auto const nranks = static_cast<std::size_t>(comm.size());

    std::vector<int> send_counts(nranks, 0);

    using DestAlloc = rebind_alloc_t<Alloc, destination_t>;
    using CacheVec  = std::vector<destination_t, DestAlloc>;
    CacheVec dest_cache(kSelfCache ? n : 0, DestAlloc(alloc));

    for (std::size_t i = 0; i < n; ++i) {
        destination_t const d = dest_access(i);
        if constexpr (kSelfCache) {
            dest_cache[i] = d;
        }
        if (!d.is_skip()) {
            assert(static_cast<std::size_t>(d.rank()) < nranks);
            ++send_counts[static_cast<std::size_t>(d.rank())];
        }
    }

    std::vector<int> send_displs(nranks, 0);
    std::exclusive_scan(send_counts.begin(), send_counts.end(), send_displs.begin(), 0);

    std::size_t total = 0;
    if (nranks > 0) {
        total = static_cast<std::size_t>(send_displs.back()) + static_cast<std::size_t>(send_counts.back());
    }

    std::vector<T, Alloc> data(total, alloc);

    std::vector<int> cursor = send_displs;
    for (std::size_t i = 0; i < n; ++i) {
        destination_t const d = kSelfCache ? dest_cache[i] : dest_access(i);
        if (d.is_skip()) {
            continue;
        }
        auto const r      = static_cast<std::size_t>(d.rank());
        auto const offset = static_cast<std::size_t>(cursor[r]);
        data[offset]      = gen(i);
        ++cursor[r];
    }

    return DataBufferV<T, Alloc>{std::move(data), std::move(send_counts), std::move(send_displs)};
}

/// @brief Chunked parallel backend.
///
/// Mirrors the sequential backend's two-pass structure but fans out each
/// pass over \p num_tasks chunks through \p for_each_task.  The first pass
/// produces one local histogram per task (optionally also caching
/// destinations); those histograms are then fused into the global
/// \c send_counts in a serial reduction, while each local histogram is
/// converted in-place into a destination-wise write offset relative to the
/// task's slot.  The second pass uses those offsets to scatter values
/// without contention.
///
/// The \c Strategy tag controls whether an internal \c destination_t cache
/// is allocated.  See \c with_dest_cache_tag / \c without_dest_cache_tag.
template <
    typename Strategy,
    typename T,
    element_generator Gen,
    typename DestAccess,
    typename ForEach,
    communicator Comm,
    typename Alloc>
auto bucket_impl_chunked(
    std::size_t  num_tasks,
    std::size_t  n,
    Gen&&        gen,
    DestAccess&& dest_access,
    ForEach&&    for_each_task,
    Comm const&  comm,
    Alloc const& alloc
) -> DataBufferV<T, Alloc> {
    constexpr bool kSelfCache = std::is_same_v<Strategy, with_dest_cache_tag>;
    static_assert(kSelfCache || std::is_same_v<Strategy, without_dest_cache_tag>, "unknown caching strategy tag");

    auto const nranks = static_cast<std::size_t>(comm.size());
    if (num_tasks == 0) {
        num_tasks = 1;
    }
    if (n > 0) {
        num_tasks = std::min(num_tasks, n);
    } else {
        num_tasks = 1;
    }

    struct TaskChunk {
        std::size_t              idx_begin;
        std::size_t              idx_end;
        std::vector<std::size_t> counts;
    };

    std::vector<TaskChunk> tasks(num_tasks);
    std::size_t const      base_chunk = n / num_tasks;
    std::size_t const      remainder  = n % num_tasks;
    for (std::size_t t = 0; t < num_tasks; ++t) {
        std::size_t const begin = t * base_chunk;
        std::size_t const end   = (t + 1 == num_tasks) ? (begin + base_chunk + remainder) : (begin + base_chunk);
        tasks[t].idx_begin      = begin;
        tasks[t].idx_end        = end;
        tasks[t].counts.assign(nranks, 0);
    }

    using DestAlloc = rebind_alloc_t<Alloc, destination_t>;
    using CacheVec  = std::vector<destination_t, DestAlloc>;
    CacheVec dest_cache(kSelfCache ? n : 0, DestAlloc(alloc));

    for_each_task(num_tasks, [&](std::size_t t) {
        auto& task = tasks[t];
        for (std::size_t j = task.idx_begin; j < task.idx_end; ++j) {
            destination_t const d = dest_access(j);
            if constexpr (kSelfCache) {
                dest_cache[j] = d;
            }
            if (!d.is_skip()) {
                assert(static_cast<std::size_t>(d.rank()) < nranks);
                ++task.counts[static_cast<std::size_t>(d.rank())];
            }
        }
    });

    std::vector<int> send_counts(nranks, 0);
    for (std::size_t t = 0; t < num_tasks; ++t) {
        auto& local = tasks[t].counts;
        for (std::size_t r = 0; r < nranks; ++r) {
            auto const prev = static_cast<std::size_t>(send_counts[r]);
            send_counts[r] += static_cast<int>(local[r]);
            local[r] = prev;
        }
    }

    std::vector<int> send_displs(nranks, 0);
    std::exclusive_scan(send_counts.begin(), send_counts.end(), send_displs.begin(), 0);

    std::size_t total = 0;
    if (nranks > 0) {
        total = static_cast<std::size_t>(send_displs.back()) + static_cast<std::size_t>(send_counts.back());
    }
    std::vector<T, Alloc> data(total, alloc);

    for_each_task(num_tasks, [&](std::size_t t) {
        auto& task = tasks[t];
        for (std::size_t j = task.idx_begin; j < task.idx_end; ++j) {
            destination_t const d = kSelfCache ? dest_cache[j] : dest_access(j);
            if (d.is_skip()) {
                continue;
            }
            auto const r      = static_cast<std::size_t>(d.rank());
            auto const offset = static_cast<std::size_t>(send_displs[r]) + task.counts[r];
            data[offset]      = gen(j);
            ++task.counts[r];
        }
    });

    return DataBufferV<T, Alloc>{std::move(data), std::move(send_counts), std::move(send_displs)};
}

/// @brief Shared dispatcher used by both public overloads.
template <
    typename Strategy,
    typename T,
    typename Alloc,
    execution_policy  Exec,
    element_generator Gen,
    typename DestAccess,
    communicator Comm>
auto dispatch(Exec&& exec, std::size_t n, Gen&& gen, DestAccess&& dest_access, Comm const& comm, Alloc const& alloc)
    -> DataBufferV<T, Alloc> {
    using ExecT = std::remove_cvref_t<Exec>;
    if constexpr (std::is_same_v<ExecT, sequenced_policy>) {
        return bucket_impl_seq<Strategy, T>(
            n,
            std::forward<Gen>(gen),
            std::forward<DestAccess>(dest_access),
            comm,
            alloc
        );
    } else {
        static_assert(
            is_chunked_policy_v<ExecT>,
            "execution policy must be sequenced, parallel_chunked_"
            "policy, or parallel_policy"
        );
        std::size_t const num_tasks = policy_num_tasks(exec);
        return bucket_impl_chunked<Strategy, T>(
            num_tasks,
            n,
            std::forward<Gen>(gen),
            std::forward<DestAccess>(dest_access),
            exec.for_each_task,
            comm,
            alloc
        );
    }
}

} // namespace detail

/// @brief Callback-based entry point.
///
/// Builds a \c BucketedBuffer from a logical input of size \p n by invoking
/// \p dest_fn on each index to determine the destination (as a
/// \c destination_t) and \p gen on each kept index to produce the payload.
/// \p gen is invoked exactly once per non-skipped element during the
/// scatter pass.
///
/// \p exec selects the backend: pass \c seq for the single-threaded path,
/// or a \c parallel_chunked_policy / \c parallel_policy instance to use the
/// parallel path with the caller's parallel-for hook.
///
/// \p dest_fn is invoked exactly once per input index — the result is
/// cached inside the backend so the scatter pass does not re-invoke it.
///
/// The allocator \p alloc is used both for the payload vector and —
/// rebound — for the internal destination cache, so a caller that chooses
/// a \c default_init_allocator avoids zero-initialisation in both places.
template <
    execution_policy     Exec,
    element_generator    Gen,
    destination_callback DestFn,
    communicator         Comm,
    typename T     = std::remove_cvref_t<std::invoke_result_t<Gen&, std::size_t>>,
    typename Alloc = std::allocator<T>>
auto pack_by_rank(
    Exec&& exec, std::size_t n, Gen&& gen, DestFn&& dest_fn, Comm const& comm, Alloc const& alloc = Alloc{}
) -> DataBufferV<T, Alloc> {
    return detail::dispatch<detail::with_dest_cache_tag, T, Alloc>(
        std::forward<Exec>(exec),
        n,
        std::forward<Gen>(gen),
        std::forward<DestFn>(dest_fn),
        comm,
        alloc
    );
}

/// @brief Range-based entry point.
///
/// Equivalent to the callback form, but sources the payload and
/// destinations from two parallel random-access ranges.  \p elements and
/// \p destinations must have the same size; \p destinations must be a
/// range of \c destination_t.
///
/// Unlike the callback overload, the backend does not allocate an internal
/// \c destination_t cache — \p destinations is itself a materialised
/// random-access range and the scatter pass re-reads it directly, avoiding
/// a redundant second copy.
template <
    execution_policy   Exec,
    elements_range     Elements,
    destinations_range Destinations,
    communicator       Comm,
    typename T     = std::ranges::range_value_t<Elements>,
    typename Alloc = std::allocator<T>>
auto pack_by_rank(
    Exec&&              exec,
    Elements const&     elements,
    Destinations const& destinations,
    Comm const&         comm,
    Alloc const&        alloc = Alloc{}
) -> DataBufferV<T, Alloc> {
    assert(std::ranges::size(elements) == std::ranges::size(destinations));
    std::size_t const n           = std::ranges::size(elements);
    auto const        elems_begin = std::ranges::begin(elements);
    auto const        dest_begin  = std::ranges::begin(destinations);
    auto              gen         = [elems_begin](std::size_t i) -> T {
        return elems_begin[static_cast<std::ptrdiff_t>(i)];
    };
    auto dest = [dest_begin](std::size_t i) -> destination_t {
        return dest_begin[static_cast<std::ptrdiff_t>(i)];
    };
    return detail::dispatch<detail::without_dest_cache_tag, T, Alloc>(
        std::forward<Exec>(exec),
        n,
        gen,
        dest,
        comm,
        alloc
    );
}

} // namespace mlx
