#pragma once

/// @file bucketing_types.hpp
///
/// Value types exposed by the bucketing utility: \c destination_t (the
/// per-element rank tag) and \c BucketedBuffer (the grouped send-buffer
/// result).  Keeping these in their own header lets the public concepts
/// and the algorithm backends depend on them without cross-including each
/// other's implementation.

#include <cassert>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

#include <kamping/mpi_datatype.hpp>
#include <mpi.h>

namespace mlx {

/// @brief Typed rank tag.  A \c destination_t either identifies a concrete
/// destination rank (constructed via \c destination_t::to) or marks the
/// corresponding input element as skipped (\c destination_t::skip).
///
/// Layout matches a single \c int — four bytes on every platform this
/// library targets — so using \c destination_t as the type of a per-element
/// cache costs no more traffic than caching raw ranks.  A default-constructed
/// instance is in the skip state, which keeps the type cheap to place in
/// default-initialised containers.
struct destination_t {
    /// Default-constructs a destination in the skip state.
    constexpr destination_t() noexcept : value_{kSkipSentinel} {}

    /// Skip marker: the associated element will not appear in the output.
    [[nodiscard]] static constexpr auto skip() noexcept -> destination_t {
        return destination_t{};
    }

    /// Destination targeting a concrete rank.  \p rank must be \c >=0.
    [[nodiscard]] static constexpr auto to(int rank) noexcept -> destination_t {
        assert(rank >= 0);
        destination_t d;
        d.value_ = rank;
        return d;
    }

    /// Whether this destination represents the skip marker.
    [[nodiscard]] constexpr auto is_skip() const noexcept -> bool {
        return value_ == kSkipSentinel;
    }

    /// The target rank.  Requires \c !is_skip().
    [[nodiscard]] constexpr auto rank() const noexcept -> int {
        assert(!is_skip());
        return value_;
    }

    friend constexpr auto operator==(destination_t, destination_t) noexcept -> bool = default;

private:
    static constexpr int kSkipSentinel = -1;
    int                  value_;
};

static_assert(sizeof(destination_t) == sizeof(int), "destination_t must have the same layout as int");
static_assert(alignof(destination_t) == alignof(int), "destination_t must have the same alignment as int");
static_assert(std::is_trivially_copyable_v<destination_t>, "destination_t must be trivially copyable");

/// @brief Output of \c bucket_for_alltoallv.
///
/// Stores the grouped payload together with the \c send_counts and
/// \c send_displs arrays an \c MPI_Alltoallv call needs.  All three arrays
/// are exposed as \c std::vector so callers can \c std::move them into a
/// kamping v1-style call.  In addition the struct implements kamping v2's
/// \c send_buffer_v interface through the \c mpi_ptr / \c mpi_count /
/// \c mpi_type / \c mpi_counts / \c mpi_displs member functions.
///
/// The payload allocator is a template parameter so that callers can choose,
/// for example, a \c default_init_allocator to avoid value-initialising the
/// transient send buffer.
template <typename T, typename Alloc = std::allocator<T>>
struct DataBufferV {
    /// Grouped payload, laid out destination-by-destination.
    std::vector<T, Alloc> data;
    /// Elements per destination rank (size equals the communicator size).
    std::vector<int> counts;
    /// Exclusive-scan of \c counts; first element is always 0.
    std::vector<int> displs;

    [[nodiscard]] auto mpi_ptr() const noexcept -> T const* {
        return data.data();
    }
    [[nodiscard]] auto mpi_ptr() noexcept -> T* {
        return data.data();
    }
    [[nodiscard]] auto mpi_count() const noexcept -> int {
        return static_cast<int>(data.size());
    }
    [[nodiscard]] auto mpi_type() const -> MPI_Datatype {
        return kamping::mpi_type_traits<T>::data_type();
    }
    [[nodiscard]] auto mpi_counts() const noexcept -> int const* {
        return counts.data();
    }
    [[nodiscard]] auto mpi_displs() const noexcept -> int const* {
        return displs.data();
    }

    [[nodiscard]] auto get_counts() noexcept -> std::vector<int>& {
        return counts;
    }
    [[nodiscard]] auto get_displs() noexcept -> std::vector<int>& {
        return displs;
    }
    [[nodiscard]] auto get_counts() const noexcept -> std::vector<int> const& {
        return counts;
    }
    [[nodiscard]] auto get_displs() const noexcept -> std::vector<int> const& {
        return displs;
    }
};

// When kamping v2's send_buffer_v concept becomes available, the following
// static_assert should be enabled (guarded by a feature macro such as
// KAMPING_V2_BUFFER_PROTOCOL) to prove that BucketedBuffer models it without
// any adapter.
//
// #if defined(KAMPING_V2_BUFFER_PROTOCOL)
//   static_assert(kamping::send_buffer_v<BucketedBuffer<int>>,
//                 "BucketedBuffer must satisfy kamping v2 send_buffer_v");
// #endif

} // namespace mlx
