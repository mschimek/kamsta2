#pragma once

/// @file bucketing_concepts.hpp
///
/// Public concepts used by the bucketing utility.  They live in a separate
/// header from \c bucketing.hpp so that template declarations elsewhere can
/// use them without pulling in the backend implementations.  When the
/// utility is moved to a new repository, both headers move together.

#include <concepts>
#include <cstddef>
#include <ranges>
#include <type_traits>

#include <mlx/packing_types.hpp>

namespace mlx {

/// @brief Minimal communicator concept.
///
/// The bucketing utility only inspects \c comm.size().  Any type that
/// exposes a \c size() member returning an integral rank count satisfies
/// the concept — no dependency on a concrete communicator type.
template <typename C>
concept communicator = requires(C const& c) {
    { c.size() } -> std::integral;
};

/// @brief Callable producing a \c destination_t for an input index.
template <typename F>
concept destination_callback = std::invocable<F&, std::size_t>
    && std::same_as<
        std::remove_cvref_t<std::invoke_result_t<F&, std::size_t>>,
        destination_t>;

/// @brief Callable producing the payload value for an input index.  The
/// payload type is deduced from the call's return type.
template <typename F>
concept element_generator = std::invocable<F&, std::size_t>;

/// @brief Sized random-access range used as the payload source for the
/// range-based overload.
template <typename R>
concept elements_range =
    std::ranges::random_access_range<R> && std::ranges::sized_range<R>;

/// @brief Sized random-access range of \c destination_t used as the
/// destination source for the range-based overload.
template <typename R>
concept destinations_range = elements_range<R>
    && std::same_as<
        std::remove_cvref_t<std::ranges::range_value_t<R>>, destination_t>;

} // namespace mlx
