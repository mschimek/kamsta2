#pragma once

#include <concepts>
#include <cstdint>

namespace mst::benchmark {

/// Contract the harness needs from an edge record. Templated rather than harness-owned so the
/// edge vector can be moved into the algorithm instead of converted.
template <typename E>
concept EdgeLike = requires(E const e, std::uint64_t v, std::uint64_t w) {
    E(v, v, w);
    { e.get_src() } -> std::convertible_to<std::uint64_t>;
    { e.get_dst() } -> std::convertible_to<std::uint64_t>;
    { e.get_weight() } -> std::convertible_to<std::uint64_t>;
};

} // namespace mst::benchmark
