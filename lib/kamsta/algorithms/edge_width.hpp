#pragma once

#include <algorithm>
#include <cstdint>
#include <ranges>
#include <span>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>

#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

namespace kamsta {

/// @brief Which edge record a phase runs on.
///
/// In the distributed phases `bits32` uses \ref SmallWEdgeId (20 bytes instead of 32), which
/// requires every vertex id to fit into 32 bits. The local filter-Boruvka reads the same enum for
/// the record it augments its input with, where `bits32` means \ref LocalWEdgeId (16 bytes instead
/// of 32) and narrows the edge ids as well, see \ref local_boruvka::use_small_augmented_edge.
/// `adaptive` picks the small record whenever the input allows.
enum class EdgeWidth : std::uint8_t { adaptive, bits32, bits64 };

/// @brief Largest vertex id occurring in \p edges, over all ranks. Considers both endpoints and
/// makes no assumption about the order of \p edges.
template <typename Edges, typename Comm>
auto global_max_vertex_id(Edges const& edges, Comm const& comm) -> VId {
    using namespace kamping;
    using EdgeType = std::ranges::range_value_t<Edges>;
    VId local_max  = 0;
    if (!edges.empty()) {
        auto const max_src = parlay::minmax_element(edges, SrcOrder<EdgeType>{}).second;
        auto const max_dst = parlay::minmax_element(edges, DstOrder<EdgeType>{}).second;
        local_max          = std::max(max_src->get_src(), max_dst->get_dst());
    }
    return comm.allreduce_single(send_buf(local_max), op(ops::max<>{}));
}

/// @brief Decides whether a run may use \ref SmallWEdgeId.
///
/// `bits32` is used only if this is large enough.
/// a configuration error and aborts rather than silently truncating vertex ids.
inline bool use_small_edge_type(EdgeWidth edge_width, VId max_vertex_id) {
    bool const fits = max_vertex_id <= edge_type_limits<SmallWEdgeId>::max_vertex_id;
    switch (edge_width) {
        case EdgeWidth::bits64:
            return false;
        case EdgeWidth::bits32:
            if (!fits) {
                spdlog::error(
                    "--edge-width=bits32 requested, but the largest vertex id {} exceeds the {} "
                    "representable in SmallWEdgeId",
                    max_vertex_id,
                    edge_type_limits<SmallWEdgeId>::max_vertex_id
                );
                std::abort();
            }
            return true;
        case EdgeWidth::adaptive:
            return fits;
    }
    return false;
}

/// @brief Records the edge width a run settled on, so measurements stay attributable.
inline void report_edge_width(bool uses_small_edge_type) {
    kamping::measurements::counter()
        .add("edge_width_bits", uses_small_edge_type ? 32 : 64, {kamping::measurements::GlobalAggregationMode::max});
}

/// @brief Decides how the global edge ids of a run are derived.
///
/// Packing the endpoints into the id needs both of them to fit into 32 bits, which only holds for
/// \ref SmallWEdgeId. As `--edge-width=adaptive` may legitimately settle on 64 bit vertex ids, a
/// packed request is not an error there but falls back to positional ids.
inline EdgeIdEncoding select_edge_id_encoding(EdgeIdEncoding requested, bool uses_small_edge_type) {
    if (requested == EdgeIdEncoding::packed_endpoints && !uses_small_edge_type) {
        spdlog::warn("packed edge ids require 32 bit vertex ids, falling back to positional edge ids");
        return EdgeIdEncoding::positional;
    }
    return requested;
}

/// @brief Records the edge id encoding a run settled on, so measurements stay attributable.
inline void report_edge_id_encoding(EdgeIdEncoding encoding) {
    kamping::measurements::counter().add("packed_edge_ids", encoding == EdgeIdEncoding::packed_endpoints ? 1 : 0);
}

} // namespace kamsta
