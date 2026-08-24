#pragma once

#include <ostream>
#include <utility>

#include <fmt/ostream.h>

#include "kamsta/definitions.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {

/// @brief The smallest record an mst edge can be added from: with packed endpoints the id already
/// carries them, and the weight is the only thing the id cannot express.
struct MstEdgeEntry {
    GlobalEdgeId global_id;
    Weight       weight;

    GlobalEdgeId get_edge_id() const {
        return global_id;
    }
    Weight get_weight() const {
        return weight;
    }

    friend std::ostream& operator<<(std::ostream& out, MstEdgeEntry const& entry) {
        return out << "(" << entry.global_id << ", " << entry.weight << ")";
    }
};

/// @brief Collects the MST edges found during a run.
///
/// With \c EdgeIdEncoding::positional an MST edge is represented by its global edge id, which the
/// caller has to resolve against the original edge array (see \ref RedistributeMstEdges). With
/// \c EdgeIdEncoding::packed_endpoints the id already carries the original endpoints, so the edge is
/// stored directly and no resolution is needed.
///
/// The encoding is only inspected here, so the algorithms filling this container stay agnostic of
/// how their edge ids were derived.
class MstEdges {
public:
    MstEdges() = default;
    explicit MstEdges(EdgeIdEncoding encoding) : encoding_{encoding} {}

    EdgeIdEncoding encoding() const {
        return encoding_;
    }

    /// @brief Whether the mst edges are stored as edges instead of as ids.
    bool stores_edges() const {
        return encoding_ == EdgeIdEncoding::packed_endpoints;
    }

    template <typename EdgeType>
    void add(EdgeType const& edge) {
        auto const id = edge.get_edge_id();
        if (stores_edges()) {
            edges_.emplace_back(unpack_src(id), unpack_dst(id), edge.get_weight());
        } else {
            ids_.push_back(id);
        }
    }

    /// @brief Adds those of \param candidates whose edge id is defined, keeping their order. The
    /// kept ones are packed straight into this container, so callers need no scratch buffer.
    ///
    /// parlay::pack reads its flags in both passes, so the delayed sequences below are evaluated
    /// twice - cheaper here than materializing them, as both only touch two fields.
    template <typename EdgeType>
    void add_defined(std::span<EdgeType const> candidates) {
        auto is_mst_edge = parlay::delayed_tabulate(candidates.size(), [&](std::size_t i) noexcept {
            return is_defined<GlobalEdgeId>(candidates[i].get_edge_id());
        });
        if (stores_edges()) {
            auto edges = parlay::delayed_tabulate(candidates.size(), [&](std::size_t i) noexcept {
                auto const id = candidates[i].get_edge_id();
                return WEdge{unpack_src(id), unpack_dst(id), candidates[i].get_weight()};
            });
            append_packed(edges_, edges, is_mst_edge);
        } else {
            auto ids = parlay::delayed_tabulate(candidates.size(), [&](std::size_t i) noexcept {
                return candidates[i].get_edge_id();
            });
            append_packed(ids_, ids, is_mst_edge);
        }
    }

    std::size_t size() const {
        return stores_edges() ? edges_.size() : ids_.size();
    }

    bool empty() const {
        return size() == 0u;
    }

    /// @brief The stored edges, in the container the result is reported in. Only non-empty for
    /// \c EdgeIdEncoding::packed_endpoints.
    std::vector<WEdge> edges_as_std_vector() const {
        return std::vector<WEdge>(edges_.begin(), edges_.end());
    }

    /// @brief The stored ids. Only non-empty for \c EdgeIdEncoding::positional.
    default_init_vector<GlobalEdgeId> const& ids() const {
        return ids_;
    }

    /// @brief The global edge ids of the collected mst edges, recomputed from the endpoints if the
    /// edges are stored directly. Used for the reporting/consistency checks, which only compare the
    /// ids of different runs against each other.
    default_init_vector<GlobalEdgeId> to_ids() const {
        if (!stores_edges()) {
            return ids_;
        }
        default_init_vector<GlobalEdgeId> ids(edges_.size());
        parallel_for(0u, ids.size(), [&](std::size_t i) {
            ids[i] = pack_endpoints(edges_[i].get_src(), edges_[i].get_dst());
        });
        return ids;
    }

private:
    /// @brief Appends the flagged elements of \param elements to \param container, growing it by an
    /// upper bound first and shrinking it back to the number of elements actually packed. Both
    /// containers are default initialized, so growing them touches no memory.
    template <typename Container, typename Elements, typename BoolSeq>
    static void append_packed(Container& container, Elements const& elements, BoolSeq const& flags) {
        std::size_t const offset = container.size();
        container.resize(offset + elements.size());
        auto const num_packed = parlay::pack_into_uninitialized(
            elements,
            flags,
            std::span{container}.subspan(offset)
        );
        container.resize(offset + num_packed);
    }

    EdgeIdEncoding                    encoding_ = EdgeIdEncoding::positional;
    default_init_vector<GlobalEdgeId> ids_;
    default_init_vector<WEdge>        edges_;
};

} // namespace kamsta

template <>
struct fmt::formatter<kamsta::MstEdgeEntry> : fmt::ostream_formatter {};
