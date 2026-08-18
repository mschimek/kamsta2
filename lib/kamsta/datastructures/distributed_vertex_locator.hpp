#pragma once

#include <algorithm>
#include <numeric>

#include <kamping/collectives/allgather.hpp>
#include <kamping/communicator.hpp>
#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>

#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {

/**
 * @brief Retrieval data structure for locating the owner of an edge/vertex.
 * This data structure can handle a distributed graph where the edge array is globally sorted but the neighborhood of a
 * vertex might be split between PEs.
 * For that it allgathers from each PEs (min_edge, max_edge). Then it performs a binary search to locate a requested
 * edge (vertex).
 * Note exchange only max_edge does not seem to be sufficient (at least not for duplicate edges):
 * PE i      PE i + 1
 * 0  1    | 1 2 2 3  |
 * 10 2    | 2 1 1 2  |
 * Collecting only max_edge, we cannot determine the max_pe of (1,2), however this could be resolved with pairwise
 * communication ...
 * */
struct NeighborSplitVertexLocator {
    struct EdgeInterval {
        Edge min_edge_;
        Edge max_edge_;
        PEID rank_;
        EdgeInterval() = default;
        EdgeInterval(Edge min_edge, Edge max_edge, PEID rank) : min_edge_(min_edge), max_edge_(max_edge), rank_{rank} {}
        bool is_empty() const {
            return !is_defined(min_edge_.get_src());
        }
        friend std::ostream& operator<<(std::ostream& out, EdgeInterval const& interval) {
            return out << "[" << interval.min_edge_ << " - " << interval.max_edge_ << "]";
        }
    };

    NeighborSplitVertexLocator() = default;
    NeighborSplitVertexLocator(Edge min_edge, Edge max_edge, kamping::Communicator<> const& comm)
        : v_min_{min_edge.get_src()},
          v_max_{max_edge.get_src()},
          rank_{comm.rank_signed()} {
        using namespace kamping;
        edge_intervals_           = comm.allgather(send_buf(EdgeInterval{min_edge, max_edge, rank_}));
        non_empty_edge_intervals_ = edge_intervals_;
        auto it                   = std::remove_if(
            non_empty_edge_intervals_.begin(),
            non_empty_edge_intervals_.end(),
            [](auto const& interval) { return interval.is_empty(); }
        );
        non_empty_edge_intervals_.erase(it, non_empty_edge_intervals_.end());
        if (comm.is_root()) {
            SPDLOG_DEBUG(fmt::runtime("edge intervals: {}"), non_empty_edge_intervals_);
        }
    }

    VId get_v_max(PEID pe) const {
        return edge_intervals_[static_cast<std::size_t>(pe)].max_edge_.get_src();
    }

    VId get_v_min(PEID pe) const {
        return edge_intervals_[static_cast<std::size_t>(pe)].min_edge_.get_src();
    }

    bool is_vertex_split(VId v) const {
        return get_min_pe(v) != get_max_pe(v);
    }

    PEID get_min_pe(Edge const& edge) const {
        auto const rank = get_min_pe_impl(edge);
        KASSERT(
            !(edge < edge_intervals_[static_cast<std::size_t>(rank)].min_edge_),
            "Requested edge " << edge << " does not exist."
        );
        KASSERT(
            !(edge_intervals_[static_cast<std::size_t>(rank)].max_edge_ < edge),
            "Requested edge " << edge << " does not exist."
        );
        return rank;
    }

    PEID get_min_pe(VId const& v) const {
        return get_min_pe_impl(Edge{v, 0});
    }

    PEID get_max_pe(Edge const& edge) const {
        auto const rank = get_max_pe_impl(edge);
        KASSERT(
            !(edge < edge_intervals_[static_cast<std::size_t>(rank)].min_edge_),
            "Requested edge " << edge << " does not exist."
        );
        KASSERT(
            !(edge_intervals_[static_cast<std::size_t>(rank)].max_edge_ < edge),
            "Requested edge " << edge << " does not exist."
        );
        return rank;
    }

    PEID get_max_pe(VId const& v) const {
        return get_max_pe_impl(Edge{v, VID_MAX});
    }

private:
    PEID get_min_pe_impl(Edge const& edge) const {
        // returns first iterator where comp(*it, edge) is false, i.e., first PE i for which edge <= i.max_edge
        auto const it = std::lower_bound(
            non_empty_edge_intervals_.begin(),
            non_empty_edge_intervals_.end(),
            edge,
            [](EdgeInterval const& interval, Edge const& edge_internal) { return interval.max_edge_ < edge_internal; }
        );
        KASSERT(it != non_empty_edge_intervals_.end(), "Requested edge " << edge << " could not be located.");
        return it->rank_;
    }
    PEID get_max_pe_impl(Edge const& edge) const {
        // returns first iterator where comp(edge, *it) is true, i.e., first PE i for which edge < i.min_edge
        auto const it = std::upper_bound(
            non_empty_edge_intervals_.begin(),
            non_empty_edge_intervals_.end(),
            edge,
            [](Edge const& edge_arg, EdgeInterval const& interval) { return edge_arg < interval.min_edge_; }
        );
        auto const prev_it = std::prev(it, 1);
        KASSERT(prev_it >= non_empty_edge_intervals_.begin());
        return prev_it->rank_;
    }

private:
    std::vector<EdgeInterval> non_empty_edge_intervals_;
    std::vector<EdgeInterval> edge_intervals_;
    VId                       v_min_;
    VId                       v_max_;
    PEID                      rank_;

    friend std::ostream& operator<<(std::ostream& out, NeighborSplitVertexLocator const& locator) {
        auto const local_interval = locator.edge_intervals_[static_cast<std::size_t>(locator.rank_)];
        bool const is_v_min_split = locator.is_vertex_split(locator.get_v_min(locator.rank_));
        bool const is_v_max_split = locator.is_vertex_split(locator.get_v_max(locator.rank_));
        out << "[" << local_interval.min_edge_ << ", " << local_interval.max_edge_
            << "]  v_min_split=" << is_v_min_split << " v_max_split=" << is_v_max_split;
        return out;
    }
};

/// @brief \ref owned_vertices for a range whose boundary vertices are already known to be shared or
/// not, e.g. because the range is the result of a renaming and no locator describes it yet.
inline auto owned_vertices(VertexRange range, bool shares_min_vertex, bool shares_max_vertex) -> VertexRange {
    if (range.size() == 0u) {
        return range;
    }
    VId const begin = range.begin() + (shares_min_vertex ? 1u : 0u);
    VId const end   = range.end() - (shares_max_vertex ? 1u : 0u);
    // a single vertex shared in both directions leaves nothing
    return VertexRange{begin, std::max(begin, end)};
}

/// @brief The vertices of \param range that this rank does not share with another one, i.e. those
/// whose incident edges it holds in full.
///
/// Only the boundary vertices of a range can be split, as the edge array is globally sorted.
inline auto owned_vertices(VertexRange range, NeighborSplitVertexLocator const& locator) -> VertexRange {
    if (range.size() == 0u) {
        return range;
    }
    return owned_vertices(range, locator.is_vertex_split(range.begin()), locator.is_vertex_split(range.end() - 1u));
}

} // namespace kamsta

template <>
struct fmt::formatter<kamsta::NeighborSplitVertexLocator> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::NeighborSplitVertexLocator::EdgeInterval> : fmt::ostream_formatter {};
