#pragma once

#include <optional>

#include <kamping/measurements/timer.hpp>

#include "kamsta/datastructures/distributed_vertex_locator.hpp"
#include "kamsta/datastructures/utils.hpp"
#include "kamsta/datastructures/vertex_compactification.hpp"
#include "kamsta/datastructures/vertex_locator.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/parallelism.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

/// @brief Allgathers the smallest and the largest edge of \param edges into a vertex locator.
///
/// Collective on the world communicator. The locator depends on \param edges through these two
/// edges only, so any two edge sets sharing them yield the same locator.
template <typename EdgeType>
auto make_vertex_locator(std::span<EdgeType const> edges) -> NeighborSplitVertexLocator {
    Edge min_edge{VID_UNDEFINED, VID_UNDEFINED};
    Edge max_edge{VID_UNDEFINED, VID_UNDEFINED};
    kamping::measurements::timer().synchronize_and_start("initialize_vertex_locator");
    if (!edges.empty()) {
        auto [min_it, max_it] = find_min_max(edges);
        KASSERT(min_it != edges.end());
        KASSERT(max_it != edges.end());
        min_edge = get_unweighted_edge(*min_it);
        max_edge = get_unweighted_edge(*max_it);
    }
    NeighborSplitVertexLocator locator{min_edge, max_edge, kamping::comm_world()};
    kamping::measurements::timer().stop_and_append();
    return locator;
}

template <typename EdgeTypeParam, bool compact_vertices>
class DistributedGraph {
public:
    using EdgeType           = EdgeTypeParam;
    using LocalVertexHandler = std::conditional_t<compact_vertices, CompactedLocalVertexStorage, TrivialVertexStorage>;
    DistributedGraph(DistributedGraph const&)                    = delete;
    DistributedGraph(DistributedGraph&&)                         = delete;
    auto operator=(DistributedGraph const&) -> DistributedGraph& = delete;
    auto operator=(DistributedGraph&&) -> DistributedGraph&      = delete;
    DistributedGraph(default_init_vector<EdgeTypeParam>&& edges);

    /// @brief Builds the graph over a subset of the rank's edges, which neither its vertex range nor
    /// its locator can be recovered from, so both are passed in.
    DistributedGraph(
        default_init_vector<EdgeTypeParam>&& edges, VertexRange vertex_range, NeighborSplitVertexLocator vertex_locator
    )
        requires(!compact_vertices);

    [[nodiscard]] auto local_n() const -> std::size_t;
    [[nodiscard]] auto is_local(VId v) const -> bool;
    [[nodiscard]] auto get_local_id(VId v) const -> LocalVId;
    [[nodiscard]] auto get_global_id(LocalVId v) const -> VId;

    auto               edges() const -> default_init_vector<EdgeType> const&;
    auto               edges() -> default_init_vector<EdgeType>&;
    [[nodiscard]] auto get_range() const -> VertexRange;
    auto               local_vertex_handler() const -> LocalVertexHandler const&;
    [[nodiscard]] auto vertex_locator() const -> NeighborSplitVertexLocator const&;
    [[nodiscard]] auto owns_min_vertex() const -> bool;
    [[nodiscard]] auto num_owned_vertices() const -> std::size_t;

    [[nodiscard]] auto num_owned_non_isolated_vertices() const -> std::size_t;

    friend auto operator<<(std::ostream& out, DistributedGraph<EdgeType, compact_vertices> const& graph)
        -> std::ostream& {
        out << "[" << graph.get_range().begin() << ", " << graph.get_range().end() << ")";
        out << " #edges=" << graph.edges_.size();
        return out;
    }

private:
    [[nodiscard]] auto compute_num_owned_non_isolated_vertices() const -> std::size_t;

    default_init_vector<EdgeType> edges_;
    LocalVertexHandler            local_vertex_handler_;
    NeighborSplitVertexLocator    vertex_locator_;
    // filled on first query; an edge-mutating API would reset it
    mutable std::optional<std::size_t> num_owned_non_isolated_vertices_;
};

template <typename EdgeTypeParam, bool compact_vertices>
inline DistributedGraph<EdgeTypeParam, compact_vertices>::DistributedGraph(default_init_vector<EdgeTypeParam>&& edges)
    : edges_{std::move(edges)},
      local_vertex_handler_{std::span<EdgeType const>{edges_}},
      vertex_locator_{make_vertex_locator(std::span<EdgeType const>{edges_})} {}

template <typename EdgeTypeParam, bool compact_vertices>
inline DistributedGraph<EdgeTypeParam, compact_vertices>::DistributedGraph(
    default_init_vector<EdgeTypeParam>&& edges, VertexRange vertex_range, NeighborSplitVertexLocator vertex_locator
)
    requires(!compact_vertices)
    : edges_{std::move(edges)},
      local_vertex_handler_{vertex_range},
      vertex_locator_{std::move(vertex_locator)} {}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::local_n() const -> std::size_t {
    return local_vertex_handler_.local_n();
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::is_local(VId v) const -> bool {
    return local_vertex_handler_.get_vertex_range().is_contained(v);
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::get_local_id(VId v) const -> LocalVId {
    return local_vertex_handler_.get_local_id(v);
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::get_global_id(LocalVId v) const -> VId {
    return local_vertex_handler_.get_global_id(v);
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::edges() const -> default_init_vector<EdgeType> const& {
    return edges_;
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::edges() -> default_init_vector<EdgeType>& {
    return edges_;
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::get_range() const -> VertexRange {
    return local_vertex_handler_.get_vertex_range();
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::local_vertex_handler() const
    -> LocalVertexHandler const& {
    return local_vertex_handler_;
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::vertex_locator() const
    -> NeighborSplitVertexLocator const& {
    return vertex_locator_;
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::owns_min_vertex() const -> bool {
    if (local_n() == 0) {
        return false;
    }
    VId min_vertex = get_range().begin();
    return kamping::world_rank_signed() == vertex_locator_.get_min_pe(min_vertex);
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::num_owned_vertices() const -> std::size_t {
    if (local_n() == 0) {
        return 0U;
    }
    if (owns_min_vertex()) {
        return local_n();
    }
    return local_n() - 1U;
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::num_owned_non_isolated_vertices() const -> std::size_t {
    if (!num_owned_non_isolated_vertices_) {
        num_owned_non_isolated_vertices_ = compute_num_owned_non_isolated_vertices();
    }
    return *num_owned_non_isolated_vertices_;
}

template <typename EdgeTypeParam, bool compact_vertices>
inline auto DistributedGraph<EdgeTypeParam, compact_vertices>::compute_num_owned_non_isolated_vertices() const
    -> std::size_t {
    if (local_n() == 0) {
        return 0U;
    }
    if constexpr (compact_vertices) {
        // the compact names enumerate the sources, so every local vertex carries an edge
        return local_n() - (owns_min_vertex() ? 0U : 1U);
    } else {
        auto const is_isolated = get_isolated_lookup_table(std::span<EdgeType const>{edges_}, get_range());
        KASSERT(is_isolated.size() == local_n());
        auto const num_isolated = parlay::count(is_isolated, std::uint8_t{1});
        // the range may begin at a vertex without edges, so the vertex shared with the preceding
        // rank is left to it only when it is counted here in the first place
        bool const leave_min_vertex_to_preceding_rank = !owns_min_vertex() && is_isolated.front() == 0U;
        return (local_n() - num_isolated) - (leave_min_vertex_to_preceding_rank ? 1U : 0U);
    }
}

} // namespace kamsta
