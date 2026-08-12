#pragma once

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
NeighborSplitVertexLocator make_vertex_locator(std::span<EdgeType const> edges) {
  Edge min_edge{VID_UNDEFINED, VID_UNDEFINED};
  Edge max_edge{VID_UNDEFINED, VID_UNDEFINED};
  kamping::measurements::timer().synchronize_and_start(
      "initialize_vertex_locator");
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
  using EdgeType = EdgeTypeParam;
  using LocalVertexHandler =
      std::conditional_t<compact_vertices, CompactedLocalVertexStorage,
                         TrivialVertexStorage>;
  DistributedGraph(default_init_vector<EdgeTypeParam> &&edges)
      : edges_{std::move(edges)},
        local_vertex_handler_{std::span<EdgeType const>{edges_}},
        vertex_locator_{
            make_vertex_locator(std::span<EdgeType const>{edges_})} {}

  /// @brief Builds the graph over a subset of the rank's edges, which neither its vertex range nor
  /// its locator can be recovered from, so both are passed in.
  DistributedGraph(default_init_vector<EdgeTypeParam> &&edges,
                   VertexRange vertex_range,
                   NeighborSplitVertexLocator vertex_locator)
    requires(!compact_vertices)
      : edges_{std::move(edges)}, local_vertex_handler_{vertex_range},
        vertex_locator_{std::move(vertex_locator)} {}
  std::size_t local_n() const { return local_vertex_handler_.local_n(); }

  bool is_local(VId v) const {
    return local_vertex_handler_.get_vertex_range().is_contained(v);
  }

  LocalVId get_local_id(VId v) const {
    return local_vertex_handler_.get_local_id(v);
  }

  VId get_global_id(LocalVId v) const {
    return local_vertex_handler_.get_global_id(v);
  }

  default_init_vector<EdgeType> const &edges() const { return edges_; }

  default_init_vector<EdgeType> &edges() { return edges_; }

  VertexRange get_range() const {
    return local_vertex_handler_.get_vertex_range();
  }

  LocalVertexHandler const& local_vertex_handler() const {
      return local_vertex_handler_;
  }

  NeighborSplitVertexLocator const &vertex_locator() const {
    return vertex_locator_;
  }

  bool owns_min_vertex() const {
    if (local_n() == 0) {
      return false;
    }
    VId min_vertex = get_range().begin();
    return kamping::world_rank_signed() ==
           vertex_locator_.get_min_pe(min_vertex);
  }

  std::size_t num_owned_vertices() const {
    if (local_n() == 0) {
      return 0u;
    }
    if (owns_min_vertex()) {
      return local_n();
    }
    return local_n() - 1u;
  }

  friend std::ostream &
  operator<<(std::ostream &out,
             DistributedGraph<EdgeType, compact_vertices> const &graph) {
    out << "[" << graph.get_range().begin() << ", " << graph.get_range().end()
        << ")";
    out << " #edges=" << graph.edges_.size();
    return out;
  }

private:
  default_init_vector<EdgeType> edges_;
  LocalVertexHandler local_vertex_handler_;
  std::size_t num_local_vertices_;
  NeighborSplitVertexLocator vertex_locator_;
};
} // namespace kamsta
