#pragma once

#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {
namespace local_boruvka {
class BoruvkaResult {
public:
  BoruvkaResult(std::size_t max_size) : size_{0u}, storage_(max_size) {}
  void commit(std::size_t increment) { size_ += increment; }
  std::size_t size() const { return size_; }
  std::span<GlobalEdgeId> committed_span() {
    return std::span{storage_}.first(size_);
  }
  std::span<GlobalEdgeId> remaining_span() {
    return std::span{storage_}.subspan(size_);
  }
  auto &underlying_storage() { return storage_; }

private:
  std::size_t size_;
  default_init_vector<GlobalEdgeId> storage_;
};

class LocalBoruvkaData {
public:
  LocalBoruvkaData(std::size_t n, VertexRange vertex_range,
                   std::span<std::atomic<VId>> parents,
                   std::span<std::atomic<EdgeIdWeight>> min_cut_weights)
      : initial_n_{n}, vertex_range_{vertex_range}, parents_{parents},
        min_cut_weights_{min_cut_weights}, active_vertices_(n),
        next_active_vertices_(n), min_incident_edge_(n), is_vertex_root_(n),
        potential_mst_edge_(n), is_vertex_exhausted_(n) {
    KASSERT(parents.size() >= n);
    parallel_for(0u, n, [&](std::size_t index) {
      parents[index].store(index + vertex_range.begin(),
                           std::memory_order_relaxed);
    });
    parallel_init(active_vertices_, [&](std::size_t index) {
      return index + vertex_range.begin();
    });
    parallel_init(is_vertex_root_,
                  [](std::size_t) { return static_cast<std::uint8_t>(false); });
    parallel_init(is_vertex_exhausted_,
                  [](std::size_t) { return static_cast<std::uint8_t>(false); });
    parallel_init(potential_mst_edge_,
                  [](std::size_t) { return LOCAL_EDGEID_UNDEFINED; });
  }
  /// @brief For a Boruvka that does not respect cut edges and hence has no cut weights to track.
  LocalBoruvkaData(std::size_t n, VertexRange vertex_range,
                   std::span<std::atomic<VId>> parents)
      : LocalBoruvkaData(n, vertex_range, parents, {}) {}

  auto active_vertices(std::size_t n_iteration) {
    KASSERT(n_iteration <= initial_n_);
    return std::span(active_vertices_.begin(), n_iteration);
  }
  auto next_active_vertices(std::size_t n_iteration) {
    KASSERT(n_iteration <= initial_n_);
    return std::span(next_active_vertices_.begin(), n_iteration);
  }
  auto min_incident_edges() { return std::span(min_incident_edge_); }
  auto potential_mst_edges(std::size_t n_iteration) {
    KASSERT(n_iteration <= initial_n_);
    return std::span(potential_mst_edge_.begin(), n_iteration);
  }
  auto is_vertex_root(std::size_t n_iteration) {
    KASSERT(n_iteration <= initial_n_);
    return std::span(is_vertex_root_.begin(), n_iteration);
  }
  auto is_vertex_exhausted() { return std::span(is_vertex_exhausted_); }
  auto parents() { return parents_; }
  auto min_cut_weights() { return min_cut_weights_; }

  void swap_active_vertices() {
    std::swap(active_vertices_, next_active_vertices_);
  }
  std::size_t get_initial_n() const { return initial_n_; }
  void reset() {
    parallel_init(active_vertices_, [&](std::size_t index) {
      return index + vertex_range_.begin();
    });
    //parallel_init(is_vertex_root_,
    //              [](std::size_t) { return static_cast<std::uint8_t>(false); });
    //parallel_init(is_vertex_exhausted_,
    //              [](std::size_t) { return static_cast<std::uint8_t>(false); });
    parallel_init(potential_mst_edge_,
                  [](std::size_t) { return LOCAL_EDGEID_UNDEFINED; });
  }

private:
  std::size_t initial_n_;
  VertexRange vertex_range_;
  std::span<std::atomic<VId>> parents_;
  std::span<std::atomic<EdgeIdWeight>> min_cut_weights_;
  // data buffers only relevant for the current boruvka iteration
  default_init_vector<VId> active_vertices_;
  default_init_vector<VId> next_active_vertices_;

  default_init_vector<std::atomic<LocalEdgeId>> min_incident_edge_;
  default_init_vector<std::uint8_t> is_vertex_root_;
  default_init_vector<GlobalEdgeId> potential_mst_edge_;
  // global vertex based buffers, i.e. buffers which are indexed by e=(u,v) u
  // and not some local index in [0, n_i') in boruvka iteration i
  default_init_vector<std::uint8_t> is_vertex_exhausted_;
};

template <typename EdgeType> class EdgeData {
public:
  EdgeData(std::span<EdgeType> edges)
      : edges_{edges}, edge_idxs_(edges.size()), next_edge_idxs_(edges.size()) {
    parallel_init(edge_idxs_, [](std::size_t index) {
      return static_cast<LocalEdgeId>(index);
    });
  }
  auto edges() { return edges_; }
  auto edge_idxs(std::size_t m_iteration) {
    KASSERT(m_iteration <= edge_idxs_.size());
    return std::span(edge_idxs_.begin(), m_iteration);
  }
  auto next_edge_idxs(std::size_t m_iteration) {
    KASSERT(m_iteration <= next_edge_idxs_.size());
    return std::span(next_edge_idxs_.begin(), m_iteration);
  }
  void swap_edge_idxs() { std::swap(edge_idxs_, next_edge_idxs_); }
  std::size_t get_initial_m() const { return edges_.size(); }

private:
  std::span<EdgeType> edges_;
  default_init_vector<LocalEdgeId> edge_idxs_;
  default_init_vector<LocalEdgeId> next_edge_idxs_;
};
template <typename EdgeType> class OwningEdgeData {
public:
  OwningEdgeData(default_init_vector<EdgeType> edges)
      : edges_{std::move(edges)}, edge_idxs_(edges_.size()),
        next_edge_idxs_(edges_.size()) {
    parallel_init(edge_idxs_, [](std::size_t index) {
      return static_cast<LocalEdgeId>(index);
    });
  }
  auto edges() { return std::span(edges_); }
  auto edge_idxs(std::size_t m_iteration) {
    KASSERT(m_iteration <= edge_idxs_.size());
    return std::span(edge_idxs_.begin(), m_iteration);
  }
  auto next_edge_idxs(std::size_t m_iteration) {
    KASSERT(m_iteration <= next_edge_idxs_.size());
    return std::span(next_edge_idxs_.begin(), m_iteration);
  }
  void swap_edge_idxs() { std::swap(edge_idxs_, next_edge_idxs_); }
  std::size_t get_initial_m() const { return edges_.size(); }

private:
  default_init_vector<EdgeType> edges_;
  default_init_vector<LocalEdgeId> edge_idxs_;
  default_init_vector<LocalEdgeId> next_edge_idxs_;
};
} // namespace local_boruvka

} // namespace kamsta
