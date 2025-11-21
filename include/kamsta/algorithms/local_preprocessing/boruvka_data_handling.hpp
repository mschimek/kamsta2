#pragma once

#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {
namespace local_boruvka {
class LocalBoruvkaData {
public:
  LocalBoruvkaData(std::size_t n, VertexRange vertex_range,
                   std::span<std::atomic<VId>> parents,
                   std::span<std::atomic<EdgeIdWeight>> min_cut_weights)
      : initial_n_{n}, parents_{parents}, min_cut_weights_{min_cut_weights},
        active_vertices_(n), next_active_vertices_(n), min_incident_edge_(n),
        is_vertex_root_(n), potential_mst_edge_(n), is_vertex_exhausted_(n),
        mst_edge_buffer_(n) {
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
  std::span<GlobalEdgeId> mst_edge_buffer_by_offset(std::size_t offset) {
    return std::span(mst_edge_buffer_).subspan(offset);
  }
  auto &mst_edge_buffer() { return mst_edge_buffer_; }
  void swap_active_vertices() {
    std::swap(active_vertices_, next_active_vertices_);
  }
  std::size_t get_initial_n() const { return initial_n_; }

private:
  std::size_t initial_n_;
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
  default_init_vector<GlobalEdgeId> mst_edge_buffer_;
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
} // namespace local_boruvka

} // namespace kamsta
