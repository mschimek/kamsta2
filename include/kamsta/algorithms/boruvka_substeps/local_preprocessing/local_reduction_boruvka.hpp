#pragma once

#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include <kamping/measurements/timer.hpp>

namespace kamsta {

template <typename T> struct SwapStorage {
  template <typename F>
  SwapStorage(std::size_t size, F &&f)
      : primary_data(size), secondary_data(size) {
    parallel_for(0, primary_data.size(),
                 [&](size_t i) { primary_data[i] = f(i); });
  }

  void swap() { std::swap(primary_data, secondary_data); }
  T *get_primary_data() { return primary_data.data(); }
  T *get_secondary_data() { return secondary_data.data(); }
  default_init_vector<T> primary_data;
  default_init_vector<T> secondary_data;
};

template <typename EdgeType>
void compute_min_edges_cutedges(std::span<std::atomic<LocalEdgeId>> min_edges,
                                std::span<LocalEdgeId const> edge_ids,
                                std::span<EdgeType const> edges,
                                std::span<VId const> vertices) {
  parallel_for(0u, vertices.size(), [&](std::size_t i) {
    KASSERT(vertices[i] < min_edges.size());
    min_edges[vertices[i]].store(LOCAL_EDGEID_UNDEFINED,
                                 std::memory_order_relaxed);
  });

  // lexicographically compares edges with respect to (weight, dst vertex)
  // values
  auto comp = [](auto const &lhs, auto const &rhs) {
    auto const lhs_weight = lhs.get_weight();
    auto const rhs_weight = rhs.get_weight();
    if (lhs_weight == rhs_weight) {
      return lhs.get_dst() < rhs.get_dst();
    }
    return lhs_weight < rhs_weight;
  };

  // iterate over all edges in parallel and try to write edge e=(v,u) as min
  // edge for v if e has lower weight (or smaller u) than previous value.
  parallel_for(0u, edge_ids.size(), [&](std::size_t i) {
    KASSERT(edge_ids[i] < edges.size());
    auto const &cur_edge = edges[edge_ids[i]];
    auto &src_vertex_min_entry = min_edges[cur_edge.get_src()];
    atomic_op::write_min(src_vertex_min_entry,
                         static_cast<std::uint32_t>(edge_ids[i]), edges, comp,
                         LOCAL_EDGEID_UNDEFINED);

    // CHANGED
    auto &dst_vertex_min_entry = min_edges[cur_edge.get_src()];
    atomic_op::write_min(src_vertex_min_entry,
                         static_cast<std::uint32_t>(edge_ids[i]), edges, comp,
                         LOCAL_EDGEID_UNDEFINED);
  });
}

//template <typename EdgeType>
//inline void determine_mst_edges_cutedges(
//    std::size_t n,
//    std::span<std::atomic<LocalEdgeId> const> min_edge_local_idx,
//    std::span<EdgeType const> edges,
//    std::span<VId const> vertices, std::span<std::atomic<VId>> parents,
//    std::span<std::uint8_t> is_vertex_root,
//    std::span<std::uint8_t> is_vertex_exhausted,
//    std::span<GlobalEdgeId> mst_edges) {
//  std::size_t const v_begin = kamping::world_rank() * n / kamping::world_size();
//  std::size_t const v_end =
//      (kamping::world_rank() + 1) * n / kamping::world_size();
//
//  parallel_for(0, n, [&](size_t i) {
//    VId const src = vertices[i];
//    LocalEdgeId const edge_index = min_edge_local_idx[src].load();
//    if (!is_defined<LocalEdgeId>(edge_index)) {
//      // no more edges incident to v in this batch.
//      is_vertex_exhausted[src] = true;
//      is_vertex_root[i] = false;
//      mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
//    } else {
//      EdgeType const& min_edge = edges[edge_index];
//      const VId dst = static_cast<VId>(min_edge.get_src()) ^
//                    static_cast<VId>(min_edge.get_dst()) ^ src;
//      VId const dst_dst = min_edges[dst].get_dst();
//      // pick the lower endpoint as the root.
//      if (dst > src && src == dst_dst) {
//        parents[src].store(src, std::memory_order_relaxed);
//        is_vertex_root[i] = true;
//        mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
//      } else {
//        // v is satellite: hook onto u.
//        parents[src].store(dst, std::memory_order_relaxed);
//        is_vertex_root[i] = false;
//        if (v_begin <= i && i < v_end) {
//          mst_edges[i] = e.get_edge_id();
//        } else {
//          mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
//        }
//      }
//    }
//  });
//}
//
//template <typename EdgeType>
//auto boruvka_respecting_cutedges(
//    std::span<EdgeType> local_edges, VertexRange &vertex_range,
//    std::span<std::atomic<EdgeIdWeight>> min_cut_weight,
//    std::span<GlobalEdgeId> mst_edges_buffer) {
//
//  size_t m = local_edges.size();
//  size_t n = vertex_range.size();
//  [[maybe_unused]] size_t const m_initial = m;
//  [[maybe_unused]] size_t const n_initial = n;
//
//  kamping::comm_world().barrier();
//  // edge based buffers
//  default_init_vector<LocalEdgeId> local_edge_idxs_storage(m);
//  default_init_vector<LocalEdgeId> next_local_edge_idxs_storage(m);
//  parallel_init(local_edge_idxs_storage, [](std::size_t index) {
//    return static_cast<LocalEdgeId>(index);
//  });
//
//  // vertex based buffers
//  default_init_vector<VId> local_vertices_storage(n);
//  default_init_vector<VId> next_local_vertices_storage(n);
//  default_init_vector<std::atomic<LocalEdgeId>> min_incident_edge_storage(n);
//  default_init_vector<std::uint8_t> is_local_vertex_root_storage(n);
//  default_init_vector<GlobalEdgeId> potential_mst_edge_storage(n);
//  // global vertex based buffers, i.e. buffers which are indexed by e=(u,v) u
//  // and not some local index in [0, n_i') in round i
//  default_init_vector<std::atomic<VId>> parents_storage(n);
//  default_init_vector<std::uint8_t> is_vertex_exhausted_storage(n);
//
//  parallel_init(local_vertices_storage,
//                [](std::size_t index) { return index; });
//  parallel_init(is_local_vertex_root_storage,
//                [](std::size_t) { return false; });
//  parallel_init(potential_mst_edge_storage,
//                [](std::size_t) { return LOCAL_EDGEID_UNDEFINED; });
//  parallel_for(0u, n, [&](std::size_t i) {
//    parents_storage[i].store(i, std::memory_order_relaxed);
//  });
//  parallel_init(is_vertex_exhausted_storage, [](std::size_t) { return false; });
//
//  auto org_mst_edges = mst_edges_buffer;
//
//  // Stores edge indices that join the MinimumSpanningForest.
//  size_t num_computed_mst_edges = 0;
//  [[maybe_unused]] size_t round = 0;
//
//  while (n > 0) {
//    std::span local_vertices{local_vertices_storage.begin(), n};
//    std::span local_edge_idxs{local_edge_idxs_storage.begin(), m};
//    std::span min_incident_edges{min_incident_edge_storage};
//    std::span is_local_vertex_root{is_local_vertex_root_storage};
//    std::span is_vertex_exhausted{is_vertex_exhausted_storage};
//    std::span potential_mst_edges{potential_mst_edge_storage.begin(), n};
//    std::span cur_mst_edges_buffer = mst_edges_buffer.subspan(
//        num_computed_mst_edges); // advance begin of free slots for new MST
//                                 // edges
//    compute_min_edges_cutedges<EdgeType>(min_incident_edges, local_edge_idxs,
//                                         local_edges, local_vertices);
//    determine_mst_edges_cutedges(n, std::span{global_min_incident_edge},
//                                 local_vertices, std::span{parents_storage},
//                                 is_local_vertex_root, is_vertex_exhausted,
//                                 potential_mst_edges);
//  }
//}

} // namespace kamsta
