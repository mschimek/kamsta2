#pragma once

#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/utils/utils.hpp"
#include <kamping/measurements/timer.hpp>


#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace kamsta {

namespace min_cut_weight {
template <typename Comp>
void write_min(std::atomic<EdgeIdWeight> &a, EdgeIdWeight const &new_a,
               Comp &&comp = Comp{}) {
  static_assert(std::atomic<EdgeIdWeight>::is_always_lock_free);
  auto curr = a.load();
  while (comp(new_a, curr) &&
         !a.compare_exchange_weak(curr, new_a, std::memory_order_relaxed)) {
  }
}
} // namespace min_cut_weight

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

template <typename EdgeType, typename NormalizeVertex>
void compute_min_edges_cutedges(std::span<std::atomic<LocalEdgeId>> min_edges,
                                std::span<LocalEdgeId const> edge_ids,
                                std::span<EdgeType const> edges,
                                std::span<VId const> vertices,
                                NormalizeVertex &&normalize_vertex) {
  parallel_for(0u, vertices.size(), [&](std::size_t i) {
    VId const normalized_v = normalize_vertex(vertices[i]);
    KASSERT(normalized_v < min_edges.size());
    min_edges[normalized_v].store(LOCAL_EDGEID_UNDEFINED,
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
    auto &src_vertex_min_entry =
        min_edges[normalize_vertex(cur_edge.get_src())];
    atomic_op::write_min(src_vertex_min_entry,
                         static_cast<std::uint32_t>(edge_ids[i]), edges, comp,
                         LOCAL_EDGEID_UNDEFINED);

    // CHANGED
    auto &dst_vertex_min_entry =
        min_edges[normalize_vertex(cur_edge.get_dst())];
    atomic_op::write_min(dst_vertex_min_entry,
                         static_cast<std::uint32_t>(edge_ids[i]), edges, comp,
                         LOCAL_EDGEID_UNDEFINED);
  });
}

/**
 * @brief Determine MST edges in a Borůvka step with cut-edge awareness and
 *        perform local contractions by hooking the smaller endpoint onto the
 * greater one.
 *
 * For each vertex v in the current local Borůvka graph, this function selects 
 * ts minimal incident local edge and decides whether to hook v to another
 * vertex or keep it as a root. The decision also accounts for the minimal
 * cut-edge weight of both endpoints to avoid premature local contractions that
 * could exclude globally optimal connections.
 *
 * Hooking rule:
 *   parent[smaller_endpoint(e)] = parent[greater_endpoint(e)]
 *
 * Processing cases:
 *   1. No local edges remain -> mark vertex as exhausted and inactive.
 *   2. Minimal local edge exists:
 *      a) If heavier than v's cut edge weight -> v remains root candidate but
 * is inactive. b) If heavier than u's cut edge weight (other endpoint) but not
 * v's -> hook v onto u. c) Normal Boruvka handling (both cut edges heavier) ->
 * hook higher ID enpoint onto lower-ID endpoint
 *
 * @tparam EdgeType         Edge representation type. Must provide get_src(),
 *                          get_dst(), and get_weight().
 * @tparam NormalizeVertex  Functor type mapping a vertex ID to a normalized
 *                          local index in [0..n'), where n' is the initial
 * graph size.
 *
 * @param vertices           IN : Global IDs of still-active vertices.
 * @param edges              IN : Local edges of the current Borůvka graph.
 * @param min_edge_index     IN : For each vertex v in @p vertices[0..n),
 * contains the index of the minimal-weight incident edge in @p edges.
 * @param min_cut_weights    IN : For each vertex v in @p vertices[0..n), the
 * minimal cut-edge weight. Requires vertex normalization.
 * @param parents            OUT: Hooking information across Borůvka iterations.
 *                                Requires vertex normalization.
 * @param remains_active     OUT: Flags indicating whether each vertex remains
 * active in the next Borůvka round.
 * @param is_vertex_exhausted OUT: Flags indicating whether a vertex has become
 * isolated and should be skipped in further iterations (except in filtering
 * approaches).
 * @param mst_edges          OUT: For each vertex v in @p vertices[0..n), the
 * MST edge ID selected if v is hooked onto another vertex by contracting this
 * edge. Undefined if no such edge is selected.
 * @param normalize_vertex   IN : Functor mapping vertex IDs to normalized
 * indices for array access.
 */
template <typename EdgeType, typename NormalizeVertex>
inline void determine_mst_edges_cutedges(
    std::span<VId const> vertices, std::span<EdgeType const> edges,
    std::span<std::atomic<LocalEdgeId> const> min_edge_index,
    std::span<std::atomic<EdgeIdWeight> const> min_cut_weights,
    std::span<std::atomic<VId>> parents, std::span<std::uint8_t> remains_active,
    std::span<std::uint8_t> is_vertex_exhausted,
    std::span<GlobalEdgeId> mst_edges, NormalizeVertex &&normalize_vertex) {

  parallel_for(0, vertices.size(), [&](size_t i) {
    VId const v = vertices[i];
    LocalEdgeId const min_edge_index_v =
        min_edge_index[normalize_vertex(v)].load(std::memory_order_relaxed);
    if (!is_defined<LocalEdgeId>(min_edge_index_v)) {
      // Case 1: no more edges incident to v
      is_vertex_exhausted[normalize_vertex(v)] = true;
      remains_active[i] = false;
      mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
      return;
    }

    // Case 2: we have edges incident to v and therefore also a minimal one
    EdgeType const &min_edge = edges[min_edge_index_v];
    // e = {v,u} is the minimal (undirected) edge incident to v but could be
    // represented by (u,v)
    const VId u = static_cast<VId>(min_edge.get_src()) ^
                  static_cast<VId>(min_edge.get_dst()) ^ v;
    // check min cut weight properties
    auto is_min_edge_heavier_than_cut = [&](VId vertex) {
      Weight const cut_weight = min_cut_weights[normalize_vertex(vertex)]
                                    .load(std::memory_order_relaxed)
                                    .weight;
      return min_edge.get_weight() > cut_weight;
    };

    if (is_min_edge_heavier_than_cut(v)) {
      // Case 2a) min local edge heavier than min cut edge -> v cannot be hooked
      // on another vertex, e.g.:
      // |       |
      // 3       ?
      // --------- (cut ~ PE boundary)
      // |       |
      // v - 4 - u (min-edge)
      remains_active[i] = false; // v can still be the "root" but new vertices
                                 // hooked on v cannot add new local edges to v
                                 // that are lighter than its minimal cut edge.
      mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
      return;
    }
    if (is_min_edge_heavier_than_cut(u)) {
      // Case 2b) min local edge heavier than u's min cut edge, but
      // lighter/equal to v's min cut edge -> v must be hooked on u, e.g.:
      // |       |
      // 4       3
      // --------- (cut ~ PE boundary)
      // |       |
      // v - 4 - u (min-edge)
      parents[normalize_vertex(v)] = u;
      remains_active[i] = false;
      mst_edges[i] = min_edge.get_global_id();
      return;
    }

    // Case 2c) normal boruvka handling: cuts are heavier and do not have to be
    // taken into consideration
    if (u > v && min_edge_index_v == min_edge_index[normalize_vertex(u)].load(
                                         std::memory_order_relaxed)) {
      // break ties in case of pseudo-case root (lower endpoint is chosen)
      // u will be hooked on v as v is smaller endpoint (when processing u in
      // the overall loop), e.g.: |       |
      // >=4     >=4  all local edges
      // |       |
      // v - 4 - u - >=4 -
      parents[normalize_vertex(v)].store(v, std::memory_order_relaxed);
      remains_active[i] = true;
      mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
    } else {
      // v is satellite: hook onto u.
      parents[normalize_vertex(v)].store(u, std::memory_order_relaxed);
      remains_active[i] = false;
      mst_edges[i] = min_edge.get_global_id();
    }
  });
}

inline std::size_t
add_mst_edges_cutedges(std::span<GlobalEdgeId const> potential_mst_edges,
                       std::span<GlobalEdgeId> mst_edges) {
  return parlay::filter_into_uninitialized(
      potential_mst_edges, mst_edges,
      [](GlobalEdgeId id) { return is_defined<GlobalEdgeId>(id); });
}

template <typename NormalizeVertex>
void update_parents_and_cut_weights(
    std::span<VId const> vertices, std::span<std::atomic<VId>> parents,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights,
    NormalizeVertex &&normalize_vertex) {

  // update parents
  parallel_for(0, vertices.size(), [&](std::size_t i) {
    VId const v = vertices[i];
    VId const normalized_v = normalize_vertex(v);
    while (parents[normalized_v] !=
           parents[normalize_vertex(parents[normalized_v])]) {
      parents[normalized_v] =
          parents[normalize_vertex(parents[normalized_v])].load();
    }
  });

  // update min cut weights
  const auto comp = [](const EdgeIdWeight &lhs, const EdgeIdWeight &rhs) {
    return std::tie(lhs.weight, lhs.edge_id) <
           std::tie(rhs.weight, rhs.edge_id);
  };
  parallel_for(0, vertices.size(), [&](size_t i) {
    const VId normalized_v = normalize_vertex(vertices[i]);
    const VId normalized_parent_v = normalize_vertex(parents[normalized_v]);
    const EdgeIdWeight id_weight{min_cut_weights[normalized_v].load()};
    min_cut_weight::write_min(min_cut_weights[normalized_parent_v], id_weight,
                              comp);
  });
}

template <typename NormalizeVertex>
void update_parents(std::span<std::atomic<VId>> parents,
                    NormalizeVertex &&normalize_vertex) {

  parallel_for(0, parents.size(), [&](std::size_t i) {
    while (parents[i] != parents[normalize_vertex(parents[i])]) {
      parents[i] = parents[normalize_vertex(parents[i])].load();
    }
  });
}

template <typename Vertices>
std::size_t remove_non_root_vertices_cutedges(
    std::size_t n, Vertices &vertices, Vertices &next_vertices,
    std::span<std::uint8_t const> is_vertex_root) {
  n = parlay::pack_into_uninitialized(std::span{vertices.begin(), n},
                                      is_vertex_root, std::span{next_vertices});
  std::swap(vertices, next_vertices);
  return n;
}

template <typename EdgeType, typename NormalizeVertex>
void relabel_edges_cutedges(std::span<LocalEdgeId> local_edge_index,
                            std::span<EdgeType> edges,
                            std::span<std::atomic<VId> const> parents,
                            NormalizeVertex &&normalize_vertex) {
  parallel_for(0, local_edge_index.size(), [&](size_t i) {
    size_t edge_index = local_edge_index[i];
    KASSERT(edge_index < edges.size());
    auto &edge = edges[edge_index];
    VId const u = normalize_vertex(static_cast<VId>(edge.get_src()));
    VId const v = normalize_vertex(static_cast<VId>(edge.get_dst()));
    KASSERT(u < parents.size());
    KASSERT(v < parents.size());
    VId const pu = parents[u].load(std::memory_order_relaxed);
    VId const pv = parents[v].load(std::memory_order_relaxed);
    if (u != pu || v != pv) {
      edge.set_src(pu);
      edge.set_dst(pv);
    }
    if (pu == pv) {
      local_edge_index[i] = set_bit(local_edge_index[i], 0);
      // filtered out self loops
    }
  });
}

template <typename EdgeIds>
std::size_t remove_self_loops_cutedges(std::size_t m, EdgeIds &edge_ids,
                                       EdgeIds &next_edge_ids) {
  auto is_not_self_loop = [&](size_t i) {
    return !(is_bit_set(edge_ids[i], 0));
  };
  auto self_loop_input =
      parlay::delayed_seq<bool>(edge_ids.size(), is_not_self_loop);

  m = parlay::pack_into_uninitialized(std::span{edge_ids.begin(), m},
                                      self_loop_input, next_edge_ids);
  std::swap(edge_ids, next_edge_ids);
  return m;
}

template <typename EdgeType>
default_init_vector<GlobalEdgeId> boruvka_respecting_cutedges(
    std::span<EdgeType> local_edges, VertexRange const &vertex_range,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights,
    std::span<std::atomic<VId>> parents) {

  size_t m = local_edges.size();
  size_t n = vertex_range.size();
  [[maybe_unused]] size_t const m_initial = m;
  [[maybe_unused]] size_t const n_initial = n;

  kamping::comm_world().barrier();
  // edge based buffers
  default_init_vector<LocalEdgeId> local_edge_idxs_storage(m);
  default_init_vector<LocalEdgeId> next_local_edge_idxs_storage(m);
  parallel_init(local_edge_idxs_storage, [](std::size_t index) {
    return static_cast<LocalEdgeId>(index);
  });

  // vertex based buffers
  default_init_vector<VId> local_vertices_storage(n);
  default_init_vector<VId> next_local_vertices_storage(n);
  default_init_vector<std::atomic<LocalEdgeId>> min_incident_edge_storage(n);
  default_init_vector<std::uint8_t> is_local_vertex_root_storage(n);
  default_init_vector<GlobalEdgeId> potential_mst_edge_storage(n);
  // global vertex based buffers, i.e. buffers which are indexed by e=(u,v) u
  // and not some local index in [0, n_i') in round i
  default_init_vector<std::uint8_t> is_vertex_exhausted_storage(n);

  parallel_init(local_vertices_storage, [&](std::size_t index) {
    return index + vertex_range.begin();
  });
  parallel_init(is_local_vertex_root_storage,
                [](std::size_t) { return false; });
  parallel_init(potential_mst_edge_storage,
                [](std::size_t) { return LOCAL_EDGEID_UNDEFINED; });
  KASSERT(parents.size() >= n);
  parallel_for(0u, n, [&](std::size_t index) {
    parents[index].store(index + vertex_range.begin(),
                         std::memory_order_relaxed);
  });
  parallel_init(is_vertex_exhausted_storage, [](std::size_t) { return false; });

  // Stores edge indices that join the MinimumSpanningForest.
  default_init_vector<GlobalEdgeId> mst_edges_storage(n);
  std::span<GlobalEdgeId> mst_edges_buffer{mst_edges_storage};
  size_t num_computed_mst_edges = 0;
  [[maybe_unused]] size_t round = 0;
  auto vertex_normalizer = [&](VId v) {
    return vertex_range.to_local_index(v);
  };

  constexpr bool debug_output = true;
  while (n > 0 && m > 0) {
    std::span local_vertices{local_vertices_storage.begin(), n};
    std::span local_edge_idxs{local_edge_idxs_storage.begin(), m};
    std::span min_incident_edges{min_incident_edge_storage};
    std::span is_local_vertex_root{is_local_vertex_root_storage};
    std::span is_vertex_exhausted{is_vertex_exhausted_storage};
    std::span potential_mst_edges{potential_mst_edge_storage.begin(), n};
    std::span cur_mst_edges_buffer = mst_edges_buffer.subspan(
        num_computed_mst_edges); // advance begin of free slots for new MST
                                 // edges
    auto debug_outputter = [&]() {
       SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local edges: {}", local_edges);
       SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local vertices: {}",
                           local_vertices);
       SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "parents: {}",
                           get_standard_vector(parents));
       SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "min incided edges: {}",
                           get_standard_vector(min_incident_edges));
       SPDLOG_LOGGER_DEBUG(
           spdlog::get("gather"), "mst edges: {}",
           std::span{mst_edges_storage.data(), num_computed_mst_edges});
    };
    if constexpr (debug_output) {
      SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "before \n");
      debug_outputter();
    }
    compute_min_edges_cutedges<EdgeType>(min_incident_edges, local_edge_idxs,
                                         local_edges, local_vertices,
                                         vertex_normalizer);
    determine_mst_edges_cutedges<EdgeType>(
        local_vertices, local_edges, min_incident_edges, min_cut_weights,
        parents, is_local_vertex_root, is_vertex_exhausted, potential_mst_edges,
        vertex_normalizer);

    num_computed_mst_edges +=
        add_mst_edges_cutedges(potential_mst_edges, cur_mst_edges_buffer);
    update_parents_and_cut_weights(local_vertices, parents, min_cut_weights,
                                   vertex_normalizer);

    n = remove_non_root_vertices_cutedges(n, local_vertices_storage,
                                          next_local_vertices_storage,
                                          is_local_vertex_root);

    relabel_edges_cutedges(local_edge_idxs, local_edges, parents,
                           vertex_normalizer);
    m = remove_self_loops_cutedges(m, local_edge_idxs_storage,
                                   next_local_edge_idxs_storage);

    if constexpr (debug_output) {
      SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "after \n");
      debug_outputter();
    }
  }
  update_parents(parents, vertex_normalizer);

  if constexpr (debug_output) {
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "parents: {}",
                        get_standard_vector(parents));
  }

  mst_edges_storage.resize(num_computed_mst_edges);
  return mst_edges_storage;
}

} // namespace kamsta
