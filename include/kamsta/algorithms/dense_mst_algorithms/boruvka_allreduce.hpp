#pragma once

#include <span>

#include <ips4o/ips4o.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/barrier.hpp>
#include <kamping/communicator.hpp>
#include <kassert/kassert.hpp>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif
#include <parlay/primitives.h>
#include <parlay/sequence.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <spdlog/spdlog.h>

#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/parallelism.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {
namespace dense_mst {
///@brief Computes the minimum edge incident to the vertices stored in vertices.
///
/// The edges which are considered for this selection process are the ones whose
/// ids are stored in edge_ids.
/// TODO check whether vertices are compact or not
template <typename EdgeType>
void compute_min_edges(std::span<std::atomic<LocalEdgeId>> min_edges,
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
      // return std::tuple(lhs.get_dst(), lhs.get_global_id()) <
      // std::tuple(rhs.get_dst(), rhs.get_global_id());
    }
    return lhs_weight < rhs_weight;
  };

  // std::vector<std::atomic<LocalEdgeId>> min_edges_copy(min_edges.size());
  // for (std::size_t i = 0; i < min_edges.size(); ++i) {
  //     min_edges_copy[i] = min_edges[i].load();
  // }

  // iterate over all edges in parallel and try to write edge e=(v,u) as min
  // edge for v if e has lower weight (or smaller u) than previous value.
  parallel_for(0u, edge_ids.size(), [&](std::size_t i) {
    KASSERT(edge_ids[i] < edges.size());
    auto const &cur_edge = edges[edge_ids[i]];
    auto &src_vertex_min_entry = min_edges[cur_edge.get_src()];
    atomic_op::write_min(src_vertex_min_entry,
                         static_cast<std::uint32_t>(edge_ids[i]), edges, comp,
                         LOCAL_EDGEID_UNDEFINED);
  });
  // for (std::size_t i = 0; i < edge_ids.size(); ++i) {
  //     auto const& cur_edge = edges[edge_ids[i]];
  //     auto const  src      = cur_edge.get_src();
  //     KASSERT(src < min_edges_copy.size());
  //     if (!is_defined<LocalEdgeId>(min_edges_copy[src])) {
  //         min_edges_copy[src] = edge_ids[i];
  //     } else {
  //         if (comp(cur_edge, edges[min_edges_copy[src]])) {
  //             min_edges_copy[src] = edge_ids[i];
  //         }
  //     }
  // }
  // for (std::size_t i = 0; i < min_edges_copy.size(); ++i) {
  //     if (min_edges[i] != min_edges_copy[i]) {
  //         std::cerr << edges[min_edges[i]] << std::endl;
  //         std::cerr << edges[min_edges_copy[i]] << std::endl;
  //         std::cerr << min_edges[i].load() << " != " <<
  //         min_edges_copy[i].load() << std::endl; std::abort();
  //     }
  // }
}

template <typename EdgeType> struct WeightSrcDstReducer {
  EdgeType operator()(EdgeType const &lhs, WEdgeId const &rhs) {
    auto const &lhs_weight = lhs.get_weight();
    auto const &rhs_weight = rhs.get_weight();
    if (lhs_weight == rhs_weight) {
      auto const &lhs_src = lhs.get_src();
      auto const &lhs_dst = lhs.get_dst();
      auto const &rhs_src = rhs.get_src();
      auto const &rhs_dst = rhs.get_dst();
      bool const is_lhs_smaller =
          std::tie(lhs_src, lhs_dst) < std::tie(rhs_src, rhs_dst);
      return is_lhs_smaller ? lhs : rhs;
    }
    bool const is_lhs_smaller = lhs_weight < rhs_weight;
    return is_lhs_smaller ? lhs : rhs;
  }
};

template <typename EdgeType>
default_init_vector<WEdgeId>
allreduce_min(std::size_t n,
              std::span<std::atomic<LocalEdgeId> const> min_edges,
              std::span<EdgeType const> edges, std::span<VId const> vertices,
              default_init_vector<WEdgeId> &&allreduce_buffer) {
  using namespace kamping::params;
  allreduce_buffer.resize(n);
  parallel_init(allreduce_buffer, [](std::size_t) {
    return WEdgeId{VID_UNDEFINED, VID_UNDEFINED, WEIGHT_INF,
                   GLOBAL_EDGEID_UNDEFINED};
  });

  std::vector<std::pair<VId, LocalEdgeId>> min_edges_tmp;
  for (auto const &v : vertices) {
    KASSERT(v < min_edges.size());
    min_edges_tmp.emplace_back(v, min_edges[v]);
  }
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      fmt::runtime("n {}, min_edges {}\n vertices: {}"), n,
                      min_edges_tmp, vertices);

  parallel_for(0u, n, [&](size_t i) {
    VId const src = vertices[i];
    auto const &local_edge_index =
        min_edges[src].load(std::memory_order_relaxed);
    if (is_defined<LocalEdgeId>(local_edge_index)) {
      KASSERT(local_edge_index < edges.size());
      auto const &edge = edges[local_edge_index];
      KASSERT(src == edge.get_src());
      WEdgeId reduce_edge;
      reduce_edge.set_src(src);
      reduce_edge.set_dst(edge.get_dst());
      reduce_edge.set_weight_and_edge_id(edge.get_weight(), edge.get_edge_id());
      allreduce_buffer[i] = reduce_edge;
    }
  });
  kamping::comm_world().allreduce(
      send_recv_buf(allreduce_buffer),
      op(WeightSrcDstReducer<WEdgeId>{}, kamping::ops::non_commutative));
  return allreduce_buffer;
}

inline void determine_mst_edges(std::size_t n,
                                std::span<WEdgeId const> min_edges,
                                std::span<VId const> vertices,
                                std::span<std::atomic<VId>> parents,
                                std::span<std::uint8_t> is_vertex_root,
                                std::span<std::uint8_t> is_vertex_exhausted,
                                std::span<GlobalEdgeId> mst_edges) {
  std::size_t const v_begin = kamping::world_rank() * n / kamping::world_size();
  std::size_t const v_end =
      (kamping::world_rank() + 1) * n / kamping::world_size();

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      fmt::runtime("gathered min edges: {}"), min_edges);

  parallel_for(0, n, [&](size_t i) {
    VId const src = vertices[i];
    WEdgeId const &e = min_edges[src];
    if (!is_defined<VId>(e.get_src())) {
      // no more edges incident to v in this batch.
      is_vertex_exhausted[src] = true;
      is_vertex_root[i] = false;
      mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
    } else {
      KASSERT(src == e.get_src());
      VId const dst = e.get_dst();
      KASSERT(min_edges[dst].get_src() == dst);
      VId const dst_dst = min_edges[dst].get_dst();
      // pick the lower endpoint as the root.
      if (dst > src && src == dst_dst) {
        parents[src].store(src, std::memory_order_relaxed);
        is_vertex_root[i] = true;
        mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
      } else {
        // v is satellite: hook onto u.
        parents[src].store(dst, std::memory_order_relaxed);
        is_vertex_root[i] = false;
        if (v_begin <= i && i < v_end) {
          mst_edges[i] = e.get_edge_id();
        } else {
          mst_edges[i] = GLOBAL_EDGEID_UNDEFINED;
        }
      }
    }
  });
}

inline std::size_t
add_mst_edges(std::span<GlobalEdgeId const> potential_mst_edges,
              std::span<GlobalEdgeId> mst_edges) {
  return parlay::filter_into_uninitialized(
      potential_mst_edges, mst_edges,
      [](GlobalEdgeId id) { return is_defined<GlobalEdgeId>(id); });
}

inline void update_parents(std::span<VId const> vertices,
                           std::span<std::atomic<VId>> parents) {
  parallel_for(0, vertices.size(), [&](size_t i) {
    VId const v = vertices[i];
    KASSERT(v < parents.size());
    while (parents[v].load(std::memory_order_relaxed) !=
           parents[parents[v].load(std::memory_order_relaxed)].load(
               std::memory_order_relaxed)) {
      VId gp = parents[parents[v].load(std::memory_order_relaxed)].load(
          std::memory_order_relaxed);
      parents[v].store(gp, std::memory_order_relaxed);
    }
  });
}

template <typename Vertices>
std::size_t
remove_non_root_vertices(std::size_t n, Vertices &vertices,
                         Vertices &next_vertices,
                         std::span<std::uint8_t const> is_vertex_root) {
  n = parlay::pack_into_uninitialized(std::span{vertices.begin(), n},
                                      is_vertex_root, std::span{next_vertices});
  std::swap(vertices, next_vertices);
  return n;
}

template <typename EdgeType>
void relabel_edges(std::size_t m, std::span<LocalEdgeId> local_edge_index,
                   std::span<EdgeType> edges,
                   std::span<std::atomic<VId> const> parents) {
  KASSERT(m == local_edge_index.size());
  parallel_for(0, m, [&](size_t i) {
    size_t edge_index = local_edge_index[i];
    KASSERT(edge_index < edges.size());
    auto &edge = edges[edge_index];
    VId const u = static_cast<VId>(edge.get_src());
    VId const v = static_cast<VId>(edge.get_dst());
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
std::size_t remove_self_loops(std::size_t m, EdgeIds &edge_ids,
                              EdgeIds &next_edge_ids) {
  auto is_not_self_loop = [&](size_t i) {
    return !(is_bit_set(edge_ids[i], 0));
  };
  auto self_loop_input = parlay::delayed_seq<bool>(m, is_not_self_loop);

  m = parlay::pack_into_uninitialized(std::span{edge_ids.begin(), m},
                                      self_loop_input, next_edge_ids);
  std::swap(edge_ids, next_edge_ids);
  return m;
}

template <typename EdgeType>
inline std::size_t Boruvka(std::size_t n, std::span<EdgeType> edges,
                           std::span<GlobalEdgeId> mst_edges_buffer,
                           std::span<std::atomic<VId>> parents_storage) {
  size_t m = edges.size();
  [[maybe_unused]] size_t const m_initial = m;
  [[maybe_unused]] size_t const n_initial = n;

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "start Borukva n: {}, m: {}", n,
                      m);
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
  default_init_vector<WEdgeId> allreduce_buffer(n);
  default_init_vector<WEdgeId> global_min_incident_edge(n);
  default_init_vector<std::uint8_t> is_local_vertex_root_storage(n);
  default_init_vector<GlobalEdgeId> potential_mst_edge_storage(n);
  // global vertex based buffers, i.e. buffers which are indexed by e=(u,v) u
  // and not some local index in [0, n_i') in round i
  default_init_vector<std::uint8_t> is_vertex_exhausted_storage(n);

  parallel_init(local_vertices_storage,
                [](std::size_t index) { return index; });
  parallel_init(is_local_vertex_root_storage,
                [](std::size_t) { return false; });
  parallel_init(potential_mst_edge_storage,
                [](std::size_t) { return LOCAL_EDGEID_UNDEFINED; });

  parallel_init(is_vertex_exhausted_storage, [](std::size_t) { return false; });

  auto org_mst_edges = mst_edges_buffer;

  // Stores edge indices that join the MinimumSpanningForest.
  size_t num_computed_mst_edges = 0;
  [[maybe_unused]] size_t round = 0;

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "start Borukva loop");
  while (n > 1) {
    // views
    std::span local_vertices{local_vertices_storage.begin(), n};
    std::span local_edge_idxs{local_edge_idxs_storage.begin(), m};
    std::span min_incident_edges{min_incident_edge_storage};
    std::span is_local_vertex_root{is_local_vertex_root_storage};
    std::span is_vertex_exhausted{is_vertex_exhausted_storage};
    std::span potential_mst_edges{potential_mst_edge_storage.begin(), n};
    std::span cur_mst_edges_buffer = mst_edges_buffer.subspan(
        num_computed_mst_edges); // advance begin of free slots for new MST
                                 // edges

    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt::runtime("edge ids: {}"),
                        std::span{local_edge_idxs_storage.begin(), m});
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt::runtime("edges: {}"),
                        edges);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt::runtime("vertices: {}"),
                        local_vertices);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "round {}, n: {}, m: {}", round,
                        n, m);

    compute_min_edges<EdgeType>(min_incident_edges, local_edge_idxs, edges,
                                local_vertices);
    allreduce_buffer =
        allreduce_min<EdgeType>(n, min_incident_edges, edges, local_vertices,
                                std::move(allreduce_buffer));

    parallel_for(0u, n, [&](std::size_t index) {
      VId const v = local_vertices[index];
      global_min_incident_edge[v] = allreduce_buffer[index];
    });
    determine_mst_edges(n, std::span{global_min_incident_edge}, local_vertices,
                        std::span{parents_storage}, is_local_vertex_root,
                        is_vertex_exhausted, potential_mst_edges);
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                        fmt::runtime("potential mst edges {}"),
                        potential_mst_edges);
    num_computed_mst_edges +=
        add_mst_edges(potential_mst_edges, cur_mst_edges_buffer);
    SPDLOG_LOGGER_DEBUG(
        spdlog::get("gather"), fmt::runtime("mst_edges {}"),
        std::span(org_mst_edges.begin(), num_computed_mst_edges));
    update_parents(local_vertices, std::span{parents_storage});
    // std::vector<VId> parents_tmp;
    // for (auto const& elem: parents_storage) {
    //     parents_tmp.push_back(elem.load());
    // }
    // spdlog::get("gather-root")->debug(fmt::runtime("parents {}"),
    // parents_tmp);

    n = remove_non_root_vertices(n, local_vertices_storage,
                                 next_local_vertices_storage,
                                 is_local_vertex_root);
    relabel_edges(m, local_edge_idxs, edges, std::span{parents_storage});
    m = remove_self_loops(m, local_edge_idxs_storage,
                          next_local_edge_idxs_storage);
    round++;
  }

  return num_computed_mst_edges;
}
template <class EdgeType>
auto dense_boruvka_allreduce_impl(std::size_t const n,
                                  std::span<EdgeType> edges_,
                                  ParentArray *parent_array,
                                  VertexLookupTable *vertex_table) {
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      fmt::runtime("n: {}, base case edges {}"), n, edges_);
  std::vector<GlobalEdgeId> mst_edge_global_ids(n);

  default_init_vector<std::atomic<VId>> parents_storage(n);
  parallel_for(0u, n, [&](std::size_t i) {
    parents_storage[i].store(i, std::memory_order_relaxed);
  });

  std::size_t const computed_mst_edges = dense_mst::Boruvka(
      n, edges_, std::span{mst_edge_global_ids}, parents_storage);
  mst_edge_global_ids.resize(computed_mst_edges);

  if (parent_array) {
    KASSERT(vertex_table);
    default_init_vector<ParentArray::IndexedVId> pa_updates(
        vertex_table->num_owned_vertices());
    parallel_for(0, vertex_table->num_owned_vertices(), [&](std::size_t i) {
      VId compacted_vertex_id = i + vertex_table->begin_owned_compactified_id();
      VId parent =
          parents_storage[compacted_vertex_id].load(std::memory_order_relaxed);
      pa_updates[i].index = vertex_table->get_original(compacted_vertex_id);
      pa_updates[i].value = vertex_table->get_original(parent);
    });

    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "vertex lookup {} {}",
                        vertex_table->begin_owned_compactified_id(),
                        vertex_table->num_owned_vertices());
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "pa updates {}", pa_updates);

    std::ostringstream oss;
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "parent array {}",
                        parent_array->get_local_array());
    parent_array->update(pa_updates);
  }
  return mst_edge_global_ids;
}

} // namespace dense_mst
template <class EdgeType>
auto dense_boruvka_allreduce(std::size_t const n, std::span<EdgeType> edges) {
  return dense_mst::dense_boruvka_allreduce_impl(n, edges, nullptr, nullptr);
}

template <class EdgeType>
auto dense_boruvka_allreduce(std::size_t const n, std::span<EdgeType> edges,
                             ParentArray &parent_array,
                             VertexLookupTable &vertex_table) {
  return dense_mst::dense_boruvka_allreduce_impl(n, edges, &parent_array,
                                                 &vertex_table);
}

inline std::vector<WEdge>
dense_boruvka_allreduce(AlgoParameters const &algo_params,
                        std::vector<WEdge> &&edges) {
  using namespace kamping::params;
  mpi::MultithreadComm comm;
  comm.set_thread_size(algo_params.num_threads);
  switch (algo_params.compression_level) {
  case CompressionLevel::do_not_compress: {
    UncompressedGraph<WEdge, WEdgeId> input_data(std::move(edges));
    auto augmented_edges = input_data.get_wedges_with_id();
    ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(),
                          SrcDstWeightOrder<WEdgeId>{});
    VId const max_vertex =
        get_maximum_source_vertex(is_sorted_tag, augmented_edges);
    [[maybe_unused]] std::size_t const n = comm.allreduce_single(
        send_buf(max_vertex + 1ull), op(kamping::ops::max<>{}));
    auto mst_edge_ids = dense_boruvka_allreduce(n, std::span{augmented_edges});
    auto input_edges = input_data.extract_wedges();
    return RedistributeMstEdges{comm}.execute(
        std::span<WEdge const>{input_edges},
        std::span<GlobalEdgeId const>{mst_edge_ids});
  }
  default: {
    return {};
  }
  }
}

} // namespace kamsta
