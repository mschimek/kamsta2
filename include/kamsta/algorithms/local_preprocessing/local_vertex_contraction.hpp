#pragma once

#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/algorithms/local_preprocessing/local_reduction_boruvka.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

namespace kamsta {

template <typename EdgeType>
default_init_vector<std::atomic<EdgeIdWeight>>
compute_min_cut_weights(EdgeView<EdgeType> edgeview) {
  const auto comp = [](const EdgeIdWeight &lhs, const EdgeIdWeight &rhs) {
    return std::tie(lhs.weight, lhs.edge_id) <
           std::tie(rhs.weight, rhs.edge_id);
  };
  auto const &range = edgeview.vertex_range();
  auto const &edges = edgeview.edges();
  default_init_vector<std::atomic<EdgeIdWeight>> min_cut_weights(range.size());
  parallel_for(0, range.size(), [&](size_t i) {
    min_cut_weights[i] = EdgeIdWeight{LOCAL_EDGEID_UNDEFINED, WEIGHT_MAX};
  });

  auto normalize = [&](VId v) { return range.to_local_index(v); };

  parallel_for(0, edges.size(), [&](std::size_t i) {
    const auto &edge = edges[i];
    if (range.is_strictly_contained(edge))
      return;
    const LocalEdgeId e_id = static_cast<LocalEdgeId>(i);
    const EdgeIdWeight id_weight{e_id, edge.get_weight()};
    min_cut_weight::write_min(min_cut_weights[normalize(edge.get_src())],
                              id_weight, comp);
  });
  return min_cut_weights;
}

template <typename EdgeType>
auto get_relevant_local_edges(
    EdgeView<EdgeType> view,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights) {
  auto const &range = view.vertex_range();
  auto normalize = [&](VId v) { return range.to_local_index(v); };
  auto local_relevant_edges =
      parlay::filter(view.edges(), [&](auto const &edge) {
        if (!range.is_strictly_contained(edge) ||
            (edge.get_src() > edge.get_dst())) {
          return false;
        }
        const auto w = edge.get_weight();
        const bool is_heavier_than_cut_edge_src =
            min_cut_weights[normalize(edge.get_src())]
                .load(std::memory_order::relaxed)
                .weight < w;
        const bool is_heavier_than_cut_edge_dst =
            min_cut_weights[normalize(edge.get_dst())]
                .load(std::memory_order::relaxed)
                .weight < w;
        const bool is_not_heavier_than_cut_edges =
            !is_heavier_than_cut_edge_src || !is_heavier_than_cut_edge_dst;
        return is_not_heavier_than_cut_edges;
      });
  return local_relevant_edges;
}

template <typename EdgeType>
auto get_relevant_local_edges_(
    EdgeView<EdgeType> view,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights) {
  auto const &range = view.vertex_range();
  auto normalize = [&](VId v) { return range.to_local_index(v); };
  auto predicate = [&](auto const &edge) {
    if (!range.is_strictly_contained(edge) ||
        (edge.get_src() > edge.get_dst())) {
      return false;
    }
    const auto w = edge.get_weight();
    const bool is_heavier_than_cut_edge_src =
        min_cut_weights[normalize(edge.get_src())]
            .load(std::memory_order::relaxed)
            .weight < w;
    const bool is_heavier_than_cut_edge_dst =
        min_cut_weights[normalize(edge.get_dst())]
            .load(std::memory_order::relaxed)
            .weight < w;
    const bool is_not_heavier_than_cut_edges =
        !is_heavier_than_cut_edge_src || !is_heavier_than_cut_edge_dst;
    return is_not_heavier_than_cut_edges;
  };
  default_init_vector<std::uint8_t> boolean_seq(view.edges().size());
  parallel_for(0, boolean_seq.size(), [&](std::size_t i) {
    boolean_seq[i] = predicate(view.edges()[i]);
  });
  // auto boolean_seq =
  //     parlay::tabulate(view.edges().size(), [&](std::size_t i) {});
  auto indices = parlay::pack_index<std::uint32_t>(boolean_seq);
  default_init_vector<LocalWEdgeId> relevant_edges(indices.size());
  parallel_for(0u, relevant_edges.size(), [&](std::size_t i) {
    const auto index = indices[i];
    const auto &edge = view.edges()[index];
    //relevant_edges[i].set_src(range.to_local_index(edge.get_src()));
    //relevant_edges[i].set_dst(range.to_local_index(edge.get_dst()));
    relevant_edges[i].set_src(edge.get_src());
    relevant_edges[i].set_dst(edge.get_dst());
    relevant_edges[i].set_weight(edge.get_weight());
    relevant_edges[i].set_edge_id(index);
  });
  return relevant_edges;
}

template <typename EdgeType> auto get_nonlocal_edges(EdgeView<EdgeType> view) {
  auto const &range = view.vertex_range();
  auto normalize = [&](VId v) { return range.to_local_index(v); };
  auto nonlocal_edges = parlay::filter(view.edges(), [&](auto const &edge) {
    return !range.is_strictly_contained(edge);
  });
  return nonlocal_edges;
}

template <typename EdgeType>
auto reorder_edges(std::span<EdgeType> edges, VertexRange vertex_range) {
  auto normalize = [&](VId v) { return vertex_range.to_local_index(v); };
  auto is_canonical_local_edge = [&](auto const &edge) {
    return vertex_range.is_strictly_contained(edge) &&
           edge.get_src() > edge.get_dst();
  };
  auto is_nonlocal_edge = [&](auto const &edge) {
    return !vertex_range.is_strictly_contained(edge);
  };
  return bucketize(edges, is_canonical_local_edge, is_nonlocal_edge);
}

template <typename EdgeType>
auto split_edges(default_init_vector<EdgeType> edges,
                 VertexRange vertex_range) {
  auto normalize = [&](VId v) { return vertex_range.to_local_index(v); };
  auto is_canonical_local_edge = [&](auto const &edge) {
    return vertex_range.is_strictly_contained(edge) &&
           edge.get_src() > edge.get_dst();
  };
  auto is_nonlocal_edge = [&](auto const &edge) {
    return !vertex_range.is_strictly_contained(edge);
  };
  return split(std::move(edges), is_canonical_local_edge, is_nonlocal_edge);
}

namespace internal {
template <typename EdgeType, typename NormalizeVertex>
void relabel_edges(std::span<EdgeType> edges,
                   std::span<std::atomic<VId> const> parents,
                   NormalizeVertex &&normalize_vertex) {
  parallel_for(0, edges.size(), [&](size_t i) {
    auto &edge = edges[i];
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
      edge.set_src(0u);
      edge.set_dst(0u);
      // filtered out self loops
    }
  });
}

template <typename EdgeType>
std::span<EdgeType> remove_self_loops(std::span<EdgeType> edges) {
  auto is_self_loop = [&](auto const &edge) noexcept {
    return edge.get_src() == edge.get_dst();
  };
  auto filtered_edges = parlay::filter(edges, std::not_fn(is_self_loop));
  parallel_for(0u, filtered_edges.size(),
               [&](std::size_t i) { edges[i] = filtered_edges[i]; });
  return edges.first(filtered_edges.size());
}

template <typename EdgeType>
auto deduplicate_add_back_edge(default_init_vector<EdgeType> edges) {
  ips4o::parallel::sort(edges.begin(), edges.end(),
                        SrcDstWeightOrder<EdgeType>{});
  if (edges.empty()) {
    return default_init_vector<EdgeType>{};
  }
  default_init_vector<std::uint8_t> is_unique(edges.size());
  is_unique.front() = 1;

  auto const less = SrcDstOrder<EdgeType>{};
  parallel_for(1, is_unique.size(), [&](std::size_t index) {
    // since edges are sorted this !less <==> equal
    is_unique[index] = less(edges[index - 1], edges[index]);
  });
  std::size_t num_unique_edges = parlay::count(is_unique, 1);
  default_init_vector<EdgeType> unique_edges(2ull * num_unique_edges);
  auto elements_packed =
      parlay::pack_into_uninitialized(edges, is_unique, unique_edges);
  // add back edge
  parallel_for(0, num_unique_edges, [&](std::size_t i) {
    EdgeType flipped_edge = flip_edge(unique_edges[i]);
    unique_edges[i + num_unique_edges] = flipped_edge;
  });
  KASSERT(2 * elements_packed == unique_edges.size());
  return unique_edges;
}
template <typename EdgeType>
auto write_mst_edges(std::span<GlobalEdgeId> mst_ids, std::span<EdgeType> edges,
                     std::span<LocalEdge> original_src_dst,
                     VertexRange vertex_range) {
  default_init_vector<WEdge> mst(mst_ids.size());
  parallel_for(0u, mst_ids.size(), [&](std::size_t i) {
    const auto index = mst_ids[i] % edges.size();
    const auto weight = edges[index].get_weight();
    const auto src = original_src_dst[index].get_src();
    const auto dst = original_src_dst[index].get_dst();
    const auto org_src = vertex_range.to_global_index(src);
    const auto org_dst = vertex_range.to_global_index(dst);
    mst[i].set_src(org_src);
    mst[i].set_dst(org_dst);
    mst[i].set_weight(weight);
  });
  return mst;
}
template <typename EdgeType>
auto write_mst_edges(std::span<GlobalEdgeId> mst_ids, std::span<EdgeType> edges,
                     VertexRange vertex_range) {
  default_init_vector<WEdge> mst(mst_ids.size());
  parallel_for(0u, mst_ids.size(), [&](std::size_t i) {
    const auto index = mst_ids[i] % edges.size();
    const auto weight = edges[index].get_weight();
    const auto src = edges[index].get_src();
    const auto dst = edges[index].get_dst();
    mst[i].set_src(src);
    mst[i].set_dst(dst);
    mst[i].set_weight(weight);
  });
  return mst;
}
} // namespace internal

template <typename EdgeType>
default_init_vector<EdgeType> local_vertex_contraction(
    default_init_vector<EdgeType> edges, VertexRange vertex_range,
    default_init_vector<GlobalEdgeId> &mst_edges, bool /*use_filtering*/,
    mpi::MultithreadComm const &comm) {
  using namespace kamping::measurements;

  GlobalEdgeId first = edges.front().get_edge_id();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "edges: {}", edges);
  default_init_vector<std::atomic<VId>> parents(vertex_range.size());
  timer().synchronize_and_start("local_vertex_contraction_preprocessing");
  EdgeView<EdgeType> edge_view(std::span{edges}, vertex_range, false);
  auto min_cut_weights = compute_min_cut_weights(edge_view);
  timer().start("local_vertex_contraction_split_edges");
  auto [canonical_local_edges, nonlocal_edges] =
      split_edges(std::move(edges), vertex_range);

  timer().start("local_vertex_alloc");
  default_init_vector<LocalEdge> lookup_edges(canonical_local_edges.size());
  timer().stop_and_append();
  timer().start("local_vertex_alloc_init");
  parallel_for(0u, canonical_local_edges.size(), [&](std::size_t i) {
    const auto &edge = canonical_local_edges[i];
    lookup_edges[i].set_src(vertex_range.to_local_index(edge.get_src()));
    lookup_edges[i].set_dst(vertex_range.to_local_index(edge.get_src()));
  });
  timer().stop_and_append();

  timer().stop_and_append();
  timer().stop_and_append();
  timer().synchronize_and_start("local_vertex_contraction_boruvka");

  constexpr bool use_global_id = true;
  auto run_local_boruvka = [&]() {
    // if (use_filtering) {
    //   return local_boruvka::filter_boruvka_respecting_cutedges(
    //       std::span{canonical_local_edges}, vertex_range, min_cut_weights,
    //       std::span{parents});
    // } else {
    return boruvka_respecting_cutedges<use_global_id>(
        std::span{canonical_local_edges}, vertex_range, min_cut_weights,
        std::span{parents});
    //}
  };
  auto mst_edges_from_contraction = run_local_boruvka();
  timer().stop_and_append();
  timer().start("local_reduction_write_mst_edges");
  auto mst_edges_ = internal::write_mst_edges(
      std::span{mst_edges_from_contraction}, std::span{canonical_local_edges},
      std::span{lookup_edges}, vertex_range);
  timer().stop_and_append();
  timer().synchronize_and_start("local_vertex_contraction_relabel_local");
  {
    auto vertex_normalizer = [&](VId v) {
      return vertex_range.to_local_index(v);
    };

    if (kamping::comm_world().rank() == 333) {
      std::cout << mst_edges_.size() << std::endl;
      std::cout << mst_edges_.front() << std::endl;
    }
    internal::relabel_edges(std::span{canonical_local_edges},
                            std::span{parents}, vertex_normalizer);
    auto res = internal::remove_self_loops(std::span{canonical_local_edges});
    canonical_local_edges.resize(res.size());
    canonical_local_edges =
        internal::deduplicate_add_back_edge(std::move(canonical_local_edges));
  }
  timer().stop_and_append();

  // TODO do properly
  mst_edges.insert(mst_edges.end(), mst_edges_from_contraction.begin(),
                   mst_edges_from_contraction.end());
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "mst edge ids: {}", mst_edges);

  timer().synchronize_and_start("sorting_before_exchange");
  ips4o::parallel::sort(nonlocal_edges.begin(), nonlocal_edges.end(),
                        SrcDstIdOrder<EdgeType>{});
  timer().stop_and_append();

  timer().synchronize_and_start("exchange_vertex_names");
  constexpr bool compact_vertices = false;
  // TODO fix
  DistributedGraph<WEdgeId, compact_vertices> graph(std::move(nonlocal_edges));
  auto remote_vertex_representatives =
      ExchangeVertexNames{graph, comm}.execute(parents);
  timer().stop_and_append();

  timer().synchronize_and_start("rename");
  EdgeProcessor edge_processor{graph};
  edge_processor.rename_edges(parents, remote_vertex_representatives);
  edge_processor.remove_self_loops();

  timer().stop_and_append();

  auto const agg_ops = {GlobalAggregationMode::sum, GlobalAggregationMode::max,
                        GlobalAggregationMode::min};
  counter().append("num_edges_after_local_mst_before_deduplication",
                   static_cast<std::int64_t>(graph.edges().size() +
                                             canonical_local_edges.size()),
                   agg_ops);

  timer().synchronize_and_start("duplicate_removal");
  timer().start("sorting_graph_edges");
  ips4o::parallel::sort(graph.edges().begin(), graph.edges().end(),
                        SrcDstWeightIdOrder<EdgeType>{});
  timer().stop_and_append();
  timer().synchronize_and_start("remove_duplicates");
  graph.edges() =
      DuplicateRemoval::execute(std::span<WEdgeId const>{graph.edges()}, comm);
  timer().stop_and_append();
  timer().stop_and_append();
  timer().start("combine");
  default_init_vector<EdgeType> combined_edges(graph.edges().size() +
                                               canonical_local_edges.size());
  parallel_for(0, graph.edges().size(), [&](std::size_t i) {
    combined_edges[i] = std::move(graph.edges()[i]);
  });
  parallel_for(0, canonical_local_edges.size(), [&](std::size_t i) {
    combined_edges[i + graph.edges().size()] =
        std::move(canonical_local_edges[i]);
  });
  timer().stop_and_append();

  timer().start("sort_combined");
  ips4o::parallel::sort(combined_edges.begin(), combined_edges.end(),
                        SrcDstWeightIdOrder<EdgeType>{});

  timer().stop_and_append();
  return combined_edges;
}
template <typename EdgeType>
auto local_vertex_contraction_(default_init_vector<EdgeType> edges,
                               VertexRange vertex_range, bool /*use_filtering*/,
                               mpi::MultithreadComm const &comm) {
  using namespace kamping::measurements;
  auto const agg_ops = {GlobalAggregationMode::sum, GlobalAggregationMode::max,
                        GlobalAggregationMode::min};

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "edges: {}", edges);
  default_init_vector<std::atomic<VId>> parents(vertex_range.size());
  timer().synchronize_and_start("local_vertex_contraction_preprocessing");
  EdgeView<EdgeType> edge_view(std::span{edges}, vertex_range, false);
  auto min_cut_weights = compute_min_cut_weights(edge_view);
  timer().start("local_vertex_contraction_split_edges");
  auto [canonical_local_edges, nonlocal_edges] =
      split_edges(std::move(edges), vertex_range);
  counter().add("local_edges",
                static_cast<std::int64_t>(canonical_local_edges.size()),
                agg_ops);
  counter().add("nonlocal_edges",
                static_cast<std::int64_t>(nonlocal_edges.size()), agg_ops);

  timer().start("local_vertex_alloc");
  default_init_vector<LocalEdge> lookup_edges(canonical_local_edges.size());
  timer().stop_and_append();
  timer().start("local_vertex_alloc_init");
  parallel_for(0u, canonical_local_edges.size(), [&](std::size_t i) {
    const auto &edge = canonical_local_edges[i];
    lookup_edges[i].set_src(vertex_range.to_local_index(edge.get_src()));
    lookup_edges[i].set_dst(vertex_range.to_local_index(edge.get_src()));
  });
  timer().stop_and_append();

  timer().stop_and_append();
  timer().stop_and_append();
  timer().synchronize_and_start("local_vertex_contraction_boruvka");

  constexpr bool use_global_id = false;
  auto run_local_boruvka = [&]() {
    // if (use_filtering) {
    //   return local_boruvka::filter_boruvka_respecting_cutedges(
    //       std::span{canonical_local_edges}, vertex_range, min_cut_weights,
    //       std::span{parents});
    // } else {
    return boruvka_respecting_cutedges<use_global_id>(
        std::span{canonical_local_edges}, vertex_range, min_cut_weights,
        std::span{parents});
    //}
  };
  auto mst_edges_from_contraction = run_local_boruvka();
  timer().stop_and_append();
  timer().start("local_reduction_write_mst_edges");
  auto mst_edges_ = internal::write_mst_edges(
      std::span{mst_edges_from_contraction}, std::span{canonical_local_edges},
      std::span{lookup_edges}, vertex_range);
  timer().stop_and_append();
  timer().synchronize_and_start("local_vertex_contraction_relabel_local");
  {
    auto vertex_normalizer = [&](VId v) {
      return vertex_range.to_local_index(v);
    };
    internal::relabel_edges(std::span{canonical_local_edges},
                            std::span{parents}, vertex_normalizer);
    auto res = internal::remove_self_loops(std::span{canonical_local_edges});
    canonical_local_edges.resize(res.size());
    canonical_local_edges =
        internal::deduplicate_add_back_edge(std::move(canonical_local_edges));
  }
  counter().add("local_edges_after_dedup",
                static_cast<std::int64_t>(canonical_local_edges.size()),
                agg_ops);
  timer().stop_and_append();

  timer().synchronize_and_start("sorting_before_exchange");

  if (!parlay::is_sorted(nonlocal_edges, SrcDstIdOrder<EdgeType>{})) {
    std::cout << "sort" << std::endl;
    ips4o::parallel::sort(nonlocal_edges.begin(), nonlocal_edges.end(),
                          SrcDstIdOrder<EdgeType>{});
  }
  timer().stop_and_append();

  timer().synchronize_and_start("exchange_vertex_names");
  constexpr bool compact_vertices = false;
  // TODO fix
  DistributedGraph<WEdge, compact_vertices> graph(std::move(nonlocal_edges));
  auto remote_vertex_representatives =
      ExchangeVertexNames{graph, comm}.execute(parents);
  timer().stop_and_append();

  timer().synchronize_and_start("rename");
  EdgeProcessor edge_processor{graph};
  edge_processor.rename_edges(parents, remote_vertex_representatives);
  edge_processor.remove_self_loops();

  timer().stop_and_append();

  counter().append("num_edges_after_local_mst_before_deduplication",
                   static_cast<std::int64_t>(graph.edges().size() +
                                             canonical_local_edges.size()),
                   agg_ops);

  timer().synchronize_and_start("duplicate_removal");
  timer().start("sorting_graph_edges");
  ips4o::parallel::sort(graph.edges().begin(), graph.edges().end(),
                        SrcDstWeightOrder<EdgeType>{});
  timer().stop_and_append();
  timer().synchronize_and_start("remove_duplicates");
  graph.edges() =
      DuplicateRemoval::execute(std::span<WEdge const>{graph.edges()}, comm);
  timer().stop_and_append();
  timer().stop_and_append();
  timer().start("combine");
  default_init_vector<EdgeType> combined_edges(graph.edges().size() +
                                               canonical_local_edges.size());
  parallel_for(0, graph.edges().size(), [&](std::size_t i) {
    combined_edges[i] = std::move(graph.edges()[i]);
  });
  parallel_for(0, canonical_local_edges.size(), [&](std::size_t i) {
    combined_edges[i + graph.edges().size()] =
        std::move(canonical_local_edges[i]);
  });
  timer().stop_and_append();

  timer().start("sort_combined");
  ips4o::parallel::sort(combined_edges.begin(), combined_edges.end(),
                        SrcDstWeightOrder<EdgeType>{});

  std::vector<int> vec;
  std::vector<std::string> vec2;
  parlay::filter_into_uninitialized(vec, vec2,
                                    [&](auto const &i) { return i > 4; });
  timer().stop_and_append();
  return std::pair{std::move(combined_edges), std::move(mst_edges_)};
}

template <typename EdgeType>
auto local_vertex_contraction__(default_init_vector<EdgeType> edges,
                                VertexRange vertex_range,
                                bool /*use_filtering*/,
                                mpi::MultithreadComm const &comm) {
  using namespace kamping::measurements;
  auto const agg_ops = {GlobalAggregationMode::sum, GlobalAggregationMode::max,
                        GlobalAggregationMode::min};

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "edges: {}", edges);
  default_init_vector<std::atomic<VId>> parents(vertex_range.size());
  timer().synchronize_and_start("local_vertex_contraction_preprocessing");
  EdgeView<EdgeType> edge_view(std::span{edges}, vertex_range, false);
  auto min_cut_weights = compute_min_cut_weights(edge_view);
  timer().start("local_vertex_contraction_alternative_edges");
  auto relevant_edges = get_relevant_local_edges_(edge_view, min_cut_weights);
  timer().stop_and_append();
  timer().start("local_vertex_contraction_split_edges");
  // auto [canonical_local_edges, nonlocal_edges] =
  //     split_edges(std::move(edges), vertex_range);
  timer().stop_and_append();

  if (kamping::comm_world().rank() == 333333) {
    std::cout << "relevant_edges: " << relevant_edges.size() << " "
              << relevant_edges.front().get_weight() << std::endl;
  }
  // counter().add("local_edges",
  //               static_cast<std::int64_t>(canonical_local_edges.size()),
  //               agg_ops);
  // counter().add("nonlocal_edges",
  //               static_cast<std::int64_t>(nonlocal_edges.size()), agg_ops);

  // timer().start("local_vertex_alloc");
  // default_init_vector<LocalEdge> lookup_edges(canonical_local_edges.size());
  // timer().stop_and_append();
  // timer().start("local_vertex_alloc_init");
  // parallel_for(0u, canonical_local_edges.size(), [&](std::size_t i) {
  //   const auto &edge = canonical_local_edges[i];
  //   lookup_edges[i].set_src(vertex_range.to_local_index(edge.get_src()));
  //   lookup_edges[i].set_dst(vertex_range.to_local_index(edge.get_src()));
  // });
  // timer().stop_and_append();

  timer().stop_and_append();
  timer().synchronize_and_start("local_vertex_contraction_boruvka");

  constexpr bool use_global_id = true;
  auto run_local_boruvka = [&]() {
    // if (use_filtering) {
    //   return local_boruvka::filter_boruvka_respecting_cutedges(
    //       std::span{canonical_local_edges}, vertex_range, min_cut_weights,
    //       std::span{parents});
    // } else {
    // return boruvka_respecting_cutedges<use_global_id>(
    //    std::span{canonical_local_edges}, vertex_range, min_cut_weights,
    //    std::span{parents});
    return boruvka_respecting_cutedges<use_global_id>(
        std::span{relevant_edges}, vertex_range, min_cut_weights,
        std::span{parents});
    //}
  };
  auto mst_edges_from_contraction = run_local_boruvka();
  timer().stop_and_append();
  timer().start("local_reduction_write_mst_edges");
  auto mst_edges_ = internal::write_mst_edges(
      std::span{mst_edges_from_contraction}, std::span{edges}, vertex_range);
  timer().stop_and_append();
  //timer().synchronize_and_start("local_vertex_contraction_relabel_local");
  //{
  //  auto vertex_normalizer = [&](VId v) {
  //    return vertex_range.to_local_index(v);
  //  };
  //  internal::relabel_edges(std::span{canonical_local_edges},
  //                          std::span{parents}, vertex_normalizer);
  //  auto res = internal::remove_self_loops(std::span{canonical_local_edges});
  //  canonical_local_edges.resize(res.size());
  //  canonical_local_edges =
  //      internal::deduplicate_add_back_edge(std::move(canonical_local_edges));
  //}
  //counter().add("local_edges_after_dedup",
  //              static_cast<std::int64_t>(canonical_local_edges.size()),
  //              agg_ops);
  //timer().stop_and_append();

  timer().synchronize_and_start("sorting_before_exchange");

  if (!parlay::is_sorted(edges, SrcDstIdOrder<EdgeType>{})) {
    std::cout << "sort" << std::endl;
    ips4o::parallel::sort(edges.begin(), edges.end(),
                          SrcDstIdOrder<EdgeType>{});
  }
  timer().stop_and_append();

  timer().synchronize_and_start("exchange_vertex_names");
  constexpr bool compact_vertices = false;
  // TODO fix
  DistributedGraph<WEdge, compact_vertices> graph(std::move(edges));
  auto remote_vertex_representatives =
      ExchangeVertexNames{graph, comm}.execute(parents);
  timer().stop_and_append();

  timer().synchronize_and_start("rename");
  EdgeProcessor edge_processor{graph};
  edge_processor.rename_edges(parents, remote_vertex_representatives);
  edge_processor.remove_self_loops();

  timer().stop_and_append();

  counter().append("num_edges_after_local_mst_before_deduplication",
                   static_cast<std::int64_t>(graph.edges().size() +
                                             edges.size()),
                   agg_ops);

  timer().synchronize_and_start("duplicate_removal");
  timer().start("sorting_graph_edges");
  ips4o::parallel::sort(graph.edges().begin(), graph.edges().end(),
                        SrcDstWeightOrder<EdgeType>{});
  timer().stop_and_append();
  timer().synchronize_and_start("remove_duplicates");
  graph.edges() =
      DuplicateRemoval::execute(std::span<WEdge const>{graph.edges()}, comm);
  timer().stop_and_append();
  timer().stop_and_append();
  timer().start("combine");
  //default_init_vector<EdgeType> combined_edges(graph.edges().size() +
  //                                             canonical_local_edges.size());
  //parallel_for(0, graph.edges().size(), [&](std::size_t i) {
  //  combined_edges[i] = std::move(graph.edges()[i]);
  //});
  //parallel_for(0, canonical_local_edges.size(), [&](std::size_t i) {
  //  combined_edges[i + graph.edges().size()] =
  //      std::move(canonical_local_edges[i]);
  //});
  timer().stop_and_append();

  timer().start("sort_combined");
  //ips4o::parallel::sort(combined_edges.begin(), combined_edges.end(),
  //                      SrcDstWeightOrder<EdgeType>{});

  timer().stop_and_append();
  //return std::pair{std::move(combined_edges), std::move(mst_edges_)};
  return std::pair{std::move(graph.edges()), std::move(mst_edges_)};
}

} // namespace kamsta
