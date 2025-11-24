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

template <typename EdgeType> auto get_nonlocal_edges(EdgeView<EdgeType> view) {
  auto const &range = view.vertex_range();
  auto normalize = [&](VId v) { return range.to_local_index(v); };
  auto nonlocal_edges = parlay::filter(view.edges(), [&](auto const &edge) {
    return !range.is_strictly_contained(edge);
  });
  return nonlocal_edges;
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
} // namespace internal

template <typename EdgeType>
default_init_vector<EdgeType>
local_vertex_contraction(default_init_vector<EdgeType> edges,
                         VertexRange vertex_range,
                         default_init_vector<GlobalEdgeId> &mst_edges,
                         bool use_filtering, mpi::MultithreadComm const &comm) {
  using namespace kamping::measurements;

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "edges: {}", edges);
  default_init_vector<std::atomic<VId>> parents(vertex_range.size());
  {
    timer().synchronize_and_start("local_vertex_contraction_preprocessing");
    EdgeView<EdgeType> edge_view(std::span{edges}, vertex_range, false);
    auto min_cut_weights = compute_min_cut_weights(edge_view);
    timer().start("local_vertex_contraction_get_local_edges");
    auto relevant_local_edges =
        get_relevant_local_edges(edge_view, std::span{min_cut_weights});
    timer().stop_and_append();
    timer().start("local_vertex_contraction_get_local_edges");
    auto non_local_edges_ = get_nonlocal_edges(edge_view);
    timer().stop_and_append();
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "min cut weights: {}",
                        get_standard_vector(std::span{min_cut_weights}));
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "relevant local edges: {}",
                        relevant_local_edges);
    timer().stop_and_append();
    timer().synchronize_and_start("local_vertex_contraction_boruvka");

    auto run_local_boruvka = [&]() {
      if (use_filtering) {
        return local_boruvka::filter_boruvka_respecting_cutedges(
            std::span<EdgeType>{relevant_local_edges.data(),
                                relevant_local_edges.size()},
            vertex_range, min_cut_weights, std::span{parents});
      } else {

        return boruvka_respecting_cutedges(
            std::span<EdgeType>{relevant_local_edges.data(),
                                relevant_local_edges.size()},
            vertex_range, min_cut_weights, std::span{parents});
      }
    };
    auto mst_edges_from_contraction = run_local_boruvka();
    timer().stop_and_append();
    timer().synchronize_and_start("local_vertex_contraction_relabel_local");
    {
      auto vertex_normalizer = [&](VId v) {
        return vertex_range.to_local_index(v);
      };
      internal::relabel_edges(std::span{relevant_local_edges},
                              std::span{parents}, vertex_normalizer);
      auto filtered =
          internal::remove_self_loops(std::span{relevant_local_edges});
      relevant_local_edges.resize(filtered.size());
    }
    timer().stop_and_append();
    // TODO do properly
    mst_edges.insert(mst_edges.end(), mst_edges_from_contraction.begin(),
                     mst_edges_from_contraction.end());
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "mst edge ids: {}", mst_edges);
    timer().synchronize_and_start("sorting_non_local");
    ips4o::parallel::sort(non_local_edges_.begin(), non_local_edges_.end(),
                          SrcDstIdOrder<EdgeType>{});
    timer().stop_and_append();
    if (comm.rank() == 333) {
      std::cout << non_local_edges_.front() << std::endl;
    }
  }

  timer().synchronize_and_start("sorting_before_exchange");
  ips4o::parallel::sort(edges.begin(), edges.end(), SrcDstIdOrder<EdgeType>{});
  timer().stop_and_append();
  timer().synchronize_and_start("exchange_vertex_names");
  constexpr bool compact_vertices = false;
  DistributedGraph<WEdgeId, compact_vertices> graph(std::move(edges));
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
                   static_cast<std::int64_t>(graph.edges().size()), agg_ops);

  timer().synchronize_and_start("duplicate_removal");
  timer().start("sorting");
  ips4o::parallel::sort(graph.edges().begin(), graph.edges().end(),
                        SrcDstWeightIdOrder<EdgeType>{});
  timer().stop_and_append();
  timer().synchronize_and_start("remove_duplicates");
  graph.edges() =
      DuplicateRemoval::execute(std::span<WEdgeId const>{graph.edges()}, comm);
  timer().stop_and_append();
  timer().stop_and_append();
  return std::move(graph.edges());
}

} // namespace kamsta
