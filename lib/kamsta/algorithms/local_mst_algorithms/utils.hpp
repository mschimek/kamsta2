#pragma once

#include <cmath>
#include <random>

#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/local_preprocessing/boruvka_data_handling.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/utils/utils.hpp"

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#include <spdlog/stopwatch.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

/// @brief The substeps a local Boruvka is assembled from, see \ref local_boruvka.hpp for the plain
/// one. They are the counterparts of the cut edge respecting substeps in \ref
/// local_reduction_boruvka.hpp, without the minimal cut weights those maintain.
namespace kamsta::local_boruvka {

/// @brief Keeps only the edges (u, v) with u < v, i.e. discards the reverse of every edge and the
/// self loops. A local mst computation needs each undirected edge exactly once, the substeps below
/// update both of its endpoints. Returns the prefix of \param edges holding the remaining ones.
template <typename EdgeType>
std::span<EdgeType> discard_reverse_edges(std::span<EdgeType> edges) {
    default_init_vector<EdgeType> kept_edges(edges.size());
    auto const num_kept_edges = parlay::filter_into_uninitialized(edges, kept_edges, [](auto const& edge) {
        return edge.get_src() < edge.get_dst();
    });
    parallel_for(0u, num_kept_edges, [&](std::size_t i) { edges[i] = kept_edges[i]; });
    return edges.first(num_kept_edges);
}

template <typename EdgeType, typename NormalizeVertex>
void compute_min_edges(
    std::span<std::atomic<LocalEdgeId>> min_edges,
    std::span<LocalEdgeId const>        edge_ids,
    std::span<EdgeType const>           edges,
    std::span<VId const>                vertices,
    NormalizeVertex&&                   normalize_vertex
) {
    parallel_for(0u, vertices.size(), [&](std::size_t i) {
        VId const normalized_v = normalize_vertex(vertices[i]);
        KASSERT(normalized_v < min_edges.size());
        min_edges[normalized_v].store(LOCAL_EDGEID_UNDEFINED, std::memory_order_relaxed);
    });

    auto const& comp = WeightDstLocalIdOrder<EdgeType>{};
    // iterate over all edges in parallel and try to write edge e=(v,u) as min
    // edge for v if e has lower weight (or smaller u) than previous value.
    // each undirected edge is stored once, so both of its endpoints are updated here
    parallel_for(0u, edge_ids.size(), [&](std::size_t i) {
        KASSERT(edge_ids[i] < edges.size());
        auto const& cur_edge             = edges[edge_ids[i]];
        auto&       src_vertex_min_entry = min_edges[normalize_vertex(cur_edge.get_src())];
        atomic_op::write_min(
            src_vertex_min_entry,
            static_cast<std::uint32_t>(edge_ids[i]),
            edges,
            comp,
            LOCAL_EDGEID_UNDEFINED
        );

        auto& dst_vertex_min_entry = min_edges[normalize_vertex(cur_edge.get_dst())];
        atomic_op::write_min(
            dst_vertex_min_entry,
            static_cast<std::uint32_t>(edge_ids[i]),
            edges,
            comp,
            LOCAL_EDGEID_UNDEFINED
        );
    });
}

/**
 * @brief Determine the MST edges of a Borůvka step and perform the local contractions by hooking
 *        the smaller endpoint onto the greater one.
 *
 * Counterpart of \ref determine_mst_edges_cutedges without its cut edge cases, i.e. only its
 * cases 1 and 2c remain.
 *
 * Hooking rule:
 *   parent[smaller_endpoint(e)] = parent[greater_endpoint(e)]
 *
 * Processing cases:
 *   1. No local edges remain -> mark vertex as exhausted and inactive.
 *   2. Minimal local edge exists -> hook the higher-ID endpoint onto the lower-ID one.
 *
 * @tparam EdgeType         Edge representation type. Must provide get_src(),
 *                          get_dst(), and get_weight().
 * @tparam NormalizeVertex  Functor type mapping a vertex ID to a normalized
 *                          local index in [0..n'), where n' is the initial graph size.
 *
 * @param vertices           IN : Global IDs of still-active vertices.
 * @param edges              IN : Local edges of the current Borůvka graph.
 * @param min_edge_index     IN : For each vertex v in @p vertices[0..n), contains the index of the
 * minimal-weight incident edge in @p edges.
 * @param parents            OUT: Hooking information across Borůvka iterations.
 *                                Requires vertex normalization.
 * @param remains_active     OUT: Flags indicating whether each vertex remains active in the next
 * Borůvka round.
 * @param is_vertex_exhausted OUT: Flags indicating whether a vertex has become isolated and should
 * be skipped in further iterations (except in filtering approaches).
 * @param mst_edges          OUT: For each vertex v in @p vertices[0..n), the MST edge ID selected
 * if v is hooked onto another vertex by contracting this edge. Undefined if no such edge is
 * selected.
 * @param normalize_vertex   IN : Functor mapping vertex IDs to normalized indices for array access.
 */
template <bool use_global_edge_id, typename EdgeType, typename NormalizeVertex>
inline void determine_mst_edges(
    std::span<VId const>                      vertices,
    std::span<EdgeType const>                 edges,
    std::span<std::atomic<LocalEdgeId> const> min_edge_index,
    std::span<std::atomic<VId>>               parents,
    std::span<std::uint8_t>                   remains_active,
    std::span<std::uint8_t>                   is_vertex_exhausted,
    std::span<GlobalEdgeId>                   mst_edges,
    NormalizeVertex&&                         normalize_vertex
) {
    parallel_for(0, vertices.size(), [&](size_t i) {
        VId const         v                = vertices[i];
        LocalEdgeId const min_edge_index_v = min_edge_index[normalize_vertex(v)].load(std::memory_order_relaxed);
        if (!is_defined<LocalEdgeId>(min_edge_index_v)) {
            // Case 1: no more edges incident to v
            is_vertex_exhausted[normalize_vertex(v)] = true;
            remains_active[i]                        = false;
            mst_edges[i]                             = GLOBAL_EDGEID_UNDEFINED;
            return;
        }

        // Case 2: we have edges incident to v and therefore also a minimal one
        EdgeType const& min_edge = edges[min_edge_index_v];
        // e = {v,u} is the minimal (undirected) edge incident to v but could be
        // represented by (u,v)
        VId const u = static_cast<VId>(min_edge.get_src()) ^ static_cast<VId>(min_edge.get_dst()) ^ v;

        if (u > v && min_edge_index_v == min_edge_index[normalize_vertex(u)].load(std::memory_order_relaxed)) {
            // break ties in case of pseudo-case root (lower endpoint is chosen)
            // u will be hooked on v as v is smaller endpoint (when processing u in
            // the overall loop)
            parents[normalize_vertex(v)].store(v, std::memory_order_relaxed);
            remains_active[i] = true;
            mst_edges[i]      = GLOBAL_EDGEID_UNDEFINED;
        } else {
            // v is satellite: hook onto u.
            parents[normalize_vertex(v)].store(u, std::memory_order_relaxed);
            remains_active[i] = false;
            if constexpr (use_global_edge_id) {
                mst_edges[i] = min_edge.get_global_id();
            } else {
                mst_edges[i] = min_edge_index_v;
            }
        }
    });
}

inline void add_mst_edges(std::span<GlobalEdgeId const> potential_mst_edges, BoruvkaResult& result) {
    auto num_added_mst_edges =
        parlay::filter_into_uninitialized(potential_mst_edges, result.remaining_span(), [](GlobalEdgeId id) {
            return is_defined<GlobalEdgeId>(id);
        });
    result.commit(num_added_mst_edges);
}

template <typename NormalizeVertex>
void update_parents(
    std::span<VId const> vertices, std::span<std::atomic<VId>> parents, NormalizeVertex&& normalize_vertex
) {
    parallel_for(0, vertices.size(), [&](std::size_t i) {
        VId const v            = vertices[i];
        VId const normalized_v = normalize_vertex(v);
        while (parents[normalized_v] != parents[normalize_vertex(parents[normalized_v])]) {
            parents[normalized_v] = parents[normalize_vertex(parents[normalized_v])].load();
        }
    });
}

template <typename NormalizeVertex>
void compress_parents(std::span<std::atomic<VId>> parents, NormalizeVertex&& normalize_vertex) {
    parallel_for(0, parents.size(), [&](std::size_t i) {
        while (parents[i] != parents[normalize_vertex(parents[i])]) {
            parents[i] = parents[normalize_vertex(parents[i])].load();
        }
    });
}

inline std::size_t remove_non_root_vertices(std::size_t n, LocalBoruvkaData& data) {
    n = parlay::pack_into_uninitialized(data.active_vertices(n), data.is_vertex_root(n), data.next_active_vertices(n));
    data.swap_active_vertices();
    return n;
}

template <typename EdgeType, typename NormalizeVertex>
void relabel_edges(
    std::span<LocalEdgeId>            local_edge_index,
    std::span<EdgeType>               edges,
    std::span<std::atomic<VId> const> parents,
    NormalizeVertex&&                 normalize_vertex
) {
    parallel_for(0, local_edge_index.size(), [&](size_t i) {
        size_t edge_index = local_edge_index[i];
        KASSERT(edge_index < edges.size());
        auto&     edge = edges[edge_index];
        VId const u    = normalize_vertex(static_cast<VId>(edge.get_src()));
        VId const v    = normalize_vertex(static_cast<VId>(edge.get_dst()));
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

template <typename EdgeType>
std::size_t remove_self_loops(std::size_t m, EdgeData<EdgeType>& edge_data) {
    auto edge_ids         = edge_data.edge_idxs(m);
    auto is_not_self_loop = [&](size_t i) noexcept {
        return !(is_bit_set(edge_ids[i], 0));
    };
    auto self_loop_input = parlay::delayed_seq<bool>(edge_ids.size(), is_not_self_loop);

    m = parlay::pack_into_uninitialized(edge_ids, self_loop_input, edge_data.next_edge_idxs(m));
    edge_data.swap_edge_idxs();
    return m;
}

/// Logs the local graph a Boruvka round started on and how long the round took, the local
/// counterpart of \ref internal::log_boruvka_round. \p recursion_level is the filter-Boruvka
/// recursion path, so it yields the same indentation and label as the surrounding recursion log
/// lines, and \p watch is the stopwatch started when the round began.
inline void log_boruvka_round(
    std::string const&       recursion_level,
    std::size_t              iteration,
    std::size_t              num_vertices,
    std::size_t              num_edges,
    spdlog::stopwatch const& watch
) {
    auto logger = spdlog::get("root");
    if (!logger) {
        return;
    }
    SPDLOG_LOGGER_INFO(
        logger,
        "{}[{}] local boruvka round {}: {:>12} vertices, {:>12} edges in {} secs.",
        std::string(recursion_level.size() * 2, ' '),
        recursion_level.empty() ? "root" : recursion_level,
        iteration,
        num_vertices,
        num_edges,
        watch
    );
}

/// Logs the split a partitioning step produced, the degenerate ones included: there the numbers are
/// what the fallback to a plain contraction is based on. \p recursion_level is as in \ref
/// log_boruvka_round.
inline void log_partitioning(
    std::string const& recursion_level,
    Weight             pivot,
    std::size_t        num_light_edges,
    std::size_t        num_heavy_edges,
    bool               is_balanced
) {
    auto logger = spdlog::get("root");
    if (!logger) {
        return;
    }
    std::size_t const num_edges = num_light_edges + num_heavy_edges;
    SPDLOG_LOGGER_INFO(
        logger,
        "{}[{}] partition{}: pivot {}, {:>12} light, {:>12} heavy edges ({:.3f} light)",
        std::string(recursion_level.size() * 2, ' '),
        recursion_level.empty() ? "root" : recursion_level,
        is_balanced ? "" : " degenerate, contracting directly",
        pivot,
        num_light_edges,
        num_heavy_edges,
        num_edges == 0 ? 0.0 : static_cast<double>(num_light_edges) / static_cast<double>(num_edges)
    );
}

template <typename EdgeType>
void print_debug_output(
    [[maybe_unused]] std::size_t         num_active_vertices,
    [[maybe_unused]] LocalBoruvkaData&   data,
    [[maybe_unused]] EdgeData<EdgeType>& edge_data,
    [[maybe_unused]] BoruvkaResult&      result
) {
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local edges: {}", edge_data.edges());
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "local vertices: {}", data.active_vertices(num_active_vertices));
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "parents: {}", get_standard_vector(data.parents()));
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "min incided edges: {}", get_standard_vector(data.min_incident_edges()));
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "mst edges: {}", result.committed_span());
}

// the substeps of the filter-Kruskal style recursion around the phases above, see \ref
// filter_boruvka.hpp and \ref local_reduction_filter_boruvka.hpp

/// @brief The fraction of the split \ref get_pivot aimed at that a side has to actually reach for
/// the partitioning to count as progress. At \p balance_ratio 0.5 the bounds below are the classic
/// "neither side may hold less than 10% of the edges".
inline constexpr double min_realized_fraction = 0.2;

/// @brief Whether the partitioning degenerated, i.e. one side holds so little that recursing on it
/// does not pay for the partitioning. Judged against \param balance_ratio, the light fraction the
/// pivot aimed at, so that a deliberately skewed split is not rejected for being skewed.
inline bool is_unbalanced(std::size_t num_edges, std::size_t num_light_edges, double balance_ratio) {
    if (num_edges == 0) {
        return true;
    }
    double const light_fraction = static_cast<double>(num_light_edges) / static_cast<double>(num_edges);
    return light_fraction < min_realized_fraction * balance_ratio
           || (1.0 - light_fraction) < min_realized_fraction * (1.0 - balance_ratio);
}

/// @brief Samples a weight splitting \param edges into a \param balance_ratio fraction of light
/// edges and the rest heavy. A ratio below 0.5 skews the split towards the heavy side, which the
/// filtering then thins out before it is contracted.
template <typename EdgeType>
Weight get_pivot(std::span<EdgeType> edges, double balance_ratio = 0.25) {
    if (edges.size() == 0) {
        return 1;
    }
    if (edges.size() <= 2) {
        return edges[0].get_weight();
    }
    std::mt19937                               gen(0u);
    std::uniform_int_distribution<std::size_t> distrib(0u, edges.size() - 1u);
    std::size_t const     num_samples = 32u * static_cast<std::size_t>(std::ceil(std::log2(edges.size())));
    std::vector<EdgeType> samples(num_samples);
    for (std::size_t i = 0; i < num_samples; ++i) {
        samples[i] = edges[distrib(gen)];
    }
    std::sort(samples.begin(), samples.end(), WeightOrder<EdgeType>{});
    std::size_t const sample_idx =
        std::min(static_cast<std::size_t>(static_cast<double>(num_samples) * balance_ratio), num_samples - 1u);
    return samples[sample_idx].get_weight();
}

template <typename EdgeType>
auto partition(std::span<EdgeType> edges, double balance_ratio = 0.25, std::string const& recursion_level = "") {
    Weight pivot = get_pivot(edges, balance_ratio);
    auto const is_light = [&](auto const& edge) noexcept {
        return edge.get_weight() <= pivot;
    };
    std::size_t const num_edges = edges.size();

    std::size_t const num_light_edges = parlay::count_if(edges, is_light);
    KASSERT(num_light_edges <= num_edges);
    bool const is_balanced = !is_unbalanced(num_edges, num_light_edges, balance_ratio);
    log_partitioning(recursion_level, pivot, num_light_edges, num_edges - num_light_edges, is_balanced);
    if (!is_balanced) {
        return std::make_tuple(std::span<EdgeType>{}, std::span<EdgeType>{}, false, Weight{0});
    }
    auto is_light_edges =
        parlay::delayed_tabulate(edges.size(), [&](std::size_t idx) noexcept { return is_light(edges[idx]); });
    auto [partitioned_edges, num_heavy] = parlay::internal::split_two(edges, is_light_edges);
    KASSERT(num_light_edges == edges.size() - num_heavy);
    std::span<EdgeType> light_range = edges.first(num_light_edges);
    std::span<EdgeType> heavy_range = edges.subspan(num_light_edges);
    // default_init_vector<EdgeType> light_edges(num_light_edges);
    // default_init_vector<EdgeType> heavy_edges(edges.size() - num_light_edges);
    // parlay::filter_into_uninitialized(edges, light_edges, is_light);
    // parlay::filter_into_uninitialized(edges, heavy_edges, std::not_fn(is_light));
    parallel_for(0, num_heavy, [&](std::size_t i) { heavy_range[i] = partitioned_edges[i]; });
    parallel_for(0, num_light_edges, [&](std::size_t i) { light_range[i] = partitioned_edges[i + num_heavy]; });
    return std::make_tuple(light_range, heavy_range, true, pivot);
}

template <typename EdgeType>
std::span<EdgeType> filter(std::span<EdgeType> edges, std::span<std::atomic<VId>> parents, VertexRange vertex_range) {
    auto vertex_normalizer = [&](VId v) {
        return vertex_range.to_local_index(v);
    };
    parallel_for(0, edges.size(), [&](size_t i) {
        auto&     e     = edges[i];
        VId const u     = vertex_normalizer(e.get_src());
        VId const v     = vertex_normalizer(e.get_dst());
        VId const new_u = parents[u].load(std::memory_order_relaxed);
        VId const new_v = parents[v].load(std::memory_order_relaxed);
        e.set_src(new_u);
        e.set_dst(new_v);
    });
    auto is_self_loop = [](auto const& edge) noexcept {
        return edge.get_dst() == edge.get_src();
    };
    auto filtered_edges = parlay::filter(edges, std::not_fn(is_self_loop));
    parallel_for(0, filtered_edges.size(), [&](std::size_t i) { edges[i] = filtered_edges[i]; });
    return std::span(edges.data(), filtered_edges.size());
}

} // namespace kamsta::local_boruvka
