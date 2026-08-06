#pragma once

#include <span>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/local_preprocessing/boruvka_data_handling.hpp"
#include "kamsta/algorithms/local_preprocessing/local_reduction_boruvka.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/utils/measurements.hpp"

namespace kamsta {
namespace local_boruvka {

inline bool is_unbalanced(std::size_t num_edges, std::size_t num_light_edges) {
    std::int64_t const difference = std::abs(std::int64_t(num_edges) - std::int64_t(num_light_edges));
    double const       ratio      = static_cast<double>(difference) / static_cast<double>(num_edges);
    return std::abs(0.5 - ratio) > 0.4;
}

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
    std::size_t const sample_idx = static_cast<std::size_t>(static_cast<double>(num_samples) * balance_ratio);
    return samples[sample_idx].get_weight();
}

template <typename EdgeType>
auto partition(std::span<EdgeType> edges, double balance_ratio = 0.25) {
    Weight     pivot    = get_pivot(edges, balance_ratio);
    auto const is_light = [&](auto const& edge) noexcept {
        return edge.get_weight() <= pivot;
    };
    std::size_t const num_edges       = edges.size();
    std::size_t const num_light_edges = parlay::count_if(edges, is_light);
    KASSERT(num_light_edges <= num_edges);
    if (is_unbalanced(num_edges, num_light_edges)) {
        return std::make_tuple(std::span<EdgeType>{}, std::span<EdgeType>{}, false, Weight{0});
    }
    std::span<EdgeType>           light_range = edges.first(num_light_edges);
    std::span<EdgeType>           heavy_range = edges.subspan(num_light_edges);
    default_init_vector<EdgeType> light_edges(num_light_edges);
    default_init_vector<EdgeType> heavy_edges(edges.size() - num_light_edges);
    parlay::filter_into_uninitialized(edges, light_edges, is_light);
    parlay::filter_into_uninitialized(edges, heavy_edges, std::not_fn(is_light));
    parallel_for(0, heavy_edges.size(), [&](std::size_t i) { heavy_range[i] = heavy_edges[i]; });
    parallel_for(0, light_edges.size(), [&](std::size_t i) { light_range[i] = light_edges[i]; });

    return std::make_tuple(light_range, heavy_range, true, pivot);
}

template <typename EdgeType>
std::span<EdgeType>
filter(std::span<EdgeType> edges, std::span<std::atomic<VId>> parents, VertexRange vertex_range, Weight pivot) {
    auto vertex_normalizer = [&](VId v) {
        return vertex_range.to_local_index(v);
    };
    // spdlog::get("gather")->debug("range: {}", vertex_range);
    // spdlog::get("gather")->debug("edges: {}", vertex_range);
    // spdlog::get("gather")->debug("parents: {}", parents);
    parallel_for(0, edges.size(), [&](size_t i) {
        auto&      e        = edges[i];
        VId const  u        = vertex_normalizer(e.get_src());
        VId const  v        = vertex_normalizer(e.get_dst());
        bool const is_light = e.get_weight() <= pivot; // will be filtered out
        VId const  new_u    = is_light ? VId{0u} : parents[u].load(std::memory_order_relaxed);
        VId const  new_v    = is_light ? VId{0u} : parents[v].load(std::memory_order_relaxed);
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

/// @brief Filter-Kruskal style recursion around \ref boruvka_respecting_cutedges: contract the
/// light edges first, then filter the heavy ones against the resulting components before
/// contracting them as well. Every phase appends to \param result.
///
/// \ref LocalBoruvkaData::reset() reactivates all vertices for the next phase. Vertices that were
/// deactivated or exhausted before drop out again in the first round of that phase, as the relabeled
/// edges no longer reference them.
template <bool use_global_edge_id, typename EdgeType>
void filter_boruvka_respecting_cutedges_rec(
    LocalBoruvkaData&  data,
    EdgeData<EdgeType>& edge_data,
    BoruvkaResult&     result,
    VertexRange const& vertex_range,
    double             basecase_degree_threshold
) {
    using namespace kamping::measurements;
    auto run_boruvka = [&](EdgeData<EdgeType>& edges_of_phase) {
        timer().start("filter_boruvka_contract");
        data.reset();
        boruvka_respecting_cutedges<use_global_edge_id>(data, edges_of_phase, result, vertex_range);
        timer().stop_and_add();
    };

    if (data.get_initial_n() <= 1 || edge_data.edges().empty()) {
        return;
    }
    // too few edges left to amortize partitioning and filtering
    if (static_cast<double>(edge_data.edges().size())
        < basecase_degree_threshold * static_cast<double>(data.get_initial_n())) {
        return run_boruvka(edge_data);
    }

    timer().start("filter_boruvka_partition");
    auto [light_range, heavy_range, is_balanced, pivot] = partition(edge_data.edges());
    timer().stop_and_add();
    if (!is_balanced) {
        return run_boruvka(edge_data);
    }
    counter().add("local_filter_boruvka_partitions", 1, kamsta::measurements::min_max_sum_agg_ops());

    {
        EdgeData<EdgeType> light_edges_data(light_range);
        data.reset();
        filter_boruvka_respecting_cutedges_rec<use_global_edge_id>(
            data,
            light_edges_data,
            result,
            vertex_range,
            basecase_degree_threshold
        );
    }
    {
        timer().start("filter_boruvka_filter");
        heavy_range = filter(heavy_range, data.parents(), vertex_range, pivot);
        timer().stop_and_add();
        EdgeData<EdgeType> heavy_edges_data(heavy_range);
        run_boruvka(heavy_edges_data);
    }
}

/// @brief Filtering counterpart of \ref boruvka_respecting_cutedges. Note that it renames the
/// endpoints of \param local_edges_ to their representatives.
///
/// \param basecase_degree_threshold is the average degree below which partitioning and filtering no
/// longer amortize and the remaining edges are contracted directly.
template <bool use_global_edge_id, typename EdgeType>
default_init_vector<GlobalEdgeId> filter_boruvka_respecting_cutedges(
    std::span<EdgeType>                  local_edges_,
    VertexRange const&                   vertex_range,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights_,
    std::span<std::atomic<VId>>          parents_,
    double                               basecase_degree_threshold = 3.0
) {
    using namespace kamping::measurements;
    // a rank whose recursion bails out early never reaches some of the phases, so their keys are
    // created here on every rank - kamping requires the timer tree to be identical across the ranks
    for (auto const& phase: {"filter_boruvka_partition", "filter_boruvka_filter", "filter_boruvka_contract"}) {
        timer().start(phase);
        timer().stop_and_add();
    }

    std::size_t const n_initial = vertex_range.size();
    LocalBoruvkaData  data(n_initial, vertex_range, parents_, min_cut_weights_);
    EdgeData          edge_data(local_edges_);
    BoruvkaResult     result(n_initial);
    filter_boruvka_respecting_cutedges_rec<use_global_edge_id>(
        data,
        edge_data,
        result,
        vertex_range,
        basecase_degree_threshold
    );

    auto mst_edge_ids = std::move(result.underlying_storage());
    mst_edge_ids.resize(result.size());
    return mst_edge_ids;
}
} // namespace local_boruvka

} // namespace kamsta
