#pragma once

#include <span>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/local_mst_algorithms/utils.hpp"
#include "kamsta/algorithms/local_preprocessing/boruvka_data_handling.hpp"
#include "kamsta/algorithms/local_preprocessing/local_reduction_boruvka.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/utils/measurements.hpp"

namespace kamsta {
namespace local_boruvka {

/// @brief Filter-Kruskal style recursion around \ref boruvka_respecting_cutedges: contract the
/// light edges first, then filter the heavy ones against the resulting components before
/// contracting them as well. Every phase appends to \param result.
///
/// \ref LocalBoruvkaData::reset() reactivates all vertices for the next phase. Vertices that were
/// deactivated or exhausted before drop out again in the first round of that phase, as the relabeled
/// edges no longer reference them.
template <bool use_global_edge_id, typename EdgeType>
void filter_boruvka_respecting_cutedges_rec(
    LocalBoruvkaData&   data,
    EdgeData<EdgeType>& edge_data,
    BoruvkaResult&      result,
    VertexRange const&  vertex_range,
    double              basecase_degree_threshold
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
    counter().add("local_filter_boruvka_partitions", 1, kamsta::measurements::min_max_sum_agg_ops());
    if (!is_balanced) {
        return run_boruvka(edge_data);
    }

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
        heavy_range = filter(heavy_range, data.parents(), vertex_range);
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

        counter().add("local_filter_boruvka_partitions", 0, kamsta::measurements::min_max_sum_agg_ops());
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
