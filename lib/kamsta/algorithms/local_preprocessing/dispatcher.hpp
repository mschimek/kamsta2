#pragma once

#include <kamping/measurements/counter.hpp>

#include "kamsta/algorithms/local_preprocessing/local_edge_statistics.hpp"
#include "kamsta/algorithms/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {
/// @brief Applies the configured local reduction to \param edges in place. Returns the prefix of
/// \param edges holding the remaining edges, plus the locally computed mst edges.
template <typename EdgeType>
std::pair<std::span<EdgeType>, default_init_vector<EdgeType>>
preprocessing_inplace(AlgoParameters const& algo_params, std::span<EdgeType> edges, mpi::CommCtxView ctx) {
    using namespace kamping::measurements;
    auto const agg_ops           = {GlobalAggregationMode::sum, GlobalAggregationMode::max, GlobalAggregationMode::min};
    auto       report_number_mst_edges = [&](std::size_t num) {
        counter().append("locally_computed_mst_edges", static_cast<std::int64_t>(num), agg_ops);
    };
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt ::runtime("graph input: {}"), edges);
    EdgeView<EdgeType> edge_view(std::span<EdgeType const>{edges}, false);
    auto const         vertex_range = edge_view.vertex_range();
    counter().append("num_edges_before_local_reduction", static_cast<std::int64_t>(edges.size()), agg_ops);
    counter().append("num_vertices_before_local_reduction", static_cast<std::int64_t>(vertex_range.size()), agg_ops);
    default_init_vector<EdgeType> mst_edges;
    if (algo_params.local_reduction.level == LocalReductionLevel::none) {
        report_number_mst_edges(0U);
        return std::make_pair(edges, std::move(mst_edges));
    }
    // execute local preprocessing only if the graph is sufficiently local
    auto const edge_stats = compute_edge_stats(edge_view.edges().size(), edge_view.get_num_strictly_contained_edges());
    if (edge_stats.local_edge_ratio() < algo_params.local_reduction.edge_threshold) {
        report_number_mst_edges(0U);
        return std::make_pair(edges, std::move(mst_edges));
    }

    switch (algo_params.local_reduction.level) {
        case kamsta::LocalReductionLevel::local_edge_reduction: {
            auto const vertex_locator     = make_vertex_locator(std::span<EdgeType const>{edges});
            auto const owned_vertex_range = owned_vertices(vertex_range, vertex_locator);
            discard_local_non_mst_edges(edges, vertex_range, owned_vertex_range, true);
            break;
        }
        case kamsta::LocalReductionLevel::local_contraction:
        case kamsta::LocalReductionLevel::reduce_edges_then_contract: {
            // edges is contracted in place, only its prefix remains
            auto contraction_result = local_vertex_contraction(edges, vertex_range, algo_params, ctx);
            edges                   = contraction_result.edges;
            mst_edges               = std::move(contraction_result.mst_edges);
            break;
        }
        case kamsta::LocalReductionLevel::local_contraction_then_kruskal: {
            SPDLOG_LOGGER_INFO(spdlog::get("root"), "run local contract and kruskal:");
            auto contraction_result = local_vertex_contraction(edges, vertex_range, algo_params, ctx);
            edges                   = contraction_result.edges;
            SPDLOG_LOGGER_INFO(spdlog::get("gather"), "run local contract and kruskal: edges {}", edges.size());
            mst_edges = std::move(contraction_result.mst_edges);

            discard_local_non_mst_edges(
                edges,
                contraction_result.vertex_range,
                contraction_result.owned_vertex_range,
                true
            );
            SPDLOG_LOGGER_INFO(spdlog::get("gather"), "run local contract and kruskal: edges {}", edges.size());
            break;
        }
        case kamsta::LocalReductionLevel::none: {
            break;
        }
        default:
            break;
    }
    report_number_mst_edges(mst_edges.size());
    return std::make_pair(edges, std::move(mst_edges));
}
} // namespace kamsta
