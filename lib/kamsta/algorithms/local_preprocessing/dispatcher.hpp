#pragma once

#include <kamping/measurements/counter.hpp>

#include "kamsta/algorithms/local_preprocessing/local_edge_statistics.hpp"
#include "kamsta/algorithms/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {

/// @brief What the distributed phases start from: the edges that survived the local reduction, each
/// tagged with the index of the \ref reference_edges entry it came from, those reference edges,
/// which still carry the original endpoints, and the mst edges the reduction found itself.
///
/// The ids are local indices, not global edge ids - see \ref rewrite_edge_ids.
template <typename RefEdgeType, typename EdgeType>
struct LocalPreprocessingResult {
    default_init_vector<EdgeType>    edges;
    default_init_vector<RefEdgeType> reference_edges;
    default_init_vector<RefEdgeType> mst_edges;
};

/// @brief Applies the configured local reduction to \param edges, which it consumes.
template <typename RefEdgeType, typename EdgeType>
LocalPreprocessingResult<RefEdgeType, EdgeType> preprocessing(
    AlgoParameters const& algo_params, default_init_vector<RefEdgeType>&& edges, mpi::CommCtxView ctx
) {
    using namespace kamping::measurements;
    using Result                 = LocalPreprocessingResult<RefEdgeType, EdgeType>;
    auto const agg_ops           = {GlobalAggregationMode::sum, GlobalAggregationMode::max, GlobalAggregationMode::min};
    auto       report_number_mst_edges = [&](std::size_t num) {
        counter().append("locally_computed_mst_edges", static_cast<std::int64_t>(num), agg_ops);
    };
    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt ::runtime("graph input: {}"), edges);
    EdgeView<RefEdgeType> edge_view(std::span<RefEdgeType const>{edges}, false);
    auto const            vertex_range = edge_view.vertex_range();
    counter().append("num_edges_before_local_reduction", static_cast<std::int64_t>(edges.size()), agg_ops);
    counter().append("num_vertices_before_local_reduction", static_cast<std::int64_t>(vertex_range.size()), agg_ops);

    // the edges are their own reference: nothing renamed them
    auto unreduced = [&] {
        auto augmented = augment_with_local_ids<EdgeType>(edges);
        return Result{std::move(augmented), std::move(edges), {}};
    };

    if (algo_params.local_reduction.level == LocalReductionLevel::none) {
        report_number_mst_edges(0U);
        return unreduced();
    }
    // execute local preprocessing only if the graph is sufficiently local
    auto const edge_stats = compute_edge_stats(edge_view.edges().size(), edge_view.get_num_strictly_contained_edges());
    if (edge_stats.local_edge_ratio() < algo_params.local_reduction.edge_threshold) {
        report_number_mst_edges(0U);
        return unreduced();
    }

    switch (algo_params.local_reduction.level) {
        case kamsta::LocalReductionLevel::local_edge_reduction: {
            auto const             vertex_locator     = make_vertex_locator(std::span<RefEdgeType const>{edges});
            auto const             owned_vertex_range = owned_vertices(vertex_range, vertex_locator);
            std::span<RefEdgeType> remaining{edges};
            discard_local_non_mst_edges(remaining, vertex_range, owned_vertex_range, true);
            edges.resize(remaining.size());
            report_number_mst_edges(0U);
            return unreduced();
        }
        case kamsta::LocalReductionLevel::local_contraction:
        case kamsta::LocalReductionLevel::reduce_edges_then_contract: {
            auto result = local_vertex_contraction<RefEdgeType, EdgeType>(std::move(edges), vertex_range, algo_params, ctx);
            report_number_mst_edges(result.mst_edges.size());
            return Result{std::move(result.edges), std::move(result.reference_edges), std::move(result.mst_edges)};
        }
        case kamsta::LocalReductionLevel::local_contraction_then_kruskal: {
            SPDLOG_LOGGER_INFO(spdlog::get("root"), "run local contract and kruskal:");
            auto result = local_vertex_contraction<RefEdgeType, EdgeType>(std::move(edges), vertex_range, algo_params, ctx);
            SPDLOG_LOGGER_INFO(spdlog::get("gather"), "run local contract and kruskal: edges {}", result.edges.size());

            std::span<EdgeType> remaining{result.edges};
            discard_local_non_mst_edges(remaining, result.vertex_range, result.owned_vertex_range, true);
            result.edges.resize(remaining.size());
            compact_reference_edges(result.edges, result.reference_edges);
            SPDLOG_LOGGER_INFO(spdlog::get("gather"), "run local contract and kruskal: edges {}", result.edges.size());
            report_number_mst_edges(result.mst_edges.size());
            return Result{std::move(result.edges), std::move(result.reference_edges), std::move(result.mst_edges)};
        }
        default:
            break;
    }
    report_number_mst_edges(0U);
    return unreduced();
}
} // namespace kamsta
