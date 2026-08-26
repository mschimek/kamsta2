#pragma once

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/algorithms/local_mst_algorithms/filter_boruvka.hpp"
#include "kamsta/algorithms/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/local_preprocessing/local_reduction_boruvka.hpp"
#include "kamsta/algorithms/local_preprocessing/local_reduction_filter_boruvka.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/edge_view.hpp"

namespace kamsta {

/// @brief For each vertex, the lightest incident edge leaving \param owned_range. Indexed by the
/// full vertex range, as is everything the local Boruvka works on.
template <typename EdgeType>
default_init_vector<std::atomic<EdgeIdWeight>>
compute_min_cut_weights(EdgeView<EdgeType> edgeview, VertexRange owned_range) {
    auto const comp = [](EdgeIdWeight const& lhs, EdgeIdWeight const& rhs) {
        return std::tie(lhs.weight, lhs.edge_id) < std::tie(rhs.weight, rhs.edge_id);
    };
    auto const&                                    range = edgeview.vertex_range();
    auto const&                                    edges = edgeview.edges();
    default_init_vector<std::atomic<EdgeIdWeight>> min_cut_weights(range.size());
    parallel_for(0, range.size(), [&](size_t i) {
        min_cut_weights[i] = EdgeIdWeight{LOCAL_EDGEID_UNDEFINED, WEIGHT_MAX};
    });

    auto normalize = [&](VId v) {
        return range.to_local_index(v);
    };

    parallel_for(0, edges.size(), [&](std::size_t i) {
        auto const& edge = edges[i];
        if (owned_range.is_contained(edge))
            return;
        LocalEdgeId const  e_id = static_cast<LocalEdgeId>(i);
        EdgeIdWeight const id_weight{e_id, edge.get_weight()};
        min_cut_weight::write_min(min_cut_weights[normalize(edge.get_src())], id_weight, comp);
    });
    return min_cut_weights;
}

template <typename EdgeType>
auto get_relevant_local_edges(
    EdgeView<EdgeType>                   view,
    std::span<std::atomic<EdgeIdWeight>> min_cut_weights,
    VertexRange                          owned_range,
    bool                                 compact                  = true,
    bool                                 apply_cut_weight_filter  = true
) {
    auto const& range     = view.vertex_range();
    auto        normalize = [&](VId v) {
        return range.to_local_index(v);
    };
    auto predicate = [&](auto const& edge) {
        if (!owned_range.is_contained(edge) || (edge.get_src() > edge.get_dst())) {
            return false;
        }
        // the cut weights only say which edges the contraction can pick, so an edge they exclude is
        // still an mst candidate. Dropping them is only sound for a caller that keeps them elsewhere
        if (!apply_cut_weight_filter) {
            return true;
        }
        auto const w = edge.get_weight();
        bool const is_heavier_than_cut_edge_src =
            min_cut_weights[normalize(edge.get_src())].load(std::memory_order::relaxed).weight < w;
        bool const is_heavier_than_cut_edge_dst =
            min_cut_weights[normalize(edge.get_dst())].load(std::memory_order::relaxed).weight < w;
        bool const is_not_heavier_than_cut_edges = !is_heavier_than_cut_edge_src || !is_heavier_than_cut_edge_dst;
        return is_not_heavier_than_cut_edges;
    };
    // default_init_vector<std::uint8_t> boolean_seq(view.edges().size());
    // parallel_for(0, boolean_seq.size(), [&](std::size_t i) {
    //   boolean_seq[i] = predicate(view.edges()[i]);
    // });
    auto boolean_seq =
        parlay::delayed_tabulate(view.edges().size(), [&](std::size_t i) { return predicate(view.edges()[i]); });
    auto                              indices = parlay::pack_index<std::uint32_t>(boolean_seq);
    default_init_vector<LocalWEdgeId> relevant_edges(indices.size());
    parallel_for(0u, relevant_edges.size(), [&](std::size_t i) {
        auto const  index = indices[i];
        auto const& edge  = view.edges()[index];
        if (compact) {
            relevant_edges[i].set_src(range.to_local_index(edge.get_src()));
            relevant_edges[i].set_dst(range.to_local_index(edge.get_dst()));
        } else {
            relevant_edges[i].set_src(edge.get_src());
            relevant_edges[i].set_dst(edge.get_dst());
        }
        relevant_edges[i].set_weight(edge.get_weight());
        relevant_edges[i].set_edge_id(index);
    });
    return relevant_edges;
}

// Edges with an endpoint outside \param owned_range, with global endpoints. Only these can require a name exchange.
template <typename EdgeType>
auto get_edges_leaving_owned_range(EdgeView<EdgeType> view, VertexRange owned_range) {
    auto predicate = [&](auto const& edge) {
        return !owned_range.is_contained(edge);
    };
    // filter_into_uninitialized materializes the flags internally, so the predicate is evaluated once; sizing the
    // output with an upper bound avoids a separate counting pass and costs nothing, as default init touches no page
    default_init_vector<EdgeType> cut_edges(view.edges().size());
    auto const                    num_cut_edges = parlay::filter_into_uninitialized(view.edges(), cut_edges, predicate);
    cut_edges.resize(num_cut_edges);
    return cut_edges;
}

/// @brief The local mst of \param relevant_edges, i.e. of the edges inside the owned range, as the
/// smaller instance the cut edge respecting contraction then runs on. An edge the local mst leaves
/// out is the heaviest edge of a cycle, so no mst of the whole graph contains it either. \param
/// relevant_edges is consumed: the filtering renames and reorders it.
template <typename EdgeType>
default_init_vector<LocalWEdgeId> reduce_to_local_mst(
    std::span<LocalWEdgeId>   relevant_edges,
    std::span<EdgeType const> edges,
    VertexRange               vertex_range,
    VertexRange               shifted_vertex_range,
    double                    basecase_degree_threshold
) {
    constexpr bool use_global_edge_id = true; // the ids of relevant_edges index into edges
    auto const     mst_ids            = local_boruvka::filter_boruvka<use_global_edge_id>(
        relevant_edges,
        shifted_vertex_range,
        basecase_degree_threshold
    );
    default_init_vector<LocalWEdgeId> reduced_edges(mst_ids.size());
    parallel_init(reduced_edges, [&](std::size_t i) {
        auto const id = mst_ids[i];
        KASSERT(id < edges.size());
        auto const& edge = edges[id];
        return LocalWEdgeId{
            static_cast<LocalVId>(vertex_range.to_local_index(edge.get_src())),
            static_cast<LocalVId>(vertex_range.to_local_index(edge.get_dst())),
            edge.get_weight(),
            static_cast<LocalEdgeId>(id)
        };
    });
    return reduced_edges;
}

namespace internal {
/// @brief The edges of \param edges that can still end up in the mst: those leaving the owned range,
/// followed by the ones \param reduced_edges survived with, each with its reverse edge. An edge
/// inside the owned range that the local mst left out is the heaviest edge of a cycle, so no mst of
/// the whole graph contains it either.
///
/// The contraction has renamed \param reduced_edges by now, so the survivors are read back out of
/// \param edges, which still holds them under their original endpoints. The ones it contracted are
/// self loops by now and are left out here instead of being removed after the renaming.
template <typename EdgeType>
default_init_vector<EdgeType> keep_mst_candidates(
    std::span<EdgeType const>     edges,
    std::span<EdgeType const>     non_relevant_edges,
    std::span<LocalWEdgeId const> reduced_edges
) {
    auto const is_needed = parlay::delayed_tabulate(reduced_edges.size(), [&](std::size_t i) noexcept {
        return reduced_edges[i].get_src() != reduced_edges[i].get_dst();
    });
    auto const        surviving = parlay::pack_index<std::uint64_t>(is_needed);
    std::size_t const offset    = non_relevant_edges.size();

    // a reduced edge still knows its position in \param edges, so the survivors are gathered from
    // there rather than rebuilt - the reduction has renamed their endpoints by now
    default_init_vector<EdgeType> candidates(offset + (2u * surviving.size()));
    parallel_for(0u, offset, [&](std::size_t i) { candidates[i] = non_relevant_edges[i]; });
    parallel_for(0u, surviving.size(), [&](std::size_t i) {
        auto const index = reduced_edges[surviving[i]].get_edge_id();
        KASSERT(index < edges.size());
        auto const& original = edges[index];
        auto        reversed = original;
        reversed.set_src(original.get_dst());
        reversed.set_dst(original.get_src());
        candidates[offset + (2u * i)]      = original;
        candidates[offset + (2u * i) + 1u] = reversed;
    });
    return candidates;
}

template <typename EdgeType>
auto write_mst_edges(std::span<GlobalEdgeId> mst_ids, std::span<EdgeType> edges) {
    default_init_vector<EdgeType> mst(mst_ids.size());
    parallel_for(0u, mst_ids.size(), [&](std::size_t i) {
        auto const index = mst_ids[i];
        KASSERT(index < edges.size());
        mst[i] = edges[index];
    });
    return mst;
}

/// @brief Replaces the representatives in \param parents by ids from a globally consecutive range,
/// so that the vertex range of the contracted graph is as large as its number of vertices.
///
/// A vertex survives the contraction iff it is its own representative. A boundary vertex outside
/// \param owned_range always does: no relevant edge is incident to it, so the local Boruvka leaves
/// it isolated - which is what lets the rank sharing it derive the same new id for it, exactly as in
/// \ref CompactVertices. Numbering the survivors in id order keeps the renaming monotone, so a
/// globally sorted edge array stays sorted.
///
/// The survivors are the roots of the contraction, which is a superset of the vertices that still
/// have an edge afterwards: an id in \param vertex_range that carried no edge in the first place,
/// or whose component was contracted in full, is numbered too. Both are second-order compared to
/// the contracted vertices this removes.
///
/// Returns the range the new ids live in, i.e. the vertex range of the contracted graph.
inline VertexRange compactify_parent_array(
    std::span<std::atomic<VId>> parents,
    VertexRange                 vertex_range,
    VertexRange                 owned_range,
    bool                        owns_min_vertex,
    mpi::CommCtxView            ctx
) {
    auto       is_root = parlay::delayed_tabulate(parents.size(), [&](std::size_t i) noexcept {
        return parents[i].load(std::memory_order_relaxed) == vertex_range.to_global_index(static_cast<LocalVId>(i));
    });
    auto const roots   = parlay::pack_index<VId>(is_root);
    KASSERT(
        parents.empty()
            || ((owned_range.begin() == vertex_range.begin() || is_root[0])
                && (owned_range.end() == vertex_range.end() || is_root[parents.size() - 1u])),
        "a shared boundary vertex has to survive, it is what the ranks sharing it agree on"
    );
    auto const name_range = CompactVertices::compute_compact_name_range(roots.size(), owns_min_vertex, ctx);
    kamping::measurements::counter().append(
        "compactified_vertices",
        static_cast<std::int64_t>(roots.size()),
        {kamping::measurements::GlobalAggregationMode::sum,
         kamping::measurements::GlobalAggregationMode::max,
         kamping::measurements::GlobalAggregationMode::min}
    );

    // the new names go into a separate array: every entry of parents points to a root, so writing
    // them back in place would race with the lookups below
    default_init_vector<VId> new_names(parents.size());
    parallel_for(0u, roots.size(), [&](std::size_t i) { new_names[roots[i]] = name_range.first_local_id + i; });
    parallel_for(0u, parents.size(), [&](std::size_t i) {
        auto const representative = parents[i].load(std::memory_order_relaxed);
        parents[i].store(new_names[vertex_range.to_local_index(representative)], std::memory_order_relaxed);
    });
    if (roots.empty()) {
        return VertexRange{};
    }
    return VertexRange{name_range.first_local_id, name_range.first_local_id + roots.size()};
}

inline void shift_parent_array(std::span<std::atomic<VId>> parents, VertexRange vertex_range) {
    parallel_for(0, parents.size(), [&](std::size_t i) {
        auto value = parents[i].load(std::memory_order_relaxed);
        value      = vertex_range.to_global_index(static_cast<LocalVId>(value));
        parents[i].store(value, std::memory_order_relaxed);
    });
}
} // namespace internal

/// @brief Contracts the locally computable part of the MST. \param edges is consumed: the surviving
/// candidates become the reference edges of the result, and the edges of the result are those
/// renamed and tagged with the index of the reference edge they came from.
///
/// A boundary vertex is shared with a neighbouring rank after the contraction iff it was before: a
/// shared vertex survives, and both ranks derive the same new name for it.
template <typename RefEdgeType, typename EdgeType>
auto local_vertex_contraction(
    default_init_vector<RefEdgeType>&& edges,
    VertexRange                        vertex_range,
    AlgoParameters const&              algo_params,
    mpi::CommCtxView                   ctx
) -> LocalContractionResult<RefEdgeType, EdgeType> {
    using namespace kamping::measurements;
    auto vertex_locator = make_vertex_locator(std::span<RefEdgeType const>{edges});
    auto const agg_ops = {GlobalAggregationMode::sum, GlobalAggregationMode::max, GlobalAggregationMode::min};

    SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "edges: {}", edges);
    default_init_vector<std::atomic<VId>> parents(vertex_range.size());
    // built upfront for split vertex detection and reused for name exchange
    auto const owned_range = owned_vertices(vertex_range, vertex_locator);
    // a boundary vertex the preceding (succeeding) rank holds as well; the contraction preserves
    // both, which is what makes the ranges returned below derivable without a second locator
    bool const shares_min_vertex =
        vertex_range.size() > 0u && vertex_locator.get_min_pe(vertex_range.begin()) != kamping::world_rank_signed();
    bool const shares_max_vertex =
        vertex_range.size() > 0u && vertex_locator.get_max_pe(vertex_range.end() - 1u) != kamping::world_rank_signed();
    timer().synchronize_and_start("local_vertex_contraction_preprocessing");
    EdgeView<RefEdgeType> edge_view(std::span<RefEdgeType const>{edges}, vertex_range, false);
    auto                  min_cut_weights = compute_min_cut_weights(edge_view, owned_range);
    timer().start("local_vertex_contraction_alternative_edges");
    // discarding the edges the local mst leaves out is only sound if it saw all of them, so this
    // policy takes every edge inside the owned range, not just the ones the cut weights allow
    bool const reduce_edges = algo_params.local_reduction.level == LocalReductionLevel::reduce_edges_then_contract;
    constexpr bool compact  = true;
    auto relevant_edges = get_relevant_local_edges(edge_view, min_cut_weights, owned_range, compact, !reduce_edges);
    auto non_relevant_edges = get_edges_leaving_owned_range(edge_view, owned_range);
    timer().stop_and_append();
    timer().stop_and_append();
    timer().synchronize_and_start("local_vertex_contraction_boruvka");

    VertexRange                       shifted_vertex_range{0u, vertex_range.size()};
    constexpr bool                    use_global_id = true;
    default_init_vector<LocalWEdgeId> reduced_edges;
    auto                              run_local_boruvka = [&]() {
        if (reduce_edges) {
            timer().start("local_vertex_contraction_edge_reduction");
            reduced_edges = reduce_to_local_mst(
                std::span{relevant_edges},
                std::span<RefEdgeType const>{edges},
                vertex_range,
                shifted_vertex_range,
                algo_params.local_reduction.filter_basecase_degree_threshold
            );
            counter().append("num_relevant_edges_after_local_mst", static_cast<std::int64_t>(reduced_edges.size()), agg_ops);
            timer().stop_and_append();
            return boruvka_respecting_cutedges<use_global_id>(
                std::span{reduced_edges},
                shifted_vertex_range,
                min_cut_weights,
                std::span{parents}
            );
        }
        if (algo_params.local_reduction.use_filtering) {
            return local_boruvka::filter_boruvka_respecting_cutedges<use_global_id>(
                std::span{relevant_edges},
                shifted_vertex_range,
                min_cut_weights,
                std::span{parents},
                algo_params.local_reduction.filter_basecase_degree_threshold
            );
        }
        return boruvka_respecting_cutedges<use_global_id>(
            std::span{relevant_edges},
            shifted_vertex_range,
            min_cut_weights,
            std::span{parents}
        );
    };
    auto mst_edges_from_contraction = run_local_boruvka();

    timer().stop_and_append();
    timer().start("local_reduction_write_mst_edges");
    internal::shift_parent_array(std::span{parents}, vertex_range);
    auto mst_edges_ = internal::write_mst_edges(std::span{mst_edges_from_contraction}, std::span{edges});
    timer().stop_and_append();

    // the surviving candidates, still with their original endpoints - the ids attached below name
    // them, and the renaming that follows only touches the augmented copy
    default_init_vector<RefEdgeType> reference_edges;
    if (reduce_edges) {
        timer().start("local_reduction_discard_non_mst_edges");
        reference_edges = internal::keep_mst_candidates(
            std::span<RefEdgeType const>{edges},
            std::span<RefEdgeType const>{non_relevant_edges},
            std::span<LocalWEdgeId const>{reduced_edges}
        );
        dump(std::move(edges));
        counter()
            .append("num_edges_after_local_edge_reduction", static_cast<std::int64_t>(reference_edges.size()), agg_ops);
        timer().stop_and_append();
    } else {
        reference_edges = std::move(edges);
    }
    auto augmented_edges = augment_with_local_ids<EdgeType>(reference_edges);

    timer().synchronize_and_start("exchange_vertex_names");
    constexpr bool compact_vertices = false;

    DistributedGraph<RefEdgeType, compact_vertices> graph(
        std::move(non_relevant_edges),
        vertex_range,
        std::move(vertex_locator)
    );
    // without compactification the representatives keep their old names, so the range they live in
    // is the one we started from - a superset of the surviving vertices
    VertexRange contracted_vertex_range = vertex_range;
    if (algo_params.local_reduction.compactify_vertices) {
        timer().start("compactify_vertices");
        // renaming the representatives before they are published costs one exscan and rides on the
        // name exchange below, instead of needing a second one
        contracted_vertex_range =
            internal::compactify_parent_array(std::span{parents}, vertex_range, owned_range, !shares_min_vertex, ctx);
        timer().stop_and_append();
    }
    auto remote_vertex_representatives = ExchangeVertexNames{graph, ctx, algo_params.alltoall_config}.execute(parents);
    timer().stop_and_append();

    timer().synchronize_and_start("rename");
    // parents is indexed relative to vertex_range, so the handler has to be built from it
    TrivialVertexStorage vertex_handler{vertex_range};
    std::span<EdgeType>  kept{augmented_edges};
    edge_processing::rename_edges(kept, vertex_handler, parents, remote_vertex_representatives);
    kept = edge_processing::remove_self_loops_inplace(kept);
    timer().stop_and_append();

    counter()
        .append("num_edges_after_local_mst_before_deduplication", static_cast<std::int64_t>(kept.size()), agg_ops);

    timer().synchronize_and_start("duplicate_removal");
    if (algo_params.local_reduction.duplicate_removal == DuplicateRemovalMode::sampling) {
        timer().start("prefilter_parallel_edges");
        edge_processing::prefilter_parallel_edges_mutating(
            kept,
            vertex_range,
            algo_params.local_reduction.duplicate_removal_target_set_size
        );
        counter().append("num_edges_after_prefiltering", static_cast<std::int64_t>(kept.size()), agg_ops);
        timer().stop_and_append();
    }
    timer().start("sorting_graph_edges");
    ips4o::parallel::sort(kept.begin(), kept.end(), SrcDstWeightOrder<EdgeType>{});
    timer().stop_and_append();
    timer().synchronize_and_start("remove_duplicates");
    kept = DuplicateRemoval::execute_inplace(kept, ctx.comm());
    timer().stop_and_append();
    augmented_edges.resize(kept.size());
    compact_reference_edges(augmented_edges, reference_edges);
    timer().stop_and_append();
    return LocalContractionResult<RefEdgeType, EdgeType>{
        std::move(augmented_edges),
        std::move(reference_edges),
        std::move(mst_edges_),
        contracted_vertex_range,
        owned_vertices(contracted_vertex_range, shares_min_vertex, shares_max_vertex)
    };
}

} // namespace kamsta
