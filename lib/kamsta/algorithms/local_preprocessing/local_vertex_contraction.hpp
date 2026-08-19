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
/// @brief Replaces \param edges by the ones that can still end up in the mst: those leaving the
/// owned range, followed by \param reduced_edges back in the global id space and with their reverse
/// edge. An edge inside the owned range that the local mst left out is the heaviest edge of a cycle,
/// so no mst of the whole graph contains it either. Returns the prefix of \param edges holding them.
///
/// \param reduced_edges are the ones the contraction ran on, so their endpoints are representatives
/// already - which the renaming below maps to themselves. The ones it contracted are self loops by
/// now and are left out here instead of being removed after the renaming.
template <typename EdgeType>
std::span<EdgeType> keep_mst_candidates(
    std::span<EdgeType>           edges,
    std::span<EdgeType const>     non_relevant_edges,
    std::span<LocalWEdgeId const> reduced_edges,
    VertexRange                   vertex_range
) {
    auto const is_needed = parlay::delayed_tabulate(reduced_edges.size(), [&](std::size_t i) {
        return reduced_edges[i].get_src() != reduced_edges[i].get_dst();
    });
    auto const        surviving = parlay::pack_index<std::uint64_t>(is_needed);
    std::size_t const offset    = non_relevant_edges.size();
    std::size_t const num_edges = offset + (2u * surviving.size());
    KASSERT(num_edges <= edges.size());
    parallel_for(0u, offset, [&](std::size_t i) { edges[i] = non_relevant_edges[i]; });
    parallel_for(0u, surviving.size(), [&](std::size_t i) {
        auto const& reduced = reduced_edges[surviving[i]];
        auto const  src     = vertex_range.to_global_index(reduced.get_src());
        auto const  dst     = vertex_range.to_global_index(reduced.get_dst());
        EdgeType    edge;
        edge.set_weight(reduced.get_weight());
        edge.set_src(src);
        edge.set_dst(dst);
        edges[offset + (2u * i)] = edge;
        edge.set_src(dst);
        edge.set_dst(src);
        edges[offset + (2u * i) + 1u] = edge;
    });
    return edges.first(num_edges);
}

template <typename EdgeType>
auto write_mst_edges(std::span<GlobalEdgeId> mst_ids, std::span<EdgeType> edges, VertexRange vertex_range) {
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
    auto       is_root = parlay::delayed_tabulate(parents.size(), [&](std::size_t i) {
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

/// @brief Contracts the locally computable part of the MST. \param edges is renamed and compacted
/// in place; the edges of the returned result are the prefix of \param edges holding the remaining
/// ones, described by the vertex ranges of the result.
///
/// A boundary vertex is shared with a neighbouring rank after the contraction iff it was before: a
/// shared vertex survives, and both ranks derive the same new name for it.
template <typename EdgeType>
auto local_vertex_contraction(
    std::span<EdgeType>   edges,
    VertexRange           vertex_range,
    AlgoParameters const& algo_params,
    mpi::CommCtxView      ctx
) -> LocalContractionResult<EdgeType> {
    using namespace kamping::measurements;
    timer().synchronize_and_start("sorting");
    if (!parlay::is_sorted(edges, SrcDstOrder<EdgeType>{})) {
        ips4o::parallel::sort(edges.begin(), edges.end(), SrcDstIdOrder<EdgeType>{});
    }
    timer().stop_and_append();
    auto vertex_locator = make_vertex_locator(std::span<EdgeType const>{edges});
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
    EdgeView<EdgeType> edge_view(std::span<EdgeType const>{edges}, vertex_range, false);
    auto               min_cut_weights = compute_min_cut_weights(edge_view, owned_range);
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
                std::span<EdgeType const>{edges},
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
    auto mst_edges_ = internal::write_mst_edges(std::span{mst_edges_from_contraction}, edges, shifted_vertex_range);
    timer().stop_and_append();

    if (reduce_edges) {
        timer().start("local_reduction_discard_non_mst_edges");
        edges = internal::keep_mst_candidates(
            edges,
            std::span<EdgeType const>{non_relevant_edges},
            std::span<LocalWEdgeId const>{reduced_edges},
            vertex_range
        );
        counter().append("num_edges_after_local_edge_reduction", static_cast<std::int64_t>(edges.size()), agg_ops);
        timer().stop_and_append();
    }

    timer().synchronize_and_start("exchange_vertex_names");
    constexpr bool compact_vertices = false;

    // no sort needed here: edges is sorted by (src, dst) above and filtering preserves that order
    DistributedGraph<EdgeType, compact_vertices> graph(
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
    edge_processing::rename_edges(edges, vertex_handler, parents, remote_vertex_representatives);
    edges = edge_processing::remove_self_loops_inplace(edges);
    timer().stop_and_append();

    counter()
        .append("num_edges_after_local_mst_before_deduplication", static_cast<std::int64_t>(edges.size()), agg_ops);

    timer().synchronize_and_start("duplicate_removal");
    if (algo_params.local_reduction.duplicate_removal == DuplicateRemovalMode::sampling) {
        timer().start("prefilter_parallel_edges");
        edge_processing::prefilter_parallel_edges_mutating(
            edges,
            vertex_range,
            algo_params.local_reduction.duplicate_removal_target_set_size
        );
        counter().append("num_edges_after_prefiltering", static_cast<std::int64_t>(edges.size()), agg_ops);
        timer().stop_and_append();
    }
    timer().start("sorting_graph_edges");
    ips4o::parallel::sort(edges.begin(), edges.end(), SrcDstWeightOrder<EdgeType>{});
    timer().stop_and_append();
    timer().synchronize_and_start("remove_duplicates");
    edges = DuplicateRemoval::execute_inplace(edges, ctx.comm());
    timer().stop_and_append();
    timer().stop_and_append();
    return LocalContractionResult<EdgeType>{
        edges,
        std::move(mst_edges_),
        contracted_vertex_range,
        owned_vertices(contracted_vertex_range, shares_min_vertex, shares_max_vertex)
    };
}

} // namespace kamsta
