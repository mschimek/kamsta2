#pragma once

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/local_mst_algorithms/utils.hpp"
#include "kamsta/algorithms/local_preprocessing/boruvka_data_handling.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/utils/measurements.hpp"

/// @brief A plain local Boruvka following the same scheme as \ref boruvka_respecting_cutedges, but
/// without the cut edges: every vertex of the input can be contracted, so there is no minimal cut
/// weight to compare a minimal local edge against.
namespace kamsta::local_boruvka {

/// @param recursion_level is the filter-Boruvka recursion path the round logs are labelled with,
/// empty for a contraction that is not part of a recursion.
template <bool use_global_edge_id, typename EdgeType>
void boruvka(
    LocalBoruvkaData&   data,
    EdgeData<EdgeType>& edge_data,
    BoruvkaResult&      boruvka_result,
    VertexRange const&  vertex_range,
    std::string const&  recursion_level = ""
) {
    using namespace kamping::measurements;
    size_t m = edge_data.get_initial_m();
    size_t n = data.get_initial_n();

    auto vertex_normalizer = [&](VId v) {
        return vertex_range.to_local_index(v);
    };

    // the round count differs between ranks, so the round measurements accumulate over all rounds -
    // a rank contributes one value per key however often it goes around. The keys are created here,
    // as a rank whose loop does not run at all still has to contribute them
    auto const& agg_ops = kamsta::measurements::min_max_sum_agg_ops();
    counter().add("local_boruvka_round_num_vertices", 0, agg_ops);
    counter().add("local_boruvka_round_num_edges", 0, agg_ops);
    timer().start("local_boruvka_round");
    timer().stop_and_add();

    // the edge and vertex types live in namespace kamsta, so every call here is qualified to keep
    // ADL from pulling in the cut edge respecting counterparts
    constexpr bool debug_output = true;
    for (std::size_t round = 0; n > 0 && m > 0; ++round) {
        if constexpr (debug_output) {
            local_boruvka::print_debug_output(n, data, edge_data, boruvka_result);
        }
        // the sizes the round starts on, reported together with its duration once it is over
        std::size_t const num_vertices = n;
        std::size_t const num_edges    = m;
        spdlog::stopwatch round_watch;
        // the sizes the rounds start on, taken before the round shrinks the graph
        counter().add("local_boruvka_round_num_vertices", static_cast<std::int64_t>(n), agg_ops);
        counter().add("local_boruvka_round_num_edges", static_cast<std::int64_t>(m), agg_ops);
        timer().start("local_boruvka_round");
        local_boruvka::compute_min_edges<EdgeType>(
            data.min_incident_edges(),
            edge_data.edge_idxs(m),
            edge_data.edges(),
            data.active_vertices(n),
            vertex_normalizer
        );
        local_boruvka::determine_mst_edges<use_global_edge_id, EdgeType>(
            data.active_vertices(n),
            edge_data.edges(),
            data.min_incident_edges(),
            data.parents(),
            data.is_vertex_root(n),
            data.is_vertex_exhausted(),
            data.potential_mst_edges(n),
            vertex_normalizer
        );

        local_boruvka::add_mst_edges(data.potential_mst_edges(n), boruvka_result);
        local_boruvka::update_parents(data.active_vertices(n), data.parents(), vertex_normalizer);

        n = local_boruvka::remove_non_root_vertices(n, data);

        local_boruvka::relabel_edges(edge_data.edge_idxs(m), edge_data.edges(), data.parents(), vertex_normalizer);
        m = local_boruvka::remove_self_loops(m, edge_data);
        timer().stop_and_add();
        local_boruvka::log_boruvka_round(recursion_level, round, num_vertices, num_edges, round_watch);

        if constexpr (debug_output) {
            SPDLOG_LOGGER_DEBUG(spdlog::get("root"), "after \n");
            local_boruvka::print_debug_output(n, data, edge_data, boruvka_result);
        }
    }
    local_boruvka::compress_parents(data.parents(), vertex_normalizer);

    if constexpr (debug_output) {
        local_boruvka::print_debug_output(0u, data, edge_data, boruvka_result);
    }
}

/// @brief Contracts \param local_edges_ completely, i.e. computes an MST of the graph they define.
/// Note that it renames the endpoints of \param local_edges_ to their representatives.
///
/// \param discard_reverse_edges drops the edges (u, v) with u >= v beforehand, for an input holding
/// each undirected edge in both directions. It compacts \param local_edges_, so the positional ids
/// returned for `use_global_edge_id == false` index into the remaining prefix.
template <bool use_global_edge_id, typename EdgeType>
default_init_vector<GlobalEdgeId>
boruvka(std::span<EdgeType> local_edges_, VertexRange const& vertex_range, bool discard_reverse_edges = false) {
    if (discard_reverse_edges) {
        local_edges_ = local_boruvka::discard_reverse_edges(local_edges_);
    }
    std::size_t const                     n_initial = vertex_range.size();
    default_init_vector<std::atomic<VId>> parents(n_initial);
    LocalBoruvkaData                      data(n_initial, vertex_range, std::span{parents});
    EdgeData                              edge_data(local_edges_);
    BoruvkaResult                         boruvka_result(n_initial);
    local_boruvka::boruvka<use_global_edge_id>(data, edge_data, boruvka_result, vertex_range);
    auto mst_edge_ids = std::move(boruvka_result.underlying_storage());
    mst_edge_ids.resize(boruvka_result.size());
    return mst_edge_ids;
}

/// @brief Computes the mst edges of the graph defined by \param edges. Unlike the overload above it
/// leaves \param edges alone: the contraction runs on a copy, whose renamed endpoints the ids it
/// returns are then looked up by in the input.
///
/// \param discard_reverse_edges drops the edges (u, v) with u >= v while copying, for an input
/// holding each undirected edge in both directions.
template <typename EdgeType>
default_init_vector<EdgeType>
boruvka(std::span<EdgeType const> edges, VertexRange const& vertex_range, bool discard_reverse_edges = false) {
    // the copy the contraction consumes may hold a subset of the input only, so its ids are mapped
    // back through the positions they were taken from
    auto const is_needed = parlay::delayed_tabulate(edges.size(), [&](std::size_t i) noexcept {
        return !discard_reverse_edges || edges[i].get_src() < edges[i].get_dst();
    });
    auto const                    input_positions = parlay::pack_index<std::uint64_t>(is_needed);
    default_init_vector<EdgeType> contracted_edges(input_positions.size());
    parallel_init(contracted_edges, [&](std::size_t i) { return edges[input_positions[i]]; });

    constexpr bool use_global_edge_id = false; // the ids have to index into the copy above
    auto const     mst_edge_ids = local_boruvka::boruvka<use_global_edge_id>(std::span{contracted_edges}, vertex_range);

    default_init_vector<EdgeType> mst_edges(mst_edge_ids.size());
    parallel_init(mst_edges, [&](std::size_t i) {
        KASSERT(mst_edge_ids[i] < input_positions.size());
        return edges[input_positions[mst_edge_ids[i]]];
    });
    return mst_edges;
}

} // namespace kamsta::local_boruvka
