#pragma once

#include <cstdlib>
#include <span>
#include <type_traits>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/edge_width.hpp"
#include "kamsta/algorithms/local_mst_algorithms/local_boruvka.hpp"
#include "kamsta/algorithms/local_mst_algorithms/utils.hpp"
#include "kamsta/algorithms/local_preprocessing/boruvka_data_handling.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/utils/measurements.hpp"

/// @brief The filtering counterpart of \ref local_boruvka.hpp, mirroring \ref
/// local_reduction_filter_boruvka.hpp without its cut edges.
namespace kamsta::local_boruvka {

/// @brief Filter-Kruskal style recursion around \ref boruvka: contract the light edges first, then
/// filter the heavy ones against the resulting components before contracting them as well. Every
/// phase appends to \param result.
///
/// \ref LocalBoruvkaData::reset() reactivates all vertices for the next phase. Vertices that were
/// deactivated or exhausted before drop out again in the first round of that phase, as the relabeled
/// edges no longer reference them.
template <bool use_global_edge_id, typename EdgeType>
void filter_boruvka_rec(
    LocalBoruvkaData&   data,
    EdgeData<EdgeType>& edge_data,
    BoruvkaResult&      result,
    VertexRange const&  vertex_range,
    double              basecase_degree_threshold,
    double              balance_ratio,
    std::string const&  recursion_level = ""
) {
    using namespace kamping::measurements;
    // the counters accumulate over the whole recursion, so that a rank contributes one value per
    // key however deep it recurses
    auto const& agg_ops = kamsta::measurements::min_max_sum_agg_ops();
    auto        count   = [&agg_ops](std::string const& key, std::size_t value) {
        counter().add(key, static_cast<std::int64_t>(value), agg_ops);
    };
    auto run_boruvka = [&](EdgeData<EdgeType>& edges_of_phase, std::string const& level) {
        count("local_filter_boruvka_num_contracted_edges", edges_of_phase.edges().size());
        timer().start("filter_boruvka_contract");
        data.reset();
        local_boruvka::boruvka<use_global_edge_id>(data, edges_of_phase, result, vertex_range, level);
        timer().stop_and_add();
    };

    if (data.get_initial_n() <= 1 || edge_data.edges().empty()) {
        return;
    }
    // too few edges left to amortize partitioning and filtering
    if (static_cast<double>(edge_data.edges().size())
        < basecase_degree_threshold * static_cast<double>(data.get_initial_n())) {
        return run_boruvka(edge_data, recursion_level);
    }

    timer().start("filter_boruvka_partition");
    auto [light_range, heavy_range, is_balanced, pivot] =
        local_boruvka::partition(edge_data.edges(), balance_ratio, recursion_level);
    timer().stop_and_add();
    counter().add("local_filter_boruvka_partitions", 1, agg_ops);
    // the vertices are the ones the whole recursion works on, the partitioning only splits edges
    count("local_filter_boruvka_num_partitioned_vertices", data.get_initial_n());
    count("local_filter_boruvka_num_partitioned_edges", edge_data.edges().size());
    if (!is_balanced) {
        return run_boruvka(edge_data, recursion_level);
    }
    count("local_filter_boruvka_num_light_edges", light_range.size());
    count("local_filter_boruvka_num_heavy_edges", heavy_range.size());

    {
        EdgeData<EdgeType> light_edges_data(light_range);
        data.reset();
        filter_boruvka_rec<use_global_edge_id>(
            data,
            light_edges_data,
            result,
            vertex_range,
            basecase_degree_threshold,
            balance_ratio,
            recursion_level + "L"
        );
    }
    {
        timer().start("filter_boruvka_filter");
        heavy_range = local_boruvka::filter(heavy_range, data.parents(), vertex_range);
        timer().stop_and_add();
        // how much of the heavy half the light phase made redundant
        count("local_filter_boruvka_num_surviving_heavy_edges", heavy_range.size());
        EdgeData<EdgeType> heavy_edges_data(heavy_range);
        run_boruvka(heavy_edges_data, recursion_level + "R");
    }
}

/// @brief Filtering counterpart of \ref boruvka. Note that it renames the endpoints of \param
/// local_edges_ to their representatives and reorders them by the partitioning.
///
/// \param basecase_degree_threshold is the average degree below which partitioning and filtering no
/// longer amortize and the remaining edges are contracted directly. \param balance_ratio is the
/// fraction of the edges the pivot puts on the light side, see \ref get_pivot. \param
/// discard_reverse_edges is as in \ref boruvka, except that the reordering makes the positional ids
/// returned for `use_global_edge_id == false` useless as an index into \param local_edges_.
template <bool use_global_edge_id, typename EdgeType>
default_init_vector<GlobalEdgeId> filter_boruvka(
    std::span<EdgeType> local_edges_,
    VertexRange const&  vertex_range,
    double              basecase_degree_threshold = 3.0,
    double              balance_ratio             = 0.25,
    bool                discard_reverse_edges     = false
) {
    using namespace kamping::measurements;
    // a rank whose recursion bails out early never reaches some of the phases, so their keys are
    // created here on every rank - kamping requires the timer tree to be identical across the ranks
    for (auto const& phase:
         {"filter_boruvka_init_data",
          "filter_boruvka_discard_reverse_edges",
          "filter_boruvka_partition",
          "filter_boruvka_filter"}) {
        timer().start(phase);
        timer().stop_and_add();
    }
    // the contraction measures its rounds within its own scope, so that key is nested as well
    timer().start("filter_boruvka_contract");
    timer().start("local_boruvka_round");
    timer().stop_and_add();
    timer().stop_and_add();
    for (auto const& key:
         {"local_filter_boruvka_partitions",
          "local_filter_boruvka_num_partitioned_vertices",
          "local_filter_boruvka_num_partitioned_edges",
          "local_filter_boruvka_num_light_edges",
          "local_filter_boruvka_num_heavy_edges",
          "local_filter_boruvka_num_surviving_heavy_edges",
          "local_filter_boruvka_num_contracted_edges",
          "local_boruvka_round_num_vertices",
          "local_boruvka_round_num_edges"}) {
        counter().add(key, 0, kamsta::measurements::min_max_sum_agg_ops());
    }

    timer().start("filter_boruvka_discard_reverse_edges");
    if (discard_reverse_edges) {
        local_edges_ = local_boruvka::discard_reverse_edges(local_edges_);
    }
    timer().stop_and_add();

    timer().start("filter_boruvka_init_data");
    std::size_t const                     n_initial = vertex_range.size();
    default_init_vector<std::atomic<VId>> parents(n_initial);
    LocalBoruvkaData                      data(n_initial, vertex_range, std::span{parents});
    EdgeData                              edge_data(local_edges_);
    BoruvkaResult                         result(n_initial);
    timer().stop_and_add();
    filter_boruvka_rec<use_global_edge_id>(
        data,
        edge_data,
        result,
        vertex_range,
        basecase_degree_threshold,
        balance_ratio
    );

    auto mst_edge_ids = std::move(result.underlying_storage());
    mst_edge_ids.resize(result.size());
    return mst_edge_ids;
}

/// @brief Whether the contraction of \ref filter_boruvka may run on \ref LocalWEdgeId, i.e. whether
/// the shifted vertex ids and the positional edge ids both fit into 32 bits. \p edge_width is the
/// request, `bits32` on an instance that does not fit is a configuration error and aborts rather
/// than silently truncating.
inline bool use_small_augmented_edge(EdgeWidth edge_width, std::size_t num_vertices, std::size_t num_edges) {
    bool const fits = num_vertices <= LOCAL_VID_MAX && num_edges <= LOCAL_EDGEID_MAX;
    switch (edge_width) {
        case EdgeWidth::bits64:
            return false;
        case EdgeWidth::bits32:
            if (!fits) {
                spdlog::error(
                    "32 bit local filter-Boruvka requested, but its {} vertices / {} edges exceed "
                    "the {} / {} representable in LocalWEdgeId",
                    num_vertices,
                    num_edges,
                    LOCAL_VID_MAX,
                    LOCAL_EDGEID_MAX
                );
                std::abort();
            }
            return true;
        case EdgeWidth::adaptive:
            return fits;
    }
    return false;
}

namespace internal {

/// @brief The body of \ref filter_boruvka once the reverse edges are gone: contracts a copy of
/// \param edges made of \p AugmentedEdge records and returns the input edges it picked.
///
/// The partitioning reorders that copy, so the position an edge came from has to travel with it:
/// the copy carries it as the edge id the contraction reports back. The endpoints are shifted into
/// [0, vertex_range.size()) on the way, which is what lets a 32-bit record hold them however large
/// the global ids are - the contraction only ever writes representatives of that same range back.
template <typename AugmentedEdge, typename EdgeType>
default_init_vector<EdgeType> filter_boruvka_on(
    std::span<EdgeType const> edges,
    VertexRange const&        vertex_range,
    double                    basecase_degree_threshold,
    double                    balance_ratio
) {
    using namespace kamping::measurements;
    // the record decides how wide its fields are, both are filled from the same shifted values
    using VertexIdType = std::remove_cvref_t<decltype(std::declval<AugmentedEdge const&>().get_src())>;
    using EdgeIdType   = std::remove_cvref_t<decltype(std::declval<AugmentedEdge const&>().get_edge_id())>;

    timer().start("filter_boruvka_initial_copy");
    VertexRange const                  shifted_vertex_range{0u, vertex_range.size()};
    default_init_vector<AugmentedEdge> augmented_edges(edges.size());
    parallel_init(augmented_edges, [&](std::size_t i) {
        return AugmentedEdge{
            static_cast<VertexIdType>(vertex_range.to_local_index(edges[i].get_src())),
            static_cast<VertexIdType>(vertex_range.to_local_index(edges[i].get_dst())),
            edges[i].get_weight(),
            static_cast<EdgeIdType>(i)
        };
    });
    timer().stop_and_add();

    constexpr bool use_global_edge_id = true;
    constexpr bool already_discarded  = false; // the copy holds the surviving edges only
    auto const     mst_edge_ids       = local_boruvka::filter_boruvka<use_global_edge_id>(
        std::span{augmented_edges},
        shifted_vertex_range,
        basecase_degree_threshold,
        balance_ratio,
        already_discarded
    );

    // the ids index the edges the copy was taken from, not the input, as discarding renumbered them
    timer().start("filter_boruvka_write_mst_edges_back");
    default_init_vector<EdgeType> mst_edges(mst_edge_ids.size());
    parallel_init(mst_edges, [&](std::size_t i) {
        KASSERT(mst_edge_ids[i] < edges.size());
        return edges[mst_edge_ids[i]];
    });
    timer().stop_and_add();
    return mst_edges;
}

} // namespace internal

/// @brief Computes the mst edges of the graph defined by \param edges, filtering as \ref
/// filter_boruvka does. Unlike the overload above it leaves \param edges alone, see \ref boruvka.
///
/// \param edge_width picks the record the contraction runs on: `bits64` the 32-byte \ref WEdgeId,
/// `bits32` the 16-byte \ref LocalWEdgeId, which holds both endpoints and the edge id in 32 bits
/// and therefore needs at most `LOCAL_VID_MAX` vertices and `LOCAL_EDGEID_MAX` edges. `adaptive`
/// takes the small one whenever the instance allows.
template <typename EdgeType>
default_init_vector<EdgeType> filter_boruvka(
    std::span<EdgeType const> edges,
    VertexRange const&        vertex_range,
    double                    basecase_degree_threshold = 3.0,
    double                    balance_ratio             = 0.25,
    bool                      discard_reverse_edges     = false,
    EdgeWidth                 edge_width                = EdgeWidth::bits64
) {
    using namespace kamping::measurements;
    // discarding runs on the input edges, which are smaller than the augmented ones, and before the
    // copy below, which then only has to write the surviving edges
    timer().start("filter_boruvka_discard_reverse_edges");
    default_init_vector<EdgeType> kept_storage(discard_reverse_edges ? edges.size() : 0u);
    std::span<EdgeType const>     kept_edges = edges;
    if (discard_reverse_edges) {
        // sized with an upper bound, as default init touches no page of the discarded half
        auto const num_kept_edges = parlay::filter_into_uninitialized(edges, kept_storage, [](auto const& edge) {
            return edge.get_src() < edge.get_dst();
        });
        kept_storage.resize(num_kept_edges);
        kept_edges = std::span<EdgeType const>{kept_storage};
    }
    timer().stop_and_add();

    bool const use_small_edges = use_small_augmented_edge(edge_width, vertex_range.size(), kept_edges.size());
    counter().add("local_filter_boruvka_edge_width_bits", use_small_edges ? 32 : 64);
    if (use_small_edges) {
        return internal::filter_boruvka_on<LocalWEdgeId>(
            kept_edges,
            vertex_range,
            basecase_degree_threshold,
            balance_ratio
        );
    }
    return internal::filter_boruvka_on<WEdgeId>(kept_edges, vertex_range, basecase_degree_threshold, balance_ratio);
}

} // namespace kamsta::local_boruvka
