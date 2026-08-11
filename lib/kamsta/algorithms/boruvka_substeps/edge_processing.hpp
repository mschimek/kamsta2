#pragma once

#include <random>
#include <unordered_set>

#include <fmt/ranges.h>
#include <fmt/std.h>
#include <ips4o/ips4o.hpp>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/mpi/shift_communication_patterns.hpp"

namespace kamsta {
namespace edge_processing {

namespace internal {
inline VId get_vertex_representative(VertexRepresentatives const& representatives, std::size_t local_id) {
    return representatives[local_id].get_vertex_value();
}

inline VId get_vertex_representative(std::span<VId const> representatives, std::size_t local_id) {
    return representatives[local_id];
}

inline VId get_vertex_representative(std::span<std::atomic<VId> const> representatives, std::size_t local_id) {
    return representatives[local_id].load(std::memory_order_relaxed);
}
} // namespace internal

/// @brief Renames the edges e = (src, dst) in \param edges with the new names
/// of src and dst given with \param local_vertex_representatives (for \c src
/// or \c dst) or \param remote_vertex_representatives (for \c dst).
/// \param vertices maps vertices to their local ids, i.e. \c get_local_id and
/// \c get_vertex_range.
template <typename EdgeType, typename VertexLocator, typename LocalRepresentatives, typename Map>
void rename_edges(
    std::span<EdgeType>         edges,
    VertexLocator const&        vertices,
    LocalRepresentatives const& local_vertex_representatives,
    Map const&                  remote_vertex_representatives
) {
    SPDLOG_DEBUG("before renaming {}", edges);
    auto const& range = vertices.get_vertex_range();
    parallel_for(0, edges.size(), [&](std::size_t i) {
        auto&          edge         = edges[i];
        VId const      src          = edge.get_src();
        VId const      dst          = edge.get_dst();
        LocalVId const src_local_id = vertices.get_local_id(src);
        VId const      src_new_name = internal::get_vertex_representative(local_vertex_representatives, src_local_id);
        edge.set_src(src_new_name);
        if (range.is_contained(dst)) {
            LocalVId const dst_local_id = vertices.get_local_id(dst);
            VId const dst_new_name = internal::get_vertex_representative(local_vertex_representatives, dst_local_id);
            edge.set_dst(dst_new_name);
        } else {
            auto it = remote_vertex_representatives.find(dst + 1);
            // should only point to end if a parallel edge is split between two
            // processor in this case the edge with the higher weight is not needed
            // ==> set as self-loop
            VId const dst_new_name = (it == remote_vertex_representatives.end()) ? src_new_name : (*it).second;
            edge.set_dst(dst_new_name);
        }
    });
    SPDLOG_DEBUG("after renaming {}", edges);
}

namespace internal {
// keep regular edges, i.e. non self loops
inline constexpr auto is_no_self_loop = [](auto const& edge) {
    return edge.get_src() != edge.get_dst();
};
} // namespace internal

/// @brief Returns \param edges without the self loops.
template <typename Edges>
[[nodiscard]] Edges remove_self_loops(Edges edges) {
    // filter_into_uninitialized materializes the flags itself, so the predicate
    // is evaluated once; sizing the output with an upper bound avoids a separate
    // counting pass and costs nothing, as default init touches no page
    Edges      regular_edges(edges.size());
    auto const num_regular_edges = parlay::filter_into_uninitialized(edges, regular_edges, internal::is_no_self_loop);
    regular_edges.resize(num_regular_edges);
    return regular_edges;
}

/// @brief Compacts \param edges to its self-loop free prefix and returns that prefix.
///
/// The retained edges are written back to \param edges, but a temporary buffer is still required:
/// parlay cannot pack a range onto itself, as its blocks write into source ranges that other
/// blocks are concurrently reading.
template <typename EdgeType>
[[nodiscard]] std::span<EdgeType> remove_self_loops_inplace(std::span<EdgeType> edges) {
    default_init_vector<EdgeType> regular_edges(edges.size());
    auto const num_regular_edges = parlay::filter_into_uninitialized(edges, regular_edges, internal::is_no_self_loop);
    parallel_for(0, num_regular_edges, [&](std::size_t i) { edges[i] = regular_edges[i]; });
    return edges.first(num_regular_edges);
}
} // namespace edge_processing

class DuplicateRemoval {
public:
    template <typename Edge, typename Communicator>
    static default_init_vector<Edge> execute(std::span<Edge const> edges, Communicator const& comm) {
        SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "edges in deduplicate: {}", edges);
        std::optional<Edge> min_edge =
            (!edges.empty() && comm.rank() != 0) ? std::make_optional(edges.front()) : std::nullopt;
        std::optional<Edge> max_edge =
            (!edges.empty() && comm.rank() + 1u != comm.size()) ? std::make_optional(edges.back()) : std::nullopt;
        auto [left_adj_edge, right_adj_edge] = mpi::one_dimensional_neighbor_exchange(min_edge, max_edge, comm);
        SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "left_edges: {}, right_edge: {}", left_adj_edge, right_adj_edge);
        spdlog::get("gather")->debug("left_edges: {}, right_edge: {}", left_adj_edge, right_adj_edge);
        edges = exclude_split_duplicate_edges(left_adj_edge, right_adj_edge, edges);
        return filter_sorted_edges(edges);
    }

    /// @brief Compacts \param edges to its duplicate free prefix and returns that prefix. Needs a
    /// temporary buffer for the same reason as \ref edge_processing::remove_self_loops_inplace.
    template <typename Edge, typename Communicator>
    [[nodiscard]] static std::span<Edge> execute_inplace(std::span<Edge> edges, Communicator const& comm) {
        auto const unique_edges = execute(std::span<Edge const>{edges}, comm);
        parallel_for(0, unique_edges.size(), [&](std::size_t i) { edges[i] = unique_edges[i]; });
        return edges.first(unique_edges.size());
    }

    /// @brief Compacts \param edges to the quasi-prefix (excluding edges not strictly contained in the vertex range) in
    /// which the duplicates among the edges whose source is strictly contained in \param vertex_range are removed, and
    /// returns that prefix.
    /// \param edges has to be sorted by (src, dst, weight)
    template <typename Edge>
    [[nodiscard]] static std::span<Edge>
    execute_strictly_contained_inplace(std::span<Edge> edges, VertexRange const& vertex_range) {
        if (edges.empty() || vertex_range.size() < 3u) {
            return edges; // a range of at most two vertices contains none of them strictly
        }
        // the window of strictly contained sources: (vertex_range.begin(), vertex_range.end() - 1)
        auto const first =
            std::upper_bound(edges.begin(), edges.end(), vertex_range.begin(), [](VId src, Edge const& edge) {
                return src < edge.get_src();
            });
        auto const last =
            std::lower_bound(edges.begin(), edges.end(), vertex_range.end() - 1u, [](Edge const& edge, VId src) {
                return edge.get_src() < src;
            });
        if (first >= last) {
            return edges;
        }
        auto const window_begin = static_cast<std::size_t>(first - edges.begin());
        auto const window_end   = static_cast<std::size_t>(last - edges.begin());
        auto const unique_edges =
            filter_sorted_edges(std::span<Edge const>{edges}.subspan(window_begin, window_end - window_begin));
        parallel_for(0, unique_edges.size(), [&](std::size_t i) { edges[window_begin + i] = unique_edges[i]; });
        // sequential and forward: the suffix moves down onto a range it may overlap, and it holds the
        // edges of the last source only
        auto const suffix_begin = window_begin + unique_edges.size();
        std::copy(
            edges.begin() + static_cast<std::ptrdiff_t>(window_end),
            edges.end(),
            edges.begin() + static_cast<std::ptrdiff_t>(suffix_begin)
        );
        return edges.first(suffix_begin + (edges.size() - window_end));
    }

    /// @brief Removes the duplicates from \param edges, which have to be sorted by (src, dst, weight).
    /// Purely local, i.e. duplicates split between two ranks are not considered.
    template <typename Edge>
    static auto filter_sorted_edges(std::span<Edge const> edges) {
        if (edges.empty()) {
            return default_init_vector<Edge>{};
        }
        default_init_vector<std::uint8_t> is_unique(edges.size());
        is_unique.front() = 1;

        auto const less = SrcDstOrder<Edge>{};
        parallel_for(1, is_unique.size(), [&](std::size_t index) {
            // since edges are sorted this !less <==> equal
            is_unique[index] = less(edges[index - 1], edges[index]);
        });
        std::size_t               num_unique_edges = parlay::count(is_unique, 1);
        default_init_vector<Edge> unique_edges(num_unique_edges);
        auto                      elements_packed = parlay::pack_into_uninitialized(edges, is_unique, unique_edges);
        KASSERT(elements_packed == unique_edges.size());
        return unique_edges;
    }

private:
    template <typename Edge>
    static std::span<Edge const> exclude_split_duplicate_edges(
        std::optional<Edge> left_adj_edge, std::optional<Edge> right_adj_edge, std::span<Edge const> edges
    ) {
        auto       begin = edges.begin();
        auto       end   = edges.end();
        auto const less  = SrcDstWeightOrder<Edge>{};
        if (left_adj_edge) {
            begin = std::upper_bound(begin, end, left_adj_edge.value(), less);
        }
        if (right_adj_edge) {
            end = std::lower_bound(begin, end, right_adj_edge.value(), less);
            if (end != edges.end()) {
                // if [end, edges.end()) share the source, destination and weight with
                // right_edge, then keep first such edge
                auto const& first_righteq_edge = *end;
                KASSERT(
                    first_righteq_edge.get_src() == right_adj_edge->get_src()
                    && first_righteq_edge.get_dst() == right_adj_edge->get_dst()
                    && first_righteq_edge.get_weight() == right_adj_edge->get_weight()
                );
                std::advance(end, 1);
            }
        }
        return std::span<Edge const>(begin, end);
    }
};

namespace edge_processing {

namespace internal {
/// @brief (src, dst) of an edge, both relative to the vertex range, in one 64 bit value.
template <typename EdgeType>
VId combined_id(EdgeType const& edge, VertexRange const& vertex_range) {
    return pack_endpoints(vertex_range.to_local_index(edge.get_src()), vertex_range.to_local_index(edge.get_dst()));
}

/// @brief Weight quantile below which roughly \param target_set_size edges are expected to lie.
/// Estimated from a random sample of \param edges, so the actual number can differ, in particular
/// as all edges tied with the pivot weight fall below it.
template <typename EdgeType>
Weight determine_pivot(std::span<EdgeType const> edges, std::size_t target_set_size) {
    if (edges.empty()) {
        return 1;
    }
    std::mt19937                               gen(0);
    std::uniform_int_distribution<std::size_t> distrib(0, edges.size() - 1);
    std::size_t const                          sample_size =
        std::min(edges.size(), std::max(std::size_t{2000}, static_cast<std::size_t>(edges.size() * 0.005)));
    default_init_vector<EdgeType> sample(sample_size);
    for (std::size_t i = 0; i < sample_size; ++i) {
        sample[i] = edges[distrib(gen)];
    }
    ips4o::parallel::sort(sample.begin(), sample.end(), WeightOrder<EdgeType>{});
    double const quantile = std::min(1.0, static_cast<double>(target_set_size) / static_cast<double>(edges.size()));
    std::size_t const index =
        std::min(sample_size - 1, static_cast<std::size_t>(quantile * static_cast<double>(sample_size)));
    return sample[index].get_weight();
}
} // namespace internal

/// @brief Removing parallel edges (u,v) keeping only the lightest among them is a bottleneck for
/// graphs with high locality. Sampling based alternative:
/// 1. determine a pivot weight partitioning the edges into E_< and E_> with E_< << E_>
/// 2. remove the duplicates in E_< via sorting and store the remaining edges in a set
/// 3. scan over E_> removing all edges already contained in the set
/// 4. remove the duplicates in the remaining edges via sorting (left to the caller)
///
/// Only pays off while the set fits into cache, hence the bound on its size; plain sorting is
/// faster otherwise.
///
/// Drops the parallel edges of \param edges that a lighter sampled edge already covers. The
/// survivors are written back and \param edges is shrunk to them. Only edges strictly contained in
/// \param vertex_range are considered, so duplicates split between two ranks stay for the sorting
/// based removal, as do the edges not covered by the sample.
template <typename EdgeType>
void prefilter_parallel_edges_mutating(
    std::span<EdgeType>& edges, VertexRange const& vertex_range, std::size_t target_set_size
) {
    auto const pivot      = internal::determine_pivot(std::span<EdgeType const>{edges}, target_set_size);
    auto const is_sampled = [&](EdgeType const& edge) {
        return vertex_range.is_strictly_contained(edge) && edge.get_weight() <= pivot;
    };
    auto sampled_edges = parlay::filter(edges, is_sampled);
    ips4o::parallel::sort(sampled_edges.begin(), sampled_edges.end(), SrcDstWeightOrder<EdgeType>{});
    auto const unique_sampled_edges =
        DuplicateRemoval::filter_sorted_edges(std::span<EdgeType const>{sampled_edges.data(), sampled_edges.size()});

    std::unordered_set<VId> covered_edges;
    covered_edges.reserve(unique_sampled_edges.size());
    for (auto const& edge: unique_sampled_edges) {
        covered_edges.insert(internal::combined_id(edge, vertex_range));
    }
    auto const is_not_covered = [&](EdgeType const& edge) {
        return !vertex_range.is_strictly_contained(edge)
               || covered_edges.find(internal::combined_id(edge, vertex_range)) == covered_edges.end();
    };
    auto const remaining_edges = parlay::filter(edges, is_not_covered);

    KASSERT(unique_sampled_edges.size() + remaining_edges.size() <= edges.size());
    parallel_for(0, unique_sampled_edges.size(), [&](std::size_t i) { edges[i] = unique_sampled_edges[i]; });
    std::size_t const offset = unique_sampled_edges.size();
    parallel_for(0, remaining_edges.size(), [&](std::size_t i) { edges[offset + i] = remaining_edges[i]; });
    edges = edges.first(offset + remaining_edges.size());
}

} // namespace edge_processing
} // namespace kamsta
