#pragma once

#include <atomic>
#include <span>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {

namespace atomic_op {

/**
 * @brief Atomically compares and replaces a with new_a iff comp(new_a, a) is true, i.e. new_a < a.
 *        Note: This version is probably not lock_free
 * */
template <typename Comp>
void write_min(std::atomic<LocalEdgeIdWeightDst>& a, LocalEdgeIdWeightDst const& new_a, Comp&& comp = Comp{}) {
    auto curr = a.load();
    while (comp(new_a, curr) && !a.compare_exchange_weak(curr, new_a, std::memory_order_relaxed)) {
    }
}
/**
 * @brief Atomically compares and replaces index with new_index iff comp(ref_elements[new_index], ref_elements[index])
 * is true, i.e. new_a < a.
 * */
template <typename T, typename Comp>
void write_min(
    std::atomic<LocalEdgeId>& index,
    LocalEdgeId const&        new_index,
    std::span<T const>        ref_elements,
    Comp&&                    comp      = Comp{},
    LocalEdgeId const         undefined = LOCAL_EDGEID_UNDEFINED
) {
    static_assert(std::atomic<LocalEdgeId>::is_always_lock_free);
    auto cur_index = index.load(std::memory_order_relaxed);
    while (cur_index == undefined && !index.compare_exchange_weak(cur_index, new_index, std::memory_order_relaxed)) {
        // special case: if uninitialized update to any value
    }
    cur_index            = index.load(std::memory_order_relaxed);
    T const& cur_element = ref_elements[cur_index];
    T const& new_element = ref_elements[new_index];
    while (comp(new_element, cur_element)
           && !index.compare_exchange_weak(cur_index, new_index, std::memory_order_relaxed)) {
    }
}
} // namespace atomic_op

struct FindMinimumEdge {
    static default_init_vector<LocalEdgeId>
    extract_local_edge_id(default_init_vector<std::atomic<LocalEdgeIdWeightDst>> const& edges) {
        default_init_vector<LocalEdgeId> ids(edges.size());
        parallel_for(0, edges.size(), [&](std::size_t i) {
            auto const elem = edges[i].load(std::memory_order_relaxed);
            ids[i]          = elem.edge_id;
        });
        return ids;
    }
    static default_init_vector<LocalEdgeId>
    extract_local_edge_id(default_init_vector<std::atomic<LocalEdgeId>> const& edges) {
        default_init_vector<LocalEdgeId> ids(edges.size());
        parallel_for(0, edges.size(), [&](std::size_t i) {
            auto const elem = edges[i].load(std::memory_order_relaxed);
            ids[i]          = elem;
        });
        return ids;
    }
};

/// @brief This strategy for finding the minimum weight edge incident to each vertex uses a write_min operation which is
/// more likely to be lock-free as it operates on indices and loading/comparing the actual data from a referenced edge
/// array. Note that this may come at the cost of reduced locality and more memory accesses.
struct FindMinimumEdgeInParallel : public FindMinimumEdge {
    template <typename Graph>
    static default_init_vector<LocalEdgeId> execute(Graph const& graph) {
        // initialze min_edges for each local vertex with sentinel element
        default_init_vector<std::atomic<LocalEdgeId>> min_edges(graph.local_n());
        parallel_for(0, min_edges.size(), [&](std::size_t i) {
            min_edges[i].store(LOCAL_EDGEID_UNDEFINED, std::memory_order_relaxed);
        });

        // lexicographically compares edges with respect to (weight, dst vertex) values
        auto comp = [](auto const& lhs, auto const& rhs) {
            auto const lhs_weight = lhs.get_weight();
            auto const rhs_weight = rhs.get_weight();
            if (lhs_weight == rhs_weight) {
                return lhs.get_dst() < rhs.get_dst();
            }
            return lhs_weight < rhs_weight;
        };

        // iterate over all edges in parallel and try to write edge e=(v,u) as min edge for v if e has lower weight (or
        // smaller u) than previous value.
        std::span<typename Graph::EdgeType const> edges{graph.edges()};
        parallel_for(0, edges.size(), [&](std::size_t i) {
            auto const& cur_edge             = edges[i];
            auto&       src_vertex_min_entry = min_edges[graph.get_local_id(cur_edge.get_src())];
            atomic_op::write_min(
                src_vertex_min_entry,
                static_cast<std::uint32_t>(i),
                edges,
                comp,
                LOCAL_EDGEID_UNDEFINED
            );
        });
        // return local edge id of minimum weight edges only
        return extract_local_edge_id(min_edges);
    }
};

/// @brief This strategy for finding the minimum weight edge incident to each vertex uses a write_min operation which is
/// less likely to be lock-free as it operates on a proxy object encapsulating the {local_edge_id, weight, dst} of the
/// current entry in the minimum edge array for each vertex. array.
struct FindMinimumEdgeInParallelProxyObject : public FindMinimumEdge {
    template <typename Graph>
    static default_init_vector<LocalEdgeId> execute(Graph const& graph) {
        // initialze min_edges for each local vertex with sentinel element
        default_init_vector<std::atomic<LocalEdgeIdWeightDst>> min_edges(graph.local_n());
        parallel_for(0, min_edges.size(), [&](std::size_t i) {
            min_edges[i].store(
                LocalEdgeIdWeightDst{LOCAL_EDGEID_UNDEFINED, WEIGHT_INF, VID_UNDEFINED},
                std::memory_order_relaxed
            );
        });

        // lexicographically compares edges with respect to (weight, dst vertex) values
        auto comp = [](LocalEdgeIdWeightDst const& lhs, LocalEdgeIdWeightDst const& rhs) {
            if (lhs.weight == rhs.weight) {
                return lhs.dst < rhs.dst;
            }
            return lhs.weight < rhs.weight;
        };

        // iterate over all edges in parallel and try to write edge e=(v,u) as min edge for v if e has lower weight (or
        // smaller u) than previous value.
        auto const& edges = graph.edges();
        parallel_for(0, edges.size(), [&](std::size_t i) {
            auto const&                cur_edge = edges[i];
            LocalEdgeIdWeightDst const id_weight_dst{
                static_cast<uint32_t>(i),
                cur_edge.get_weight(),
                cur_edge.get_dst()
            };
            auto& src_vertex_min_entry = min_edges[graph.get_local_id(cur_edge.get_src())];
            atomic_op::write_min(src_vertex_min_entry, id_weight_dst, comp);
        });
        // return local edge id of minimum weight edges only
        return extract_local_edge_id(min_edges);
    }
};

} // namespace kamsta
