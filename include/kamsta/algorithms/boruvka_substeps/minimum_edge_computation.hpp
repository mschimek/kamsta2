#pragma once

#include <atomic>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {

namespace atomic_op {

/**
 * @brief Atomically compares and replaces a with new_a iff comp(new_a, a) is true, i.e. new_a < a.
 * */
template <typename Comp>
void write_min(std::atomic<LocalEdgeIdWeightDst>& a, LocalEdgeIdWeightDst const& new_a, Comp&& comp = Comp{}) {
    auto curr = a.load();
    while (comp(new_a, curr) && !a.compare_exchange_weak(curr, new_a, std::memory_order_relaxed)) {
    }
}
} // namespace atomic_op

struct FindMinimumEdgeInParallel {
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

private:
    static default_init_vector<LocalEdgeId>
    extract_local_edge_id(default_init_vector<std::atomic<LocalEdgeIdWeightDst>> const& edges) {
        default_init_vector<LocalEdgeId> ids(edges.size());
        parallel_for(0, edges.size(), [&](std::size_t i) {
            auto const elem = edges[i].load(std::memory_order_relaxed);
            ids[i]          = elem.edge_id;
        });
        return ids;
    }
};

} // namespace kamsta
