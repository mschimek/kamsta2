#pragma once

#include <kamping/collectives/allreduce.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/boruvka_substeps/local_preprocessing/misc.hpp"

namespace kamsta {

template <typename Edges>
double compute_local_edge_ratio(Edges const& edges) {
    VertexRange const vertex_range(edges, false);

    std::size_t const num_local_edges = parlay::count_if(edges, [&](auto const& edge) {
        return local_preprocessing::is_surely_local(edge, vertex_range);
    });

    using namespace kamping;
    std::size_t const total_num_local_edges = comm_world().allreduce_single(send_buf(num_local_edges), op(std::plus{}));
    std::size_t const total_num_edges       = comm_world().allreduce_single(send_buf(edges.size()), op(std::plus{}));

    return static_cast<double>(total_num_local_edges) / static_cast<double>(total_num_edges);
}

/// @brief Computes an MST based on the locally owned edges.
template <typename EdgeType>
default_init_vector<EdgeType> discard_local_non_mst_edges(std::span<EdgeType const> edges) {
    auto gather_root_logger = spdlog::get("gather-root");
    VertexRange        vertex_range(edges, false); // check whether edges are usually sorted
    GlobalEdgeId const first_edge_id = edges.empty() ? GLOBAL_EDGEID_UNDEFINED : edges.front().get_edge_id();
    auto               compact_edges = local_preprocessing::compactify_edges(edges);
    KASSERT(compact_edges.edges().size() == edges.size());
    gather_root_logger->critical("compact-size: {} {}", compact_edges.edges().size(), edges.size());
    default_init_vector<LocalWEdgeId> local_wedges(compact_edges.edges().size());
    auto                              get_local_index = [first_edge_id](GlobalEdgeId global_id) {
        return global_id - first_edge_id;
    };
    gather_root_logger->critical("compact: {}", compact_edges.edges());
    parallel_init(local_wedges, [&](std::size_t index) {
        auto const& edge = compact_edges.edges()[index];
        return LocalWEdgeId{
            static_cast<LocalVId>(edge.get_src()),
            static_cast<LocalVId>(edge.get_dst()),
            edge.get_weight(),
            get_local_index(edge.get_global_id())
        };
    });
    for (auto const edge: local_wedges) {
        if (edge.get_edge_id() >= edges.size()) {
            spdlog::critical("edge {}, {}", edge, edges.size());
        }
    }
    auto comp       = WeightIndirectMinMaxEndpointOrder<LocalWEdgeId, EdgeType>{edges};
    auto get_mst_id = [](auto const& edge) {
        return edge.get_edge_id();
    };
    auto const mst_edge_ids = internal::local_kruskal(std::span{local_wedges}, get_mst_id, comp);
    dump(std::move(local_wedges));

    auto all_mst_edges =
        parlay::delayed_tabulate(mst_edge_ids.size(), [&](std::size_t i) { return edges[(mst_edge_ids[i])]; });

    auto surviving_local_edges = parlay::filter(all_mst_edges, [&](auto const edge) {
        return local_preprocessing::is_surely_local(edge, vertex_range);
    });

    default_init_vector<EdgeType> surviving_edges(
        surviving_local_edges.size() * 2 + compact_edges.nonlocal_edges().size()
    );
    gather_root_logger->info(
        fmt::runtime("local {}, nonlocal {}, mst-edges {}, local_mst_edges {}"),
        compact_edges.local_edges().size(),
        compact_edges.nonlocal_edges().size(),
        mst_edge_ids.size(),
        surviving_local_edges.size()
    );
    parallel_for(0, surviving_local_edges.size(), [&](std::size_t i) {
        auto const& edge       = surviving_local_edges[i];
        surviving_edges[2 * i] = edge;
        auto flipped           = edge;
        flipped.set_src(edge.get_dst());
        flipped.set_dst(edge.get_src());
        flipped.set_weight_and_edge_id(edge.get_weight(), edge.get_edge_id());
        surviving_edges[2 * i + 1] = flipped;
    });
    gather_root_logger->info("nonlocal edges: {}", compact_edges.nonlocal_edges());
    parallel_for(0, compact_edges.nonlocal_edges().size(), [&](std::size_t i) {
        std::size_t local_index = get_local_index(compact_edges.nonlocal_edges()[i].get_edge_id());
        surviving_edges[i + 2 * surviving_local_edges.size()] = edges[local_index];
    });
    ips4o::parallel::sort(surviving_edges.begin(), surviving_edges.end(), SrcDstOrder<EdgeType>{});
    gather_root_logger->info("surviving edges: {}", surviving_edges);
    return surviving_edges;
}
// parlay::hashtable<parlay::hash_numeric<VId>> ids(
//     static_cast<std::size_t>(static_cast<double>(mst_edge_ids.size()) * 1.1),
//     parlay::hash_numeric<VId>{}
//);

// parallel_for(0, mst_edge_ids.size(), [&](std::size_t i) { ids.insert(mst_edge_ids[i]); });
// std::size_t        mst_edges     = parlay::count_if(compact_edges.local_edges(), [&](auto const& edge) {
//     return edge.get_edge_id() == ids.find(edge.get_edge_id());
// });
// default_init_vector<EdgeType> reduced_edges((mst_edges.size() * 2ull) +
//                   renamed_non_local_edges.size());

// return default_init_vector<EdgeType>{};
// }
} // namespace kamsta
