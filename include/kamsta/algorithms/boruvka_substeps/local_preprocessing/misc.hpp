#pragma once

#include <span>

#include <parlay/hash_table.h>
#include <spdlog/spdlog.h>

#include "kamsta/datastructures/growt.hpp"
#include "kamsta/datastructures/vertex_compactification.hpp"

namespace kamsta {

namespace local_preprocessing {

/// a vertex is surely unsplit if it cannot be split over multiple PEs,
/// i.e. not the first and not the last one.
inline bool is_local_and_surely_unsplit(VId const& v, VertexRange const& range) {
    return ((range.begin() < v) && ((v + 1) < range.end()));
}

template <typename Edge>
inline bool is_surely_local(Edge const& e, VertexRange const range) {
    return is_local_and_surely_unsplit(e.get_src(), range) && is_local_and_surely_unsplit(e.get_dst(), range);
}

template <typename Edge>
inline bool is_local(Edge const& e, VertexRange const range) {
    return range.contained_in_range(e.get_dst());
}

template <typename Map>
VId get_new_name_ghost_vertex(VId const& v, Map const& map) {
    auto it = growt::find(map, v);
    KASSERT(it != map.end(), "request vertex not contained in map");
    return (*it).second;
}

inline VId get_new_name_local_vertex(VId v, VertexRange const& vertex_range) {
    return v - vertex_range.begin();
}

template <typename EdgeType, typename Map>
void rename_edges(
    std::span<EdgeType> local_edges, std::span<EdgeType> nonlocal_edges, Map const& new_names, VertexRange const& range
) {
    parallel_for(0, local_edges.size(), [&](std::size_t i) {
        auto&      edge = local_edges[i];
        auto const src  = get_new_name_local_vertex(edge.get_src(), range);
        auto const dst  = get_new_name_local_vertex(edge.get_dst(), range);
        edge.set_src(src);
        edge.set_dst(dst);
    });
    parallel_for(0, nonlocal_edges.size(), [&](std::size_t i) {
        auto&      edge = nonlocal_edges[i];
        auto const src  = get_new_name_local_vertex(edge.get_src(), range);
        auto const dst  = get_new_name_ghost_vertex(edge.get_dst(), new_names);
        edge.set_src(src);
        edge.set_dst(dst);
    });
}

template <typename EdgeType>
class PartitionedEdges {
public:
    PartitionedEdges(default_init_vector<EdgeType>&& edges, std::size_t num_local_edges, std::size_t num_nonlocal_edges)
        : edges_{std::move(edges)},
          num_local_edges_{num_local_edges},
          num_nonlocal_edges_{num_nonlocal_edges} {
        KASSERT(num_local_edges + num_nonlocal_edges == edges_.size());
    }
    auto local_edges() {
        return std::span(edges_.begin(), num_local_edges_);
    }
    auto nonlocal_edges() {
        return std::span(edges_.begin() + static_cast<std::int64_t>(num_local_edges_), num_nonlocal_edges_);
    }
    auto edges() {
        return std::span<EdgeType>{edges_};
    }
    auto extract_edges() {
        return edges_;
    }

private:
    default_init_vector<EdgeType> edges_;
    std::size_t                   num_local_edges_;
    std::size_t                   num_nonlocal_edges_;
};

/// @brief Map all vertices in (src, dst) in E to [0,n'] with n' = |{endpoints
/// in E}|
template <typename EdgeType>
auto compactify_edges(std::span<EdgeType const> edges) {
    auto                              gather_root_logger = spdlog::get("gather-root");
    default_init_vector<LocalWEdgeId> compactified_edges(edges.size());
    if (edges.empty()) {
        return compactified_edges;
    }

    GlobalEdgeId const first_edge_id   = edges.front().get_edge_id();
    auto               get_local_index = [first_edge_id](GlobalEdgeId global_id) {
        return static_cast<LocalEdgeId>(global_id - first_edge_id);
    };

    VertexRange const vertex_range(edges, false); // check whether edges are usually sorted
    std::size_t const num_local_edges = parlay::count_if(edges, [&](auto const& edge) {
        return is_local(edge, vertex_range) && edge.get_src() < edge.get_dst();
    });
    std::size_t const num_cut_edges   = edges.size() - (2ull * num_local_edges);

    auto compute_nonlocal_vertices = [&]() {
        parlay::hashtable<parlay::hash_numeric<VId>> table(
            static_cast<std::size_t>(static_cast<double>(num_cut_edges) * 1.1),
            parlay::hash_numeric<VId>{}
        );
        parallel_for(0, edges.size(), [&](std::size_t i) {
            auto const edge = edges[i];
            if (!is_local(edge, vertex_range)) {
                table.insert(edge.get_dst());
            }
        });
        return table.entries();
    };
    auto                     nonlocal_vertices = compute_nonlocal_vertices();
    std::size_t const        map_size = static_cast<std::size_t>(static_cast<double>(nonlocal_vertices.size()) * 1.1);
    growt::GlobalVIdMap<VId> map{map_size};
    parallel_for(0, nonlocal_vertices.size(), [&](std::size_t i) {
        auto const& ghost_vertex = nonlocal_vertices[i];
        growt::insert(
            map,
            ghost_vertex,
            vertex_range.size() + i
        ); // we place the ghost vertices behind all local vertices which
           // are shifted to [0, num_local_vertices)
    });
    auto convert = [&](auto const& edge) -> LocalWEdgeId {
        LocalWEdgeId local_edge{0, 0, edge.get_weight(), get_local_index(edge.get_global_id())};
        bool const   is_local_edge = is_local(edge, vertex_range);
        auto const   src           = get_new_name_local_vertex(edge.get_src(), vertex_range);
        local_edge.set_src(src);
        if (is_local_edge) {
            auto const dst = get_new_name_local_vertex(edge.get_dst(), vertex_range);
            local_edge.set_dst(dst);
        } else {
            auto const dst = get_new_name_ghost_vertex(edge.get_dst(), map);
            local_edge.set_dst(dst);
        }
        return local_edge;
    };

    auto compact_edge_seq = parlay::delayed_tabulate(edges.size(), [&](std::size_t i) { return convert(edges[i]); });
    VertexRange converted_range(0, vertex_range.size());

    std::size_t const num_filtered_edges =
        parlay::filter_into_uninitialized(compact_edge_seq, compactified_edges, [&](auto const& edge) {
            return !is_local(edge, converted_range) || edge.get_src() < edge.get_dst();
        });
    KASSERT(num_filtered_edges == num_cut_edges + num_local_edges);
    compactified_edges.resize(num_local_edges + num_cut_edges); // shrink to fit?
    return compactified_edges;
}

/// @brief Map all vertices in (src, dst) in E to [0,n'] with n' = |{endpoints
/// in E}|
template <typename EdgeType>
auto compactify_edges_backup(std::span<EdgeType const> edges) {
    auto                          gather_root_logger = spdlog::get("gather-root");
    default_init_vector<EdgeType> compactified_edges(edges.size());
    if (edges.empty()) {
        return PartitionedEdges(std::move(compactified_edges), 0u, 0u);
    }

    VertexRange       vertex_range(edges, false); // check whether edges are usually sorted
    std::size_t const num_local_edges =
        parlay::filter_into_uninitialized(edges, compactified_edges, [&](auto const& edge) {
            return is_surely_local(edge, vertex_range) && (edge.get_src() < edge.get_dst());
        });
    std::size_t const num_nonlocal_edges = parlay::filter_into_uninitialized(
        edges,
        std::span{compactified_edges}.subspan(num_local_edges),
        [&](auto const& edge) { return !is_surely_local(edge, vertex_range); }
    );
    compactified_edges.resize(num_local_edges + num_nonlocal_edges); // shrink to fit?
    PartitionedEdges compact_edges(std::move(compactified_edges), num_local_edges, num_nonlocal_edges);

    gather_root_logger->info(
        "edges: {} \n compact edges: {}, \nlocal {} \n nonlocal {}",
        edges,
        compact_edges.edges(),
        compact_edges.local_edges(),
        compact_edges.nonlocal_edges()
    );

    auto compute_nonlocal_vertices = [&]() {
        parlay::hashtable<parlay::hash_numeric<VId>> table(
            static_cast<std::size_t>(static_cast<double>(num_nonlocal_edges) * 1.1),
            parlay::hash_numeric<VId>{}
        );
        parallel_for(0, compact_edges.nonlocal_edges().size(), [&](std::size_t i) {
            auto const& cur_dst = compact_edges.nonlocal_edges()[i].get_dst();
            table.insert(cur_dst);
        });
        return table.entries();
    };
    auto                     nonlocal_vertices = compute_nonlocal_vertices();
    std::size_t const        map_size = static_cast<std::size_t>(static_cast<double>(nonlocal_vertices.size()) * 1.1);
    growt::GlobalVIdMap<VId> map{map_size};
    parallel_for(0, nonlocal_vertices.size(), [&](std::size_t i) {
        auto const& ghost_vertex = nonlocal_vertices[i];
        growt::insert(
            map,
            ghost_vertex,
            vertex_range.size() + i
        ); // we place the ghost vertices behind all local vertices which
           // are shifted to [0, num_local_vertices)
    });
    rename_edges(compact_edges.local_edges(), compact_edges.nonlocal_edges(), map, vertex_range);
    gather_root_logger->info(fmt::runtime("vertex range: {}"), vertex_range);
    gather_root_logger->info("edges: {} \n compact edges: {}", edges, compact_edges.edges());
    return compact_edges;
}

} // namespace local_preprocessing
} // namespace kamsta
