#pragma once

#include <algorithm>
#include <numeric>

#include <kamping/collectives/gather.hpp>
#include <kamping/communicator.hpp>

#include "ips4o/ips4o.hpp"

// #include "kamsta/datastructures/union_find.hpp"
// #include "definitions.hpp"
// #include "mpi/allreduce.hpp"
// #include "mpi/context.hpp"
// #include "mpi/gather.hpp"
// #include "util/macros.hpp"
// #include "util/timer.hpp"
#include <kamping/measurements/timer.hpp>

#include "kamsta/datastructures/union_find.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

struct return_edge_ids_t {
    explicit return_edge_ids_t() = default;
};
inline constexpr return_edge_ids_t return_edge_ids_tag{};

namespace internal {
/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename GetMSTEdge, typename Compare>
inline auto local_kruskal(std::span<EdgeType> edges, GetMSTEdge&& get_mst_edge_object, Compare&& comp = Compare{}) {
    using ReturnType = std::invoke_result_t<GetMSTEdge, EdgeType>;
    std::vector<ReturnType> mst_edges;
    if (edges.empty()) {
        return mst_edges;
    }
    kamping::measurements::timer().start("local_kruskal_init");
    VId const   max_vertex = get_maximum_vertex(edges);
    std::size_t n          = static_cast<std::size_t>(max_vertex) + 1;
    UnionFind   uf(n);
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().start("local_kruskal_sorting");
    ips4o::parallel::sort(edges.begin(), edges.end(), comp);
    kamping::measurements::timer().stop_and_append();
    kamping::measurements::timer().start("local_kruskal_mst_edges");
    mst_edges.reserve(n - 1);
    for (auto& elem: edges) {
        if (uf.find(elem.get_src()) == uf.find(elem.get_dst()))
            continue;
        mst_edges.push_back(get_mst_edge_object(elem));
        uf.unite(elem.get_src(), elem.get_dst());
    }
    kamping::measurements::timer().stop_and_append();
    return mst_edges;
}
} // namespace internal

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<GlobalEdgeId> local_kruskal(std::span<EdgeType> edges, return_edge_ids_t /*tag*/) {
    auto get_edge_id = [](auto const& edge) {
        return edge.get_global_id();
    };
    return internal::local_kruskal(edges, get_edge_id, Compare{});
}

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename EdgeType, typename Compare = WeightSrcDstOrder<EdgeType>>
inline std::vector<EdgeType> local_kruskal(std::span<EdgeType> edges) {
    auto get_edge_id = [](auto const& edge) {
        return edge;
    };
    return internal::local_kruskal(edges, get_edge_id, Compare{});
}

template <typename EdgeType>
inline std::vector<EdgeType> gather_mst(std::span<EdgeType const> edges) {
    using namespace kamping;
    auto recv_edges = comm_world().gatherv(send_buf(edges));
    return local_kruskal(std::span{recv_edges});
}

template <typename EdgeType>
inline std::vector<EdgeType> gather_mst(std::vector<EdgeType> edges) {
    using namespace kamping;
    auto recv_edges = comm_world().gatherv(send_buf(edges));
    return local_kruskal(std::span{recv_edges});
}

template <typename EdgeType>
inline std::vector<GlobalEdgeId> gather_mst(std::span<EdgeType const> edges, return_edge_ids_t tag) {
    using namespace kamping;
    auto recv_edges = comm_world().gatherv(send_buf(edges));
    return local_kruskal(std::span{recv_edges}, tag);
}

} // namespace kamsta
