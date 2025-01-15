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
#include "kamsta/datastructures/union_find.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

/**
 * Runs Kruskal's algorithm on the input edges.
 * Assume that the maximum vertex is present as src within some of the (src, dst,
 */
template <typename Edges, typename Compare = WeightSrcDstOrder<typename Edges::value_type>>
inline Edges local_kruskal(Edges& edges) {
    if (edges.empty()) {
        return Edges{};
    }
    VId const   max_vertex = get_maximum_vertex(edges);
    std::size_t n          = static_cast<std::size_t>(max_vertex) + 1;
    UnionFind   uf(n);
    ips4o::parallel::sort(edges.begin(), edges.end(), Compare{});
    Edges mst_edges;
    mst_edges.reserve(n - 1);

    for (auto& elem: edges) {
        if (uf.find(elem.get_src()) == uf.find(elem.get_dst()))
            continue;
        mst_edges.push_back(elem);
        uf.unite(elem.get_src(), elem.get_dst());
    }
    return mst_edges;
}

template <typename Edges>
inline Edges gather_mst(Edges const& edges) {
    using namespace kamping;
    auto recv_edges = comm_world().gatherv(send_buf(edges));
    return local_kruskal(recv_edges);
}

} // namespace kamsta
