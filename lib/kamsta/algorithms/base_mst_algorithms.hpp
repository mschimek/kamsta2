#pragma once

#include <span>
#include <vector>

#include <kamping/collectives/gather.hpp>
#include <kamping/communicator.hpp>

#include "kamsta/algorithms/local_mst_algorithms/local_kruskal.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {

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
