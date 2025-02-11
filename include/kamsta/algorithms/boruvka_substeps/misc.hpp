#pragma once

#include <kamping/collectives/allreduce.hpp>

#include "kamsta/algorithms/parameters.hpp"

namespace kamsta {
template <typename Graph, typename Communicator>
inline bool stop_distributed_boruvka(Graph const& graph, Communicator const& comm, AlgoParameters const& params) {
    using namespace kamping;
    std::size_t       global_num_vertices   = comm.allreduce_single(send_buf(graph.local_n()), op(ops::plus<>{}));
    bool const        stop_boruvka          = global_num_vertices <= params.distributed_boruvka_vertex_threshold;
    return stop_boruvka;
}
} // namespace kamsta
