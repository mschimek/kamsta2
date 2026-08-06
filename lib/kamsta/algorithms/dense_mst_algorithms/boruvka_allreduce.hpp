#pragma once

#include <span>

#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/utils/mst_edges.hpp"

namespace kamsta {
template <class EdgeType>
void dense_boruvka_allreduce(std::size_t const n, std::span<EdgeType> edges, MstEdges &mst_edges);

template <class EdgeType>
void dense_boruvka_allreduce(std::size_t const n, std::span<EdgeType> edges,
                             MstEdges &mst_edges, ParentArray &parent_array,
                             VertexLookupTable &vertex_table);

std::vector<WEdge> dense_boruvka_allreduce(AlgoParameters const &algo_params,
                                           std::vector<WEdge> &&edges);

extern template void dense_boruvka_allreduce(std::size_t const n,
                                             std::span<WEdgeId> edges,
                                             MstEdges &mst_edges);

extern template void dense_boruvka_allreduce(std::size_t const n,
                                             std::span<WEdgeId> edges,
                                             MstEdges &mst_edges,
                                             ParentArray &parent_array,
                                             VertexLookupTable &vertex_table);

extern template void dense_boruvka_allreduce(std::size_t const n,
                                             std::span<SmallWEdgeId> edges,
                                             MstEdges &mst_edges);

extern template void dense_boruvka_allreduce(std::size_t const n,
                                             std::span<SmallWEdgeId> edges,
                                             MstEdges &mst_edges,
                                             ParentArray &parent_array,
                                             VertexLookupTable &vertex_table);

} // namespace kamsta
