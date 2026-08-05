#pragma once

#include <span>

#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"

namespace kamsta {
template <class EdgeType>
std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n, std::span<EdgeType> edges);

template <class EdgeType>
std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n, std::span<EdgeType> edges,
                             ParentArray &parent_array,
                             VertexLookupTable &vertex_table);

std::vector<WEdge> dense_boruvka_allreduce(AlgoParameters const &algo_params,
                                           std::vector<WEdge> &&edges);

extern template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                             std::span<WEdgeId> edges);

extern template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                             std::span<WEdgeId> edges,
                                             ParentArray &parent_array,
                                             VertexLookupTable &vertex_table);

extern template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                             std::span<SmallWEdgeId> edges);

extern template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                             std::span<SmallWEdgeId> edges,
                                             ParentArray &parent_array,
                                             VertexLookupTable &vertex_table);

} // namespace kamsta
