#include "kamsta/algorithms/augmented_edges.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/detail/boruvka_allreduce_impl.hpp"

namespace kamsta {
namespace {
template <typename EdgeType, typename Comm>
std::vector<WEdge> run_dense_boruvka_allreduce(AlgoParameters const &algo_params,
                                               std::vector<WEdge> &&edges,
                                               EdgeIdEncoding encoding,
                                               Comm const &comm,
                                               mpi::CommCtxView ctx) {
  using namespace kamping::params;
  auto augmented_edges = make_augmented_edges<EdgeType>(edges, encoding);
  // taken before the edges are dropped
  auto const input_range = input_vertex_range(edges, encoding);
  if (encoding == EdgeIdEncoding::packed_endpoints) {
    dump(std::move(edges));
  }
  ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(),
                        SrcDstWeightOrder<EdgeType>{});
  VId const max_vertex =
      get_maximum_source_vertex(is_sorted_tag, augmented_edges);
  [[maybe_unused]] std::size_t const n = comm.allreduce_single(
      send_buf(max_vertex + 1ull), op(kamping::ops::max<>{}));
  MstEdges mst_edges{encoding};
  dense_boruvka_allreduce(n, std::span{augmented_edges}, mst_edges);
  return resolve_mst_edges(mst_edges, std::span<WEdge const>{edges}, input_range,
                           ctx, algo_params.alltoall_config);
}
} // namespace

std::vector<WEdge> dense_boruvka_allreduce(AlgoParameters const &algo_params,
                                           std::vector<WEdge> &&edges) {
  using namespace kamping::params;
  mpi::MultithreadComm comm;
  comm.set_thread_size(algo_params.num_threads);
  auto const comm_ctx = make_comm_ctx(algo_params, comm.mpi_communicator());
  auto const ctx = comm_ctx.view();
  switch (algo_params.compression_level) {
  case CompressionLevel::do_not_compress: {
    bool const uses_small_edge_type = use_small_edge_type(
        algo_params.edge_width, global_max_vertex_id(edges, comm));
    report_edge_width(uses_small_edge_type);
    auto const encoding =
        select_edge_id_encoding(algo_params.edge_id_encoding, uses_small_edge_type);
    report_edge_id_encoding(encoding);
    if (uses_small_edge_type) {
      return run_dense_boruvka_allreduce<SmallWEdgeId>(
          algo_params, std::move(edges), encoding, comm, ctx);
    }
    return run_dense_boruvka_allreduce<WEdgeId>(algo_params, std::move(edges),
                                                encoding, comm, ctx);
  }
  default: {
    return {};
  }
  }
}

template void dense_boruvka_allreduce(std::size_t const n,
                                      std::span<WEdgeId> edges,
                                      MstEdges &mst_edges);

template void dense_boruvka_allreduce(std::size_t const n,
                                      std::span<WEdgeId> edges,
                                      MstEdges &mst_edges,
                                      ParentArray &parent_array,
                                      VertexLookupTable &vertex_table);

template void dense_boruvka_allreduce(std::size_t const n,
                                      std::span<SmallWEdgeId> edges,
                                      MstEdges &mst_edges);

template void dense_boruvka_allreduce(std::size_t const n,
                                      std::span<SmallWEdgeId> edges,
                                      MstEdges &mst_edges,
                                      ParentArray &parent_array,
                                      VertexLookupTable &vertex_table);

} // namespace kamsta
