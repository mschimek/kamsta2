#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/detail/boruvka_allreduce_impl.hpp"

namespace kamsta {
namespace {
template <typename EdgeType, typename Comm>
std::vector<WEdge> run_dense_boruvka_allreduce(AlgoParameters const &algo_params,
                                               std::vector<WEdge> &&edges,
                                               Comm const &comm,
                                               mpi::CommCtxView ctx) {
  using namespace kamping::params;
  UncompressedGraph<WEdge, EdgeType> input_data(std::move(edges));
  auto augmented_edges = input_data.get_wedges_with_id();
  ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(),
                        SrcDstWeightOrder<EdgeType>{});
  VId const max_vertex =
      get_maximum_source_vertex(is_sorted_tag, augmented_edges);
  [[maybe_unused]] std::size_t const n = comm.allreduce_single(
      send_buf(max_vertex + 1ull), op(kamping::ops::max<>{}));
  auto mst_edge_ids = dense_boruvka_allreduce(n, std::span{augmented_edges});
  auto input_edges = input_data.extract_wedges();
  return RedistributeMstEdges{ctx, algo_params.alltoall_config}.execute(
      std::span<WEdge const>{input_edges},
      std::span<GlobalEdgeId const>{mst_edge_ids});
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
    if (uses_small_edge_type) {
      return run_dense_boruvka_allreduce<SmallWEdgeId>(
          algo_params, std::move(edges), comm, ctx);
    }
    return run_dense_boruvka_allreduce<WEdgeId>(algo_params, std::move(edges),
                                                comm, ctx);
  }
  default: {
    return {};
  }
  }
}

template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                      std::span<WEdgeId> edges);

template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                      std::span<WEdgeId> edges,
                                      ParentArray &parent_array,
                                      VertexLookupTable &vertex_table);

template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                      std::span<SmallWEdgeId> edges);

template std::vector<GlobalEdgeId> dense_boruvka_allreduce(std::size_t const n,
                                      std::span<SmallWEdgeId> edges,
                                      ParentArray &parent_array,
                                      VertexLookupTable &vertex_table);

} // namespace kamsta
