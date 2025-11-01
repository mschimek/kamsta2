#include "detail/result_verification.hpp"

#include "kamsta/algorithms/base_mst_algorithms.hpp"

#include <kamping/collectives/allreduce.hpp>
#include <kamping/collectives/barrier.hpp>
#include <kamping/communicator.hpp>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

bool mst::benchmark::check_result(
    std::vector<kamsta::WEdge> const mst_edges,
    std::vector<kamsta::WEdge> const &input_edges) {
  using namespace kamping;
  auto const expected_mst_edges =
      kamsta::gather_mst(std::span<kamsta::WEdge const>{input_edges});
  auto const expected_local_mst_weight =
      kamsta::accumulate_edge_weights(expected_mst_edges);
  auto const local_mst_weight = kamsta::accumulate_edge_weights(mst_edges);
  auto const expected_mst_weight_sum = comm_world().allreduce_single(
      send_buf(expected_local_mst_weight), op(ops::plus<std::uint64_t>{}));
  auto const mst_weight_sum = comm_world().allreduce_single(
      send_buf(local_mst_weight), op(ops::plus<std::uint64_t>{}));

  auto const total_num_mst_edges = comm_world().allreduce_single(
      send_buf(mst_edges.size()), op(ops::plus<std::uint64_t>{}));
  if (expected_mst_weight_sum != mst_weight_sum) {
    spdlog::get("root")->critical("actual weight: {}, expected weight {}",
                                  mst_weight_sum, expected_mst_weight_sum);
    spdlog::get("root")->critical("actual #edges: {}, expected #edges {}",
                                  total_num_mst_edges,
                                  expected_mst_edges.size());
    // spdlog::get("root")->critical("actual mst edges {}", mst_edges);
  }
  comm_world().barrier();
  return expected_mst_weight_sum == mst_weight_sum;
}

bool mst::benchmark::check_mst_edge_ids(
    std::vector<
        std::optional<kamsta::default_init_vector<kamsta::GlobalEdgeId>>> const
        &mst_edges_ids_per_iter) {

  using namespace kamping;
  if (mst_edges_ids_per_iter.empty()) {
    return true;
  }
  bool is_deterministic = std::all_of(
      mst_edges_ids_per_iter.begin(), mst_edges_ids_per_iter.end(),
      [&](const auto &ids) { return ids == mst_edges_ids_per_iter.front(); });

  return comm_world().allreduce_single(send_buf(is_deterministic),
                                       op(ops::logical_and<>{}));
}
