#pragma once

#include <kamping/collectives/allreduce.hpp>

namespace kamsta {

struct EdgeStats {
  double local_edge_ratio() const {
    if (total_num_edges == 0) {
      return 0.0;
    }
    return static_cast<double>(total_num_surely_local_edges) /
           static_cast<double>(total_num_edges);
  }
  std::uint64_t total_num_surely_local_edges;
  std::uint64_t total_num_edges;
};

inline EdgeStats compute_edge_stats(std::uint64_t num_edges,
                                    std::uint64_t num_surely_local_edges) {
  using namespace kamping;
  EdgeStats stats;
  stats.total_num_surely_local_edges = comm_world().allreduce_single(
      send_buf(num_surely_local_edges), op(std::plus{}));
  stats.total_num_edges =
      comm_world().allreduce_single(send_buf(num_edges), op(std::plus{}));
  return stats;
}
} // namespace kamsta
