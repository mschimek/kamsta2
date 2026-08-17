#pragma once

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <spdlog/fmt/bundled/base.h>

#include "kamsta/algorithms/filter_substeps/rename_edges.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/utils/sorting/multilevel_samplesort.hpp"

namespace kamsta {
template <typename EdgeType>
auto do_global_edge_filtering(
    ParentArray &parent_array, mpi::CommCtxView ctx,
    default_init_vector<EdgeType> heavy_edges,
    default_init_vector<EdgeType> leftover_edges,
    AlltoallConfig const &alltoall_config) {
  using namespace kamping::measurements;
  timer().synchronize_and_start("shortcut-parent-array");
  parent_array.shortcut();
  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt::runtime("parent array {}"),
                      parent_array.get_local_array());
  timer().stop_and_append();

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), fmt::runtime("heavy edges {}"),
                      heavy_edges);

  timer().synchronize_and_start("rename-edges");
  heavy_edges =
      rename_edges(std::move(heavy_edges), parent_array, ctx, alltoall_config);
  timer().stop_and_append();
  heavy_edges.insert(heavy_edges.end(), leftover_edges.begin(),
                     leftover_edges.end());

  SPDLOG_LOGGER_DEBUG(spdlog::get("gather"),
                      fmt::runtime("renamed {} heavy edges: {}"),
                      heavy_edges.size(), heavy_edges);
  return heavy_edges;
}
} // namespace kamsta
