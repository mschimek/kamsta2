#pragma once

#include <cstddef>
#include <vector>

#include <kamping/measurements/counter.hpp>

namespace kamsta::stats {

struct BoruvkaStats {

  std::size_t distributed_boruvka_iterations = 0;
  std::vector<std::size_t> num_vertices_at_start;
  std::vector<std::size_t> num_edges_at_start;
  std::vector<std::size_t> num_edges_after_redistribution;
  std::vector<std::size_t> num_edges_after_duplicate_removal;
  std::string name_suffix = "";

  void commit() {
    using namespace kamping::measurements;
    counter().append("distributed_boruvka_iterations",
                     static_cast<std::int64_t>(distributed_boruvka_iterations),
                     {GlobalAggregationMode::max});
    auto const agg_ops = {GlobalAggregationMode::sum,
                          GlobalAggregationMode::max,
                          GlobalAggregationMode::min};
    for (std::size_t i = 0; i < distributed_boruvka_iterations; ++i) {
      counter().append("num_vertices_at_start--" + name_suffix,
                       static_cast<std::int64_t>(num_vertices_at_start[i]),
                       agg_ops);
      counter().append("num_edges_at_start--" + name_suffix,
                       static_cast<std::int64_t>(num_edges_at_start[i]),
                       agg_ops);

      if (i < num_edges_after_redistribution.size()) {
        counter().append(
            "num_edges_after_redistribution--" + name_suffix,
            static_cast<std::int64_t>(num_edges_after_redistribution[i]),
            agg_ops);
      }
      if (i < num_edges_after_duplicate_removal.size()) {
        counter().append(
            "num_edges_after_duplicate_removal--" + name_suffix,
            static_cast<std::int64_t>(num_edges_after_duplicate_removal[i]),
            agg_ops);
      }
    }
  }
};

} // namespace kamsta::stats
