#pragma once

#include <kamping/measurements/counter.hpp>

namespace kamsta {
namespace measurements {

inline auto min_max_sum_agg_ops()
    -> std::vector<kamping::measurements::GlobalAggregationMode> const & {
  static std::vector<kamping::measurements::GlobalAggregationMode> agg_ops = {
      kamping::measurements::GlobalAggregationMode::min,
      kamping::measurements::GlobalAggregationMode::max,
      kamping::measurements::GlobalAggregationMode::sum};
  return agg_ops;
}
} // namespace measurements
} // namespace kamsta
