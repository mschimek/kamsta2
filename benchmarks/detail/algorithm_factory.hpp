#pragma once

#include <memory>

#include "detail/algorithm.hpp"

namespace mst::benchmark {

auto get_algorithm(KamstaConfig const& config) -> std::unique_ptr<KamstaAbstractAlgorithm>;

} // namespace mst::benchmark
