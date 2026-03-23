#pragma once

#include "detail/configuration.hpp"
#include "kamsta/algorithms/parameters.hpp"

namespace mst::benchmark {
Parameters parse(std::span<char *> args);

} // namespace mst::benchmark
