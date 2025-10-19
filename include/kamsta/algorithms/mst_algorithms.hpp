#pragma once

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"

#include <vector>

namespace kamsta {
std::vector<WEdge> boruvka(AlgoParameters const &algo_params,
                           std::vector<WEdge> &&edges);

std::vector<WEdge> filter_boruvka(AlgoParameters const &algo_params,
                                  std::vector<WEdge> &&edges);
} // namespace kamsta
