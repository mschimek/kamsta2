#pragma once

#include <memory>
#include "./algorithm.hpp"

std::unique_ptr<AbstractAlgorithm> get_algorithm(mst::benchmark::Parameters const& params);
