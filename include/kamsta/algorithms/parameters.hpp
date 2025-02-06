#pragma once

#include <cstddef>

namespace kamsta {
struct AlgoParameters {
    std::size_t num_threads = 1;
    std::size_t max_ranks_per_compute_node = 1;
};
} // namespace kamsta
