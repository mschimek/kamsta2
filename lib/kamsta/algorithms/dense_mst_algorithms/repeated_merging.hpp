#pragma once

#include <vector>

#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"

namespace kamsta {

/// @brief MST by repeated merging, in the spirit of MND-MST and the dense algorithm of Dehne et al.
///
/// Every rank reduces its local subgraph, then groups of \ref RepeatedMergingParameters::group_size
/// ranks fold their edges into a group leader and the non-leaders go inactive. After
/// `ceil(log_group_size(p))` such rounds everything is on rank 0, which finishes with a sequential
/// base case. A rank keeps the mst edges it found before going inactive, so the result stays
/// distributed.
///
/// Every rank takes part in every round - with an empty edge array once it is inactive - because the
/// collectives inside the reductions and KaMPIng's timer both require a uniform hierarchy over the
/// communicator. The merging itself is pure point-to-point within a group.
///
/// The algorithm runs on edges carrying a global edge id, so that the mst edges reported by a round
/// identify *input* edges rather than the renamed ones the reduction produced.
std::vector<WEdge> repeated_merging(AlgoParameters const& algo_params, std::vector<WEdge>&& edges);

} // namespace kamsta
