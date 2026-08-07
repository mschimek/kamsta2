#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>

#include "mst_benchmark/edge.hpp"

namespace mst::benchmark {

/// Checks an MST against the input. Injected because computing a reference MST is the client's
/// business, not the harness's. An empty verifier disables --checks-level check_result.
template <EdgeLike Edge>
using Verifier = std::function<bool(std::vector<Edge> const& mst_edges, std::vector<Edge> const& input_edges)>;

/// Cross-iteration determinism check: every iteration must report the same MST edge ids.
inline auto check_mst_edge_ids(std::vector<std::optional<std::vector<std::uint64_t>>> const& ids_per_iter) -> bool {
    if (ids_per_iter.empty()) {
        return true;
    }
    bool const is_deterministic =
        std::all_of(ids_per_iter.begin(), ids_per_iter.end(), [&](auto const& ids) {
            return ids == ids_per_iter.front();
        });
    return kamping::comm_world().allreduce_single(
        kamping::send_buf(is_deterministic),
        kamping::op(kamping::ops::logical_and<>{})
    );
}

} // namespace mst::benchmark
