#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include <nlohmann/json.hpp>

#include "mst_benchmark/configuration.hpp"
#include "mst_benchmark/edge.hpp"

namespace mst::benchmark {

template <EdgeLike Edge>
class AbstractAlgorithm {
public:
    AbstractAlgorithm()                                            = default;
    AbstractAlgorithm(AbstractAlgorithm const&)                    = default;
    AbstractAlgorithm(AbstractAlgorithm&&)                         = delete;
    auto operator=(AbstractAlgorithm const&) -> AbstractAlgorithm& = default;
    auto operator=(AbstractAlgorithm&&) -> AbstractAlgorithm&      = delete;
    virtual ~AbstractAlgorithm()                                   = default;

    virtual void process_input(std::vector<Edge>)                                  = 0;
    virtual void run()                                                             = 0;
    virtual auto get_mst_edges() -> std::vector<Edge>&                             = 0;
    virtual auto get_mst_edge_ids() -> std::optional<std::vector<std::uint64_t>>   = 0;

    /// Merged into the report's `config` object, winning over Parameters on key collision.
    /// Empty by default, so an algorithm with no knobs need not override it.
    /// ordered_json, not json: the latter sorts keys and would scramble the report.
    virtual auto config_json() const -> nlohmann::ordered_json { return nlohmann::ordered_json::object(); }
};

template <EdgeLike Edge>
using AlgorithmFactory = std::function<std::unique_ptr<AbstractAlgorithm<Edge>>(Parameters const&)>;

} // namespace mst::benchmark
