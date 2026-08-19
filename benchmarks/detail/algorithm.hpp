#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <mst_benchmark/algorithm.hpp>

#include "detail/kamsta_config.hpp"
#include "kamsta/definitions.hpp"

namespace mst::benchmark {

using KamstaAbstractAlgorithm = AbstractAlgorithm<kamsta::WEdge>;

class KamstaAlgorithm : public KamstaAbstractAlgorithm {
public:
    explicit KamstaAlgorithm(KamstaConfig config) : config_{std::move(config)} {}
    void process_input(std::vector<kamsta::WEdge> edges) override;
    auto get_mst_edges() -> std::vector<kamsta::WEdge>& override { return mst_edges_; }
    auto get_mst_edge_ids() -> std::optional<std::vector<std::uint64_t>> override { return std::nullopt; }
    auto config_json() const -> nlohmann::ordered_json override { return config_; }

protected:
    /// The debug variants report ids as default_init_vector; the harness interface is std::vector.
    auto edge_ids_as_vector() const -> std::vector<std::uint64_t> {
        return std::vector<std::uint64_t>(mst_edge_ids_.begin(), mst_edge_ids_.end());
    }

    KamstaConfig                                      config_;
    std::vector<kamsta::WEdge>                        input_edges_;
    std::vector<kamsta::WEdge>                        mst_edges_;
    kamsta::default_init_vector<kamsta::GlobalEdgeId> mst_edge_ids_;
};

class Boruvka : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

class BoruvkaDebug : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
    auto get_mst_edge_ids() -> std::optional<std::vector<std::uint64_t>> override {
        return std::make_optional(edge_ids_as_vector());
    }
};

class FilterBoruvka : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

class FilterBoruvkaDebug : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
    auto get_mst_edge_ids() -> std::optional<std::vector<std::uint64_t>> override {
        return std::make_optional(edge_ids_as_vector());
    }
};

class BoruvkaAllreduce : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

class GatheringKruskal : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

/// @brief The local Boruvka of the local reduction, run on the rank's own edges. It communicates
/// nothing, so its result is an mst only on a single rank - which \ref add_kamsta_options enforces.
class LocalBoruvka : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

/// @brief Filtering counterpart of \ref LocalBoruvka, see there.
class LocalFilterBoruvka : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

/// @brief Sequential Kruskal on the rank's own edges, the base case the local reduction falls back
/// to. Single rank only, as \ref LocalBoruvka.
class LocalKruskal : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

/// @brief Filtering counterpart of \ref LocalKruskal, see there.
class LocalFilterKruskal : public KamstaAlgorithm {
public:
    using KamstaAlgorithm::KamstaAlgorithm;
    void run() override;
};

} // namespace mst::benchmark
