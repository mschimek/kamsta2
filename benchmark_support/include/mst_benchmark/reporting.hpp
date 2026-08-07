#pragma once

#include <concepts>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace mst::benchmark {

auto make_output_stream(std::string const& output_file) -> std::unique_ptr<std::ostream>;

class Report {
public:
    void step_iteration();
    void print(std::ostream& out);

    void push_stats(std::string const& key, std::invocable auto&& compute_stats) {
        if (stats_.contains(key)) {
            return;
        }
        stats_[key] = compute_stats();
    }

    template <typename T>
    void push_stats(std::string const& key, T const& stats) {
        push_stats(key, [&]() { return stats; });
    }

    /// Merges, so several clients (harness config, algorithm config) can contribute. Later calls
    /// win on key collision; repeated calls with the same content are idempotent.
    template <typename T>
    void push_config(T const& config) {
        config_.update(nlohmann::ordered_json(config), /*merge_objects=*/true);
    }

private:
    nlohmann::ordered_json              config_;
    nlohmann::ordered_json              stats_;
    std::vector<nlohmann::ordered_json> times_;
    std::vector<nlohmann::ordered_json> counters_;
};

} // namespace mst::benchmark
