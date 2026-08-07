#pragma once

#include <functional>

#include <CLI/CLI.hpp>
#include <mst_benchmark/configuration.hpp>

#include "detail/kamsta_config.hpp"

namespace mst::benchmark {

/// Registers kamsta's options in group "kamsta". Returns the post-parse validation, which has to
/// run after app.parse() because it needs to know which options were actually given.
auto add_kamsta_options(CLI::App& app, KamstaConfig& config) -> std::function<void()>;

/// Copies the harness-level settings that kamsta's algorithms need into their own config.
void apply_common_parameters(Parameters const& params, KamstaConfig& config);

} // namespace mst::benchmark
