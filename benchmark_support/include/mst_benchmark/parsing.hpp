#pragma once

#include <span>

#include <CLI/CLI.hpp>

#include "mst_benchmark/configuration.hpp"

namespace mst::benchmark {

/// Registers the harness-generic options. Clients add their own to the same app afterwards.
///
/// Collective: this and finalize() read the communicator, so MPI must be initialized and every
/// rank must call both.
void add_common_options(CLI::App& app, Parameters& params);

/// Post-CLI11 fixup: rank count, OMP thread count, log level. Client-specific validation belongs
/// in the client, after app.parse().
void finalize(Parameters& params);

/// add_common_options + parse + finalize, for clients with no options of their own.
auto parse(std::span<char*> args) -> Parameters;

} // namespace mst::benchmark
