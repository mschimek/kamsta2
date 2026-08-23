#pragma once

// Everything the mst_benchmark repo needs to build a kamsta benchmark executable. One struct per
// algorithm repo, same shape in each, so a driver differs only in the type it names.
//
// A struct rather than a namespace: `mst_algo::kamsta` would shadow the global `kamsta` namespace
// inside every member, and the typedefs below have to name `kamsta::WEdge`.

#include <functional>
#include <string_view>

#include <CLI/CLI.hpp>
#include <mst_benchmark/algorithm.hpp>
#include <mst_benchmark/configuration.hpp>
#include <mst_benchmark/result_verification.hpp>

#include "detail/kamsta_config.hpp"
#include "kamsta/definitions.hpp"

namespace mst_algo {

struct Kamsta {
    using Edge    = kamsta::WEdge;
    using Options = mst::benchmark::KamstaConfig;

    static constexpr std::string_view name = "kamsta";

    /// Registers kamsta's flags. The returned validator has to run after parsing, and exits on a
    /// bad combination rather than returning a status.
    static auto add_options(CLI::App& app, Options& options) -> std::function<void()>;

    /// Runs after MPI_Init and after parsing, but *before* the validator returned by add_options():
    /// it installs kamsta's backward-mpi handlers, and the validator already talks to MPI. Also
    /// copies the harness-level settings into `options`.
    static void setup(int argc, char** argv, mst::benchmark::Parameters const& params, Options& options);

    /// Releases what setup() installed. Must run before MPI_Finalize.
    static void teardown();

    /// Copies `options`, so setup() has to have run first.
    static auto factory(Options const& options) -> mst::benchmark::AlgorithmFactory<Edge>;

    /// Reference check against kamsta's own Kruskal, for --checks-level check_result.
    static auto verifier() -> mst::benchmark::Verifier<Edge>;
};

} // namespace mst_algo
