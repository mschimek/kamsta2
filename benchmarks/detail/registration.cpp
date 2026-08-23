#include <optional>

#include <backward.hpp>

#include "detail/algorithm_factory.hpp"
#include "detail/kamsta_options.hpp"
#include "detail/result_verification.hpp"
#include "mst_algo/kamsta.hpp"

namespace mst_algo {

namespace {

// The handlers are installed for the lifetime of the run and freed on teardown(), before
// MPI_Finalize. main() used to hold them as locals; they live here so that a driver does not have
// to know about backward-mpi.
std::optional<backward::MPIErrorHandler> mpi_error_handler;
std::optional<backward::SignalHandling>  signal_handling;

} // namespace

auto Kamsta::add_options(CLI::App& app, Options& options) -> std::function<void()> {
    return mst::benchmark::add_kamsta_options(app, options);
}

void Kamsta::setup(
    [[maybe_unused]] int argc, [[maybe_unused]] char** argv, mst::benchmark::Parameters const& params, Options& options
) {
    mst::benchmark::apply_common_parameters(params, options);
    mpi_error_handler.emplace(MPI_COMM_WORLD);
    // Catches the non-MPI failures the handler above does not see.
    signal_handling.emplace();
}

void Kamsta::teardown() {
    signal_handling.reset();
    mpi_error_handler.reset();
}

auto Kamsta::factory(Options const& options) -> mst::benchmark::AlgorithmFactory<Edge> {
    return [options](mst::benchmark::Parameters const&) {
        return mst::benchmark::get_algorithm(options);
    };
}

auto Kamsta::verifier() -> mst::benchmark::Verifier<Edge> {
    return [](std::vector<Edge> const& mst, std::vector<Edge> const& input) {
        return mst::benchmark::check_result(mst, input);
    };
}

} // namespace mst_algo
