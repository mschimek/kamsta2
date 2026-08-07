#pragma once

#include <cstddef>
#include <cstdlib>
#include <string>

#include <git.h>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "mst_benchmark/memory_monitoring.hpp"

namespace mst::benchmark {

enum class CheckLevel { no_checks, check_result, check_consistency };

/// Harness-generic run configuration. Algorithm-specific knobs belong in the client's own config
/// struct, surfaced through AbstractAlgorithm::config_json().
struct Parameters {
    std::string i_mpi_adjust_alltoallv = [] {
        char* val = std::getenv("I_MPI_ADJUST_ALLTOALLV");
        return val == nullptr ? std::string{} : std::string{val};
    }();
    std::string git_tag = std::string(git::CommitSHA1().substr(0, 8)) + (git::AnyUncommittedChanges() ? "-dirty" : "");
    std::string kagen_option_string;
    std::size_t num_iterations                 = 1;
    std::size_t num_pe                         = 1;
    std::size_t num_threads                    = 1;
    std::string json_output_path               = "stdout";
    spdlog::level::level_enum spdlog_level     = spdlog::level::level_enum::info;
    CheckLevel                check_level      = CheckLevel::no_checks;
    MemoryLogLevel            memory_log_level = MemoryLogLevel::none;
    bool                      regenerate_input = false;
};

} // namespace mst::benchmark
