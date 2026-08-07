#pragma once

#include <nlohmann/json.hpp>

#include "mst_benchmark/configuration.hpp"

namespace mst::benchmark {

NLOHMANN_JSON_SERIALIZE_ENUM(
    CheckLevel,
    {{CheckLevel::no_checks, "no_checks"},
     {CheckLevel::check_result, "check_result"},
     {CheckLevel::check_consistency, "check_consistency"}}
)

NLOHMANN_JSON_SERIALIZE_ENUM(
    MemoryLogLevel,
    {{MemoryLogLevel::none, "none"},
     {MemoryLogLevel::root_only, "root_only"},
     {MemoryLogLevel::all, "all"},
     {MemoryLogLevel::min_max_avg, "min_max_avg"}}
)

// Fields listed here are the only ones that reach the report — keep in sync with Parameters.
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    Parameters,
    i_mpi_adjust_alltoallv,
    git_tag,
    kagen_option_string,
    num_iterations,
    num_pe,
    num_threads,
    json_output_path,
    spdlog_level,
    check_level,
    memory_log_level,
    regenerate_input
)

} // namespace mst::benchmark
