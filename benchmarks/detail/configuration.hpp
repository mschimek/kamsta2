#pragma once

#include <string>

#include <git.h>

#include "kamsta/algorithms/parameters.hpp"

namespace mst::benchmark {
enum class Graphtype { gnm, rgg2d, rgg3d, rhg, rmat, grid2d };
enum class CheckLevel { no_checks, check_result, check_consistency };
enum class Algorithm {
    boruvka,
    boruvka_debug,
    filter_boruvka,
    filter_boruvka_debug,
    boruvka_allreduce,
    gather_kruskal
};
struct Parameters {
    std::string i_mpi_adjust_alltoallv = [] {
        char* val = std::getenv("I_MPI_ADJUST_ALLTOALLV");
        if (val == nullptr) {
            return std::string{};
        }
        return std::string{val};
    }();
    std::string git_tag = std::string(git::CommitSHA1().substr(0, 8)) + (git::AnyUncommittedChanges() ? "-dirty" : "");
    std::string kagen_option_string;
    Graphtype   graphtype                      = Graphtype::gnm;
    std::size_t num_iterations                 = 1;
    std::size_t maximum_weight                 = 1u << 15;
    std::size_t num_pe                         = 1;
    std::size_t num_threads                    = 1;
    std::string json_output_path               = "stdcout";
    spdlog::level::level_enum spdlog_level     = spdlog::level::level_enum::info;
    CheckLevel                check_level      = CheckLevel::no_checks;
    Algorithm                 algorithm        = Algorithm::boruvka;
    bool                      regenerate_input = false;
    kamsta::AlgoParameters    algo_params;
};
} // namespace mst::benchmark
