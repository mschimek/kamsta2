#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <kamping/spdlog_adapter/logging.hpp>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif
#include <spdlog/stopwatch.h>

#include "mst_benchmark/algorithm.hpp"
#include "mst_benchmark/build_config.hpp"
#include "mst_benchmark/configuration.hpp"
#include "mst_benchmark/edge.hpp"
#include "mst_benchmark/graph_generation.hpp"
#include "mst_benchmark/memory_monitoring.hpp"
#include "mst_benchmark/reporting.hpp"
#include "mst_benchmark/result_verification.hpp"
#include "mst_benchmark/serialization.hpp"
#include "mst_benchmark/utils.hpp"

namespace mst::benchmark {

namespace detail {

template <EdgeLike Edge>
auto run_algorithm(Parameters const& params, AlgorithmFactory<Edge> const& make_algorithm, std::vector<Edge>&& edgelist) {
    using namespace kamping::measurements;
    spdlog::stopwatch stopwatch;
    auto              algo = make_algorithm(params);
    timer().synchronize_and_start("process_input");
    algo->process_input(std::move(edgelist));
    timer().stop_and_append();
    timer().synchronize_and_start("overall_algorithm");
    algo->run();
    timer().stop_and_append();
    SPDLOG_LOGGER_INFO(spdlog::get("root"), "Finished run in {} secs.", stopwatch);
    return algo;
}

} // namespace detail

template <EdgeLike Edge>
void run_experiments(
    Parameters const&             params,
    AlgorithmFactory<Edge> const& make_algorithm,
    Verifier<Edge> const&         verify = {}
) {
    using namespace kamping;
    using namespace kamping::measurements;
    auto const aggregators = std::vector<GlobalAggregationMode>{
        GlobalAggregationMode::min,
        GlobalAggregationMode::max,
        GlobalAggregationMode::sum
    };
    auto const& comm = kamping::comm_world();

    auto generate_edgelist = [&] {
        spdlog::stopwatch sw;
        auto              edges = generate_graph<Edge>(params);
        SPDLOG_LOGGER_INFO(spdlog::get("root"), "Finished graph generation in {} secs.", sw);
        log_memory(params.memory_log_level, "after graph generation", get_max_memory_mb());
        return edges;
    };

    auto edgelist = generate_edgelist();

    Report report;
    // Pushed once, before any algorithm config, so config_json() reliably wins on key collision.
    report.push_config(params);
    report.push_config(build_config_json());
    std::vector<std::optional<std::vector<std::uint64_t>>> mst_edge_ids_per_iteration;
    for (std::size_t i = 0; i < params.num_iterations; ++i) {
        std::vector<Edge> edgelist_for_iteration;
        if (params.regenerate_input) {
            edgelist_for_iteration = (i == 0) ? std::move(edgelist) : generate_edgelist();
        } else {
            edgelist_for_iteration = edgelist;
        }
        auto        algo      = detail::run_algorithm<Edge>(params, make_algorithm, std::move(edgelist_for_iteration));
        auto const& mst_edges = algo->get_mst_edges();
        mst_edge_ids_per_iteration.push_back(algo->get_mst_edge_ids());
        auto const                  mst_weight   = accumulate_edge_weights(mst_edges);
        [[maybe_unused]] auto const total_weight = comm.allreduce_single(send_buf(mst_weight), op(ops::plus<>{}));
        [[maybe_unused]] auto const total_num_edges =
            comm.allreduce_single(send_buf(mst_edges.size()), op(ops::plus<>{}));
        SPDLOG_LOGGER_INFO(
            spdlog::get("root"),
            "MST-weight={}, #MST-edges={} instance={}",
            total_weight,
            total_num_edges,
            params.kagen_option_string
        );

        counter().add("mst_weight", static_cast<std::int64_t>(mst_weight), aggregators);
        counter().add("mst_edges", static_cast<std::int64_t>(mst_edges.size()), aggregators);

        if (params.check_level == CheckLevel::check_result && verify) {
            auto const& check_edgelist = params.regenerate_input ? generate_edgelist() : edgelist;
            if (!verify(mst_edges, check_edgelist)) {
                MPI_Abort(comm.mpi_communicator(), 1);
            }
        }
        report.push_config(algo->config_json());
        report.step_iteration();
    }

    if (params.check_level == CheckLevel::check_result || params.check_level == CheckLevel::check_consistency) {
        if (!check_mst_edge_ids(mst_edge_ids_per_iteration)) {
            MPI_Abort(comm.mpi_communicator(), 1);
        }
    }

    if (comm.is_root()) {
        auto out = make_output_stream(params.json_output_path);
        report.print(*out);
    }
}

} // namespace mst::benchmark
