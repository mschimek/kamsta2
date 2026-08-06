#include <gtest/gtest.h>
#include <kagen/context.h>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>
#include <mpi.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/utils.hpp"

namespace {

struct LoggingSetup {
    LoggingSetup() {
        if (!spdlog::get("root")) {
            spdlog::stdout_color_mt("root");
        }
        if (!spdlog::get("gather")) {
            spdlog::stdout_color_mt("gather");
        }
        spdlog::set_level(spdlog::level::warn);
    }
};
static LoggingSetup logging_setup;

std::vector<kamsta::WEdge> generate_graph(std::string const& kagen_option_string) {
    kamping::Communicator comm;
    kagen::KaGen          gen(comm.mpi_communicator());
    gen.UseEdgeListRepresentation();
    auto                       graph = gen.GenerateFromOptionString(kagen_option_string);
    std::vector<kamsta::WEdge> edges;
    edges.reserve(graph.NumberOfLocalEdges());
    for (std::size_t i = 0; i < graph.NumberOfLocalEdges(); ++i) {
        edges.emplace_back(graph.edges[i].first, graph.edges[i].second, graph.edge_weights[i]);
    }
    return edges;
}

std::uint64_t total_mst_weight(std::vector<kamsta::WEdge> const& mst_edges) {
    using namespace kamping;
    auto local_weight = kamsta::accumulate_edge_weights(mst_edges);
    return comm_world().allreduce_single(send_buf(local_weight), op(ops::plus<std::uint64_t>{}));
}

/// Both widths are forced explicitly: the test graphs are small enough that `EdgeWidth::adaptive`
/// would always pick 32 bit, leaving the 64-bit path uncovered.
using GraphAndWidth = std::tuple<std::string, kamsta::EdgeWidth>;

using MstAlgorithm = std::vector<kamsta::WEdge> (*)(kamsta::AlgoParameters const&, std::vector<kamsta::WEdge>&&);

struct BoruvkaGraphTest : ::testing::TestWithParam<GraphAndWidth> {
    kamsta::AlgoParameters make_params(
        kamsta::LocalReductionLevel         reduction = kamsta::LocalReductionLevel::local_contraction,
        kamsta::VertexCompactificationLevel compaction =
            kamsta::VertexCompactificationLevel::do_not_compact_in_first_round,
        std::size_t boruvka_threshold = 500
    ) {
        kamsta::AlgoParameters params;
        params.compression_level                    = kamsta::CompressionLevel::do_not_compress;
        params.local_reduction.level                = reduction;
        params.local_reduction.edge_threshold       = 0.5;
        params.vertex_compaction_level              = compaction;
        params.distributed_boruvka_vertex_threshold = boruvka_threshold;
        params.edge_width                           = std::get<1>(GetParam());
        return params;
    }

    void run_and_compare(kamsta::AlgoParameters const& params, MstAlgorithm algorithm = kamsta::boruvka) {
        auto edges      = generate_graph(std::get<0>(GetParam()));
        auto edges_copy = edges;

        auto boruvka_mst  = algorithm(params, std::move(edges));
        auto expected_mst = kamsta::gather_mst(std::span<kamsta::WEdge const>{edges_copy});

        auto boruvka_weight  = total_mst_weight(boruvka_mst);
        auto expected_weight = total_mst_weight(expected_mst);

        EXPECT_EQ(boruvka_weight, expected_weight);
    }
};

TEST_P(BoruvkaGraphTest, local_contraction) {
    auto params = make_params(kamsta::LocalReductionLevel::local_contraction);
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, no_reduction) {
    auto params = make_params(kamsta::LocalReductionLevel::none);
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, compact_in_first_round) {
    auto params = make_params(
        kamsta::LocalReductionLevel::local_contraction,
        kamsta::VertexCompactificationLevel::compact_in_first_round
    );
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, low_boruvka_threshold) {
    auto params = make_params(
        kamsta::LocalReductionLevel::local_contraction,
        kamsta::VertexCompactificationLevel::do_not_compact_in_first_round,
        std::max(static_cast<std::size_t>(1), 2*kamping::world_size())
    );
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, local_edge_reduction) {
    auto params = make_params(kamsta::LocalReductionLevel::local_edge_reduction);
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, grid_alltoallv) {
    auto params                     = make_params(kamsta::LocalReductionLevel::local_contraction);
    params.alltoall_config.mode     = kamsta::AlltoallMode::grid;
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, pairwise_alltoallv) {
    auto params                      = make_params(kamsta::LocalReductionLevel::local_contraction);
    params.alltoall_config.algorithm = kamsta::AlltoallAlgorithm::pairwise;
    run_and_compare(params);
}

TEST_P(BoruvkaGraphTest, filter_boruvka) {
    auto params = make_params(kamsta::LocalReductionLevel::local_contraction);
    run_and_compare(params, kamsta::filter_boruvka);
}

TEST_P(BoruvkaGraphTest, filter_boruvka_no_reduction) {
    auto params = make_params(kamsta::LocalReductionLevel::none);
    run_and_compare(params, kamsta::filter_boruvka);
}

/// Forces the filter recursion to actually descend, but stays inside the range the algorithm is
/// meant to operate in: thresholds at 5% of the input per PE and a base-case degree of 1.
TEST_P(BoruvkaGraphTest, filter_boruvka_low_threshold) {
    using namespace kamping;
    auto const local_num_edges = generate_graph(std::get<0>(GetParam())).size();
    auto const global_num_edges =
        comm_world().allreduce_single(send_buf(local_num_edges), op(std::plus<std::size_t>{}));
    auto const threshold_per_pe = std::max<std::size_t>(1, global_num_edges / (20 * comm_world().size()));

    auto params = make_params(
        kamsta::LocalReductionLevel::local_contraction,
        kamsta::VertexCompactificationLevel::do_not_compact_in_first_round,
        std::max(static_cast<std::size_t>(1), 2 * kamping::world_size())
    );
    params.filter_parameters.local_edge_threshold_number           = threshold_per_pe;
    params.filter_parameters.stop_right_recursion_threshold_per_pe = threshold_per_pe;
    params.filter_parameters.basecase_degree_threshold             = 1.0;
    run_and_compare(params, kamsta::filter_boruvka);
}

std::string const kagen_small = "type=gnm-undirected;edgeweights_generator=uniform_random;"
                                "edgeweights_range_begin=1;edgeweights_range_end=100000;N=10;M=13";

std::string const kagen_medium = "type=gnm-undirected;edgeweights_generator=uniform_random;"
                                 "edgeweights_range_begin=1;edgeweights_range_end=100000;N=15;M=18";

std::string const kagen_rmat = "type=rmat;edgeweights_generator=uniform_random;"
                               "edgeweights_range_begin=1;edgeweights_range_end=100000;N=12;M=15";

auto const edge_widths = ::testing::Values(kamsta::EdgeWidth::bits64, kamsta::EdgeWidth::bits32);

auto const width_name = [](::testing::TestParamInfo<GraphAndWidth> const& info) -> std::string {
    return std::get<1>(info.param) == kamsta::EdgeWidth::bits32 ? "bits32" : "bits64";
};

INSTANTIATE_TEST_SUITE_P(
    SmallGraph,
    BoruvkaGraphTest,
    ::testing::Combine(::testing::Values(kagen_small), edge_widths),
    width_name
);

INSTANTIATE_TEST_SUITE_P(
    MediumGraph,
    BoruvkaGraphTest,
    ::testing::Combine(::testing::Values(kagen_medium), edge_widths),
    width_name
);

INSTANTIATE_TEST_SUITE_P(
    RmatGraph,
    BoruvkaGraphTest,
    ::testing::Combine(::testing::Values(kagen_rmat), edge_widths),
    width_name
);

} // namespace
