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

struct BoruvkaGraphTest : ::testing::TestWithParam<std::string> {
    kamsta::AlgoParameters make_params(
        kamsta::LocalReductionLevel         reduction = kamsta::LocalReductionLevel::local_contraction,
        kamsta::VertexCompactificationLevel compaction =
            kamsta::VertexCompactificationLevel::do_not_compact_in_first_round,
        std::size_t boruvka_threshold = 500
    ) {
        kamsta::AlgoParameters params;
        params.compression_level                    = kamsta::CompressionLevel::do_not_compress;
        params.local_reduction_level                = reduction;
        params.local_reduction_edge_threshold       = 0.5;
        params.vertex_compaction_level              = compaction;
        params.distributed_boruvka_vertex_threshold = boruvka_threshold;
        return params;
    }

    void run_and_compare(kamsta::AlgoParameters const& params) {
        auto edges      = generate_graph(GetParam());
        auto edges_copy = edges;

        auto boruvka_mst  = kamsta::boruvka(params, std::move(edges));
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

std::string const kagen_small = "type=gnm-undirected;edgeweights_generator=uniform_random;"
                                "edgeweights_range_begin=1;edgeweights_range_end=100000;N=10;M=13";

std::string const kagen_medium = "type=gnm-undirected;edgeweights_generator=uniform_random;"
                                 "edgeweights_range_begin=1;edgeweights_range_end=100000;N=15;M=18";

INSTANTIATE_TEST_SUITE_P(SmallGraph, BoruvkaGraphTest, ::testing::Values(kagen_small));

INSTANTIATE_TEST_SUITE_P(MediumGraph, BoruvkaGraphTest, ::testing::Values(kagen_medium));

} // namespace
