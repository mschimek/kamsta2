#include <gtest/gtest.h>
#include <kagen/context.h>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>
#include <mpi.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/repeated_merging.hpp"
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

void expect_mst_weight_of(kamsta::AlgoParameters const& params, std::vector<kamsta::WEdge> edges) {
    auto const expected_mst = kamsta::gather_mst(std::span<kamsta::WEdge const>{edges});
    auto const merging_mst  = kamsta::repeated_merging(params, std::move(edges));
    EXPECT_EQ(total_mst_weight(merging_mst), total_mst_weight(expected_mst));
}

/// Both widths are forced explicitly: the test graphs are small enough that `EdgeWidth::adaptive`
/// would always pick 32 bit, leaving the 64-bit path uncovered. A group size that does not divide
/// the rank count exercises the clipping in the leader's member list.
using MergingParam = std::tuple<std::string, kamsta::EdgeWidth, std::size_t>;

struct RepeatedMergingTest : ::testing::TestWithParam<MergingParam> {
    /// No process grid: the rank counts this runs at include ones that cannot be factored into a
    /// complete grid, and nothing here needs one.
    kamsta::AlgoParameters make_params(kamsta::MergingReduction reduction, bool compactify = false) {
        kamsta::AlgoParameters params;
        params.enable_multilevel_sorting           = false;
        params.alltoall_config.mode                = kamsta::AlltoallMode::direct;
        params.edge_width                          = std::get<1>(GetParam());
        params.repeated_merging.group_size         = std::get<2>(GetParam());
        params.repeated_merging.reduction          = reduction;
        params.local_reduction.compactify_vertices = compactify;
        return params;
    }

    void run_and_compare(kamsta::AlgoParameters const& params) {
        expect_mst_weight_of(params, generate_graph(std::get<0>(GetParam())));
    }
};

TEST_P(RepeatedMergingTest, no_reduction) {
    run_and_compare(make_params(kamsta::MergingReduction::none));
}

TEST_P(RepeatedMergingTest, filter_only) {
    run_and_compare(make_params(kamsta::MergingReduction::filter_only));
}

TEST_P(RepeatedMergingTest, contraction) {
    run_and_compare(make_params(kamsta::MergingReduction::contraction));
}

TEST_P(RepeatedMergingTest, filter_only_with_compactification) {
    run_and_compare(make_params(kamsta::MergingReduction::filter_only, true));
}

TEST_P(RepeatedMergingTest, contraction_with_compactification) {
    run_and_compare(make_params(kamsta::MergingReduction::contraction, true));
}

TEST_P(RepeatedMergingTest, packed_edge_ids) {
    auto params             = make_params(kamsta::MergingReduction::contraction);
    params.edge_id_encoding = kamsta::EdgeIdEncoding::packed_endpoints;
    run_and_compare(params);
}

/// Every edge on rank 0, the others take part in every round with an empty array. Also the only
/// shape in which a single-rank run does anything but the base case.
TEST_P(RepeatedMergingTest, all_edges_on_one_rank) {
    using namespace kamsta;
    std::vector<WEdge> edges;
    if (kamping::comm_world().rank() == 0u) {
        // a cycle of 12 vertices with distinct weights, stored in both directions
        constexpr VId n = 12;
        for (VId v = 0; v < n; ++v) {
            Weight const weight = static_cast<Weight>(1 + (7 * v) % n);
            edges.emplace_back(v, (v + 1) % n, weight);
            edges.emplace_back((v + 1) % n, v, weight);
        }
    }
    expect_mst_weight_of(make_params(MergingReduction::contraction), std::move(edges));
}

std::string const kagen_small = "type=gnm-undirected;edgeweights_generator=uniform_random;"
                                "edgeweights_range_begin=1;edgeweights_range_end=100000;N=10;M=13";

std::string const kagen_medium = "type=gnm-undirected;edgeweights_generator=uniform_random;"
                                 "edgeweights_range_begin=1;edgeweights_range_end=100000;N=15;M=18";

auto const edge_widths = ::testing::Values(kamsta::EdgeWidth::bits64, kamsta::EdgeWidth::bits32);
auto const group_sizes = ::testing::Values(std::size_t{2}, std::size_t{3}, std::size_t{4});

auto const param_name = [](::testing::TestParamInfo<MergingParam> const& info) -> std::string {
    std::string const width = std::get<1>(info.param) == kamsta::EdgeWidth::bits32 ? "bits32" : "bits64";
    return width + "_group" + std::to_string(std::get<2>(info.param));
};

INSTANTIATE_TEST_SUITE_P(
    SmallGraph,
    RepeatedMergingTest,
    ::testing::Combine(::testing::Values(kagen_small), edge_widths, group_sizes),
    param_name
);

INSTANTIATE_TEST_SUITE_P(
    MediumGraph,
    RepeatedMergingTest,
    ::testing::Combine(::testing::Values(kagen_medium), edge_widths, group_sizes),
    param_name
);

} // namespace
