#include <algorithm>
#include <array>

#include <gtest/gtest.h>
#include <kagen/context.h>
#include <kamping/collectives/allgather.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>
#include <mpi.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "kamsta/algorithms/augmented_edges.hpp"
#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/edge_width.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/union_find.hpp"
#include "kamsta/datastructures/vertex_range.hpp"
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

using EdgeKey = std::array<std::uint64_t, 3>;

/// @brief \param edge as (min endpoint, max endpoint, weight), so that its two directions compare
/// equal.
EdgeKey edge_key(kamsta::WEdge const& edge) {
    auto const src = edge.get_src();
    auto const dst = edge.get_dst();
    return {std::min(src, dst), std::max(src, dst), edge.get_weight()};
}

/// @brief All of \param edges, on every rank, as sorted \ref edge_key s.
std::vector<EdgeKey> gather_edge_keys(std::vector<kamsta::WEdge> const& edges) {
    using namespace kamping;
    std::vector<std::uint64_t> flat;
    flat.reserve(3u * edges.size());
    for (auto const& edge: edges) {
        auto const key = edge_key(edge);
        flat.insert(flat.end(), key.begin(), key.end());
    }
    auto const           all = comm_world().allgatherv(send_buf(flat));
    std::vector<EdgeKey> keys(all.size() / 3u);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = {all[3u * i], all[(3u * i) + 1u], all[(3u * i) + 2u]};
    }
    std::ranges::sort(keys);
    return keys;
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

/// The reduction is what compactifies, so its locality threshold has to be disabled - otherwise
/// these tests silently degrade into the ones without a reduction as soon as the graph is spread
/// over enough ranks for most of its edges to be cut edges.
kamsta::AlgoParameters compactifying_params(BoruvkaGraphTest& test) {
    auto params                                = test.make_params(kamsta::LocalReductionLevel::local_contraction);
    params.local_reduction.compactify_vertices = true;
    params.local_reduction.edge_threshold      = 0.0;
    return params;
}

TEST_P(BoruvkaGraphTest, local_contraction_with_compactification) {
    run_and_compare(compactifying_params(*this));
}

TEST_P(BoruvkaGraphTest, filter_boruvka_with_compactification) {
    run_and_compare(compactifying_params(*this), kamsta::filter_boruvka);
}

/// The compactification may only shrink the id space. It cannot be asserted to make it exactly
/// dense: a vertex whose component is contracted in full, and one that carried no edge to begin
/// with, are numbered as well but have no edge left to show up in.
TEST_P(BoruvkaGraphTest, compactification_does_not_grow_the_id_space) {
    using namespace kamping;
    auto const max_vertex_after_reduction = [&](bool compactify) {
        auto params                                = compactifying_params(*this);
        params.local_reduction.compactify_vertices = compactify;
        auto edges = kamsta::narrow_edges<kamsta::WEdge>(generate_graph(std::get<0>(GetParam())));

        kamsta::mpi::MultithreadComm comm;
        auto const                   comm_ctx = kamsta::make_comm_ctx(params, comm.mpi_communicator());
        auto const                   reduced =
            kamsta::preprocessing<kamsta::WEdge, kamsta::WEdgeId>(params, std::move(edges), comm_ctx.view());
        return kamsta::global_max_vertex_id(reduced.edges, comm_ctx.view().comm());
    };
    EXPECT_LE(max_vertex_after_reduction(true), max_vertex_after_reduction(false));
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

TEST_P(BoruvkaGraphTest, unsplit_neighborhoods) {
    auto params                  = make_params(kamsta::LocalReductionLevel::local_contraction);
    params.unsplit_neighborhoods = true;
    run_and_compare(params);
}

/// Packed edge ids drop the exchange that puts an mst edge back onto the rank that held it, so the
/// redistribution has to reproduce that placement on its own.
TEST_P(BoruvkaGraphTest, packed_edge_ids_report_the_mst_edges_on_their_input_rank) {
    if (std::get<1>(GetParam()) != kamsta::EdgeWidth::bits32) {
        GTEST_SKIP() << "packed edge ids need vertex ids that fit into 32 bit";
    }
    for (auto algorithm: {MstAlgorithm{kamsta::boruvka}, MstAlgorithm{kamsta::filter_boruvka}}) {
        auto params             = make_params(kamsta::LocalReductionLevel::none);
        params.edge_id_encoding = kamsta::EdgeIdEncoding::packed_endpoints;

        auto                      edges      = generate_graph(std::get<0>(GetParam()));
        auto const                edges_copy = edges;
        kamsta::VertexRange const input_range{std::span<kamsta::WEdge const>{edges}};

        auto const mst = algorithm(params, std::move(edges));
        for (auto const& edge: mst) {
            EXPECT_TRUE(input_range.is_contained(edge.get_src()))
                << "mst edge " << edge << " is reported by a rank that covers " << input_range;
        }
        EXPECT_EQ(
            total_mst_weight(mst),
            total_mst_weight(kamsta::gather_mst(std::span<kamsta::WEdge const>{edges_copy}))
        );
    }
}

/// @brief The number of mst edges the local reduction finds with \param params, over all ranks.
///
/// Zero means it was skipped for lack of locality, which leaves the test below vacuous.
std::uint64_t locally_reduced_mst_edges(kamsta::AlgoParameters const& params, std::vector<kamsta::WEdge> const& input) {
    using namespace kamping;
    auto edges = kamsta::narrow_edges<kamsta::WEdge>(input);

    kamsta::mpi::MultithreadComm comm;
    auto const                   comm_ctx = kamsta::make_comm_ctx(params, comm.mpi_communicator());
    auto const                   reduced =
        kamsta::preprocessing<kamsta::WEdge, kamsta::WEdgeId>(params, std::move(edges), comm_ctx.view());
    return comm_world().allreduce_single(send_buf(reduced.mst_edges.size()), op(ops::plus<std::uint64_t>{}));
}

/// The local contraction renames the edges it keeps, so an edge id derived after it names a
/// contracted edge. The reported mst edges have to be input edges, and they have to form a forest.
TEST_P(BoruvkaGraphTest, mst_edges_are_input_edges_and_form_a_forest) {
    using namespace kamping;
    struct Case {
        MstAlgorithm                algorithm;
        kamsta::EdgeIdEncoding      encoding;
        kamsta::LocalReductionLevel level;
        bool                        compactify;
    };
    using enum kamsta::LocalReductionLevel;
    // a full run per case is expensive, so these cover each option twice instead of crossing them.
    // The two reduction levels differ in where the surviving edges become known: only
    // reduce_edges_then_contract compacts them before the renaming
    auto const cases = std::array{
        Case{kamsta::boruvka, kamsta::EdgeIdEncoding::positional, local_contraction, false},
        Case{kamsta::boruvka, kamsta::EdgeIdEncoding::packed_endpoints, local_contraction, true},
        Case{kamsta::filter_boruvka, kamsta::EdgeIdEncoding::positional, local_contraction, true},
        Case{kamsta::filter_boruvka, kamsta::EdgeIdEncoding::packed_endpoints, reduce_edges_then_contract, false},
        Case{kamsta::boruvka, kamsta::EdgeIdEncoding::positional, reduce_edges_then_contract, true},
    };

    auto const input           = generate_graph(std::get<0>(GetParam()));
    auto const input_keys      = gather_edge_keys(input);
    auto const expected_weight = total_mst_weight(kamsta::gather_mst(std::span<kamsta::WEdge const>{input}));
    auto const num_vertices    = kamsta::global_max_vertex_id(input, comm_world()) + 1u;

    ASSERT_GT(locally_reduced_mst_edges(compactifying_params(*this), input), 0u);

    for (auto const& test_case: cases) {
        auto params                                = compactifying_params(*this);
        params.local_reduction.level               = test_case.level;
        params.local_reduction.compactify_vertices = test_case.compactify;
        params.edge_id_encoding                    = test_case.encoding;
        SCOPED_TRACE(::testing::Message() << "encoding=" << static_cast<int>(test_case.encoding) << " level="
                                          << static_cast<int>(test_case.level)
                                          << " compactify=" << test_case.compactify);

        auto const mst      = test_case.algorithm(params, std::vector<kamsta::WEdge>{input});
        auto const mst_keys = gather_edge_keys(mst);
        EXPECT_EQ(total_mst_weight(mst), expected_weight);

        for (auto const& key: mst_keys) {
            EXPECT_TRUE(std::ranges::binary_search(input_keys, key))
                << "(" << key[0] << ", " << key[1] << ", " << key[2] << ") is not an input edge";
        }
        kamsta::UnionFind union_find{num_vertices};
        for (auto const& key: mst_keys) {
            EXPECT_NE(union_find.find(key[0]), union_find.find(key[1]))
                << "(" << key[0] << ", " << key[1] << ") closes a cycle";
            union_find.unite(key[0], key[1]);
        }
    }
}

TEST_P(BoruvkaGraphTest, filter_boruvka) {
    auto params = make_params(kamsta::LocalReductionLevel::local_contraction);
    run_and_compare(params, kamsta::filter_boruvka);
}

TEST_P(BoruvkaGraphTest, filter_boruvka_unsplit_neighborhoods) {
    auto params                  = make_params(kamsta::LocalReductionLevel::local_contraction);
    params.unsplit_neighborhoods = true;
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
