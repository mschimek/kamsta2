#include <cstddef>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "kamsta/algorithms/boruvka_substeps/largest_component.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

using kamsta::AlltoallConfig;
using kamsta::AlltoallMode;
using kamsta::ComponentSize;
using kamsta::count_incident_edges;
using kamsta::default_init_vector;
using kamsta::largest_component;
using kamsta::largest_component_by_degree;
using kamsta::VertexRepresentatives;
using kamsta::VId;
using kamsta::VID_UNDEFINED;
using kamsta::WEdge;
using kamsta::mpi::CommCtx;
using kamsta::mpi::GridCommMode;
using kamsta::mpi::GridSpec;
using kamsta::mpi::MultithreadComm;

namespace {

constexpr std::size_t num_threads = 1;

using Graph = kamsta::DistributedGraph<WEdge, false>;

/// Rank r holds the vertices 2r, 2r + 1 and 2r + 2, so it shares its smallest and its largest one
/// with its neighbours - and of the two ranks sharing a vertex, the smaller one owns it. The odd
/// vertex in the middle carries \p odd_degree edges, the even ones a single one each.
auto make_graph(std::size_t rank, std::size_t odd_degree = 1U) -> Graph {
    VId const                  first = 2U * rank;
    default_init_vector<WEdge> edges;
    edges.emplace_back(first, 1000U, 1U);
    for (std::size_t i = 0; i < odd_degree; ++i) {
        edges.emplace_back(first + 1U, 100U + i, 1U);
    }
    // the smallest dst of the shared vertex, so that the edges stay globally sorted
    edges.emplace_back(first + 2U, 0U, 1U);
    return Graph{std::move(edges)};
}

/// The representatives of the three local vertices, named by \p name_of and marked isolated by
/// \p is_isolated, both taking a global vertex id.
auto make_representatives(Graph const& graph, auto const& name_of, auto const& is_isolated) -> VertexRepresentatives {
    VertexRepresentatives representatives{graph.local_n()};
    for (std::size_t i = 0; i < graph.local_n(); ++i) {
        VId const  vertex = graph.get_global_id(static_cast<kamsta::LocalVId>(i));
        auto const rank   = kamping::comm_world().rank_signed();
        if (is_isolated(vertex)) {
            representatives.set_as_isolated_vertex(i, name_of(vertex), rank);
        } else {
            representatives.set_as_final_representative(i, name_of(vertex), rank);
        }
    }
    return representatives;
}

auto never_isolated(VId) -> bool {
    return false;
}

} // namespace

/// Every case is run through both alltoallv modes: the counts are aggregated by name, so the
/// unordered delivery of the grid must not change the result.
class LargestComponentTest : public ::testing::TestWithParam<AlltoallMode> {
protected:
    MultithreadComm world;

    [[nodiscard]] static auto make_ctx() -> CommCtx {
        return CommCtx{MPI_COMM_WORLD, num_threads, std::optional<GridSpec>{GridSpec{GridCommMode::balanced}}};
    }

    [[nodiscard]] auto config() const -> AlltoallConfig {
        AlltoallConfig config;
        config.mode = GetParam();
        return config;
    }

    [[nodiscard]] auto run(std::vector<VId> const& names) const -> ComponentSize {
        CommCtx const ctx = make_ctx();
        return largest_component(std::span<VId const>{names}, ctx.view(), config());
    }

    [[nodiscard]] auto run(Graph const& graph, VertexRepresentatives const& representatives) const -> ComponentSize {
        CommCtx const ctx = make_ctx();
        return largest_component(graph, representatives, ctx.view(), config());
    }

    [[nodiscard]] auto
    run_by_degree(Graph const& graph, VertexRepresentatives const& representatives) const -> ComponentSize {
        CommCtx const ctx = make_ctx();
        return largest_component_by_degree(graph, representatives, ctx.view(), config());
    }

    [[nodiscard]] static auto
    incident_edges(Graph const& graph, VertexRepresentatives const& representatives, VId component) -> std::uint64_t {
        CommCtx const ctx = make_ctx();
        return count_incident_edges(graph, representatives, component, ctx.view());
    }

    static void expect_component(ComponentSize const& component, VId name, std::uint64_t size) {
        EXPECT_EQ(component.name, name);
        EXPECT_EQ(component.size, size);
    }
};

TEST_P(LargestComponentTest, accumulates_the_counts_of_all_ranks) {
    // 7 twice per rank, 42 once, so 7 wins regardless of the number of ranks
    expect_component(run({7, 42, 7}), 7U, 2U * world.size());
}

TEST_P(LargestComponentTest, breaks_ties_by_the_smaller_name) {
    expect_component(run({9, 5}), 5U, world.size());
}

TEST_P(LargestComponentTest, finds_a_component_only_one_rank_holds) {
    // rank r holds its own name r + 1 times, so the last rank holds the largest component
    std::vector<VId> names(world.rank() + 1U, world.rank());
    expect_component(run(names), static_cast<VId>(world.size() - 1U), world.size());
}

TEST_P(LargestComponentTest, ignores_ranks_without_vertices) {
    std::vector<VId> const names = world.is_root() ? std::vector<VId>{} : std::vector<VId>{3, 8, 3};
    if (world.size() == 1U) {
        expect_component(run(names), VID_UNDEFINED, 0U);
    } else {
        expect_component(run(names), 3U, 2U * (world.size() - 1U));
    }
}

TEST_P(LargestComponentTest, is_undefined_without_any_vertex) {
    expect_component(run({}), VID_UNDEFINED, 0U);
}

/// The shared vertices are the even ones, and each of them is held by two ranks. 800 must win, which
/// it only does while the ranks not owning their smallest vertex leave it to the rank before them:
/// 800 covers the p + 1 odd vertices and vertex 0, 1600 the p even ones above it - but 2p - 1 of
/// them once the shared ones are counted twice.
TEST_P(LargestComponentTest, counts_a_shared_vertex_once) {
    auto const  graph  = make_graph(world.rank());
    auto const  name_of = [](VId vertex) -> VId {
        return (vertex == 0U || vertex % 2U == 1U) ? 800U : 1600U;
    };
    auto const representatives = make_representatives(graph, name_of, never_isolated);
    expect_component(run(graph, representatives), 800U, world.size() + 1U);
    // one edge per rank leaves the odd vertex, plus the one leaving vertex 0 on the first rank
    EXPECT_EQ(incident_edges(graph, representatives, 800U), world.size() + 1U);
    // 1600 holds the remaining two edges per rank; the two of a shared vertex sit on different
    // ranks, so each is counted exactly once
    EXPECT_EQ(incident_edges(graph, representatives, 1600U), 2U * world.size() - 1U);
}

/// 1600 is carried by the isolated vertices only, so it must not show up at all - it would win over
/// the p vertices of 800 if it did.
TEST_P(LargestComponentTest, skips_isolated_vertices) {
    auto const graph   = make_graph(world.rank());
    auto const is_even = [](VId vertex) {
        return vertex % 2U == 0U;
    };
    auto const name_of = [&](VId vertex) -> VId {
        return is_even(vertex) ? 1600U : 800U;
    };
    auto const representatives = make_representatives(graph, name_of, is_even);
    expect_component(run(graph, representatives), 800U, world.size());
    EXPECT_EQ(incident_edges(graph, representatives, 800U), world.size());
}

/// The two variants have to disagree here: 1600 holds the p + 1 even vertices but only their 2p
/// edges, while 800 holds the p odd ones - which carry three edges each. The shared vertices show
/// that the degree side sums over the ranks instead of picking an owner: each even vertex between
/// two ranks has one of its two edges on either side.
TEST_P(LargestComponentTest, weighs_a_component_by_its_edges) {
    auto const graph   = make_graph(world.rank(), 3U);
    auto const name_of = [](VId vertex) -> VId {
        return vertex % 2U == 0U ? 1600U : 800U;
    };
    auto const representatives = make_representatives(graph, name_of, never_isolated);

    expect_component(run(graph, representatives), 1600U, world.size() + 1U);
    expect_component(run_by_degree(graph, representatives), 800U, 3U * world.size());
    EXPECT_EQ(incident_edges(graph, representatives, 1600U), 2U * world.size());
}

/// The odd vertices carry no edges at all here, which is what an isolated vertex looks like in the
/// csr. 800 must not win on the tie-break of names although it holds the p of them.
TEST_P(LargestComponentTest, a_component_without_edges_contributes_nothing) {
    auto const graph   = make_graph(world.rank(), 0U);
    auto const is_odd  = [](VId vertex) {
        return vertex % 2U == 1U;
    };
    auto const name_of = [&](VId vertex) -> VId {
        return is_odd(vertex) ? 800U : 1600U;
    };
    auto const representatives = make_representatives(graph, name_of, is_odd);
    expect_component(run_by_degree(graph, representatives), 1600U, 2U * world.size());
}

INSTANTIATE_TEST_SUITE_P(
    AlltoallModes,
    LargestComponentTest,
    ::testing::Values(AlltoallMode::direct, AlltoallMode::grid),
    [](::testing::TestParamInfo<AlltoallMode> const& info) -> std::string {
        return info.param == AlltoallMode::grid ? "grid" : "direct";
    }
);
