#include <cstddef>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "kamsta/algorithms/edge_redistribution.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

using kamsta::AlltoallAlgorithm;
using kamsta::AlltoallConfig;
using kamsta::AlltoallMode;
using kamsta::default_init_vector;
using kamsta::PEID;
using kamsta::VId;
using kamsta::WEdge;
using kamsta::mpi::CommCtx;
using kamsta::mpi::GridCommMode;
using kamsta::mpi::GridSpec;
using kamsta::mpi::MultithreadComm;

namespace {

constexpr std::size_t num_threads = 1;

/// @brief A globally sorted edge array together with the number of edges each rank holds.
struct GlobalInput {
    std::vector<WEdge>       edges;
    std::vector<std::size_t> counts;
};

auto rank_offset(std::vector<std::size_t> const& counts, PEID rank) -> std::size_t {
    return std::accumulate(counts.begin(), counts.begin() + rank, std::size_t{0});
}

auto local_edges(GlobalInput const& input, PEID rank) -> default_init_vector<WEdge> {
    auto const begin = rank_offset(input.counts, rank);
    auto const end   = begin + input.counts[static_cast<std::size_t>(rank)];
    return default_init_vector<WEdge>{input.edges.begin() + begin, input.edges.begin() + end};
}

/// @brief What \ref kamsta::unsplit_neighborhoods has to produce: every edge on the rank holding the
/// first edge of its source vertex, in unchanged global order.
auto expected_edges(GlobalInput const& input, PEID rank) -> std::vector<WEdge> {
    auto const owner_of = [&](std::size_t index) {
        while (index > 0 && input.edges[index - 1].get_src() == input.edges[index].get_src()) {
            --index;
        }
        PEID        owner  = 0;
        std::size_t offset = 0;
        for (PEID r = 0; r < static_cast<PEID>(input.counts.size()); ++r) {
            offset += input.counts[static_cast<std::size_t>(r)];
            if (index < offset) {
                owner = r;
                break;
            }
        }
        return owner;
    };
    std::vector<WEdge> expected;
    for (std::size_t i = 0; i < input.edges.size(); ++i) {
        if (owner_of(i) == rank) {
            expected.push_back(input.edges[i]);
        }
    }
    return expected;
}

auto as_vector(default_init_vector<WEdge> const& edges) -> std::vector<WEdge> {
    return {edges.begin(), edges.end()};
}

/// @brief Rank `r` holds the remaining edges of vertex `r` and the first ones of vertex `r + 1`, so
/// every vertex but the first and the last is split between two neighboring ranks.
auto staircase(PEID size) -> GlobalInput {
    GlobalInput input;
    for (PEID r = 0; r < size; ++r) {
        auto const src = static_cast<VId>(r);
        input.edges.emplace_back(src, src + 100, 1);
        input.edges.emplace_back(src + 1, src + 200, 2);
        input.counts.push_back(2);
    }
    return input;
}

/// @brief A single vertex whose neighborhood spans every rank.
auto one_hub(PEID size) -> GlobalInput {
    GlobalInput input;
    for (PEID r = 0; r < size; ++r) {
        input.edges.emplace_back(0, static_cast<VId>(r) + 1, 1);
        input.counts.push_back(1);
    }
    return input;
}

/// @brief Like \ref staircase, but the odd ranks are empty, i.e. a split vertex continues on a rank
/// that is not the sender's direct neighbor.
auto staircase_with_empty_ranks(PEID size) -> GlobalInput {
    GlobalInput input;
    for (PEID r = 0; r < size; ++r) {
        if (r % 2 == 1) {
            input.counts.push_back(0);
            continue;
        }
        auto const src = static_cast<VId>(r);
        input.edges.emplace_back(src, src + 100, 1);
        input.edges.emplace_back(src + 1, src + 200, 2);
        input.counts.push_back(2);
    }
    return input;
}

/// @brief One vertex per rank, i.e. nothing is split and nothing must move.
auto disjoint(PEID size) -> GlobalInput {
    GlobalInput input;
    for (PEID r = 0; r < size; ++r) {
        input.edges.emplace_back(static_cast<VId>(r), static_cast<VId>(r) + 100, 1);
        input.counts.push_back(1);
    }
    return input;
}

class UnsplitNeighborhoodsTest : public ::testing::TestWithParam<AlltoallMode> {
protected:
    MultithreadComm world;

    [[nodiscard]] auto ctx() const -> CommCtx {
        return CommCtx{MPI_COMM_WORLD, num_threads, std::optional<GridSpec>{GridSpec{GridCommMode::balanced, 1}}};
    }

    void run_and_compare(GlobalInput const& input) {
        CommCtx const  comm_ctx = ctx();
        AlltoallConfig config{AlltoallAlgorithm::builtin, GetParam(), 0U};
        auto const     rank = world.rank_signed();

        auto const result = kamsta::unsplit_neighborhoods(local_edges(input, rank), comm_ctx.view(), config);
        EXPECT_EQ(as_vector(result), expected_edges(input, rank));
    }
};

TEST_P(UnsplitNeighborhoodsTest, staircase) {
    run_and_compare(staircase(world.size_signed()));
}

TEST_P(UnsplitNeighborhoodsTest, one_hub) {
    run_and_compare(one_hub(world.size_signed()));
}

TEST_P(UnsplitNeighborhoodsTest, staircase_with_empty_ranks) {
    run_and_compare(staircase_with_empty_ranks(world.size_signed()));
}

TEST_P(UnsplitNeighborhoodsTest, disjoint_neighborhoods_are_left_alone) {
    run_and_compare(disjoint(world.size_signed()));
}

TEST_P(UnsplitNeighborhoodsTest, no_edges_at_all) {
    GlobalInput input;
    input.counts.assign(static_cast<std::size_t>(world.size()), 0);
    run_and_compare(input);
}

INSTANTIATE_TEST_SUITE_P(
    AlltoallModes,
    UnsplitNeighborhoodsTest,
    ::testing::Values(AlltoallMode::direct, AlltoallMode::grid),
    [](::testing::TestParamInfo<AlltoallMode> const& info) -> std::string {
        return info.param == AlltoallMode::grid ? "grid" : "direct";
    }
);

} // namespace
