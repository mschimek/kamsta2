#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <kamping/collectives/allgather.hpp>
#include <kamping/communicator.hpp>
#include <mpi.h>

#include "kamsta/utils/mpi/comm_ctx.hpp"

using kamsta::mpi::CommCtx;
using kamsta::mpi::CommCtxView;
using kamsta::mpi::GridCommMode;
using kamsta::mpi::GridSpec;
using kamsta::mpi::MultithreadComm;

namespace {

constexpr std::size_t num_threads = 1;

/// The global ranks of all members of \p subcomm, ordered by their rank within it.
auto members(MultithreadComm const& subcomm, int global_rank) -> std::vector<int> {
    auto const gathered = subcomm.allgather(kamping::send_buf(global_rank));
    return {gathered.begin(), gathered.end()};
}

} // namespace

class CommCtxTest : public ::testing::Test {
protected:
    MultithreadComm world;

    [[nodiscard]] auto make(std::optional<GridSpec> spec) const -> CommCtx {
        return CommCtx{MPI_COMM_WORLD, num_threads, spec};
    }
};

TEST_F(CommCtxTest, without_grid) {
    CommCtx const     ctx  = make(std::nullopt);
    CommCtxView const view = ctx.view();

    EXPECT_FALSE(ctx.has_grid());
    EXPECT_FALSE(view.has_grid());
    EXPECT_EQ(view.comm().size(), world.size());
    EXPECT_EQ(view.comm().rank(), world.rank());
    EXPECT_EQ(view.num_threads(), num_threads);
}

TEST_F(CommCtxTest, view_is_a_view_not_a_copy) {
    CommCtx const ctx = make(std::nullopt);

    // Two views taken from the same context must alias the same communicator and the same pool —
    // that is the whole point of the owner/view split.
    EXPECT_EQ(&ctx.view().comm(), &ctx.view().comm());
    EXPECT_EQ(&ctx.view().pool(), &ctx.view().pool());
}

TEST_F(CommCtxTest, v2_view_carries_the_same_communicator_and_pool) {
    CommCtx const     ctx  = make(std::nullopt);
    CommCtxView const view = ctx.view();

    auto const v2 = view.v2();
    EXPECT_EQ(v2.mpi_handle(), view.comm().mpi_communicator());
    EXPECT_EQ(&v2.pool(), &view.pool());
}

TEST_F(CommCtxTest, balanced_grid_is_complete) {
    CommCtx const     ctx  = make(GridSpec{GridCommMode::balanced});
    CommCtxView const view = ctx.view();

    ASSERT_TRUE(view.has_grid());
    auto const& grid = view.grid();
    // Only complete grids are supported: the dimensions must multiply to the communicator size.
    EXPECT_EQ(grid.grid().dim_size(0) * grid.grid().dim_size(1), world.size());
    EXPECT_EQ(grid.grid().subcomm(0).size(), static_cast<int>(grid.grid().dim_size(0)));
    EXPECT_EQ(grid.grid().subcomm(1).size(), static_cast<int>(grid.grid().dim_size(1)));
}

TEST_F(CommCtxTest, topology_aware_grid_is_complete) {
    CommCtx const ctx = make(GridSpec{GridCommMode::topology_aware});

    ASSERT_TRUE(ctx.has_grid());
    auto const& grid = ctx.view().grid();
    EXPECT_EQ(grid.grid().dim_size(0) * grid.grid().dim_size(1), world.size());
}

namespace {

auto dims_of(kamsta::mpi::GridStorage const& grid) -> std::vector<std::size_t> {
    std::vector<std::size_t> dims;
    for (std::size_t i = 0; i < grid.grid().num_dims(); ++i) {
        dims.push_back(grid.grid().dim_size(i));
    }
    return dims;
}

auto product(std::vector<std::size_t> const& dims) -> std::size_t {
    return std::accumulate(dims.begin(), dims.end(), std::size_t{1}, std::multiplies<>{});
}

} // namespace

// topology_aware keeps the compute node as the innermost level and factors the node count into the
// levels before it, for however many levels were asked for.
TEST_F(CommCtxTest, topology_aware_grid_keeps_the_compute_node_innermost) {
    auto const node_size = world.split_to_shared_memory().size();

    for (std::size_t num_dims = 1; num_dims <= 4; ++num_dims) {
        CommCtx const ctx  = make(GridSpec{GridCommMode::topology_aware, {}, num_dims});
        auto const    dims = dims_of(ctx.view().grid());

        EXPECT_EQ(dims.size(), num_dims);
        EXPECT_EQ(product(dims), world.size());
        // The ragged fallback drops to a fully balanced factoring, so only claim this for a
        // homogeneous decomposition.
        if (num_dims > 1 && world.size() % node_size == 0) {
            EXPECT_EQ(dims.back(), node_size);
            EXPECT_EQ(product(dims) / dims.back(), world.size() / node_size);
        }
    }
}

TEST_F(CommCtxTest, balanced_grid_honours_the_requested_number_of_levels) {
    for (std::size_t num_dims = 1; num_dims <= 4; ++num_dims) {
        CommCtx const ctx  = make(GridSpec{GridCommMode::balanced, {}, num_dims});
        auto const    dims = dims_of(ctx.view().grid());

        EXPECT_EQ(dims.size(), num_dims);
        EXPECT_EQ(product(dims), world.size());
    }
}

TEST_F(CommCtxTest, manual_grid_uses_the_requested_innermost_size) {
    for (std::size_t ranks_per_node = 1; ranks_per_node <= world.size(); ++ranks_per_node) {
        if (world.size() % ranks_per_node != 0) {
            continue;
        }
        CommCtx const ctx  = make(GridSpec{GridCommMode::manual, {world.size() / ranks_per_node, ranks_per_node}});
        auto const&   grid = ctx.view().grid();

        EXPECT_EQ(grid.grid().dim_size(1), ranks_per_node);
        EXPECT_EQ(grid.grid().subcomm(1).size(), static_cast<int>(ranks_per_node));
        EXPECT_EQ(grid.grid().subcomm(0).size(), static_cast<int>(world.size() / ranks_per_node));
    }
}

// The layout claim the two-level sample sort relies on: dstl is row-major with stride(k-1) == 1, so
// dimension 1 groups *consecutive* ranks and dimension 0 groups ranks *strided* by the intra-node size.
TEST_F(CommCtxTest, intra_node_group_holds_consecutive_ranks) {
    for (std::size_t ranks_per_node = 1; ranks_per_node <= world.size(); ++ranks_per_node) {
        if (world.size() % ranks_per_node != 0) {
            continue;
        }
        CommCtx const ctx  = make(GridSpec{GridCommMode::manual, {world.size() / ranks_per_node, ranks_per_node}});
        auto const&   grid = ctx.view().grid();

        auto const rpn   = static_cast<int>(ranks_per_node);
        auto const first = (world.rank_signed() / rpn) * rpn;

        std::vector<int> expected(ranks_per_node);
        std::iota(expected.begin(), expected.end(), first);
        auto const intra = kamsta::mpi::as_kamping_comm(grid.grid().subcomm(1), num_threads);
        EXPECT_EQ(members(intra, world.rank_signed()), expected);
    }
}

TEST_F(CommCtxTest, inter_node_group_holds_strided_ranks) {
    for (std::size_t ranks_per_node = 1; ranks_per_node <= world.size(); ++ranks_per_node) {
        if (world.size() % ranks_per_node != 0) {
            continue;
        }
        CommCtx const ctx  = make(GridSpec{GridCommMode::manual, {world.size() / ranks_per_node, ranks_per_node}});
        auto const&   grid = ctx.view().grid();

        auto const       rpn = static_cast<int>(ranks_per_node);
        std::vector<int> expected;
        for (int rank = world.rank_signed() % rpn; rank < world.size_signed(); rank += rpn) {
            expected.push_back(rank);
        }
        auto const inter = kamsta::mpi::as_kamping_comm(grid.grid().subcomm(0), num_threads);
        EXPECT_EQ(members(inter, world.rank_signed()), expected);
    }
}

// Narrowed views deliberately carry no grid: the multi-level sample sort's exchanges on these
// communicators already *are* the grid routing, so they must never be routed again.
TEST_F(CommCtxTest, narrowed_views_carry_no_grid) {
    CommCtx const     ctx  = make(GridSpec{GridCommMode::balanced});
    CommCtxView const view = ctx.view();
    ASSERT_TRUE(view.has_grid());

    auto const        level = kamsta::mpi::as_kamping_comm(view.grid().grid().subcomm(0), num_threads);
    CommCtxView const narrowed = view.with_comm(level);

    EXPECT_FALSE(narrowed.has_grid());
    EXPECT_EQ(&narrowed.comm(), &level);
    // The pool and thread count survive narrowing.
    EXPECT_EQ(&narrowed.pool(), &view.pool());
    EXPECT_EQ(narrowed.num_threads(), num_threads);
}

// The blocks the multi-level sort agrees its splitters on: level 0 spans everything, the last level's
// block is its own subcommunicator, and the intermediate ones are the ranks sharing all preceding
// coordinates — `stride(level - 1)` consecutive ranks.
TEST_F(CommCtxTest, group_comms_span_the_ranks_sharing_preceding_coordinates) {
    for (std::size_t ranks_per_node = 1; ranks_per_node <= world.size(); ++ranks_per_node) {
        if (world.size() % ranks_per_node != 0) {
            continue;
        }
        CommCtx const ctx  = make(GridSpec{GridCommMode::manual, {world.size() / ranks_per_node, ranks_per_node}});
        auto const&   grid = ctx.view().grid();

        for (std::size_t level = 1; level < grid.grid().num_dims(); ++level) {
            auto const stride = static_cast<int>(grid.grid().stride(level - 1));
            auto const first  = (world.rank_signed() / stride) * stride;

            std::vector<int> expected(static_cast<std::size_t>(stride));
            std::iota(expected.begin(), expected.end(), first);
            EXPECT_EQ(members(grid.group_comm(level), world.rank_signed()), expected);
        }
    }
}
