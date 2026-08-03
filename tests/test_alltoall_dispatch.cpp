#include <algorithm>
#include <cstddef>
#include <numeric>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi/request_reply_patterns.hpp"

using kamsta::AlltoallAlgorithm;
using kamsta::AlltoallConfig;
using kamsta::AlltoallMode;
using kamsta::default_init_vector;
using kamsta::dispatch_alltoallv;
using kamsta::dispatch_alltoallv_with_layout;
using kamsta::mpi::CommCtx;
using kamsta::mpi::GridCommMode;
using kamsta::mpi::GridSpec;
using kamsta::mpi::MultithreadComm;

namespace {

constexpr std::size_t num_threads = 1;

/// Rank `r` sends `r + d + 1` elements to rank `d`, each tagged with its source so the receiver can
/// tell where it came from.
struct SendData {
    default_init_vector<int> data;
    default_init_vector<int> counts;
    default_init_vector<int> displs;
};

auto build_send(int rank, int size) -> SendData {
    SendData s;
    s.counts.resize(static_cast<std::size_t>(size));
    s.displs.resize(static_cast<std::size_t>(size));
    for (int d = 0; d < size; ++d) {
        s.counts[static_cast<std::size_t>(d)] = rank + d + 1;
    }
    std::exclusive_scan(s.counts.begin(), s.counts.end(), s.displs.begin(), 0);
    auto const total = s.displs.back() + s.counts.back();
    s.data.resize(static_cast<std::size_t>(total));
    for (int d = 0; d < size; ++d) {
        auto const base = static_cast<std::size_t>(s.displs[static_cast<std::size_t>(d)]);
        for (int i = 0; i < s.counts[static_cast<std::size_t>(d)]; ++i) {
            s.data[base + static_cast<std::size_t>(i)] = rank * 1000 + i;
        }
    }
    return s;
}

auto sorted(default_init_vector<int> const& v) -> std::vector<int> {
    std::vector<int> out(v.begin(), v.end());
    std::ranges::sort(out);
    return out;
}

auto as_vector(std::ranges::range auto const& v) -> std::vector<int> {
    return {std::ranges::begin(v), std::ranges::end(v)};
}

} // namespace

class AlltoallDispatchTest : public ::testing::Test {
protected:
    MultithreadComm world;

    [[nodiscard]] auto grid_ctx() const -> CommCtx {
        return CommCtx{MPI_COMM_WORLD, num_threads, std::optional<GridSpec>{GridSpec{GridCommMode::balanced, 1}}};
    }
};

// The flat algorithms must agree with each other; this is the baseline the grid is compared against.
TEST_F(AlltoallDispatchTest, pairwise_matches_builtin) {
    CommCtx const ctx  = grid_ctx();
    auto const    send = build_send(world.rank_signed(), world.size_signed());

    auto const builtin = dispatch_alltoallv(
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::direct},
        ctx.view(),
        send.data,
        send.counts,
        send.displs
    );
    auto const pairwise = dispatch_alltoallv(
        AlltoallConfig{AlltoallAlgorithm::pairwise, AlltoallMode::direct},
        ctx.view(),
        send.data,
        send.counts,
        send.displs
    );
    EXPECT_EQ(as_vector(builtin), as_vector(pairwise));
}

// dispatch_alltoallv does not promise an order, so the grid only has to deliver the same multiset.
TEST_F(AlltoallDispatchTest, grid_delivers_same_multiset_as_direct) {
    CommCtx const ctx  = grid_ctx();
    auto const    send = build_send(world.rank_signed(), world.size_signed());

    auto const direct = dispatch_alltoallv(
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::direct},
        ctx.view(),
        send.data,
        send.counts,
        send.displs
    );
    auto const grid = dispatch_alltoallv(
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::grid},
        ctx.view(),
        send.data,
        send.counts,
        send.displs
    );
    EXPECT_EQ(sorted(direct), sorted(grid));
}

// dispatch_alltoallv_with_layout does promise the flat layout, so the grid must match it exactly —
// data, per-source counts and displacements. This is what `mpi::request_reply` relies on.
TEST_F(AlltoallDispatchTest, grid_with_layout_is_identical_to_direct) {
    CommCtx const ctx  = grid_ctx();
    auto const    send = build_send(world.rank_signed(), world.size_signed());

    auto const direct = dispatch_alltoallv_with_layout(
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::direct},
        ctx.view(),
        send.data,
        send.counts,
        send.displs
    );
    auto const grid = dispatch_alltoallv_with_layout(
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::grid},
        ctx.view(),
        send.data,
        send.counts,
        send.displs
    );

    EXPECT_EQ(as_vector(direct.data), as_vector(grid.data));
    EXPECT_EQ(as_vector(direct.recv_counts), as_vector(grid.recv_counts));
    EXPECT_EQ(as_vector(direct.recv_displs), as_vector(grid.recv_displs));
}

// `mpi::request_reply` hands the replies back positionally — the caller locates each destination's
// block via the returned send_displs — so *both* of its exchanges must reproduce the flat layout.
// Routing the reply through an unordered exchange scrambles it and silently corrupts tree rooting.
TEST_F(AlltoallDispatchTest, request_reply_grid_matches_direct) {
    CommCtx const ctx  = grid_ctx();
    int const     rank = world.rank_signed();
    int const     size = world.size_signed();

    auto make_requests = [&] {
        default_init_vector<int> reqs;
        for (int i = 0; i < 3 * size; ++i) {
            reqs.push_back(rank * 1000 + i);
        }
        return reqs;
    };
    // Spread the requests over all ranks so every source contributes to every destination's block.
    auto get_target_rank = [&](int const& req) {
        return (req * 7 + req / 3) % size;
    };
    auto make_reply = [](int const& req) {
        return req + 500000;
    };

    auto reqs_direct                     = make_requests();
    auto [replies_direct, displs_direct] = kamsta::mpi::request_reply<int>(
        reqs_direct,
        get_target_rank,
        make_reply,
        num_threads,
        ctx.view(),
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::direct}
    );

    auto reqs_grid                   = make_requests();
    auto [replies_grid, displs_grid] = kamsta::mpi::request_reply<int>(
        reqs_grid,
        get_target_rank,
        make_reply,
        num_threads,
        ctx.view(),
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::grid}
    );

    EXPECT_EQ(as_vector(displs_direct), as_vector(displs_grid));
    EXPECT_EQ(as_vector(replies_direct), as_vector(replies_grid));
}

// Degenerate case: nobody sends anything.
TEST_F(AlltoallDispatchTest, grid_handles_empty_exchange) {
    CommCtx const            ctx = grid_ctx();
    default_init_vector<int> data;
    default_init_vector<int> counts(world.size(), 0);
    default_init_vector<int> displs(world.size(), 0);

    auto const grid = dispatch_alltoallv(
        AlltoallConfig{AlltoallAlgorithm::builtin, AlltoallMode::grid},
        ctx.view(),
        data,
        counts,
        displs
    );
    EXPECT_TRUE(grid.empty());
}
