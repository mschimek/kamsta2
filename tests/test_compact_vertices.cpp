#include <gtest/gtest.h>
#include <kamping/communicator.hpp>

#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/parameters.hpp"

namespace {

/// A context over the world communicator without a process grid, which the tests below do not need
/// and which would constrain the rank counts they can run at.
kamsta::AlgoParameters gridless_parameters() {
    kamsta::AlgoParameters params;
    params.enable_multilevel_sorting = false;
    params.alltoall_config.mode      = kamsta::AlltoallMode::direct;
    return params;
}

/// Every rank names three vertices, the smallest of which it shares with the preceding rank. The
/// shared ones have to end up with a single id, so the ranks advance by two.
TEST(CompactNameRangeTest, shared_boundary_vertex_is_named_once) {
    using namespace kamsta;
    auto const                   params = gridless_parameters();
    kamsta::mpi::MultithreadComm comm;
    auto const                   comm_ctx = make_comm_ctx(params, comm.mpi_communicator());
    auto const                   ctx      = comm_ctx.view();

    bool const owns_min_vertex = ctx.comm().rank() == 0u;
    auto const name_range = CompactVertices::compute_compact_name_range(3u, owns_min_vertex, ctx);

    EXPECT_EQ(name_range.first_local_id, 2u * ctx.comm().rank());
    // the shared vertex is named by the preceding rank, so only two of the three are owned here
    EXPECT_EQ(name_range.first_owned_id, owns_min_vertex ? 0u : 2u * ctx.comm().rank() + 1u);
}

/// Without a shared vertex the ranks own everything they name, so the ids of a rank start right
/// behind those of its predecessor.
TEST(CompactNameRangeTest, disjoint_vertices_are_numbered_consecutively) {
    using namespace kamsta;
    auto const                   params = gridless_parameters();
    kamsta::mpi::MultithreadComm comm;
    auto const                   comm_ctx = make_comm_ctx(params, comm.mpi_communicator());
    auto const                   ctx      = comm_ctx.view();

    constexpr bool owns_min_vertex = true;
    auto const     name_range = CompactVertices::compute_compact_name_range(3u, owns_min_vertex, ctx);

    EXPECT_EQ(name_range.first_local_id, 3u * ctx.comm().rank());
    EXPECT_EQ(name_range.first_owned_id, name_range.first_local_id);
}

/// A rank without vertices must not shift the numbering, in particular it must not decrement it.
TEST(CompactNameRangeTest, empty_ranks_do_not_shift_the_numbering) {
    using namespace kamsta;
    auto const                   params = gridless_parameters();
    kamsta::mpi::MultithreadComm comm;
    auto const                   comm_ctx = make_comm_ctx(params, comm.mpi_communicator());
    auto const                   ctx      = comm_ctx.view();

    bool const        is_even_rank    = ctx.comm().rank() % 2u == 0u;
    std::size_t const num_vertices    = is_even_rank ? 3u : 0u;
    bool const        owns_min_vertex = is_even_rank;
    auto const name_range = CompactVertices::compute_compact_name_range(num_vertices, owns_min_vertex, ctx);

    if (is_even_rank) {
        // the even ranks are the only ones contributing, each with three vertices it owns entirely
        EXPECT_EQ(name_range.first_local_id, 3u * (ctx.comm().rank() / 2u));
        EXPECT_EQ(name_range.first_owned_id, name_range.first_local_id);
    } else {
        EXPECT_EQ(name_range.first_local_id, VID_UNDEFINED);
        EXPECT_EQ(name_range.first_owned_id, VID_UNDEFINED);
    }
}

/// A rank whose only vertex is the one it shares with its predecessor owns nothing, so it must not
/// advance the numbering - but it still has to name that vertex, with the id its predecessor gave
/// it. Here the even ranks hold three vertices each and every odd rank holds nothing but the vertex
/// it shares with the even rank before it.
TEST(CompactNameRangeTest, ranks_holding_only_their_shared_vertex_own_nothing) {
    using namespace kamsta;
    auto const                   params = gridless_parameters();
    kamsta::mpi::MultithreadComm comm;
    auto const                   comm_ctx = make_comm_ctx(params, comm.mpi_communicator());
    auto const                   ctx      = comm_ctx.view();

    auto const        rank            = ctx.comm().rank();
    bool const        is_even_rank    = rank % 2u == 0u;
    std::size_t const num_vertices    = is_even_rank ? 3u : 1u;
    bool const        owns_min_vertex = is_even_rank;
    auto const name_range = CompactVertices::compute_compact_name_range(num_vertices, owns_min_vertex, ctx);

    // only the even ranks contribute, three ids each
    if (is_even_rank) {
        EXPECT_EQ(name_range.first_owned_id, 3u * (rank / 2u));
        EXPECT_EQ(name_range.first_local_id, name_range.first_owned_id);
    } else {
        EXPECT_EQ(name_range.first_owned_id, 3u * ((rank + 1u) / 2u));
        // the shared vertex is the last one of the preceding rank
        EXPECT_EQ(name_range.first_local_id, name_range.first_owned_id - 1u);
    }
}

} // namespace
