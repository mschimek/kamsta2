#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <kamping/communicator.hpp>

#include "kamsta/utils/mpi/grid_communicators.hpp"
#include "kamsta/utils/mpi_utils.hpp"

using Comm = kamsta::mpi::MultithreadComm;

class GridCommunicatorTest : public ::testing::Test {
protected:
    Comm comm;
};

TEST_F(GridCommunicatorTest, explicit_size_full_node) {
    // every rank is its own "node"
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, comm.size());

    EXPECT_EQ(grid.ranks_per_compute_node(), comm.size());
    EXPECT_EQ(grid.intra_node_comm().size(), comm.size());
    EXPECT_EQ(grid.inter_node_comm().size(), 1U);
    EXPECT_EQ(grid.intra_node_rank(), comm.rank());
    EXPECT_EQ(grid.inter_node_rank(), 0U);
    EXPECT_TRUE(grid.is_complete());
}

TEST_F(GridCommunicatorTest, explicit_size_one) {
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, 1);

    EXPECT_EQ(grid.ranks_per_compute_node(), 1U);
    EXPECT_EQ(grid.intra_node_comm().size(), 1U);
    EXPECT_EQ(grid.inter_node_comm().size(), comm.size());
    EXPECT_EQ(grid.intra_node_rank(), 0U);
    EXPECT_EQ(grid.inter_node_rank(), comm.rank());
    EXPECT_TRUE(grid.is_complete());
}

TEST_F(GridCommunicatorTest, rank_conversion_round_trip) {
    auto const                                      rpn = std::max(std::size_t{1}, comm.size() / 2);
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, rpn);

    for (std::size_t rank = 0; rank < comm.size(); ++rank) {
        auto const intra = grid.intra_node_rank(rank);
        auto const inter = grid.inter_node_rank(rank);
        EXPECT_EQ(grid.global_rank(intra, inter), rank);
        EXPECT_EQ(grid.global_rank_signed(intra, inter), static_cast<int>(rank));
    }
}

TEST_F(GridCommunicatorTest, signed_rank_accessors) {
    auto const                                      rpn = std::max(std::size_t{1}, comm.size() / 2);
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, rpn);

    for (std::size_t rank = 0; rank < comm.size(); ++rank) {
        EXPECT_EQ(grid.inter_node_rank_signed(rank), static_cast<int>(grid.inter_node_rank(rank)));
        EXPECT_EQ(grid.intra_node_rank_signed(rank), static_cast<int>(grid.intra_node_rank(rank)));
    }
}

TEST_F(GridCommunicatorTest, communicator_sizes_consistent) {
    if (comm.size() < 2) {
        GTEST_SKIP() << "Need at least 2 ranks";
    }
    std::size_t const                               rpn = 2;
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, rpn);

    // intra-node comm size depends on whether this is the last (possibly incomplete) group
    bool const in_last_group = grid.in_last_intra_node_communicator(comm.rank());
    if (!in_last_group || grid.is_complete()) {
        EXPECT_EQ(grid.intra_node_comm().size(), rpn);
    } else {
        EXPECT_EQ(grid.intra_node_comm().size(), comm.size() % rpn);
    }

    // inter-node comm: ranks at an intra-position that exists in the last
    // incomplete group get ceil(p/rpn) peers, others get floor(p/rpn)
    std::size_t const num_full_groups     = comm.size() / rpn;
    std::size_t const remainder           = comm.size() % rpn;
    std::size_t const intra_pos           = grid.intra_node_rank(comm.rank());
    std::size_t const expected_inter_size = num_full_groups + (intra_pos < remainder ? 1 : 0);
    EXPECT_EQ(grid.inter_node_comm().size(), expected_inter_size);
}

TEST_F(GridCommunicatorTest, is_complete) {
    // rpn=1 always complete
    {
        kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, 1);
        EXPECT_TRUE(grid.is_complete());
    }
    // rpn=comm.size() always complete
    {
        kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, comm.size());
        EXPECT_TRUE(grid.is_complete());
    }
}

TEST_F(GridCommunicatorTest, in_last_intra_node_communicator) {
    std::size_t const                               rpn = std::max(std::size_t{1}, comm.size() / 2);
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, rpn);

    std::size_t const num_inter = (comm.size() + rpn - 1) / rpn;
    for (std::size_t rank = 0; rank < comm.size(); ++rank) {
        bool expected = (rank / rpn) + 1 == num_inter;
        EXPECT_EQ(grid.in_last_intra_node_communicator(rank), expected);
    }
}

TEST_F(GridCommunicatorTest, last_intra_node_comm_size) {
    if (comm.size() < 3) {
        GTEST_SKIP() << "Need at least 3 ranks for incomplete last group";
    }
    // pick rpn that doesn't divide comm.size() evenly
    std::size_t                                     rpn = 2;
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm, rpn);

    auto expected = comm.size() % rpn;
    EXPECT_EQ(grid.last_intra_node_comm_size(), expected);
}

TEST_F(GridCommunicatorTest, auto_detect_constructor) {
    kamsta::mpi::MemoryAwareGridCommmunicator<Comm> grid(comm);

    // all ranks running locally should be on the same node
    EXPECT_GE(grid.ranks_per_compute_node(), 1U);
    EXPECT_EQ(grid.intra_node_comm().size() * grid.inter_node_comm().size(), comm.size());

    // round-trip for own rank
    auto const intra = grid.intra_node_rank();
    auto const inter = grid.inter_node_rank();
    EXPECT_EQ(grid.global_rank(intra, inter), comm.rank());
}
