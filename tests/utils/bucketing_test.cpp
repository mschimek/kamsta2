#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mpi.h>

#include "kamsta/utils/mpi/bucketing.hpp"

namespace {

using kamsta::utils::BucketedBuffer;
using kamsta::utils::bucket_for_alltoallv;
using kamsta::utils::destination_t;
using kamsta::utils::parallel_chunked_policy;
using kamsta::utils::parallel_policy;
using kamsta::utils::seq;
using kamsta::utils::sequenced_policy;

/// Minimal communicator stand-in that only exposes \c size().
struct FakeComm {
    std::size_t sz;
    [[nodiscard]] std::size_t size() const noexcept { return sz; }
};

/// Sequential for_each_task that just invokes the body for every task id.
/// Used as the parallel-for hook in backend tests so we can isolate the
/// bucketing logic from any real threading.
constexpr auto serial_for_each_task = [](std::size_t num_tasks, auto body) {
    for (std::size_t t = 0; t < num_tasks; ++t) {
        body(t);
    }
};

} // namespace

// -----------------------------------------------------------------------
// destination_t
// -----------------------------------------------------------------------

TEST(DestinationT, LayoutMatchesInt) {
    EXPECT_EQ(sizeof(destination_t), sizeof(int));
    EXPECT_EQ(alignof(destination_t), alignof(int));
    EXPECT_TRUE(std::is_trivially_copyable_v<destination_t>);
}

TEST(DestinationT, DefaultConstructedIsSkip) {
    destination_t const d{};
    EXPECT_TRUE(d.is_skip());
}

TEST(DestinationT, SkipFactory) {
    auto const d = destination_t::skip();
    EXPECT_TRUE(d.is_skip());
}

TEST(DestinationT, ToFactoryReturnsRank) {
    auto const d = destination_t::to(3);
    EXPECT_FALSE(d.is_skip());
    EXPECT_EQ(d.rank(), 3);
}

TEST(DestinationT, RoundTripZero) {
    auto const d = destination_t::to(0);
    EXPECT_FALSE(d.is_skip());
    EXPECT_EQ(d.rank(), 0);
}

TEST(DestinationT, Equality) {
    EXPECT_EQ(destination_t::skip(), destination_t::skip());
    EXPECT_EQ(destination_t::to(5), destination_t::to(5));
    EXPECT_NE(destination_t::to(5), destination_t::to(6));
    EXPECT_NE(destination_t::skip(), destination_t::to(0));
}

// -----------------------------------------------------------------------
// BucketedBuffer
// -----------------------------------------------------------------------

TEST(BucketedBuffer, DefaultConstructsEmpty) {
    BucketedBuffer<int> buf;
    EXPECT_EQ(buf.data.size(), 0u);
    EXPECT_EQ(buf.counts.size(), 0u);
    EXPECT_EQ(buf.displs.size(), 0u);
    EXPECT_EQ(buf.mpi_count(), 0);
    EXPECT_EQ(buf.mpi_ptr(), buf.data.data());
    EXPECT_EQ(buf.mpi_counts(), buf.counts.data());
    EXPECT_EQ(buf.mpi_displs(), buf.displs.data());
}

TEST(BucketedBuffer, AccessorsMatchMembers) {
    BucketedBuffer<int> buf;
    buf.data = {10, 20, 30};
    buf.counts = {1, 2};
    buf.displs = {0, 1};
    EXPECT_EQ(buf.mpi_count(), 3);
    EXPECT_EQ(buf.mpi_ptr(), buf.data.data());
    EXPECT_EQ(buf.mpi_counts(), buf.counts.data());
    EXPECT_EQ(buf.mpi_displs(), buf.displs.data());
    EXPECT_EQ(buf.mpi_ptr()[0], 10);
    EXPECT_EQ(buf.mpi_ptr()[2], 30);
}

TEST(BucketedBuffer, MpiTypeMatchesInt) {
    BucketedBuffer<int> buf;
    EXPECT_EQ(buf.mpi_type(), MPI_INT);
}

// -----------------------------------------------------------------------
// Sequential backend
// -----------------------------------------------------------------------

namespace {

template <class Policy>
BucketedBuffer<int>
bucket_ints_idx(Policy&& policy, std::vector<int> const& values,
                std::vector<destination_t> const& dests, FakeComm const& comm) {
    return bucket_for_alltoallv(
        std::forward<Policy>(policy), values.size(),
        [&](std::size_t i) { return values[i]; },
        [&](std::size_t i) { return dests[i]; }, comm);
}

/// Hand-rolled reference implementation used by the differential tests.
BucketedBuffer<int>
bucket_reference(std::vector<int> const& values,
                 std::vector<destination_t> const& dests,
                 std::size_t nranks) {
    BucketedBuffer<int> out;
    out.counts.assign(nranks, 0);
    for (auto d : dests) {
        if (!d.is_skip()) {
            ++out.counts[static_cast<std::size_t>(d.rank())];
        }
    }
    out.displs.assign(nranks, 0);
    std::exclusive_scan(out.counts.begin(), out.counts.end(),
                        out.displs.begin(), 0);
    std::size_t const total = nranks == 0
                                  ? 0
                                  : static_cast<std::size_t>(out.displs.back()
                                                              + out.counts.back());
    out.data.assign(total, 0);
    std::vector<int> cursor = out.displs;
    for (std::size_t i = 0; i < values.size(); ++i) {
        auto const d = dests[i];
        if (d.is_skip()) {
            continue;
        }
        auto const r = static_cast<std::size_t>(d.rank());
        out.data[static_cast<std::size_t>(cursor[r])] = values[i];
        ++cursor[r];
    }
    return out;
}

void expect_equal(BucketedBuffer<int> const& a, BucketedBuffer<int> const& b) {
    EXPECT_EQ(a.counts, b.counts);
    EXPECT_EQ(a.displs, b.displs);
    EXPECT_EQ(a.data, b.data);
}

} // namespace

TEST(BucketingSeq, EmptyInput) {
    FakeComm const comm{4};
    auto const buf =
        bucket_ints_idx(seq, std::vector<int>{}, std::vector<destination_t>{}, comm);
    EXPECT_EQ(buf.data.size(), 0u);
    EXPECT_EQ(buf.counts, std::vector<int>({0, 0, 0, 0}));
    EXPECT_EQ(buf.displs, std::vector<int>({0, 0, 0, 0}));
}

TEST(BucketingSeq, AllSkip) {
    FakeComm const comm{3};
    std::vector<int> const values = {1, 2, 3, 4};
    std::vector<destination_t> const dests(values.size(), destination_t::skip());
    auto const buf = bucket_ints_idx(seq, values, dests, comm);
    EXPECT_EQ(buf.data.size(), 0u);
    EXPECT_EQ(buf.counts, std::vector<int>({0, 0, 0}));
    EXPECT_EQ(buf.displs, std::vector<int>({0, 0, 0}));
}

TEST(BucketingSeq, UniformToRankZero) {
    FakeComm const comm{3};
    std::vector<int> const values = {10, 20, 30};
    std::vector<destination_t> const dests(values.size(), destination_t::to(0));
    auto const buf = bucket_ints_idx(seq, values, dests, comm);
    EXPECT_EQ(buf.counts, std::vector<int>({3, 0, 0}));
    EXPECT_EQ(buf.displs, std::vector<int>({0, 3, 3}));
    EXPECT_EQ(buf.data, values);
}

TEST(BucketingSeq, NoSkipMixed) {
    FakeComm const comm{3};
    std::vector<int> const values = {1, 2, 3, 4, 5};
    std::vector<destination_t> const dests = {
        destination_t::to(0), destination_t::to(2), destination_t::to(0),
        destination_t::to(1), destination_t::to(2),
    };
    auto const buf = bucket_ints_idx(seq, values, dests, comm);
    EXPECT_EQ(buf.counts, std::vector<int>({2, 1, 2}));
    EXPECT_EQ(buf.displs, std::vector<int>({0, 2, 3}));
    // bucket 0: [1, 3], bucket 1: [4], bucket 2: [2, 5]
    EXPECT_EQ(buf.data, std::vector<int>({1, 3, 4, 2, 5}));
}

TEST(BucketingSeq, RandomVsReference) {
    FakeComm const comm{5};
    std::mt19937 rng{0xC0FFEE};
    std::uniform_int_distribution<int> rank_dist{-1, 4};  // -1 → skip
    std::size_t const n = 500;
    std::vector<int> values(n);
    std::vector<destination_t> dests(n);
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = static_cast<int>(i);
        int const r = rank_dist(rng);
        dests[i] = (r < 0) ? destination_t::skip() : destination_t::to(r);
    }
    auto const buf = bucket_ints_idx(seq, values, dests, comm);
    auto const ref = bucket_reference(values, dests, comm.size());
    expect_equal(buf, ref);
}

// Order preservation: elements targeting the same rank must appear in input
// order in the output bucket.
TEST(BucketingSeq, PreservesInputOrderPerBucket) {
    FakeComm const comm{2};
    std::vector<int> const values = {1, 2, 3, 4, 5, 6};
    std::vector<destination_t> const dests = {
        destination_t::to(1), destination_t::to(0), destination_t::to(1),
        destination_t::to(0), destination_t::to(1), destination_t::to(0),
    };
    auto const buf = bucket_ints_idx(seq, values, dests, comm);
    EXPECT_EQ(buf.counts, std::vector<int>({3, 3}));
    EXPECT_EQ(buf.displs, std::vector<int>({0, 3}));
    // bucket 0 keeps {2, 4, 6}, bucket 1 keeps {1, 3, 5}
    EXPECT_EQ(buf.data, std::vector<int>({2, 4, 6, 1, 3, 5}));
}

// -----------------------------------------------------------------------
// Chunked parallel backend (differential vs sequential reference)
// -----------------------------------------------------------------------

TEST(BucketingChunked, MatchesSequentialRandom) {
    FakeComm const comm{6};
    std::mt19937 rng{0xBADF00D};
    std::uniform_int_distribution<int> rank_dist{-1, 5};
    std::size_t const n = 777;
    std::vector<int> values(n);
    std::vector<destination_t> dests(n);
    for (std::size_t i = 0; i < n; ++i) {
        values[i] = static_cast<int>(i * 17 + 5);
        int const r = rank_dist(rng);
        dests[i] = (r < 0) ? destination_t::skip() : destination_t::to(r);
    }
    auto const ref = bucket_reference(values, dests, comm.size());
    for (std::size_t num_tasks : {std::size_t{1}, std::size_t{2},
                                  std::size_t{8}, std::size_t{n + 10}}) {
        auto policy = parallel_chunked_policy{num_tasks, serial_for_each_task};
        auto const buf = bucket_ints_idx(policy, values, dests, comm);
        expect_equal(buf, ref);
    }
}

TEST(BucketingChunked, EmptyInputAnyTaskCount) {
    FakeComm const comm{3};
    auto policy = parallel_chunked_policy{std::size_t{7}, serial_for_each_task};
    auto const buf = bucket_ints_idx(policy, std::vector<int>{},
                                     std::vector<destination_t>{}, comm);
    EXPECT_EQ(buf.data.size(), 0u);
    EXPECT_EQ(buf.counts, std::vector<int>({0, 0, 0}));
    EXPECT_EQ(buf.displs, std::vector<int>({0, 0, 0}));
}

TEST(BucketingChunked, PreservesInputOrderPerBucket) {
    FakeComm const comm{2};
    std::vector<int> const values = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<destination_t> const dests = {
        destination_t::to(1), destination_t::to(0), destination_t::to(1),
        destination_t::to(0), destination_t::to(1), destination_t::to(0),
        destination_t::skip(), destination_t::to(1),
    };
    auto const ref = bucket_reference(values, dests, comm.size());
    for (std::size_t num_tasks : {std::size_t{1}, std::size_t{3}, std::size_t{8}}) {
        auto policy = parallel_chunked_policy{num_tasks, serial_for_each_task};
        auto const buf = bucket_ints_idx(policy, values, dests, comm);
        expect_equal(buf, ref);
    }
}

TEST(BucketingChunked, ParallelPolicyShorthand) {
    FakeComm const comm{3};
    std::vector<int> const values = {10, 20, 30, 40, 50};
    std::vector<destination_t> const dests = {
        destination_t::to(2), destination_t::to(0), destination_t::to(1),
        destination_t::to(2), destination_t::to(0),
    };
    auto const ref = bucket_reference(values, dests, comm.size());
    auto policy = parallel_policy{std::size_t{4}, serial_for_each_task};
    auto const buf = bucket_ints_idx(policy, values, dests, comm);
    expect_equal(buf, ref);
}

// -----------------------------------------------------------------------
// Range-based overload
// -----------------------------------------------------------------------

TEST(BucketingRangeOverload, DelegatesToCallbackForm) {
    FakeComm const comm{3};
    std::vector<int> const values = {7, 8, 9, 10, 11};
    std::vector<destination_t> const dests = {
        destination_t::to(1), destination_t::skip(), destination_t::to(0),
        destination_t::to(2), destination_t::to(0),
    };
    auto const ref = bucket_reference(values, dests, comm.size());

    auto const seq_result = bucket_for_alltoallv(seq, values, dests, comm);
    expect_equal(seq_result, ref);

    auto policy = parallel_chunked_policy{std::size_t{3}, serial_for_each_task};
    auto const par_result = bucket_for_alltoallv(policy, values, dests, comm);
    expect_equal(par_result, ref);
}

// -----------------------------------------------------------------------
// MPI integration — full Alltoallv round-trip
// -----------------------------------------------------------------------

namespace {

struct MpiComm {
    MPI_Comm raw;
    [[nodiscard]] std::size_t size() const noexcept {
        int s = 0;
        MPI_Comm_size(raw, &s);
        return static_cast<std::size_t>(s);
    }
    [[nodiscard]] int rank() const noexcept {
        int r = 0;
        MPI_Comm_rank(raw, &r);
        return r;
    }
};

} // namespace

class BucketingMPITest : public ::testing::Test {
protected:
    MpiComm comm{MPI_COMM_WORLD};
};

// Each rank sends two integers to every destination: (my_rank * 1000 + dst)
// twice.  After alltoallv, rank d should receive exactly (size * 2) ints
// whose values cover {r * 1000 + d} for r in [0, size), each value twice.
TEST_F(BucketingMPITest, CallbackAlltoallvRoundTrip) {
    std::size_t const size = comm.size();
    int const rank = comm.rank();

    std::size_t const n = size * 2;  // two elements per destination
    auto dest_fn = [size](std::size_t i) {
        return destination_t::to(static_cast<int>(i / 2 % size));
    };
    auto gen_fn = [rank, size](std::size_t i) -> int {
        int const dst = static_cast<int>(i / 2 % size);
        return rank * 1000 + dst;
    };

    auto send_buf = bucket_for_alltoallv(seq, n, gen_fn, dest_fn, comm);

    // Exchange counts via alltoall to size the receive buffer.
    std::vector<int> recv_counts(size, 0);
    MPI_Alltoall(send_buf.counts.data(), 1, MPI_INT, recv_counts.data(), 1,
                 MPI_INT, comm.raw);
    std::vector<int> recv_displs(size, 0);
    std::exclusive_scan(recv_counts.begin(), recv_counts.end(),
                        recv_displs.begin(), 0);
    std::size_t const recv_total = static_cast<std::size_t>(
        recv_displs.back() + recv_counts.back());
    std::vector<int> recv(recv_total, 0);

    MPI_Alltoallv(send_buf.mpi_ptr(), send_buf.mpi_counts(),
                  send_buf.mpi_displs(), send_buf.mpi_type(), recv.data(),
                  recv_counts.data(), recv_displs.data(), MPI_INT, comm.raw);

    ASSERT_EQ(recv.size(), size * 2);

    // From each source r we must have received exactly two copies of
    // r * 1000 + rank.
    std::vector<int> expected;
    expected.reserve(size * 2);
    for (std::size_t r = 0; r < size; ++r) {
        expected.push_back(static_cast<int>(r) * 1000 + rank);
        expected.push_back(static_cast<int>(r) * 1000 + rank);
    }
    std::sort(recv.begin(), recv.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(recv, expected);
}

TEST_F(BucketingMPITest, RangeAlltoallvRoundTrip) {
    std::size_t const size = comm.size();
    int const rank = comm.rank();

    // Build inputs explicitly: for each dst in [0, size), emit the pair
    // (rank * 1000 + dst, rank * 1000 + dst) tagged with destination dst.
    std::vector<int> values;
    std::vector<destination_t> dests;
    values.reserve(size * 2);
    dests.reserve(size * 2);
    for (std::size_t d = 0; d < size; ++d) {
        int const v = rank * 1000 + static_cast<int>(d);
        values.push_back(v);
        values.push_back(v);
        dests.push_back(destination_t::to(static_cast<int>(d)));
        dests.push_back(destination_t::to(static_cast<int>(d)));
    }

    auto policy = parallel_chunked_policy{std::size_t{3}, serial_for_each_task};
    auto send_buf = bucket_for_alltoallv(policy, values, dests, comm);

    std::vector<int> recv_counts(size, 0);
    MPI_Alltoall(send_buf.counts.data(), 1, MPI_INT, recv_counts.data(), 1,
                 MPI_INT, comm.raw);
    std::vector<int> recv_displs(size, 0);
    std::exclusive_scan(recv_counts.begin(), recv_counts.end(),
                        recv_displs.begin(), 0);
    std::size_t const recv_total = static_cast<std::size_t>(
        recv_displs.back() + recv_counts.back());
    std::vector<int> recv(recv_total, 0);

    MPI_Alltoallv(send_buf.mpi_ptr(), send_buf.mpi_counts(),
                  send_buf.mpi_displs(), send_buf.mpi_type(), recv.data(),
                  recv_counts.data(), recv_displs.data(), MPI_INT, comm.raw);

    ASSERT_EQ(recv.size(), size * 2);
    std::vector<int> expected;
    expected.reserve(size * 2);
    for (std::size_t r = 0; r < size; ++r) {
        expected.push_back(static_cast<int>(r) * 1000 + rank);
        expected.push_back(static_cast<int>(r) * 1000 + rank);
    }
    std::sort(recv.begin(), recv.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(recv, expected);
}
