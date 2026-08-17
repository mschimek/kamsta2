#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <kamping/collectives/allgather.hpp>
#include <mpi.h>

#include "kamsta/algorithms/edge_width.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/sorting/sorting.hpp"

using kamsta::AlltoallConfig;
using kamsta::default_init_vector;
using kamsta::GlobalEdgeId;
using kamsta::MemoryConsumptionLogLevel;
using kamsta::SMALL_VID_MAX;
using kamsta::SmallWEdgeId;
using kamsta::SrcDstWeightIdOrder;
using kamsta::VId;
using kamsta::Weight;
using kamsta::WEdgeId;
using kamsta::mpi::CommCtx;
using kamsta::mpi::GridCommMode;
using kamsta::mpi::GridSpec;

namespace {

constexpr std::size_t num_threads = 1;

/// Vertex ids, weights and edge ids that a `SmallWEdgeId` must represent exactly. The edge ids
/// straddle the 2^32 boundary of the lo/hi split.
struct EdgeFields {
    VId          src;
    VId          dst;
    Weight       weight;
    GlobalEdgeId id;
};

auto const& test_fields() {
    static std::vector<EdgeFields> const fields{
        {0, 0, 0, 0},
        {0, 1, 7, 1},
        {1, 0, 7, 0xFFFF'FFFFull},
        {1, 0, 7, 0x1'0000'0000ull},
        {2, 3, 4, 0x1'0000'0007ull},
        {SMALL_VID_MAX, 0, 1, 0x100'0000'3039ull},
        {0, SMALL_VID_MAX, kamsta::WEIGHT_MAX, kamsta::GLOBAL_EDGEID_MAX},
    };
    return fields;
}

auto make_small(EdgeFields const& f) -> SmallWEdgeId {
    return SmallWEdgeId{f.src, f.dst, f.weight, f.id};
}

auto make_wide(EdgeFields const& f) -> WEdgeId {
    return WEdgeId{f.src, f.dst, f.weight, f.id};
}

/// Rank-local edges with globally unique edge ids, so the sorted output can be checked for being a
/// permutation of the input.
auto generate_edges(std::size_t num_edges_per_rank, int rank) -> default_init_vector<SmallWEdgeId> {
    std::mt19937_64                              gen(static_cast<std::uint64_t>(rank) + 42u);
    std::uniform_int_distribution<std::uint32_t> vertex_dist(0, 50);
    std::uniform_int_distribution<std::uint32_t> weight_dist(0, 20);

    default_init_vector<SmallWEdgeId> edges(num_edges_per_rank);
    for (std::size_t i = 0; i < num_edges_per_rank; ++i) {
        GlobalEdgeId const id = static_cast<GlobalEdgeId>(rank) * num_edges_per_rank + i;
        edges[i]              = SmallWEdgeId{vertex_dist(gen), vertex_dist(gen), weight_dist(gen), id};
    }
    return edges;
}

void expect_sorted_permutation(default_init_vector<SmallWEdgeId> const& sorted, std::size_t num_edges_per_rank) {
    using namespace kamping;
    auto const comm = kamsta::mpi::MultithreadComm{};

    EXPECT_TRUE(kamsta::is_sorted(std::span<SmallWEdgeId const>{sorted}, comm, SrcDstWeightIdOrder<SmallWEdgeId>{}));

    std::vector<GlobalEdgeId> local_ids;
    local_ids.reserve(sorted.size());
    for (auto const& edge: sorted) {
        local_ids.push_back(edge.get_global_id());
    }
    auto const                gathered = comm.allgatherv(send_buf(local_ids));
    std::vector<GlobalEdgeId> all_ids(gathered.begin(), gathered.end());
    std::ranges::sort(all_ids);

    std::vector<GlobalEdgeId> expected_ids(num_edges_per_rank * comm.size());
    std::iota(expected_ids.begin(), expected_ids.end(), GlobalEdgeId{0});
    EXPECT_EQ(all_ids, expected_ids);
}

TEST(SmallWEdgeId, is_smaller_than_wedge_id) {
    EXPECT_EQ(sizeof(SmallWEdgeId), 20u);
    EXPECT_LT(sizeof(SmallWEdgeId), sizeof(WEdgeId));
}

TEST(SmallWEdgeId, fields_round_trip) {
    for (auto const& f: test_fields()) {
        auto const edge = make_small(f);
        EXPECT_EQ(edge.get_src(), f.src);
        EXPECT_EQ(edge.get_dst(), f.dst);
        EXPECT_EQ(edge.get_weight(), f.weight);
        EXPECT_EQ(edge.get_global_id(), f.id);
        EXPECT_EQ(edge.get_edge_id(), f.id);
    }
}

TEST(SmallWEdgeId, setters_round_trip) {
    SmallWEdgeId edge{};
    for (auto const& f: test_fields()) {
        edge.set_src(f.src);
        edge.set_dst(f.dst);
        edge.set_weight_and_edge_id(f.weight, f.id);
        EXPECT_EQ(edge.get_src(), f.src);
        EXPECT_EQ(edge.get_dst(), f.dst);
        EXPECT_EQ(edge.get_weight(), f.weight);
        EXPECT_EQ(edge.get_global_id(), f.id);
    }
}

TEST(SmallWEdgeId, constructing_from_wedge_keeps_endpoints) {
    kamsta::WEdge const wedge{17u, 4u, 9u};
    SmallWEdgeId const  edge{wedge, 0x1'0000'0000ull};
    EXPECT_EQ(edge.get_src(), wedge.get_src());
    EXPECT_EQ(edge.get_dst(), wedge.get_dst());
    EXPECT_EQ(edge.get_weight(), wedge.get_weight());
    EXPECT_EQ(edge.get_global_id(), 0x1'0000'0000ull);
}

TEST(SmallWEdgeId, ordering_agrees_with_wedge_id) {
    auto const& fields = test_fields();
    for (auto const& lhs: fields) {
        for (auto const& rhs: fields) {
            EXPECT_EQ(
                SrcDstWeightIdOrder<SmallWEdgeId>{}(make_small(lhs), make_small(rhs)),
                SrcDstWeightIdOrder<WEdgeId>{}(make_wide(lhs), make_wide(rhs))
            ) << "lhs: " << make_small(lhs) << " rhs: " << make_small(rhs);
            EXPECT_EQ(make_small(lhs) < make_small(rhs), make_wide(lhs) < make_wide(rhs));
            EXPECT_EQ(make_small(lhs) == make_small(rhs), make_wide(lhs) == make_wide(rhs));
        }
    }
}

TEST(PackedEdgeIds, endpoints_round_trip) {
    using kamsta::pack_endpoints;
    using kamsta::unpack_dst;
    using kamsta::unpack_src;

    std::vector<std::pair<VId, VId>> const endpoints{
        {0, 0},
        {0, 1},
        {1, 0},
        {SMALL_VID_MAX, 0},
        {0, SMALL_VID_MAX},
        {SMALL_VID_MAX, SMALL_VID_MAX},
        {0xDEAD'BEEFull, 0x0BAD'F00Dull},
    };
    for (auto const& [src, dst]: endpoints) {
        auto const id = pack_endpoints(src, dst);
        EXPECT_EQ(unpack_src(id), src);
        EXPECT_EQ(unpack_dst(id), dst);
        // the base cases mark "no mst edge" with the undefined id, so no packed id may collide
        EXPECT_TRUE(kamsta::is_defined<GlobalEdgeId>(id));
    }
}

TEST(PackedEdgeIds, survives_a_small_edge_record) {
    using kamsta::pack_endpoints;
    VId const          src = SMALL_VID_MAX;
    VId const          dst = 12345u;
    SmallWEdgeId const edge{7u, 9u, 3u, pack_endpoints(src, dst)};
    EXPECT_EQ(kamsta::unpack_src(edge.get_edge_id()), src);
    EXPECT_EQ(kamsta::unpack_dst(edge.get_edge_id()), dst);
}

TEST(PackedEdgeIds, encoding_falls_back_when_vertex_ids_are_wide) {
    using kamsta::EdgeIdEncoding;
    using kamsta::select_edge_id_encoding;

    EXPECT_EQ(
        select_edge_id_encoding(EdgeIdEncoding::packed_endpoints, /*uses_small_edge_type=*/true),
        EdgeIdEncoding::packed_endpoints
    );
    EXPECT_EQ(
        select_edge_id_encoding(EdgeIdEncoding::packed_endpoints, /*uses_small_edge_type=*/false),
        EdgeIdEncoding::positional
    );
    EXPECT_EQ(
        select_edge_id_encoding(EdgeIdEncoding::positional, /*uses_small_edge_type=*/true),
        EdgeIdEncoding::positional
    );
}

TEST(EdgeWidth, selection_rules) {
    using kamsta::EdgeWidth;
    using kamsta::use_small_edge_type;
    VId const fits      = SMALL_VID_MAX;
    VId const too_large = SMALL_VID_MAX + 1;

    EXPECT_TRUE(use_small_edge_type(EdgeWidth::adaptive, fits));
    EXPECT_FALSE(use_small_edge_type(EdgeWidth::adaptive, too_large));
    EXPECT_FALSE(use_small_edge_type(EdgeWidth::bits64, fits));
    EXPECT_FALSE(use_small_edge_type(EdgeWidth::bits64, too_large));
    EXPECT_TRUE(use_small_edge_type(EdgeWidth::bits32, fits));
    // bits32 on ids that do not fit aborts by design; not exercised here because gtest death tests
    // fork, which is not safe with MPI initialised.
}

TEST(EdgeWidth, global_max_vertex_id_spans_ranks_and_endpoints) {
    kamsta::mpi::MultithreadComm const comm;
    VId const                          rank = comm.rank();

    // the maximum sits in a destination, not a source, and on the last rank
    std::vector<kamsta::WEdge> const edges{
        kamsta::WEdge{rank, 1'000 + rank * 10, 1},
        kamsta::WEdge{7, 3, 2},
    };
    VId const expected = 1'000 + (comm.size() - 1) * 10;
    EXPECT_EQ(kamsta::global_max_vertex_id(std::span<kamsta::WEdge const>{edges}, comm), expected);
}

TEST(EdgeWidth, global_max_vertex_id_of_empty_input_is_zero) {
    kamsta::mpi::MultithreadComm const comm;
    std::vector<kamsta::WEdge> const   edges;
    EXPECT_EQ(kamsta::global_max_vertex_id(std::span<kamsta::WEdge const>{edges}, comm), 0u);
}

/// The 20-byte struct has to survive the MPI datatype construction in the sample sorts (kamping,
/// mlx packing and KaDiS `RQuick`), which so far only ever saw 8-byte-aligned edge types.
TEST(SmallWEdgeIdSorting, onelevel_sample_sort) {
    constexpr std::size_t num_edges_per_rank = 500;
    CommCtx const         ctx{MPI_COMM_WORLD, num_threads, std::nullopt};

    auto sorted = kamsta::sorting::sort_dispatch(
        generate_edges(num_edges_per_rank, ctx.view().comm().rank_signed()),
        ctx.view(),
        SrcDstWeightIdOrder<SmallWEdgeId>{},
        /*enable_multilevel_sorting=*/false,
        /*avg_message_size_threshold=*/0u,
        AlltoallConfig{},
        MemoryConsumptionLogLevel::none
    );

    expect_sorted_permutation(sorted, num_edges_per_rank);
}

TEST(SmallWEdgeIdSorting, twolevel_sample_sort) {
    constexpr std::size_t num_edges_per_rank = 500;
    CommCtx const         ctx{MPI_COMM_WORLD, num_threads, std::optional<GridSpec>{GridSpec{GridCommMode::balanced, 1}}
    };

    auto sorted = kamsta::sorting::sort_dispatch(
        generate_edges(num_edges_per_rank, ctx.view().comm().rank_signed()),
        ctx.view(),
        SrcDstWeightIdOrder<SmallWEdgeId>{},
        /*enable_multilevel_sorting=*/true,
        /*avg_message_size_threshold=*/std::numeric_limits<std::size_t>::max(),
        AlltoallConfig{},
        MemoryConsumptionLogLevel::none
    );

    expect_sorted_permutation(sorted, num_edges_per_rank);
}

/// One grid level per prime factor of the rank count, so that the sort runs as many levels as the
/// rank count allows: 8 ranks give a three-level grid, 4 and 6 a two-level one, 1 a single trivial one.
auto prime_factor_dims(std::size_t size) -> std::vector<std::size_t> {
    std::vector<std::size_t> dims;
    for (std::size_t factor = 2; factor * factor <= size; ++factor) {
        while (size % factor == 0) {
            dims.push_back(factor);
            size /= factor;
        }
    }
    if (size > 1 || dims.empty()) {
        dims.push_back(size);
    }
    return dims;
}

TEST(SmallWEdgeIdSorting, multilevel_sample_sort) {
    constexpr std::size_t num_edges_per_rank = 500;
    auto const            dims               = prime_factor_dims(kamsta::mpi::MultithreadComm{}.size());
    CommCtx const         ctx{
        MPI_COMM_WORLD,
        num_threads,
        std::optional<GridSpec>{GridSpec{GridCommMode::manual, 1, dims}}
    };

    auto sorted = kamsta::sorting::sort_dispatch(
        generate_edges(num_edges_per_rank, ctx.view().comm().rank_signed()),
        ctx.view(),
        SrcDstWeightIdOrder<SmallWEdgeId>{},
        /*enable_multilevel_sorting=*/true,
        /*avg_message_size_threshold=*/std::numeric_limits<std::size_t>::max(),
        AlltoallConfig{},
        MemoryConsumptionLogLevel::none
    );

    expect_sorted_permutation(sorted, num_edges_per_rank);
}

} // namespace
