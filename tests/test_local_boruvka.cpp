#include <algorithm>
#include <iterator>
#include <numeric>
#include <random>
#include <tuple>

#include <gtest/gtest.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "kamsta/algorithms/local_mst_algorithms/filter_boruvka.hpp"
#include "kamsta/algorithms/local_mst_algorithms/local_boruvka.hpp"
#include "kamsta/algorithms/local_mst_algorithms/local_kruskal.hpp"
#include "kamsta/definitions.hpp"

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

using namespace kamsta;

/// @brief Contracts \param edges, which have to contain every undirected edge exactly once. Returns
/// the ids of the mst edges, i.e. indices into \param edges, whose endpoints it renames on the way.
default_init_vector<GlobalEdgeId> contract(std::vector<WEdge>& edges, VertexRange range) {
    return local_boruvka::boruvka<false>(std::span<WEdge>{edges}, range);
}

Weight total_weight(std::span<GlobalEdgeId const> mst_edge_ids, std::vector<WEdge> const& edges) {
    return std::accumulate(mst_edge_ids.begin(), mst_edge_ids.end(), Weight{0}, [&](Weight sum, GlobalEdgeId id) {
        EXPECT_LT(id, edges.size());
        return sum + edges[id].get_weight();
    });
}

/// @brief The components the mst edges span, as the representative of every vertex of \param range.
/// \param edges are the ones the contraction started from, not the renamed ones it left behind.
std::vector<VId>
components(std::span<GlobalEdgeId const> mst_edge_ids, std::vector<WEdge> const& edges, VertexRange range) {
    UnionFind union_find(range.size());
    for (auto const id: mst_edge_ids) {
        union_find.unite(range.to_local_index(edges[id].get_src()), range.to_local_index(edges[id].get_dst()));
    }
    std::vector<VId> representatives(range.size());
    for (std::size_t i = 0u; i < representatives.size(); ++i) {
        representatives[i] = range.to_global_index(static_cast<LocalVId>(union_find.find(i)));
    }
    return representatives;
}

VId representative(std::vector<VId> const& representatives, VertexRange range, VId v) {
    return representatives[range.to_local_index(v)];
}

TEST(LocalBoruvkaTest, cycle_drops_its_heaviest_edge) {
    VertexRange const  range{0u, 4u};
    std::vector<WEdge> edges{
        WEdge{0u, 1u, 1u},
        WEdge{1u, 2u, 2u},
        WEdge{2u, 3u, 3u},
        WEdge{3u, 0u, 4u}
    };
    auto const original_edges = edges;

    auto const mst_edge_ids = contract(edges, range);

    EXPECT_EQ(mst_edge_ids.size(), 3u);
    EXPECT_EQ(total_weight(mst_edge_ids, original_edges), 6u);
    // everything ends up in one component
    auto const representatives = components(mst_edge_ids, original_edges, range);
    for (VId v = range.begin(); v < range.end(); ++v) {
        EXPECT_EQ(representative(representatives, range, v), representative(representatives, range, range.begin()));
    }
}

TEST(LocalBoruvkaTest, components_are_contracted_separately) {
    VertexRange const  range{0u, 6u};
    std::vector<WEdge> edges{
        WEdge{0u, 1u, 1u},
        WEdge{1u, 2u, 7u},
        WEdge{3u, 4u, 2u},
        WEdge{4u, 5u, 3u},
        WEdge{3u, 5u, 9u}
    };
    auto const original_edges = edges;

    auto const mst_edge_ids = contract(edges, range);

    // both components are spanned, the heavy edge closing the second one is dropped
    EXPECT_EQ(mst_edge_ids.size(), 4u);
    EXPECT_EQ(total_weight(mst_edge_ids, original_edges), 13u);
    auto const representatives = components(mst_edge_ids, original_edges, range);
    EXPECT_EQ(representative(representatives, range, 0u), representative(representatives, range, 2u));
    EXPECT_EQ(representative(representatives, range, 3u), representative(representatives, range, 5u));
    EXPECT_NE(representative(representatives, range, 0u), representative(representatives, range, 3u));
}

TEST(LocalBoruvkaTest, isolated_vertices_stay_their_own_representative) {
    VertexRange const  range{0u, 3u};
    std::vector<WEdge> edges{WEdge{0u, 1u, 1u}};
    auto const         original_edges = edges;

    auto const mst_edge_ids = contract(edges, range);

    EXPECT_EQ(mst_edge_ids.size(), 1u);
    auto const representatives = components(mst_edge_ids, original_edges, range);
    EXPECT_EQ(representative(representatives, range, 0u), representative(representatives, range, 1u));
    EXPECT_EQ(representative(representatives, range, 2u), 2u);
}

TEST(LocalBoruvkaTest, edge_free_graph_is_a_no_op) {
    VertexRange const  range{5u, 8u};
    std::vector<WEdge> edges;

    auto const mst_edge_ids = contract(edges, range);

    EXPECT_EQ(mst_edge_ids.size(), 0u);
    auto const representatives = components(mst_edge_ids, edges, range);
    for (VId v = range.begin(); v < range.end(); ++v) {
        EXPECT_EQ(representative(representatives, range, v), v);
    }
}

/// The vertex ids of a rank are an arbitrary consecutive range, not one starting at zero.
TEST(LocalBoruvkaTest, shifted_vertex_range) {
    VertexRange const  range{100u, 104u};
    std::vector<WEdge> edges{
        WEdge{100u, 101u, 1u},
        WEdge{101u, 102u, 2u},
        WEdge{102u, 103u, 3u},
        WEdge{103u, 100u, 4u}
    };
    auto const original_edges = edges;

    auto const mst_edge_ids = contract(edges, range);

    EXPECT_EQ(mst_edge_ids.size(), 3u);
    EXPECT_EQ(total_weight(mst_edge_ids, original_edges), 6u);
    auto const representatives = components(mst_edge_ids, original_edges, range);
    VId const  root            = representative(representatives, range, 100u);
    EXPECT_TRUE(range.is_contained(root));
    for (VId v = range.begin(); v < range.end(); ++v) {
        EXPECT_EQ(representative(representatives, range, v), root);
    }
}

using EdgeTuple = std::tuple<VId, VId, Weight>;

EdgeTuple as_tuple(WEdge const& edge) {
    return {edge.get_src(), edge.get_dst(), edge.get_weight()};
}

template <typename Edges>
std::vector<EdgeTuple> as_tuples(Edges const& edges) {
    std::vector<EdgeTuple> tuples;
    std::transform(edges.begin(), edges.end(), std::back_inserter(tuples), as_tuple);
    return tuples;
}

TEST(LocalBoruvkaTest, mst_edges_are_returned_without_touching_the_input) {
    VertexRange const  range{0u, 4u};
    std::vector<WEdge> edges{
        WEdge{0u, 1u, 1u},
        WEdge{1u, 2u, 2u},
        WEdge{2u, 3u, 3u},
        WEdge{3u, 0u, 4u}
    };
    auto const original_edges = as_tuples(edges);

    auto const mst_edges = local_boruvka::boruvka(std::span<WEdge const>{edges}, range);

    // the contraction ran on a copy, so neither the endpoints nor the order of the input changed
    EXPECT_EQ(as_tuples(edges), original_edges);
    auto mst_tuples = as_tuples(mst_edges);
    std::sort(mst_tuples.begin(), mst_tuples.end());
    EXPECT_EQ(mst_tuples, (std::vector<EdgeTuple>{{0u, 1u, 1u}, {1u, 2u, 2u}, {2u, 3u, 3u}}));
}

/// @brief The graph of \ref cycle_drops_its_heaviest_edge, with every edge in both directions and a
/// self loop, as a distributed graph's local edges look.
std::vector<WEdge> symmetric_cycle() {
    return {
        WEdge{0u, 0u, 7u},
        WEdge{0u, 1u, 1u},
        WEdge{1u, 0u, 1u},
        WEdge{1u, 2u, 2u},
        WEdge{2u, 1u, 2u},
        WEdge{2u, 3u, 3u},
        WEdge{3u, 2u, 3u},
        WEdge{3u, 0u, 4u},
        WEdge{0u, 3u, 4u}
    };
}

TEST(LocalFilterBoruvkaTest, mst_edges_are_returned_without_touching_the_input) {
    VertexRange const  range{0u, 4u};
    std::vector<WEdge> edges{
        WEdge{0u, 1u, 1u},
        WEdge{1u, 2u, 2u},
        WEdge{2u, 3u, 3u},
        WEdge{3u, 0u, 4u}
    };
    auto const original_edges = as_tuples(edges);

    auto const mst_edges = local_boruvka::filter_boruvka(std::span<WEdge const>{edges}, range);

    EXPECT_EQ(as_tuples(edges), original_edges);
    auto mst_tuples = as_tuples(mst_edges);
    std::sort(mst_tuples.begin(), mst_tuples.end());
    EXPECT_EQ(mst_tuples, (std::vector<EdgeTuple>{{0u, 1u, 1u}, {1u, 2u, 2u}, {2u, 3u, 3u}}));
}

TEST(LocalFilterBoruvkaTest, thirty_two_bit_edges_find_the_same_mst) {
    // ids far above 2^32, so only the shift into [0, n) makes them fit into LocalWEdgeId
    VId const          first_vertex = VId{1} << 40u;
    VertexRange const  range{first_vertex, first_vertex + 4u};
    std::vector<WEdge> edges{
        WEdge{first_vertex + 0u, first_vertex + 1u, 1u},
        WEdge{first_vertex + 1u, first_vertex + 2u, 2u},
        WEdge{first_vertex + 2u, first_vertex + 3u, 3u},
        WEdge{first_vertex + 3u, first_vertex + 0u, 4u}
    };
    auto const original_edges = as_tuples(edges);

    auto const mst_edges = local_boruvka::filter_boruvka(
        std::span<WEdge const>{edges},
        range,
        3.0,
        0.25,
        false,
        EdgeWidth::bits32
    );

    EXPECT_EQ(as_tuples(edges), original_edges);
    auto mst_tuples = as_tuples(mst_edges);
    std::sort(mst_tuples.begin(), mst_tuples.end());
    EXPECT_EQ(
        mst_tuples,
        (std::vector<EdgeTuple>{
            {first_vertex + 0u, first_vertex + 1u, 1u},
            {first_vertex + 1u, first_vertex + 2u, 2u},
            {first_vertex + 2u, first_vertex + 3u, 3u}
        })
    );
}

TEST(LocalBoruvkaTest, reverse_edges_are_discarded_before_contracting) {
    VertexRange const range{0u, 4u};
    auto              edges = symmetric_cycle();

    auto const mst_edges = local_boruvka::boruvka(std::span<WEdge const>{edges}, range, true);

    ASSERT_EQ(mst_edges.size(), 3u);
    auto mst_tuples = as_tuples(mst_edges);
    std::sort(mst_tuples.begin(), mst_tuples.end());
    EXPECT_EQ(mst_tuples, (std::vector<EdgeTuple>{{0u, 1u, 1u}, {1u, 2u, 2u}, {2u, 3u, 3u}}));
}

TEST(LocalFilterBoruvkaTest, reverse_edges_are_discarded_before_contracting) {
    VertexRange const range{0u, 4u};
    auto              edges = symmetric_cycle();

    constexpr bool discard_reverse_edges = true;
    auto const     mst_edges =
        local_boruvka::filter_boruvka(std::span<WEdge const>{edges}, range, 3.0, 0.25, discard_reverse_edges);

    ASSERT_EQ(mst_edges.size(), 3u);
    auto mst_tuples = as_tuples(mst_edges);
    std::sort(mst_tuples.begin(), mst_tuples.end());
    EXPECT_EQ(mst_tuples, (std::vector<EdgeTuple>{{0u, 1u, 1u}, {1u, 2u, 2u}, {2u, 3u, 3u}}));
}

TEST(LocalKruskalTest, reverse_edges_are_discarded_before_scanning) {
    auto edges = symmetric_cycle();

    constexpr bool discard_reverse_edges = true;
    auto const     mst_edges             = local_kruskal(std::span<WEdge>{edges}, discard_reverse_edges);

    // kruskal commits the edges in increasing weight order, so the result needs no sorting
    EXPECT_EQ(as_tuples(mst_edges), (std::vector<EdgeTuple>{{0u, 1u, 1u}, {1u, 2u, 2u}, {2u, 3u, 3u}}));
}

TEST(LocalFilterKruskalTest, reverse_edges_are_discarded_before_scanning) {
    auto edges = symmetric_cycle();

    constexpr bool discard_reverse_edges = true;
    auto const     mst_edges = filter_kruskal(std::span<WEdge>{edges}, 3.0, 0.25, discard_reverse_edges);

    EXPECT_EQ(as_tuples(mst_edges), (std::vector<EdgeTuple>{{0u, 1u, 1u}, {1u, 2u, 2u}, {2u, 3u, 3u}}));
}

TEST(LocalBoruvkaTest, discarding_reverse_edges_compacts_the_id_based_input) {
    VertexRange const range{0u, 4u};
    auto              edges = symmetric_cycle();

    auto const mst_edge_ids = local_boruvka::boruvka<false>(std::span<WEdge>{edges}, range, true);

    // the ids index into the four surviving edges (0, 1), (1, 2), (2, 3), (0, 3), which the
    // contraction has renamed in place - only their weights still say which edge was taken
    ASSERT_EQ(mst_edge_ids.size(), 3u);
    std::vector<Weight> weights;
    for (auto const id: mst_edge_ids) {
        ASSERT_LT(id, 4u);
        weights.push_back(edges[id].get_weight());
    }
    std::sort(weights.begin(), weights.end());
    EXPECT_EQ(weights, (std::vector<Weight>{1u, 2u, 3u}));
}

/// @brief \param num_edges random edges over \param range, each undirected edge present once.
/// Parallel edges are possible and wanted, self loops are not generated.
std::vector<WEdge> random_graph(VertexRange range, std::size_t num_edges, std::uint32_t seed) {
    std::mt19937                                 gen(seed);
    std::uniform_int_distribution<VId>           vertex_distribution(0u, range.size() - 1u);
    std::uniform_int_distribution<std::uint32_t> weight_distribution(1u, 1'000'000u);
    std::vector<WEdge>                           edges;
    edges.reserve(num_edges);
    while (edges.size() < num_edges) {
        VId const u = vertex_distribution(gen);
        VId const v = vertex_distribution(gen);
        if (u == v) {
            continue;
        }
        edges.emplace_back(
            range.to_global_index(static_cast<LocalVId>(std::min(u, v))),
            range.to_global_index(static_cast<LocalVId>(std::max(u, v))),
            weight_distribution(gen)
        );
    }
    return edges;
}

/// @brief Kruskal on the same edges, shifted to a zero based range as its union-find requires.
std::pair<std::size_t, std::uint64_t> kruskal_reference(std::vector<WEdge> edges, VertexRange range) {
    for (auto& edge: edges) {
        edge.set_src(range.to_local_index(edge.get_src()));
        edge.set_dst(range.to_local_index(edge.get_dst()));
    }
    auto const mst = local_kruskal(std::span<WEdge>{edges});
    auto const weight =
        std::accumulate(mst.begin(), mst.end(), std::uint64_t{0}, [](std::uint64_t sum, WEdge const& edge) {
            return sum + edge.get_weight();
        });
    return {mst.size(), weight};
}

class LocalBoruvkaRandomGraphTest : public ::testing::TestWithParam<std::tuple<std::size_t, std::size_t, VId>> {};

TEST_P(LocalBoruvkaRandomGraphTest, matches_kruskal) {
    auto const [num_vertices, num_edges, first_vertex] = GetParam();
    VertexRange const range{first_vertex, first_vertex + num_vertices};
    auto              edges          = random_graph(range, num_edges, 42u);
    auto const        original_edges = edges;

    auto const mst_edge_ids = contract(edges, range);

    auto const [expected_size, expected_weight] = kruskal_reference(original_edges, range);
    EXPECT_EQ(mst_edge_ids.size(), expected_size);
    std::uint64_t weight = 0u;
    for (auto const id: mst_edge_ids) {
        ASSERT_LT(id, original_edges.size());
        weight += original_edges[id].get_weight();
    }
    EXPECT_EQ(weight, expected_weight);

    // together with the edge count above this pins down the components: the mst edges span every
    // component of the input and are too few to connect two of them
    auto const representatives = components(mst_edge_ids, original_edges, range);
    for (auto const& edge: original_edges) {
        auto const rep_src = representative(representatives, range, edge.get_src());
        auto const rep_dst = representative(representatives, range, edge.get_dst());
        ASSERT_EQ(rep_src, rep_dst) << "edge " << edge << " is not spanned";
    }

    auto const weight_of = [](auto const& mst) {
        return std::accumulate(mst.begin(), mst.end(), std::uint64_t{0}, [](std::uint64_t sum, WEdge const& edge) {
            return sum + edge.get_weight();
        });
    };

    // the overload returning the edges themselves finds the same mst
    auto const mst_edges = local_boruvka::boruvka(std::span<WEdge const>{original_edges}, range);
    EXPECT_EQ(mst_edges.size(), expected_size);
    EXPECT_EQ(weight_of(mst_edges), expected_weight);

    // and so does the filtering variant, which partitions whenever the graph is dense enough
    auto const filter_mst_edges = local_boruvka::filter_boruvka(std::span<WEdge const>{original_edges}, range);
    EXPECT_EQ(filter_mst_edges.size(), expected_size);
    EXPECT_EQ(weight_of(filter_mst_edges), expected_weight);

    // the 16-byte record the contraction may run on instead has to find the same mst edge for edge
    auto const small_mst_edges = local_boruvka::filter_boruvka(
        std::span<WEdge const>{original_edges},
        range,
        3.0,
        0.25,
        false,
        EdgeWidth::bits32
    );
    auto small_tuples = as_tuples(small_mst_edges);
    auto filter_tuples = as_tuples(filter_mst_edges);
    std::sort(small_tuples.begin(), small_tuples.end());
    std::sort(filter_tuples.begin(), filter_tuples.end());
    EXPECT_EQ(small_tuples, filter_tuples);

    // filter-Kruskal scans the light edges before the heavy ones, i.e. in the very order plain
    // Kruskal sorts them into, so the two agree edge for edge and not just on the total weight
    auto shifted_edges = original_edges;
    for (auto& edge: shifted_edges) {
        edge.set_src(range.to_local_index(edge.get_src()));
        edge.set_dst(range.to_local_index(edge.get_dst()));
    }
    auto       kruskal_input      = shifted_edges;
    auto const kruskal_mst        = local_kruskal(std::span<WEdge>{kruskal_input});
    auto const filter_kruskal_mst = filter_kruskal(std::span<WEdge>{shifted_edges});
    EXPECT_EQ(as_tuples(filter_kruskal_mst), as_tuples(kruskal_mst));
}

INSTANTIATE_TEST_SUITE_P(
    LocalBoruvka,
    LocalBoruvkaRandomGraphTest,
    ::testing::Values(
        // connected with high probability
        std::tuple<std::size_t, std::size_t, VId>{50'000u, 500'000u, 0u},
        // sparse enough to fall apart into many components
        std::tuple<std::size_t, std::size_t, VId>{100'000u, 30'000u, 0u},
        // denser, so the contraction runs several rounds on a shrinking edge set
        std::tuple<std::size_t, std::size_t, VId>{20'000u, 1'000'000u, 0u},
        // ids not starting at zero, as on a rank holding a middle part of the graph
        std::tuple<std::size_t, std::size_t, VId>{50'000u, 500'000u, 1'000'000u}
    )
);

} // namespace
