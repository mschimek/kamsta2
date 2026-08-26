#include <gtest/gtest.h>
#include <kamping/communicator.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "kamsta/algorithms/augmented_edges.hpp"
#include "kamsta/algorithms/local_preprocessing/local_preprocessing.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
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

/// A context over the world communicator without a process grid, which the tests below do not need
/// and which would constrain the rank counts they can run at.
kamsta::AlgoParameters gridless_parameters() {
    kamsta::AlgoParameters params;
    params.enable_multilevel_sorting = false;
    params.alltoall_config.mode      = kamsta::AlltoallMode::direct;
    params.local_reduction.level     = kamsta::LocalReductionLevel::local_contraction;
    return params;
}

/// @brief A path 0 - 1 - ... - (2p - 1) whose edges are cut such that every rank shares its
/// smallest and its largest vertex with a neighbour - except for the two ends of the path.
///
/// Rank r holds the edges of the vertices 2r and 2r + 1, but the edge (2r + 1, 2r + 2) is moved to
/// rank r + 1, which splits the vertex 2r + 1 between the two.
std::vector<kamsta::WEdge> path_with_split_boundary_vertices(kamsta::PEID rank) {
    std::vector<kamsta::WEdge> edges;
    kamsta::VId const          v_first = 2u * static_cast<kamsta::VId>(rank);
    if (rank > 0) {
        edges.emplace_back(v_first - 1u, v_first, 1u); // moved here from the preceding rank
    }
    edges.emplace_back(v_first, v_first + 1u, 1u);
    edges.emplace_back(v_first + 1u, v_first, 1u);
    if (v_first > 0u) {
        edges.emplace_back(v_first, v_first - 1u, 1u);
    }
    std::sort(edges.begin(), edges.end(), kamsta::SrcDstOrder<kamsta::WEdge>{});
    return edges;
}

TEST(OwnedVerticesTest, split_boundary_vertices_are_excluded) {
    using namespace kamsta;
    kamping::Communicator<> const comm;
    auto const                    edges = path_with_split_boundary_vertices(comm.rank_signed());
    VertexRange const             range{std::span<WEdge const>{edges}};
    auto const                    locator = make_vertex_locator(std::span<WEdge const>{edges});

    auto const owned = owned_vertices(range, locator);

    VId const v_first = 2u * comm.rank();
    // rank 0 starts at its own smallest vertex, every other one a vertex behind the shared 2r - 1
    EXPECT_EQ(owned.begin(), v_first);
    // the largest vertex is shared with the succeeding rank, except on the last one
    EXPECT_EQ(owned.end(), comm.rank() + 1u == comm.size() ? v_first + 2u : v_first + 1u);
}

/// @brief Three vertices per rank, connected by a path of light edges, plus a heavy edge to the
/// next rank. No vertex is split, so the local contraction can take both light edges - it used to
/// see only the middle vertex as contractible and take none of them.
std::vector<kamsta::WEdge> triangle_chain(kamsta::PEID rank, kamsta::PEID size) {
    std::vector<kamsta::WEdge> edges;
    kamsta::VId const          v_first = 3u * static_cast<kamsta::VId>(rank);
    if (rank > 0) {
        edges.emplace_back(v_first, v_first - 1u, 10u);
    }
    edges.emplace_back(v_first, v_first + 1u, 1u);
    edges.emplace_back(v_first + 1u, v_first, 1u);
    edges.emplace_back(v_first + 1u, v_first + 2u, 1u);
    edges.emplace_back(v_first + 2u, v_first + 1u, 1u);
    if (rank + 1 < size) {
        edges.emplace_back(v_first + 2u, v_first + 3u, 10u);
    }
    std::sort(edges.begin(), edges.end(), kamsta::SrcDstOrder<kamsta::WEdge>{});
    return edges;
}

TEST(LocalVertexContractionTest, unsplit_boundary_vertices_are_contracted) {
    using namespace kamsta;
    kamping::Communicator<> const comm;
    auto const                    params   = gridless_parameters();
    auto const                    comm_ctx = make_comm_ctx(params, comm.mpi_communicator());

    auto edges = make_augmented_edges<WEdgeId>(
        triangle_chain(comm.rank_signed(), comm.size_signed()),
        EdgeIdEncoding::positional
    );
    VertexRange const range{std::span<WEdgeId const>{edges}};
    auto const        result = local_vertex_contraction(std::span<WEdgeId>{edges}, range, params, comm_ctx.view());

    // both light edges are incident to a boundary vertex, and both are found locally
    EXPECT_EQ(result.mst_edges.size(), 2u);
    for (auto const& edge: result.mst_edges) {
        EXPECT_EQ(edge.get_weight(), 1u);
    }
    // the heavy edges to the neighbouring ranks are all that is left
    EXPECT_EQ(
        result.edges.size(),
        static_cast<std::size_t>((comm.rank() > 0u) + (comm.rank() + 1u < comm.size()))
    );
    // no vertex is shared here, so everything the contraction leaves is owned
    EXPECT_EQ(result.owned_vertex_range.begin(), result.vertex_range.begin());
    EXPECT_EQ(result.owned_vertex_range.end(), result.vertex_range.end());
    for (auto const& edge: result.edges) {
        EXPECT_TRUE(result.vertex_range.is_contained(edge.get_src()));
    }
}

} // namespace
