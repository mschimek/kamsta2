#include "detail/algorithm.hpp"

#include <span>

#include "kamsta/algorithms/local_mst_algorithms/filter_boruvka.hpp"
#include "kamsta/algorithms/local_mst_algorithms/local_boruvka.hpp"
#include "kamsta/algorithms/local_mst_algorithms/local_kruskal.hpp"
#include "kamsta/algorithms/local_mst_algorithms/utils.hpp"

namespace mst::benchmark {

namespace {
/// @brief The input edges as the local kernels want to see them: the generated graph holds each
/// undirected edge in both directions, they want it once, and \ref KamstaAlgorithm::process_input
/// has sorted the edges by (src, dst) already.
auto local_input(std::vector<kamsta::WEdge> const& edges) {
    constexpr bool is_sorted = true;
    return std::pair{
        std::span<kamsta::WEdge const>{edges},
        kamsta::VertexRange{std::span<kamsta::WEdge const>{edges}, is_sorted}
    };
}

std::vector<kamsta::WEdge> as_vector(kamsta::default_init_vector<kamsta::WEdge> const& edges) {
    return std::vector<kamsta::WEdge>(edges.begin(), edges.end());
}
} // namespace

void LocalBoruvka::run() {
    auto const [edges, vertex_range] = local_input(input_edges_);
    mst_edges_                       = as_vector(kamsta::local_boruvka::boruvka(
        edges,
        vertex_range,
        config_.local_algorithms_config.discard_reverse_edges
    ));
}

void LocalFilterBoruvka::run() {
    auto const [edges, vertex_range] = local_input(input_edges_);
    mst_edges_                       = as_vector(kamsta::local_boruvka::filter_boruvka(
        edges,
        vertex_range,
        config_.local_algorithms_config.filter_basecase_degree_threshold,
        config_.local_algorithms_config.filter_balance_ratio,
        config_.local_algorithms_config.discard_reverse_edges,
        config_.local_algorithms_config.edge_width
    ));
}

void LocalKruskal::run() {
    // kruskal sorts its input in place, so it gets the edges themselves, not the const view above
    mst_edges_ = kamsta::local_kruskal(
        std::span<kamsta::WEdge>{input_edges_},
        config_.local_algorithms_config.discard_reverse_edges
    );
}

void LocalFilterKruskal::run() {
    mst_edges_ = kamsta::filter_kruskal(
        std::span<kamsta::WEdge>{input_edges_},
        config_.local_algorithms_config.filter_basecase_degree_threshold,
        config_.local_algorithms_config.filter_balance_ratio,
        config_.local_algorithms_config.discard_reverse_edges
    );
}

} // namespace mst::benchmark
