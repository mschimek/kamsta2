/// @brief Micro benchmark for the in-place split of an edge array into a light and a heavy range,
/// i.e. the partitioning step of \ref kamsta::local_boruvka::partition.
///
/// Compares the current implementation, which lets parlay::internal::split_two produce the
/// reordered array, against the previous one, which filtered the light and the heavy edges into two
/// buffers of their own. Both write the result back into the input array, so they differ only in how
/// the reordered copy is produced.
///
/// Usage: partition_benchmark [--n=<edges>[,<edges>...]] [--ratio=<light fraction>[,...]]
///                            [--reps=<n>] [--edge-type=wedge|wedgeid|both]

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kamsta/definitions.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace {
using namespace kamsta;

template <typename EdgeType>
struct PartitionRanges {
    std::span<EdgeType> light;
    std::span<EdgeType> heavy;
};

/// @brief What partition() does today: one reordered copy from split_two, written back in two
/// pieces. \param num_light is what count_if determined for the balance check.
template <typename EdgeType>
PartitionRanges<EdgeType> partition_split_two(std::span<EdgeType> edges, Weight pivot, std::size_t num_light) {
    auto const is_light = [&](auto const& edge) noexcept {
        return edge.get_weight() <= pivot;
    };
    auto is_light_edges =
        parlay::delayed_tabulate(edges.size(), [&](std::size_t idx) noexcept { return is_light(edges[idx]); });
    auto [partitioned_edges, num_heavy] = parlay::internal::split_two(edges, is_light_edges);
    std::span<EdgeType> light_range     = edges.first(num_light);
    std::span<EdgeType> heavy_range     = edges.subspan(num_light);
    parallel_for(0, num_heavy, [&](std::size_t idx) { heavy_range[idx] = partitioned_edges[idx]; });
    parallel_for(0, num_light, [&](std::size_t idx) { light_range[idx] = partitioned_edges[idx + num_heavy]; });
    return {light_range, heavy_range};
}

/// @brief The previous implementation: one filter pass per half into a buffer of its own.
template <typename EdgeType>
PartitionRanges<EdgeType> partition_two_filters(std::span<EdgeType> edges, Weight pivot, std::size_t num_light) {
    auto const is_light = [&](auto const& edge) noexcept {
        return edge.get_weight() <= pivot;
    };
    std::span<EdgeType>           light_range = edges.first(num_light);
    std::span<EdgeType>           heavy_range = edges.subspan(num_light);
    default_init_vector<EdgeType> light_edges(num_light);
    default_init_vector<EdgeType> heavy_edges(edges.size() - num_light);
    parlay::filter_into_uninitialized(edges, light_edges, is_light);
    parlay::filter_into_uninitialized(edges, heavy_edges, std::not_fn(is_light));
    parallel_for(0, heavy_edges.size(), [&](std::size_t idx) { heavy_range[idx] = heavy_edges[idx]; });
    parallel_for(0, light_edges.size(), [&](std::size_t idx) { light_range[idx] = light_edges[idx]; });
    return {light_range, heavy_range};
}

constexpr Weight max_weight = 1'000'000u;

template <typename EdgeType>
EdgeType make_edge(VId src, VId dst, Weight weight, GlobalEdgeId id) {
    if constexpr (std::is_same_v<EdgeType, WEdge>) {
        return WEdge{src, dst, weight};
    } else {
        return EdgeType{src, dst, weight, id};
    }
}

template <typename EdgeType>
std::vector<EdgeType> random_edges(std::size_t num_edges, std::uint32_t seed) {
    std::mt19937                          gen(seed);
    std::uniform_int_distribution<Weight> weight_distribution(1u, max_weight);
    std::uniform_int_distribution<VId>    vertex_distribution(0u, num_edges);
    std::vector<EdgeType>                 edges(num_edges);
    for (std::size_t idx = 0u; idx < edges.size(); ++idx) {
        VId const    src    = vertex_distribution(gen);
        VId const    dst    = vertex_distribution(gen);
        Weight const weight = weight_distribution(gen);
        edges[idx]          = make_edge<EdgeType>(src, dst, weight, idx);
    }
    return edges;
}

/// @brief The weight the requested fraction of the edges falls below, so that a run hits the
/// intended balance without depending on the sampling of get_pivot().
Weight pivot_for_ratio(double light_ratio) {
    return static_cast<Weight>(light_ratio * static_cast<double>(max_weight));
}

template <typename EdgeType>
std::size_t count_light(std::span<EdgeType const> edges, Weight pivot) {
    return parlay::count_if(edges, [&](auto const& edge) { return edge.get_weight() <= pivot; });
}

/// @brief Both variants have to produce the same partition, and none of the edges may be lost.
template <typename EdgeType>
bool is_valid_partition(
    PartitionRanges<EdgeType> const& ranges, std::vector<EdgeType> const& input, Weight pivot
) {
    for (auto const& edge: ranges.light) {
        if (edge.get_weight() > pivot) {
            return false;
        }
    }
    for (auto const& edge: ranges.heavy) {
        if (edge.get_weight() <= pivot) {
            return false;
        }
    }
    auto weights_of = [](auto const& edges) {
        std::vector<Weight> weights;
        weights.reserve(edges.size());
        for (auto const& edge: edges) {
            weights.push_back(edge.get_weight());
        }
        std::sort(weights.begin(), weights.end());
        return weights;
    };
    std::vector<EdgeType> partitioned(ranges.light.begin(), ranges.light.end());
    partitioned.insert(partitioned.end(), ranges.heavy.begin(), ranges.heavy.end());
    return weights_of(partitioned) == weights_of(input);
}

struct Timings {
    double min_ms;
    double median_ms;
};

Timings summarize(std::vector<double> times_ms) {
    std::sort(times_ms.begin(), times_ms.end());
    return Timings{times_ms.front(), times_ms[times_ms.size() / 2u]};
}

/// @brief Runs \param partition on a fresh copy of \param input, timing the partitioning only.
template <typename EdgeType, typename Partition>
Timings measure(std::vector<EdgeType> const& input, Weight pivot, std::size_t num_light, std::size_t reps, Partition&& partition) {
    std::vector<EdgeType> work(input.size());
    std::vector<double>   times_ms;
    times_ms.reserve(reps);
    for (std::size_t rep = 0; rep <= reps; ++rep) { // one warm-up run in front
        std::copy(input.begin(), input.end(), work.begin());
        auto const start  = std::chrono::steady_clock::now();
        auto const ranges = partition(std::span<EdgeType>{work}, pivot, num_light);
        auto const stop   = std::chrono::steady_clock::now();
        if (rep == 0) {
            if (!is_valid_partition(ranges, input, pivot)) {
                std::cerr << "Error: partition is not a valid split of the input.\n";
                std::exit(1);
            }
            continue;
        }
        times_ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return summarize(std::move(times_ms));
}

template <typename EdgeType>
void run(std::string_view edge_name, std::size_t num_edges, double light_ratio, std::size_t reps) {
    auto const input      = random_edges<EdgeType>(num_edges, 42u);
    auto const pivot      = pivot_for_ratio(light_ratio);
    auto const num_light  = count_light(std::span<EdgeType const>{input}, pivot);
    auto const split_two  = measure(input, pivot, num_light, reps, [](auto edges, Weight p, std::size_t n) {
        return partition_split_two(edges, p, n);
    });
    auto const filters    = measure(input, pivot, num_light, reps, [](auto edges, Weight p, std::size_t n) {
        return partition_two_filters(edges, p, n);
    });
    auto const throughput = [num_edges](double ms) {
        return static_cast<double>(num_edges) / (ms * 1000.0); // edges per microsecond = M edges/s
    };
    std::cout << fmt::format(
        "{:<8} {:>11} {:>7.2f} {:>10} {:>9.3f} {:>9.3f} {:>10.1f}\n",
        edge_name,
        num_edges,
        static_cast<double>(num_light) / static_cast<double>(num_edges),
        "split_two",
        split_two.min_ms,
        split_two.median_ms,
        throughput(split_two.min_ms)
    );
    std::cout << fmt::format(
        "{:<8} {:>11} {:>7.2f} {:>10} {:>9.3f} {:>9.3f} {:>10.1f}   speedup of split_two: {:.2f}x\n",
        edge_name,
        num_edges,
        static_cast<double>(num_light) / static_cast<double>(num_edges),
        "2 filters",
        filters.min_ms,
        filters.median_ms,
        throughput(filters.min_ms),
        filters.min_ms / split_two.min_ms
    );
}

std::vector<std::string> split(std::string const& value, char delimiter) {
    std::vector<std::string> parts;
    std::size_t              begin = 0u;
    while (begin <= value.size()) {
        auto const end = std::min(value.find(delimiter, begin), value.size());
        parts.push_back(value.substr(begin, end - begin));
        begin = end + 1u;
    }
    return parts;
}

std::string option(std::span<char const* const> args, std::string_view name, std::string fallback) {
    std::string const prefix = std::string{"--"} + std::string{name} + "=";
    for (auto const* arg: args) {
        std::string const value{arg};
        if (value.starts_with(prefix)) {
            return value.substr(prefix.size());
        }
    }
    return fallback;
}
} // namespace

int main(int argc, char const* argv[]) {
    std::span<char const* const> const args{argv + 1, static_cast<std::size_t>(argc - 1)};
    auto const                         edge_type = option(args, "edge-type", "both");
    auto const                         reps      = std::stoul(option(args, "reps", "5"));

    std::cout << fmt::format("parlay workers: {}\n\n", parlay::num_workers());
    std::cout << fmt::format(
        "{:<8} {:>11} {:>7} {:>10} {:>9} {:>9} {:>10}\n",
        "edge",
        "n",
        "light",
        "variant",
        "min[ms]",
        "med[ms]",
        "Medges/s"
    );
    for (auto const& n_string: split(option(args, "n", "1000000,10000000"), ',')) {
        for (auto const& ratio_string: split(option(args, "ratio", "0.25,0.5"), ',')) {
            auto const num_edges = std::stoul(n_string);
            auto const ratio     = std::stod(ratio_string);
            if (edge_type != "wedgeid") {
                run<WEdge>("WEdge", num_edges, ratio, reps);
            }
            if (edge_type != "wedge") {
                run<WEdgeId>("WEdgeId", num_edges, ratio, reps);
            }
        }
    }
    return 0;
}
