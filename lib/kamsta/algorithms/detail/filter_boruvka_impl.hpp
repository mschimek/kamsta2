#pragma once

#include <span>
#include <string>
#include <string_view>

#include <fmt/ranges.h>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/edge_redistribution.hpp"
#include "kamsta/algorithms/edge_width.hpp"
#include "kamsta/algorithms/filter_boruvka_core.hpp"
#include "kamsta/algorithms/filter_substeps/edge_partitioning.hpp"
#include "kamsta/algorithms/filter_substeps/filtering.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/datastructures/utils.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/measurements.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"

namespace kamsta::internal {

template <typename EdgeType, typename Comm>
std::size_t global_number_vertices(Comm const& comm, std::span<EdgeType const> edges) {
    using namespace kamping;

    if (comm.allreduce_single(send_buf(edges.empty()), op(ops::logical_and<>{}))) {
        return 0;
    }
    // the input cannot be assumed to be ordered by src
    return static_cast<std::size_t>(1 + global_max_vertex_id(edges, comm));
}

template <typename EdgeType>
struct Result {
    MstEdges                      mst_edges;
    default_init_vector<EdgeType> leftover_edges;
};

struct GraphParams {
    template <typename Comm>
    GraphParams(std::size_t local_num_vertices, std::size_t local_num_edges, Comm const& comm) {
        using namespace kamping;
        initial_global_num_vertices = comm.allreduce_single(send_buf(local_num_vertices), op(std::plus<>{}));
        initial_global_num_edges    = comm.allreduce_single(send_buf(local_num_edges), op(std::plus<>{}));
    }
    std::size_t initial_global_num_edges;
    std::size_t initial_global_num_vertices;
};

class RecursionTracker {
public:
    void descend_left() {
        computational_path.push_back('L');
    }
    void descend_right() {
        computational_path.push_back('R');
    }
    void return_back() {
        KASSERT(computational_path.size() > 0);
        computational_path.resize(computational_path.size() - 1);
    }
    [[nodiscard]] auto get_path() const -> std::string {
        return computational_path;
    }
    [[nodiscard]] auto get_indent() const -> std::string {
        return std::string(computational_path.size() * 2, ' ');
    }
    [[nodiscard]] auto get_label() const -> std::string {
        return computational_path.empty() ? "root" : computational_path;
    }

private:
    std::string computational_path;
};

inline auto get_recursion_tracker() -> RecursionTracker& {
    static RecursionTracker tracker;
    return tracker;
}

inline void log_recursion(RecursionTracker const& tracker, std::string msg) {
    auto logger = spdlog::get("root");
    if (!logger) {
        return;
    }
    SPDLOG_LOGGER_INFO(logger, "{}[{}] {}", tracker.get_indent(), tracker.get_label(), msg);
}

struct StopRecursionResult {
    enum class StopReason : std::uint8_t { small, sparse, none };
    static constexpr std::string_view to_string(StopRecursionResult::StopReason reason) {
        switch (reason) {
            case StopRecursionResult::StopReason::small:
                return "small";
            case StopRecursionResult::StopReason::sparse:
                return "sparse";
            case StopRecursionResult::StopReason::none:
                return "none";
        }
        return "unknown"; // or throw / assert, depending on your needs
    }
    bool        stop;
    std::size_t global_num_edges;
    StopReason  reason;
};

inline auto stop_recursion(
    AlgoParameters const&       algo_params,
    GraphParams const&          graph_params,
    std::size_t                 local_num_edges,
    mpi::MultithreadComm const& comm
) -> StopRecursionResult {
    using namespace kamping;
    std::size_t const num_global_edges = comm.allreduce_single(send_buf(local_num_edges), op(std::plus<>{}));

    std::size_t const threshold_size_edges =
        algo_params.filter_parameters.local_edge_threshold_number * comm.size() * comm.thread_size();
    bool const graph_is_small = (num_global_edges < threshold_size_edges) || (num_global_edges == 0U);
    if (graph_is_small) {
        return {.stop = true, .global_num_edges = num_global_edges, .reason = StopRecursionResult::StopReason::small};
    }
    double const avg_degree =
        static_cast<double>(num_global_edges) / static_cast<double>(graph_params.initial_global_num_vertices);
    bool const graph_is_sparse = (avg_degree < algo_params.filter_parameters.basecase_degree_threshold);
    if (graph_is_sparse) {
        return {.stop = true, .global_num_edges = num_global_edges, .reason = StopRecursionResult::StopReason::sparse};
    }

    return {.stop = false, .global_num_edges = num_global_edges, .reason = StopRecursionResult::StopReason::none};
}

struct StopRightRecursionResult {
    bool        stop;
    std::size_t global_num_heavy_edges;
};

inline auto stop_right_recursion(
    AlgoParameters const& algo_params, std::size_t local_num_heavy_edges, mpi::MultithreadComm const& comm
) -> StopRightRecursionResult {
    using namespace kamping;
    std::size_t const global_num_heavy_edges =
        comm.allreduce_single(send_buf(local_num_heavy_edges), op(std::plus<>{}));

    std::size_t const threshold_size_edges =
        algo_params.filter_parameters.stop_right_recursion_threshold_per_pe * comm.size() * comm.thread_size();
    return {.stop = global_num_heavy_edges < threshold_size_edges, .global_num_heavy_edges = global_num_heavy_edges};
}

template <typename EdgeType>
Result<EdgeType> recursive_call(
    AlgoParameters const&         algo_params,
    GraphParams const&            graph_params,
    default_init_vector<EdgeType> edges,
    MstEdges                      mst_edges,
    ParentArray&                  parent_array,
    mpi::CommCtxView              ctx
) {
    using namespace kamping;
    using namespace kamping::measurements;
    auto&       recursion_tracker = get_recursion_tracker();
    auto const& agg_ops           = measurements::min_max_sum_agg_ops();

    timer().synchronize_and_start("check-stop-recursion");
    counter().add("edges--" + recursion_tracker.get_path(), static_cast<std::int64_t>(edges.size()), agg_ops);

    auto [stop, global_edges, stop_reason] = stop_recursion(algo_params, graph_params, edges.size(), ctx.comm());

    log_recursion(
        recursion_tracker,
        fmt::format(
            "{:>12} edges, stop recursion: {} for reason: {}",
            global_edges,
            stop,
            StopRecursionResult::to_string(stop_reason)
        )
    );
    timer().stop_and_append();

    if (stop) {
        log_recursion(
            recursion_tracker,
            fmt::format("{:>12} edges  -> basecase ({})", global_edges, StopRecursionResult::to_string(stop_reason))
        );
        timer().synchronize_and_start("basecase-dist-boruvka");
        Result<EdgeType> r{
            .mst_edges = boruvka_core(
                algo_params,
                std::move(edges),
                std::move(mst_edges),
                parent_array,
                ctx,
                recursion_tracker.get_path()
            ),
            .leftover_edges = {}
        };
        timer().stop_and_append();
        return r;
    }

    timer().synchronize_and_start("partition-edges");
    auto [light_edges, heavy_edges] = partition_edges(std::move(edges), ctx.comm());

    counter()
        .add("light_edges--" + recursion_tracker.get_path(), static_cast<std::int64_t>(light_edges.size()), agg_ops);
    counter()
        .add("heavy_edges--" + recursion_tracker.get_path(), static_cast<std::int64_t>(heavy_edges.size()), agg_ops);

    std::size_t const global_heavy = ctx.comm().allreduce_single(send_buf(heavy_edges.size()), op(std::plus<>{}));
    log_recursion(
        recursion_tracker,
        fmt::format("Partitioned edges into  L:{} H:{}", global_edges - global_heavy, global_heavy)
    );
    timer().stop_and_append();

    if (global_heavy == 0U) {
        // The pivot is the largest remaining weight, so every edge is light and the left recursion
        // would re-enter with an identical edge set.
        log_recursion(recursion_tracker, "weight partition made no progress -> basecase");
        timer().synchronize_and_start("basecase-dist-boruvka");
        Result<EdgeType> r{
            .mst_edges = boruvka_core(
                algo_params,
                std::move(light_edges),
                std::move(mst_edges),
                parent_array,
                ctx,
                recursion_tracker.get_path()
            ),
            .leftover_edges = {}
        };
        timer().stop_and_append();
        return r;
    }

    timer().synchronize_and_start("filter-boruvka-left");
    recursion_tracker.descend_left();
    Result<EdgeType> result =
        recursive_call(algo_params, graph_params, std::move(light_edges), std::move(mst_edges), parent_array, ctx);
    recursion_tracker.return_back();
    timer().stop_and_append();

    timer().synchronize_and_start("filter-edges");
    counter().add(
        "leftover_edges--" + recursion_tracker.get_path(),
        static_cast<std::int64_t>(result.leftover_edges.size()),
        agg_ops
    );
    heavy_edges = do_global_edge_filtering(
        parent_array,
        ctx,
        std::move(heavy_edges),
        std::move(result.leftover_edges),
        algo_params.alltoall_config
    );
    result.leftover_edges.clear();
    timer().stop_and_append();
    timer().synchronize_and_start("query-global-num-vertices");
    std::size_t global_num_vertices = parent_array.global_num_vertices();
    timer().stop_and_append();
    {
        log_recursion(
            recursion_tracker,
            fmt::format("Global vertices reamining after shortcutting: {} ", global_num_vertices)
        );
        if (global_num_vertices <= 1) {
            return result;
        }
    }

    timer().synchronize_and_start("check-stop-right-recursion");
    auto [stop_right, global_heavy_filtered] = stop_right_recursion(algo_params, heavy_edges.size(), ctx.comm());
    timer().stop_and_append();

    if (!stop_right) {
        timer().synchronize_and_start("filter-boruvka-right");
        {
            timer().synchronize_and_start("redistribute-edges-before-recursion");
            heavy_edges =
                redistribute_edges(algo_params, std::move(heavy_edges), SrcDstWeightIdOrder<EdgeType>{}, ctx);
            timer().stop_and_append();
        }
        recursion_tracker.descend_right();
        result = recursive_call(
            algo_params,
            graph_params,
            std::move(heavy_edges),
            std::move(result.mst_edges),
            parent_array,
            ctx
        );
        recursion_tracker.return_back();
        timer().stop_and_append();
    } else {
        log_recursion(
            recursion_tracker,
            fmt::format(
                "{:>12} edges  -> leftover; remaining global vertices {}",
                global_heavy_filtered,
                global_num_vertices
            )
        );
        result.leftover_edges = std::move(heavy_edges);
    }
    return result;
}

template <typename EdgeType>
std::size_t get_num_local_vertices(std::span<EdgeType> edges) {
    if (edges.empty()) {
        return 0u;
    }
    auto [min_it, max_it] = find_min_max(edges);
    return 1u + (max_it->get_src() - min_it->get_src());
}

template <typename Edges>
auto compute_isolated_vertices(Edges const& edges) -> default_init_vector<IndexValue<std::uint8_t>> {
    VertexRange                       vertex_range(std::span{edges}, false);
    default_init_vector<std::uint8_t> is_isolated(vertex_range.size());
    parallel_for(0, is_isolated.size(), [&](std::size_t idx) { is_isolated[idx] = 1; });

    if (!edges.empty()) {
        {
            // handle first edge
            auto local_src         = vertex_range.to_local_index(edges.front().get_src());
            is_isolated[local_src] = 0;
        }
        parallel_for(1, edges.size(), [&](std::size_t idx) {
            if (edges[idx - 1].get_src() != edges[idx].get_src()) {
                auto local_src         = vertex_range.to_local_index(edges[idx].get_src());
                is_isolated[local_src] = 0;
            }
        });
    }
    default_init_vector<IndexValue<std::uint8_t>> is_isolated_with_index;
    for (LocalVId i = 0; i < is_isolated.size(); ++i) {
        if (is_isolated[i]) {
            is_isolated_with_index.emplace_back(vertex_range.to_global_index(i), 1);
        }
    }
    return is_isolated_with_index;
}

template <typename EdgeType>
auto filter_boruvka_core(
    AlgoParameters const&         algo_params,
    default_init_vector<EdgeType> augmented_edges,
    MstEdges                      mst_edges,
    mpi::CommCtxView              ctx
) -> MstEdges {
    using namespace kamping;
    using namespace kamping::measurements;

    timer().synchronize_and_start("filter-boruvka-init");

    timer().synchronize_and_start("compute-graph-params");
    GraphParams const graph_params{
        get_num_local_vertices(std::span<EdgeType>{augmented_edges}),
        augmented_edges.size(),
        ctx.comm()
    };
    timer().stop_and_append();

    timer().synchronize_and_start("compute-global-num-vertices");
    std::size_t const global_n = global_number_vertices(ctx.comm(), std::span<EdgeType const>{augmented_edges});
    timer().stop_and_append();

    timer().synchronize_and_start("compute-isolated-vertices");
    auto isolated_vertices = compute_isolated_vertices(augmented_edges);

    counter().add(
        "number-isolated-vertices",
        static_cast<std::int64_t>(isolated_vertices.size()),
        measurements::min_max_sum_agg_ops()
    );
    timer().stop_and_append();

    timer().synchronize_and_start("init-parent-array");
    ParentArray
        parent_array(algo_params.tree_rooting_config, algo_params.alltoall_config, ctx, isolated_vertices, global_n);
    timer().stop_and_append();

    timer().stop_and_append(); // filter-boruvka-init

    Result<EdgeType> r = recursive_call(
        algo_params,
        graph_params,
        std::move(augmented_edges),
        std::move(mst_edges),
        parent_array,
        ctx
    );
    timer().synchronize_and_start("count-leftover-edges");
    std::size_t const global_num_leftover_edges =
        ctx.comm().allreduce_single(send_buf(r.leftover_edges.size()), op(std::plus{}));
    timer().stop_and_append();
    if (global_num_leftover_edges > 0u) {
        timer().synchronize_and_start("leftover-mst-call");
        timer().synchronize_and_start("redistribute-edges");
        r.leftover_edges =
            redistribute_edges(algo_params, std::move(r.leftover_edges), SrcDstWeightIdOrder<EdgeType>{}, ctx);
        timer().stop_and_append();

        r.mst_edges = boruvka_core(algo_params, std::move(r.leftover_edges), std::move(r.mst_edges), ctx);
        timer().stop_and_append();
    }
    return r.mst_edges;
}

} // namespace kamsta::internal
