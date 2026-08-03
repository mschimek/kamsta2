#include <vector>

#include <fmt/ranges.h>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/filter_substeps/edge_partitioning.hpp"
#include "kamsta/algorithms/filter_substeps/filtering.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/datastructures/edge_view.hpp"
#include "kamsta/parlay/warnings_guard/hash_table.hpp"
#include "kamsta/utils/measurements.hpp"

namespace kamsta {

namespace {
template <typename Comm>
std::size_t global_number_vertices(Comm const& comm, std::span<WEdgeId const> edges) {
    using namespace kamping;

    VId max_vertex = edges.empty() ? 0u : edges.back().get_src();
    if (comm.allreduce_single(send_buf(edges.empty()), op(ops::logical_and<>{}))) {
        return 0;
    }
    VId n = 1 + comm.allreduce_single(send_buf(max_vertex), op(ops::max<>{}));
    return static_cast<std::size_t>(n);
}

struct Result {
    default_init_vector<GlobalEdgeId> mst_edge_ids;
    default_init_vector<WEdgeId>      leftover_edges;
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

auto get_recursion_tracker() -> RecursionTracker& {
    static RecursionTracker tracker;
    return tracker;
}

void log_recursion(RecursionTracker const& tracker, std::string msg) {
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

auto stop_recursion(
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

auto stop_right_recursion(
    AlgoParameters const& algo_params, std::size_t local_num_heavy_edges, mpi::MultithreadComm const& comm
) -> StopRightRecursionResult {
    using namespace kamping;
    std::size_t const global_num_heavy_edges =
        comm.allreduce_single(send_buf(local_num_heavy_edges), op(std::plus<>{}));

    std::size_t const threshold_size_edges =
        algo_params.filter_parameters.stop_right_recursion_threshold_per_pe * comm.size() * comm.thread_size();
    return {.stop = global_num_heavy_edges < threshold_size_edges, .global_num_heavy_edges = global_num_heavy_edges};
}

Result recursive_call(
    AlgoParameters const&             algo_params,
    GraphParams const&                graph_params,
    default_init_vector<WEdgeId>      edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    ParentArray&                      parent_array,
    mpi::CommCtxView                  ctx
) {
    using namespace kamping;
    using namespace kamping::measurements;
    auto&       recursion_tracker = get_recursion_tracker();
    auto const& agg_ops           = measurements::min_max_sum_agg_ops();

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

    if (stop) {
        log_recursion(
            recursion_tracker,
            fmt::format("{:>12} edges  -> basecase ({})", global_edges, StopRecursionResult::to_string(stop_reason))
        );
        timer().synchronize_and_start("basecase-dist-boruvka");
        Result r{
            .mst_edge_ids = boruvka_core(
                algo_params,
                std::move(edges),
                std::move(mst_edge_ids),
                parent_array,
                ctx,
                recursion_tracker.get_path()
            ),
            .leftover_edges = {}
        };
        timer().stop_and_append();
        return r;
    }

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

    if (global_heavy == 0U) {
        // The pivot is the largest remaining weight, so every edge is light and the left recursion
        // would re-enter with an identical edge set.
        log_recursion(recursion_tracker, "weight partition made no progress -> basecase");
        timer().synchronize_and_start("basecase-dist-boruvka");
        Result r{
            .mst_edge_ids = boruvka_core(
                algo_params,
                std::move(light_edges),
                std::move(mst_edge_ids),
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
    Result result =
        recursive_call(algo_params, graph_params, std::move(light_edges), std::move(mst_edge_ids), parent_array, ctx);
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
    std::size_t global_num_vertices = parent_array.global_num_vertices();
    {
        log_recursion(
            recursion_tracker,
            fmt::format("Global vertices reamining after shortcutting: {} ", global_num_vertices)
        );
        if (global_num_vertices <= 1) {
            return result;
        }
    }

    auto [stop_right, global_heavy_filtered] = stop_right_recursion(algo_params, heavy_edges.size(), ctx.comm());

    if (!stop_right) {
        timer().synchronize_and_start("filter-boruvka-right");
        {
            timer().synchronize_and_start("redistribute-edges-before-recursion");
            heavy_edges = sorting::sort_dispatch(
                std::move(heavy_edges),
                ctx,
                SrcDstWeightIdOrder<WEdgeId>{},
                algo_params.enable_multilevel_sorting,
                algo_params.twolevel_sorting_threshold,
                algo_params.alltoall_config,
                algo_params.memory_log_level
            );
            timer().stop_and_append();
        }
        recursion_tracker.descend_right();
        result = recursive_call(
            algo_params,
            graph_params,
            std::move(heavy_edges),
            std::move(result.mst_edge_ids),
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

std::size_t get_num_local_vertices(std::span<WEdgeId> edges) {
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

auto filter_boruvka_impl(
    AlgoParameters const&             algo_params,
    default_init_vector<WEdgeId>      augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    mpi::CommCtxView                  ctx
) {
    using namespace kamping;
    using namespace kamping::measurements;

    GraphParams const graph_params{get_num_local_vertices(augmented_edges), augmented_edges.size(), ctx.comm()};

    auto              gather_root_logger = spdlog::get("gather");
    std::size_t const global_n           = global_number_vertices(ctx.comm(), augmented_edges);
    auto              isolated_vertices  = compute_isolated_vertices(augmented_edges);

    counter().add(
        "number-isolated-vertices",
        static_cast<std::int64_t>(isolated_vertices.size()),
        measurements::min_max_sum_agg_ops()
    );
    ParentArray
        parent_array(algo_params.tree_rooting_config, algo_params.alltoall_config, ctx, isolated_vertices, global_n);

    Result r = recursive_call(
        algo_params,
        graph_params,
        std::move(augmented_edges),
        std::move(mst_edge_ids),
        parent_array,
        ctx
    );
    std::size_t const global_num_leftover_edges =
        ctx.comm().allreduce_single(send_buf(r.leftover_edges.size()), op(std::plus{}));
    if (global_num_leftover_edges > 0u) {
        timer().synchronize_and_start("leftover-mst-call");
        timer().synchronize_and_start("redistribute-edges");
        r.leftover_edges = sorting::sort_dispatch(
            std::move(r.leftover_edges),
            ctx,
            SrcDstWeightIdOrder<WEdgeId>{},
            algo_params.enable_multilevel_sorting,
            algo_params.twolevel_sorting_threshold,
            algo_params.alltoall_config,
            algo_params.memory_log_level
        );
        timer().stop_and_append();

        r.mst_edge_ids = boruvka_core(algo_params, std::move(r.leftover_edges), std::move(r.mst_edge_ids), ctx);
        timer().stop_and_append();
    }
    return r.mst_edge_ids;
}
BoruvkaResult
filter_boruvka_setup(AlgoParameters const& algo_params, std::vector<WEdge>&& edges, mpi::MultithreadComm& comm) {
    auto gather_root_logger = spdlog::get("gather");
    using namespace kamping;
    using namespace kamping::measurements;
    comm.set_thread_size(algo_params.num_threads);
    timer().synchronize_and_start("make_grid_comm");
    auto const comm_ctx = make_comm_ctx(algo_params, comm.mpi_communicator());
    auto const ctx      = comm_ctx.view();
    if (ctx.has_grid()) {
        kamping::measurements::counter().append(
            "intra-comm-size",
            static_cast<std::int64_t>(ctx.grid().intra_node_comm().size()),
            {kamping::measurements::GlobalAggregationMode::min, kamping::measurements::GlobalAggregationMode::max}
        );
    }
    timer().stop_and_append();

    timer().synchronize_and_start("local_converting");
    default_init_vector<WEdge> d_edges(edges.size());
    parallel_for(0u, edges.size(), [&](std::size_t i) { d_edges[i] = std::move(edges[i]); });
    edges.clear();
    dump(std::move(edges));
    timer().stop_and_append();

    timer().synchronize_and_start("local_graph_reduction");
    auto [reduced_edges, mst_edges] = preprocessing_new(algo_params, std::move(d_edges), ctx);
    timer().stop_and_append();

    BoruvkaResult result_object;
    switch (algo_params.compression_level) {
        case CompressionLevel::do_not_compress: {
            timer().synchronize_and_start("input_compression");
            counter().add("edges_after_discard", static_cast<std::int64_t>(reduced_edges.size()));
            UncompressedGraph<WEdge, WEdgeId> input_data(reduced_edges);
            dump(std::move(reduced_edges));
            timer().stop_and_append();
            timer().synchronize_and_start("filter_boruvka_core");
            default_init_vector<GlobalEdgeId> mst_edge_ids;
            mst_edge_ids =
                filter_boruvka_impl(algo_params, input_data.get_wedges_with_id(), std::move(mst_edge_ids), ctx);
            timer().stop_and_append();
            auto input_edges        = input_data.extract_wedges();
            result_object.mst_edges = RedistributeMstEdges{ctx, algo_params.alltoall_config}.execute(
                std::span<WEdge const>{input_edges},
                std::span<GlobalEdgeId const>{mst_edge_ids}
            );
            result_object.mst_edge_ids = std::move(mst_edge_ids);
            result_object.mst_edges.insert(result_object.mst_edges.end(), mst_edges.begin(), mst_edges.end());
            break;
        }
        default: {
            std::abort();
        }
    }
    return result_object;
}
} // namespace

BoruvkaResult filter_boruvka_debug(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) {
    mpi::MultithreadComm comm;
    return filter_boruvka_setup(algo_params, std::move(edges), comm);
}

std::vector<WEdge> filter_boruvka(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) {
    mpi::MultithreadComm comm;
    return filter_boruvka_setup(algo_params, std::move(edges), comm).mst_edges;
}
} // namespace kamsta
