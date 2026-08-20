#pragma once

#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/algorithms/boruvka_substeps/largest_component.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"
#include "kamsta/algorithms/edge_redistribution.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/statistics.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

// #define REORDERING_BARRIER asm volatile("" ::: "memory");

namespace internal {

/// Logs the global graph size before a Boruvka round. \p recursion_level is the filter-Boruvka
/// recursion path, so it yields the same indentation and label as the surrounding recursion log lines.
inline void log_boruvka_round(std::string const& recursion_level, std::size_t iteration, GlobalGraphSize global) {
    auto logger = spdlog::get("root");
    if (!logger) {
        return;
    }
    SPDLOG_LOGGER_INFO(
        logger,
        "{}[{}] boruvka round {}: {:>12} vertices ({:>12} owned, {:>12} non-isolated), {:>12} edges",
        std::string(recursion_level.size() * 2, ' '),
        recursion_level.empty() ? "root" : recursion_level,
        iteration,
        global.num_vertices,
        global.num_owned_vertices,
        global.num_non_isolated_vertices,
        global.num_edges
    );
}

/// Logs the largest component of a contracted Boruvka round if \c output_largest_component asks for
/// it. Collective, and has to run before the marks of \p vertex_representatives are cleared.
/// Labelled like \ref log_boruvka_round, whose line it belongs to.
template <typename Graph>
void log_largest_component(
    Graph const&                 graph,
    VertexRepresentatives const& vertex_representatives,
    std::string const&           recursion_level,
    std::size_t                  iteration,
    AlgoParameters const&        algo_params,
    mpi::CommCtxView             ctx
) {
    if (!algo_params.output_largest_component) {
        return;
    }
    auto const component = largest_component(graph, vertex_representatives, ctx, algo_params.alltoall_config);
    auto const num_incident_edges = count_incident_edges(graph, vertex_representatives, component.name, ctx);
    auto const by_degree = largest_component_by_degree(graph, vertex_representatives, ctx, algo_params.alltoall_config);
    auto       logger    = spdlog::get("root");
    if (!logger) {
        return;
    }
    auto const indentation = std::string(recursion_level.size() * 2, ' ');
    auto const label       = recursion_level.empty() ? "root" : recursion_level;
    SPDLOG_LOGGER_INFO(
        logger,
        "{}[{}] boruvka round {}: largest component by vertices {} holds {} vertices and {} incident edges",
        indentation,
        label,
        iteration,
        component.name,
        component.size,
        num_incident_edges
    );
    SPDLOG_LOGGER_INFO(
        logger,
        "{}[{}] boruvka round {}: largest component by degree {} holds {} incident edges",
        indentation,
        label,
        iteration,
        by_degree.name,
        by_degree.size
    );
}

template <typename Graph>
auto boruvka_step(
    Graph&           graph,
    MstEdges         mst_edges,
    mpi::CommCtxView ctx,
    ParentArray*     parent_array,
    AlgoParameters const&             algo_params,
    stats::BoruvkaStats&              stats
) {
    using namespace kamping::params;
    using namespace kamping::measurements;
    using EdgeType = typename Graph::EdgeType;

    log_memory(algo_params.memory_log_level, "at step start", get_max_memory_mb());
    auto gather_root_logger = spdlog::get("gather");
    SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("after graph init: {}"), graph.edges());

    stats.distributed_boruvka_iterations++;
    stats.num_edges_at_start.push_back(graph.edges().size());
    stats.num_vertices_at_start.push_back(graph.local_n());

    timer().synchronize_and_start("compute_min_edges");
    auto const& min_edge_idxs = FindMinimumEdgeInParallel::execute(graph);
    timer().stop_and_append();

    {
        timer().synchronize_and_start("compute_component_roots");
        auto vertex_representatives =
            ComputeComponentRoots{
                min_edge_idxs,
                graph,
                ctx,
                algo_params.num_threads,
                algo_params.alltoall_config
            }
                .execute();
        timer().stop_and_append();

        SPDLOG_LOGGER_DEBUG(gather_root_logger, "vertex repres: {}", vertex_representatives.to_string(graph));

        timer().synchronize_and_start("add_mst_edges");
        add_mst_edges(
            mst_edges,
            vertex_representatives,
            std::span<LocalEdgeId const>{min_edge_idxs},
            std::span<EdgeType const>{graph.edges()}
        );
        timer().stop_and_append();

        timer().synchronize_and_start("contract_components");
        SPDLOG_DEBUG("contract components");
        compute_representatives(algo_params, graph, vertex_representatives, ctx);

        SPDLOG_LOGGER_DEBUG(
            spdlog::get("gather"),
            "vertex repres after pointer doubling:\n{}",
            vertex_representatives.to_string(graph)
        );
        timer().stop_and_append();

        // the counter was incremented at the start of the step, so this is the round \ref
        // log_boruvka_round announced
        internal::log_largest_component(
            graph,
            vertex_representatives,
            stats.name_suffix,
            stats.distributed_boruvka_iterations - 1U,
            algo_params,
            ctx
        );

        timer().synchronize_and_start("update_parent_array");
        if (parent_array) {
            default_init_vector<ParentArray::IndexedVId> pa_updates;
            for (std::size_t i = 0; i < vertex_representatives.size(); ++i) {
                if (!vertex_representatives[i].is_isolated_vertex()) {
                    ParentArray::IndexedVId elem;
                    elem.index = graph.get_global_id(static_cast<LocalVId>(i));
                    elem.value = vertex_representatives[i].get_vertex_value();
                    if (elem.index != elem.value) {
                        pa_updates.push_back(elem);
                    }
                }
            }
            SPDLOG_LOGGER_DEBUG(spdlog::get("gather"), "in boruvka step: pa updates {}", pa_updates);
            parent_array->update(pa_updates);
            SPDLOG_LOGGER_DEBUG(
                spdlog::get("gather"),
                "in boruvka step: parent array {}",
                parent_array->get_local_array()
            );
        }

        vertex_representatives.clear_marks();
        timer().stop_and_append();

        timer().synchronize_and_start("exchange_component_roots");
        SPDLOG_DEBUG("before exchange component roots");
        {
            auto remote_vertex_representatives =
                algo_params.vertex_name_exchange == VertexNameExchangeMode::pull
                    ? ExchangeVertexNamesPull{graph, ctx, algo_params.alltoall_config}.execute(vertex_representatives)
                    : ExchangeVertexNames{graph, ctx, algo_params.alltoall_config}.execute(vertex_representatives);
            timer().stop_and_append();

            timer().synchronize_and_start("rename_edges");
            edge_processing::rename_edges(
                std::span{graph.edges()},
                graph.local_vertex_handler(),
                vertex_representatives,
                remote_vertex_representatives
            );

            log_memory(algo_params.memory_log_level, "before remove self loops", get_max_memory_mb());
            timer().stop_and_append();

            timer().synchronize_and_start("remove_self_loops");
            SPDLOG_DEBUG("before remove self loops");
            graph.edges() = edge_processing::remove_self_loops(std::move(graph.edges()));
            SPDLOG_DEBUG("after remove_self_loops");
            timer().stop_and_append();
            dump(std::move(vertex_representatives));
        }
    }

    timer().synchronize_and_start("global_sort_edges");
    log_memory(algo_params.memory_log_level, "before global sorting", get_max_memory_mb());
    SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("before sort: {}"), graph.edges());
    auto recv_edges =
        redistribute_edges(algo_params, std::move(graph.edges()), SrcDstWeightIdOrder<EdgeType>{}, ctx);

    log_memory(algo_params.memory_log_level, "after global sorting", get_max_memory_mb());
    SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("after sort: {}"), recv_edges);
    KASSERT(is_sorted(std::span<EdgeType const>{recv_edges}, ctx.comm(), SrcDstWeightIdOrder<EdgeType>{}));
    stats.num_edges_after_redistribution.push_back(recv_edges.size());
    timer().stop_and_append();

    timer().synchronize_and_start("duplicate_removal");
    SPDLOG_DEBUG("before duplicate removal");
    recv_edges = DuplicateRemoval::execute(std::span<EdgeType const>{recv_edges}, ctx.comm());
    SPDLOG_DEBUG("num_edges after duplicate {}", recv_edges.size());
    SPDLOG_DEBUG("after duplicate removal");
    stats.num_edges_after_duplicate_removal.push_back(recv_edges.size());
    SPDLOG_DEBUG("num_edges {}", recv_edges.size());
    timer().stop_and_append();
    return std::make_tuple(std::move(recv_edges), std::move(mst_edges));
}

template <typename EdgeType>
auto boruvka_basecase(
    default_init_vector<EdgeType> augmented_edges,
    MstEdges                      mst_edges,
    ParentArray*                  parent_array,
    VertexLookupTable&            vertex_lookup_table,
    mpi::MultithreadComm const&   comm
) {
    using namespace kamping::params;
    using namespace kamping::measurements;
    timer().synchronize_and_start("base_case");
    ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(), SrcDstWeightIdOrder<EdgeType>{});
    VId const                          max_vertex = get_maximum_source_vertex(is_sorted_tag, augmented_edges);
    [[maybe_unused]] std::size_t const n =
        comm.allreduce_single(send_buf(max_vertex + 1ULL), op(kamping::ops::max<>{}));

    if (parent_array != nullptr) {
        dense_boruvka_allreduce(n, std::span{augmented_edges}, mst_edges, *parent_array, vertex_lookup_table);
    } else {
        dense_boruvka_allreduce(n, std::span{augmented_edges}, mst_edges);
    }
    timer().stop_and_append();
    return mst_edges;
}

template <typename EdgeType, typename F>
auto construct_graph_and_run_step(
    kamsta::AlgoParameters const&          algo_params,
    kamsta::default_init_vector<EdgeType>& augmented_edges,
    std::size_t                            iteration,
    F&&                                    run_step
) -> bool {
    using namespace kamping;
    using namespace kamping::measurements;
    using namespace kamsta;
    if (iteration == 0) {
        timer().synchronize_and_start("graph_construction");
        if (algo_params.vertex_compaction_level == VertexCompactificationLevel::compact_in_first_round) {
            ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(), SrcDstWeightIdOrder<EdgeType>{});
            constexpr bool                               compact_vertices = true;
            DistributedGraph<EdgeType, compact_vertices> graph(std::move(augmented_edges));
            timer().stop_and_append();
            return run_step(graph);
        } else {
            constexpr bool                               compact_vertices = false;
            DistributedGraph<EdgeType, compact_vertices> graph(std::move(augmented_edges));
            timer().stop_and_append();
            return run_step(graph);
        }

    } else {
        timer().synchronize_and_start("graph_construction");
        constexpr bool                               compact_vertices = true;
        DistributedGraph<EdgeType, compact_vertices> graph(std::move(augmented_edges));
        timer().stop_and_append();
        return run_step(graph);
    }
}

template <typename EdgeType>
auto boruvka_core(
    AlgoParameters const&         algo_params,
    default_init_vector<EdgeType> augmented_edges,
    MstEdges                      mst_edges,
    ParentArray*                  parent_array,
    mpi::CommCtxView              ctx,
    std::string                   recursion_level
) -> MstEdges {
    using namespace kamping;
    using namespace kamping::measurements;

    stats::BoruvkaStats stats;
    stats.name_suffix = recursion_level;

    // some boilerplate for running one boruvka step/round
    VertexLookupTable vertex_table;
    auto              do_boruvka_step_with_graph = [&](auto& graph) {
        auto const global = global_graph_size(graph, ctx.comm());
        internal::log_boruvka_round(recursion_level, stats.distributed_boruvka_iterations, global);
        bool const stop_boruvka = stop_distributed_boruvka(global.num_vertices, algo_params);
        if (stop_boruvka) {
            vertex_table    = CompactVertices::execute(graph, ctx, algo_params.alltoall_config);
            augmented_edges = std::move(graph.edges());
            return false;
        }
        std::tie(augmented_edges, mst_edges) =
            internal::boruvka_step(graph, std::move(mst_edges), ctx, parent_array, algo_params, stats);
        return true;
    };

    // do boruvka iterations
    for (std::size_t boruvka_iteration = 0; /*true*/; ++boruvka_iteration) {
        timer().synchronize_and_start("boruvka_iteration--" + std::to_string(boruvka_iteration));
        // distinguishin which graph type should actual be run
        bool const continue_boruvka_computation = internal::construct_graph_and_run_step<EdgeType>(
            algo_params,
            augmented_edges,
            boruvka_iteration,
            do_boruvka_step_with_graph
        );
        timer().stop_and_append();
        if (!continue_boruvka_computation) {
            break;
        }
    }
    mst_edges =
        internal::boruvka_basecase(augmented_edges, std::move(mst_edges), parent_array, vertex_table, ctx.comm());
    stats.commit();
    return mst_edges;
}

} // namespace internal

} // namespace kamsta
