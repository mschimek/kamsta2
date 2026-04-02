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

#include "kamsta/algorithms/boruvka_substeps/component_contraction.hpp"
#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/edge_processing.hpp"
#include "kamsta/algorithms/boruvka_substeps/exchange_vertex_names.hpp"
#include "kamsta/algorithms/boruvka_substeps/minimum_edge_computation.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/distributed_parent_array.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/utils/is_sorted.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/sorting.hpp"
#include "kamsta/utils/statistics.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

// #define REORDERING_BARRIER asm volatile("" ::: "memory");

namespace internal {
template <typename Graph, typename Comm>
auto boruvka_step(
    Graph&                            graph,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    Comm const&                       grid_comm,
    ParentArray*                      parent_array,
    AlgoParameters const&             algo_params,
    stats::BoruvkaStats&              stats
) {
    using namespace kamping::params;
    using namespace kamping::measurements;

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
            ComputeComponentRoots{min_edge_idxs, graph, grid_comm.global_comm(), algo_params.num_threads}.execute();
        timer().stop_and_append();

        SPDLOG_LOGGER_DEBUG(gather_root_logger, "vertex repres: {}", vertex_representatives.to_string(graph));

        timer().synchronize_and_start("add_mst_edges");
        add_mst_edges(
            mst_edge_ids,
            vertex_representatives,
            std::span<LocalEdgeId const>{min_edge_idxs},
            std::span<WEdgeId const>{graph.edges()}
        );
        timer().stop_and_append();

        timer().synchronize_and_start("contract_components");
        SPDLOG_DEBUG("contract components");
        compute_representatives(algo_params, graph, vertex_representatives, grid_comm.global_comm());

        SPDLOG_LOGGER_DEBUG(
            spdlog::get("gather"),
            "vertex repres after pointer doubling:\n{}",
            vertex_representatives.to_string(graph)
        );
        timer().stop_and_append();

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
                ExchangeVertexNames{graph, grid_comm.global_comm()}.execute(vertex_representatives);
            timer().stop_and_append();

            timer().synchronize_and_start("rename_edges");
            EdgeProcessor edge_processor{graph};
            edge_processor.rename_edges(vertex_representatives, remote_vertex_representatives);

            log_memory(algo_params.memory_log_level, "before remove self loops", get_max_memory_mb());
            timer().stop_and_append();

            timer().synchronize_and_start("remove_self_loops");
            SPDLOG_DEBUG("before remove self loops");
            edge_processor.remove_self_loops();
            SPDLOG_DEBUG("after remove_self_loops");
            timer().stop_and_append();
            dump(std::move(vertex_representatives));
        }
    }

    timer().start("global_sort_edges_copy");
    default_init_vector<SmallWEdgeId> small_edges(graph.edges().size());
    parallel_for(0, small_edges.size(), [&](std::size_t idx) {
        auto const& edge = graph.edges()[idx];
        small_edges[idx] = SmallWEdgeId(edge.get_src(), edge.get_dst(), edge.get_weight(), edge.get_edge_id());
    });
    timer().stop_and_append();
    timer().synchronize_and_start("global_sort_edges");
    log_memory(algo_params.memory_log_level, "before global sorting", get_max_memory_mb());
    SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("before sort: {}"), graph.edges());
    auto recv_edges_small = sorting::sort_dispatch(
        std::move(small_edges),
        grid_comm,
        SrcDstWeightIdOrder<SmallWEdgeId>{},
        algo_params.twolevel_sorting_threshold,
        algo_params.memory_log_level
    );

    log_memory(algo_params.memory_log_level, "after global sorting", get_max_memory_mb());
    //SPDLOG_LOGGER_DEBUG(gather_root_logger, fmt::runtime("after sort: {}"), recv_edges);
    //KASSERT(is_sorted(std::span<WEdgeId const>{recv_edges}, grid_comm.global_comm(), SrcDstWeightIdOrder<WEdgeId>{}));
    //stats.num_edges_after_redistribution.push_back(recv_edges.size());
    timer().stop_and_append();
    timer().start("global_sort_edges_copy_back");
    default_init_vector<WEdgeId> recv_edges(recv_edges_small.size());
    parallel_for(0, recv_edges_small.size(), [&](std::size_t idx) {
        auto const& edge = recv_edges_small[idx];
        recv_edges[idx] = WEdgeId(edge.get_src(), edge.get_dst(), edge.get_weight(), edge.get_edge_id());
    });
    timer().stop_and_append();

    timer().synchronize_and_start("duplicate_removal");
    SPDLOG_DEBUG("before duplicate removal");
    recv_edges = DuplicateRemoval::execute(std::span<WEdgeId const>{recv_edges}, grid_comm.global_comm());
    SPDLOG_DEBUG("num_edges after duplicate {}", recv_edges.size());
    SPDLOG_DEBUG("after duplicate removal");
    stats.num_edges_after_duplicate_removal.push_back(recv_edges.size());
    SPDLOG_DEBUG("num_edges {}", recv_edges.size());
    timer().stop_and_append();
    return std::make_tuple(std::move(recv_edges), std::move(mst_edge_ids));
}

inline auto boruvka_basecase(
    default_init_vector<WEdgeId>      augmented_edges,
    default_init_vector<GlobalEdgeId> mst_edge_ids,
    ParentArray*                      parent_array,
    VertexLookupTable&                vertex_lookup_table,
    mpi::MultithreadComm const&       comm
) {
    using namespace kamping::params;
    using namespace kamping::measurements;
    timer().synchronize_and_start("base_case");
    ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(), SrcDstWeightIdOrder<WEdgeId>{});
    VId const                          max_vertex = get_maximum_source_vertex(is_sorted_tag, augmented_edges);
    [[maybe_unused]] std::size_t const n =
        comm.allreduce_single(send_buf(max_vertex + 1ULL), op(kamping::ops::max<>{}));

    if (parent_array != nullptr) {
        auto base_case_mst_edge_ids =
            dense_boruvka_allreduce(n, std::span{augmented_edges}, *parent_array, vertex_lookup_table);
        mst_edge_ids.insert(mst_edge_ids.end(), base_case_mst_edge_ids.begin(), base_case_mst_edge_ids.end());
    } else {
        auto base_case_mst_edge_ids = dense_boruvka_allreduce(n, std::span{augmented_edges});
        mst_edge_ids.insert(mst_edge_ids.end(), base_case_mst_edge_ids.begin(), base_case_mst_edge_ids.end());
    }
    timer().stop_and_append();
    return mst_edge_ids;
}

template <typename F>
inline auto construct_graph_and_run_step(
    kamsta::AlgoParameters const&                 algo_params,
    kamsta::default_init_vector<kamsta::WEdgeId>& augmented_edges,
    std::size_t                                   iteration,
    F&&                                           run_step
) -> bool {
    using namespace kamping;
    using namespace kamping::measurements;
    using namespace kamsta;
    if (iteration == 0) {
        timer().synchronize_and_start("graph_construction");
        if (algo_params.vertex_compaction_level == VertexCompactificationLevel::compact_in_first_round) {
            ips4o::parallel::sort(augmented_edges.begin(), augmented_edges.end(), SrcDstWeightIdOrder<WEdgeId>{});
            constexpr bool                              compact_vertices = true;
            DistributedGraph<WEdgeId, compact_vertices> graph(std::move(augmented_edges));
            timer().stop_and_append();
            return run_step(graph);
        } else {
            constexpr bool                              compact_vertices = false;
            DistributedGraph<WEdgeId, compact_vertices> graph(std::move(augmented_edges));
            timer().stop_and_append();
            return run_step(graph);
        }

    } else {
        timer().synchronize_and_start("graph_construction");
        constexpr bool                              compact_vertices = true;
        DistributedGraph<WEdgeId, compact_vertices> graph(std::move(augmented_edges));
        timer().stop_and_append();
        return run_step(graph);
    }
}

inline auto boruvka_core(
    AlgoParameters const&                              algo_params,
    default_init_vector<WEdgeId>                       augmented_edges,
    default_init_vector<GlobalEdgeId>                  mst_edge_ids,
    ParentArray*                                       parent_array,
    mpi::GridCommunicator<mpi::MultithreadComm> const& grid_comm,
    std::string                                        recursion_level = ""
) -> default_init_vector<GlobalEdgeId> {
    using namespace kamping;
    using namespace kamping::measurements;

    stats::BoruvkaStats stats;
    stats.name_suffix = recursion_level;

    // some boilerplate for running one boruvka step/round
    VertexLookupTable vertex_table;
    auto              do_boruvka_step_with_graph = [&](auto& graph) {
        bool const stop_boruvka = stop_distributed_boruvka(graph, grid_comm.global_comm(), algo_params);
        if (stop_boruvka) {
            vertex_table    = CompactVertices::execute(graph, grid_comm.global_comm());
            augmented_edges = std::move(graph.edges());
            return false;
        }
        std::tie(augmented_edges, mst_edge_ids) =
            internal::boruvka_step(graph, std::move(mst_edge_ids), grid_comm, parent_array, algo_params, stats);
        return true;
    };

    // do boruvka iterations
    for (std::size_t boruvka_iteration = 0; /*true*/; ++boruvka_iteration) {
        timer().synchronize_and_start("boruvka_iteration--" + std::to_string(boruvka_iteration));
        // distinguishin which graph type should actual be run
        bool const continue_boruvka_computation = internal::construct_graph_and_run_step(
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
    mst_edge_ids = internal::boruvka_basecase(
        augmented_edges,
        std::move(mst_edge_ids),
        parent_array,
        vertex_table,
        grid_comm.global_comm()
    );
    stats.commit();
    return mst_edge_ids;
}

} // namespace internal
inline auto boruvka_core(
    AlgoParameters const&                              algo_params,
    default_init_vector<WEdgeId>                       augmented_edges,
    default_init_vector<GlobalEdgeId>                  mst_edge_ids,
    mpi::GridCommunicator<mpi::MultithreadComm> const& grid_comm,
    std::string                                        recursion_level = ""
) -> default_init_vector<GlobalEdgeId> {
    return internal::boruvka_core(
        algo_params,
        std::move(augmented_edges),
        std::move(mst_edge_ids),
        nullptr,
        grid_comm,
        recursion_level
    );
}

inline auto boruvka_core(
    AlgoParameters const&                              algo_params,
    default_init_vector<WEdgeId>                       augmented_edges,
    default_init_vector<GlobalEdgeId>                  mst_edge_ids,
    ParentArray&                                       parent_array,
    mpi::GridCommunicator<mpi::MultithreadComm> const& grid_comm,
    std::string                                        recursion_level = ""
) -> default_init_vector<GlobalEdgeId> {
    return internal::boruvka_core(
        algo_params,
        std::move(augmented_edges),
        std::move(mst_edge_ids),
        &parent_array,
        grid_comm,
        recursion_level
    );
}

} // namespace kamsta
