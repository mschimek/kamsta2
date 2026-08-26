#include <kamping/collectives/alltoall.hpp>
#include <kamping/communicator.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/utils/memory_monitoring.hpp"

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC diagnostic pop
#endif

#include "kamsta/algorithms/augmented_edges.hpp"
#include "kamsta/algorithms/boruvka_core.hpp"
#include "kamsta/algorithms/boruvka_substeps/compact_vertices.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/algorithms/parameters.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"
#include "kamsta/datastructures/distributed_graph.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/statistics.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {

namespace {

/// Everything downstream of the edge-type choice: \p edges is narrowed to \p RefEdgeType, locally
/// reduced, run through Boruvka, and the result resolved back to `WEdge`s.
///
/// The reduction renames the edges it keeps, so it hands back both the edges the distributed phases
/// work on and the reference edges they came from, still with their original endpoints. Positional
/// ids index those, so they stay alive; packed ids read the endpoints out of them once and the
/// reference edges are dropped.
template <typename RefEdgeType, typename EdgeType>
auto run_boruvka_core(
    AlgoParameters const& algo_params,
    std::vector<WEdge>&&  edges,
    EdgeIdEncoding        encoding,
    VertexRange           input_range,
    mpi::CommCtxView      ctx
) -> BoruvkaResult {
    using namespace kamping::measurements;
    timer().synchronize_and_start("input_compression");
    auto narrowed = narrow_edges<RefEdgeType>(edges);
    dump(std::move(edges));
    log_memory(algo_params.memory_log_level, "after graph init", get_max_memory_mb());
    timer().stop_and_append();

    timer().synchronize_and_start("local_graph_reduction");
    auto reduced = preprocessing<RefEdgeType, EdgeType>(algo_params, std::move(narrowed), ctx);
    counter().add("edges_after_discard", static_cast<std::int64_t>(reduced.edges.size()));
    rewrite_edge_ids(reduced.edges, reduced.reference_edges, encoding);
    if (encoding == EdgeIdEncoding::packed_endpoints) {
        dump(std::move(reduced.reference_edges));
    }
    log_memory(algo_params.memory_log_level, "after reduction", get_max_memory_mb());
    timer().stop_and_append();

    timer().synchronize_and_start("boruvka_core");
    MstEdges mst_edges = boruvka_core(algo_params, std::move(reduced.edges), MstEdges{encoding}, ctx);
    timer().stop_and_append();

    BoruvkaResult result_object;
    result_object.mst_edge_ids = mst_edges.to_ids();
    result_object.mst_edges    = resolve_mst_edges(
        mst_edges,
        std::span<RefEdgeType const>{reduced.reference_edges},
        input_range,
        ctx,
        algo_params.alltoall_config
    );
    append_as_wedges(result_object.mst_edges, reduced.mst_edges);
    return result_object;
}

auto boruvka_impl(AlgoParameters const& algo_params, std::vector<WEdge>&& edges, mpi::MultithreadComm& comm)
    -> BoruvkaResult {
    auto gather_root_logger = spdlog::get("gather");
    using namespace kamping;
    using namespace kamping::measurements;
    comm.set_thread_size(algo_params.num_threads);
    timer().synchronize_and_start("make_grid_comm");
    auto const comm_ctx = make_comm_ctx(algo_params, comm.mpi_communicator());
    auto const ctx_view = comm_ctx.view();
    mpi::report_grid_dims(ctx_view);
    timer().stop_and_append();

    timer().synchronize_and_start("select_edge_width");
    // on the raw input, as the reduction never grows the id space
    bool const uses_small_edge_type =
        use_small_edge_type(algo_params.edge_width, global_max_vertex_id(edges, ctx_view.comm()));
    report_edge_width(uses_small_edge_type);
    auto const encoding = select_edge_id_encoding(algo_params.edge_id_encoding, uses_small_edge_type);
    report_edge_id_encoding(encoding);
    auto const input_range = input_vertex_range(edges, encoding);
    timer().stop_and_append();

    BoruvkaResult result_object;
    switch (algo_params.compression_level) {
        case CompressionLevel::do_not_compress: {
            result_object =
                uses_small_edge_type
                    ? run_boruvka_core<SmallWEdge, SmallWEdgeId>(
                          algo_params,
                          std::move(edges),
                          encoding,
                          input_range,
                          ctx_view
                      )
                    : run_boruvka_core<WEdge, WEdgeId>(algo_params, std::move(edges), encoding, input_range, ctx_view);
            break;
        }
        default: {
            std::abort();
        }
    }
    return result_object;
}
} // namespace

auto boruvka_debug(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) -> BoruvkaResult {
    mpi::MultithreadComm comm;
    return boruvka_impl(algo_params, std::move(edges), comm);
}
auto boruvka(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) -> std::vector<WEdge> {
    log_memory(algo_params.memory_log_level, "boruvka entry", get_max_memory_mb());
    mpi::MultithreadComm comm;
    return boruvka_impl(algo_params, std::move(edges), comm).mst_edges;
}

} // namespace kamsta
