#include <vector>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/filter_boruvka_core.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"

namespace kamsta {

namespace {

/// Everything downstream of the edge-type choice: \p reduced_edges are augmented with global edge
/// ids as \p EdgeType, run through filter-Boruvka, and the resulting ids resolved back to `WEdge`s.
template <typename EdgeType>
auto run_filter_boruvka_core(
    AlgoParameters const& algo_params, default_init_vector<WEdge> reduced_edges, mpi::CommCtxView ctx
) -> BoruvkaResult {
    using namespace kamping::measurements;
    timer().synchronize_and_start("input_compression");
    counter().add("edges_after_discard", static_cast<std::int64_t>(reduced_edges.size()));
    UncompressedGraph<WEdge, EdgeType> input_data(reduced_edges);
    dump(std::move(reduced_edges));
    timer().stop_and_append();

    timer().synchronize_and_start("filter_boruvka_core");
    default_init_vector<GlobalEdgeId> mst_edge_ids;
    mst_edge_ids =
        internal::filter_boruvka_core(algo_params, input_data.get_wedges_with_id(), std::move(mst_edge_ids), ctx);
    timer().stop_and_append();

    auto          input_edges = input_data.extract_wedges();
    BoruvkaResult result_object;
    result_object.mst_edges = RedistributeMstEdges{ctx, algo_params.alltoall_config}.execute(
        std::span<WEdge const>{input_edges},
        std::span<GlobalEdgeId const>{mst_edge_ids}
    );
    result_object.mst_edge_ids = std::move(mst_edge_ids);
    return result_object;
}

BoruvkaResult
filter_boruvka_setup(AlgoParameters const& algo_params, std::vector<WEdge>&& edges, mpi::MultithreadComm& comm) {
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

    timer().synchronize_and_start("local_graph_reduction");
    // the input edges are reduced in place, only the returned prefix remains
    auto [remaining_edges, mst_edges] = preprocessing_inplace(algo_params, std::span{edges}, ctx);
    timer().stop_and_append();

    // only the reduced edges have to be converted into the container the following phases work on
    timer().synchronize_and_start("local_converting");
    default_init_vector<WEdge> reduced_edges(remaining_edges.size());
    parallel_for(0u, reduced_edges.size(), [&](std::size_t i) { reduced_edges[i] = remaining_edges[i]; });
    edges.clear();
    dump(std::move(edges));
    timer().stop_and_append();

    timer().synchronize_and_start("select_edge_width");
    bool const uses_small_edge_type =
        use_small_edge_type(algo_params.edge_width, global_max_vertex_id(reduced_edges, ctx.comm()));
    report_edge_width(uses_small_edge_type);
    timer().stop_and_append();

    BoruvkaResult result_object;
    switch (algo_params.compression_level) {
        case CompressionLevel::do_not_compress: {
            result_object = uses_small_edge_type
                                ? run_filter_boruvka_core<SmallWEdgeId>(algo_params, std::move(reduced_edges), ctx)
                                : run_filter_boruvka_core<WEdgeId>(algo_params, std::move(reduced_edges), ctx);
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
