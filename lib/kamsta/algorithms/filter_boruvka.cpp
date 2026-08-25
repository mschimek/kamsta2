#include <vector>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/augmented_edges.hpp"
#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/filter_boruvka_core.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"

namespace kamsta {

namespace {

/// Everything downstream of the edge-type choice: \p reduced_edges are augmented with global edge
/// ids as \p EdgeType, run through filter-Boruvka, and the result resolved back to `WEdge`s. With
/// packed edge ids the mst edges describe themselves, so \p reduced_edges is dropped right away.
///
/// TODO store reduced_edges in a compressed format while positional ids keep it alive.
template <typename EdgeType, typename RefEdgeType>
auto run_filter_boruvka_core(
    AlgoParameters const&            algo_params,
    default_init_vector<RefEdgeType> reduced_edges,
    EdgeIdEncoding                   encoding,
    mpi::CommCtxView                 ctx
) -> BoruvkaResult {
    using namespace kamping::measurements;
    timer().synchronize_and_start("input_compression");
    counter().add("edges_after_discard", static_cast<std::int64_t>(reduced_edges.size()));
    auto augmented_edges = make_augmented_edges<EdgeType>(reduced_edges, encoding);
    if (encoding == EdgeIdEncoding::packed_endpoints) {
        dump(std::move(reduced_edges));
    }
    timer().stop_and_append();

    timer().synchronize_and_start("filter_boruvka_core");
    MstEdges mst_edges =
        internal::filter_boruvka_core(algo_params, std::move(augmented_edges), MstEdges{encoding}, ctx);
    timer().stop_and_append();

    BoruvkaResult result_object;
    result_object.mst_edge_ids = mst_edges.to_ids();
    result_object.mst_edges =
        resolve_mst_edges(mst_edges, std::span<RefEdgeType const>{reduced_edges}, ctx, algo_params.alltoall_config);
    return result_object;
}

template <typename RefEdgeType, typename EdgeType>
auto convert_and_run_filter_boruvka_core(
    AlgoParameters const&  algo_params,
    std::span<WEdge const> remaining_edges,
    std::vector<WEdge>&    edges,
    EdgeIdEncoding         encoding,
    mpi::CommCtxView       ctx
) -> BoruvkaResult {
    using namespace kamping::measurements;
    timer().synchronize_and_start("local_converting");
    default_init_vector<RefEdgeType> reduced_edges(remaining_edges.size());
    parallel_for(0u, reduced_edges.size(), [&](std::size_t i) {
        auto const& edge = remaining_edges[i];
        reduced_edges[i].set_src(edge.get_src());
        reduced_edges[i].set_dst(edge.get_dst());
        reduced_edges[i].set_weight(edge.get_weight());
    });
    edges.clear();
    dump(std::move(edges));
    timer().stop_and_append();

    return run_filter_boruvka_core<EdgeType>(algo_params, std::move(reduced_edges), encoding, ctx);
}

BoruvkaResult
filter_boruvka_setup(AlgoParameters const& algo_params, std::vector<WEdge>&& edges, mpi::MultithreadComm& comm) {
    using namespace kamping;
    using namespace kamping::measurements;
    comm.set_thread_size(algo_params.num_threads);
    timer().synchronize_and_start("make_grid_comm");
    auto const comm_ctx = make_comm_ctx(algo_params, comm.mpi_communicator());
    auto const ctx      = comm_ctx.view();
    mpi::report_grid_dims(ctx);
    timer().stop_and_append();

    timer().synchronize_and_start("local_graph_reduction");
    // the input edges are reduced in place, only the returned prefix remains
    auto [remaining_edges, mst_edges] = preprocessing_inplace(algo_params, std::span{edges}, ctx);
    timer().stop_and_append();

    timer().synchronize_and_start("select_edge_width");
    bool const uses_small_edge_type =
        use_small_edge_type(algo_params.edge_width, global_max_vertex_id(remaining_edges, ctx.comm()));
    report_edge_width(uses_small_edge_type);
    auto const encoding = select_edge_id_encoding(algo_params.edge_id_encoding, uses_small_edge_type);
    report_edge_id_encoding(encoding);
    timer().stop_and_append();

    BoruvkaResult result_object;
    switch (algo_params.compression_level) {
        case CompressionLevel::do_not_compress: {
            std::span<WEdge const> const input{remaining_edges};
            result_object =
                uses_small_edge_type
                    ? convert_and_run_filter_boruvka_core<SmallWEdge, SmallWEdgeId>(
                          algo_params,
                          input,
                          edges,
                          encoding,
                          ctx
                      )
                    : convert_and_run_filter_boruvka_core<WEdge, WEdgeId>(algo_params, input, edges, encoding, ctx);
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
