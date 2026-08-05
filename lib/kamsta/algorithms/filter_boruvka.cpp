#include <vector>

#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/misc.hpp"
#include "kamsta/algorithms/detail/filter_boruvka_impl.hpp"
#include "kamsta/algorithms/local_preprocessing/dispatcher.hpp"
#include "kamsta/algorithms/mst_algorithms.hpp"
#include "kamsta/datastructures/compression/uncompressed_graph_data.hpp"

namespace kamsta {

namespace {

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
            mst_edge_ids = internal::filter_boruvka_impl(
                algo_params,
                input_data.get_wedges_with_id(),
                std::move(mst_edge_ids),
                ctx
            );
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
