#include "kamsta/algorithms/dense_mst_algorithms/repeated_merging.hpp"

#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/augmented_edges.hpp"
#include "kamsta/algorithms/base_mst_algorithms.hpp"
#include "kamsta/algorithms/dense_mst_algorithms/detail/repeated_merging_impl.hpp"
#include "kamsta/algorithms/edge_width.hpp"
#include "kamsta/utils/memory_monitoring.hpp"
#include "kamsta/utils/mpi_utils.hpp"
#include "kamsta/utils/sorting/sorting.hpp"

namespace kamsta {
namespace {

/// Everything downstream of the edge-type choice. \p edges is augmented with global edge ids as
/// \p EdgeType and stays alive until the mst edge ids are resolved against it - unless the ids carry
/// the endpoints themselves, in which case it is dropped right away.
template <typename EdgeType>
std::vector<WEdge> run_repeated_merging(
    AlgoParameters const& algo_params,
    std::vector<WEdge>&&  edges,
    EdgeIdEncoding        encoding,
    mpi::CommCtxView      ctx
) {
    using namespace kamping::measurements;
    timer().synchronize_and_start("augment_edges");
    auto augmented_edges = make_augmented_edges<EdgeType>(edges, encoding);
    if (encoding == EdgeIdEncoding::packed_endpoints) {
        dump(std::move(edges));
    }
    log_memory(algo_params.memory_log_level, "after graph init", get_max_memory_mb());
    timer().stop_and_append();

    // establishes the invariant every round relies on: globally sorted by src, so a vertex strictly
    // inside a rank's vertex range has all of its edges on that rank
    timer().synchronize_and_start("redistribute-edges");
    augmented_edges = sorting::sort_dispatch(
        std::move(augmented_edges),
        ctx,
        SrcDstIdOrder<EdgeType>{},
        algo_params.enable_multilevel_sorting,
        algo_params.twolevel_sorting_threshold,
        algo_params.alltoall_config,
        algo_params.memory_log_level
    );
    timer().stop_and_append();

    MstEdges          mst_edges{encoding};
    std::size_t const group_size = algo_params.repeated_merging.group_size;
    KASSERT(group_size >= 2u, "a group of one rank would never fold anything");
    timer().synchronize_and_start("merging_rounds");
    for (std::size_t stride = 1u; stride < ctx.comm().size(); stride *= group_size) {
        augmented_edges = merging::merging_round(algo_params, std::move(augmented_edges), stride, mst_edges, ctx);
    }
    timer().stop_and_append();
    log_memory(algo_params.memory_log_level, "after merging rounds", get_max_memory_mb());

    timer().synchronize_and_start("base_case");
    if (ctx.comm().rank() == 0u) {
        for (auto const& edge: local_kruskal(std::span{augmented_edges})) {
            mst_edges.add(edge);
        }
    }
    dump(std::move(augmented_edges));
    timer().stop_and_append();

    timer().synchronize_and_start("resolve_mst_edges");
    auto mst = resolve_mst_edges(mst_edges, std::span<WEdge const>{edges}, ctx, algo_params.alltoall_config);
    timer().stop_and_append();
    return mst;
}

} // namespace

std::vector<WEdge> repeated_merging(AlgoParameters const& algo_params, std::vector<WEdge>&& edges) {
    using namespace kamping::measurements;
    log_memory(algo_params.memory_log_level, "repeated_merging entry", get_max_memory_mb());
    mpi::MultithreadComm comm;
    comm.set_thread_size(algo_params.num_threads);
    timer().synchronize_and_start("make_grid_comm");
    auto const comm_ctx = make_comm_ctx(algo_params, comm.mpi_communicator());
    auto const ctx      = comm_ctx.view();
    timer().stop_and_append();

    timer().synchronize_and_start("select_edge_width");
    bool const uses_small_edge_type =
        use_small_edge_type(algo_params.edge_width, global_max_vertex_id(edges, ctx.comm()));
    report_edge_width(uses_small_edge_type);
    auto const encoding = select_edge_id_encoding(algo_params.edge_id_encoding, uses_small_edge_type);
    report_edge_id_encoding(encoding);
    timer().stop_and_append();

    switch (algo_params.compression_level) {
        case CompressionLevel::do_not_compress:
            return uses_small_edge_type
                       ? run_repeated_merging<SmallWEdgeId>(algo_params, std::move(edges), encoding, ctx)
                       : run_repeated_merging<WEdgeId>(algo_params, std::move(edges), encoding, ctx);
        default:
            std::abort();
    }
}

} // namespace kamsta
