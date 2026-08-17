#include "kamsta/utils/mpi/comm_ctx.hpp"

#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <dstl/factoring.hpp>
#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kassert/kassert.hpp>

namespace kamsta::mpi {

namespace {

/// A balanced factoring of \p nnodes into \p levels dimensions, as `dstl::dims_create` does.
auto balanced_dims(std::size_t nnodes, std::size_t levels) -> std::vector<std::size_t> {
    std::vector<int> dims(levels, 0);
    MPI_Dims_create(static_cast<int>(nnodes), static_cast<int>(levels), dims.data());
    return {dims.begin(), dims.end()};
}

/// `dstl::topology_aware` widened to \p levels dimensions: the innermost one is the compute node, the
/// preceding `levels - 1` are a balanced factoring of the node count. Falls back to a fully balanced
/// factoring when the node decomposition is ragged, which is what `dstl::topology_aware` does too.
struct node_aware_dims {
    std::size_t levels;

    auto operator()(::mpi::experimental::comm_view global) const -> std::vector<std::size_t> {
        MultithreadComm const comm{global.mpi_handle(), /*take_ownership=*/false};
        auto const            p = comm.size();
        if (levels <= 1) {
            return {p};
        }
        auto const intra = comm.split_to_shared_memory().size();
        // Require a homogeneous decomposition: every node must hold the same number of ranks.
        auto const min = comm.allreduce_single(kamping::send_buf(intra), kamping::op(kamping::ops::min<>{}));
        auto const max = comm.allreduce_single(kamping::send_buf(intra), kamping::op(kamping::ops::max<>{}));
        if (min != max || intra == 0 || p % intra != 0) {
            return dstl::dims_create{levels}(global);
        }
        auto dims = balanced_dims(p / intra, levels - 1);
        dims.push_back(intra);
        return dims;
    }
};

/// Map `GridCommMode` onto a dstl factoring strategy and build the grid.
///
/// `dims_create` (and `topology_aware`, which falls back to it on a ragged node decomposition) always
/// yields a complete factoring of the communicator size, so only the caller-provided `manual` size can
/// produce an incomplete grid — which is rejected here rather than deep inside `dstl::grid_comm`.
auto make_dstl_grid(MPI_Comm global, GridSpec const& spec) -> GridStorage::DstlGrid {
    ::mpi::experimental::comm_view const comm{global};
    auto const                           size = static_cast<std::size_t>(comm.size());
    switch (spec.mode) {
        case GridCommMode::balanced:
            return GridStorage::DstlGrid{comm, dstl::dims_create{spec.num_dims}};
        case GridCommMode::topology_aware:
            return GridStorage::DstlGrid{comm, node_aware_dims{spec.num_dims}};
        case GridCommMode::manual: {
            KASSERT(!spec.dims.empty(), "manual mode requires explicit grid dimensions", kamping::assert::light);
            auto const product =
                std::accumulate(spec.dims.begin(), spec.dims.end(), std::size_t{1}, std::multiplies<std::size_t>{});
            KASSERT(
                product == size,
                "the grid dimensions must multiply to the communicator size: only complete grids are supported",
                kamping::assert::light
            );
            return GridStorage::DstlGrid{comm, dstl::explicit_dims{spec.dims}};
        }
    }
    std::unreachable();
}

/// The block of ranks sharing this rank's coordinates in all dimensions before \p level: a contiguous
/// run of `stride(level - 1)` ranks, keyed so that the block follows the grid's row-major order.
auto split_group_comm(
    ::mpi::experimental::comm_view global, GridStorage::DstlGrid const& grid, std::size_t level, std::size_t num_threads
) -> MultithreadComm {
    auto const      stride = static_cast<int>(grid.stride(level - 1));
    auto const      rank   = global.rank();
    MPI_Comm        group  = MPI_COMM_NULL;
    MPI_Comm_split(global.mpi_handle(), rank / stride, rank % stride, &group);
    MultithreadComm comm{group, /*take_ownership=*/true};
    comm.set_thread_size(num_threads);
    return comm;
}

} // namespace

auto as_kamping_comm(::mpi::experimental::comm_view subcomm, std::size_t num_threads) -> MultithreadComm {
    MultithreadComm comm{subcomm.mpi_handle(), /*take_ownership=*/false};
    comm.set_thread_size(num_threads);
    return comm;
}

// GridStorage

GridStorage::GridStorage(MPI_Comm global, GridSpec const& spec, std::size_t num_threads)
    : grid_{make_dstl_grid(global, spec)} {
    ::mpi::experimental::comm_view const comm{global};
    auto const                           num_dims = grid_.num_dims();
    group_comms_.reserve(num_dims - 1);
    for (std::size_t level = 1; level + 1 < num_dims; ++level) {
        group_comms_.push_back(split_group_comm(comm, grid_, level, num_threads));
    }
    if (num_dims > 1) {
        group_comms_.push_back(as_kamping_comm(grid_.subcomm(num_dims - 1), num_threads));
    }
}

auto GridStorage::grid() const -> DstlGrid const& {
    return grid_;
}

auto GridStorage::group_comm(std::size_t level) const -> MultithreadComm const& {
    KASSERT(
        level >= 1 && level < grid_.num_dims(), "level 0 spans the global communicator", kamping::assert::light
    );
    return group_comms_[level - 1];
}

// CommCtx

CommCtx::CommCtx(MPI_Comm global, std::size_t num_threads, std::optional<GridSpec> const& grid_spec)
    : global_comm_{global, /*take_ownership=*/false},
      num_threads_{num_threads} {
    global_comm_.set_thread_size(num_threads);
    if (grid_spec.has_value()) {
        grid_.emplace(global, *grid_spec, num_threads);
    }
}

auto CommCtx::view() const -> CommCtxView {
    return CommCtxView{global_comm_, pool_, grid_.has_value() ? &grid_.value() : nullptr, num_threads_};
}

auto CommCtx::has_grid() const -> bool {
    return grid_.has_value();
}

// CommCtxView

CommCtxView::CommCtxView(
    MultithreadComm const& comm, kamping::v2::type_pool& pool, GridStorage const* grid, std::size_t num_threads
) noexcept
    : comm_{&comm},
      pool_{&pool},
      grid_{grid},
      num_threads_{num_threads} {}

auto CommCtxView::comm() const -> MultithreadComm const& {
    return *comm_;
}

auto CommCtxView::v2() const -> kamping::v2::comm_view_with_pool {
    return {comm_->mpi_communicator(), *pool_};
}

auto CommCtxView::pool() const -> kamping::v2::type_pool& {
    return *pool_;
}

auto CommCtxView::num_threads() const -> std::size_t {
    return num_threads_;
}

auto CommCtxView::has_grid() const -> bool {
    return grid_ != nullptr;
}

auto CommCtxView::grid() const -> GridStorage const& {
    KASSERT(has_grid(), "no grid was built for this communication context", kamping::assert::light);
    return *grid_;
}

auto CommCtxView::with_comm(MultithreadComm const& comm) const -> CommCtxView {
    return CommCtxView{comm, *pool_, /*grid=*/nullptr, num_threads_};
}

void report_grid_dims(CommCtxView ctx) {
    if (!ctx.has_grid()) {
        return;
    }
    using kamping::measurements::GlobalAggregationMode;
    std::vector<GlobalAggregationMode> const modi{GlobalAggregationMode::min, GlobalAggregationMode::max};
    auto const&                              grid = ctx.grid().grid();
    for (std::size_t i = 0; i < grid.num_dims(); ++i) {
        kamping::measurements::counter().append(
            "grid-dim-" + std::to_string(i), static_cast<std::int64_t>(grid.dim_size(i)), modi
        );
    }
}

} // namespace kamsta::mpi
