#include "kamsta/utils/mpi/comm_ctx.hpp"

#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <dstl/factoring.hpp>
#include <kamping/measurements/counter.hpp>
#include <kassert/kassert.hpp>

namespace kamsta::mpi {

namespace {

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
            return GridStorage::DstlGrid{comm, dstl::dims_create{2}};
        case GridCommMode::topology_aware:
            return GridStorage::DstlGrid{comm, dstl::topology_aware{}};
        case GridCommMode::manual: {
            if (!spec.dims.empty()) {
                auto const product = std::accumulate(
                    spec.dims.begin(), spec.dims.end(), std::size_t{1}, std::multiplies<std::size_t>{}
                );
                KASSERT(
                    product == size,
                    "the grid dimensions must multiply to the communicator size: only complete grids are supported",
                    kamping::assert::light
                );
                return GridStorage::DstlGrid{comm, dstl::explicit_dims{spec.dims}};
            }
            std::size_t const ranks_per_compute_node = spec.innermost_communicator_size;
            KASSERT(
                ranks_per_compute_node > 0 && size % ranks_per_compute_node == 0,
                "innermost_communicator_size must divide the communicator size: only complete grids are supported",
                kamping::assert::light
            );
            std::vector<std::size_t> const dims{size / ranks_per_compute_node, ranks_per_compute_node};
            return GridStorage::DstlGrid{comm, dstl::explicit_dims{dims}};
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
    : grid_{make_dstl_grid(global, spec)},
      inter_node_comm_{as_kamping_comm(grid_.subcomm(0), num_threads)},
      intra_node_comm_{as_kamping_comm(grid_.subcomm(grid_.num_dims() - 1), num_threads)} {
    ::mpi::experimental::comm_view const comm{global};
    for (std::size_t level = 1; level + 1 < grid_.num_dims(); ++level) {
        inner_group_comms_.push_back(split_group_comm(comm, grid_, level, num_threads));
    }
}

auto GridStorage::grid() const -> DstlGrid const& {
    return grid_;
}

auto GridStorage::inter_node_comm() const -> MultithreadComm const& {
    return inter_node_comm_;
}

auto GridStorage::intra_node_comm() const -> MultithreadComm const& {
    return intra_node_comm_;
}

auto GridStorage::ranks_per_compute_node() const -> std::size_t {
    return grid_.dim_size(grid_.num_dims() - 1);
}

auto GridStorage::num_inter_node_comms() const -> std::size_t {
    return grid_.dim_size(0);
}

auto GridStorage::group_comm(std::size_t level) const -> MultithreadComm const& {
    KASSERT(
        level >= 1 && level < grid_.num_dims(), "level 0 spans the global communicator", kamping::assert::light
    );
    return level + 1 == grid_.num_dims() ? intra_node_comm_ : inner_group_comms_[level - 1];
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

auto CommCtxView::inter_node() const -> CommCtxView {
    return CommCtxView{grid().inter_node_comm(), *pool_, /*grid=*/nullptr, num_threads_};
}

auto CommCtxView::intra_node() const -> CommCtxView {
    return CommCtxView{grid().intra_node_comm(), *pool_, /*grid=*/nullptr, num_threads_};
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
    kamping::measurements::counter().append(
        "intra-comm-size", static_cast<std::int64_t>(ctx.grid().intra_node_comm().size()), modi
    );
}

} // namespace kamsta::mpi
