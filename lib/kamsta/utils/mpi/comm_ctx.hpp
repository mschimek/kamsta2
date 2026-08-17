#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <dstl/grid_comm.hpp>
#include <dstl/tags.hpp>
#include <kamping/communicator.hpp>
#include <kamping/v2/comm_view_with_pool.hpp>
#include <kamping/v2/type_pool.hpp>
#include <mpi.h>

#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta::mpi {

/// @brief How the process grid is factored, see \ref GridSpec.
///
/// Lives here rather than next to `AlgoParameters` so that this header does not have to include
/// `algorithms/parameters.hpp` — which would close an include cycle through `alltoall_dispatch.hpp`.
enum class GridCommMode : std::uint8_t { topology_aware, balanced, manual };

/// @brief Request to build a process grid over the global communicator.
struct GridSpec {
    GridCommMode mode = GridCommMode::topology_aware;
    /// Ranks per compute node, i.e. the size of the innermost (stride-1) dimension. Only read for
    /// `GridCommMode::manual`, where it must divide the communicator size.
    std::size_t innermost_communicator_size = 1;
    /// One size per grid level, outermost first. Only read for `GridCommMode::manual`, where it takes
    /// precedence over `innermost_communicator_size`; its product must equal the communicator size.
    std::vector<std::size_t> dims;
};

/// @brief A process grid plus its two dimensions exposed as KaMPIng (v1) communicators.
///
/// `dstl::grid_comm` is row-major with `stride(k - 1) == 1`, so with `dims = {num_inter_node_comms,
/// ranks_per_compute_node}` the two dimensions are:
///   * `subcomm(0)` — stride `ranks_per_compute_node` — the strided *inter*-node group
///     `{r % k, r % k + k, ...}`, one rank per compute node;
///   * `subcomm(1)` — stride 1 — the consecutive *intra*-node group `[k * i, k * i + k)`.
///
/// `GridCommMode::manual` may request more than two dimensions; the two exposed below are then the
/// first and the last one, and the intermediate dimensions are only seen by the grid alltoallv.
///
/// The `dstl::grid_comm` owns the sub-communicator handles; the KaMPIng wrappers below borrow them.
/// Only *complete* grids are supported — `dstl::grid_comm` rejects ragged grids at construction.
class GridStorage {
public:
    using DstlGrid = dstl::grid_comm<dstl::execution_policy::par>;

    GridStorage(MPI_Comm global, GridSpec const& spec, std::size_t num_threads);

    GridStorage(GridStorage const&)                    = delete;
    auto operator=(GridStorage const&) -> GridStorage& = delete;
    GridStorage(GridStorage&&)                         = default;
    auto operator=(GridStorage&&) -> GridStorage&      = default;
    ~GridStorage()                                     = default;

    [[nodiscard]] auto grid() const -> DstlGrid const&;
    [[nodiscard]] auto inter_node_comm() const -> MultithreadComm const&;
    [[nodiscard]] auto intra_node_comm() const -> MultithreadComm const&;
    [[nodiscard]] auto ranks_per_compute_node() const -> std::size_t;
    [[nodiscard]] auto num_inter_node_comms() const -> std::size_t;

    /// @brief The ranks sharing this rank's coordinates in all dimensions before \p level, i.e. those
    /// still holding the same key range when a multi-level sort reaches that level, and therefore the
    /// communicator its splitters have to be agreed on.
    ///
    /// A block of `stride(level - 1)` ranks. Only the intermediate levels get a communicator of their
    /// own: level 0 spans everything, and the last level's block is exactly `subcomm(num_dims() - 1)`,
    /// i.e. `intra_node_comm()`.
    /// @pre `level >= 1 && level < num_dims()`
    [[nodiscard]] auto group_comm(std::size_t level) const -> MultithreadComm const&;

private:
    DstlGrid        grid_;
    MultithreadComm inter_node_comm_;
    MultithreadComm intra_node_comm_;
    /// The blocks of levels `1 .. num_dims() - 2`, in that order. Empty unless the grid has more than
    /// two dimensions — the outer and innermost levels are already covered.
    std::vector<MultithreadComm> inner_group_comms_;
};

class CommCtxView;

/// @brief Owns everything a call site needs in order to communicate.
///
/// Built once per algorithm entry point and then only ever handed out as a \ref CommCtxView.
///
/// The KaMPIng v1 communicator is a *non-owning* wrapper over \p global, so constructing one is cheap
/// and the caller keeps ownership of the handle.
class CommCtx {
public:
    /// @param global      The global communicator. Not owned; must outlive this object.
    /// @param num_threads Thread count used by the multi-threaded packing helpers.
    /// @param grid_spec   If set, a process grid is built over \p global.
    CommCtx(MPI_Comm global, std::size_t num_threads, std::optional<GridSpec> const& grid_spec);

    // Immovable: a `CommCtxView` points into the members below, so moving would dangle every view
    // taken so far. Returning one by value still works via guaranteed copy elision.
    CommCtx(CommCtx const&)                    = delete;
    auto operator=(CommCtx const&) -> CommCtx& = delete;
    CommCtx(CommCtx&&)                         = delete;
    auto operator=(CommCtx&&) -> CommCtx&      = delete;
    ~CommCtx()                                 = default;

    [[nodiscard]] auto view() const -> CommCtxView;
    [[nodiscard]] auto has_grid() const -> bool;

private:
    friend class CommCtxView;

    MultithreadComm global_comm_;
    /// Mutable through a const `CommCtx`: registering a datatype is a cache fill, not a state change
    /// the caller observes. Mirrors `kamping::v2::comm_view_with_pool::pool()`.
    mutable kamping::v2::type_pool pool_;
    std::size_t                    num_threads_;
    std::optional<GridStorage>     grid_;
};

/// @brief Non-owning view of a \ref CommCtx — three pointers and a thread count.
///
/// Cheap to copy: pass it **by value**, like `kamping::v2::comm_view_with_pool`. The referenced
/// `CommCtx` must outlive every view taken from it.
class CommCtxView {
public:
    /// The KaMPIng v1 communicator, for everything that is not a grid alltoallv.
    [[nodiscard]] auto comm() const -> MultithreadComm const&;
    /// The KaMPIng v2 entry point: communicator plus the datatype pool.
    [[nodiscard]] auto v2() const -> kamping::v2::comm_view_with_pool;
    [[nodiscard]] auto pool() const -> kamping::v2::type_pool&;
    [[nodiscard]] auto num_threads() const -> std::size_t;

    [[nodiscard]] auto has_grid() const -> bool;
    /// @pre `has_grid()`
    [[nodiscard]] auto grid() const -> GridStorage const&;

    /// @brief Views narrowed to one dimension of the grid.
    ///
    /// These deliberately carry **no** grid: the multi-level sample sort's exchange on such a
    /// communicator already *is* one dimension of the grid routing, so routing it again would be wrong.
    /// @pre `has_grid()`
    [[nodiscard]] auto inter_node() const -> CommCtxView;
    /// @copydoc inter_node
    [[nodiscard]] auto intra_node() const -> CommCtxView;

    /// @brief This view with \p comm swapped in, sharing the datatype pool and thread count and
    /// carrying no grid. \p comm must outlive the returned view.
    [[nodiscard]] auto with_comm(MultithreadComm const& comm) const -> CommCtxView;

private:
    friend class CommCtx;

    CommCtxView(
        MultithreadComm const&  comm,
        kamping::v2::type_pool& pool,
        GridStorage const*      grid,
        std::size_t             num_threads
    ) noexcept;

    MultithreadComm const*  comm_;
    kamping::v2::type_pool* pool_;
    GridStorage const*      grid_;
    std::size_t             num_threads_;
};

/// @brief Wrap a communicator handle as a KaMPIng communicator with \p num_threads threads, so that
/// the packing helpers can be called with it. Does not take ownership: \p comm must outlive the result.
auto as_kamping_comm(::mpi::experimental::comm_view comm, std::size_t num_threads) -> MultithreadComm;

/// @brief Appends the grid's shape to the counters: one `grid-dim-<i>` per level, outermost first,
/// plus `intra-comm-size` for the innermost one. A no-op when no grid was built.
void report_grid_dims(CommCtxView ctx);

} // namespace kamsta::mpi
