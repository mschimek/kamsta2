#pragma once

#include <memory>

#include "kamsta/algorithms/tree_rooting/tree_rooting.hpp"
#include "kamsta/utils/indexed_data.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {

template <typename T>
class DistributedArray;

class ParentArray {
public:
    using IndexedVId                                   = IndexValue<VId>;
    ParentArray(ParentArray const&)                    = delete;
    auto operator=(ParentArray const&) -> ParentArray& = delete;
    ParentArray(
        tree_rooting::TreeRootingConfig config,
        AlltoallConfig                  alltoall_config,
        mpi::CommCtxView                ctx,
        std::size_t                     n
    );
    ParentArray(
        tree_rooting::TreeRootingConfig     config,
        AlltoallConfig                      alltoall_config,
        mpi::CommCtxView                    ctx,
        std::span<IndexValue<std::uint8_t>> isolated_vertices,
        std::size_t                         n
    );
    ~ParentArray();
    ParentArray(ParentArray&&) noexcept;
    auto operator=(ParentArray&&) noexcept -> ParentArray&;

    auto               get_local_array() -> default_init_vector<VId>&;
    [[nodiscard]] auto get_parents(std::span<VId const> vertices) const -> default_init_vector<IndexedVId>;
    void               update(std::span<IndexedVId const> new_parents);
    void               shortcut();
    [[nodiscard]] auto global_num_vertices() const -> std::size_t;
    [[nodiscard]] auto global_num_isolated_vertices() const -> std::size_t;

private:
    mpi::CommCtxView                                   ctx_;
    std::unique_ptr<DistributedArray<VId>>             parents_;
    std::unique_ptr<DistributedArray<std::uint8_t>>    is_isolated_;
    tree_rooting::TreeRootingConfig                    tree_rooting_config_;
    AlltoallConfig                                     alltoall_config_;
};
} // namespace kamsta
