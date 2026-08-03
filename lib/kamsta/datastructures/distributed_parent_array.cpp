#include "kamsta/datastructures/distributed_parent_array.hpp"

#include <cstddef>
#include <ranges>
#include <span>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/counter.hpp>
#include <kamping/measurements/timer.hpp>
#include <kassert/kassert.hpp>
#include <spdlog/spdlog.h>

#include "kamsta/algorithms/tree_rooting/tree_rooting.hpp"
#include "kamsta/datastructures/distributed_array.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include "kamsta/utils/measurements.hpp"
#include "kamsta/utils/parallelism.hpp"
#include "kamsta/utils/utils.hpp"

namespace kamsta {
namespace {
template <typename T>
T set_MSB(T t) {
    static_assert(std::is_integral_v<T>);
    static_assert(std::is_unsigned_v<T>);
    constexpr T zero             = 0u;
    constexpr T ones             = ~zero;
    constexpr T all_ones_but_MSB = ones >> 1;
    constexpr T only_MSB_set     = ~all_ones_but_MSB;
    return t | only_MSB_set;
}

template <typename T>
T reset_MSB(T t) {
    static_assert(std::is_integral_v<T>);
    static_assert(std::is_unsigned_v<T>);
    constexpr T zero             = 0u;
    constexpr T ones             = ~zero;
    constexpr T all_ones_but_MSB = ones >> 1;
    return t & all_ones_but_MSB;
}

template <typename T>
bool is_MSB_set(T t) {
    static_assert(std::is_integral_v<T>);
    static_assert(std::is_unsigned_v<T>);
    constexpr T zero             = 0u;
    constexpr T ones             = ~zero;
    constexpr T all_ones_but_MSB = ones >> 1;
    constexpr T only_MSB_set     = ~all_ones_but_MSB;
    return (t & only_MSB_set) != static_cast<T>(0);
}

void mark_as_root(VId& v) {
    v = set_MSB(v);
}
bool is_root(VId const& v) {
    return is_MSB_set(v);
}
void reset_mark(VId& v) {
    v = reset_MSB(v);
}

struct VertexParent {
    VId vertex;
    VId parent;
};
} // namespace

ParentArray::ParentArray(
    tree_rooting::TreeRootingConfig config, AlltoallConfig alltoall_config, mpi::CommCtxView ctx, std::size_t n
)
    : ctx_{ctx},
      parents_{std::make_unique<DistributedArray<VId>>(
          n, [&](std::size_t i, std::size_t begin) { return i + begin; }, ctx, alltoall_config
      )},
      is_isolated_{std::make_unique<DistributedArray<std::uint8_t>>(
          n, [&](std::size_t /*i*/, std::size_t /*begin*/) { return false; }, ctx, alltoall_config
      )},
      tree_rooting_config_{config},
      alltoall_config_{alltoall_config} {}

ParentArray::ParentArray(
    tree_rooting::TreeRootingConfig     config,
    AlltoallConfig                      alltoall_config,
    mpi::CommCtxView                    ctx,
    std::span<IndexValue<std::uint8_t>> isolated_vertices,
    std::size_t                         n
)
    : ParentArray(config, alltoall_config, ctx, n) {
    is_isolated_->set_values(isolated_vertices);
}

ParentArray::~ParentArray()                                         = default;
ParentArray::ParentArray(ParentArray&&) noexcept                    = default;
auto ParentArray::operator=(ParentArray&&) noexcept -> ParentArray& = default;

auto ParentArray::global_num_vertices() const -> std::size_t {
    VId const begin = parents_->begin();
    VId const end   = parents_->end();

    std::size_t num_roots = parlay::count_if(parlay::iota(end - begin), [&](VId local_idx) {
        VId        global_idx  = begin + local_idx;
        bool const is_root     = parents_->get_local_value(global_idx) == global_idx;
        bool const is_isolated = is_isolated_->get_local_value(global_idx);
        return is_root && !is_isolated;
    });
    return ctx_.comm().allreduce_single(kamping::send_buf(num_roots), kamping::op(std::plus<>{}));
}

auto ParentArray::global_num_isolated_vertices() const -> std::size_t {
    VId const begin = parents_->begin();
    VId const end   = parents_->end();

    std::size_t num_isolated_vertices = parlay::count_if(parlay::iota(end - begin), [&](VId local_idx) {
        VId        global_idx  = begin + local_idx;
        bool const is_isolated = is_isolated_->get_local_value(global_idx);
        return is_isolated;
    });
    return ctx_.comm().allreduce_single(kamping::send_buf(num_isolated_vertices), kamping::op(std::plus<>{}));
}

auto ParentArray::get_parents(std::span<VId const> vertices) const -> default_init_vector<IndexValue<VId>> {
    return parents_->get_values(vertices);
}
auto ParentArray::get_local_array() -> default_init_vector<VId>& {
    return parents_->get_local_array();
}
void ParentArray::update(std::span<IndexedVId const> new_parents) {
    parents_->set_values(new_parents);
}
void ParentArray::shortcut() {
    KASSERT(parents_->global_size() < (std::numeric_limits<VId>::max() >> 2), "Bit twiddling ...");
    tree_rooting::pointer_jumping(tree_rooting_config_, alltoall_config_, parents_->get_local_array(), ctx_);
}
} // namespace kamsta
