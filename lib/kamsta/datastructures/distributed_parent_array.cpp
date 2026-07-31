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

auto generate_requests(DistributedArray<VId, mpi::MultithreadComm>& array) {
    auto const& local_array = array.get_local_array();
    auto        is_not_root =
        parlay::delayed_tabulate(local_array.size(), [&](std::size_t i) { return !is_root(local_array[i]); });
    auto                              non_roots = pack_index(is_not_root);
    default_init_vector<VertexParent> requests(non_roots.size());
    parallel_for(0ull, non_roots.size(), [&](std::size_t i) {
        requests[i].vertex = non_roots[i] + array.begin();
        requests[i].parent = local_array[non_roots[i]];
        reset_mark(requests[i].parent);
    });
    return requests;
}

void mark_roots(DistributedArray<VId, mpi::MultithreadComm>& array) {
    auto& local_array = array.get_local_array();
    parallel_for(0ull, local_array.size(), [&](std::size_t i) {
        if (local_array[i] == i + array.begin()) {
            mark_as_root(local_array[i]);
        }
    });
}

void reset_root_marks(DistributedArray<VId, mpi::MultithreadComm>& array) {
    auto& local_array = array.get_local_array();
    parallel_for(0ULL, local_array.size(), [&](std::size_t i) { reset_mark(local_array[i]); });
}

std::span<VertexParent> update_requests(std::span<VertexParent> prev_requests, std::span<VertexParent> replies) {
    auto unfinished_requests = parlay::filter(replies, [&](VertexParent const& req) { return !is_root(req.parent); });
    parallel_for(0, unfinished_requests.size(), [&](std::size_t i) { prev_requests[i] = unfinished_requests[i]; });
    return prev_requests.subspan(0, unfinished_requests.size());
}

auto jump(DistributedArray<VId, mpi::MultithreadComm>& array, std::span<VertexParent> requests)
    -> std::span<VertexParent> {
    auto extract_parent = [](VertexParent const& req) {
        return req.parent;
    };
    auto construct_reply = [](VertexParent const& req, VId const& value) {
        VertexParent reply;
        reply.vertex = req.vertex;
        reply.parent = value;
        return reply;
    };
    auto replies = array.get_values(requests | std::ranges::views::as_const, extract_parent, construct_reply);
    // update parent with grandparent in distributed array
    parallel_for(0, replies.size(), [&](std::size_t i) {
        auto const& [vertex, grandparent] = replies[i];
        array.get_local_value(vertex)     = grandparent;
    });
    return update_requests(requests, replies);
}

void pointer_jumping(DistributedArray<VId, mpi::MultithreadComm>& array, mpi::MultithreadComm const& comm) {
    using namespace kamping;
    using namespace kamping::measurements;

    timer().synchronize_and_start("pointer-jumping-mark-roots");
    mark_roots(array);
    timer().stop_and_append();
    timer().synchronize_and_start("pointer-jumping-generate-requests");
    auto requests = generate_requests(array);
    timer().stop_and_append();
    std::span<VertexParent> requests_view = requests;
    do {
        counter().append(
            "parent-array-pointer-jumping-requests",
            static_cast<std::int64_t>(requests_view.size()),
            kamsta::measurements::min_max_sum_agg_ops()
        );
        timer().synchronize_and_start("pointer-jumping-jump");
        requests_view = jump(array, requests_view);
        timer().stop_and_append();
    } while (comm.allreduce_single(send_buf(requests_view.size()), kamping::op(kamping::ops::max<>())) > 0ull);
    reset_root_marks(array);
}
} // namespace

ParentArray::ParentArray(
    tree_rooting::TreeRootingConfig config,
    AlltoallConfig                  alltoall_config,
    Communicator const&             comm,
    std::size_t                     n
)
    : comm_{&comm},
      parents_{std::make_unique<DistributedArray<VId, typename Communicator::GlobalCommunicator>>(
          n, [&](std::size_t i, std::size_t begin) { return i + begin; }, comm_->global_comm(), alltoall_config
      )},
      is_isolated_{std::make_unique<DistributedArray<std::uint8_t, typename Communicator::GlobalCommunicator>>(
          n, [&](std::size_t /*i*/, std::size_t /*begin*/) { return false; }, comm_->global_comm(), alltoall_config
      )},
      tree_rooting_config_{config},
      alltoall_config_{alltoall_config} {}

ParentArray::ParentArray(
    tree_rooting::TreeRootingConfig     config,
    AlltoallConfig                      alltoall_config,
    Communicator const&                 comm,
    std::span<IndexValue<std::uint8_t>> isolated_vertices,
    std::size_t                         n
)
    : ParentArray(config, alltoall_config, comm, n) {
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
    return comm_->global_comm().allreduce_single(kamping::send_buf(num_roots), kamping::op(std::plus<>{}));
}

auto ParentArray::global_num_isolated_vertices() const -> std::size_t {
    VId const begin = parents_->begin();
    VId const end   = parents_->end();

    std::size_t num_isolated_vertices = parlay::count_if(parlay::iota(end - begin), [&](VId local_idx) {
        VId        global_idx  = begin + local_idx;
        bool const is_isolated = is_isolated_->get_local_value(global_idx);
        return is_isolated;
    });
    return comm_->global_comm().allreduce_single(kamping::send_buf(num_isolated_vertices), kamping::op(std::plus<>{}));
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
    tree_rooting::pointer_jumping(
        tree_rooting_config_,
        alltoall_config_,
        parents_->get_local_array(),
        comm_->global_comm()
    );
}
} // namespace kamsta
