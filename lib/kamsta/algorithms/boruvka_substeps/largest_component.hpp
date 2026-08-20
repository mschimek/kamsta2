#pragma once

#include <cstdint>
#include <span>
#include <utility>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/measurements/timer.hpp>

#include "kamsta/algorithms/boruvka_substeps/component_root_computation.hpp"
#include "kamsta/definitions.hpp"
#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include "kamsta/utils/alltoall_dispatch.hpp"
#include "kamsta/utils/mpi/comm_ctx.hpp"
#include "kamsta/utils/mpi_utils.hpp"

namespace kamsta {

/// @brief A component and the number of vertices contracted into it.
struct ComponentSize {
    VId           name;
    std::uint64_t size;
};

namespace internal {

/// @brief The larger of two components, ties broken by the smaller name.
struct LargerComponent {
    auto operator()(ComponentSize const& lhs, ComponentSize const& rhs) const -> ComponentSize {
        if (lhs.size == rhs.size) {
            return lhs.name <= rhs.name ? lhs : rhs;
        }
        return lhs.size > rhs.size ? lhs : rhs;
    }
};

/// @brief The rank accumulating the counts of \p component. Hashed rather than derived from the id
/// space, so that the counts spread evenly even where the component names do not.
inline auto component_owner(VId component, std::size_t comm_size) -> PEID {
    return static_cast<PEID>(parlay::hash64(component) % comm_size);
}

/// @brief The component names of the local vertices this rank counts: its owned, non-isolated ones.
///
/// Only the smallest vertex of a range can be shared with a preceding rank, which is the one that
/// owns it, so the owned vertices are the last \c num_owned_vertices() local ids.
template <typename Graph>
auto counted_component_names(Graph const& graph, VertexRepresentatives const& vertex_representatives) {
    KASSERT(vertex_representatives.size() == graph.local_n());
    std::size_t const num_owned = graph.num_owned_vertices();
    std::size_t const first     = graph.local_n() - num_owned;

    auto names      = parlay::delayed_tabulate(num_owned, [&](std::size_t i) noexcept {
        return vertex_representatives[first + i].get_vertex_value();
    });
    auto is_counted = parlay::delayed_tabulate(num_owned, [&](std::size_t i) noexcept {
        return !vertex_representatives[first + i].is_isolated_vertex();
    });
    return parlay::pack(names, is_counted);
}

} // namespace internal

/// @brief The component the most vertices belong to, ties broken by the smaller name.
///
/// Collective. Counts every entry of \p component_names, so the caller decides which vertices
/// contribute - see the overload taking the representatives of a Boruvka round.
inline auto
largest_component(std::span<VId const> component_names, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config)
    -> ComponentSize {
    auto const comm_size = ctx.comm().size();

    kamping::measurements::timer().start("count_local_component_sizes");
    auto local_sizes = parlay::histogram_by_key<std::uint64_t>(component_names);
    kamping::measurements::timer().stop_and_append();

    auto generate = [&](std::size_t i) {
        return ComponentSize{local_sizes[i].first, local_sizes[i].second};
    };
    auto destination = [&](std::size_t i) {
        return internal::component_owner(local_sizes[i].first, comm_size);
    };
    auto [send_buf, send_counts, send_displs] =
        mpi::prepare_send_buf(local_sizes.size(), generate, destination, ctx.num_threads(), ctx.comm());

    kamping::measurements::timer().synchronize_and_start("exchange_component_sizes");
    // The counts are accumulated by name, so the recv order is irrelevant.
    auto recv_buf = dispatch_alltoallv(alltoall_config, ctx, send_buf, send_counts, send_displs);
    kamping::measurements::timer().stop_and_append();

    kamping::measurements::timer().start("reduce_component_sizes");
    auto owned_sizes = parlay::reduce_by_key(parlay::delayed_tabulate(recv_buf.size(), [&](std::size_t i) {
        return std::pair{recv_buf[i].name, recv_buf[i].size};
    }));
    auto const local_max = parlay::reduce(
        parlay::delayed_tabulate(
            owned_sizes.size(),
            [&](std::size_t i) { return ComponentSize{owned_sizes[i].first, owned_sizes[i].second}; }
        ),
        parlay::binary_op(internal::LargerComponent{}, ComponentSize{VID_UNDEFINED, 0U})
    );
    kamping::measurements::timer().stop_and_append();

    kamping::measurements::timer().synchronize_and_start("allreduce_largest_component");
    auto const global_max = ctx.comm().allreduce_single(
        kamping::send_buf(local_max),
        kamping::op(internal::LargerComponent{}, kamping::ops::commutative)
    );
    kamping::measurements::timer().stop_and_append();
    return global_max;
}

/// @brief \ref largest_component over the components of a contracted Boruvka round, counting each
/// owned, non-isolated vertex once.
///
/// Must run before \c clear_marks(), which is what the isolated ones are recognized by.
template <typename Graph>
auto largest_component(
    Graph const&                 graph,
    VertexRepresentatives const& vertex_representatives,
    mpi::CommCtxView             ctx,
    AlltoallConfig const&        alltoall_config
) -> ComponentSize {
    kamping::measurements::timer().start("collect_component_names");
    auto const component_names = internal::counted_component_names(graph, vertex_representatives);
    kamping::measurements::timer().stop_and_append();
    return largest_component(std::span<VId const>{component_names}, ctx, alltoall_config);
}

/// @brief The global number of edges incident to \p component, i.e. those whose source belongs to
/// it. Collective.
///
/// The edges of a vertex several ranks share are split between them, so summing the local counts
/// counts each edge once - unlike the vertices, which \ref counted_component_names has to filter.
template <typename Graph>
auto count_incident_edges(
    Graph const& graph, VertexRepresentatives const& vertex_representatives, VId component, mpi::CommCtxView ctx
) -> std::uint64_t {
    kamping::measurements::timer().start("count_local_incident_edges");
    auto const local_count = parlay::count_if(graph.edges(), [&](auto const& edge) {
        auto const local_id = graph.get_local_id(edge.get_src());
        return vertex_representatives[local_id].get_vertex_value() == component;
    });
    kamping::measurements::timer().stop_and_append();

    kamping::measurements::timer().synchronize_and_start("allreduce_incident_edges");
    auto const global_count = ctx.comm().allreduce_single(
        kamping::send_buf(static_cast<std::uint64_t>(local_count)),
        kamping::op(kamping::ops::plus<>{})
    );
    kamping::measurements::timer().stop_and_append();
    return global_count;
}

} // namespace kamsta
