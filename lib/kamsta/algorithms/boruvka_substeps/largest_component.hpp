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

/// @brief A component and its size - the number of vertices contracted into it, or the number of
/// edges leaving them, depending on which of the two \ref largest_component variants produced it.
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

/// @brief The edge ranges of the local vertices in CSR form: the edges of local vertex i are
/// `graph.edges()[offsets[i] .. offsets[i + 1])`, which the sources being sorted is what makes
/// contiguous. A vertex without edges gets an empty range.
template <typename Graph>
auto compute_csr_offsets(Graph const& graph) -> default_init_vector<std::size_t> {
    using EdgeType    = typename Graph::EdgeType;
    auto const& edges = graph.edges();
    KASSERT(
        std::is_sorted(
            edges.begin(),
            edges.end(),
            [](EdgeType const& lhs, EdgeType const& rhs) { return lhs.get_src() < rhs.get_src(); }
        ),
        "a csr needs the edges of a vertex to be contiguous, i.e. the edges sorted by source"
    );
    std::size_t const                num_vertices = graph.local_n();
    default_init_vector<std::size_t> offsets(num_vertices + 1U);
    parallel_for(0, num_vertices, [&](std::size_t i) {
        VId const  vertex = graph.get_global_id(static_cast<LocalVId>(i));
        auto const it     = std::lower_bound(edges.begin(), edges.end(), vertex, [](EdgeType const& edge, VId v) {
            return edge.get_src() < v;
        });
        offsets[i]        = static_cast<std::size_t>(it - edges.begin());
    });
    offsets[num_vertices] = edges.size();
    return offsets;
}

/// @brief The globally largest of the components counted by \p local_counts, a sequence of
/// (name, count) pairs holding each name at most once. Collective.
template <typename LocalCounts>
auto largest_by_count(LocalCounts const& local_counts, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config)
    -> ComponentSize {
    auto const comm_size = ctx.comm().size();

    auto generate = [&](std::size_t i) {
        return ComponentSize{local_counts[i].first, local_counts[i].second};
    };
    auto destination = [&](std::size_t i) {
        return component_owner(local_counts[i].first, comm_size);
    };
    auto [send_buf, send_counts, send_displs] =
        mpi::prepare_send_buf(local_counts.size(), generate, destination, ctx.num_threads(), ctx.comm());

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

/// @brief The component names of the local vertices paired with their degree, skipping the vertices
/// without edges - which the isolated ones are, so they need no filtering of their own.
///
/// Unlike \ref counted_component_names this counts through every local vertex: the edges of a vertex
/// several ranks share are split between them, so each rank contributes the part it holds.
template <typename Graph>
auto local_component_degrees(Graph const& graph, VertexRepresentatives const& vertex_representatives) {
    KASSERT(vertex_representatives.size() == graph.local_n());
    auto const  offsets      = compute_csr_offsets(graph);
    std::size_t num_vertices = graph.local_n();

    auto degrees     = parlay::delayed_tabulate(num_vertices, [&](std::size_t i) noexcept {
        return std::pair{
            vertex_representatives[i].get_vertex_value(),
            static_cast<std::uint64_t>(offsets[i + 1U] - offsets[i])
        };
    });
    auto has_edges = parlay::delayed_tabulate(num_vertices, [&](std::size_t i) noexcept {
        return offsets[i + 1U] != offsets[i];
    });
    return parlay::reduce_by_key(parlay::pack(degrees, has_edges));
}

} // namespace internal

/// @brief The component the most vertices belong to, ties broken by the smaller name.
///
/// Collective. Counts every entry of \p component_names, so the caller decides which vertices
/// contribute - see the overload taking the representatives of a Boruvka round.
inline auto
largest_component(std::span<VId const> component_names, mpi::CommCtxView ctx, AlltoallConfig const& alltoall_config)
    -> ComponentSize {
    kamping::measurements::timer().start("count_local_component_sizes");
    auto const local_sizes = parlay::histogram_by_key<std::uint64_t>(component_names);
    kamping::measurements::timer().stop_and_append();
    return internal::largest_by_count(local_sizes, ctx, alltoall_config);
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

/// @brief The counterpart of \ref largest_component weighing a component by the number of edges
/// leaving it rather than by the number of vertices in it, i.e. by the edges (u, v) whose source u
/// belongs to it. Collective, and the returned size counts edges.
///
/// Goes through a csr of the local edges, so they have to be sorted by source. Must run before
/// \c clear_marks() just like \ref largest_component.
template <typename Graph>
auto largest_component_by_degree(
    Graph const&                 graph,
    VertexRepresentatives const& vertex_representatives,
    mpi::CommCtxView             ctx,
    AlltoallConfig const&        alltoall_config
) -> ComponentSize {
    kamping::measurements::timer().start("collect_component_degrees");
    auto const local_degrees = internal::local_component_degrees(graph, vertex_representatives);
    kamping::measurements::timer().stop_and_append();
    return internal::largest_by_count(local_degrees, ctx, alltoall_config);
}

/// @brief The global number of edges incident to \p component, i.e. those whose source belongs to
/// it. Collective.
///
/// The edges of a vertex several ranks share are split between them, so summing the local counts
/// counts each edge once - unlike the vertices, which \ref internal::counted_component_names has to
/// filter.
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
