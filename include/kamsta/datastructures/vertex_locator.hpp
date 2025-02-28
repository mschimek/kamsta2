#pragma once

#include <algorithm>
#include <numeric>

#include <kamping/collectives/allgather.hpp>

#include "kamsta/definitions.hpp"

namespace kamsta {
/**
 * Each PE is responsible for a range of globally (sorted) edges (v, u).
 * Note that the edges incident to a vertex v might be split over multiple PEs (this is especially the case if v is a
 * high-degree vertex).
 * This Vertex Locator returns the rank of the PE to which a requested edge (v, u) belongs
 */
class VertexLocator {
    struct MaxEdgePe {
        MaxEdgePe() noexcept = default;
        MaxEdgePe(Edge edge_param, PEID pe_param) noexcept : edge{edge_param}, pe{pe_param} {};
        Edge edge{VID_UNDEFINED, VID_UNDEFINED};
        PEID pe;
    };

public:
    VertexLocator() = default;
    VertexLocator(Edge const max_edge, kamping::Communicator<> const& comm) {
        MaxEdgePe max_edge_pe{max_edge, comm.rank_signed()};
        max_edges     = comm.allgather(kamping::send_buf(max_edge_pe));
        auto const it = std::remove_if(max_edges.begin(), max_edges.end(), [&](auto const& elem) {
            return !is_defined(elem.edge.get_src());
        });
        max_edges.erase(it, max_edges.end());
    }

    // get owner of edge (src, dst, ...)
    PEID get_pe(VId const& src, VId const& dst) const {
        Edge edge_to_find{src, dst}; // TODO fix with std::tie-ish or something
        auto find_it = std::lower_bound(
            max_edges.begin(),
            max_edges.end(),
            edge_to_find,
            [&](MaxEdgePe const& max_edge, Edge const& edge) { return max_edge.edge < edge; }
        );
        return find_it != max_edges.end() ? find_it->pe : -1;
    }

private:
    std::vector<MaxEdgePe> max_edges;
};

} // namespace kamsta
