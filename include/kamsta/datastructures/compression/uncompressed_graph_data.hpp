#pragma once

#include <kamping/communicator.hpp>
#include <kamping/collectives/exscan.hpp>

#include "kamsta/definitions.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {
template <typename WEdgeTypeParam, typename WEdgeIdTypeParam>
class UncompressedGraph {
public:
    using WEdgeType        = WEdgeTypeParam;
    using WEdgeIdType      = WEdgeIdTypeParam;
    using WEdgeContainer   = default_init_vector<WEdgeType>;
    using WEdgeIdContainer = default_init_vector<WEdgeIdType>;

    template <typename Edges>
    UncompressedGraph(Edges&& input_edges, std::size_t edge_index_offset)
        : is_exhausted_{false},
          wedges_(input_edges.size()),
          edge_index_offset_{edge_index_offset} {
        parallel_for(0ull, wedges_.size(), [&](std::size_t const i) {
            auto const& input_edge = input_edges[i];
            WEdgeType   edge;
            edge.set_src(input_edge.get_src());
            edge.set_dst(input_edge.get_dst());
            edge.set_weight(input_edge.get_weight());
            wedges_[i] = edge;
        });
    }

    template <typename Edges>
    UncompressedGraph(Edges&& input_edges)
        : UncompressedGraph(
              std::forward<Edges>(input_edges),
              kamping::comm_world().exscan_single(
                  kamping::send_buf(input_edges.size()), kamping::op(std::plus<>{}), kamping::values_on_rank_0(0ull)
              )
          ) {}

    WEdgeContainer extract_wedges() {
        KASSERT(!is_exhausted_, "extract_wedges() has already been called.");
        is_exhausted_ = true;
        return std::exchange(wedges_, {});
    }

    WEdgeIdContainer get_wedges_with_id() const {
        KASSERT(!is_exhausted_, "extract_wedges_with_id() should not be called on exhausted container");
        WEdgeIdContainer wedges_with_id(wedges_.size());
        parallel_for(0ull, wedges_.size(), [&](std::size_t const& i) {
            auto&       edge_with_id = wedges_with_id[i];
            auto const& edge         = wedges_[i];
            edge_with_id.set_src(edge.get_src());
            edge_with_id.set_dst(edge.get_dst());
            edge_with_id.set_weight_and_edge_id(edge.get_weight(), edge_index_offset_ + i);
        });
        return wedges_with_id;
    }

private:
    bool           is_exhausted_; // is true if the stored edges have already been moved out
    WEdgeContainer wedges_;
    std::size_t    edge_index_offset_;
};
} // namespace kamsta
