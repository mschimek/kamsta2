#include <algorithm>

#include "kamsta/definitions.hpp"

#pragma once

#include <tuple>
namespace kamsta {
template <typename EdgeType>
struct WeightOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return lhs.get_weight() < rhs.get_weight();
    }
};
template <typename EdgeType>
struct WeightSrcDstOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_weight(), lhs.get_src(), lhs.get_dst())
               < std::make_tuple(rhs.get_weight(), rhs.get_src(), rhs.get_dst());
    }
};
template <typename EdgeType>
struct WeightDstLocalIdOrder {
    bool operator()(EdgeType const& lhs, LocalEdgeId lhs_local_id, EdgeType const& rhs, LocalEdgeId rhs_local_id) const {
      auto const lhs_weight = lhs.get_weight();
      auto const rhs_weight = rhs.get_weight();
      if (lhs_weight == rhs_weight) {
        return std::make_tuple(lhs.get_dst(), lhs_local_id) <
               std::make_tuple(rhs.get_dst(), rhs_local_id);
      }
      return lhs_weight < rhs_weight;
    }
};

template <typename EdgeType, typename RefEdges>
struct WeightIndirectMinMaxEndpointOrder {
    WeightIndirectMinMaxEndpointOrder(std::span<RefEdges const> edges) : edges_{edges} {}
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        if (lhs.get_weight() == rhs.get_weight()) {
            KASSERT(lhs.get_edge_id() < edges_.size());
            if(lhs.get_edge_id() >= edges_.size()) {
                std::abort();
            }
            KASSERT(rhs.get_edge_id() < edges_.size());
            if(rhs.get_edge_id() >= edges_.size()) {
                std::abort();
            }
            auto const& lhs_org_edge     = edges_[lhs.get_edge_id()];
            auto const& rhs_org_edge     = edges_[rhs.get_edge_id()];
            kamsta::VId lhs_min_endpoint = std::min(lhs_org_edge.get_src(), lhs_org_edge.get_dst());
            kamsta::VId lhs_max_endpoint = std::max(lhs_org_edge.get_src(), lhs_org_edge.get_dst());
            kamsta::VId rhs_min_endpoint = std::min(rhs_org_edge.get_src(), rhs_org_edge.get_dst());
            kamsta::VId rhs_max_endpoint = std::max(rhs_org_edge.get_src(), rhs_org_edge.get_dst());
            return std::make_tuple(lhs_min_endpoint, lhs_max_endpoint)
                   < std::make_tuple(rhs_min_endpoint, rhs_max_endpoint);
        }
        return lhs.get_weight() < rhs.get_weight();
    }
    std::span<RefEdges const> edges_;
};
template <typename EdgeType>
struct SrcOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return lhs.get_src() < rhs.get_src();
    }
};
template <typename EdgeType>
struct DstOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return lhs.get_dst() < rhs.get_dst();
    }
};

template <typename EdgeType>
struct DstSrcWeightOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_dst(), lhs.get_src(), lhs.get_weight())
               < std::make_tuple(rhs.get_dst(), rhs.get_src(), rhs.get_weight());
    }
};

template <typename EdgeType>
struct SrcWeightOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_weight()) < std::make_tuple(rhs.get_src(), rhs.get_weight());
    }
};

template <typename EdgeType>
struct SrcDstOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst()) < std::make_tuple(rhs.get_src(), rhs.get_dst());
    }
};

template <typename EdgeType>
struct SrcDstIdOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst(), lhs.get_edge_id()) < std::make_tuple(rhs.get_src(), rhs.get_dst(), rhs.get_edge_id());
    }
};

template<>
struct SrcDstIdOrder<WEdge> {
    bool operator()(WEdge const& lhs, WEdge const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst()) < std::make_tuple(rhs.get_src(), rhs.get_dst());
    }
};

template<>
struct SrcDstIdOrder<SmallWEdge> {
    bool operator()(SmallWEdge const& lhs, SmallWEdge const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst()) < std::make_tuple(rhs.get_src(), rhs.get_dst());
    }
};

template <typename EdgeType>
struct SrcDstWeightOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst(), lhs.get_weight())
               < std::make_tuple(rhs.get_src(), rhs.get_dst(), rhs.get_weight());
    }
};

template <typename EdgeType>
struct SrcDstWeightIdOrder {
    bool operator()(EdgeType const& lhs, EdgeType const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst(), lhs.get_weight(), lhs.get_edge_id())
               < std::make_tuple(rhs.get_src(), rhs.get_dst(), rhs.get_weight(), rhs.get_edge_id());
    }
};

template <typename EdgeTypeLhs, typename EdgeTypeRhs>
struct SrcDstWeightEqual {
    bool operator()(EdgeTypeLhs const& lhs, EdgeTypeRhs const& rhs) const {
        return std::make_tuple(lhs.get_src(), lhs.get_dst(), lhs.get_weight())
               == std::make_tuple(rhs.get_src(), rhs.get_dst(), rhs.get_weight());
    }
};
} // namespace kamsta
