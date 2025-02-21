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
