#pragma once

#include <cstdint>
#include <iostream>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include <kagen/kagen.h>
#include <spdlog/fmt/fmt.h>
#include <spdlog/fmt/ostr.h>

#include "kamsta/utils/allocators.hpp"

namespace kamsta {
template <typename... T>
using default_init_vector = std::vector<T..., default_init_allocator<T...>>;

using VId          = std::uint64_t;
using LocalVId     = std::uint32_t;
using LocalEdgeId  = std::uint32_t;
using GlobalEdgeId = std::uint64_t;
using Weight       = std::uint32_t;
using PEID         = int;

template <typename T>
bool is_defined(T) {
    return false;
}

constexpr VId VID_UNDEFINED = std::numeric_limits<VId>::max();
inline bool   is_defined(VId const& v) {
    return v != VID_UNDEFINED;
}
constexpr VId    VID_MAX          = std::numeric_limits<VId>::max() - 1;
constexpr Weight WEIGHT_UNDEFINED = std::numeric_limits<Weight>::max();
inline bool      is_defined(Weight const& w) {
    return w != WEIGHT_UNDEFINED;
}
constexpr PEID PEID_UNDEFINED = -1;

constexpr Weight      WEIGHT_INF             = std::numeric_limits<Weight>::max() - 1;
constexpr Weight      WEIGHT_MAX             = std::numeric_limits<Weight>::max() - 2;
constexpr LocalEdgeId LOCAL_EDGEID_UNDEFINED = std::numeric_limits<LocalEdgeId>::max();
template <>
inline bool is_defined<LocalEdgeId>(LocalEdgeId elem) {
    return elem != LOCAL_EDGEID_UNDEFINED;
}
static_assert(WEIGHT_UNDEFINED == LOCAL_EDGEID_UNDEFINED);
// inline bool is_defined(const LocalEdgeId& id) { return id !=
// LOCAL_EDGEID_UNDEFINED; } same type as Weight (use strong typing?)
constexpr LocalEdgeId LOCAL_EDGEID_MAX    = std::numeric_limits<LocalEdgeId>::max() - 1;
constexpr LocalVId    LOCAL_VID_UNDEFINED = std::numeric_limits<LocalVId>::max();
constexpr LocalVId    LOCAL_VID_MAX       = std::numeric_limits<LocalVId>::max() - 1;
static_assert(WEIGHT_UNDEFINED == LOCAL_VID_UNDEFINED);
// inline bool is_defined(const LocalVId& id) { return id !=
// LOCAL_VID_UNDEFINED; } same type as Weight (use strong typing?)

constexpr GlobalEdgeId GLOBAL_EDGEID_UNDEFINED = std::numeric_limits<GlobalEdgeId>::max();
template <>
inline bool is_defined<GlobalEdgeId>(GlobalEdgeId elem) {
    return elem != GLOBAL_EDGEID_UNDEFINED;
}

static_assert(WEIGHT_UNDEFINED == LOCAL_EDGEID_UNDEFINED);
// inline bool is_defined(const GlobalEdgeId& id) { return id !=
static_assert(GLOBAL_EDGEID_UNDEFINED == VID_UNDEFINED);
// GLOBAL_EDGEID_UNDEFINED; } same type as VId (use strong typing?)
constexpr GlobalEdgeId GLOBAL_EDGEID_MAX = std::numeric_limits<GlobalEdgeId>::max() - 1;

// using VertexRange = kagen::VertexRange;

struct VertexRange_ {
    VertexRange_() noexcept = default;
    VertexRange_(VId _v_begin, VId _v_end) noexcept : v_begin{_v_begin}, v_end{_v_end} {}
    std::size_t n() const {
        return v_end - v_begin;
    }
    VId v_begin = VID_UNDEFINED;
    VId v_end   = VID_UNDEFINED;
};

struct WEdge {
    VId    src_;
    VId    dst_;
    Weight weight_;
    WEdge() noexcept = default;
    WEdge(VId src, VId dst, Weight weight) noexcept : src_{src}, dst_{dst}, weight_{weight} {}
    Weight get_weight() const {
        return weight_;
    }
    void set_weight(Weight w) {
        weight_ = w;
    }
    VId get_src() const {
        return src_;
    }
    void set_src(VId src) {
        src_ = src;
    }
    VId get_dst() const {
        return dst_;
    }
    void set_dst(VId dst) {
        dst_ = dst;
    }

    friend std::ostream& operator<<(std::ostream& out, WEdge const& edge) {
        return out << "(" << edge.src_ << ", " << edge.dst_ << ", " << edge.weight_ << ")";
    }
};

struct WEdgeId {
    VId          src_;
    VId          dst_;
    Weight       weight_;
    GlobalEdgeId global_id_;
    Weight       get_weight() const {
        return weight_;
    }
    VId get_src() const {
        return src_;
    }
    void set_src(VId src) {
        src_ = src;
    }
    VId get_dst() const {
        return dst_;
    }
    void set_dst(VId dst) {
        dst_ = dst;
    }
    GlobalEdgeId get_global_id() const {
        return global_id_;
    }
    void set_weight_and_edge_id(uint64_t weight, uint64_t id) {
        weight_    = static_cast<Weight>(weight);
        global_id_ = id;
    }
    std::uint64_t get_edge_id() const {
        return global_id_;
    }

    WEdgeId() noexcept = default;
    WEdgeId(VId src, VId dst, Weight weight, GlobalEdgeId global_id) noexcept
        : src_{src},
          dst_{dst},
          weight_{weight},
          global_id_{global_id} {}
    WEdgeId(WEdge const& edge, GlobalEdgeId global_id) noexcept
        : src_{edge.get_src()},
          dst_{edge.get_dst()},
          weight_{edge.get_weight()},
          global_id_{global_id} {}

    friend std::ostream& operator<<(std::ostream& out, WEdgeId const& edge) {
        return out << "(" << edge.get_src() << ", " << edge.get_dst() << ", " << edge.get_weight() << ", "
                   << edge.get_global_id() << ")";
    }
};

inline bool operator<(WEdge const& lhs, WEdge const& rhs) {
    return std::tie(lhs.src_, lhs.dst_, lhs.weight_) < std::tie(rhs.src_, rhs.dst_, rhs.weight_);
}
inline bool operator==(WEdge const& lhs, WEdge const& rhs) {
    return std::tie(lhs.src_, lhs.dst_, lhs.weight_) == std::tie(rhs.src_, rhs.dst_, rhs.weight_);
}
inline bool operator<(WEdgeId const& lhs, WEdgeId const& rhs) {
    return std::tie(lhs.src_, lhs.dst_, lhs.weight_, lhs.global_id_)
           < std::tie(rhs.src_, rhs.dst_, rhs.weight_, rhs.global_id_);
}

template <typename EdgeType>
inline bool is_equal(EdgeType const& lhs, EdgeType const& rhs) {
    auto const& lhs_src    = lhs.get_src();
    auto const& lhs_dst    = lhs.get_dst();
    auto const& lhs_weight = lhs.get_weight();
    auto const& rhs_src    = rhs.get_src();
    auto const& rhs_dst    = rhs.get_dst();
    auto const& rhs_weight = rhs.get_weight();
    return std::tie(lhs_src, lhs_dst, lhs_weight) == std::tie(rhs_src, rhs_dst, rhs_weight);
}

// inline bool operator==(WEdge_4_1 const& lhs, WEdge_4_1 const& rhs) {
//     return is_equal(lhs, rhs);
// }
//
// inline bool operator==(WEdge_5_1 const& lhs, WEdge_5_1 const& rhs) {
//     return is_equal(lhs, rhs);
// }
//
// inline bool operator==(WEdge_6_1 const& lhs, WEdge_6_1 const& rhs) {
//     return is_equal(lhs, rhs);
// }
//
// inline bool operator==(WEdge_4_4 const& lhs, WEdge_4_4 const& rhs) {
//     return is_equal(lhs, rhs);
// }
//
// inline bool operator<(WEdgeId_4_1_7 const& lhs, WEdgeId_4_1_7 const& rhs) {
//     auto const& lhs_src    = lhs.get_src();
//     auto const& lhs_dst    = lhs.get_dst();
//     auto const& lhs_weight = lhs.get_weight();
//     auto const& lhs_id     = lhs.get_edge_id();
//     auto const& rhs_src    = rhs.get_src();
//     auto const& rhs_dst    = rhs.get_dst();
//     auto const& rhs_weight = rhs.get_weight();
//     auto const& rhs_id     = rhs.get_edge_id();
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) < std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }
// inline bool operator==(WEdgeId_4_1_7 const& lhs, WEdgeId_4_1_7 const& rhs) {
//     auto const& lhs_src    = lhs.get_src();
//     auto const& lhs_dst    = lhs.get_dst();
//     auto const& lhs_weight = lhs.get_weight();
//     auto const& lhs_id     = lhs.get_edge_id();
//     auto const& rhs_src    = rhs.get_src();
//     auto const& rhs_dst    = rhs.get_dst();
//     auto const& rhs_weight = rhs.get_weight();
//     auto const& rhs_id     = rhs.get_edge_id();
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) == std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }
// inline bool operator<(WEdgeId_6_1_7 const& lhs, WEdgeId_6_1_7 const& rhs) {
//     auto const& lhs_src    = lhs.get_src();
//     auto const& lhs_dst    = lhs.get_dst();
//     auto const& lhs_weight = lhs.get_weight();
//     auto const& lhs_id     = lhs.get_edge_id();
//     auto const& rhs_src    = rhs.get_src();
//     auto const& rhs_dst    = rhs.get_dst();
//     auto const& rhs_weight = rhs.get_weight();
//     auto const& rhs_id     = rhs.get_edge_id();
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) < std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }
// inline bool operator==(WEdgeId_6_1_7 const& lhs, WEdgeId_6_1_7 const& rhs) {
//     auto const& lhs_src    = lhs.get_src();
//     auto const& lhs_dst    = lhs.get_dst();
//     auto const& lhs_weight = lhs.get_weight();
//     auto const& lhs_id     = lhs.get_edge_id();
//     auto const& rhs_src    = rhs.get_src();
//     auto const& rhs_dst    = rhs.get_dst();
//     auto const& rhs_weight = rhs.get_weight();
//     auto const& rhs_id     = rhs.get_edge_id();
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) == std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }
// inline bool operator<(WEdgeId_4_4_8 const& lhs, WEdgeId_4_4_8 const& rhs) {
//     auto const& lhs_src    = lhs.get_src();
//     auto const& lhs_dst    = lhs.get_dst();
//     auto const& lhs_weight = lhs.get_weight();
//     auto const& lhs_id     = lhs.get_edge_id();
//     auto const& rhs_src    = rhs.get_src();
//     auto const& rhs_dst    = rhs.get_dst();
//     auto const& rhs_weight = rhs.get_weight();
//     auto const& rhs_id     = rhs.get_edge_id();
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) < std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }
// inline bool operator==(WEdgeId_4_4_8 const& lhs, WEdgeId_4_4_8 const& rhs) {
//     auto const& lhs_src    = lhs.get_src();
//     auto const& lhs_dst    = lhs.get_dst();
//     auto const& lhs_weight = lhs.get_weight();
//     auto const& lhs_id     = lhs.get_edge_id();
//     auto const& rhs_src    = rhs.get_src();
//     auto const& rhs_dst    = rhs.get_dst();
//     auto const& rhs_weight = rhs.get_weight();
//     auto const& rhs_id     = rhs.get_edge_id();
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) == std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }

inline bool operator==(WEdgeId const& lhs, WEdgeId const& rhs) {
    return std::tie(lhs.src_, lhs.dst_, lhs.weight_, lhs.global_id_)
           == std::tie(rhs.src_, rhs.dst_, rhs.weight_, rhs.global_id_);
}

struct Edge {
    VId src_;
    VId dst_;
    VId get_src() const {
        return src_;
    }
    void set_src(VId src) {
        src_ = src;
    }
    VId get_dst() const {
        return dst_;
    }
    void set_dst(VId dst) {
        dst_ = dst;
    }
    Edge() noexcept = default;
    Edge(uint64_t src, uint64_t dst) : src_{src}, dst_{dst} {}
    friend std::ostream& operator<<(std::ostream& out, Edge const& edge) {
        return out << "(" << edge.get_src() << ", " << edge.get_dst() << ")";
    }
};

inline bool operator<(Edge const& lhs, Edge const& rhs) {
    return std::tie(lhs.src_, lhs.dst_) < std::tie(rhs.src_, rhs.dst_);
}
inline bool operator==(Edge const& lhs, Edge const& rhs) {
    return std::tie(lhs.src_, lhs.dst_) == std::tie(rhs.src_, rhs.dst_);
}
using WEdgeList = std::vector<WEdge>;
// using WEdgeList14 = std::vector<WEdge_6_1>;
using EdgeList = std::vector<std::pair<long long unsigned int, long long unsigned int>>;
// template <typename EdgeType> inline VId src(const EdgeType& edge) {
//   return edge.src;
// }
// template <typename EdgeType> inline VId& src_ref(EdgeType& edge) {
//   return edge.src;
// }
// template <typename EdgeType> inline const VId& src_ref(const EdgeType& edge)
// {
//   return edge.src;
// }
// template <typename EdgeType> inline VId dst(const EdgeType& edge) {
//   return edge.dst;
// }
// template <typename EdgeType> inline VId& dst_ref(EdgeType& edge) {
//   return edge.dst;
// }
// template <typename EdgeType> inline const VId& dst_ref(const EdgeType& edge)
// {
//   return edge.dst;
// }
// template <typename EdgeType> Weight weight(const EdgeType& edge) {
//   return edge.weight;
// }
// template <typename EdgeType>
// inline const Weight& weight_ref(const EdgeType& edge) {
//   return edge.weight;
// }
// template <typename EdgeType> inline Weight& weight_ref(EdgeType& edge) {
//   return edge.weight;
// }

struct EdgeIdWeight {
    EdgeIdWeight() noexcept = default;
    LocalEdgeId          edge_id;
    Weight               weight;
    friend std::ostream& operator<<(std::ostream& out, EdgeIdWeight const& elem) {
        return out << "(" << elem.edge_id << ", " << elem.weight << ")";
    }
};

struct LocalVertexWeight {
    LocalVertexWeight() noexcept = default;
    LocalVId             vertex;
    Weight               weight;
    friend std::ostream& operator<<(std::ostream& out, LocalVertexWeight const& elem) {
        return out << "(" << elem.vertex << ", " << elem.weight << ")";
    }
};

struct LocalEdgeIdWeightDst {
    LocalEdgeIdWeightDst() noexcept = default;
    LocalEdgeId          edge_id;
    Weight               weight;
    VId                  dst;
    friend std::ostream& operator<<(std::ostream& out, LocalEdgeIdWeightDst const& elem) {
        return out << "(id: " << elem.edge_id << ", dst:" << elem.dst << ", w:" << elem.weight << ")";
    }
};

namespace execution {
struct sequential {};
struct parallel {};
} // namespace execution

} // namespace kamsta

template <>
struct fmt::formatter<kamsta::WEdge> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::WEdgeId> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::Edge> : fmt::ostream_formatter {};
