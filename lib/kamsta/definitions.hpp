#pragma once

#include <cstdint>
#include <iostream>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <kassert/kassert.hpp>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/fmt/fmt.h>
#include <spdlog/fmt/ostr.h>
#include <spdlog/fmt/ranges.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "kamsta/utils/allocators.hpp"

namespace kamsta {
template <typename... T>
using default_init_vector = std::vector<T..., default_init_allocator<T...>>;

using VId = std::uint64_t;
using LocalVId = std::uint32_t;
using LocalEdgeId = std::uint32_t;
using GlobalEdgeId = std::uint64_t;
using Weight = std::uint32_t;
using PEID = int;

template <typename T> bool is_defined(T) { return false; }

constexpr VId VID_UNDEFINED = std::numeric_limits<VId>::max();
inline bool is_defined(VId const &v) { return v != VID_UNDEFINED; }
constexpr VId VID_MAX = std::numeric_limits<VId>::max() - 1;
constexpr Weight WEIGHT_UNDEFINED = std::numeric_limits<Weight>::max();
inline bool is_defined(Weight const &w) { return w != WEIGHT_UNDEFINED; }
constexpr PEID PEID_UNDEFINED = -1;

constexpr Weight WEIGHT_INF = std::numeric_limits<Weight>::max() - 1;
constexpr Weight WEIGHT_MAX = std::numeric_limits<Weight>::max() - 2;
constexpr LocalEdgeId LOCAL_EDGEID_UNDEFINED =
    std::numeric_limits<LocalEdgeId>::max();
template <> inline bool is_defined<LocalEdgeId>(LocalEdgeId elem) {
  return elem != LOCAL_EDGEID_UNDEFINED;
}
static_assert(WEIGHT_UNDEFINED == LOCAL_EDGEID_UNDEFINED);
// inline bool is_defined(const LocalEdgeId& id) { return id !=
// LOCAL_EDGEID_UNDEFINED; } same type as Weight (use strong typing?)
constexpr LocalEdgeId LOCAL_EDGEID_MAX =
    std::numeric_limits<LocalEdgeId>::max() - 1;
constexpr LocalVId LOCAL_VID_UNDEFINED = std::numeric_limits<LocalVId>::max();
constexpr LocalVId LOCAL_VID_MAX = std::numeric_limits<LocalVId>::max() - 1;
static_assert(WEIGHT_UNDEFINED == LOCAL_VID_UNDEFINED);
// inline bool is_defined(const LocalVId& id) { return id !=
// LOCAL_VID_UNDEFINED; } same type as Weight (use strong typing?)

constexpr GlobalEdgeId GLOBAL_EDGEID_UNDEFINED =
    std::numeric_limits<GlobalEdgeId>::max();
template <> inline bool is_defined<GlobalEdgeId>(GlobalEdgeId elem) {
  return elem != GLOBAL_EDGEID_UNDEFINED;
}

static_assert(WEIGHT_UNDEFINED == LOCAL_EDGEID_UNDEFINED);
// inline bool is_defined(const GlobalEdgeId& id) { return id !=
static_assert(GLOBAL_EDGEID_UNDEFINED == VID_UNDEFINED);
// GLOBAL_EDGEID_UNDEFINED; } same type as VId (use strong typing?)
constexpr GlobalEdgeId GLOBAL_EDGEID_MAX =
    std::numeric_limits<GlobalEdgeId>::max() - 1;

// using VertexRange = kagen::VertexRange;

struct VertexRange_ {
  VertexRange_() noexcept = default;
  VertexRange_(VId _v_begin, VId _v_end) noexcept
      : v_begin{_v_begin}, v_end{_v_end} {}
  std::size_t n() const { return v_end - v_begin; }
  VId v_begin = VID_UNDEFINED;
  VId v_end = VID_UNDEFINED;
};

struct WEdge {
  VId src_;
  VId dst_;
  Weight weight_;
  WEdge() noexcept = default;
  WEdge(VId src, VId dst, Weight weight) noexcept
      : src_{src}, dst_{dst}, weight_{weight} {}
  Weight get_weight() const { return weight_; }
  void set_weight(Weight w) { weight_ = w; }
  VId get_src() const { return src_; }
  void set_src(VId src) { src_ = src; }
  VId get_dst() const { return dst_; }
  void set_dst(VId dst) { dst_ = dst; }

  friend std::ostream &operator<<(std::ostream &out, WEdge const &edge) {
    return out << "(" << edge.src_ << ", " << edge.dst_ << ", " << edge.weight_
               << ")";
  }
};

struct WEdgeId {
  VId src_;
  VId dst_;
  Weight weight_;
  GlobalEdgeId global_id_;
  Weight get_weight() const { return weight_; }
  VId get_src() const { return src_; }
  void set_src(VId src) { src_ = src; }
  VId get_dst() const { return dst_; }
  void set_dst(VId dst) { dst_ = dst; }
  GlobalEdgeId get_global_id() const { return global_id_; }
  void set_weight_and_edge_id(uint64_t weight, uint64_t id) {
    weight_ = static_cast<Weight>(weight);
    global_id_ = id;
  }
  std::uint64_t get_edge_id() const { return global_id_; }

  WEdgeId() noexcept = default;
  WEdgeId(VId src, VId dst, Weight weight, GlobalEdgeId global_id) noexcept
      : src_{src}, dst_{dst}, weight_{weight}, global_id_{global_id} {}
  WEdgeId(WEdge const &edge, GlobalEdgeId global_id) noexcept
      : src_{edge.get_src()}, dst_{edge.get_dst()}, weight_{edge.get_weight()},
        global_id_{global_id} {}

  friend std::ostream &operator<<(std::ostream &out, WEdgeId const &edge) {
    return out << "(" << edge.get_src() << ", " << edge.get_dst() << ", "
               << edge.get_weight() << ", " << edge.get_global_id() << ")";
  }
};

/// Largest vertex id representable in \ref SmallWEdgeId. `LOCAL_VID_UNDEFINED` stays reserved.
constexpr VId SMALL_VID_MAX = LOCAL_VID_MAX;

/// @brief How the global edge id of an augmented edge is derived.
///
/// `positional` numbers the edges globally in [0, m), so resolving an id back to its edge requires
/// the original edge array and an exchange with its owner. `packed_endpoints` instead stores the
/// original (src, dst) pair in the id, which makes every edge record self-describing but needs both
/// vertex ids to fit into 32 bits, i.e. it is only available for \ref SmallWEdgeId.
enum class EdgeIdEncoding : std::uint8_t { positional, packed_endpoints };

/// @brief Stores the original endpoints of an edge in its global edge id.
inline GlobalEdgeId pack_endpoints(VId src, VId dst) {
    KASSERT(src <= SMALL_VID_MAX, "source vertex id " << src << " does not fit into a packed edge id");
    KASSERT(dst <= SMALL_VID_MAX, "destination vertex id " << dst << " does not fit into a packed edge id");
    return (src << 32) | (dst & 0xFFFF'FFFFull);
}

inline VId unpack_src(GlobalEdgeId id) {
    return id >> 32;
}

inline VId unpack_dst(GlobalEdgeId id) {
    return id & 0xFFFF'FFFFull;
}

// A packed id can only collide with the undefined marker if both endpoints were 0xFFFFFFFF, which
// SMALL_VID_MAX excludes. The base cases rely on that to mark "no mst edge here".
static_assert(
    (SMALL_VID_MAX << 32 | SMALL_VID_MAX) != GLOBAL_EDGEID_UNDEFINED,
    "packed edge ids must never collide with GLOBAL_EDGEID_UNDEFINED"
);

/// @brief 12-byte counterpart of \ref WEdge for graphs whose vertex ids fit into 32 bits.
struct SmallWEdge {
    std::uint32_t src_;
    std::uint32_t dst_;
    Weight        weight_;

    Weight get_weight() const {
        return weight_;
    }
    void set_weight(Weight weight) {
        weight_ = weight;
    }
    VId get_src() const {
        return src_;
    }
    void set_src(VId src) {
        KASSERT(src <= SMALL_VID_MAX, "source vertex id " << src << " does not fit into SmallWEdge");
        src_ = static_cast<std::uint32_t>(src);
    }
    VId get_dst() const {
        return dst_;
    }
    void set_dst(VId dst) {
        KASSERT(dst <= SMALL_VID_MAX, "destination vertex id " << dst << " does not fit into SmallWEdge");
        dst_ = static_cast<std::uint32_t>(dst);
    }

    SmallWEdge() noexcept = default;
    SmallWEdge(VId src, VId dst, Weight weight) noexcept {
        set_src(src);
        set_dst(dst);
        set_weight(weight);
    }
    explicit SmallWEdge(WEdge const& edge) noexcept : SmallWEdge(edge.get_src(), edge.get_dst(), edge.get_weight()) {}

    explicit operator WEdge() const {
        return WEdge{get_src(), get_dst(), get_weight()};
    }

    friend std::ostream& operator<<(std::ostream& out, SmallWEdge const& edge) {
        return out << "(" << edge.get_src() << ", " << edge.get_dst() << ", " << edge.get_weight() << ")";
    }
};

static_assert(sizeof(SmallWEdge) == 12);
static_assert(alignof(SmallWEdge) == 4);
static_assert(std::is_trivially_copyable_v<SmallWEdge>);
static_assert(std::is_trivially_default_constructible_v<SmallWEdge>);

/// @brief 20-byte counterpart of \ref WEdgeId for graphs whose vertex ids fit into 32 bits.
///
/// The global edge id keeps its full 64-bit range but is stored as two 32-bit halves, so the
/// struct needs no padding: 5 * 4 bytes instead of the 32 bytes of \ref WEdgeId. Vertex ids are
/// widened on read and truncated on write; writing an id above \ref SMALL_VID_MAX is a bug and
/// caught by the assertions below.
struct SmallWEdgeId {
    std::uint32_t src_;
    std::uint32_t dst_;
    Weight        weight_;
    std::uint32_t global_id_lo_;
    std::uint32_t global_id_hi_;

    Weight get_weight() const {
        return weight_;
    }
    void set_weight(Weight weight) {
        weight_ = weight;
    }
    VId get_src() const {
        return src_;
    }
    void set_src(VId src) {
        KASSERT(src <= SMALL_VID_MAX, "source vertex id " << src << " does not fit into SmallWEdgeId");
        src_ = static_cast<std::uint32_t>(src);
    }
    VId get_dst() const {
        return dst_;
    }
    void set_dst(VId dst) {
        KASSERT(dst <= SMALL_VID_MAX, "destination vertex id " << dst << " does not fit into SmallWEdgeId");
        dst_ = static_cast<std::uint32_t>(dst);
    }
    GlobalEdgeId get_global_id() const {
        return (static_cast<GlobalEdgeId>(global_id_hi_) << 32) | static_cast<GlobalEdgeId>(global_id_lo_);
    }
    void set_global_id(GlobalEdgeId global_id) {
        global_id_lo_ = static_cast<std::uint32_t>(global_id & 0xFFFF'FFFFu);
        global_id_hi_ = static_cast<std::uint32_t>(global_id >> 32);
    }
    void set_weight_and_edge_id(uint64_t weight, uint64_t id) {
        weight_ = static_cast<Weight>(weight);
        set_global_id(id);
    }
    std::uint64_t get_edge_id() const {
        return get_global_id();
    }

    SmallWEdgeId() noexcept = default;
    SmallWEdgeId(VId src, VId dst, Weight weight, GlobalEdgeId global_id) noexcept {
        set_src(src);
        set_dst(dst);
        set_weight(weight);
        set_global_id(global_id);
    }
    SmallWEdgeId(WEdge const& edge, GlobalEdgeId global_id) noexcept
        : SmallWEdgeId(edge.get_src(), edge.get_dst(), edge.get_weight(), global_id) {}

    friend std::ostream& operator<<(std::ostream& out, SmallWEdgeId const& edge) {
        return out << "(" << edge.get_src() << ", " << edge.get_dst() << ", " << edge.get_weight() << ", "
                   << edge.get_global_id() << ")";
    }
};

static_assert(sizeof(SmallWEdgeId) == 20);
static_assert(alignof(SmallWEdgeId) == 4);
static_assert(std::is_trivially_copyable_v<SmallWEdgeId>);
static_assert(std::is_trivially_default_constructible_v<SmallWEdgeId>);

/// @brief Value range an edge type can represent. Used to pick the edge type for a run.
template <typename EdgeType>
struct edge_type_limits;

template <>
struct edge_type_limits<WEdgeId> {
    static constexpr VId max_vertex_id = VID_MAX;
};

template <>
struct edge_type_limits<SmallWEdgeId> {
    static constexpr VId max_vertex_id = SMALL_VID_MAX;
};

struct LocalWEdgeId {
  LocalVId src_;
  LocalVId dst_;
  Weight weight_;
  LocalEdgeId local_id_;
  LocalVId get_src() const { return src_; }
  void set_src(LocalVId src) { src_ = src; }
  void set_src(VId src) { set_src(static_cast<LocalVId>(src)); }
  LocalVId get_dst() const { return dst_; }
  void set_dst(LocalVId dst) { dst_ = dst; }
  void set_dst(VId dst) { set_dst(static_cast<LocalVId>(dst)); }
  Weight get_weight() const { return weight_; }
  void set_weight(Weight weight) { weight_ = weight; }
  LocalVId get_edge_id() const { return local_id_; }
  GlobalEdgeId get_global_id() const { return local_id_; }
  void set_edge_id(LocalEdgeId id) { local_id_ = id; }

  void set_weight_and_edge_id(uint64_t weight, uint64_t id) {
    weight_ = static_cast<Weight>(weight);
    local_id_ = static_cast<LocalEdgeId>(id);
  }

  LocalWEdgeId() noexcept = default;
  LocalWEdgeId(LocalVId src, LocalVId dst, Weight weight,
               LocalEdgeId local_id) noexcept
      : src_{src}, dst_{dst}, weight_{weight}, local_id_{local_id} {}

  friend std::ostream &operator<<(std::ostream &out, LocalWEdgeId const &edge) {
    return out << "(" << edge.get_src() << ", " << edge.get_dst() << ", "
               << edge.get_weight() << ", " << edge.get_edge_id() << ")";
  }
};
struct ResettableWEdgeId {
  VId src_;
  VId src_org_;
  VId dst_;
  VId dst_org_;
  Weight weight_;
  GlobalEdgeId global_id_;

  Weight get_weight() const { return weight_; }
  VId get_src() const { return src_; }
  VId get_src_org() const { return src_org_; }
  void set_src(VId src) { src_ = src; }
  void set_src_org(VId src) { src_org_ = src; }
  VId get_dst() const { return dst_; }
  VId get_dst_org() const { return dst_org_; }
  void set_dst(VId dst) { dst_ = dst; }
  void set_dst_org(VId dst) { dst_org_ = dst; }
  GlobalEdgeId get_global_id() const { return global_id_; }
  void set_weight_and_edge_id(uint64_t weight, uint64_t id) {
    weight_ = static_cast<Weight>(weight);
    global_id_ = id;
  }
  std::uint64_t get_edge_id() const { return global_id_; }

  WEdgeId get_original_edge() const {
    return WEdgeId{get_src(), get_dst(), get_weight(), get_global_id()};
  }

  ResettableWEdgeId() noexcept = default;
  ResettableWEdgeId(VId src, VId src_org, VId dst, VId dst_org, Weight weight,
                    GlobalEdgeId global_id) noexcept
      : src_{src}, src_org_{src_org}, dst_{dst}, dst_org_{dst_org},
        weight_{weight}, global_id_{global_id} {}
  ResettableWEdgeId(VId src, VId dst, Weight weight,
                    GlobalEdgeId global_id) noexcept
      : ResettableWEdgeId(src, src, dst, dst, weight, global_id) {}
  template <typename WEdgeIdType>
  ResettableWEdgeId(WEdgeIdType const &edge) noexcept
      : ResettableWEdgeId(edge.get_src(), edge.get_dst(), edge.get_weight(),
                          edge.get_global_id()) {}

  friend std::ostream &operator<<(std::ostream &out,
                                  ResettableWEdgeId const &edge) {
    return out << "(" << edge.get_src() << ", " << edge.get_src_org() << ", "
               << edge.get_dst() << ", " << edge.get_dst_org() << ", "
               << edge.get_weight() << ", " << edge.get_global_id() << ")";
  }
};

inline bool operator<(WEdge const &lhs, WEdge const &rhs) {
  return std::tie(lhs.src_, lhs.dst_, lhs.weight_) <
         std::tie(rhs.src_, rhs.dst_, rhs.weight_);
}
inline bool operator==(WEdge const &lhs, WEdge const &rhs) {
  return std::tie(lhs.src_, lhs.dst_, lhs.weight_) ==
         std::tie(rhs.src_, rhs.dst_, rhs.weight_);
}
inline bool operator<(WEdgeId const &lhs, WEdgeId const &rhs) {
  return std::tie(lhs.src_, lhs.dst_, lhs.weight_, lhs.global_id_) <
         std::tie(rhs.src_, rhs.dst_, rhs.weight_, rhs.global_id_);
}
inline bool operator<(SmallWEdgeId const &lhs, SmallWEdgeId const &rhs) {
  return std::make_tuple(lhs.get_src(), lhs.get_dst(), lhs.get_weight(),
                         lhs.get_global_id()) <
         std::make_tuple(rhs.get_src(), rhs.get_dst(), rhs.get_weight(),
                         rhs.get_global_id());
}
inline bool operator==(SmallWEdgeId const &lhs, SmallWEdgeId const &rhs) {
  return std::make_tuple(lhs.get_src(), lhs.get_dst(), lhs.get_weight(),
                         lhs.get_global_id()) ==
         std::make_tuple(rhs.get_src(), rhs.get_dst(), rhs.get_weight(),
                         rhs.get_global_id());
}

template <typename EdgeType>
inline bool is_equal(EdgeType const &lhs, EdgeType const &rhs) {
  auto const &lhs_src = lhs.get_src();
  auto const &lhs_dst = lhs.get_dst();
  auto const &lhs_weight = lhs.get_weight();
  auto const &rhs_src = rhs.get_src();
  auto const &rhs_dst = rhs.get_dst();
  auto const &rhs_weight = rhs.get_weight();
  return std::tie(lhs_src, lhs_dst, lhs_weight) ==
         std::tie(rhs_src, rhs_dst, rhs_weight);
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
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) < std::tie(rhs_src,
//     rhs_dst, rhs_weight, rhs_id);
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
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) ==
//     std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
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
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) < std::tie(rhs_src,
//     rhs_dst, rhs_weight, rhs_id);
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
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) ==
//     std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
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
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) < std::tie(rhs_src,
//     rhs_dst, rhs_weight, rhs_id);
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
//     return std::tie(lhs_src, lhs_dst, lhs_weight, lhs_id) ==
//     std::tie(rhs_src, rhs_dst, rhs_weight, rhs_id);
// }

inline bool operator==(WEdgeId const &lhs, WEdgeId const &rhs) {
  return std::tie(lhs.src_, lhs.dst_, lhs.weight_, lhs.global_id_) ==
         std::tie(rhs.src_, rhs.dst_, rhs.weight_, rhs.global_id_);
}

struct Edge {
  VId src_;
  VId dst_;
  VId get_src() const { return src_; }
  void set_src(VId src) { src_ = src; }
  VId get_dst() const { return dst_; }
  void set_dst(VId dst) { dst_ = dst; }
  Edge() noexcept = default;
  Edge(uint64_t src, uint64_t dst) : src_{src}, dst_{dst} {}
  friend std::ostream &operator<<(std::ostream &out, Edge const &edge) {
    return out << "(" << edge.get_src() << ", " << edge.get_dst() << ")";
  }
};

struct LocalEdge {
  LocalVId src_;
  LocalVId dst_;
  LocalVId get_src() const { return src_; }
  void set_src(LocalVId src) { src_ = src; }
  LocalVId get_dst() const { return dst_; }
  void set_dst(LocalVId dst) { dst_ = dst; }
  LocalEdge() noexcept = default;
  LocalEdge(LocalVId src, LocalVId dst) : src_{src}, dst_{dst} {}
  friend std::ostream &operator<<(std::ostream &out, LocalEdge const &edge) {
    return out << "(" << edge.get_src() << ", " << edge.get_dst() << ")";
  }
};

// struct WLocalExtendedEdge {
//   LocalVId src_;
//   LocalVId dst_;
//   LocalVId org_src_;
//   LocalVId org_dst_;
//   Weight weight_;
//   LocalVId get_src() const { return src_; }
//   void set_src(LocalVId src) { src_ = src; }
//   LocalVId get_dst() const { return dst_; }
//   void set_dst(LocalVId dst) { dst_ = dst; }
//   WLocalExtendedEdge() noexcept = default;
//   WLocalExtendedEdge(LocalVId src, LocalVId dst) : src_{src}, dst_{dst} {}
//   friend std::ostream &operator<<(std::ostream &out,
//                                   WLocalExtendedEdge const &edge) {
//     return out << "(" << edge.get_src() << ", " << edge.get_dst() << ", "
//                << edge.weight_ << ", org-src: " << edge.org_src_
//                << " org-dst: " << edge.org_dst_ << ")";
//   }
// };

inline bool operator<(Edge const &lhs, Edge const &rhs) {
  return std::tie(lhs.src_, lhs.dst_) < std::tie(rhs.src_, rhs.dst_);
}
inline bool operator==(Edge const &lhs, Edge const &rhs) {
  return std::tie(lhs.src_, lhs.dst_) == std::tie(rhs.src_, rhs.dst_);
}
using WEdgeList = std::vector<WEdge>;
// using WEdgeList14 = std::vector<WEdge_6_1>;
using EdgeList =
    std::vector<std::pair<long long unsigned int, long long unsigned int>>;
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
  EdgeIdWeight(LocalEdgeId edge_id_, Weight weight_)
      : edge_id{edge_id_}, weight{weight_} {};
  LocalEdgeId edge_id;
  Weight weight;
  friend std::ostream &operator<<(std::ostream &out, EdgeIdWeight const &elem) {
    return out << "(" << elem.edge_id << ", " << elem.weight << ")";
  }
};

struct LocalVertexWeight {
  LocalVertexWeight() noexcept = default;
  LocalVId vertex;
  Weight weight;
  friend std::ostream &operator<<(std::ostream &out,
                                  LocalVertexWeight const &elem) {
    return out << "(" << elem.vertex << ", " << elem.weight << ")";
  }
};

struct LocalEdgeIdWeightDst {
  LocalEdgeIdWeightDst() noexcept = default;
  LocalEdgeId edge_id;
  Weight weight;
  VId dst;
  friend std::ostream &operator<<(std::ostream &out,
                                  LocalEdgeIdWeightDst const &elem) {
    return out << "(id: " << elem.edge_id << ", dst:" << elem.dst
               << ", w:" << elem.weight << ")";
  }
};

namespace execution {
struct sequential {};
struct parallel {};
} // namespace execution

} // namespace kamsta

template <> struct fmt::formatter<kamsta::WEdge> : fmt::ostream_formatter {};
template <> struct fmt::formatter<kamsta::SmallWEdge> : fmt::ostream_formatter {};
template <> struct fmt::formatter<kamsta::WEdgeId> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::SmallWEdgeId> : fmt::ostream_formatter {};
template <> struct fmt::formatter<kamsta::Edge> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::LocalWEdgeId> : fmt::ostream_formatter {};
template <>
struct fmt::formatter<kamsta::EdgeIdWeight> : fmt::ostream_formatter {};
