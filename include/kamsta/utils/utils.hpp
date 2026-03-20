#pragma once

#include "kamsta/parlay/warnings_guard/primitives.hpp"
#include <numeric>

#include "kamsta/definitions.hpp"
#include "kamsta/edge_comparators.hpp"
#include "kamsta/utils/parallelism.hpp"

namespace kamsta {

struct is_sorted_tag_t {
  explicit is_sorted_tag_t() = default;
};
inline constexpr is_sorted_tag_t is_sorted_tag{};

class ConstructOnly {
public:
  ConstructOnly() = default;
  ConstructOnly(ConstructOnly const &) = delete;
  ConstructOnly(ConstructOnly &&) = delete;
};

template <typename Edges> VId get_maximum_vertex(Edges const &edges) {
  if (edges.empty()) {
    return kamsta::VID_UNDEFINED;
  }
  VId max_vertex = 0;
  for (auto const &edge : edges) {
    max_vertex = edge.get_src() > max_vertex ? edge.get_src() : max_vertex;
    max_vertex = edge.get_dst() > max_vertex ? edge.get_dst() : max_vertex;
  }
  return max_vertex;
}

template <typename Edges>
VId get_maximum_source_vertex(is_sorted_tag_t /*is_sorted_tag*/,
                              Edges const &edges) {
  KASSERT(std::is_sorted(edges.begin(), edges.end(),
                         SrcOrder<typename Edges::value_type>{}));
  if (edges.empty()) {
    return kamsta::VID_UNDEFINED;
  }
  return edges.back().get_src();
}

template <typename Edges> VId get_maximum_source_vertex(Edges const &edges) {
  if (edges.empty()) {
    return kamsta::VID_UNDEFINED;
  }
  VId max_vertex = 0;
  for (auto const &edge : edges) {
    max_vertex = edge.get_src() > max_vertex ? edge.get_src() : max_vertex;
  }
  return max_vertex;
}

template <typename Edges>
std::uint64_t accumulate_edge_weights(Edges const &edges) {
  return std::accumulate(edges.begin(), edges.end(), std::uint64_t{0u},
                         [](std::uint64_t sum, auto const &edge) {
                           return static_cast<std::uint64_t>(sum +
                                                             edge.get_weight());
                         });
}

template <typename Container, typename T = typename Container::value_type>
default_init_vector<T> parallel_copy(Container const &data) {
  default_init_vector<T> vec(data.size());
  parallel_for(0ull, data.size(), [&](std::size_t i) { vec[i] = data[i]; });
  return vec;
}

template <typename Container, typename F>
void parallel_init(Container &data, F &&f) {
  parallel_for(0ull, data.size(), [&](std::size_t i) { data[i] = f(i); });
}

template <typename WeightedEdge>
Edge get_unweighted_edge(WeightedEdge const &wedge) {
  return Edge{wedge.get_src(), wedge.get_dst()};
}

template <typename EdgeType> EdgeType flip_edge(EdgeType const &edge) {
  EdgeType flipped_edge = edge;
  auto src = edge.get_src();
  auto dst = edge.get_dst();
  flipped_edge.set_src(dst);
  flipped_edge.set_dst(src);
  return flipped_edge;
}

/***
 * @brief Returns a integer of type T with all bits set to but the
 * inverse_bit_pos counting from the most signficiatn bit (0-indexed).
 */
template <typename T> constexpr T compute_bit_mask(int inverse_bit_pos) {
  static_assert(std::is_integral_v<T>, "T must be an integral type");
  static_assert(std::is_unsigned_v<T>, "T must be an unsigned type");
  return T{1} << (std::numeric_limits<T>::digits - (inverse_bit_pos + 1));
}

template <typename T> constexpr T set_bit(T value, int inverse_bit_position) {
  return value | compute_bit_mask<T>(inverse_bit_position);
}

template <typename T> constexpr T clear_bit(T value, int inverse_bit_position) {
  return value & ~compute_bit_mask<T>(inverse_bit_position);
}

template <typename T>
constexpr bool is_bit_set(T value, int inverse_bit_position) {
  return (value & compute_bit_mask<T>(inverse_bit_position)) != 0;
}

template <typename T> T ceil_div(T numerator, T denominator) {
  KASSERT(numerator >= 0);
  KASSERT(denominator > 0);
  return (numerator + denominator - 1) / denominator;
}

template <typename Container> void dump(Container &&cont) {
  cont.clear();
  Container(std::move(cont));
}

template <typename T, typename P>
auto partition(std::span<T> range, P &&predicate) {
  auto true_elems = parlay::filter(range, predicate);
  auto false_elems = parlay::filter(range, std::not_fn(predicate));
  KASSERT(true_elems.size() + false_elems.size() == range.size());

  std::span<T> tr = range.first(true_elems.size());
  std::span<T> fr = range.subspan(true_elems.size());
  parallel_for(0, tr.size(), [&](std::size_t i) { tr[i] = true_elems[i]; });
  parallel_for(0, fr.size(), [&](std::size_t i) { fr[i] = false_elems[i]; });
  return std::make_pair(tr, fr);
}

/// @brief For each element in range at most one predicate can be true.
template <typename T, typename P1, typename P2>
auto bucketize(std::span<T> range, P1 &&pred1, P2 &&pred2) {
  auto elems1 = parlay::filter(range, pred1);
  auto elems2 = parlay::filter(range, pred2);
  KASSERT(elems1.size() + elems2.size() <= range.size());

  std::span<T> r1 = range.first(elems1.size());
  std::span<T> r2 = range.subspan(elems1.size());
  parallel_for(0, r1.size(), [&](std::size_t i) { r1[i] = elems1[i]; });
  parallel_for(0, r2.size(), [&](std::size_t i) { r2[i] = elems2[i]; });
  return std::make_pair(r1, r2);
}

/// @brief For each element in range at most one predicate can be true.
template <typename Range, typename P1, typename P2>
auto split(Range range, P1 &&pred1, P2 &&pred2) {
  auto num_elems1 = parlay::count_if(range, pred1);
  auto num_elems2 = parlay::count_if(range, pred2);
  default_init_vector<typename Range::value_type> elems1(num_elems1);
  default_init_vector<typename Range::value_type> elems2(num_elems2);
  parlay::filter_into_uninitialized(range, elems1, pred1);
  parlay::filter_into_uninitialized(range, elems2, pred2);
  KASSERT(elems1.size() + elems2.size() <= range.size());
  return std::pair(std::move(elems1), std::move(elems2));
}

/// @brief For debugging purposes only.
template <typename T>
std::vector<T> get_standard_vector(std::span<std::atomic<T>> atomic_data) {
  std::vector<T> data;
  for (const auto &elem : atomic_data) {
    data.push_back(elem.load());
  }
  return data;
}

} // namespace kamsta
