#pragma once

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include "spdlog/fmt/bundled/ostream.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <cstddef>
#include <ostream>

namespace kamsta {
template <typename T> struct IndexValue {
  std::size_t index;
  T value;
  IndexValue() = default;
  IndexValue(std::size_t index_, T value_) : index{index_}, value{value_} {}
  friend std::ostream &operator<<(std::ostream &out,
                                  const IndexValue &index_value) {
    return out << "(" << index_value.index << ", " << index_value.value << ")";
  }
};

} // namespace kamsta
//
template <typename T>
struct fmt::formatter<kamsta::IndexValue<T>> : fmt::ostream_formatter {};
