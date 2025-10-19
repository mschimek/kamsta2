#pragma once

#include "spdlog/fmt/bundled/ostream.h"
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
