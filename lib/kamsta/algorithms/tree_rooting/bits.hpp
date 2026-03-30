#pragma once

#include <cstdint>
#include <limits>

namespace kamsta::bits {

constexpr std::uint64_t root_flag_mask = std::uint64_t(1) << (std::numeric_limits<std::uint64_t>::digits - 1);

[[nodiscard]] constexpr auto set_root_flag(std::uint64_t value) noexcept -> std::uint64_t {
    return value | root_flag_mask;
}

[[nodiscard]] constexpr auto clear_root_flag(std::uint64_t value) noexcept -> std::uint64_t {
    return value & ~root_flag_mask;
}

[[nodiscard]] constexpr auto has_root_flag(std::uint64_t value) noexcept -> bool {
    return (value & root_flag_mask) != 0;
}
} // namespace kamsta::bits
