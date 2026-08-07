#pragma once

#include <map>
#include <string>

#include <magic_enum/magic_enum.hpp>

namespace mst::benchmark {

/// Name -> value map for CLI11's CheckedTransformer, derived from the enumerator names.
template <typename Enum>
auto string_map() -> std::map<std::string, Enum> {
    std::map<std::string, Enum> result;
    for (auto const& entry: magic_enum::enum_entries<Enum>()) {
        result.emplace(entry.second, entry.first);
    }
    return result;
}

inline auto normalize_hyphens(std::string s) -> std::string {
    std::replace(s.begin(), s.end(), '-', '_');
    return s;
}

} // namespace mst::benchmark
