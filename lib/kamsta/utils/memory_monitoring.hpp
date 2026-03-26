#pragma once

#include <sys/resource.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace kamsta {

enum class MemoryConsumptionLogLevel { none, root_only, all };

inline long get_max_memory_kb() {
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_maxrss;
}

inline double get_max_memory_mb() {
  return static_cast<double>(get_max_memory_kb()) / 1000.;
}

template <typename... Args>
void log_memory(MemoryConsumptionLogLevel level,
                spdlog::format_string_t<Args...> fmt, Args&&... args) {
  if (level == MemoryConsumptionLogLevel::none)
    return;
  auto logger = (level == MemoryConsumptionLogLevel::root_only)
                    ? spdlog::get("root")
                    : spdlog::get("gather");
  if (logger)
    logger->info(fmt, std::forward<Args>(args)...);
}

} // namespace kamsta
