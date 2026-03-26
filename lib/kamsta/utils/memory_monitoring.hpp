#pragma once

#include <string_view>
#include <sys/resource.h>

#include <kamping/collectives/allreduce.hpp>
#include <kamping/communicator.hpp>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <spdlog/spdlog.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace kamsta {

enum class MemoryConsumptionLogLevel { none, root_only, all, min_max_avg };

inline long get_max_memory_kb() {
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_maxrss;
}

inline double get_max_memory_mb() {
  return static_cast<double>(get_max_memory_kb()) / 1000.;
}

inline void log_memory(MemoryConsumptionLogLevel level,
                       std::string_view description, double memory_mb) {
  if (level == MemoryConsumptionLogLevel::none)
    return;

  if (level == MemoryConsumptionLogLevel::min_max_avg) {
    auto const& comm = kamping::comm_world();
    double const min_val = comm.allreduce_single(
        kamping::send_buf(memory_mb), kamping::op(kamping::ops::min<>{}));
    double const max_val = comm.allreduce_single(
        kamping::send_buf(memory_mb), kamping::op(kamping::ops::max<>{}));
    double const sum_val = comm.allreduce_single(
        kamping::send_buf(memory_mb), kamping::op(std::plus<>{}));
    double const avg_val = sum_val / static_cast<double>(comm.size());
    auto logger = spdlog::get("root");
    if (logger)
      logger->info("memory {}: min={} max={} avg={}", description, min_val,
                   max_val, avg_val);
    return;
  }

  auto logger = (level == MemoryConsumptionLogLevel::root_only)
                    ? spdlog::get("root")
                    : spdlog::get("gather");
  if (logger)
    logger->info("memory {}: {}", description, memory_mb);
}

} // namespace kamsta
