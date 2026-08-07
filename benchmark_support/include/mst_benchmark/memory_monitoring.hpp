#pragma once

#include <functional>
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

namespace mst::benchmark {

enum class MemoryLogLevel { none, root_only, all, min_max_avg };

inline long get_max_memory_kb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
}

inline double get_max_memory_mb() {
    return static_cast<double>(get_max_memory_kb()) / 1000.;
}

inline void log_memory(MemoryLogLevel level, std::string_view description, double memory_mb) {
    if (level == MemoryLogLevel::none) {
        return;
    }

    if (level == MemoryLogLevel::min_max_avg) {
        auto const&  comm    = kamping::comm_world();
        double const min_val = comm.allreduce_single(kamping::send_buf(memory_mb), kamping::op(kamping::ops::min<>{}));
        double const max_val = comm.allreduce_single(kamping::send_buf(memory_mb), kamping::op(kamping::ops::max<>{}));
        double const sum_val = comm.allreduce_single(kamping::send_buf(memory_mb), kamping::op(std::plus<>{}));
        double const avg_val = sum_val / static_cast<double>(comm.size());
        if (auto logger = spdlog::get("root")) {
            logger->info("memory {}: min={} max={} avg={}", description, min_val, max_val, avg_val);
        }
        return;
    }

    auto logger = (level == MemoryLogLevel::root_only) ? spdlog::get("root") : spdlog::get("gather");
    if (logger) {
        logger->info("memory {}: {}", description, memory_mb);
    }
}

} // namespace mst::benchmark
