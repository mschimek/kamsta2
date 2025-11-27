#pragma once

#include <sys/resource.h>

namespace kamsta {

inline long get_max_memory_kb() {
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_maxrss;
}

inline double get_max_memory_mb() {
  return static_cast<double>(get_max_memory_kb()) / 1000.;
}

} // namespace kamsta
