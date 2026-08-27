cmake_minimum_required(VERSION 3.26)
project(kamsta LANGUAGES CXX)

option(KAMSTA_BUILD_BENCHMARKS "Build the benchmark executable" ${PROJECT_IS_TOP_LEVEL})
# Defaults ON as a subproject too: this library is what the mst_benchmark repo consumes, and it
# builds no executable of its own.
option(KAMSTA_BUILD_BENCHMARK_ADAPTER
       "Build the mst_benchmark adapter library (kamsta::benchmark_adapter)" ON)
# Must not default to ON: as a subproject this would build kamsta's gtest suite and call
# enable_testing()/include(CTest) from a subdirectory of the consumer.
option(KAMSTA_BUILD_TESTS "Build tests" ${PROJECT_IS_TOP_LEVEL})

set(KAMSTA_WARNINGS
    ""
    CACHE STRING "Semicolon-separated warning flags for the kamsta target")
set(SPDLOG_ACTIVE_LEVEL
    "SPDLOG_LEVEL_DEBUG"
    CACHE STRING "Value used for SPDLOG_ACTIVE_LEVEL")

include(cmake/dependencies.cmake)

add_library(base_target INTERFACE)
target_link_libraries(base_target INTERFACE tlx)
target_link_libraries(base_target INTERFACE KaGen::KaGen kamping::kamping kamping::v2
                                            kassert::kassert kadis parlay)
target_include_directories(base_target
                           INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(KAMSTA_WARNINGS)
  message(STATUS "Applying custom warnings: ${KAMSTA_WARNINGS}")
  separate_arguments(KAMSTA_WARNINGS)
  target_compile_options(base_target INTERFACE ${KAMSTA_WARNINGS})
endif()

set(MPI_DETERMINE_LIBRARY_VERSION TRUE)
find_package(MPI REQUIRED)
message("MPI_CXX_LIBRARY 1.10:"  ${MPI_CXX_LIBRARY_VERSION_STRING})
find_package(TBB REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory(extern/growt/growt EXCLUDE_FROM_ALL)
add_library(growt INTERFACE)
target_include_directories(
  growt SYSTEM
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/extern/growt>)
target_include_directories(
  growt SYSTEM
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/extern/growt/growt>
)

target_link_libraries(base_target INTERFACE growt)
target_link_libraries(base_target INTERFACE ips4o)

if(SPDLOG_ACTIVE_LEVEL)
  target_compile_definitions(
    base_target INTERFACE SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
  message(STATUS "SPDLOG_ACTIVE_LEVEL set to ${SPDLOG_ACTIVE_LEVEL}")
else()
  message(
    WARNING
      "SPDLOG_ACTIVE_LEVEL is empty; SPDLOG_ACTIVE_LEVEL will not be defined")
endif()

# option(USE_ADDRESS_SANITIZER "Compile with Thread Sanitizer enabled" OFF)
# if(USE_ADDRESS_SANITIZER) message("USE_ADDRESS_SANITIZER: "
# ${USE_ADDRESS_SANITIZER}) target_compile_options(base_target INTERFACE
# -fsanitize=address -g -fno-omit-frame-pointer) target_link_options(base_target
# INTERFACE -fsanitize=address) endif()

add_subdirectory(lib)

# cmake/presets/mst-benchmark-support-flags.json is a verbatim copy of the support library's own
# flags preset. It has to be a copy: CMakePresets "include" is resolved before configure, so it
# cannot point into the not-yet-fetched source tree. Warn when the copy goes stale.
#
# Only relevant standalone. As a subproject the enclosing project owns the presets, and its own copy
# is the one that has to stay in sync.
if(PROJECT_IS_TOP_LEVEL)
  FetchContent_GetProperties(mst_benchmark_support SOURCE_DIR _mst_bs_src)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E compare_files
            "${CMAKE_CURRENT_LIST_DIR}/cmake/presets/mst-benchmark-support-flags.json"
            "${_mst_bs_src}/cmake/presets/flags.json"
    RESULT_VARIABLE _mst_bs_presets_differ
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT _mst_bs_presets_differ EQUAL 0)
    message(WARNING "cmake/presets/mst-benchmark-support-flags.json differs from the fetched "
                    "mst_benchmark_support copy — re-sync it to keep the build flags aligned.")
  endif()
endif()

if(KAMSTA_BUILD_BENCHMARKS OR KAMSTA_BUILD_BENCHMARK_ADAPTER)
  add_subdirectory(benchmarks)
endif()

if(KAMSTA_BUILD_TESTS)
  enable_testing()
  include(CTest)
  add_subdirectory(extern)
  add_subdirectory(tests)
endif()
