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

include(FetchContent)

set(KAMSTA_WARNINGS
    ""
    CACHE STRING "Semicolon-separated warning flags for the kamsta target")
set(SPDLOG_ACTIVE_LEVEL
    "SPDLOG_LEVEL_DEBUG"
    CACHE STRING "Value used for SPDLOG_ACTIVE_LEVEL")

FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG 11.0.2
  GIT_SHALLOW ON
  SYSTEM
  EXCLUDE_FROM_ALL
  FIND_PACKAGE_ARGS 11.0
  )

set(SPDLOG_FMT_EXTERNAL ON)
FetchContent_Declare(
  spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog
  GIT_TAG v1.16.0
  GIT_SHALLOW ON
  SYSTEM EXCLUDE_FROM_ALL)
# Experiment runner, not a build dependency: no target comes out of it, and SOURCE_DIR writes into
# this repo. As a subproject that checkout is the consumer's business, so only fetch it standalone.
if(PROJECT_IS_TOP_LEVEL)
  FetchContent_Declare(
    kaval
    GIT_REPOSITORY https://github.com/niklas-uhl/kaval.git
    GIT_TAG main
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/kaval)
  FetchContent_MakeAvailable(kaval)
endif()

FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping.git
  # Must stay recent enough to share the `kamping-types` module with kamping_v2: kamping_v2's
  # mpi-core includes <kamping/types/reduce_ops.hpp>, which redefines `kamping::ops::*` against
  # any kamping older than the kamping-types split (e.g. the previous pin 97387a6 / v0.2.0).
  GIT_TAG e403f9e
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_Declare(
  kamping_v2
  GIT_REPOSITORY https://github.com/kamping-site/kamping-v2.git
  GIT_TAG f8ebd20
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_Declare(
  kassert
  GIT_REPOSITORY https://github.com/kamping-site/kassert.git
  GIT_TAG a01c484
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_Declare(
  bakward-mpi
  GIT_REPOSITORY https://github.com/kamping-site/bakward-mpi.git
  GIT_TAG c891653
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_MakeAvailable(kamping kamping_v2 kassert fmt spdlog bakward-mpi)

# TODO fix in kamping_v2: mpi-core defines KAMPING_ASSERT_ASSERTION_LEVEL as a fallback for being used
# without kamping v1, but does not guard it on kamping v1 being absent. We link both, so both values
# reach the command line and which one wins depends on target traversal order. Workaround: drop the
# fallback here.
if (TARGET mpi_core)
  get_target_property(_mpi_core_defs mpi_core INTERFACE_COMPILE_DEFINITIONS)
  if (_mpi_core_defs)
    list(FILTER _mpi_core_defs EXCLUDE REGEX "KAMPING_ASSERT_ASSERTION_LEVEL")
    set_property(TARGET mpi_core PROPERTY INTERFACE_COMPILE_DEFINITIONS "${_mpi_core_defs}")
  endif ()
  unset(_mpi_core_defs)
endif ()

FetchContent_Declare(
  mlx
  GIT_REPOSITORY https://github.com/mschimek/mlx.git
  GIT_TAG main
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_MakeAvailable(mlx)

FetchContent_Declare(
  parlaylib
  GIT_REPOSITORY https://github.com/mschimek/parlaylib.git
  GIT_TAG fa366f4
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_MakeAvailable(parlaylib)

message(STATUS "CMAKE_CXX_FLAGS before tlx: ${CMAKE_CXX_FLAGS}")
message(STATUS "CMAKE_CXX_FLAGS_RELEASE before tlx: ${CMAKE_CXX_FLAGS_RELEASE}")
set(_ORIGINAL_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
FetchContent_Declare(
  tlx
  GIT_REPOSITORY https://github.com/tlx/tlx.git
  GIT_TAG 2dd63ab
  SYSTEM EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(tlx)
set(CMAKE_CXX_FLAGS ${_ORIGINAL_CXX_FLAGS})

message(STATUS "CMAKE_CXX_FLAGS before ips4o:  ${CMAKE_CXX_FLAGS}")
message(
  STATUS "CMAKE_CXX_FLAGS_RELEASE before ips4o: ${CMAKE_CXX_FLAGS_RELEASE}")

FetchContent_Declare(
  ips4o
  GIT_REPOSITORY https://github.com/mschimek/ips4o.git
  GIT_TAG eb30352
  SYSTEM EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ips4o)
message(STATUS "CMAKE_CXX_FLAGS before kadis: ${CMAKE_CXX_FLAGS}")
message(
  STATUS "CMAKE_CXX_FLAGS_RELEASE before kadis: ${CMAKE_CXX_FLAGS_RELEASE}")

FetchContent_Declare(
  kadis
  GIT_REPOSITORY https://github.com/mschimek/KaDiS.git
  GIT_TAG 868a0e7
  SYSTEM EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(kadis)

# Unconditional, although only the benchmarks use the harness itself: KaGen comes with it, and both
# base_target below and tests/ link KaGen::KaGen regardless of the benchmark options. The declare is
# first-wins, so an enclosing project's pin takes precedence over this one.
FetchContent_Declare(
  mst_benchmark_support
  GIT_REPOSITORY https://github.com/mschimek/mst_benchmark_support.git
  GIT_TAG 7d2421c583c)
FetchContent_MakeAvailable(mst_benchmark_support)

message(STATUS "CMAKE_CXX_FLAGS after configuring deps:  ${CMAKE_CXX_FLAGS}")
message(
  STATUS
    "CMAKE_CXX_FLAGS_RELEASE after configuring deps: ${CMAKE_CXX_FLAGS_RELEASE}"
)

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

set(RQUICK_WITHOUT_OPENMP ON)

set(MPI_DETERMINE_LIBRARY_VERSION TRUE)
find_package(MPI REQUIRED)
message("MPI_CXX_LIBRARY 1.10:"  ${MPI_CXX_LIBRARY_VERSION_STRING})
find_package(TBB REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory(external2/growt/growt EXCLUDE_FROM_ALL)
add_library(growt INTERFACE)
target_include_directories(
  growt SYSTEM
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external2/growt>)
target_include_directories(
  growt SYSTEM
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external2/growt/growt>
)

target_compile_definitions(kadis PRIVATE RQUICK_WITHOUT_OPENMP)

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
