cmake_minimum_required(VERSION 3.26)

# Self-contained by design: own project(), own dependencies, no enclosing-project variables or
# paths. Guard: `cmake -S benchmark_support -B <dir>` must configure standalone.
project(mst_benchmark_support LANGUAGES CXX)

set(SPDLOG_ACTIVE_LEVEL
    "SPDLOG_LEVEL_DEBUG"
    CACHE STRING "Value used for SPDLOG_ACTIVE_LEVEL")

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_version.cmake)

# Build settings recorded into every report, see cmake/build_config.hpp.in.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _mst_bs_config)
set(MST_BENCHMARK_SUPPORT_CXX_FLAGS_CONFIG "${CMAKE_CXX_FLAGS_${_mst_bs_config}}")
mst_benchmark_support_git_version("${CMAKE_CURRENT_SOURCE_DIR}" MST_BENCHMARK_SUPPORT_VERSION)
FetchContent_GetProperties(kagen SOURCE_DIR _mst_bs_kagen_src)
mst_benchmark_support_git_version("${_mst_bs_kagen_src}" MST_BENCHMARK_SUPPORT_KAGEN_VERSION)
configure_file(cmake/build_config.hpp.in
               "${CMAKE_CURRENT_BINARY_DIR}/generated/mst_benchmark/build_config.hpp" @ONLY)

add_library(mst_benchmark_support)
add_library(mst_benchmark::support ALIAS mst_benchmark_support)

target_sources(
  mst_benchmark_support
  PRIVATE src/parsing.cpp
          src/reporting.cpp
  PUBLIC FILE_SET
         HEADERS
         BASE_DIRS
         ${CMAKE_CURRENT_SOURCE_DIR}/include
         FILES
         include/mst_benchmark/algorithm.hpp
         include/mst_benchmark/configuration.hpp
         include/mst_benchmark/edge.hpp
         include/mst_benchmark/enum_map.hpp
         include/mst_benchmark/graph_generation.hpp
         include/mst_benchmark/memory_monitoring.hpp
         include/mst_benchmark/parsing.hpp
         include/mst_benchmark/reporting.hpp
         include/mst_benchmark/result_verification.hpp
         include/mst_benchmark/run_experiments.hpp
         include/mst_benchmark/serialization.hpp
         include/mst_benchmark/utils.hpp)

target_include_directories(mst_benchmark_support
                           PUBLIC "${CMAKE_CURRENT_BINARY_DIR}/generated")

target_link_libraries(
  mst_benchmark_support
  PUBLIC MPI::MPI_CXX
         OpenMP::OpenMP_CXX
         kamping::kamping
         KaGen::KaGen
         CLI11::CLI11
         nlohmann_json::nlohmann_json
         magic_enum::magic_enum
         spdlog::spdlog
         fmt::fmt
         kamping::spdlog-adapter
         kamping::nlohmann-json-adapter
         cmake_git_version_tracking)

target_compile_features(mst_benchmark_support PUBLIC cxx_std_23)
target_compile_definitions(mst_benchmark_support
                           PUBLIC SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
