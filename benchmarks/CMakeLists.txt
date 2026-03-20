FetchContent_Declare(
  cmake_git_version_tracking
  GIT_REPOSITORY https://github.com/niklas-uhl/cmake-git-version-tracking
  GIT_TAG master)
FetchContent_MakeAvailable(cmake_git_version_tracking)

FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json
  GIT_TAG v3.12.0
  GIT_SHALLOW ON
  SYSTEM)
FetchContent_Declare(
  cli11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11
  GIT_TAG v2.5.0
  GIT_SHALLOW ON
  SYSTEM)
FetchContent_Declare(
  kamping-spdlog-adapter
  GIT_REPOSITORY https://github.com/kamping-site/kamping-spdlog-adapter
  GIT_TAG main
  GIT_SHALLOW ON)
FetchContent_Declare(
  kamping-nlohmann-json-adapter
  GIT_REPOSITORY https://github.com/kamping-site/kamping-nlohmann-json-adaptor
  GIT_TAG 9685077
  GIT_SHALLOW ON)
FetchContent_MakeAvailable(nlohmann_json cli11 kamping-spdlog-adapter
                           kamping-nlohmann-json-adapter)

add_executable(mst_benchmark)
target_sources(
  mst_benchmark
  PRIVATE mst.cpp
          detail/algorithm.cpp
          detail/algorithm_boruvka.cpp
          detail/algorithm_filter_boruvka.cpp
          detail/algorithm_boruvka_allreduce.cpp
          detail/algorithm_gather_kruskal.cpp
          detail/algorithm_factory.cpp
          detail/graph_generation.cpp
          detail/result_verification.cpp
  PRIVATE FILE_SET
          HEADERS
          BASE_DIRS
          ${CMAKE_CURRENT_SOURCE_DIR}
          ${CMAKE_CURRENT_BINARY_DIR}
          FILES
          detail/algorithm.hpp
          detail/algorithm_factory.hpp
          detail/graph_generation.hpp
          detail/result_verification.hpp)

target_link_libraries(
  mst_benchmark
  PRIVATE base_target
          kadis
          Backward::Interface
          KaGen::KaGen
          boruvka_algorithms
          CLI11::CLI11
          nlohmann_json::nlohmann_json
          kamping::spdlog-adapter
          kamping::nlohmann-json-adapter
          kassert::kassert)
target_compile_features(mst_benchmark PRIVATE cxx_std_23)

target_compile_options(
  mst_benchmark
  PRIVATE "-Wall"
          "-Wextra"
          "-Wpedantic"
          "-Wnon-virtual-dtor"
          "-Woverloaded-virtual"
          "-Wshadow"
          "-Wundef"
          "-Wunreachable-code"
          "-Wunused")
