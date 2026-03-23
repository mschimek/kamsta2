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
  GIT_TAG 678a15d
  GIT_SHALLOW ON)
FetchContent_Declare(
  magic-enum
  GIT_REPOSITORY https://github.com/Neargye/magic_enum.git
  GIT_TAG v0.9.7
  SYSTEM)

FetchContent_MakeAvailable(nlohmann_json cli11 kamping-spdlog-adapter
                           kamping-nlohmann-json-adapter magic-enum)

add_executable(${CMAKE_PROJECT_NAME}_benchmark)
target_sources(
  ${CMAKE_PROJECT_NAME}_benchmark
  PRIVATE mst.cpp
          detail/algorithm.cpp
          detail/algorithm_boruvka.cpp
          detail/algorithm_filter_boruvka.cpp
          detail/algorithm_boruvka_allreduce.cpp
          detail/algorithm_gather_kruskal.cpp
          detail/algorithm_factory.cpp
          detail/parsing.cpp
          detail/graph_generation.cpp
          detail/reporting.cpp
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
          detail/reporting.hpp
          detail/parsing.hpp
          detail/result_verification.hpp)

target_link_libraries(
  ${CMAKE_PROJECT_NAME}_benchmark
  PRIVATE ${CMAKE_PROJECT_NAME}_mst_algorithms
          cmake_git_version_tracking
          kamping::kamping
          parlay
          kadis
          Backward::Interface
          KaGen::KaGen
          CLI11::CLI11
          nlohmann_json::nlohmann_json
          kamping::spdlog-adapter
          kamping::nlohmann-json-adapter
          magic_enum::magic_enum
          kassert::kassert)
target_compile_features(${CMAKE_PROJECT_NAME}_benchmark PRIVATE cxx_std_23)
target_compile_options(${CMAKE_PROJECT_NAME}_benchmark
                       PRIVATE ${KAMSTA_WARNINGS})
target_compile_definitions(${CMAKE_PROJECT_NAME}_benchmark
                           PRIVATE SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
