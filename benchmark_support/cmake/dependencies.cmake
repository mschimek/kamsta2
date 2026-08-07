# Declared unconditionally: FetchContent_Declare is first-wins, so an enclosing project's pin
# wins in-tree and these take effect only standalone.

include(FetchContent)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG 11.0.2
  GIT_SHALLOW ON
  SYSTEM EXCLUDE_FROM_ALL
  FIND_PACKAGE_ARGS 11.0)

set(SPDLOG_FMT_EXTERNAL ON)
FetchContent_Declare(
  spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog
  GIT_TAG v1.16.0
  GIT_SHALLOW ON
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_Declare(
  kassert
  GIT_REPOSITORY https://github.com/kamping-site/kassert.git
  GIT_TAG a01c484
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping.git
  GIT_TAG da23d31
  SYSTEM EXCLUDE_FROM_ALL)

set(KAGEN_USE_SPARSEHASH OFF)
set(KAGEN_ENABLE_BRAIN_GRAPH OFF)
FetchContent_Declare(
  kagen
  GIT_REPOSITORY https://github.com/KarlsruheGraphGeneration/KaGen.git
  GIT_TAG 6827225
  SYSTEM EXCLUDE_FROM_ALL)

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
  magic-enum
  GIT_REPOSITORY https://github.com/Neargye/magic_enum.git
  GIT_TAG v0.9.7
  SYSTEM)

FetchContent_Declare(
  cmake_git_version_tracking
  GIT_REPOSITORY https://github.com/niklas-uhl/cmake-git-version-tracking
  GIT_TAG master)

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

FetchContent_MakeAvailable(
  fmt
  spdlog
  kassert
  kamping
  kagen
  nlohmann_json
  cli11
  magic-enum
  cmake_git_version_tracking
  kamping-spdlog-adapter
  kamping-nlohmann-json-adapter)
