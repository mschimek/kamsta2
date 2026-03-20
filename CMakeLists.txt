cmake_minimum_required(VERSION 3.26)
project(KaMSTa)

include(FetchContent)

set(KAMSTA_WARNINGS
    ""
    CACHE STRING "Semicolon-separated warning flags for the kamsta target")

FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG 11.0.2
  GIT_SHALLOW ON
  SYSTEM FIND_PACKAGE_ARGS 11.0)
set(SPDLOG_FMT_EXTERNAL ON)
FetchContent_Declare(
  spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog
  GIT_TAG v1.16.0
  GIT_SHALLOW ON
  SYSTEM)
FetchContent_MakeAvailable(fmt spdlog)
FetchContent_Declare(
  kaval
  GIT_REPOSITORY https://github.com/niklas-uhl/kaval.git
  GIT_TAG 7bcc45d
  SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/kaval)

FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping.git
  GIT_TAG 97387a6
  SYSTEM)

FetchContent_Declare(
  cli11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
  GIT_TAG v2.3.2
  SYSTEM)

FetchContent_Declare(
  magic-enum
  GIT_REPOSITORY https://github.com/Neargye/magic_enum.git
  GIT_TAG v0.9.7
  SYSTEM)

message(STATUS "CMAKE_CXX_FLAGS before tlx: ${CMAKE_CXX_FLAGS}")
set(_ORIGINAL_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
FetchContent_Declare(
  tlx
  GIT_REPOSITORY https://github.com/tlx/tlx.git
  GIT_TAG cf83363
  SYSTEM)
FetchContent_MakeAvailable(tlx)
set(CMAKE_CXX_FLAGS ${_ORIGINAL_CXX_FLAGS})

message(STATUS "CMAKE_CXX_FLAGS before ips4o:  ${CMAKE_CXX_FLAGS}")

FetchContent_Declare(
  ips4o
  GIT_REPOSITORY https://github.com/mschimek/ips4o.git
  GIT_TAG eb30352
  SYSTEM)
FetchContent_MakeAvailable(ips4o)
message(STATUS "CMAKE_CXX_FLAGS before kadis: ${CMAKE_CXX_FLAGS}")

FetchContent_Declare(
  kadis
  GIT_REPOSITORY https://github.com/mschimek/KaDiS.git
  GIT_TAG 868a0e7
  SYSTEM)

FetchContent_MakeAvailable(kaval kamping cli11 magic-enum kadis)

FetchContent_Declare(
  kassert
  GIT_REPOSITORY https://github.com/kamping-site/kassert.git
  GIT_TAG a01c484
  SYSTEM)

FetchContent_MakeAvailable(kassert)

FetchContent_Declare(
  bakward-mpi
  GIT_REPOSITORY https://github.com/kamping-site/bakward-mpi.git
  GIT_TAG d53ecf1
  SYSTEM)

FetchContent_MakeAvailable(bakward-mpi)

FetchContent_Declare(
  parlaylib
  GIT_REPOSITORY https://github.com/mschimek/parlaylib.git
  GIT_TAG fa366f4
  SYSTEM)

FetchContent_Declare(
  kamping-spdlog-adapter
  GIT_REPOSITORY https://github.com/kamping-site/kamping-spdlog-adapter
  GIT_TAG main
  GIT_SHALLOW ON)
FetchContent_MakeAvailable(kamping-spdlog-adapter)

FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json
  GIT_TAG v3.12.0
  GIT_SHALLOW ON
  SYSTEM)

FetchContent_MakeAvailable(nlohmann_json)

set(SPDLOG_ACTIVE_LEVEL
    "SPDLOG_LEVEL_DEBUG"
    CACHE STRING "Value used for SPDLOG_ACTIVE_LEVEL")

set(KAGEN_USE_SPARSEHASH OFF)
set(KAGEN_ENABLE_BRAIN_GRAPH OFF)
FetchContent_Declare(
  kagen
  GIT_REPOSITORY https://github.com/KarlsruheGraphGeneration/KaGen.git
  GIT_TAG 13c98fe
  SYSTEM)

FetchContent_MakeAvailable(kagen parlaylib)

message(STATUS "CMAKE_CXX_FLAGS after configuring deps:  ${CMAKE_CXX_FLAGS}")

add_library(kamping_nlohmann_json_adapter INTERFACE)
target_sources(
  kamping_nlohmann_json_adapter
  INTERFACE FILE_SET HEADERS BASE_DIRS include FILES
            include/kamping/nlohmann_json_adapter/printer.hpp)
target_link_libraries(kamping_nlohmann_json_adapter
                      INTERFACE kamping::kamping nlohmann_json::nlohmann_json)
add_library(kamping::nlohmann_json_adapter ALIAS kamping_nlohmann_json_adapter)

add_library(base_target INTERFACE)
target_link_libraries(base_target INTERFACE tlx)
target_link_libraries(
  base_target
  INTERFACE KaGen::KaGen
            kamping::kamping
            kassert::kassert
            CLI11::CLI11
            kamping::spdlog-adapter
            nlohmann_json::nlohmann_json
            kamping::nlohmann_json_adapter
            kadis
            magic_enum::magic_enum
            parlay)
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
message("MPI_CXX_LIBRARY 1.10:", ${MPI_CXX_LIBRARY_VERSION_STRING})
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
target_compile_options(base_target INTERFACE ${KAMSTA_WARNINGS})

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

add_subdirectory(include)
add_subdirectory(benchmarks)

enable_testing()
include(CTest)
add_subdirectory(extern)
add_subdirectory(tests)
