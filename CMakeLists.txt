cmake_minimum_required(VERSION 3.26)
project(KaMSTa)

include(FetchContent)

set(KAMSTA_WARNINGS "" CACHE STRING
    "Semicolon-separated warning flags for the the kamsta target")

FetchContent_Declare(
  kaval
  GIT_REPOSITORY https://github.com/niklas-uhl/kaval.git
  GIT_TAG 7bcc45d
  SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/kaval)

FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping.git
  GIT_TAG 1effe84
  SYSTEM)

FetchContent_Declare(
  cli11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
  GIT_TAG v2.3.2
  SYSTEM)

FetchContent_Declare(magic-enum
  GIT_REPOSITORY  https://github.com/Neargye/magic_enum.git
  GIT_TAG         v0.9.7
  SYSTEM
)

message(STATUS "CMAKE_CXX_FLAGS before tlx: ${CMAKE_CXX_FLAGS}")
set(_ORIGINAL_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
FetchContent_Declare(tlx
  GIT_REPOSITORY  https://github.com/tlx/tlx.git
  pdIT_TAG         cf83363
  SYSTEM
)
FetchContent_MakeAvailable(tlx)
set(CMAKE_CXX_FLAGS ${_ORIGINAL_CXX_FLAGS})

message(STATUS "CMAKE_CXX_FLAGS before ips4o:  ${CMAKE_CXX_FLAGS}")

FetchContent_Declare(ips4o
  GIT_REPOSITORY  https://github.com/mschimek/ips4o.git
  GIT_TAG         eb30352
  SYSTEM
)
FetchContent_MakeAvailable(ips4o)
message(STATUS "CMAKE_CXX_FLAGS before kadis: ${CMAKE_CXX_FLAGS}")

FetchContent_Declare(kadis
  GIT_REPOSITORY  https://github.com/mschimek/KaDiS.git
  GIT_TAG         868a0e7
  SYSTEM
)

FetchContent_MakeAvailable(kaval kamping cli11 magic-enum kadis)

FetchContent_Declare(
  bakward-mpi
  GIT_REPOSITORY https://github.com/kamping-site/bakward-mpi.git
  GIT_TAG d53ecf1
  SYSTEM)

FetchContent_MakeAvailable(bakward-mpi)

FetchContent_Declare(parlaylib
  GIT_REPOSITORY  https://github.com/mschimek/parlaylib.git
  GIT_TAG         fa366f4
  SYSTEM
)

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

set(SPDLOG_ACTIVE_LEVEL "SPDLOG_LEVEL_DEBUG" CACHE STRING "Value used for SPDLOG_ACTIVE_LEVEL")




set(KAGEN_USE_SPARSEHASH OFF)
set(KAGEN_ENABLE_BRAIN_GRAPH OFF)
FetchContent_Declare(
  kagen
  GIT_REPOSITORY https://github.com/KarlsruheGraphGeneration/KaGen.git
  GIT_TAG 27b8367
  SYSTEM)

FetchContent_MakeAvailable(
  kagen
  parlaylib
)


message(STATUS "CMAKE_CXX_FLAGS after configuring deps:  ${CMAKE_CXX_FLAGS}")


add_library(kamping_nlohmann_json_adapter INTERFACE)
target_sources(
  kamping_nlohmann_json_adapter
  INTERFACE FILE_SET HEADERS BASE_DIRS include FILES
            include/kamping/nlohmann_json_adapter/printer.hpp)
target_link_libraries(kamping_nlohmann_json_adapter
                      INTERFACE kamping::kamping nlohmann_json::nlohmann_json)
add_library(kamping::nlohmann_json_adapter ALIAS kamping_nlohmann_json_adapter)


add_library(base_target2 INTERFACE )
target_link_libraries(base_target2 INTERFACE tlx)
target_link_libraries(base_target2 INTERFACE KaGen::KaGen kamping::kamping CLI11::CLI11 kamping::spdlog-adapter nlohmann_json::nlohmann_json kamping::nlohmann_json_adapter kadis magic_enum::magic_enum parlay)
target_include_directories(base_target2 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if (KAMSTA_WARNINGS)
 message(STATUS "Applying custom warnings: ${KAMSTA_WARNINGS}")
 separate_arguments(KAMSTA_WARNINGS)
 target_compile_options(base_target2 INTERFACE ${KAMSTA_WARNINGS})
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_TYPE RELEASE)
set(RQUICK_WITHOUT_OPENMP ON)

set(MPI_DETERMINE_LIBRARY_VERSION TRUE)
find_package(MPI REQUIRED)
message("MPI_CXX_LIBRARY 1.10:", ${MPI_CXX_LIBRARY_VERSION_STRING})
find_package(TBB REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

#add_subdirectory(external/graphs EXCLUDE_FROM_ALL)
#add_subdirectory(external/parlay EXCLUDE_FROM_ALL)

add_subdirectory(external2/growt/growt EXCLUDE_FROM_ALL)
add_library(growt INTERFACE)
target_include_directories(growt SYSTEM INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external2/growt>)
target_include_directories(growt SYSTEM INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external2/growt/growt>)

add_library(base_target INTERFACE)

target_compile_definitions(kadis PRIVATE RQUICK_WITHOUT_OPENMP)

target_link_libraries(base_target2 INTERFACE growt)
target_link_libraries(base_target2 INTERFACE ips4o)
 target_compile_options(base_target2 INTERFACE ${KAMSTA_WARNINGS})

if (SPDLOG_ACTIVE_LEVEL)
 target_compile_definitions(base_target2 INTERFACE SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
 message(STATUS "SPDLOG_ACTIVE_LEVEL set to ${SPDLOG_ACTIVE_LEVEL}")
else()
  message(WARNING "SPDLOG_ACTIVE_LEVEL is empty; SPDLOG_ACTIVE_LEVEL will not be defined")
endif()

target_compile_options(base_target INTERFACE ${WARNING_FLAGS} -DPARLAY_OPENMP -O3 -march=native -mcx16 -Wno-psabi)
target_compile_definitions(base_target INTERFACE NDEBUG USE_ASSERTIONS)
target_compile_features(base_target INTERFACE cxx_std_20)

target_link_libraries(base_target INTERFACE MPI::MPI_CXX TBB::tbb OpenMP::OpenMP_CXX parlay)
#target_link_libraries_system(base_target INTERFACE parlay)
#target_link_libraries_system(base_target INTERFACE kadis)

#OPTION(USE_THREAD_SANITIZER "Compile with Thread Sanitizer enabled" OFF)
#if (USE_THREAD_SANITIZER)
#  target_compile_options(base_target INTERFACE -fsanitize=thread -g -fno-omit-frame-pointer)
#  target_link_options(base_target INTERFACE -fsanitize=thread)
#endif()
#OPTION(USE_ADDRESS_SANITIZER "Compile with ADDRESS Sanitizer enabled" OFF)
#if (USE_ADDRESS_SANITIZER)
#  message("USE_ADDRESS_SANITIZER: " ${USE_ADDRESS_SANITIZER})
#  target_compile_options(base_target INTERFACE -fsanitize=address -g -fno-omit-frame-pointer)
#  target_link_options(base_target INTERFACE -fsanitize=address)
#endif()




target_link_libraries(base_target INTERFACE tlx atomic)
target_link_libraries(base_target INTERFACE growt)
target_include_directories(base_target SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/external/)
target_include_directories(base_target INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)


add_library(timer ${CMAKE_CURRENT_SOURCE_DIR}/include/util/timer.cpp)
target_link_libraries(timer PRIVATE base_target)

add_subdirectory(benchmarks)

enable_testing()
include(CTest)
add_subdirectory(extern)
add_subdirectory(tests)
