cmake_minimum_required(VERSION 3.26)
project(
  mlx
  VERSION 0.1.0
  DESCRIPTION "Standalone bucketing utility for MPI_Alltoallv send buffers"
  LANGUAGES CXX)

option(MLX_BUILD_TESTS "Build mlx tests" ${PROJECT_IS_TOP_LEVEL})

include(FetchContent)

set(MPI_DETERMINE_LIBRARY_VERSION TRUE)
find_package(MPI REQUIRED)

FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping.git
  GIT_TAG 97387a6
  SYSTEM EXCLUDE_FROM_ALL)

FetchContent_MakeAvailable(kamping)

# Header-only interface target.
add_library(mlx INTERFACE)
add_library(mlx::mlx ALIAS mlx)

target_include_directories(
  mlx INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:include>)

target_compile_features(mlx INTERFACE cxx_std_23)

target_link_libraries(mlx INTERFACE MPI::MPI_CXX kamping::kamping)

if(MLX_BUILD_TESTS)
  enable_testing()
  include(CTest)
  add_subdirectory(tests)
endif()
