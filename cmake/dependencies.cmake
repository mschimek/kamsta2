# All third-party dependencies fetched at pinned tags, plus the workarounds each one needs.
#
# Pulled in with include(), not add_subdirectory(): a directory scope would swallow the plain
# variables the declares below rely on, such as SPDLOG_FMT_EXTERNAL.
#
# FetchContent_Declare is first-wins, so the order here is load-bearing and the include() must stay
# where these declarations used to sit.

include(FetchContent)

# Dependencies must not change the global flags -- every target follows CMAKE_CXX_FLAGS_<CONFIG>
# from the preset. Recorded here and checked at the end of this file.
set(_kamsta_cxx_flags_before "${CMAKE_CXX_FLAGS}")
set(_kamsta_cxx_flags_release_before "${CMAKE_CXX_FLAGS_RELEASE}")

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
# SOURCE_DIR must be PROJECT_SOURCE_DIR, not CMAKE_CURRENT_LIST_DIR: the latter is this file's own
# directory, which would put the checkout in cmake/.
if(PROJECT_IS_TOP_LEVEL)
  FetchContent_Declare(
    kaval
    GIT_REPOSITORY https://github.com/niklas-uhl/kaval.git
    GIT_TAG main
    SOURCE_DIR ${PROJECT_SOURCE_DIR}/kaval)
  FetchContent_MakeAvailable(kaval)
endif()

FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping.git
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

FetchContent_Declare(
  tlx
  GIT_REPOSITORY https://github.com/tlx/tlx.git
  GIT_TAG 2dd63ab
  SYSTEM EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(tlx)

FetchContent_Declare(
  ips4o
  GIT_REPOSITORY https://github.com/mschimek/ips4o.git
  GIT_TAG eb30352
  SYSTEM EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ips4o)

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

# Only a dependency writing the cache (or setting these at this scope) can trip this: a plain
# set() inside a fetched project stays in its own directory scope.
if(NOT "${CMAKE_CXX_FLAGS}" STREQUAL "${_kamsta_cxx_flags_before}")
  message(WARNING "A dependency changed CMAKE_CXX_FLAGS from '${_kamsta_cxx_flags_before}' to "
                  "'${CMAKE_CXX_FLAGS}'. Every target must follow the preset flags -- save and "
                  "restore around the offending FetchContent_MakeAvailable.")
endif()
if(NOT "${CMAKE_CXX_FLAGS_RELEASE}" STREQUAL "${_kamsta_cxx_flags_release_before}")
  message(WARNING "A dependency changed CMAKE_CXX_FLAGS_RELEASE from "
                  "'${_kamsta_cxx_flags_release_before}' to '${CMAKE_CXX_FLAGS_RELEASE}'.")
endif()
unset(_kamsta_cxx_flags_before)
unset(_kamsta_cxx_flags_release_before)
