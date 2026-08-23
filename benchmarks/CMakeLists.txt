# Everything except main() is a library, so that the mst_benchmark repo can link kamsta's adapter
# and supply its own main(). kamsta_benchmark below is the standalone build of the same thing.
add_library(${PROJECT_NAME}_benchmark_adapter)
add_library(${PROJECT_NAME}::benchmark_adapter ALIAS ${PROJECT_NAME}_benchmark_adapter)
target_sources(
  ${PROJECT_NAME}_benchmark_adapter
  PRIVATE detail/algorithm.cpp
          detail/algorithm_boruvka.cpp
          detail/algorithm_filter_boruvka.cpp
          detail/algorithm_boruvka_allreduce.cpp
          detail/algorithm_gather_kruskal.cpp
          detail/algorithm_local.cpp
          detail/algorithm_factory.cpp
          detail/kamsta_options.cpp
          detail/registration.cpp
          detail/result_verification.cpp
  PUBLIC FILE_SET
         HEADERS
         BASE_DIRS
         ${CMAKE_CURRENT_SOURCE_DIR}
         FILES
         mst_algo/kamsta.hpp
         detail/algorithm.hpp
         detail/algorithm_factory.hpp
         detail/kamsta_config.hpp
         detail/kamsta_options.hpp
         detail/result_verification.hpp)

# Public: mst_algo/kamsta.hpp exposes both kamsta::WEdge and the harness types.
target_link_libraries(
  ${PROJECT_NAME}_benchmark_adapter
  PUBLIC ${PROJECT_NAME}::mst_algorithms
         mst_benchmark::support
  PRIVATE parlay
          kadis
          Backward::Interface
          kassert::kassert)
target_compile_features(${PROJECT_NAME}_benchmark_adapter PUBLIC cxx_std_23)
target_compile_options(${PROJECT_NAME}_benchmark_adapter PRIVATE ${KAMSTA_WARNINGS})
target_compile_definitions(${PROJECT_NAME}_benchmark_adapter
                           PRIVATE SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})

if(KAMSTA_BUILD_BENCHMARKS)
  add_executable(${PROJECT_NAME}_benchmark mst.cpp)
  target_link_libraries(${PROJECT_NAME}_benchmark PRIVATE ${PROJECT_NAME}::benchmark_adapter)
  target_compile_options(${PROJECT_NAME}_benchmark PRIVATE ${KAMSTA_WARNINGS})
  target_compile_definitions(${PROJECT_NAME}_benchmark
                             PRIVATE SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})

  # Micro benchmark of a single shared-memory kernel. Optimized and assertion free regardless of the
  # preset it is configured with, so that a debug build still yields usable numbers.
  add_executable(${PROJECT_NAME}_partition_benchmark micro/partition_benchmark.cpp)
  target_link_libraries(${PROJECT_NAME}_partition_benchmark
                        PRIVATE ${PROJECT_NAME}::mst_algorithms parlay)
  target_compile_features(${PROJECT_NAME}_partition_benchmark PRIVATE cxx_std_23)
  target_compile_options(${PROJECT_NAME}_partition_benchmark
                         PRIVATE ${KAMSTA_WARNINGS} -O3)
  target_compile_definitions(${PROJECT_NAME}_partition_benchmark
                             PRIVATE NDEBUG SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
endif()
