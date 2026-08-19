add_executable(${PROJECT_NAME}_benchmark)
target_sources(
  ${PROJECT_NAME}_benchmark
  PRIVATE mst.cpp
          detail/algorithm.cpp
          detail/algorithm_boruvka.cpp
          detail/algorithm_filter_boruvka.cpp
          detail/algorithm_boruvka_allreduce.cpp
          detail/algorithm_gather_kruskal.cpp
          detail/algorithm_local.cpp
          detail/algorithm_factory.cpp
          detail/kamsta_options.cpp
          detail/result_verification.cpp
  PRIVATE FILE_SET
          HEADERS
          BASE_DIRS
          ${CMAKE_CURRENT_SOURCE_DIR}
          ${CMAKE_CURRENT_BINARY_DIR}
          FILES
          detail/algorithm.hpp
          detail/algorithm_factory.hpp
          detail/kamsta_config.hpp
          detail/kamsta_options.hpp
          detail/result_verification.hpp)

target_link_libraries(
  ${PROJECT_NAME}_benchmark
  PRIVATE ${PROJECT_NAME}::mst_algorithms
          mst_benchmark::support
          parlay
          kadis
          Backward::Interface
          kassert::kassert)
target_compile_features(${PROJECT_NAME}_benchmark PRIVATE cxx_std_23)
target_compile_options(${PROJECT_NAME}_benchmark
                       PRIVATE ${KAMSTA_WARNINGS})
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
