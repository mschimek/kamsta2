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
  mst_benchmark PRIVATE base_target kadis Backward::Interface KaGen::KaGen
                        boruvka_algorithms)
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
