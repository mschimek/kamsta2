# Target names use PROJECT_NAME, not CMAKE_PROJECT_NAME: the latter resolves to the
# consuming project when kamsta is pulled in via FetchContent/add_subdirectory.
add_library(${PROJECT_NAME}_mst_algorithms)
add_library(${PROJECT_NAME}::mst_algorithms ALIAS ${PROJECT_NAME}_mst_algorithms)

target_sources(
  ${PROJECT_NAME}_mst_algorithms
  PRIVATE kamsta/algorithms/boruvka.cpp
          kamsta/algorithms/boruvka_core.cpp
          kamsta/algorithms/boruvka_core_small.cpp
          kamsta/algorithms/filter_boruvka.cpp
          kamsta/algorithms/filter_boruvka_core.cpp
          kamsta/algorithms/filter_boruvka_core_small.cpp
          kamsta/algorithms/tree_rooting/pointer_doubling.cpp
          kamsta/datastructures/distributed_parent_array.cpp
          kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.cpp
          kamsta/algorithms/dense_mst_algorithms/repeated_merging.cpp
          kamsta/algorithms/local_preprocessing/local_edge_reduction.cpp
          kamsta/algorithms/local_preprocessing/local_vertex_contraction.cpp
          kamsta/algorithms/filter_substeps/edge_partitioning.cpp
          kamsta/algorithms/filter_substeps/rename_edges.cpp
          kamsta/utils/mpi/grid_communicators.cpp
          kamsta/utils/mpi/comm_ctx.cpp
  PUBLIC FILE_SET HEADERS BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR} FILES)

target_link_libraries(
  ${PROJECT_NAME}_mst_algorithms
  PUBLIC MPI::MPI_CXX
         kamping::kamping
         dstl::dstl
         kassert::kassert
         fmt::fmt
         spdlog::spdlog
         kadis
         parlay
         growt
         mlx::mlx)
target_compile_features(${PROJECT_NAME}_mst_algorithms PRIVATE cxx_std_23)
target_compile_options(${PROJECT_NAME}_mst_algorithms PRIVATE ${KAMSTA_WARNINGS})
target_compile_definitions(${PROJECT_NAME}_mst_algorithms
    PRIVATE SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
