add_library(boruvka_algorithms)

target_sources(
  boruvka_algorithms
  PRIVATE
    kamsta/algorithms/boruvka.cpp
    kamsta/algorithms/filter_boruvka.cpp
    kamsta/datastructures/distributed_parent_array.cpp
    kamsta/algorithms/dense_mst_algorithms/boruvka_allreduce.cpp
    kamsta/algorithms/boruvka_substeps/local_preprocessing/local_edge_reduction.cpp
    kamsta/algorithms/boruvka_substeps/local_preprocessing/local_vertex_contraction.cpp
    kamsta/algorithms/filter_substeps/edge_partitioning.cpp
    kamsta/algorithms/filter_substeps/rename_edges.cpp
  PUBLIC FILE_SET HEADERS BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/kamsta FILES)

target_link_libraries(boruvka_algorithms PUBLIC base_target)
target_compile_features(boruvka_algorithms PRIVATE cxx_std_23)
