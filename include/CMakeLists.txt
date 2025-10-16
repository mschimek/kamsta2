add_library(filter_boruvka)

target_sources(
  filter_boruvka
  PRIVATE
    kamsta/algorithms/filter_boruvka.cpp
    kamsta/datastructures/distributed_parent_array.cpp
    kamsta/algorithms/boruvka_substeps/local_preprocessing/local_edge_reduction.cpp
    kamsta/algorithms/boruvka_substeps/local_preprocessing/local_vertex_contraction.cpp
  PUBLIC FILE_SET HEADERS BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/kamsta FILES)

target_link_libraries(filter_boruvka PUBLIC base_target)
target_compile_features(filter_boruvka PRIVATE cxx_std_23)
