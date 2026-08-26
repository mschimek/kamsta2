list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
include(KaTestrophe)
include(KampingTestHelper)
include(GoogleTest)

# `check` runs the entries in parallel while each already occupies up to 8 ranks, so they take
# several times longer there than standalone (~80 s against ~25 s for the boruvka integration tests)
set(KAMSTA_TEST_TIMEOUT
    "180"
    CACHE STRING "Test timeout in seconds"
)
message(STATUS "Test timeout set to ${KAMSTA_TEST_TIMEOUT} seconds.")

include(ProcessorCount)
ProcessorCount(N)
if (NOT N EQUAL 0)
    add_custom_target(
        check COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --timeout ${KAMSTA_TEST_TIMEOUT} -j ${N}
    )
endif ()

option(KAMPING_TEST_ENABLE_SANITIZERS "Enable undefined behavior sanitizer and address sanitizer." OFF)

# Registering tests with MPI:
function (kamsta_add_mpi_test KAMSTA_TARGET_NAME)
    cmake_parse_arguments("KAMSTA" "" "OMP_NUM_THREADS" "FILES;CORES" ${ARGN})
    if (NOT DEFINED KAMSTA_OMP_NUM_THREADS)
        set(KAMSTA_OMP_NUM_THREADS 1)
    endif ()
    katestrophe_add_test_executable(${KAMSTA_TARGET_NAME} FILES ${KAMSTA_FILES})
    target_link_libraries(${KAMSTA_TARGET_NAME} PRIVATE
        mpi-gtest-main
        ${PROJECT_NAME}::mst_algorithms
        KaGen::KaGen)
    target_compile_features(${KAMSTA_TARGET_NAME} PRIVATE cxx_std_23)
    katestrophe_add_mpi_test(${KAMSTA_TARGET_NAME} CORES ${KAMSTA_CORES})
    foreach (p ${KAMSTA_CORES})
        set_property(TEST "${KAMSTA_TARGET_NAME}.${p}cores" APPEND PROPERTY
            ENVIRONMENT "OMP_NUM_THREADS=${KAMSTA_OMP_NUM_THREADS}")
    endforeach ()
endfunction ()

kamsta_add_mpi_test(
    test_grid_communicators
    FILES test_grid_communicators.cpp
    CORES 1 2 4 5
)

kamsta_add_mpi_test(
    test_comm_ctx
    FILES test_comm_ctx.cpp
    CORES 1 2 4 6
)

kamsta_add_mpi_test(
    test_alltoall_dispatch
    FILES test_alltoall_dispatch.cpp
    CORES 1 2 4 6
)

kamsta_add_mpi_test(
    test_small_wedge_id
    FILES test_small_wedge_id.cpp
    # 8 gives the multi-level sort a three-level grid, 12 one whose levels differ in size (2, 2, 3).
    CORES 1 2 4 6 8 12
)

kamsta_add_mpi_test(
    test_compact_vertices
    FILES test_compact_vertices.cpp
    CORES 1 2 4 6
)

# the local boruvka does not communicate, so one rank is all there is to test
kamsta_add_mpi_test(
    test_local_boruvka
    FILES test_local_boruvka.cpp
    CORES 1
)

kamsta_add_mpi_test(
    test_local_vertex_contraction
    FILES test_local_vertex_contraction.cpp
    CORES 1 2 4 6
)

kamsta_add_mpi_test(
    test_unsplit_neighborhoods
    FILES test_unsplit_neighborhoods.cpp
    CORES 1 2 4 6
)

kamsta_add_mpi_test(
    test_boruvka_integration
    FILES test_boruvka_integration.cpp
    CORES 1 2 4 8
)

