list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
include(KaTestrophe)
include(KampingTestHelper)
include(GoogleTest)

set(KAMPING_TEST_TIMEOUT
    "20"
    CACHE STRING "Test timeout in seconds"
)
message(STATUS "Test timeout set to ${KAMPING_TEST_TIMEOUT} seconds.")

include(ProcessorCount)
ProcessorCount(N)
if (NOT N EQUAL 0)
    add_custom_target(
        check COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --timeout ${KAMPING_TEST_TIMEOUT} -j ${N}
    )
endif ()

option(KAMPING_TEST_ENABLE_SANITIZERS "Enable undefined behavior sanitizer and address sanitizer." OFF)

# Registering tests without MPI:
#kamping_register_test(test_checking_casts FILES checking_casts_test.cpp)

# Registering tests with MPI:

kamping_register_mpi_test(
    test_mpi_utils
    FILES test_mpi_utils.cpp
    CORES 1 4
)

kamping_register_mpi_test(
    test_grid_communicators
    FILES test_grid_communicators.cpp
    CORES 1 2 4 5
)
target_link_libraries(test_grid_communicators PRIVATE ${CMAKE_PROJECT_NAME}_mst_algorithms)

