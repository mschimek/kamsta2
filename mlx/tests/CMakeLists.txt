list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

include(FetchContent)

include(KaTestrophe)
include(KampingTestHelper)
include(GoogleTest)

set(MLX_TEST_TIMEOUT
    "20"
    CACHE STRING "mlx test timeout in seconds")

include(ProcessorCount)
ProcessorCount(N)
if(NOT N EQUAL 0)
  add_custom_target(
    check COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --timeout
                  ${MLX_TEST_TIMEOUT} -j ${N})
endif()

function(mlx_add_mpi_test MLX_TARGET_NAME)
  cmake_parse_arguments("MLX" "" "" "FILES;CORES" ${ARGN})
  katestrophe_add_test_executable(${MLX_TARGET_NAME} FILES ${MLX_FILES})
  target_link_libraries(${MLX_TARGET_NAME} PRIVATE mlx::mlx mpi-gtest-main)
  target_compile_features(${MLX_TARGET_NAME} PRIVATE cxx_std_23)
  katestrophe_add_mpi_test(${MLX_TARGET_NAME} CORES ${MLX_CORES})
endfunction()

mlx_add_mpi_test(
  bucketing_test
  FILES bucketing_test.cpp
  CORES 1 2 4)
