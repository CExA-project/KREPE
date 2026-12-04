# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

function(add_adeca_json_test kernel expected)
  set(test_name adeca_json_${kernel})
  add_executable(${test_name} ${kernel}/main.cpp)
  target_link_libraries(${test_name} PRIVATE KREPE::warnings KREPE::sanitizers KREPE::extractor Kokkos::kokkos)
  add_test(NAME ${test_name} COMMAND "${CMAKE_COMMAND}" "-Dprogram=$<TARGET_FILE:${test_name}>" "-Dkernel=${kernel}"
                                     "-Dexpected=${expected}" -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/check.cmake"
  )
  set_tests_properties(
    ${test_name}
    PROPERTIES ENVIRONMENT
               "KOKKOS_TOOLS_LIBS=$<TARGET_FILE:KREPE::capture>;KOKKOS_TOOLS_ARGS=--krepe-kernel-label=${kernel}"
               LABELS "capture;sanitizer_compatible"
  )
endfunction()

add_subdirectory(range_policy)
add_subdirectory(team_policy)
