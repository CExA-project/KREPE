# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

add_custom_target(krepe_run_adeca_json_tests)

function(add_adeca_json_test kernel expected)
  set(test_name adeca_json_${kernel})
  add_executable(${test_name} ${kernel}/main.cpp)
  target_link_libraries(${test_name} PRIVATE KREPE::warnings KREPE::sanitizers KREPE::extractor Kokkos::kokkos)

  set(test_command
      "${CMAKE_COMMAND}" -E env "KOKKOS_TOOLS_LIBS=$<TARGET_FILE:KREPE::capture>"
      "KOKKOS_TOOLS_ARGS=--krepe-kernel-label=${kernel}" "${CMAKE_COMMAND}" "-Dprogram=$<TARGET_FILE:${test_name}>"
      "-Dkernel=${kernel}" "-Dexpected=${expected}" -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/check.cmake"
  )
  add_test(NAME ${test_name} COMMAND ${test_command})
  set_tests_properties(${test_name} PROPERTIES LABELS "capture;sanitizer_compatible")

  add_custom_target(krepe_run_${test_name} COMMAND ${test_command} USES_TERMINAL VERBATIM)
  add_dependencies(krepe_run_adeca_json_tests krepe_run_${test_name})
endfunction()

add_subdirectory(range_policy)
add_subdirectory(team_policy)
