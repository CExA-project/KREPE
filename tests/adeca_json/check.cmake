# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

set(work_dir "${CMAKE_CURRENT_BINARY_DIR}/capture_${kernel}")
file(REMOVE_RECURSE "${work_dir}")
file(MAKE_DIRECTORY "${work_dir}")
execute_process(COMMAND "${program}" WORKING_DIRECTORY "${work_dir}" COMMAND_ERROR_IS_FATAL ANY)

file(GLOB json_path "${work_dir}/krepe_${kernel}_*.json")
file(READ "${json_path}" json)
string(JSON parameters GET "${json}" design_parameters)
set(expected_parameters "[]")
if(NOT expected STREQUAL "[]")
  set(expected_parameters "[{\"name\": \"chunk_size\", \"possible_values\": ${expected}}]")
endif()
string(JSON matches EQUAL "${parameters}" "${expected_parameters}")
if(NOT matches)
  message(FATAL_ERROR "${kernel}: expected design_parameters ${expected_parameters}, got ${parameters}")
endif()
