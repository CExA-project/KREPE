# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

add_adeca_json_test(implicit "[1, 2, 4, 8, 16, 32]")
add_adeca_json_test(explicit "[4, 1, 2, 8, 16, 32]")
add_adeca_json_test(explicit_negative_begin "[8, 1, 2, 4, 16, 32]")
add_adeca_json_test(explicit_negative_bounds "[16, 1, 2, 4, 8, 32]")
