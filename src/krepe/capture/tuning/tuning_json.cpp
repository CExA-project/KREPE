// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#include "krepe/capture/view_dump.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace krepe {
namespace {

// Only tune chunk_size on supported backends. This saves the tuner from
// trying values that have no effect on CUDA, HIP, or Serial.
// TODO: Enable HPX once replay works, and SYCL RangePolicy once replay
// supports SYCL.
bool uses_chunk_size(std::string_view space) {
  return space == "OpenMP" || space == "Threads";
}

template <class Policy>
std::vector<int> generate_chunk_size_candidates(const Policy& policy,
                                                std::uint64_t max_work) {
  if (max_work == 0 || !uses_chunk_size(policy.space)) return {};

  const int captured = policy.chunk_size;
  std::vector<int> values;
  if (captured > 0) values.push_back(captured);

  const auto index_type = policy.index_type_desc;
  const auto index_bits = index_type.size * CHAR_BIT - index_type.is_signed;
  const auto value_bits =
      std::min<std::size_t>(index_bits, std::numeric_limits<int>::digits);
  const auto max_chunk_size =
      std::min<std::uint64_t>(max_work, (1U << value_bits) - 1);
  for (unsigned int chunk = 1; std::cmp_less_equal(chunk, max_chunk_size);
       chunk <<= 1) {
    if (std::cmp_not_equal(chunk, captured)) values.push_back(chunk);
  }
  return values;
}

std::vector<int> chunk_size_candidates_for_policy(
    const CapturedPolicy& policy) {
  if (const auto* range = std::get_if<RangePolicyDesc>(&policy)) {
    const auto max_work = range->end - range->begin;
    return generate_chunk_size_candidates(*range, max_work);
  }
  if (const auto* team = std::get_if<TeamPolicyDesc>(&policy)) {
    const auto max_work = static_cast<std::uint64_t>(team->league_size);
    return generate_chunk_size_candidates(*team, max_work);
  }
  return {};
}

std::string format_adeca_json(const CapturedPolicy& policy) {
  const auto values = chunk_size_candidates_for_policy(policy);
  std::string json  = "{\n  \"design_parameters\": [";
  if (!values.empty()) {
    json += R"(
    {"name": "chunk_size", "possible_values": [)";
    json += std::to_string(values[0]);
    for (std::size_t i = 1; i < values.size(); ++i) {
      json += ", " + std::to_string(values[i]);
    }
    json += "]}\n  ";
  }
  json += R"(],
  "constraints": [],
  "simulators": [
    {
      "type": "Python",
      "name": "KREPE",
      "input_configuration_values": [)";
  if (!values.empty()) json += R"("chunk_size")";
  json += R"(],
      "default_config": "krepe_adeca.py"
    }
  ],
  "objectives": [
    {
      "name": "Avg Execution Time",
      "function_name": "compute_mean",
      "function_args": ["KREPE.output.KernelTime"]
    }
  ],
  "initial_solutions": [],
  "solver": {
    "type": "BayesianOptimizer",
    "nb_initial_points": 5,
    "iteration_limit": 5,
    "verbosity": 2,
    "nb_parallel_evaluations": 1
  },
  "license_file": "",
  "python_file": "",
  "output_file": "output.json"
}
)";
  return json;
}

}  // namespace

std::error_code write_adeca_json(const std::filesystem::path& path,
                                 const CapturedPolicy& policy) {
  const auto json = format_adeca_json(policy);
  errno           = 0;
  std::ofstream file(path);
  if (file.is_open()) {
    file << json;
    file.close();
  }
  if (file.fail()) return {errno ? errno : EIO, std::generic_category()};
  return {};
}

}  // namespace krepe
