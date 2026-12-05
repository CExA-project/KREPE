// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#include "krepe/capture/view_dump.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace krepe {
namespace {

template <class Policy>
std::vector<int> generate_chunk_size_candidates(const Policy& policy,
                                                std::uint64_t max_work) {
  if (max_work == 0) return {};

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
    return generate_chunk_size_candidates(*team,
                                          std::max(0, team->league_size));
  }
  return {};
}

std::string format_adeca_json(const CapturedPolicy& policy) {
  const auto values = chunk_size_candidates_for_policy(policy);
  std::string json  = "{\n  \"design_parameters\": [";
  if (!values.empty()) {
    json += R"(
    {"name": "chunk_size", "possible_values": [)";
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (i > 0) json += ", ";
      json += std::to_string(values[i]);
    }
    json += "]}\n  ";
  }
  json += R"(],
  "constraints": [],
  "simulators": [],
  "objectives": [],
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
  const auto json       = format_adeca_json(policy);
  std::string temporary = path.string() + ".XXXXXX";
  const int fd          = mkstemp(temporary.data());
  if (fd < 0) return {errno, std::generic_category()};

  std::error_code error;
  if (dprintf(fd, "%s", json.c_str()) < 0)
    error = {errno, std::generic_category()};
  if (close(fd) != 0 && !error) error = {errno, std::generic_category()};
  if (!error) std::filesystem::rename(temporary, path, error);
  if (error && ::unlink(temporary.c_str()) != 0 && errno != ENOENT) {
    ::perror(temporary.c_str());
  }
  return error;
}

}  // namespace krepe
