// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <Kokkos_Core.hpp>
#include <krepe/common/extended_lambda_utils.hpp>

namespace krepe {
namespace impl {
struct scratch_description {
  int level0;
  int level1;
};

void copy_functor(const std::byte* functor_data, std::size_t functor_size);
void copy_functor(const std::byte* functor_data, std::size_t functor_size,
                  const std::byte* inner_functor_data,
                  std::size_t inner_functor_size);

#if defined(KERNEL_REPLAYER_USE_NVCC_HDL_WORKAROUND)
template <class Functor>
void copy_nvcc_functor(const Functor& functor) {
  std::vector<std::byte> host_closure_data;
  auto copy_host_closure = [&](const void*, void**, void* buffer,
                               std::size_t size) {
    const auto* bytes = static_cast<const std::byte*>(buffer);
    host_closure_data.insert(host_closure_data.end(), bytes, bytes + size);
  };
  krepe::hdl_utils::visit_hdl_host_lambdas(functor, copy_host_closure);
  copy_functor(reinterpret_cast<const std::byte*>(&functor), sizeof(functor),
               host_closure_data.data(), host_closure_data.size());
}
#endif

void register_scalar_policy(std::uint64_t N);
void register_range_policy(const char* space, const char* schedule,
                           std::size_t index_type_size, bool index_type_signed,
                           std::uint64_t begin, std::uint64_t end,
                           int chunk_size);
void register_mdrange_policy(const char* space, const char* schedule,
                             std::size_t rank, const char* outer_dir,
                             const char* inner_dir, std::size_t index_type_size,
                             bool index_type_signed, const std::int64_t* begin,
                             const std::int64_t* end, const std::int64_t* tile);
void register_team_policy(const char* space, const char* schedule,
                          std::size_t index_type_size, bool index_type_signed,
                          int team_size, int league_size, int vector_length,
                          const scratch_description& team_scratch,
                          const scratch_description& thread_scratch,
                          int chunk_size);
bool next_invocation_will_dump(const char* kernel_name);
void clear_registered_views();
void register_view(void* data, const char* space);
void register_result_buffer(const void* data, std::size_t size,
                            const char* space);
void run_reduction(const char* label, void (*prepare)(const void*),
                   const void* inputs, void (*launch)(const void*),
                   const void* context);

template <class Action>
void invoke_reduction_action(const void* context) {
  (*static_cast<const Action*>(context))();
}

template <class Prepare, class Launch>
void capture_reduction(const char* label, const Prepare& prepare,
                       const Launch& launch) {
  run_reduction(label, invoke_reduction_action<Prepare>, &prepare,
                invoke_reduction_action<Launch>, &launch);
}

template <class Functor>
concept ScalarReductionFunctor = !std::is_array_v<typename Functor::value_type>;

template <class Result, class Functor>
void register_reduction_result(
    Result& result, const Functor& functor,
    const char* space  = Kokkos::HostSpace::name(),
    std::size_t extent = std::numeric_limits<std::size_t>::max()) {
  using T = std::remove_cvref_t<Result>;
  if constexpr (Kokkos::is_reducer_v<T>) {
    auto view = result.view();
    register_reduction_result(view, result);
  } else if constexpr (Kokkos::is_view_v<T>) {
    auto* data = result.data();
    if constexpr (T::rank == 0) {
      register_result_buffer(data, sizeof(*data), T::memory_space::name());
    } else {
      register_reduction_result(data, functor, T::memory_space::name(),
                                result.extent(0));
    }
  } else if constexpr (std::is_array_v<T> || std::is_pointer_v<T>) {
    if constexpr (std::is_array_v<T>) extent = std::extent_v<T>;
    std::size_t count = 1;
    if constexpr (!ScalarReductionFunctor<Functor>) {
      if (!std::in_range<unsigned int>(+functor.value_count)) {
        throw std::length_error("Invalid reduction value_count");
      }
      count = static_cast<std::size_t>(functor.value_count);
    }
    if (count > extent) {
      throw std::length_error("Reduction output exceeds buffer size");
    }
    register_result_buffer(result, count * sizeof(*result), space);
  } else {
    register_result_buffer(std::addressof(result), sizeof(T), space);
  }
}

template <std::integral IndexType>
constexpr std::pair<std::size_t, bool> get_index_type_props() {
  return {sizeof(IndexType), std::is_signed_v<IndexType>};
}

template <std::integral IndexType>
constexpr std::uint64_t index_type_to_u64(IndexType N) {
  if constexpr (std::is_signed_v<IndexType>) {
    std::int64_t lN = N;
    return Kokkos::bit_cast<std::uint64_t>(lN);
  } else {
    return N;
  }
}

inline const char* iteration_pattern_to_string(Kokkos::Iterate direction) {
  switch (direction) {
    case Kokkos::Iterate::Left: return "left";
    case Kokkos::Iterate::Right: return "right";
    case Kokkos::Iterate::Default:
      throw std::runtime_error(
          "default iteration pattern should already be resolved at this point");
  }
  // We get a "control reaches end of non-void function" warning
  return "";
}

template <class Schedule>
const char* schedule_to_string() {
  if constexpr (std::is_same_v<Schedule, Kokkos::Schedule<Kokkos::Static>>) {
    return "static";
  } else if constexpr (std::is_same_v<Schedule,
                                      Kokkos::Schedule<Kokkos::Dynamic>>) {
    return "dynamic";
  } else {
    // nvcc doesn't like static_assert(false, ...)
    static_assert(!std::is_same_v<Schedule, Schedule>,
                  "Invalid scheduling policy");
  }
}

inline void register_bounds(const std::size_t upper_bound) {
  register_scalar_policy(static_cast<std::uint64_t>(upper_bound));
}

template <class... Args>
void register_bounds(const Kokkos::RangePolicy<Args...>& policy) {
  using Policy = Kokkos::RangePolicy<Args...>;
  const auto [idx_type_size, idx_type_signed] =
      get_index_type_props<typename Policy::index_type>();
  const std::uint64_t begin = index_type_to_u64(policy.begin());
  const std::uint64_t end   = index_type_to_u64(policy.end());
  register_range_policy(Policy::execution_space::name(),
                        schedule_to_string<typename Policy::schedule_type>(),
                        idx_type_size, idx_type_signed, begin, end,
                        policy.chunk_size());
}

template <class... Args>
void register_bounds(const Kokkos::MDRangePolicy<Args...>& policy) {
  using Policy = Kokkos::MDRangePolicy<Args...>;

  const auto [idx_type_size, idx_type_signed] =
      get_index_type_props<typename Policy::index_type>();
  const char* outer_dir = iteration_pattern_to_string(Policy::outer_direction);
  const char* inner_dir = iteration_pattern_to_string(Policy::inner_direction);

  // Before Kokkos 5.3, MDRangePolicy was a struct and info about the
  // policy were obtained by directly accessing the members.
#if KOKKOS_VERSION_LESS(5, 3, 0)
  auto lower             = policy.m_lower;
  auto upper             = policy.m_upper;
  auto tile              = policy.m_tile;
  const char* space_name = policy.m_space.name();
#else
  auto lower             = policy.lower();
  auto upper             = policy.upper();
  auto tile              = policy.tile_size();
  const char* space_name = policy.space().name();
#endif

  std::array<std::int64_t, Policy::rank> i64_lower;
  std::array<std::int64_t, Policy::rank> i64_upper;
  std::array<std::int64_t, Policy::rank> i64_tile;
  for (unsigned i = 0; i < Policy::rank; i++) {
    i64_lower[i] = static_cast<std::int64_t>(lower[i]);
    i64_upper[i] = static_cast<std::int64_t>(upper[i]);
    i64_tile[i]  = static_cast<std::int64_t>(tile[i]);
  }

  register_mdrange_policy(
      space_name, schedule_to_string<typename Policy::schedule_type>(),
      Policy::rank, outer_dir, inner_dir, idx_type_size, idx_type_signed,
      i64_lower.data(), i64_upper.data(), i64_tile.data());
}

template <class... Args>
void register_bounds(const Kokkos::TeamPolicy<Args...>& policy) {
  using Policy = Kokkos::TeamPolicy<Args...>;
  const auto [idx_type_size, idx_type_signed] =
      get_index_type_props<typename Policy::index_type>();

  // Before Kokkos 5.3, {team,thread}_scratch_size are only available for Cuda,
  // HIP and SYCL team policies.
  constexpr bool supports_querying_scratch_size =
#if KOKKOS_VERSION_GREATER_EQUAL(5, 3, 0)
      true
#elif defined(KOKKOS_ENABLE_CUDA)
      std::is_same_v<typename Policy::execution_space, Kokkos::Cuda>
#elif defined(KOKKOS_ENABLE_HIP)
      std::is_same_v<typename Policy::execution_space, Kokkos::HIP>
#elif defined(KOKKOS_ENABLE_SYCL)
      std::is_same_v<typename Policy::execution_space, Kokkos::SYCL>
#else
      false
#endif
      ;

  scratch_description team_scratch{-1, -1};
  scratch_description thread_scratch{-1, -1};

  if constexpr (supports_querying_scratch_size) {
    team_scratch.level0   = policy.team_scratch_size(0);
    team_scratch.level1   = policy.team_scratch_size(1);
    thread_scratch.level0 = policy.thread_scratch_size(0);
    thread_scratch.level1 = policy.thread_scratch_size(1);
  }

  int team_size = policy.impl_auto_team_size() ? -1 : policy.team_size();
  int vector_length =
      policy.impl_auto_vector_length() ? -1 : policy.impl_vector_length();
  register_team_policy(Policy::execution_space::name(),
                       schedule_to_string<typename Policy::schedule_type>(),
                       idx_type_size, idx_type_signed, team_size,
                       policy.league_size(), vector_length, team_scratch,
                       thread_scratch, policy.chunk_size());
}

}  // namespace impl

/**
 * @brief Copies the functor inside the dump so that the replayer can use it
 * later
 */
template <class Functor>
Functor replay_functor(Functor&& functor) {
#if defined(KERNEL_REPLAYER_USE_NVCC_HDL_WORKAROUND)
  if constexpr (krepe::hdl_utils::is_hdl<Functor>()) {
    impl::copy_nvcc_functor(functor);
  } else
#endif
  {
    impl::copy_functor(reinterpret_cast<const std::byte*>(&functor),
                       sizeof(Functor));
  }
  return functor;
}

/**
 * @brief Calls a parallel_for and saves the execution policy and the functor.
 */
template <class Policy, class Functor>
void parallel_for(const std::string& label, const Policy& policy,
                  Functor&& functor) {
  if (impl::next_invocation_will_dump(label.c_str())) {
    impl::register_bounds(policy);
    Kokkos::parallel_for(label, policy, replay_functor(functor));
  } else {
    Kokkos::parallel_for(label, policy, functor);
  }
}

/** @brief Runs a reduction and captures the selected policy and functor. */
template <class Policy, class Functor, class... Results>
void parallel_reduce(const std::string& label, const Policy& policy,
                     const Functor& functor, Results&&... results) {
  const auto prepare = [&] {
    impl::register_bounds(policy);
    replay_functor(functor);
    (impl::register_reduction_result(results, functor), ...);
  };
  const auto launch = [&] {
    Kokkos::parallel_reduce(label, policy, functor,
                            std::forward<Results>(results)...);
  };
  impl::capture_reduction(label.c_str(), prepare, launch);
}

void add_metadata(const std::string& key, const std::string& value);
}  // namespace krepe
