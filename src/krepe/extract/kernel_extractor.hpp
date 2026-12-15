// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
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

void register_range_policy(const char* space, const char* schedule,
                           std::size_t index_type_size, bool index_type_signed,
                           std::uint64_t begin, std::uint64_t end,
                           int chunk_size, bool implicit);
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

template <class... Args>
void register_bounds(const Kokkos::RangePolicy<Args...>& policy,
                     bool implicit = false) {
  using Policy = Kokkos::RangePolicy<Args...>;
  const auto [idx_type_size, idx_type_signed] =
      get_index_type_props<typename Policy::index_type>();
  const std::uint64_t begin = index_type_to_u64(policy.begin());
  const std::uint64_t end   = index_type_to_u64(policy.end());
  register_range_policy(Policy::execution_space::name(),
                        schedule_to_string<typename Policy::schedule_type>(),
                        idx_type_size, idx_type_signed, begin, end,
                        policy.chunk_size(), implicit);
}

template <class Functor = void>
void register_bounds(std::size_t upper_bound) {
  using Space = typename Kokkos::Impl::FunctorPolicyExecutionSpace<
      std::remove_cvref_t<Functor>, void>::execution_space;
  register_bounds(Kokkos::RangePolicy<Space>(std::size_t{0}, upper_bound),
                  /*implicit=*/true);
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
 * @brief Calls `Kokkos::parallel_for` with optional capture for replay.
 *
 * For the selected invocation, the capture tool saves the execution policy,
 * functor state, and snapshots of tracked allocations taken before and after
 * the kernel runs. The `--krepe-kernel-invocation` option selects a one-based
 * invocation number for the label and defaults to 1.
 *
 * @param label Kernel label passed to Kokkos and matched against the value
 * of `--krepe-kernel-label`.
 * @param policy Iteration count, `Kokkos::RangePolicy`, `Kokkos::MDRangePolicy`
 * or `Kokkos::TeamPolicy`.
 * @param functor Kernel functor or lambda accepted by `Kokkos::parallel_for`.
 * @pre Kokkos must be initialized. For capture, load the KREPE tool before the
 * first call to a capture API function.
 *
 * @par Examples
 * With the capture tool loaded, set `--krepe-kernel-label=scale` to capture
 * the first launch with that label.
 *
 * @code{.cpp}
 * constexpr int count = 8;
 * Kokkos::View<int*> values("values", count);
 * Kokkos::deep_copy(values, 1);
 * krepe::parallel_for(
 *     "scale", Kokkos::RangePolicy<>(0, count),
 *     KOKKOS_LAMBDA(int i) { values(i) *= 2; });
 * @endcode
 */
template <class Policy, class Functor>
void parallel_for(const std::string& label, const Policy& policy,
                  Functor&& functor) {
  if (impl::next_invocation_will_dump(label.c_str())) {
    if constexpr (std::is_integral_v<Policy>) {
      impl::register_bounds<Functor>(policy);
    } else {
      impl::register_bounds(policy);
    }
    Kokkos::parallel_for(label, policy, replay_functor(functor));
  } else {
    Kokkos::parallel_for(label, policy, functor);
  }
}

void add_metadata(const std::string& key, const std::string& value);
}  // namespace krepe
