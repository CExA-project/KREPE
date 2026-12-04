// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#include <Kokkos_Core.hpp>
#include <krepe/extractor.hpp>

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  Kokkos::TeamPolicy<> policy(32, 1);
  policy.set_chunk_size(8);
  krepe::parallel_for("team_chunk_size", policy,
                      KOKKOS_LAMBDA(const decltype(policy)::member_type&){});
  Kokkos::fence();
}
