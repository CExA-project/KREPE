// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#include <Kokkos_Core.hpp>
#include <krepe/extractor.hpp>

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  const Kokkos::RangePolicy<Kokkos::IndexType<int>> range(
      -40, -8, Kokkos::ChunkSize(16));
  krepe::parallel_for("explicit_negative_bounds", range, KOKKOS_LAMBDA(int){});
  Kokkos::fence();
}
