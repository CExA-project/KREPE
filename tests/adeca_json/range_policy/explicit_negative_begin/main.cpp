// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#include <Kokkos_Core.hpp>
#include <krepe/extractor.hpp>

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  const Kokkos::RangePolicy<Kokkos::IndexType<int>> range(-24, 8,
                                                          Kokkos::ChunkSize(8));
  krepe::parallel_for("explicit_negative_begin", range, KOKKOS_LAMBDA(int){});
  Kokkos::fence();
}
