// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright Contributors to the KREPE project

#include <Kokkos_Core.hpp>
#include <krepe/extractor.hpp>

int main(int argc, char* argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  const Kokkos::RangePolicy<> range(40, 72, Kokkos::ChunkSize(4));
  krepe::parallel_for("explicit", range, KOKKOS_LAMBDA(int){});
  Kokkos::fence();
}
