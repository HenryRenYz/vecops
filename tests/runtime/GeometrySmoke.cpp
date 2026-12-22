// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/platform/Geometry.h"

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace vecops::platform;

int main() {
  if (bind_geometry(nullptr) != VECOPS_STATUS_INVALID_ARGUMENT)
    throw std::runtime_error("missing geometry accepted");
  auto host = geometry();
  auto invalid = host;
  invalid.inter_numa = 3;
  if (bind_geometry(&invalid) != VECOPS_STATUS_INVALID_ARGUMENT)
    throw std::runtime_error("malformed isolation accepted");
  auto different = host;
  different.l2_bytes *= 2;
  if (bind_geometry(&different) != VECOPS_STATUS_ABI_MISMATCH)
    throw std::runtime_error("changed host geometry accepted");
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  for (unsigned i = 0; i < 8; ++i)
    threads.emplace_back([&] {
      for (unsigned j = 0; j < 128; ++j)
        if (bind_geometry(&host) != VECOPS_STATUS_OK)
          failed = true;
    });
  for (auto& t : threads)
    t.join();
  return failed ? 1 : 0;
}
