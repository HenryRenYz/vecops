// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "Mapping.h"

#include <mutex>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] shm {


// Failure cannot certify remote quiescence. End publication while preserving
// existing aliases and local backing until kernel-owned lifetime ends.
void retain_unproven(std::vector<Root> roots,std::shared_ptr<mm::MemoryRuntime> runtime) {
  for (const auto& root : roots)
    if (root.backing) (void)root.backing->withdraw_export();
  struct Retained {std::vector<Root> roots;std::shared_ptr<mm::MemoryRuntime> runtime;};
  static auto* mutex=new std::mutex;
  static auto* records=new std::vector<Retained>;
  std::lock_guard lock(*mutex);records->push_back({std::move(roots),std::move(runtime)});
}

} // namespace shm
} // namespace vecops::comm
