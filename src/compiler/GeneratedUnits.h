// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <set>
#include "vecops/compiler/Compiler.h"

namespace vecops::compiler::detail {

// Private to the source compiler. Arbitrary compile_batch callers cannot opt
// handwritten sources into the generated-unit dependency contract.
struct GeneratedUnits {
  std::vector<bool> split;
  std::set<std::filesystem::path> standalone;
  std::vector<std::function<void()>> publish;
};

BuildBatchResult compile_tasks(const KernelBuildBatchRequest& request, GeneratedUnits* generated);

} // namespace vecops::compiler::detail
