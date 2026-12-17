// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_MATMUL_PLAN_H
#define VECOPS_MATMUL_PLAN_H

#include "vecops/matmul/Config.h"
#include "vecops/matmul/details/planning/FamilyPlan.h"

namespace vecops::matmul {

/** Bind a matrix multiplication configuration to its family and execution plan.
 * The selected adapter uses the same configuration for workspace queries and
 * execution. Architecture-family adapters can prepare a reusable invocation.
 */
template <typename Config>
struct ConfiguredPlan {
  using Implementation = details::SelectedImplementation<typename Config::Atom>;
  using ResourceRequirements = kernel::matmul_implementation::resource_requirements_t<Implementation>;
  using Family = details::selected_family_t<Config>;
  using Adapter = details::FamilyPlan<Family, Config>;
};

} // namespace vecops::matmul

#endif // VECOPS_MATMUL_PLAN_H
