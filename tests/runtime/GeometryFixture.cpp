// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/platform/Geometry.h"

// Built with hidden visibility so each module owns independent function statics.
extern "C" __attribute__((visibility("default"))) int probe(const VecopsPlatformGeometry* host) {
  using namespace vecops::platform;
  if (host && bind_geometry(host) != VECOPS_STATUS_OK)
    return 1;
  const auto local = geometry();
  if (!host)
    return local.cache_line <= 0;
  auto changed = *host;
  changed.inter_numa *= 2;
  return bind_geometry(&changed) != VECOPS_STATUS_ABI_MISMATCH ||
         local.l2_bytes != host->l2_bytes || local.inter_numa != host->inter_numa;
}
