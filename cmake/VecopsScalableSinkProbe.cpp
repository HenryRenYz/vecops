// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include <arm_sve.h>

#if defined(__ARM_FEATURE_SVE)
void vecops_scalable_sink_probe(bool condition, char* address) {
  if (condition)
    *reinterpret_cast<svint16_t*>(address) = svdup_s16(0);
  else
    *reinterpret_cast<svint16_t*>(address + 320) = svdup_s16(0);
}
#endif
