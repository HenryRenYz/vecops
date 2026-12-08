// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_EXECUTION_RESOURCES_H
#define VECOPS_EXECUTION_RESOURCES_H

#include "vecops/execution/ExecutionSession.h"
#include "vecops/execution/details/arm/Resources.h"
#include "vecops/execution/details/x86/Resources.h"

/**
 * @file Resources.h
 * @brief Public architecture-specific lexical hardware-state contracts.
 *
 * session.with_resources(sme::Region{}, inline_noexcept_callback) owns SM/ZA.
 * session.with_resources(amx::Region{}, callback) obtains per-thread Linux
 * XTILEDATA permission and releases tiles on normal/exceptional exit. Inside
 * it, scope.with_configuration(TileConfiguration, callback) loads TILECFG.
 * Nested scopes inherit already-active resources without resetting them.
 * An AMX configuration is destructive: never change it with live tile data.
 * SME callbacks must contain no allocation, exceptions or non-inlined calls.
 */
namespace vecops::execution::sme {
using StreamingZA = details::arm::StreamingZA;
using Region = details::arm::StreamingZARegion;
}
namespace vecops::execution::amx {
using Tiles = details::x86::Tiles;
using TileConfiguration = details::x86::TileConfiguration;
struct Region { using ResourceRequirements = details::ResourceSet<Tiles>; };

#if defined(HAS_AMX_TILE)
/** Own tile state across serial work. Regions that initialize every tile
 * they read may reuse an unchanged configuration. Permission is requested
 * before the first load, and tile state is released on normal or exceptional
 * exit. Configuration IDs must be nonzero and unique per distinct layout. */
class SerialTiles {
public:
  SerialTiles() = default;
  SerialTiles(const SerialTiles&) = delete;
  SerialTiles& operator=(const SerialTiles&) = delete;

  VECOPS_ALWAYS_INLINE void configure(const TileConfiguration& configuration, unsigned id,
                                      bool initializes_tiles) {
    if (configuration_id_ == 0)
      details::x86::ensure_tile_permission();
    if (configuration_id_ != id || !initializes_tiles) {
      configuration.load();
      configuration_id_ = id;
    }
  }

  VECOPS_ALWAYS_INLINE ~SerialTiles() {
    if (configuration_id_ != 0)
      vec::amx::release();
  }

private:
  unsigned configuration_id_ = 0;
};
#endif
}
#endif
