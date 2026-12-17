# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Read the calling thread's current ARM SVE/SME vector lengths.

Each lookup uses the same caller-thread readings as the native runtime. Include
:attr:`VectorState.env_token` in cache identities that depend on those lengths.
"""

from __future__ import annotations

import dataclasses

from . import _C


@dataclasses.dataclass(frozen=True)
class VectorState:
  """Current-thread vector lengths in bytes (None if unavailable)."""

  sve_bytes: int | None
  sme_bytes: int | None

  @property
  def env_token(self) -> str:
    """Canonical, process-independent token suitable for a build/cache key."""
    sve = str(self.sve_bytes) if self.sve_bytes is not None else "none"
    sme = str(self.sme_bytes) if self.sme_bytes is not None else "none"
    return f"arm-vector-state:v1:sve={sve}:sme={sme}"


def get_vector_state() -> VectorState:
  """Read this thread's vector state; unavailable extensions yield ``None``."""
  sve, sme = _C.current_thread_vector_lengths()
  return VectorState(sve or None, sme or None)


__all__ = ["VectorState", "get_vector_state"]
