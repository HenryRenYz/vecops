# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Backend compilation boundary; other targets need not use Vector IR or C++."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LoweredArtifact:
  kernel: object
  lowered: object
  source: str
  backend_ir: object | None = None
  translation_units: tuple[tuple[str, str], ...] = ()


class Backend(Protocol):
  """Own target legalization and emission, after source capture.

  The current driver consumes a source artifact for the native build adapter.
  Additional targets may provide their own build/runtime adapter rather than
  pretending to have CPU vector tags or a C++ emitter.
  """

  def lower(self, template, out_idx, *, pipeline=None, options=None) -> LoweredArtifact: ...
