# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Source-level attention plans and invocation-local packed panels."""

from dataclasses import dataclass

from .kernel import View


@dataclass(frozen=True, slots=True)
class AttentionSchedule:
  blocked_rescale: bool = False
  materialize_dense: bool = False
  assemble_sparse: bool = False
  assemble_packed: bool = False
  widen_reused_key_mask: bool = False


@dataclass(frozen=True, slots=True)
class AttentionBlocks:
  key: View
  value: View
  packed_key: View
  packed_value: View
  ready: View | None
  block_k: int
  format: str
  owners: tuple
