# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Public template-compilation façade; lowering and runtime are separate packages."""

from ._compiler.driver import compile
from ._runtime.kernel import CompiledKernel

# Preserve public import identities for introspection/pickling after relocation.
compile.__module__ = __name__
CompiledKernel.__module__ = __name__


def compile_pending() -> int:
  """Register pending Torch operators, building their shared adapter on demand."""
  from .._schema_bridge import compile_pending_torch_bridges

  return compile_pending_torch_bridges()


__all__ = ["CompiledKernel", "compile", "compile_pending"]
