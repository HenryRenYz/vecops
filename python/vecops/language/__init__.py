# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Tile-style Python metaprogramming frontend for vecops kernels."""

from . import aes, amx, cost, fp, library, passes, random, sme, sve
from ._compiler.pipeline import load_builtin_passes as _load_builtin_passes
from ._runtime.kernel import invoke_torch, torch_tensor_specializations
from .compile import CompiledKernel, compile, compile_pending
from .debug import DebugOptions, lower, stderr, stdout
from .expr import (
  Any,
  Const,
  Dynamic,
  Predicate,
  any,
  dynamic,
  is_value,
  maximum,
  minimum,
)
from .jit import jit
from .template import TemplateFunction, template
from .types import Tensor, TensorType

_load_builtin_passes()
from ._dtype import DType, DTypeKind
from .dsl import *
from .dsl import __all__ as _dsl_exports

__all__ = [
  "Any",
  "CompiledKernel",
  "Const",
  "DType",
  "DTypeKind",
  "DebugOptions",
  "Dynamic",
  "Predicate",
  "TemplateFunction",
  "Tensor",
  "TensorType",
  "any",
  "compile",
  "compile_pending",
  "dynamic",
  "is_value",
  "invoke_torch",
  "torch_tensor_specializations",
  "jit",
  "lower",
  "maximum",
  "minimum",
  "stderr",
  "stdout",
  "template",
]
__all__.extend(_dsl_exports)
__all__ += ["aes", "amx", "cost", "fp", "library", "passes", "random", "sme", "sve"]
