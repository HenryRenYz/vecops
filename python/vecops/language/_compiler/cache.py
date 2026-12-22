# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compilation-core cache and source/compiler identity; no runtime dispatch."""

from __future__ import annotations

import threading
import weakref

from ..._compiler import Compiler
from ..template import TemplateIR

_compile_cache = weakref.WeakValueDictionary()
_compile_lock = threading.RLock()


def _source_identity(ir: TemplateIR) -> str:
  from ..._identity import digest, source_inputs

  inputs = source_inputs(ir.source, dependencies=(*ir.dependencies, *ir.translation_units))
  return digest((inputs, ir.translation_units) if ir.translation_units else inputs)


def _compiler_policy_key(compiler: Compiler, *, placement=True):
  """Return mutable compiler policy, excluding thread-scoped vector state."""
  return (
    compiler.target,
    *((str(compiler.cache_dir), str(compiler.build_dir), compiler.cache_mode, compiler.pch) if placement else ()),
    compiler.cache_namespace,
    tuple(map(str, compiler.include_dirs)),
    compiler.cflags,
    compiler._translation_unit_cflags,
    tuple(map(str, compiler.library_dirs)),
    compiler.libraries,
    compiler.ldflags,
    str(compiler.cc),
    str(compiler.cxx),
    str(compiler.cmake),
    compiler.generator,
    tuple(sorted(compiler.environment.items())),
  )


def _compiler_key(compiler: Compiler, *, placement=True):
  """Return the immutable artifact key, including the snapshot's VL/SVL."""
  policy = _compiler_policy_key(compiler, placement=placement)
  return (policy[0], compiler.vector_state.env_token, *policy[1:])


def _recipe_id(ir, source_identity):
  recipe = ir.recipe_id or f"{ir.name}:{source_identity[:16]}"
  return f"language-v3:{recipe}:{source_identity[:16]}"
