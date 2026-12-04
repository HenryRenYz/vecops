# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""CPU lowering contracts, distinct from target-independent semantics/costs."""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from types import MappingProxyType

from ...operations import OpDef, Trait, register_operation, unregister_operation
from ...operations import snapshot as operation_snapshot
from ...operations.pointwise import Pointwise
from ...operations.registry import registry_transaction


@dataclass(frozen=True)
class CPUImplementation:
  operation: str
  vector_name: str | None = None
  scalar_kind: str = "special"
  scalar_spelling: str | None = None
  wordwise_math: bool = False
  lane_fallback: bool = False
  # C++ entry points may instantiate Half<Tag> implicitly. -1 refers to
  # the result domain; nonnegative entries refer to operand domains.
  half_domains: tuple[int, ...] = ()
  version: str = "1"
  nonpositive_or_nan: bool = False
  static_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Implementations:
  definitions: object
  fingerprint: str

  def get(self, operation):
    return self.definitions.get(operation, CPUImplementation(operation))


_registry = {}
_lock = threading.RLock()
_snapshot = None


def register_implementation(implementation):
  global _snapshot
  with _lock:
    if implementation.operation in _registry:
      raise ValueError(f"CPU implementation {implementation.operation!r} already registered")
    _registry[implementation.operation] = implementation
    _snapshot = None


def unregister_implementation(name):
  global _snapshot
  with _lock:
    del _registry[name]
    _snapshot = None


def snapshot():
  global _snapshot
  with _lock:
    if _snapshot is None:
      definitions = dict(_registry)
      _snapshot = Implementations(
        MappingProxyType(definitions), hashlib.sha256(repr(sorted(definitions.items())).encode()).hexdigest()
      )
    return _snapshot


def register_vec_intrinsic(name, *, cpo, arity, domain, predicate, mask, cse, version):
  """Register a same-shape call to one public C++ vec entry point."""
  if not all(isinstance(v, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", v) for v in (name, cpo)):
    raise ValueError("operation and CPO must be C++ identifiers")
  if not all(type(flag) is bool for flag in (predicate, mask, cse)):
    raise ValueError("predicate, mask and cse must be bool")
  if not isinstance(version, str) or not version:
    raise ValueError("operation version must be a nonempty string")
  traits = Trait.ELEMENTWISE | Trait.TRANSPOSE_STREAMABLE
  if predicate or domain == "predicate":
    traits |= Trait.COMPARISON
  if cse:
    traits |= Trait.CSE
  with registry_transaction():
    register_operation(OpDef(
      name, "arithmetic", traits,
      arity=arity, keywords=("mask", "first", "other", "zero") if mask else (), version=version,
      pointwise=Pointwise(domain, predicate=predicate, masked=mask),
    ))
    try:
      register_implementation(CPUImplementation(name, cpo, "vec_cpo", version=version))
    except BaseException:
      unregister_operation(name)
      raise


_INFIX = {
  "add": "+",
  "sub": "-",
  "mul": "*",
  "div": "/",
  "lt": "<",
  "le": "<=",
  "gt": ">",
  "ge": ">=",
  "eq": "==",
  "ne": "!=",
  "and": "&&",
  "or": "||",
  "mask_xor": "!=",
  "bit_and": "&",
  "bit_or": "|",
  "bit_xor": "^",
  "shl": "<<",
  "shr": ">>",
}
_PREFIX = {"neg": "-", "not": "!", "identity": "+", "bit_not": "~"}
_VECTOR = {
  "lt": "cmplt",
  "le": "cmple",
  "gt": "cmpgt",
  "ge": "cmpge",
  "eq": "cmpeq",
  "ne": "cmpne",
  "fma": "fmadd",
  "and": "mask_and",
  "or": "mask_or",
  "not": "mask_not",
  "saturating_add": "add",
  "saturating_sub": "sub",
}
_HALF_DOMAINS = {
  **dict.fromkeys(("lower", "upper", "even", "odd"), (0,)),
  **dict.fromkeys(("concat", "interleave", "concat_even", "concat_odd", "interleave_even", "interleave_odd"), (-1,)),
}
_NONPOSITIVE_EXP = {"exp_neg": "exp", "exp2_neg": "exp2"}
for name, definition in operation_snapshot().definitions.items():
  kind, spelling = "special", None
  if name in _INFIX:
    kind, spelling = "infix", _INFIX[name]
  elif name in _PREFIX:
    kind, spelling = "prefix", _PREFIX[name]
  elif definition.traits & Trait.UNARY_MATH:
    kind, spelling = ("reciprocal", name) if name in {"rcp", "rsqrt"} else ("std_math", name.removesuffix("_neg"))
  elif name in {"min", "max"}:
    kind, spelling = "std_binary", name
  elif definition.pointwise is not None:
    kind = "vec_cpo"
  lane_fallback = name in {"floordiv", "mod", "ceildiv"}
  register_implementation(
    CPUImplementation(
      name,
      _VECTOR.get(name, _NONPOSITIVE_EXP.get(name, name)) if definition.traits & Trait.ELEMENTWISE else None,
      kind,
      spelling,
      bool(definition.traits & Trait.ACCURACY),
      lane_fallback,
      _HALF_DOMAINS.get(name, ()),
      nonpositive_or_nan=name in _NONPOSITIVE_EXP,
      static_options=("saturate",) if name in {"saturating_add", "saturating_sub"} else (),
    )
  )
