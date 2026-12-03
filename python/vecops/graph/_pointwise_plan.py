# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""One metadata-only pointwise selection rule for discovery and real binding."""

import os
from dataclasses import dataclass
from typing import Any
from weakref import ReferenceType

from . import _int_scalar, _pointwise, _reduction

_INPLACE = frozenset({"aten::add_", "aten::sub_", "aten::mul_", "aten::div_",
                       "aten::copy_", "aten::fill_"})


@dataclass(frozen=True, slots=True)
class DiscoveredSelection:
  session: ReferenceType
  execution: Any
  instructions: list
  instruction_count: int
  policy: tuple
  registry: tuple
  kernels: tuple[dict, dict]

  def matches(self, session, execution, instructions, policy, registry):
    return (session is not None and self.session() is session and self.execution is execution
            and self.instructions is instructions and self.instruction_count == len(instructions)
            and self.policy == policy and self.registry == registry)


def tape_policy(parallelism, vector_token, borrow_outputs):
  return (parallelism, vector_token, borrow_outputs,
          os.environ.get("VECOPS_GRAPH_SHORT_REDUCTION", "1"),
          os.environ.get("VECOPS_GRAPH_INTEGER_SCALARS", "1"))


def _explicit_output(schema, arguments):
  if schema.name == "aten::add" and schema.overload_name == "out" and len(arguments) == 4:
    return arguments[3]
  return None


def select_tape(tape, execution, parallelism, vector_token, borrow_outputs):
  from ._replay import _Ref

  def metadata(ref):
    return execution.tensors[ref.id].metadata

  def storage(ref):
    return execution.tensors[ref.id].storage_id

  escaping = ({tensor.storage_id for tensor in execution.tensors.values() if tensor.escapes}
              if not borrow_outputs else set())
  kernels, pointwise, aliases = {}, {}, {}
  for ordinal, instruction in enumerate(tape.instructions):
    output = instruction.result
    if not isinstance(output, _Ref):
      continue
    schema = instruction.function._schema
    explicit = _explicit_output(schema, instruction.arguments)
    if schema.name not in _INPLACE and explicit is None and storage(output) in escaping:
      continue
    selected = select_kernel(schema, instruction.arguments, output, metadata,
                             parallelism, vector_token, kernels=kernels, storage=storage)
    if selected is not None:
      compiled, left, right, target, alpha, inplace = selected
      pointwise[ordinal] = (compiled, left, right, target, alpha)
      if inplace:
        aliases[ordinal] = (output, target)
  return pointwise, aliases


def select_kernel(schema, arguments, result, metadata, parallelism, vector_token, *,
                  kernels=None, storage=None):
  """Select the existing source kernel without allocating or binding storage."""
  explicit = _explicit_output(schema, arguments)
  inplace = schema.name in _INPLACE or explicit is not None
  reduction = (
    _reduction.select(schema, arguments, result, metadata)
    if os.environ.get("VECOPS_GRAPH_SHORT_REDUCTION", "1") != "0"
    else None
  )
  integer = (
    _int_scalar.select(schema, arguments, result, metadata)
    if os.environ.get("VECOPS_GRAPH_INTEGER_SCALARS", "1") != "0"
    else None
  )
  selected = (
    (31, integer[0], integer[0], integer[1])
    if integer is not None
    else (30, reduction, reduction, 0.0)
    if reduction is not None
    else _pointwise.select(schema, arguments, result, metadata)
  )
  if selected is None:
    return None
  code, a, b, alpha = selected
  output = explicit if explicit is not None else arguments[0] if inplace else result
  am, bm, om = metadata(a), metadata(b), metadata(output)
  if explicit is not None:
    # An out overload can resize its operand or compute in a different dtype
    # before converting to the destination. Bind only an independent fixed
    # destination with the same arithmetic dtype as both inputs.
    if (explicit.id != result.id or storage is None
        or storage(output) in {storage(a), storage(b)}
        or (am.dtype, am.shape) != (om.dtype, om.shape)
        or (bm.dtype, bm.shape) != (om.dtype, om.shape)):
      return None
  if any(m.device != "cpu" or (m.shape and m.shape[-1] != 1 and m.strides[-1] != 1) for m in (am, bm, om)):
    return None
  if not (
    _pointwise.contiguous_layout(om.shape, om.strides)
    or (schema.name == "aten::copy_" and _pointwise.nonoverlapping_layout(om.shape, om.strides))
  ):
    return None
  if code == 31:
    factory = _int_scalar.kernel
    spec = (am.shape, am.strides, om.shape, om.strides, parallelism, vector_token)
  elif code == 30:
    factory = _reduction.kernel
    spec = (
      am.shape,
      am.strides,
      am.dtype.removeprefix("torch."),
      om.shape,
      om.strides,
      om.dtype.removeprefix("torch."),
      parallelism,
      vector_token,
    )
  else:
    factory = _pointwise.kernel
    spec = (
      code,
      am.shape or (1,),
      am.strides or (1,),
      am.dtype.removeprefix("torch."),
      bm.shape or (1,),
      bm.strides or (1,),
      bm.dtype.removeprefix("torch."),
      om.shape or (1,),
      om.strides or (1,),
      om.dtype.removeprefix("torch."),
      parallelism,
      vector_token,
    )
  if kernels is None:
    compiled = factory(*spec)
  else:
    # Kernel factories re-attest the compiler pipeline on entry. A single
    # graph's selection pass uses one policy, and only immutable geometry and
    # specialization belong in this memo. The tensor references stay local
    # to each instruction.
    key = (factory, spec)
    if (compiled := kernels.get(key)) is None:
      compiled = kernels[key] = factory(*spec)
  return compiled, a, b, output, alpha, inplace
