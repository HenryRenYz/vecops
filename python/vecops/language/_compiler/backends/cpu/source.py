# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""CPU source-kernel schema and constexpr specialization adaptation."""

from __future__ import annotations

import inspect
from typing import Any

from ....._dtype import Const as SchemaConst
from ....._dtype import DType as SchemaDType
from ....._schema import KernelDef, TensorAccess, TensorDef, ValueDef
from ....expr import Const
from ....template import TemplateIR, _CaptureAlias, _DTypeBinding
from ....types import TensorType


def _specialization_environment(ir: TemplateIR):
  values: dict[str, Any] = {}
  kinds: dict[str, type] = {}
  order: list[str] = []
  for capture in ir.captures:
    name = getattr(capture, "name", None)
    if not name:
      continue
    if isinstance(capture, _CaptureAlias):
      capture = capture.value
    if isinstance(capture, Const):
      kind = SchemaConst
      value = int(capture.value)
    elif isinstance(capture, _DTypeBinding):
      kind = SchemaDType
      value = capture.dtype.abi
    else:
      continue
    if name in kinds and (kinds[name] is not kind or values[name] != value):
      raise ValueError(f"captured specialization name {name!r} has conflicting values")
    kinds[name] = kind
    values[name] = value
    if name not in order:
      order.append(name)
  return kinds, values, tuple(order)


def _build_definition(ir: TemplateIR, out_idx: tuple[int, ...], *, runtime_parallelism=False):
  parameters = []
  signature_parameters = tuple(ir.signature.parameters.values())
  for index, parameter in enumerate(signature_parameters):
    if parameter.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
      raise TypeError("T.template functions do not support *args or **kwargs")
    annotation = ir.annotations.get(parameter.name, parameter.annotation)
    if annotation is inspect.Parameter.empty:
      raise TypeError(f"template parameter {parameter.name!r} requires an annotation")
    if isinstance(annotation, TensorType):
      access_name = annotation.access
      if index in out_idx and access_name == "input":
        access_name = "output"
      access = {
        "input": TensorAccess.input,
        "output": TensorAccess.output,
        "inout": TensorAccess.inout,
      }[access_name]
      optional = annotation.optional or parameter.default is None
      if optional and access != TensorAccess.input:
        raise TypeError(f"output tensor {parameter.name!r} cannot be optional")
      parameters.append(
        TensorDef(
          parameter.name,
          annotation.shape,
          annotation.concrete_strides,
          dtype=annotation.dtype.abi if annotation.dtype is not None else None,
          optional=optional,
          access=access,
        )
      )
    else:
      dtype = annotation.abi
      if parameter.default is inspect.Parameter.empty:
        parameters.append(ValueDef(parameter.name, dtype))
      else:
        parameters.append(ValueDef(parameter.name, dtype, parameter.default))

  for index in out_idx:
    if not isinstance(parameters[index], TensorDef):
      raise TypeError(f"out_idx parameter {signature_parameters[index].name!r} is not a tensor")
    if parameters[index].optional:
      raise TypeError(f"out_idx parameter {signature_parameters[index].name!r} cannot be optional")

  kinds, values, order = _specialization_environment(ir)
  definition = KernelDef(ir.name, parameters, values=kinds, runtime_parallelism=runtime_parallelism)
  return definition, values, order
