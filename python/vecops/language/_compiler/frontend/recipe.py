# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Parameterized, typed library recipes. No retained caller IR or compiled code."""

import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass

from ... import _dtype as DT
from .. import ir as I
from ..ir.traversal import _frozen_ir_node, owned_values
from .capture import Body
from .helpers import ValueFunction


class _Unsupported(Exception):
  pass


@dataclass(frozen=True)
class _Program:
  """Postorder constructors over formal slots, preserving exact DAG sharing."""

  instructions: tuple
  result: int

  def instantiate(self, inputs):
    values = list(inputs)
    for kind, operands in self.instructions:
      if kind is None:
        value = operands
      elif kind is tuple or kind is list:
        value = kind(map(values.__getitem__, operands))
      else:
        value = kind(*map(values.__getitem__, operands))
      values.append(value)
    return values[self.result]


class _Slots:
  """Input slots double as an exact staging key, including identity partitions."""

  def __init__(self):
    self.indices = {}
    self.values = []
    self.instructions = []

  def number(self, value, *, formal):
    key = id(value)
    if key in self.indices:
      result = self.indices[key]
      if result is None:
        raise _Unsupported
      return result
    if len(self.values) >= 32768:
      raise _Unsupported
    self.indices[key] = None
    kind = type(value)
    if kind is Body and formal:
      record = Body, value.identity
    elif kind in (str, int, bytes, bool, float, type(None), DT.DType):
      if formal:
        record = kind, struct.pack("!d", value) if kind is float else value
      else:
        record = None, value
    else:
      if kind is tuple or (not formal and kind is list):
        children = value
      elif (formal and kind is ValueFunction or isinstance(value, I.Node) and
            (_frozen_ir_node(kind) or not formal and kind is I.Block)):
        children = owned_values(value)
      else:
        raise _Unsupported
      record = kind, tuple(self.number(child, formal=formal) for child in children)
    result = len(self.values)
    self.indices[key] = result
    self.values.append(value)
    self.instructions.append(record)
    return result


_local = threading.local()


def expand(body, arguments, keywords, overrides, catalog, prefix, hardware, streaming_bytes, build):
  """Reuse only a fully matched specialization in this compiler thread.

  Keep the lexical prefix in the guard: arbitrary raw strings cannot be
  alpha-renamed safely. Captures and helper override identities are rebuilt
  before lookup. A new operation catalog starts a new cache generation.
  """
  if catalog is None:
    return build()
  if getattr(_local, "catalog", None) is not catalog:
    _local.catalog = catalog
    _local.programs = OrderedDict()
  programs = _local.programs
  slots = _Slots()
  try:
    slots.number((arguments, tuple(keywords.items()), tuple(overrides.items()), hardware, streaming_bytes), formal=True)
    key = body.identity, prefix, tuple(slots.instructions)
  except (_Unsupported, RecursionError):
    return build()
  if key in programs:
    programs.move_to_end(key)
    return programs[key].instantiate(slots.values)

  result = build()
  slots.instructions.clear()
  try:
    root = slots.number(result, formal=False)
  except (_Unsupported, RecursionError):
    return result
  programs[key] = _Program(tuple(slots.instructions), root)
  if len(programs) > 24:
    programs.popitem(last=False)
  return result
