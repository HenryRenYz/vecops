# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Intern scalar metadata within a validation scope, without copying IR reads."""

from collections import Counter

from .... import _dtype as DT
from ... import ir as I


class GeometryDAG:
  """Keys contain child numbers, so work depends on DAG edges, not tree size."""

  def __init__(self):
    self.nodes = []
    self.keys = {}
    self.identities = {}

  def number(self, value):
    entry = self.identities.get(id(value))
    if entry is not None:
      return entry[1]
    arguments = tuple(self.number(arg) for arg in value.args)
    data = value.data
    scalar_data = (type(None), int, bool, str, DT.DType)
    if not (isinstance(data, scalar_data) or isinstance(data, tuple) and all(isinstance(v, scalar_data) for v in data)):
      # A descriptor can carry a storage/capture identity. Never merge it
      # using the structural equality of a view or an effectful operation.
      data = ("capture", id(value))
    key = value.op, value.type.dtype, value.type.weak, arguments, data
    number = self.keys.get(key)
    if number is None:
      number = len(self.nodes)
      self.keys[key] = number
      self.nodes.append((value, arguments))
    self.identities[id(value)] = value, number
    return number

  def uses(self, roots):
    counts = Counter(roots)
    for _, edges in self.nodes:
      counts.update(edges)
    return counts

def total_geometry(value):
  """Operations safe to evaluate even on an inactive metadata path."""
  if not isinstance(value.type, I.ScalarType) or not (value.type.dtype.is_integer or value.type.dtype == DT.bool_):
    return False
  if value.op in {"literal", "local", "frozen", "raw", "symbol", "worker_capacity", "streaming_lanes", "cache_bytes"}:
    return True
  if value.op in {"floordiv", "ceildiv", "mod"}:
    divisor = I.constant(value.args[1])
    return type(divisor) is int and 0 < divisor <= value.type.dtype.integer_max
  return value.op in {"min", "max", "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "not", "where"}
