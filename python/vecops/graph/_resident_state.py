# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Address-free resident state facts extracted from an execution graph."""
import math
from dataclasses import dataclass
from typing import NamedTuple

from .ir import TensorKind


class _StateStorage(NamedTuple):
  id: str
  size: int
  reads: int
  names: tuple[str, ...]
  required_declarations: frozenset[str]


@dataclass(frozen=True)
class ResidentStateFacts:
  """Logical facts used by state placement, with no process-local bindings."""

  readonly_buffers: frozenset[str]
  storages: tuple[_StateStorage, ...]

  @classmethod
  def from_graph(cls, graph):
    from vecops.planner import storage_traffic

    def names(value):
      return {name for name in (value.name, *value.annotations.get('names', ())) if name}

    readonly = frozenset(name for tensor in graph.tensors.values()
                         if tensor.kind == TensorKind.buffer and tensor.read_only for name in names(tensor))
    writes = {graph.tensors[use.tensor_id].storage_id for event in graph.events
              for use in event.uses if use.access.writes}
    traffic = storage_traffic(graph)
    rows = []
    for storage in graph.storages.values():
      if storage.id in writes or not isinstance(storage.bytes, int) or storage.bytes <= 0:
        continue
      observed_names, declarations = set(), set()
      for key in storage.tensors:
        tensor = graph.tensors[key]
        if tensor.kind not in (TensorKind.parameter, TensorKind.buffer):
          continue
        aliases = names(tensor)
        if not tensor.read_only:
          if tensor.kind != TensorKind.buffer or not aliases:
            break
          declarations.update(aliases)
        observed_names.update(aliases)
      else:
        if observed_names:
          rows.append(_StateStorage(storage.id, storage.bytes, math.ceil(traffic.get(storage.id, 0)),
                                    tuple(sorted(observed_names)), frozenset(declarations)))
    return cls(readonly, tuple(rows))

  def to_packet(self):
    return {'version': 1, 'readonly_buffers': sorted(self.readonly_buffers),
            'storages': [[row.id, row.size, row.reads, list(row.names), sorted(row.required_declarations)]
                         for row in self.storages]}

  @classmethod
  def from_packet(cls, packet):
    def names(items):
      if not isinstance(items, list) or any(type(item) is not str or not item for item in items):
        raise ValueError('invalid resident state names')
      result = frozenset(items)
      if len(result) != len(items):
        raise ValueError('duplicate resident state names')
      return result

    if (not isinstance(packet, dict) or type(packet.get('version')) is not int
        or packet['version'] != 1 or not isinstance(packet.get('storages'), list)):
      raise ValueError('unsupported resident state plan')
    readonly = names(packet['readonly_buffers'])
    rows, seen = [], set()
    for identity, size, reads, aliases, required in packet['storages']:
      aliases, required = names(aliases), names(required)
      if (type(identity) is not str or not identity or identity in seen
          or type(size) is not int or not 0 < size < 1 << 64
          or type(reads) is not int or reads < 0 or not aliases or not required <= aliases):
        raise ValueError('invalid resident state storage')
      seen.add(identity)
      rows.append(_StateStorage(identity, size, reads, tuple(sorted(aliases)), required))
    return cls(readonly, tuple(rows))
