# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compact address-free execution graph rows for persistent replay templates."""

from .ir import (
    AccessKind, Event, ExecutionGraph, Loop, LoopSample, StorageValue,
    TensorKind, TensorMetadata, TensorUse, TensorValue, _field_names, _plain,
)

try:
  from .._graph_template_native import materialize_rows as _native_rows
except ImportError:
  _native_rows = None

_FORMAT = 1
_ACCESS = tuple(AccessKind)
_ACCESS_INDEX = {access.value: index for index, access in enumerate(_ACCESS)}
_KINDS = tuple(TensorKind)
_KIND_INDEX = {kind.value: index for index, kind in enumerate(_KINDS)}


def pack_graph(graph):
  """Store shared geometry once and omit repeated record field names."""
  if (any(identity != tensor.id for identity, tensor in graph.tensors.items())
      or any(identity != storage.id for identity, storage in graph.storages.items())):
    raise ValueError('replay graph table keys must match record identities')
  metadata, scopes = {}, {}

  def row(record, **encoded):
    return [encoded[key] if key in encoded else _plain(getattr(record, key))
            for key in _field_names(type(record))]

  tensors = []
  for tensor in graph.tensors.values():
    shape, strides, *rest = row(tensor.metadata)
    geometry = (tuple(shape), tuple(strides), *rest)
    tensors.append(row(tensor, metadata=metadata.setdefault(geometry, len(metadata)),
                       kind=_KIND_INDEX[tensor.kind]))
  events = []
  for event in graph.events:
    scope = tuple(_plain(event.scope))
    uses = [row(use, access=_ACCESS_INDEX[use.access]) for use in event.uses]
    events.append(row(event, uses=uses, scope=scopes.setdefault(scope, len(scopes))))
  packet = {key: _plain(getattr(graph, key)) for key in _field_names(ExecutionGraph)
            if key not in ('tensors', 'events', 'storages')}
  return dict(packet, template_rows=_FORMAT, metadata=list(metadata), scopes=list(scopes),
              tensors=tensors, events=events, storages=[row(storage) for storage in graph.storages.values()])


def _table_entry(table, index):
  if type(index) is not int or not 0 <= index < len(table):
    raise ValueError('invalid replay template table index')
  return table[index]


def _by_id(records):
  result = {}
  for record in records:
    if record.id in result:
      raise ValueError(f'duplicate replay template identity: {record.id}')
    result[record.id] = record
  return result


def _python_rows(packet, metadata, scopes):
  def row_fields(row, cls):
    if type(row) not in (tuple, list) or len(row) != len(_field_names(cls)):
      raise ValueError(f'invalid packed replay {cls.__name__} row')
    return row

  def tensor(row):
    identity, meta, storage, name, kind, *rest = row_fields(row, TensorValue)
    return TensorValue(identity, TensorMetadata(*_table_entry(metadata, meta)), storage, name,
                       _table_entry(_KINDS, kind), *rest)

  def event(row):
    identity, index, kind, name, scope, uses, outputs, attributes = row_fields(row, Event)
    return Event(identity, index, kind, name, _table_entry(scopes, scope),
                 [TensorUse(tensor_id, _table_entry(_ACCESS, access), *rest)
                  for tensor_id, access, *rest in (row_fields(use, TensorUse) for use in uses)],
                 outputs, attributes)

  return ([event(row) for row in packet['events']], _by_id(map(tensor, packet['tensors'])),
          _by_id(StorageValue(*row_fields(row, StorageValue)) for row in packet['storages']))


def load_graph(packet):
  """Reconstruct an independent, validated graph from compact rows."""
  if type(packet) is not dict or type(packet.get('template_rows')) is not int or packet['template_rows'] != _FORMAT:
    raise ValueError('unsupported replay graph template format')
  def geometry(row):
    if type(row) not in (list, tuple) or len(row) != len(_field_names(TensorMetadata)):
      raise ValueError('invalid packed replay geometry row')
    shape, strides, *rest = row
    return tuple(shape), tuple(strides), *rest

  metadata = [geometry(row) for row in packet['metadata']]
  scopes = [tuple(scope) for scope in packet['scopes']]
  if _native_rows is None:
    events, tensors, storages = _python_rows(packet, metadata, scopes)
  else:
    events, tensors, storages = _native_rows(packet, metadata, scopes, _KINDS, _ACCESS, TensorMetadata,
                                            TensorValue, TensorUse, Event, StorageValue)
  loops = [Loop(**dict(row, scope=tuple(row['scope']),
                       samples=[LoopSample(**sample) for sample in row['samples']]))
           for row in packet['loops']]
  graph = ExecutionGraph(packet['name'], events, tensors, storages,
      loops, packet['inputs'], packet['outputs'], packet['attributes'], packet['format_version'])
  graph.validate()
  return graph
