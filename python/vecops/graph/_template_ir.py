# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compact address-free execution graph rows for persistent replay templates."""

from .ir import (
    AccessKind, Event, ExecutionGraph, Loop, LoopSample, StorageValue,
    TensorKind, TensorMetadata, TensorUse, TensorValue, _field_names, _plain,
)

from .._graph_template_native import materialize_rows as _native_rows

_FORMAT = 2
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
  events, operations = [], {}
  for event in graph.events:
    scope = tuple(_plain(event.scope))
    uses = [row(use, access=_ACCESS_INDEX[use.access]) for use in event.uses]
    attributes = _plain(event.attributes)
    if 'schema' in attributes and type(attributes['schema']) is str:
      signature = attributes.pop('schema')
    else:
      signature = None
    operation = (event.kind, event.name, signature)
    events.append([event.id, event.index, operations.setdefault(operation, len(operations)),
                   scopes.setdefault(scope, len(scopes)), uses, _plain(event.outputs), attributes])
  packet = {key: _plain(getattr(graph, key)) for key in _field_names(ExecutionGraph)
            if key not in ('tensors', 'events', 'storages')}
  return dict(packet, template_rows=_FORMAT, operations=list(operations), metadata=list(metadata), scopes=list(scopes),
              tensors=tensors, events=events, storages=[row(storage) for storage in graph.storages.values()])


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
  events, tensors, storages = _native_rows(packet, metadata, scopes, _KINDS, _ACCESS, TensorMetadata,
                                            TensorValue, TensorUse, Event, StorageValue)
  loops = [Loop(**dict(row, scope=tuple(row['scope']),
                       samples=[LoopSample(**sample) for sample in row['samples']]))
           for row in packet['loops']]
  graph = ExecutionGraph(packet['name'], events, tensors, storages,
      loops, packet['inputs'], packet['outputs'], packet['attributes'], packet['format_version'])
  graph.validate()
  return graph
