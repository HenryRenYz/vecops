# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Framework-neutral execution and tensor-storage graph IR.

The IR deliberately contains no Torch objects.  Framework adapters translate
their tensors, operators, alias contracts, and loop structure into the plain
dataclasses below; memory planners can therefore consume a serialized graph
without importing the framework that produced it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from functools import cache
from types import MappingProxyType
from enum import Enum
from pathlib import Path
from typing import Any


GRAPH_FORMAT_VERSION = 1
Dimension = int | str


class AccessKind(str, Enum):
  """How one event accesses an existing logical tensor value."""

  read = "read"
  write = "write"
  read_write = "read_write"
  alias = "alias"
  allocate = "allocate"

  @property
  def writes(self) -> bool:
    return self in {AccessKind.write, AccessKind.read_write}


class TensorKind(str, Enum):
  """Origin/ownership class of a logical tensor."""

  input = "input"
  output = "output"
  parameter = "parameter"
  buffer = "buffer"
  temporary = "temporary"
  external = "external"
  unknown = "unknown"


@dataclass
class TensorMetadata:
  """Storage-free tensor properties needed by liveness and allocation."""

  shape: tuple[Dimension, ...]
  strides: tuple[Dimension, ...]
  dtype: str
  device: str
  layout: str = "strided"
  element_size: int | None = None
  storage_offset: Dimension = 0
  logical_bytes: int | str | None = None
  requires_grad: bool = False


@dataclass(frozen=True, slots=True)
class TensorUse:
  """One ordered access to a tensor, including the storage version change."""

  tensor_id: str
  access: AccessKind
  argument: str | None = None
  version_before: int = 0
  version_after: int = 0


@dataclass
class Event:
  """One ordered program event at a stable logical scope."""

  id: str
  index: int
  kind: str
  name: str
  scope: tuple[str, ...] = ()
  uses: list[TensorUse] = field(default_factory=list)
  outputs: list[str] = field(default_factory=list)
  attributes: dict[str, Any] = field(default_factory=dict)

  def payload_access(self, use: TensorUse) -> AccessKind:
    """Resolve allocation separately from initializing the allocated bytes."""
    if use.access != AccessKind.allocate:
      return use.access
    writes = self.attributes.get('writes_allocated_payload', self.kind == 'operator')
    return AccessKind.write if writes else AccessKind.alias


@dataclass
class TensorValue:
  """One logical tensor view/value; aliases share ``storage_id``."""

  id: str
  metadata: TensorMetadata
  storage_id: str
  name: str | None = None
  kind: TensorKind = TensorKind.unknown
  alias_of: str | None = None
  alias_kind: str | None = None
  producer_event: str | None = None
  lifetime_start: int = 0
  lifetime_end: int = 0
  persistent: bool = False
  read_only: bool = False
  escapes: bool = False
  annotations: dict[str, Any] = field(default_factory=dict)


@dataclass
class StorageValue:
  """One physical allocation identity shared by one or more tensor views."""

  id: str
  bytes: int | str | None
  tensors: list[str] = field(default_factory=list)
  allocation_event: str | None = None
  lifetime_start: int = 0
  lifetime_end: int = 0
  external: bool = False
  persistent: bool = False
  annotations: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopSample:
  """One observed prologue/steady/epilogue iteration and its event range."""

  iteration: int | str
  role: str | None
  begin_event: str
  end_event: str | None = None
  input_tensors: list[str] = field(default_factory=list)
  output_tensors: list[str] = field(default_factory=list)


@dataclass
class Loop:
  """A possibly sampled repeated structure in the captured execution."""

  id: str
  name: str
  scope: tuple[str, ...]
  trip_count: int | str
  observed_iterations: list[int | str] = field(default_factory=list)
  samples: list[LoopSample] = field(default_factory=list)
  begin_event: str | None = None
  end_event: str | None = None
  attributes: dict[str, Any] = field(default_factory=dict)


@cache
def _field_names(cls):
  return tuple(item.name for item in fields(cls))


def _plain(value: Any) -> Any:
  kind = type(value)
  if value is None or kind is str or kind is int or kind is float or kind is bool:
    return value
  if kind is dict:
    return {str(key): _plain(item) for key, item in value.items()}
  if kind is tuple or kind is list:
    return [_plain(item) for item in value]
  if isinstance(value, Enum):
    return value.value
  if isinstance(value, (str, int, float, bool)):
    return value
  if isinstance(value, (tuple, list)):
    return [_plain(item) for item in value]
  if isinstance(value, Mapping):
    return {str(key): _plain(item) for key, item in value.items()}
  if is_dataclass(value) and not isinstance(value, type):
    return {name: _plain(getattr(value, name)) for name in _field_names(type(value))}
  return str(value)


class _FrozenNode:
  """Read-only dataclass view; constructed without invoking mutable setters."""

  def __setattr__(self, name, value):
    raise TypeError("execution graph snapshot is immutable; edit the original and freeze again")

  def __delattr__(self, name):
    raise TypeError("execution graph snapshot is immutable")


@cache
def _frozen_type(cls):
  return type(f"_Frozen{cls.__name__}", (_FrozenNode, cls), {"__module__": __name__})


@cache
def _frozen_decode_schema(cls):
  return _frozen_type(cls), {item.name: item for item in fields(cls)}


_EMPTY_FROZEN_MAPPING = MappingProxyType({})


def _freeze(value):
  kind = type(value)
  if value is None or kind in (str, int, float, bool):
    return value
  # Canonical uses are recursively immutable. Keep the interned node
  # through graph freezing, but still sanitize malformed adapter values.
  if (kind is TensorUse and type(value.tensor_id) is str and type(value.access) is AccessKind
      and (value.argument is None or type(value.argument) is str)
      and type(value.version_before) is int and type(value.version_after) is int):
    return value
  if kind is dict:
    if not value:
      return _EMPTY_FROZEN_MAPPING
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
  if kind in (tuple, list):
    return tuple(_freeze(item) for item in value)
  if isinstance(value, (_FrozenNode, Enum, str, int, float, bool)):
    return value
  if isinstance(value, (tuple, list)):
    return tuple(_freeze(item) for item in value)
  if isinstance(value, Mapping):
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
  if is_dataclass(value) and not isinstance(value, type):
    node = object.__new__(_frozen_type(type(value)))
    for name in _field_names(type(value)):
      object.__setattr__(node, name, _freeze(getattr(value, name)))
    return node
  # Unknown annotation objects have always serialized as strings. Retain
  # that value now, rather than keeping a mutable user object in the snapshot.
  return str(value)


@dataclass
class ExecutionGraph:
  """Complete framework-neutral trace produced by one model execution."""

  name: str
  events: list[Event]
  tensors: dict[str, TensorValue]
  storages: dict[str, StorageValue]
  loops: list[Loop] = field(default_factory=list)
  inputs: list[str] = field(default_factory=list)
  outputs: list[str] = field(default_factory=list)
  attributes: dict[str, Any] = field(default_factory=dict)
  format_version: int = GRAPH_FORMAT_VERSION

  def state_access_summary(self) -> "ExecutionGraph":
    """Project state-only planning without dropping aliases or loop geometry.

    Preserve event indexes/scopes, loop-carried storage, provenance and the
    final clock tick. Events with no retained tensor effects or references are
    omitted. The summary covers state placement and must be frozen
    independently of the full execution trace.
    """
    keep = {key for key,storage in self.storages.items() if storage.external or storage.persistent}
    keep.update(self.tensors[key].storage_id for loop in self.loops for sample in loop.samples
                for key in (*sample.input_tensors,*sample.output_tensors))
    keep.update(self.tensors[key].storage_id for loop in self.loops
                for field in ('scan_selects', 'scan_packed_selects')
                for key in loop.attributes.get(field, ()))
    keep.update(self.tensors[key].storage_id for loop in self.loops
                for column in loop.attributes.get("scan_rows", ()) for key in column)
    tensors = {key:value for key,value in self.tensors.items() if value.storage_id in keep}
    storages = {key:value for key,value in self.storages.items() if key in keep}
    anchors = {value.producer_event for value in tensors.values()}
    anchors.update(value.allocation_event for value in storages.values())
    for loop in self.loops:
      anchors.update((loop.begin_event, loop.end_event))
      for sample in loop.samples:
        anchors.update((sample.begin_event, sample.end_event))
    if self.events:
      # Tensor lifetimes are checked against the last retained event's index.
      anchors.add(self.events[-1].id)
    events = []
    for event in self.events:
      uses = [use for use in event.uses if use.tensor_id in tensors]
      outputs = [key for key in event.outputs if key in tensors]
      if not uses and not outputs and event.id not in anchors:
        continue
      attributes = {key: event.attributes[key] for key in ('writes_allocated_payload',)
                    if key in event.attributes}
      events.append(replace(event,uses=uses,outputs=outputs,attributes=attributes))
    return replace(self,events=events,tensors=tensors,storages=storages,
        inputs=[x for x in self.inputs if x in tensors],outputs=[x for x in self.outputs if x in tensors],
        attributes={**self.attributes,'state_access_summary':True})

  def freeze(self) -> "ExecutionGraph":
    """Return a detached, recursively immutable planning snapshot.

    Nested dataclasses reject assignment; mappings are read-only and sequences
    become tuples. The original remains mutable (including metadata binding).
    Re-freezing a snapshot returns itself. Serialization and content digests
    retain format-v1 canonical JSON, so existing plans remain compatible.
    """
    return _freeze(self)

  @property
  def frozen(self) -> bool:
    return isinstance(self, _FrozenNode)

  def content_digest(self) -> str:
    """Hash canonical graph JSON, memoizing only immutable snapshots."""
    if self.frozen and (cached := getattr(self, "_content_digest", None)) is not None:
      return cached
    result = hashlib.sha256(self.dumps(indent=None).encode("utf-8")).hexdigest()
    if self.frozen:
      object.__setattr__(self, "_content_digest", result)
    return result

  def validate(self) -> None:
    """Raise ``ValueError`` when IDs, ordering, aliasing, or lifetimes disagree."""
    if self.frozen and getattr(self, '_validated', False):
      return
    if self.format_version != GRAPH_FORMAT_VERSION:
      raise ValueError(f"unsupported execution graph format {self.format_version}")
    event_ids: set[str] = set()
    previous = -1
    for event in self.events:
      if event.id in event_ids:
        raise ValueError(f"duplicate event ID {event.id}")
      if event.index <= previous:
        raise ValueError("event indexes must be strictly increasing")
      previous = event.index
      event_ids.add(event.id)
      for use in event.uses:
        if use.tensor_id not in self.tensors:
          raise ValueError(f"event {event.id} uses unknown tensor {use.tensor_id}")
        if use.version_after < use.version_before:
          raise ValueError(f"event {event.id} moves a storage version backwards")
      for output in event.outputs:
        if output not in self.tensors:
          raise ValueError(f"event {event.id} produces unknown tensor {output}")

    graph_end = self.events[-1].index if self.events else 0
    large_memberships = {}
    for tensor_id, tensor in self.tensors.items():
      storage = self.storages.get(tensor.storage_id)
      if storage is None:
        raise ValueError(f"tensor {tensor_id} references unknown storage {tensor.storage_id}")
      members = storage.tensors
      if len(members) > 32:
        # One storage can back many views. Index those groups once so
        # validating membership does not scan them for every tensor.
        if (cached := large_memberships.get(tensor.storage_id)) is None:
          cached = large_memberships[tensor.storage_id] = set(members)
        members = cached
      if tensor_id not in members:
        raise ValueError(f"storage {storage.id} does not list tensor {tensor_id}")
      if tensor.alias_of is not None:
        base = self.tensors.get(tensor.alias_of)
        if base is None:
          raise ValueError(f"tensor {tensor_id} aliases unknown tensor {tensor.alias_of}")
        if base.storage_id != tensor.storage_id:
          raise ValueError(f"tensor {tensor_id} and alias base use different storages")
      if not 0 <= tensor.lifetime_start <= tensor.lifetime_end <= graph_end:
        raise ValueError(f"tensor {tensor_id} has an invalid lifetime")
      metadata = tensor.metadata
      offset, element_size = metadata.storage_offset, metadata.element_size
      if (not isinstance(storage.bytes, int) or not isinstance(element_size, int)
          or not isinstance(offset, int) or len(metadata.shape) != len(metadata.strides)):
        continue
      low = high = offset
      empty = False
      for extent, stride in zip(metadata.shape, metadata.strides):
        if not isinstance(extent, int) or not isinstance(stride, int) or extent < 0:
          # Symbolic layouts do not supply a concrete byte bound.
          break
        empty |= extent == 0
        distance = (extent - 1) * stride
        if distance < 0:
          low += distance
        else:
          high += distance
      else:
        if not empty and low < 0:
          raise ValueError(f"tensor {tensor_id} addresses before its storage")
        required_bytes = 0 if empty else (high + 1) * element_size
        if required_bytes > storage.bytes:
          raise ValueError(
            f"tensor {tensor_id} requires {required_bytes} bytes from storage {storage.id}, "
            f"which has only {storage.bytes}; shape={metadata.shape}, "
            f"strides={metadata.strides}, storage_offset={offset}, "
            f"element_size={element_size}, dtype={metadata.dtype}, "
            f"producer_event={tensor.producer_event}, alias_of={tensor.alias_of}"
          )

    for storage_id, storage in self.storages.items():
      if not storage.tensors:
        raise ValueError(f"storage {storage_id} has no tensor members")
      start, end = graph_end, 0
      for identity in storage.tensors:
        tensor = self.tensors[identity]
        if tensor.lifetime_start < start:
          start = tensor.lifetime_start
        if tensor.lifetime_end > end:
          end = tensor.lifetime_end
      if storage.lifetime_start != start or storage.lifetime_end != end:
        raise ValueError(f"storage {storage_id} lifetime is not the union of its aliases")

    for tensor_id in [*self.inputs, *self.outputs]:
      if tensor_id not in self.tensors:
        raise ValueError(f"graph boundary references unknown tensor {tensor_id}")
    for loop in self.loops:
      if loop.attributes.get("scan_body"):
        selects = loop.attributes.get("scan_selects", ())
        packed = loop.attributes.get('scan_packed_selects', ())
        rows = loop.attributes.get("scan_rows", ())
        if (type(loop.trip_count) is not int or loop.trip_count < 1 or len(loop.samples) != 1
            or type(loop.attributes.get("reverse")) is not bool
            or len(rows) != len(selects)):
          raise ValueError(f"loop {loop.id} has an invalid structured scan contract")
        if (any(len(column) != loop.trip_count for column in rows)
            or any(key not in self.tensors for key in (*selects, *packed))
            or any(key not in self.tensors for column in rows for key in column)):
          raise ValueError(f"loop {loop.id} has invalid scan row bindings")
      if loop.begin_event is not None and loop.begin_event not in event_ids:
        raise ValueError(f"loop {loop.id} has an unknown begin event")
      if loop.end_event is not None and loop.end_event not in event_ids:
        raise ValueError(f"loop {loop.id} has an unknown end event")
      if tuple(sample.iteration for sample in loop.samples) != tuple(loop.observed_iterations):
        raise ValueError(f"loop {loop.id} samples disagree with observed iterations")
      for sample in loop.samples:
        if sample.begin_event not in event_ids or sample.end_event not in event_ids:
          raise ValueError(f"loop {loop.id} sample has an unknown event range")
        for tensor_id in [*sample.input_tensors, *sample.output_tensors]:
          if tensor_id not in self.tensors:
            raise ValueError(f"loop {loop.id} sample references unknown tensor {tensor_id}")
    # Only recursively immutable snapshots can retain this proof. Mutable
    # graphs and every newly decoded cache entry are always checked afresh.
    if self.frozen:
      object.__setattr__(self, '_validated', True)

  def to_dict(self) -> dict[str, Any]:
    return _plain(self)

  @classmethod
  def from_dict(cls, values: dict[str, Any], *, frozen: bool = False) -> "ExecutionGraph":
    """Decode and validate, optionally constructing an immutable snapshot.

    Frozen decoding avoids materializing a second complete mutable graph.
    Validation proofs/digests are never accepted from serialized object fields.
    """
    def node(node_type, **items):
      if not frozen:
        return node_type(**items)
      result_type, definitions = _frozen_decode_schema(node_type)
      result = object.__new__(result_type)
      for name, value in items.items():
        if name not in definitions:
          raise ValueError(f'unknown {node_type.__name__} fields')
        object.__setattr__(result, name, _freeze(value))
      if len(items) != len(definitions):
        for name in definitions.keys() - items.keys():
          definition = definitions[name]
          if definition.default is not MISSING:
            value = definition.default
          elif definition.default_factory is not MISSING:
            value = definition.default_factory()
          else:
            raise ValueError(f'missing {node_type.__name__}.{name}')
          object.__setattr__(result, name, _freeze(value))
      return result
    def metadata(item):
      item = dict(item)
      item["shape"] = tuple(item.get("shape", ()))
      item["strides"] = tuple(item.get("strides", ()))
      return node(TensorMetadata,**item)

    tensors = {}
    for key, item in values.get("tensors", {}).items():
      item = dict(item)
      item["metadata"] = metadata(item["metadata"])
      item["kind"] = TensorKind(item.get("kind", TensorKind.unknown.value))
      tensors[key] = node(TensorValue,**item)
    storages = {
      key: node(StorageValue,**dict(item))
      for key, item in values.get("storages", {}).items()
    }
    events = []
    for raw in values.get("events", []):
      item = dict(raw)
      item["scope"] = tuple(item.get("scope", ()))
      item["uses"] = [
        node(TensorUse,
          **{
            **dict(use),
            "access": AccessKind(use["access"]),
          }
        )
        for use in item.get("uses", [])
      ]
      events.append(node(Event,**item))
    loops = []
    for raw in values.get("loops", []):
      item = dict(raw)
      item["scope"] = tuple(item.get("scope", ()))
      item["samples"] = [node(LoopSample,**dict(sample)) for sample in item.get("samples", [])]
      loops.append(node(Loop,**item))
    graph = node(cls,
      name=values["name"],
      events=events,
      tensors=tensors,
      storages=storages,
      loops=loops,
      inputs=list(values.get("inputs", [])),
      outputs=list(values.get("outputs", [])),
      attributes=dict(values.get("attributes", {})),
      format_version=int(values.get("format_version", GRAPH_FORMAT_VERSION)),
    )
    graph.validate()
    return graph

  def planning_packet(self) -> dict:
    """Canonical address-free IR bytes with a format-specific checksum."""
    document=self.dumps(indent=None)
    return dict(version=1,document=document,digest=hashlib.sha256(document.encode()).hexdigest())

  @classmethod
  def from_planning_packet(cls, packet: dict) -> "ExecutionGraph":
    if packet['version']!=1:raise ValueError('unsupported planning packet')
    document=packet['document']
    digest=hashlib.sha256(document.encode()).hexdigest()
    if digest!=packet['digest']:raise ValueError('planning packet checksum mismatch')
    graph=cls.from_dict(json.loads(document),frozen=True)
    # This digest is of the checked canonical document, not an untrusted flag.
    # Round-trip format is owned by planning_packet and its implementation key.
    object.__setattr__(graph,'_content_digest',digest)
    return graph

  def dumps(self, *, indent: int | None = 2) -> str:
    return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

  @classmethod
  def loads(cls, document: str) -> "ExecutionGraph":
    return cls.from_dict(json.loads(document))

  def write(self, path: str | Path, *, indent: int | None = 2) -> None:
    Path(path).write_text(self.dumps(indent=indent) + "\n", encoding="utf-8")

  @classmethod
  def read(cls, path: str | Path) -> "ExecutionGraph":
    return cls.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
  "AccessKind",
  "Dimension",
  "Event",
  "ExecutionGraph",
  "GRAPH_FORMAT_VERSION",
  "Loop",
  "LoopSample",
  "StorageValue",
  "TensorKind",
  "TensorMetadata",
  "TensorUse",
  "TensorValue",
]
