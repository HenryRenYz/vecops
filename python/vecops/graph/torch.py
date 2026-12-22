# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Optional Torch adapter for :mod:`vecops.graph`.

Imports are intentionally local to this module so the serialized graph and
all framework-neutral capture APIs remain usable without Torch installed.
"""

from __future__ import annotations

import contextlib
import math
import sys
import weakref
from typing import Any

from .capture import GraphCapture
from .ir import TensorKind, TensorMetadata


def _dimension(value: Any) -> int | str:
  try:
    return int(value)
  except (TypeError, ValueError, RuntimeError):
    return str(value)


def _logical_bytes(shape: tuple[int | str, ...], element_size: int | None) -> int | str | None:
  if element_size is None:
    return None
  if all(isinstance(item, int) for item in shape):
    return math.prod(shape) * element_size
  expression = "*".join(str(item) for item in shape) or "1"
  return f"({expression})*{element_size}"


def _storage_identity(tensor: Any) -> tuple[str, int] | None:
  try:
    storage = tensor.untyped_storage()
    identity = getattr(storage, "_cdata", None)
    if identity is None:
      identity = id(storage)
    return "torch-storage", int(identity)
  except (AttributeError, RuntimeError, NotImplementedError):
    return None


def _storage_bytes(tensor: Any) -> int | None:
  try:
    return int(tensor.untyped_storage().nbytes())
  except (AttributeError, RuntimeError, TypeError, NotImplementedError):
    return None


def tensor_metadata(tensor: Any) -> TensorMetadata:
  """Translate one real, Fake, or meta Tensor into framework-neutral metadata."""
  shape = tuple(_dimension(item) for item in tensor.shape)
  try:
    strides = tuple(_dimension(item) for item in tensor.stride())
  except (AttributeError, RuntimeError):
    strides = ()
  try:
    element_size = int(tensor.element_size())
  except (AttributeError, RuntimeError):
    element_size = None
  try:
    storage_offset = _dimension(tensor.storage_offset())
  except (AttributeError, RuntimeError):
    storage_offset = 0
  return TensorMetadata(
    shape=shape,
    strides=strides,
    dtype=str(tensor.dtype),
    device=str(tensor.device),
    layout=str(tensor.layout),
    element_size=element_size,
    storage_offset=storage_offset,
    logical_bytes=_logical_bytes(shape, element_size),
    requires_grad=bool(getattr(tensor, "requires_grad", False)),
  )


def tensor_binding_metadata(tensor: Any) -> list:
  """Return the tensor layout and backing capacity needed to rebind a recipe."""
  return [list(tensor.shape), list(tensor.stride()), str(tensor.dtype), str(tensor.device),
          tensor.storage_offset(), tensor.untyped_storage().nbytes(), tensor.requires_grad]


def metadata_mode():
  """Capture Torch tensor geometry with numeric fallback disabled."""
  from ._metadata import metadata_mode as mode
  return mode()


def is_tensor(value: Any) -> bool:
  import torch

  return isinstance(value, torch.Tensor)


def tensor_leaves(value: Any) -> list[Any]:
  """Flatten only Tensor leaves while accepting arbitrary model containers."""
  import torch
  from torch.utils._pytree import tree_iter

  if isinstance(value, torch.Tensor):
    return [value]
  if value is None or type(value) in (int, float, bool, str, torch.device, torch.dtype, torch.layout):
    return []
  return [item for item in tree_iter(value) if isinstance(item, torch.Tensor)]


def register_tensor(
  capture: GraphCapture,
  tensor: Any,
  *,
  name: str | None = None,
  kind: TensorKind | str = TensorKind.unknown,
  persistent: bool = False,
  read_only: bool = False,
  external: bool = False,
  annotations: dict[str, Any] | None = None,
) -> str:
  # Internal metadata registration is not a user storage observation. In
  # particular explicit planner factories register after torch.empty returns,
  # when an executable capture's TorchFunctionMode has become active again.
  # Keep dispatch semantics intact; suppress only Python function overrides.
  import torch
  if external and (pending := getattr(capture, '_pending_state', None)):
    with torch._C.DisableTorchFunction():
      group = pending.get(_storage_identity(tensor))
      if group is not None:
        keys, members = group
        for storage in keys:
          pending.pop(storage, None)
        for row in members:
          _register_state(capture, *row)
  if (existing := capture._object_entry(tensor)) is not None:
    return capture.tensor(tensor, capture.tensors[existing].metadata, name=name,
        kind=kind, persistent=persistent, read_only=read_only, external=external,
        annotations=annotations)
  with torch._C.DisableTorchFunction():
    metadata = tensor_metadata(tensor)
    storage_identity = _storage_identity(tensor)
    storage_bytes = _storage_bytes(tensor)
  return capture.tensor(
    tensor,
    metadata,
    storage_identity=storage_identity,
    storage_bytes=storage_bytes,
    name=name,
    kind=kind,
    persistent=persistent,
    read_only=read_only,
    external=external,
    annotations=annotations,
  )


def _source_location() -> dict[str, Any] | None:
  """Find the nearest caller without extracting/formatting the entire stack.

  Match the previous 48-frame bound and exclusions. Never retain live frame
  objects in the graph: only immutable filename/line/function provenance.
  """
  frame = sys._getframe(1)
  try:
    for _ in range(47):
      if frame is None:
        break
      filename = frame.f_code.co_filename
      normalized = filename.replace("\\", "/")
      if ("/site-packages/torch/" not in normalized
          and "/vecops/graph/" not in normalized
          and "/vecops/planner/" not in normalized
          and not normalized.endswith("/vecops/_precompile.py")):
        return {"file": filename, "line": frame.f_lineno, "function": frame.f_code.co_name}
      frame = frame.f_back
  finally:
    del frame
  return None


def _alias_set(alias_info: Any) -> set[str]:
  if alias_info is None:
    return set()
  result = set()
  for name in ("before_set", "after_set"):
    values = getattr(alias_info, name, ())
    try:
      result.update(str(item) for item in values)
    except TypeError:
      pass
  return result


class TorchDispatchRecorder:
  """A ``TorchDispatchMode`` facade recording every dispatched Torch op."""

  def __new__(cls, capture: GraphCapture):
    from torch.utils._python_dispatch import TorchDispatchMode
    # A dynamically created Mode class can outlive its instance through Python
    # type GC cycles. Its dispatch closure must not retain a whole graph/arena.
    capture = weakref.proxy(capture)
    from .metadata_regions import current_regions
    invocation = getattr(current_regions(), 'family', None)
    from ._effect_program import Effect
    table = invocation.family.effects if invocation is not None else {}
    counts = invocation.counts if invocation is not None else None

    class _Mode(TorchDispatchMode):
      def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        # A regional instruction view can install this recorder above an
        # existing router while sharing the same semantic capture. Lower
        # recorders must not duplicate that outer operation/decomposition.
        if getattr(capture, '_torch_recording_dispatch_depth', 0):
          return function(*args, **(kwargs or {}))
        capture._torch_recording_dispatch_depth = 1
        try:
          plan = table.get(function)
          if plan is None:
            return self._record(function, types, args, kwargs)
          return plan.bind(capture, args, kwargs or {}, counts)
        finally:
          capture._torch_recording_dispatch_depth = 0

      def _record(self, function, types, args=(), kwargs=None):
        plan = Effect(function)
        table[function] = plan
        if counts is not None:
          counts['schemas'] += 1
        return plan.bind(capture, args, kwargs or {}, counts)

    return _Mode()


def bind_state_proxy(capture, tensor, proxy):
  """Join converted views to the real storage before recording their uses."""
  key = _storage_identity(tensor)
  alias = _storage_identity(proxy)
  # A temporary lifted by Torch may lose its real storage as soon as
  # conversion returns. Retaining its proxy under that address would turn
  # allocator reuse into a false alias. Only owned state joins both worlds.
  if key not in getattr(capture, '_state_storage_keys', ()):
    return
  pending = getattr(capture, '_pending_state', None)
  if pending and key in pending:
    register_tensor(capture, tensor, external=True)
  identity = capture._object_entry(tensor)
  if identity is not None and capture.tensors[identity].persistent:
    if capture._object_entry(proxy) is None:
      capture.bind_object(proxy, identity, storage_identity=alias)
    if hasattr(capture, '_metadata_sources') and alias is not None:
      capture._metadata_sources[alias[1]] = tensor
  elif key in capture._storage_keys and alias is not None:
    capture._storage_keys[alias] = capture._storage_keys[key]
    capture.retain(proxy)


def _register_state(capture, name, tensor, kind, observed, alias):
  if observed is not None and (formal := capture._object_entry(observed)) is not None:
    if capture._object_entry(tensor) is None:
      capture.bind_object(tensor, formal, storage_identity=_storage_identity(tensor))
  identity = register_tensor(capture, tensor, name=name, kind=kind, persistent=True,
      read_only=kind == TensorKind.parameter, external=True, annotations={"module_state": kind.value})
  if observed is not None:
    bind_state_proxy(capture, tensor, observed)
  elif alias is not None:
    capture._storage_keys[alias] = capture.tensors[identity].storage_id


def register_module_state(
  capture: GraphCapture, module: Any, *, fake_mode: Any | None = None, lazy: bool = False
) -> None:
  """Account for real storage independently of on-demand metadata conversion."""
  from .state_contract import named_tensor_state
  capture._state_mode = fake_mode
  proxy = getattr(fake_mode, 'known_proxy', fake_mode.from_tensor) if fake_mode is not None else None
  proxy_storage = getattr(fake_mode, 'proxy_storage', None)
  if not hasattr(capture, '_state_storage_keys'):
    capture._state_storage_keys = set()
  if lazy:
    capture._pending_state = pending = {}
  kinds = {'parameter': TensorKind.parameter, 'buffer': TensorKind.buffer, 'attribute': TensorKind.external}
  for label, name, tensor in named_tensor_state(module):
    if label == 'attribute' and not hasattr(capture, '_metadata_sources'):
      continue
    observed = proxy(tensor) if proxy is not None else None
    key = _storage_identity(tensor)
    if key is not None and key not in capture._state_storage_keys:
      capture._state_storage_keys.add(key)
      capture.retain(tensor.untyped_storage())
    storage = proxy_storage(tensor, key) if proxy_storage is not None else None
    if storage is not None:
      capture.retain(storage)
      alias = 'torch-storage', int(storage._cdata)
    else:
      alias = _storage_identity(observed) if observed is not None else None
    row = name, tensor, kinds[label], observed, alias
    if alias is not None and alias in capture._storage_keys:
      capture._storage_keys[key] = capture._storage_keys[alias]
    if not lazy or key is None:
      _register_state(capture, *row)
      continue
    group = pending.setdefault(key, ({key}, []))
    keys, members = group
    members.append(row)
    if alias is not None:
      keys.add(alias)
      pending[alias] = group
  if lazy:
    # An input may itself be persistent module state, even for an
    # identity-only region whose body dispatches no operator.
    for key, (_, members) in tuple(pending.items()):
      if key in pending and key in capture._storage_keys:
        register_tensor(capture, members[0][1], external=True)


def register_inputs(capture: GraphCapture, values: Any, *, fake_mode: Any | None = None) -> list[Any]:
  observed = []
  for index, tensor in enumerate(tensor_leaves(values)):
    item = fake_mode.from_tensor(tensor) if fake_mode is not None else tensor
    tensor_id = register_tensor(
      capture,
      item,
      name=f"input.{index}",
      kind=TensorKind.input,
      external=True,
    )
    capture.mark_input(tensor_id)
    observed.append(item)
  return observed


def mark_graph_outputs(capture: GraphCapture, values: Any) -> None:
  leaves = tensor_leaves(values)
  if getattr(capture, '_pending_state', None):
    for tensor in leaves:
      if _storage_identity(tensor) in capture._pending_state:
        register_tensor(capture, tensor, external=True)
  capture.mark_outputs(leaves)


@contextlib.contextmanager
def record_torch(capture: GraphCapture):
  """Record dispatched Torch operations into an already active capture."""
  from .metadata_regions import current_regions
  invocation = getattr(current_regions(), 'family', None)
  previous = capture._effect_slots
  try:
    if invocation is not None:
      capture._effect_slots = invocation.slots
    with TorchDispatchRecorder(capture):
      yield
  finally:
    capture._effect_slots = previous


__all__ = [
  "TorchDispatchRecorder",
  "is_tensor",
  "mark_graph_outputs",
  "record_torch",
  "register_inputs",
  "register_module_state",
  "register_tensor",
  "tensor_leaves",
  "tensor_binding_metadata",
  "tensor_metadata",
]
