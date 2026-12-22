# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Carry-only scans and scans over tensor slices or existing state rows."""
from dataclasses import dataclass

from .._shape_trace import ConcreteTarget, specialize, tracing
from .capture import current_capture
from ._value_cache import _lowering


@dataclass(frozen=True, slots=True)
class ScanRows:
  """Per-step pytrees, optionally paired with slices of a tensor pytree."""
  rows: tuple
  packed: object = None


def _length(length, available):
  if length is None:
    if available is None:
      raise ValueError("scan requires length when xs is absent")
    return available
  if type(length) is not int or length < 0:
    raise ValueError("scan length must be a nonnegative integer")
  if available is not None and length > available:
    raise ValueError("scan length exceeds the input axis")
  return length


def _capture_rows(capture, rows):
  import torch
  from torch.utils._pytree import tree_flatten
  from .ir import AccessKind, TensorKind, TensorUse
  from .torch import register_tensor

  tape = capture._torch_replay_tape
  prototype, spec = tree_flatten(rows[0])
  columns = [[] for _ in prototype]
  layouts = []
  for index, row in enumerate(rows):
    leaves, row_spec = tree_flatten(row)
    if (row_spec != spec or not all(isinstance(tensor, torch.Tensor) for tensor in leaves)):
      raise ValueError(f"structured scan row {index} changed its Tensor pytree")
    for field, tensor in enumerate(leaves):
      ident = capture._object_entry(tensor)
      if ident is None:
        ident = register_tensor(capture, tensor, kind=TensorKind.external, external=True)
      # The table was populated from this invocation after state placement.
      # Geometry mutations are not legal inside an executable capture.
      meta = capture.tensors[ident].metadata
      layout = meta.shape, meta.strides, meta.dtype, meta.device
      if not index:
        layouts.append(layout)
      elif layout != layouts[field]:
        raise ValueError(f"structured scan row {index} changed its Tensor geometry")
      columns[field].append(tape.reference(tensor, ident).id)
  uses = tuple(dict.fromkeys(ident for column in columns for ident in column))
  capture._append_event("loop_bind", "scan rows",
                        uses=[TensorUse(ident, AccessKind.alias, "row") for ident in uses])
  return columns


def _capture_body(body, operands):
  return body(*operands)


def _loop(capture, body, init, length, row, reverse, rows, packed, invocation, key):
  import torch
  from torch.utils._pytree import tree_flatten

  if not length:
    return init
  inputs, spec = tree_flatten(init)
  name = getattr(body, "__qualname__", "scan")
  if not inputs or not all(isinstance(value, torch.Tensor) for value in inputs):
    raise TypeError(f"{name}: structured scan requires Tensor carry leaves")
  tape = capture._torch_replay_tape
  index = length - 1 if reverse else 0
  columns = _capture_rows(capture, rows[:length]) if rows is not None else []
  loop = capture.declare_loop(name, length,
                              attributes={"scan_body": True, "reverse": reverse, "scan_rows": columns})
  entering_storages = set(capture.storages)
  row_writes = ()

  def apply(*operands):
    if invocation is None:
      return _capture_body(body, operands)
    from inspect import unwrap
    import types
    source = unwrap(body)
    if not isinstance(source, types.FunctionType):
      return _capture_body(body, operands)
    # A scan body can read operands outside its carry or row. They are
    # invocation inputs, never constants from the first shape.
    closed = tuple(cell.cell_contents for cell in source.__closure__ or ())
    return invocation.run(key, (operands, closed, source.__code__), lambda: _capture_body(body, operands))

  try:
    with loop.iteration(index, role="body", inputs=init) as state:
      begin = len(capture.events)
      if row is None:
        result = apply(init)
      else:
        first_select = len(tape.instructions)
        selected = row(index)
        if rows is not None:
          def formal(value):
            # A formal is a separate value even when its first row happens
            # to be the same Tensor as a read-only invariant.
            meta = capture.tensors[capture.tensor_id(value)].metadata
            return value.as_strided(meta.shape, meta.strides)
          from torch.utils._pytree import tree_map
          selected = tree_map(formal, selected)
        selectors = tape.instructions[first_select:]
        selector = "aten::select" if rows is None else "aten::as_strided"
        if not all(op.function._schema.name == selector for op in selectors):
          raise ValueError(f"{name}: invalid structured scan row selection")
        field = 'scan_packed_selects' if rows is None else 'scan_selects'
        loop.loop.attributes[field] = [op.result.id for op in selectors]
        if packed is not None:
          first_select = len(tape.instructions)
          selected = (selected, packed(index))
          selectors = tape.instructions[first_select:]
          if not all(op.function._schema.name == "aten::select" for op in selectors):
            raise ValueError(f"{name}: invalid structured scan tensor selection")
          loop.loop.attributes['scan_packed_selects'] = [op.result.id for op in selectors]
        begin = len(capture.events)
        result = apply(init, selected)
      outputs, output_spec = tree_flatten(result)
      if output_spec != spec or not all(isinstance(value, torch.Tensor) for value in outputs):
        raise ValueError(f"{name}: scan changed its carry pytree")
      ids = tuple(capture.tensor_id(value) for value in inputs + outputs)
      geometry = [capture.tensors[identity].metadata for identity in ids]
      for previous, current in zip(geometry[:len(inputs)], geometry[len(inputs):], strict=True):
        if (previous.shape, previous.strides, previous.dtype, previous.device, previous.layout,
            previous.storage_offset) != (current.shape, current.strides, current.dtype,
                                         current.device, current.layout, current.storage_offset):
          raise ValueError(f"{name}: scan changed its carry geometry")
      def partition(keys):
        roots = {}
        return tuple(roots.setdefault(key, position) for position, key in enumerate(keys))
      storages = tuple(capture.tensors[ident].storage_id for ident in ids)
      if any(partition(items[:len(inputs)]) != partition(items[len(inputs):])
             for items in (ids, storages)):
        raise ValueError(f"{name}: scan changed its carry aliases")
      row_writes = _row_writes(capture, capture.events[begin:], entering_storages,
                              columns, loop.loop.attributes.get('scan_selects', ()), index, name)
      if row is not None:
        selected_leaves, _ = tree_flatten(selected)
        row_storages = {capture.tensors[capture.tensor_id(value)].storage_id for value in selected_leaves}
        if row_storages.intersection(capture.tensors[ident].storage_id for ident in ids[len(inputs):]):
          raise ValueError(f"{name}: scan carry aliases an iteration input")
      state["outputs"] = result
    if row_writes:
      capture.record_scan_row_writes(name, row_writes)
    return result
  finally:
    loop.close()


def _row_writes(capture, events, entering_storages, columns, selects, index, name):
  """Resolve writes through formals and certify independent row storage."""
  from collections import Counter
  from .ir import AccessKind

  tensors = capture.tensors
  writes = {(event.id, use.tensor_id) for event in events for use in event.uses
            if use.access.writes and tensors[use.tensor_id].storage_id in entering_storages}
  if not writes:
    return ()
  formals = {ident: column for column, ident in enumerate(selects)} if columns else {}
  # Semantic aliases name storage roots. Follow each view's immediate input
  # instead, so a slice of a row formal remains distinct from a captured alias.
  for event in events:
    for ident in event.outputs:
      result = tensors[ident]
      if ident in formals or result.producer_event != event.id or result.alias_of is None:
        continue
      sources = {formals.get(use.tensor_id) for use in event.uses
                 if use.argument != 'return' and use.access == AccessKind.alias
                 and tensors[use.tensor_id].storage_id == result.storage_id}
      if len(sources) == 1 and None not in sources:
        formals[ident], = sources
  if any(ident not in formals for _, ident in writes):
    raise ValueError(f"{name}: structured scan writes to storage owned by its caller")
  write_operations = {(event, formals[ident]) for event, ident in writes}
  written = Counter(column for _, column in write_operations)

  occurrences = Counter(tensors[ident].storage_id for column in columns for ident in column)
  writable = {tensors[ident].storage_id for column in written for ident in columns[column]}
  if any(tensors[use.tensor_id].storage_id in writable and use.tensor_id not in formals
         for event in events for use in event.uses):
    raise ValueError(f"{name}: writable scan rows require independent, writable storage")
  other_rows = []
  for column in sorted(written):
    for position, ident in enumerate(columns[column]):
      storage_id = tensors[ident].storage_id
      if (occurrences[storage_id] != 1
          or any(tensors[alias].read_only for alias in capture.storages[storage_id].tensors)):
        raise ValueError(f"{name}: writable scan rows require independent, writable storage")
      if position != index:
        other_rows.append((ident, written[column]))
  return tuple(other_rows)


def scan(body, init, xs=None, *, length=None, dim=0, reverse=False, indexed=False,
         sample_limit=None, invariants=(), region=None, replay=None):
  """Return the final carry with no accumulated output sequence.

  Body accepts `carry` or `(carry, x)`. With indexed=True, the index is
  prepended. Tensor pytrees are sliced with views along dim. ScanRows takes
  existing rows without stacking them. The explicit structured compiler
  stages the body once and binds concrete Tensor rows for the replay lifetime.
  Ordinary eager execution records observed iterations in an active semantic
  capture. sample_limit is a request-discovery hint.
  """
  from .._shape_trace import current_metadata_trace
  if (trace := current_metadata_trace.get()) is not None:
    return trace.call(scan, (body, init, xs), dict(length=length, dim=dim, reverse=reverse,
                      indexed=indexed, sample_limit=sample_limit, invariants=invariants, region=region))
  if tracing((init, xs, length, invariants)):
    # Proxies in a closure would survive trace teardown. Only explicit
    # carry/row/invariant operands can be relocated.
    import inspect
    if (not inspect.isfunction(body) or tracing(tuple(inspect.getclosurevars(body).nonlocals.values()))
        or region is not None or replay is not None or isinstance(xs, ScanRows)):
      raise ConcreteTarget('scan')

    def scan_call(start, rows, count, constants):
      return scan(body, start, rows, length=count, dim=dim, reverse=reverse,
                  indexed=indexed, sample_limit=sample_limit, invariants=constants)

    return specialize('scan', scan_call, init, xs, length, invariants)
  if invariants:
    from functools import wraps
    step = body
    @wraps(step)
    def body(*args):
      return step(*args, *invariants)
  builder = _lowering.get()
  if builder is not None:
    return builder.scan(body, init, xs, length=length, dim=dim,
                        reverse=reverse, indexed=indexed)

  import torch
  from torch.utils._pytree import tree_flatten, tree_unflatten

  if torch.compiler.is_compiling():
    raise RuntimeError("scan requires the VecOps structured graph compiler")

  def tensor_selection(bank, count):
    leaves, spec = tree_flatten(bank)
    if not leaves:
      raise ValueError("scan tensor inputs need at least one leaf")
    available = leaves[0].size(dim)
    if any(value.size(dim) != available for value in leaves[1:]):
      raise ValueError("scan inputs must have the same axis length")
    def select(index):
      return tree_unflatten([value.select(dim, index) for value in leaves], spec)
    return select, _length(count, available)

  row = packed = None
  if isinstance(xs, ScanRows):
    row = xs.rows.__getitem__
    length = _length(length, len(xs.rows))
    if xs.packed is not None:
      packed, length = tensor_selection(xs.packed, length)
  elif xs is not None:
    row, length = tensor_selection(xs, length)
  else:
    length = _length(length, None)

  if not length:
    return init
  if region is not None:
    from .prepared import current_session
    session = current_session()
    if session is not None:
      if replay is not None and not (session.preparing or session.metadata_preparing):
        return replay()
      limit = session.preparation_iterations(region, length)
      if limit < length:
        sample_limit = limit if sample_limit is None else min(sample_limit, limit)
  capture = current_capture()
  if capture is not None and getattr(capture, '_torch_replay_tape', None) is not None:
    if not capture.recording_executable_metadata:
      raise ValueError("executable scan requires metadata capture of its body")
    if indexed:
      raise ValueError("executable scan indices must be supplied as a Tensor input axis")
    from .metadata_regions import current_regions
    invocation = getattr(current_regions(), 'family', None)
    rows = xs.rows if isinstance(xs, ScanRows) else None
    key = None
    if invocation is not None:
      invocation.scan_index += 1
      key = f'scan:{invocation.scan_index}:{body.__qualname__}'
    return _loop(capture, body, init, length, row, reverse, rows, packed, invocation, key)
  observed = length if sample_limit is None else min(length, _length(sample_limit, None))
  indexes = range(length - 1, length - observed - 1, -1) if reverse else range(observed)

  def apply(index, carry):
    operands = ((carry,) if row is None else (carry, row(index)) if packed is None
                else (carry, (row(index), packed(index))))
    return body(index, *operands) if indexed else body(*operands)

  carry = init
  if capture is None:
    for index in indexes:
      carry = apply(index, carry)
    return carry
  loop = capture.declare_loop(getattr(body, "__qualname__", "scan"), length, attributes={
      "adapter": "vecops.graph.scan", "reverse": reverse, "with_inputs": xs is not None,
  })
  try:
    for position, index in enumerate(indexes):
      role = "prologue" if position == 0 else "steady_sample"
      with loop.iteration(index, role=role, inputs=carry) as state:
        carry = apply(index, carry)
        state["outputs"] = carry
  finally:
    loop.close()
  return carry
