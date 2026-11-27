# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lower explicit loop and cache regions around native linear replays."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class _CacheState:
  value: Any
  populated: bool | None


@dataclass(slots=True)
class _CacheScope:
  depth: int
  slots: Any
  empty: Any
  sites: dict
  writes: list


class _LoopBuilder:
  def __init__(self, torch):
    self.torch = torch
    self.graph = torch._C.Graph()
    self.tensor = torch._C.TensorType.get()
    self.tensor_list = torch._C.ListType.ofTensors()
    self.optional = torch._C.OptionalType(self.tensor)
    self.boolean = torch._C.BoolType.get()
    self.integer = torch._C.IntType.get()
    self.slots = {}
    self.fragments = {}
    self.arguments = []
    self.blocks = []
    self.cache_scopes: list[_CacheScope] = []
    self.examples = {}
    self.fixed_tensors = {}

  def _node(self, kind, inputs, types):
    node = self.graph.insertNode(self.graph.create(kind, list(inputs), len(types)))
    for output, expected in zip(node.outputs(), types):
      output.setType(expected)
    return node

  def _inline_scan_body(self, body, operands):
    if self.cache_scopes or self.slots:
      raise ValueError("scripted scan bodies require a region without structured cache slots")
    if not all(isinstance(value, self.torch._C.Value) for value in operands):
      raise TypeError("a scripted scan body takes individual Tensor operands")
    code = body.graph.copy()
    self.torch._C._jit_pass_inline(code)
    pending = [code.block()]
    while pending:
      for node in pending.pop().nodes():
        kind = node.kind()
        if not (kind.startswith("aten::") or kind in {
            "prim::Constant", "prim::ListConstruct", "prim::ListUnpack",
            "prim::TupleConstruct", "prim::TupleUnpack", "prim::If", "prim::Loop",
        }):
          raise TypeError(f"unsupported scripted scan operation: {kind}")
        pending.extend(node.blocks())
    result, = self.graph.insertGraph(code, operands)
    return result

  def _fragment(self, replay):
    from ._replay import TorchReplay, _Ref

    if not isinstance(replay, TorchReplay) or not replay._tensor_only_inputs:
      raise TypeError("structured loop fragments require all-Tensor native replay inputs")
    if replay in self.fragments:
      return self.fragments[replay]
    if not all(isinstance(leaf, _Ref) for leaf in replay._output_leaves):
      raise TypeError("structured loop fragments require all-Tensor output leaves")
    # A fragment can reuse planned temporaries when every result is exactly
    # one of its invocation operands. The caller then owns the carried
    # storage (for example, two disjoint ping-pong buffers). Merely returning
    # a view, or an arena output of matching geometry, does not prove this.
    returns_operands = all(leaf in replay._input_refs for leaf in replay._output_leaves)
    if (replay.memory_program is not None or replay.planned_factory_count) and not returns_operands:
      raise ValueError("structured loop fragments require independently owned output storage")
    # Writes to fragment-local allocations cannot modify a dependency. A
    # write into input or captured state can alias keys from another fragment.
    execution = replay.graph
    writes = any(
        use.access.writes and (
            execution.storages[execution.tensors[use.tensor_id].storage_id].external
            or execution.storages[execution.tensors[use.tensor_id].storage_id].persistent)
        for event in execution.events for use in event.uses)
    executor = replay._executor
    native = self.graph.addInput("executor_" + str(len(self.fragments)))
    native.setType(self.torch._C._jit_try_infer_type(executor).type())
    self.arguments.append(executor)
    bound = []
    for tensor in replay._bound:
      bound.append(self.graph.addInput().setType(self.tensor))
      self.arguments.append(tensor)
    result = native, bound, writes
    self.fragments[replay] = result
    return result

  def call(self, replay, *inputs):
    """Emit one invocation of a native fragment on flattened Tensor values."""
    native, bound, writes = self._fragment(replay)
    if len(inputs) != len(replay._input_refs):
      raise ValueError("structured loop fragment input arity mismatch")
    arguments = self._node("prim::ListConstruct", (*inputs, *bound), (self.tensor_list,))
    result = self._node("prim::CallMethod", (native, arguments.output()), (self.tensor_list,))
    result.s_("name", "run")
    types = (self.tensor,) * len(replay._output_leaves)
    unpack = self._node("prim::ListUnpack", (result.output(),), types)
    leaves = tuple(unpack.outputs())
    # An output that is the same captured operand has the same exemplar
    # geometry, including its storage offset and extent.
    operand_examples = {
        ref: self.examples[value] for ref, value in zip(replay._input_refs, inputs, strict=True)
        if value in self.examples}
    self.examples.update(
        (value, operand_examples[ref]) for value, ref in zip(leaves, replay._output_leaves, strict=True)
        if ref in operand_examples)
    if writes:
      for scope in self.cache_scopes:
        scope.writes.append(unpack)
    if writes and self.slots:
      empty = _CacheState(self.graph.insertConstant(None), False)
      self.slots = dict.fromkeys(self.slots, empty)
    return leaves

  def cache(self, replay, *inputs):
    """Declare a scope-local slot with Tensor bindings fixed at declaration."""
    _, _, writes = self._fragment(replay)
    if writes or len(replay._output_leaves) != 1:
      raise ValueError("structured cache producers require one Tensor output and no writes")
    slot = object()
    self.slots[slot] = _CacheState(self.graph.insertConstant(None), False)
    return lambda: self._lookup(slot, lambda: self.call(replay, *inputs))

  def _lookup(self, slot, produce):
    if slot not in self.slots:
      raise ValueError("structured cache used outside its declaring region")
    state = self.slots[slot]

    def reuse():
      if state.value.type() == self.tensor:
        return (state.value,)
      return (self._node("prim::unchecked_cast", (state.value,), (self.tensor,)).output(),)

    if state.populated is False:
      # At a fresh declaration or after a dominating write, reaching the
      # producer implies a miss. Emit it directly.
      value, = produce()
    elif state.populated is True:
      value, = reuse()
    else:
      absent = self.graph.insertConstant(None)
      test = self._node("aten::__is__", (state.value, absent), (self.boolean,)).output()
      value, = self.when(test, produce, reuse)
    self.slots[slot] = _CacheState(value, True)
    return value

  def open_cache_scope(self):
    empty = self.graph.insertConstant(None)
    slots = self._node("prim::ListConstruct", (),
                       (self.torch._C.ListType(self.optional),)).output()
    scope = _CacheScope(len(self.blocks), slots, empty, {}, [])
    self.cache_scopes.append(scope)
    return scope

  def close_cache_scope(self, scope):
    self.cache_scopes.pop()
    # The site may be discovered after the write in staging order. Emit
    # invalidation at the write itself so skipped branches leave slots intact.
    for write in scope.writes:
      with self.graph.insert_point_guard(write):
        for index in range(scope.slots.node().inputsSize()):
          self._set_cache(scope, self.graph.insertConstant(index), scope.empty)

  def _set_cache(self, scope, index, value):
    self._node("aten::_set_item", (scope.slots, index, value), (scope.slots.type(),))

  def lower_cache(self, scope, site, function, args, kwargs, dependencies):
    from torch.utils._pytree import tree_unflatten
    from ._value_cache import _snapshot, _UnsupportedKey

    sites = scope.sites
    nested = self.blocks[scope.depth:]
    dynamic = []

    def dependency(value):
      if isinstance(value, self.torch._C.Value):
        if value.node().owningBlock() in nested:
          dynamic.append(value)
        return value.unique()
      if type(value) is tuple:
        return tuple(map(dependency, value))
      try:
        return _snapshot(value, None)
      except _UnsupportedKey:
        raise TypeError(f"unsupported structured cache dependency: {type(value).__name__}") from None

    key = tuple(map(dependency, dependencies))
    if site not in sites:
      replay, operands = self._capture_cache_producer(function, args, kwargs)
      for operand in operands:
        dependency(operand)
      _, _, writes = self._fragment(replay)
      if writes or not replay._output_leaves:
        raise ValueError("structured cache producers require Tensor outputs and no external writes")
      dynamic = tuple(dict.fromkeys(dynamic))
      index = scope.slots.node().inputsSize()
      for _ in range(len(replay._output_leaves) + len(dynamic)):
        scope.slots.node().addInput(scope.empty)
      sites[site] = index, key, replay, operands, dynamic
    index, original, replay, operands, dynamic = sites[site]
    if key != original:
      raise ValueError("structured cache site requires fixed dependencies within its scope")
    width = len(replay._output_leaves)
    indexes = [self.graph.insertConstant(i) for i in range(index, index + width + len(dynamic))]
    saved = [self._node("aten::__getitem__", (scope.slots, i), (self.optional,)).output()
             for i in indexes]
    missing = self._node("aten::__is__", (saved[0], scope.empty), (self.boolean,)).output()
    for key, current in zip(saved[width:], dynamic):
      changed = self._node("aten::__isnot__", (key, current), (self.boolean,)).output()
      missing = self._node("aten::__or__", (missing, changed), (self.boolean,)).output()

    def produce():
      tensors = self.call(replay, *operands)
      for i, tensor in zip(indexes, (*tensors, *dynamic)):
        self._set_cache(scope, i, tensor)
      return tensors

    def reuse():
      return tuple(self._node("prim::unchecked_cast", (value,), (self.tensor,)).output()
                   for value in saved[:width])

    return tree_unflatten(self.when(missing, produce, reuse), replay._output_spec)

  def _capture_cache_producer(self, function, args, kwargs):
    from types import CellType, FunctionType
    from torch.utils._pytree import tree_flatten, tree_unflatten
    from .capture import GraphCapture
    from ._metadata import bind_metadata, metadata_mode
    from ._value_cache import _lowering

    closure = tuple(cell.cell_contents for cell in function.__closure__ or ())
    flattened, spec = tree_flatten((args, kwargs, closure))
    operands = tuple(dict.fromkeys(value for value in flattened
                                  if isinstance(value, self.torch._C.Value)))
    positions = {value: index for index, value in enumerate(operands)}
    try:
      examples = tuple(self.examples[value] for value in operands)
    except KeyError as error:
      raise ValueError("structured cache needs metadata examples for its Tensor operands") from error

    def invoke(*tensors):
      values = [tensors[positions[value]] if isinstance(value, self.torch._C.Value) else value
                for value in flattened]
      positional, keywords, cells = tree_unflatten(values, spec)
      producer = FunctionType(function.__code__, function.__globals__, function.__name__,
                              function.__defaults__, tuple(map(CellType, cells)))
      producer.__kwdefaults__ = function.__kwdefaults__
      return producer(*positional, **keywords)

    capture = GraphCapture("structured-cache:" + function.__qualname__)
    token = _lowering.set(None)
    try:
      with metadata_mode() as mode:
        capture.capture_torch_metadata(invoke, *(mode.from_tensor(value) for value in examples))
    finally:
      _lowering.reset(token)
    bind_metadata(capture, examples)
    return capture.compile_torch(), operands

  def equal(self, iteration, value: int):
    """Emit an integer comparison on a loop induction variable."""
    return self._node("aten::eq", (iteration, self.graph.insertConstant(value)),
                      (self.boolean,)).output()

  def when(self, predicate, if_true, if_false):
    """Emit two alternative regions returning equal-length Tensor tuples."""
    node = self._node("prim::If", (predicate,), ())
    initial = self.slots.copy()
    branches = []
    for emit in (if_true, if_false):
      block = node.addBlock()
      self.slots = initial.copy()
      self.blocks.append(block)
      try:
        with self.graph.insert_point_guard(block.returnNode()):
          result = tuple(emit())
      finally:
        self.blocks.pop()
      branches.append((block, result, self.slots))
    self.slots = initial
    (_, left, left_slots), (_, right, right_slots) = branches
    if len(left) != len(right):
      raise ValueError("structured conditional result arity mismatch")
    for block, outputs, _ in branches:
      for value in outputs:
        block.registerOutput(value)
    outputs = tuple(node.addOutput().setType(self.tensor) for _ in left)
    for slot in initial:
      a, b = left_slots[slot], right_slots[slot]
      if a.value == b.value:
        initial[slot] = a
        continue
      for (block, _, _), state in zip(branches, (a, b)):
        block.registerOutput(state.value)
      fact = a.populated if a.populated == b.populated else None
      initial[slot] = _CacheState(node.addOutput().setType(self.optional), fact)
    return outputs

  def repeat(self, count: int, carry, body):
    """Emit a counted loop. Stage body once with an integer index and Tensor carry."""
    if type(count) is not int or count < 0:
      raise ValueError("structured loop count must be a nonnegative integer")
    carry = tuple(carry)
    if count == 0:
      return carry
    trip = self.graph.insertConstant(count)
    enter = self.graph.insertConstant(True)
    initial = self.slots.copy()
    node = self._node("prim::Loop", (trip, enter, *carry,
                                    *(state.value for state in initial.values())), ())
    block = node.addBlock()
    iteration = block.addInputToBlock().setType(self.integer)
    formals = tuple(block.addInputToBlock().setType(self.tensor) for _ in carry)
    for formal, value in zip(formals, carry):
      if value in self.examples:
        self.examples[formal] = self.examples[value]
    incoming = {slot: block.addInputToBlock().setType(self.optional) for slot in initial}
    self.slots = {slot: _CacheState(value, None) for slot, value in incoming.items()}
    self.blocks.append(block)
    try:
      with self.graph.insert_point_guard(block.returnNode()):
        next_values = tuple(body(iteration, formals))
    finally:
      self.blocks.pop()
    if len(next_values) != len(carry):
      raise ValueError("structured loop carry arity mismatch")
    block.registerOutput(enter)
    for result in next_values:
      block.registerOutput(result)
    outputs = tuple(node.addOutput().setType(self.tensor) for _ in carry)
    for output, value in zip(outputs, next_values):
      if value in self.examples:
        self.examples[output] = self.examples[value]
    for slot, value in incoming.items():
      state = self.slots[slot]
      block.registerOutput(state.value)
      result = node.addOutput().setType(self.optional)
      if state.value != value:
        initial[slot] = _CacheState(result, state.populated)
    self.slots = initial
    return outputs

  def scan(self, body, init, xs, *, length, dim, reverse, indexed):
    from torch.utils._pytree import tree_flatten, tree_unflatten
    from ._scan import ScanRows, _length

    carried, carry_spec = tree_flatten(init)
    row = None
    if isinstance(xs, ScanRows):
      length = _length(length, len(xs.rows))
      if not length:
        return init
      flat_rows = []
      rows = [tree_flatten(value) for value in xs.rows[:length]]
      representative, spec = rows[0]
      scripted = isinstance(body, self.torch.jit.ScriptFunction)
      fixed = all(isinstance(value, self.torch.Tensor) for leaves, _ in rows for value in leaves)
      from ._replay import _check_tensor

      def geometry(values):
        # Scripted ATen bodies consume the selected Tensor directly. Only
        # staged native fragments use the representative's storage geometry.
        return tuple((t.shape, t.stride(), t.dtype, t.device, t.layout,
                      None if scripted else (t.storage_offset(), t.untyped_storage().nbytes()))
                     for t in values)

      def example(value):
        if isinstance(value, self.torch.Tensor):
          _check_tensor(value)
          return value
        if value not in self.examples:
          raise ValueError("structured scan needs metadata examples for Tensor rows")
        return self.examples[value]

      def operand(value):
        if not isinstance(value, self.torch.Tensor):
          return value
        identity = id(value)
        if identity not in self.fixed_tensors:
          self.fixed_tensors[identity] = self.graph.addInput().setType(self.tensor)
          self.arguments.append(value)
        return self.fixed_tensors[identity]

      examples = [example(value) for value in representative]
      wanted = geometry(examples)
      for leaves, current in rows:
        if current != spec:
          raise ValueError("structured scan rows require a common Tensor pytree")
        row_examples = [example(leaf) for leaf in leaves]
        if geometry(row_examples) != wanted:
          raise ValueError("structured scan rows require a common Tensor geometry")
        flat_rows.append(leaves if fixed else
                         self._node("prim::ListConstruct",
                                    tuple(map(operand, leaves)), (self.tensor_list,)).output())
      table_type = self.torch._C.ListType(self.tensor_list)
      if fixed:
        table = self.graph.addInput().setType(table_type)
        self.arguments.append(flat_rows)
      else:
        table = self._node("prim::ListConstruct", flat_rows, (table_type,)).output()

      def row(index):
        picked = self._node("aten::__getitem__", (table, index), (self.tensor_list,)).output()
        unpack = self._node("prim::ListUnpack", (picked,), (self.tensor,) * len(representative))
        values = tuple(unpack.outputs())
        self.examples.update(zip(values, examples, strict=True))
        return tree_unflatten(values, spec)
    elif xs is not None:
      leaves, spec = tree_flatten(xs)
      if not leaves:
        raise ValueError("scan tensor inputs need at least one leaf")
      available = self.examples[leaves[0]].size(dim)
      if any(self.examples[leaf].size(dim) != available for leaf in leaves[1:]):
        raise ValueError("scan inputs must have the same axis length")
      length = _length(length, available)
      if (length > 1 and not isinstance(body, self.torch.jit.ScriptFunction)
          and any(self.examples[leaf].stride(dim) for leaf in leaves)):
        raise ValueError("stacked scan rows with varying storage offsets require a scripted body")
      axis = self.graph.insertConstant(dim)

      def row(index):
        values = []
        for leaf in leaves:
          value = self._node("aten::select", (leaf, axis, index), (self.tensor,)).output()
          self.examples[value] = self.examples[leaf].select(dim, 0)
          values.append(value)
        return tree_unflatten(values, spec)
    else:
      length = _length(length, None)

    last = self.graph.insertConstant(length - 1) if reverse else None

    def step(index, previous):
      if last is not None:
        index = self._node("aten::sub", (last, index), (self.integer,)).output()
      carry = tree_unflatten(previous, carry_spec)
      operands = (carry,) if row is None else (carry, row(index))
      if indexed:
        operands = (index, *operands)
      if isinstance(body, self.torch.jit.ScriptFunction):
        result = self._inline_scan_body(body, operands)
      else:
        result = body(*operands)
      leaves, spec = tree_flatten(result)
      if spec != carry_spec:
        raise ValueError("structured scan carry pytree changed")
      return leaves

    return tree_unflatten(self.repeat(length, carried, step), carry_spec)


class StructuredLoopReplay:
  """A native loop program with invocation-local Tensor cache slots."""

  def __init__(self, function, count, arguments, owners, ir):
    self._function = function
    self._count = count
    self._arguments = tuple(arguments)
    self._owners = tuple(owners)
    self._lock = threading.Lock()
    self.ir = ir

  def __call__(self, *inputs):
    import torch
    from ._replay import _check_context, _check_tensor

    _check_context()
    if len(inputs) != self._count:
      raise ValueError("structured loop input arity mismatch")
    for value in inputs:
      _check_tensor(value)
    if not self._lock.acquire(blocking=False):
      raise RuntimeError("structured loop is already running")
    try:
      with torch.inference_mode():
        return self._function(*inputs, *self._arguments)
    finally:
      self._lock.release()


def compile_structured_loop(build, *, inputs):
  """Stage a callable once into a native loop program of TorchReplay fragments.

  ``build(builder, *tensor_inputs)`` returns a tuple of Tensor values. Producers
  are pure and their bound state is fixed until the next invocation. Tensor
  aliases written by fragments conservatively invalidate active cache slots.
  Pass Tensor examples as ``inputs`` to stage decorated producers without
  executing their kernels during compilation.
  Each fragment retains its native input layout and alias checks.
  """
  import torch
  from ._value_cache import _lowering

  if _lowering.get() is not None:
    raise RuntimeError("structured loop compilation cannot be nested")
  if type(inputs) is int:
    if inputs < 0:
      raise ValueError("structured loop input count must be nonnegative")
    count, examples = inputs, ()
  elif isinstance(inputs, (tuple, list)) and all(isinstance(x, torch.Tensor) for x in inputs):
    count, examples = len(inputs), inputs
  else:
    raise TypeError("structured loop inputs require a count or Tensor examples")
  builder = _LoopBuilder(torch)
  values = [builder.graph.addInput(f"input_{i}").setType(builder.tensor) for i in range(count)]
  builder.examples.update(zip(values, examples))
  token = _lowering.set(builder)
  try:
    result = tuple(build(builder, *values))
  finally:
    _lowering.reset(token)
  packed = builder._node("prim::TupleConstruct", result, (torch._C.TupleType(
      [builder.tensor] * len(result)),))
  builder.graph.registerOutput(packed.output())
  builder.graph.lint()
  ir = str(builder.graph)
  function = torch._C._create_function_from_graph("vecops_structured_loop", builder.graph)
  return StructuredLoopReplay(function, count, builder.arguments, builder.fragments, ir)
