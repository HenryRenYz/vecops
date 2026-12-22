# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Symbolic CPU graphs with guarded dispatcher calls and physical capacity plans."""
from dataclasses import dataclass
from functools import cached_property
import inspect
import math
import operator

import torch
from torch.utils._pytree import tree_unflatten

from .._shape_trace import ConcreteTarget, current_shape_trace
from .compiled import Dim
from ._shape_facts import ShapeFacts, ShapeTracer, symbol_key
from .state_contract import StateAliasObservation, tensor_contract


def _dense_strides(shape, order):
  strides = [0] * len(shape)
  stride = 1
  for axis in reversed(order):
    strides[axis] = stride
    stride *= max(1, shape[axis])
  if stride >= 2**63:
    raise ValueError('dense layout exceeds int64')
  return tuple(strides)


def _layout(tensor):
  strides, shape = tensor.stride(), tensor.shape
  order = tuple(sorted(range(len(shape)), key=lambda d: (-strides[d], shape[d] <= 1)))
  return order if strides == _dense_strides(shape, order) else None


def _example(tensor, shape):
  if tuple(shape) == tuple(tensor.shape):
    return tensor
  strides = _dense_strides(shape, _layout(tensor))
  return tensor.new_empty_strided(shape, strides, requires_grad=tensor.requires_grad)


@dataclass(frozen=True)
class Specialization:
  """A branch with at least one concrete ABI. Never authorize another shape."""
  guards: object
  reasons: tuple
  extents: tuple


@dataclass(frozen=True)
class _Specialized:
  module: torch.fx.GraphModule | None
  reasons: tuple
  exact: tuple | None = None

  def lower(self, profile, function, args, kwargs, owner):
    from .compiled import _static

    def instantiate(*positional, **keywords):
      bound = profile.signature.bind(*positional, **keywords)
      bound.apply_defaults()
      return self.module(*torch.utils._pytree.tree_leaves(bound.arguments))

    return _static(instantiate if self.module is not None else function, args, kwargs, owner)


class ShapeProfile:
  def __init__(self, function, shapes):
    target = function.forward if isinstance(function, torch.nn.Module) else function
    self.signature = inspect.signature(target)
    from ._domain import ShapeDomain
    self.domain = shapes if isinstance(shapes, ShapeDomain) else ShapeDomain(shapes)
    self.templates = []
    self.exports = 0
    for name, *_ in self.domain.paths:
      if name not in self.signature.parameters:
        raise ValueError(f'unknown dynamic argument {name}')

  def _flatten(self, args, kwargs):
    from torch.utils._pytree import tree_flatten_with_path
    bound = self.signature.bind(*args, **kwargs)
    bound.apply_defaults()
    if bound.kwargs or len(bound.args) != len(bound.arguments):
      raise TypeError('dynamic graphs require positional Tensor parameters')
    leaves, spec = tree_flatten_with_path(bound.arguments)
    if not all(type(t) in (torch.Tensor, torch.nn.Parameter) for _, t in leaves):
      raise TypeError('dynamic graphs require positional Tensor parameters')
    items, axes = [], {}
    for path, t in leaves:
      key = tuple(p.key if hasattr(p, 'key') else p.idx if hasattr(p, 'idx') else p.name for p in path)
      name = f'arg_{len(items)}'
      items.append((name, t))
      if key in self.domain.paths:
        axes[name] = self.domain.paths[key]
    if len(axes) != len(self.domain.paths):
      raise ValueError('dynamic tensor path does not identify a tensor leaf')
    return tuple(items), axes, spec

  def inputs(self, args, kwargs):
    return self._flatten(args, kwargs)[0]

  @staticmethod
  def _key(items, axes, tree):
    return tree, tuple((name, type(t), t.dtype, t.requires_grad,
                 (_layout(t), tuple(None if axis in axes[name] else n for axis, n in enumerate(t.shape)))
                 if axes.get(name) else tensor_contract(t)) for name, t in items)

  def _match(self, key, sizes):
    for i, (previous, guards, template) in enumerate(self.templates):
      if previous != key:
        continue
      if (isinstance(template, _Specialized) and template.exact is not None
          and tuple(sizes.items()) != template.exact):
        continue
      if guards is None:
        return i
      program, expected = guards
      try:
        actual = tuple(map(bool, program(sizes).values()))
      except (ValueError, OverflowError):
        # A later predicate can be undefined outside an earlier branch.
        continue
      if actual == expected:
        return i
    return None

  def contract(self, args, kwargs, state):
    from ._replay import _check_context, _check_tensor
    _check_context()
    items, axes_by_name, tree = self._flatten(args, kwargs)
    sizes = {}
    layouts = []
    for name, t in items:
      _check_tensor(t)
      axes = axes_by_name.get(name)
      if not axes:
        layouts.append(tensor_contract(t))
        continue
      order = _layout(t)
      if (order is None or t.storage_offset() or t.untyped_storage().nbytes() != t.nbytes
          or t.is_neg() or t.is_conj()):
        raise ValueError(f'{name} must own a compact dense layout')
      shape = list(t.shape)
      self.domain.bind_tensor(name, shape, axes, sizes)
      for d, dim in axes.items():
        shape[d] = dim.specialize(shape[d])
      layouts.append((type(t), tuple(shape), order, t.dtype, t.requires_grad))
    self.domain.validate(sizes)
    tensors = tuple(t for _, t in items)
    aliases = StateAliasObservation(state).contract(tensors)
    if any(any(name.startswith('input:') for name, *_ in group) for group in aliases['overlaps']):
      raise ValueError('dynamic graph arguments must not overlap other inputs or state')
    path = None
    if self.templates:
      i = self._match(self._key(items, axes_by_name, tree), sizes)
      if i is not None:
        _, path, template = self.templates[i]
        if isinstance(template, _Specialized):
          path = Specialization(path, template.reasons, tuple(sizes.items()))
    return tree, tuple(layouts), aliases, path

  def lower(self, function, args, kwargs, capacity, owner):
    items, axes_by_name, tree = self._flatten(args, kwargs)
    # A physical bucket never specializes the semantic export. This cache
    # belongs to one worker generation and never owns example input tensors.
    key = self._key(items, axes_by_name, tree)
    sizes = {d.name: t.shape[axis] for name,t in items for axis,d in axes_by_name.get(name, {}).items()}
    i = self._match(key, sizes)
    if i is None:
      try:
        template, guards = self._export(function, items, axes_by_name, tree)
        self.exports += 1
      except ConcreteTarget as target:
        # An opaque call may have interrupted tracing before all branches
        # were observed. It cannot change the domain of other exports.
        template = _Specialized(None, (str(target),), tuple(sizes.items()))
        guards = None
    else:
      _, guards, template = self.templates.pop(i)
    self.templates.insert(0, (key, guards, template))
    del self.templates[capacity:]
    if isinstance(template, _Specialized):
      return template.lower(self, function, args, kwargs, owner)
    module, spec, records, edges = template
    axes = []
    for index, axis, _, _, factor, source, shared in records:
      name, tensor = items[index]
      dim = axes_by_name[name][axis].specialize(tensor.shape[axis])
      axes.append([index, axis, dim.min, dim.max, factor, source, shared])
    return _DynamicPlan(self, module, spec, axes, [t for _, t in items], edges)

  def _export(self, function, items, axes_by_name, tree):
    sizes, dimensions, records, specs, examples = {}, {}, [], [], []
    for index, (name, tensor) in enumerate(items):
      shape = list(tensor.shape)
      spec = {}
      for axis, dim in axes_by_name.get(name, {}).items():
        if dim.first == dim.last:
          continue
        # Export the quotient, preserving divisibility for view/reshape proofs.
        # Use a wider proof domain when all valid quotients are zero or one.
        # Only the original inclusive interval is admitted by the executor.
        factor = dim.alignment
        if dim not in dimensions:
          upper = None if dim.max == 2**63 - 1 else max(3, dim.last // factor)
          base = torch.export.Dim(f'axis_{len(dimensions)}', min=dim.first // factor, max=upper)
          dimensions[dim] = base * factor if factor > 1 else base
        spec[axis] = dimensions[dim]
        records.append([index, axis, dim.min, dim.max, factor, *sizes.setdefault(dim, (index, axis))])
        shape[axis] = max(2 * factor, shape[axis])
      specs.append(spec or None)
      examples.append(_example(tensor, shape))

    # The exporter assumes sizes other than 0 and 1 when simplifying Python
    # branches. Require a shape-independent Python graph first, so those sizes
    # cannot silently enter an arm traced only for larger tensors.
    try:
      tracer = ShapeTracer(items, axes_by_name, tree)
      if inspect.ismethod(function) and isinstance(function.__self__, torch.nn.Module):
        tracer.traced_func_name = function.__name__
        root = function.__self__

      else:
        root = function
      from .._schema_bridge import dynamic_dispatch_ready
      token = current_shape_trace.set(tracer)
      try:
        graph = tracer.trace(root)
      finally:
        current_shape_trace.reset(token)
      for node in graph.nodes:
        schema = getattr(node.target, '_schema', None)
        if schema is not None and schema.name.startswith('vecops') and not dynamic_dispatch_ready(schema):
          tracer.specializations.setdefault(schema.name, None)
      traced = torch.fx.GraphModule(tracer.root, graph)
    except torch.fx.proxy.TraceError as error:
      raise ValueError(f'dynamic control flow requires an explicit variant: {error}') from error

    if tracer.specializations:
      if tracer.groups:
        raise ConcreteTarget('collective protocol')
      return _Specialized(traced, tuple(tracer.specializations)), tracer.guards()

    class Module(torch.nn.Module):
      def __init__(self):
        super().__init__()
        self.body = traced

      def forward(self, values):
        return self.body(*values)

    body = Module()
    exported = torch.export.export(body, (tuple(examples),), dynamic_shapes=(tuple(specs),), strict=False)
    module = exported.module()
    module._vecops_groups = {}
    if tracer.groups:
      from ..distributed._symbolic import prove
      module._vecops_groups = prove(module, tracer.groups, records)
    spec = exported.call_spec.out_spec
    edges = _prove_edges(body, module, examples, records, spec)
    guards = tracer.guards()
    if guards and tracer.groups:
      raise ValueError('shape-dependent collective control flow requires a static group protocol')
    return (module, spec, records, edges), guards


# An out variant must preserve the exact input schema, including keyword-only
# parameters. Effects, result geometry and escape checks are independent.
_OUT = frozenset(('add', 'mul', 'sub', 'div', 'relu', 'neg', 'abs', 'sigmoid', 'tanh',
                  'exp', 'sqrt', 'sin', 'cos', 'gelu', 'silu', 'rsqrt', 'log', 'erf',
                  'sum', 'mean', 'amin', 'amax', 'mm', 'bmm', 'addmm', 'cat', '_softmax'))
_OUT_NAMES = {('aten::sum', 'dim_IntList'): 'IntList_out',
              ('aten::mean', 'dim'): 'out', ('aten::mean', ''): 'dtype_out'}


def _out_variant(op):
  schema = op._schema
  suffix = schema.overload_name
  variant = _OUT_NAMES.get((schema.name, suffix),
                           'out' if suffix in ('', 'Tensor') else suffix + '_out')
  out = getattr(op.overloadpacket, variant, None)
  if out is None:
    return None
  arguments = out._schema.arguments
  if (len(arguments) != len(schema.arguments) + 1 or arguments[-1].name != 'out'
      or arguments[-1].alias_info is None or not arguments[-1].alias_info.is_write):
    return None
  for arg, dest in zip(schema.arguments, arguments):
    if (arg.name, arg.type, arg.kwarg_only) != (dest.name, dest.type, dest.kwarg_only):
      return None
  return out


def _storage_order(meta):
  """Prove dense strides structurally, without specializing an unbacked size."""
  from torch.utils._sympy.functions import Max
  strides = [symbol_key(s) if isinstance(s, torch.SymInt) else s for s in meta.stride()]
  axes = list(range(meta.ndim))
  shape = _shape_key(meta)
  order = []
  expected = 1
  while axes:
    matching = [axis for axis in reversed(axes) if strides[axis] == expected]
    if not matching:
      return None
    axis = next((i for i in matching if shape[i] in (0, 1)), matching[0])
    axes.remove(axis)
    order.append(axis)
    size = shape[axis]
    expected *= max(1, size) if type(size) is int else Max(1, size)
  return tuple(reversed(order))


def _workspace(nodes, symbols):
  from torch.fx.experimental.symbolic_shapes import is_concrete_int
  from vecops.planner.compiler import BufferRequirement

  order = {node: i for i, node in enumerate(nodes)}
  # Propagate last use back through all possibly aliasing results. Escaped
  # storage cannot be reused even when only a transitive view escapes.
  ends = {}
  for node in reversed(nodes):
    end = order[node]
    for user in node.users:
      if user.op == 'output' or not isinstance(user.target, torch._ops.OpOverload):
        end = None
        break
      # Functional collectives may read the operand until wait_tensor.
      alias = (user.target._schema.name.startswith('_c10d_functional::')
               or any(ret.alias_info for ret in user.target._schema.returns))
      last = ends[user] if alias else order[user]
      if last is None:
        end = None
        break
      end = max(last, end)
    ends[node] = end
  requests = []
  outputs = {}
  for node in nodes:
    op = node.target
    if not isinstance(op, torch._ops.OpOverload) or op._schema.name.removeprefix('aten::') not in _OUT:
      continue
    if not node.users or ends[node] is None:
      continue
    meta = node.meta['val']
    layout = _storage_order(meta)
    if not layout:
      continue
    logical = tuple(int(d) if is_concrete_int(d) else d for d in meta.shape)
    if any(type(d) is not int and (symbol_key(d) not in symbols or
                                  order[symbols[symbol_key(d)].source] >= order[node]) for d in logical):
      continue
    shape = tuple(d if type(d) is int else symbols[symbol_key(d)].capacity for d in logical)
    # Unbounded symbols retain the framework allocator contract. No arena
    # can safely pre-admit a finite maximum for them.
    if None in shape or 0 in shape:
      continue
    size = math.prod(shape) * meta.element_size()
    if not 0 < size < 2**63:
      raise ValueError(f'invalid workspace capacity for {node.name}')
    out = _out_variant(op)
    if out is None:
      continue
    requests.append(BufferRequirement(node.name, size,
        lifetimes=((order[node], 1 + ends[node]),)))
    outputs[node] = (out, shape, logical, layout)
  return tuple(requests), outputs


def _allocate(requests):
  if not requests:
    return None
  from vecops import memory
  from vecops.planner.compiler import GraphMemoryCompiler
  runtime = (memory.current_runtime() or memory.default_runtime()).native
  view = runtime.view(runtime.current_scope())
  compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=memory.native)
  plan = compiler.compile(requests)
  return plan.prepare(runtime, view).materialize()


_COMPARISONS = {operator.ge: 'ge', operator.gt: 'gt', operator.le: 'le',
                operator.lt: 'lt', operator.eq: 'eq', operator.ne: 'ne'}
_VARIABLE_LENGTH = (torch.ops.aten.nonzero.default, torch.ops.aten.masked_select.default)
_RUNTIME_CHECKS = (torch.ops.aten.sym_constrain_range_for_size.default, torch.ops.aten._assert_scalar.default)
_INTEGER_OPS = {operator.add: 'add', operator.sub: 'sub', operator.mul: 'mul',
                operator.floordiv: 'floordiv', operator.mod: 'remainder'}


def _integer_bounds(op, args, bounds):
  def interval(value):
    if type(value) is int:
      return (value, value)
    if value not in bounds:
      raise ValueError(f'expected a shape integer, got {value}')
    return bounds[value]
  left, right = map(interval, args)
  if op in (operator.floordiv, operator.mod) and right[0] <= 0:
    raise ValueError('shape divisor must be positive throughout the axis domain')
  if op == operator.mod:
    return 0, right[1] - 1
  results = [op(a, b) for a in left for b in right]
  if min(results) < -2**63 or max(results) >= 2**63:
    raise ValueError('shape expression can overflow int64')
  return min(results), max(results)


def _concrete_graph(module, shapes):
  """Canonical ATen program at a concrete shape, folding only integer size math."""
  values, ops = {}, []
  for node in module.graph.nodes:
    if node.op == 'call_module' and node.target == '_guards_fn':
      continue
    args, kwargs = torch.fx.map_arg((node.args, node.kwargs), values.__getitem__)
    if node.op == 'call_function':
      if node.target == torch.ops.aten.sym_size.int:
        values[node] = shapes[args[0][1]][args[1]]
        continue
      if node.target == torch.ops.aten.slice.Tensor:
        # Static export may spell an omitted start as 0. ATen slice only
        # accepts positive steps, so both represent the same interval.
        if len(args) > 2 and args[2] is None:
          args = (*args[:2], 0, *args[3:])
      if node.target in _INTEGER_OPS or node.target in _COMPARISONS:
        values[node] = node.target(*args)
        continue
    if node.op == 'get_attr':
      # State lifted by export must be exactly the same tensor.
      obj = module
      for part in node.target.split('.'):
        obj = getattr(obj, part)
      target = id(obj)
    else:
      target = node.target
    values[node] = ('ref', len(ops))
    ops.append((node.op, target, args, kwargs))
  return ops


def _prove_edges(body, module, examples, axes, spec):
  # Torch specializes 0 and 1 even for a derived dimension (e.g. M // 8).
  # Admit a rejected boundary only when independent static export produces
  # exactly the same operators, data flow, constants, outputs and state.
  guards = getattr(module, '_guards_fn', None)
  if guards is None or len({tuple(row[-2:]) for row in axes}) != 1:
    return ()
  verified = set()
  _, _, low, high, factor, *_ = axes[0]
  for size in (0, factor):
    if not low <= size <= high:
      continue
    shapes = [list(t.shape) for t in examples]
    for index, axis, *_ in axes:
      shapes[index][axis] = size
    args = tuple(_example(t, shape)
                 for t, shape in zip(examples, shapes, strict=True))
    try:
      guards(*args)
      continue
    except (AssertionError, ZeroDivisionError):
      pass
    exact = torch.export.export(body, (args,), strict=False)
    if (exact.call_spec.out_spec != spec or
        _concrete_graph(exact.module(), shapes) != _concrete_graph(module, shapes)):
      raise ValueError(f'axis value {size} changes the program and requires a separate variant')
    verified.add(size)
  return verified


@dataclass(frozen=True)
class _Extent:
  source: torch.fx.Node
  axis: int | None
  capacity: int | None


def _shape_key(tensor):
  return tuple(symbol_key(d) if isinstance(d, torch.SymInt) else d for d in tensor.shape)


def _shape_program(nodes, axes):
  """Associate dimensions with dominating native values and proven capacities."""
  placeholders = [node for node in nodes if node.op == 'placeholder']
  symbols, bounds = {}, {}
  facts = ShapeFacts()
  for index, axis, low, high, factor, *_ in axes:
    source = placeholders[index]
    symbol = source.meta['val'].shape[axis]
    if type(symbol) is int:
      raise ValueError(f'export specialized input {index} axis {axis}')
    first, last = -(-max(0, low) // factor) * factor, high // factor * factor
    bounds[source, axis] = first, last
    facts.bind(symbol, first, last, factor)
    symbols[symbol_key(symbol)] = _Extent(source, axis, None if high == 2**63 - 1 else last)
  for node in nodes:
    if node.op != 'call_function':
      continue
    value = node.meta.get('val')
    if node.target == torch.ops.aten.sym_size.int and node.args in bounds:
      bounds[node] = bounds[node.args]
    elif node.target in _INTEGER_OPS:
      low, high = bounds[node] = _integer_bounds(node.target, node.args, bounds)
      if low >= 0 and isinstance(value, torch.SymInt):
        key = symbol_key(value)
        fact = facts.infer(key)
        if fact is not None and fact.upper < 2**63 - 1:
          symbols.setdefault(key, _Extent(node, None, fact.upper))
    elif isinstance(value, torch.Tensor):
      if node.target in _VARIABLE_LENGTH:
        # The producer owns the counted output. A later operator may use a
        # bounded slot while reading the actual size of that output at runtime.
        source = node.args[0].meta['val']
        if node.target == torch.ops.aten.nonzero.default or _shape_key(source) == _shape_key(node.args[1].meta['val']):
          capacity = 1
          for dim in source.shape:
            if isinstance(dim, torch.SymInt):
              fact = facts.infer(symbol_key(dim))
              if fact is None or fact.lower < 0:
                break
              dim = fact.upper
            capacity *= dim
          else:
            if isinstance(value.shape[0], torch.SymInt) and capacity < 2**63 - 1:
              facts.bind(value.shape[0], 0, capacity, 1)
      for axis, dim in enumerate(value.shape):
        if not isinstance(dim, torch.SymInt):
          continue
        key = symbol_key(dim)
        if key not in symbols and (fact := facts.infer(key)) is not None:
          if 0 <= fact.lower <= fact.upper < 2**63 - 1:
            symbols[key] = _Extent(node, axis, fact.upper)
  return symbols


@dataclass(frozen=True)
class _DynamicPlan:
  """Retain shape proofs across physical admission attempts."""
  profile: ShapeProfile
  module: object
  spec: object
  axes: list
  inputs: list
  edges: object

  @cached_property
  def program(self):
    return _ShapeProgram(self.module, self.spec, self.axes, self.edges)

  def compile(self):
    return _DynamicBinding(self.profile, self.program, self.inputs)


@dataclass(frozen=True)
class _WorkspaceSlot:
  name: str
  elements: int
  dtype: torch.dtype


class _ShapeProgram:
  """Typed relocations and IR, without input examples, allocations or leases."""

  def __init__(self, module, spec, axes, edges):
    from ._replay import ExecutorImage
    self.spec = spec
    self.groups = module._vecops_groups
    self.guards = getattr(module, '_guards_fn', None)
    self.edges = edges
    self.root = axes[0][:2] if edges else None
    nodes = tuple(n for n in module.graph.nodes if n.op != 'call_module' or n.target != '_guards_fn')
    symbols = _shape_program(nodes, axes)
    self.requests, outputs = _workspace(nodes, symbols)
    self.framework_outputs = tuple(node.name for node in nodes
        if node.op == 'call_function' and isinstance(node.meta.get('val'), torch.Tensor)
        and node not in outputs and isinstance(node.target, torch._ops.OpOverload)
        and not any(r.alias_info for r in node.target._schema.returns))
    self.slots = []
    self.image = ExecutorImage(self._lower(nodes, module, outputs, symbols), axes=axes)

  def _lower(self, nodes, module, outputs, symbols):
    graph = torch._C.Graph()
    values = {}
    tensor_type = torch._C.TensorType.get()
    integer = torch._C.IntType.get()

    def constant(item, expected=None):
      if isinstance(item, torch.fx.Node):
        return values[item]
      if isinstance(item, torch._C.Value):
        return item
      if isinstance(item, (list, tuple)):
        if isinstance(expected, torch._C.OptionalType):
          expected = expected.getElementType()
        return emit('prim::ListConstruct', [constant(x) for x in item], expected)
      return graph.insertConstant(item)

    def emit(name, arguments, result_type):
      node = graph.insertNode(graph.create(name, arguments, 1))
      return node.output().setType(result_type)

    def external(tensor):
      self.slots.append(tensor)
      return graph.addInput().setType(tensor_type)

    for node in nodes:
      if node.op == 'placeholder':
        values[node] = graph.addInput().setType(tensor_type)
    for node in nodes:
      if node.op == 'placeholder':
        continue
      if node.op == 'get_attr':
        obj = module
        for segment in node.target.split('.'):
          obj = getattr(obj, segment)
        if not isinstance(obj, torch.Tensor):
          raise ValueError(f'unsupported graph state {node.target}')
        values[node] = external(obj)
        continue
      if node.op == 'output':
        result = [values[n] for n in node.args[0]]
        graph.registerOutput(emit('prim::TupleConstruct', result, torch._C.TupleType([t.type() for t in result])))
        continue
      op = node.target
      if node.op == 'call_function' and (op in _INTEGER_OPS or op in _COMPARISONS):
        name = 'aten::' + (_COMPARISONS.get(op) or _INTEGER_OPS[op])
        result_type = torch._C.BoolType.get() if op in _COMPARISONS else integer
        result = emit(name, [constant(arg) for arg in node.args], result_type)
        if not result.node().schema().startswith(name + '.int('):
          raise ValueError(f'cannot bind shape expression {node.format_node()}')
        values[node] = result
        continue
      if op == torch.ops.aten.sym_size.int:
        op = torch.ops.aten.size.int
      if node.op != 'call_function' or not isinstance(op, torch._ops.OpOverload):
        raise ValueError(f'unsupported dynamic operation {node.format_node()}')
      schema = op._schema
      if schema.name.startswith('vecops_language::') or op in _RUNTIME_CHECKS:
        from .._schema_bridge import dynamic_dispatch_ready
        if node.users or (op not in _RUNTIME_CHECKS and not dynamic_dispatch_ready(schema)):
          raise ValueError(f'unsupported dynamic native call {schema}')
        arguments = []
        for i, arg in enumerate(schema.arguments):
          source = node.args[i] if i < len(node.args) else node.kwargs.get(arg.name, arg.default_value)
          if arg.alias_info and arg.alias_info.is_write:
            # Do not reorder writes to caller-owned buffers, state, or views.
            if not isinstance(source, torch.fx.Node) or source.target not in (
                torch.ops.aten.empty_like.default, torch.ops.aten.empty.memory_format,
                torch.ops.aten.new_empty_strided.default, torch.ops.aten.empty_strided.default,
                torch.ops.aten.zeros_like.default, torch.ops.aten.zeros.default):
              raise ValueError(f'dynamic native write requires fresh storage for {arg.name}')
          argument = constant(source, arg.type)
          if op == torch.ops.aten._assert_scalar.default and argument.type() == torch._C.BoolType.get():
            argument = emit("aten::Int", [argument], integer)
          arguments.append(argument)
        call = graph.insertNode(graph.create(schema.name, arguments, 0))
        if call.schema() != str(schema):
          raise ValueError(f'cannot bind dynamic native overload {schema}')
        continue
      collective = self.groups and schema.name in {
          '_c10d_functional::all_gather_into_tensor', '_c10d_functional::all_to_all_single',
          '_c10d_functional::wait_tensor'}
      if ((not schema.name.startswith('aten::') and not collective) or schema.is_mutable or len(schema.returns) != 1
          or torch.Tag.data_dependent_output in op.tags
          or (torch.Tag.dynamic_output_shape in op.tags and op not in _VARIABLE_LENGTH)):
        raise ValueError(f'unsupported dynamic operation {schema}')
      if (schema.overload_name in ('', 'Tensor') and len(node.args) > 1
          and isinstance(schema.arguments[1].type, torch._C.TensorType)
          and hasattr(op.overloadpacket, 'Scalar')
          and (type(node.args[1]) in (float, int, bool) or
               (isinstance(node.args[1], torch.fx.Node) and values[node.args[1]].type() == integer))):
        # Export permits an implicit wrapped scalar at Tensor overload sites.
        schema = op.overloadpacket.Scalar._schema
      arguments = [constant(node.args[i] if i < len(node.args) else node.kwargs.get(arg.name, arg.default_value),
                            arg.type) for i, arg in enumerate(schema.arguments)]
      if node in outputs:
        out, shape, logical, layout = outputs[node]
        meta = node.meta['val']
        # Build the logical view from actual sizes, never from a padded sample.
        raw = external(_WorkspaceSlot(node.name, math.prod(shape), meta.dtype))
        dims = []
        for d in logical:
          if type(d) is int:
            dims.append(constant(d))
          else:
            extent = symbols[symbol_key(d)]
            source = values[extent.source]
            dims.append(source if extent.axis is None else
                        emit('aten::size', [source, constant(extent.axis)], integer))
        count = constant(math.prod(d for d in logical if type(d) is int))
        for dimension, dim in zip(logical, dims, strict=True):
          if type(dimension) is not int:
            count = emit('aten::mul', [count, dim], integer)
        prefix = emit('aten::narrow', [raw, constant(0), constant(0), count], tensor_type)
        physical = [dims[i] for i in layout]
        view = emit('aten::view', [prefix, constant(physical, torch._C.ListType.ofInts())], tensor_type)
        if layout != tuple(range(len(dims))):
          permutation = [layout.index(i) for i in range(len(dims))]
          view = emit('aten::permute', [view, constant(permutation, torch._C.ListType.ofInts())], tensor_type)
        arguments.append(view)
        schema = (op.overloadpacket.Scalar_out._schema if schema.overload_name == 'Scalar' else out._schema)
      value = emit(schema.name, arguments, schema.returns[0].type)
      if value.node().schema() != str(schema):
        raise ValueError(f'cannot bind dynamic overload {schema}: {value.node().schema()}')
      values[node] = value
    from ._replay import serialize_graph
    return serialize_graph(graph)


class _DynamicBinding:
  def __init__(self, profile, program, inputs):
    self.profile = profile
    self.program = program
    self.executor = None
    self.bound = []
    self.memory = _allocate(program.requests)
    try:
      self.workspace_bytes = sum(root.bytes for root in self.memory.recipe.backings) if self.memory else 0
      for slot in program.slots:
        self.bound.append(self.memory.tensor(slot.name, (slot.elements,), slot.dtype)
                          if isinstance(slot, _WorkspaceSlot) else slot)
      self.executor = program.image.bind(inputs + self.bound)
    except BaseException:
      self.close()
      raise

  def validate(self, args, kwargs):
    program = self.program
    values = [t for _, t in self.profile.inputs(args, kwargs)]
    if program.guards is not None and not (
        program.edges and values[program.root[0]].size(program.root[1]) in program.edges):
      program.guards(*values)
    return values

  def execute(self, values):
    return tree_unflatten(self.executor.run(values + self.bound), self.program.spec)

  def close(self):
    self.executor = None
    self.bound.clear()
    if self.memory is not None:
      self.memory.close()
