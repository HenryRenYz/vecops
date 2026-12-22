# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shape staging for pure Torch metadata functions.

Instructions operate on the *current* metadata tensors. A size or stride read
is a value, including in Python arithmetic. Predicates are path guards.
Effects that cannot be expressed as Torch operations must be staged as calls.
"""
import contextlib
from collections import Counter
import dataclasses
import enum
import operator
import sys
import types
import weakref
from dataclasses import dataclass
from functools import wraps

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from .._shape_trace import ShapeScalar, current_metadata_trace as _current
from ..language._dtype import DType


class Unsupported(Exception):
  """The current inputs require a different metadata specialization."""


@dataclass(frozen=True, slots=True)
class _Ref:
  index: int


def _operation(op, reverse=False):
  def apply(self, other):
    if not isinstance(other, (int, _Size)):
      return NotImplemented
    a, b = (other, self) if reverse else (self, other)
    result = op(_plain(a), _plain(b))
    tracer = _current.get()
    if tracer is None:
      return result
    if type(result) is bool:
      tracer.guard(op, a, b, result)
      return result
    return tracer.integer(result, op, (a, b))
  return apply


def _plain(x):
  if type(x) is slice:
    return slice(_plain(x.start), _plain(x.stop), _plain(x.step))
  return x.value if type(x) is _Size else x


class _Size(ShapeScalar, torch.SymInt):
  """Carry symbolic arguments through Torch's parser without concrete probes.

  TorchFunctionMode receives SymInts before backend dispatch. Only our
  frontend owns these values. A backend trying to consume one without going
  through Recorder.call would bypass the guard, so fail closed.
  """
  @property
  def node(self):
    raise Unsupported('symbolic integer escaped Torch argument normalization')

  def __int__(self): return self.__index__()

  __slots__ = ('value', 'ref')

  def __init__(self, value, ref):
    self.value = value
    self.ref = ref

  def __index__(self):
    if (trace := _current.get()) is not None:
      trace.guard(operator.eq, self, self.value, True)
    return self.value

  def __hash__(self): return hash(self.__index__())
  def __neg__(self): return 0 - self
  def __pow__(self, exponent, modulo=None):
    # Constant exponents lower to checked products with shared squares.
    if type(exponent) is not int or not 0 <= exponent <= 63 or modulo is not None:
      return NotImplemented
    product, factor = 1, self
    while exponent:
      if exponent & 1:
        product = product * factor
      exponent >>= 1
      if exponent:
        factor = factor * factor
    return product

  def __divmod__(self, other): return self // other, self % other
  def __bool__(self): return self != 0
  def __repr__(self): return repr(self.__index__())
  def __format__(self, fmt): return format(self.__index__(), fmt)
  def __float__(self): return float(self.__index__())
  def __truediv__(self, other): return self.__index__() / other
  def __rtruediv__(self, other): return other / self.__index__()


for _name in ('add', 'sub', 'mul', 'floordiv', 'mod', 'and', 'or', 'lshift', 'rshift'):
  _op = getattr(operator, _name, None) or getattr(operator, _name + '_')
  setattr(_Size, '__' + _name + '__', _operation(_op))
  setattr(_Size, '__r' + _name + '__', _operation(_op, True))
for _name in ('eq', 'ne', 'lt', 'le', 'gt', 'ge'):
  setattr(_Size, '__' + _name + '__', _operation(getattr(operator, _name)))


@contextlib.contextmanager
def _activate(recorder):
  token = _current.set(recorder)
  try:
    yield
  finally:
    _current.reset(token)


_declarations = {}


def _declare(function):
  if '<locals>' not in function.__qualname__:
    _declarations[function.__module__, function.__qualname__] = function


def descriptor(cls):
  """Declare a portable immutable value whose constructor fields are live operands."""
  if not isinstance(cls, type) or not dataclasses.is_dataclass(cls) or not cls.__dataclass_params__.frozen:
    raise TypeError('metadata descriptors must be frozen dataclasses')
  _declare(cls)
  return cls


def scoped(function):
  _declare(function)
  @wraps(function)
  @contextlib.contextmanager
  def enter(*args, **kwargs):
    trace = None if torch.compiler.is_compiling() else _current.get()
    if trace is not None:
      trace.emit(_begin, (function, *args), kwargs, count=0)
    with function(*args, **kwargs) as result:
      yield result
    if trace is not None:
      trace.emit(_end, (), count=0)
  return enter


def stage(function, /, *args, **kwargs):
  recorder = None if torch.compiler.is_compiling() else _current.get()
  if recorder is None:
    return function(*args, **kwargs)
  return recorder.call(function, args, kwargs)


def mapped(function):
  """Register a counted map whose first argument is its callable body."""
  _declare(function)
  @wraps(function)
  def apply(target, /, *args):
    return _stage_map(function, target, *args)
  return apply


def _stage_map(function, target, /, *args):
  """Stage a mapped call with the live tensor formals of a functional module.

  A scan may have temporarily replaced parameters, buffers and packed tensor
  attributes with row views. Replay must restore those views for the entire
  mapping, without owning a copy of the module or any of its inputs.
  """
  recorder = None if torch.compiler.is_compiling() else _current.get()
  if recorder is None:
    return function(target, *args)
  if isinstance(target, torch.nn.Module):
    from .state_contract import named_tensor_state
    state = {key: x for _, key, x in named_tensor_state(target) if recorder.has_tensor(x)}
    if state:
      return recorder.call(_mapped_module, (function, target, state, *args), {})
  return recorder.call(function, (target, *args), {})


def _mapped_module(function, target, state, *args):
  from torch.nn.utils.stateless import _reparametrize_module
  with _reparametrize_module(target, state, tie_weights=False):
    return function(target, *args)


def primitive(function):
  """Preserve a call with its live inputs, including non-Torch effects."""
  _declare(function)
  @wraps(function)
  def invoke(*args, **kwargs):
    recorder = None if torch.compiler.is_compiling() else _current.get()
    if recorder is None:
      return function(*args, **kwargs)
    return recorder.call(function, args, kwargs)
  return invoke


_begin, _end = object(), object()


def _assert(op, a, b, expected):
  if op(a, b) != expected:
    raise Unsupported(f'changed predicate {a} {op.__name__} {b}')


def _state_tensor(owner, name):
  value = getattr(owner, name)
  if not isinstance(value, torch.Tensor):
    raise Unsupported('changed tensor state')
  return value


def _object(cls, fields):
  return cls(**fields)


def _local_function(fn):
  return isinstance(fn, types.FunctionType) and '<locals>' in fn.__qualname__


def _invoke(fn, /, *args, **kwargs):
  return fn(*args, **kwargs)


def _restore_function(code, module, name, values, defaults, keywords, wrapped):
  result = types.FunctionType(code, vars(sys.modules[module]), code.co_name,
                              defaults, tuple(types.CellType(x) for x in values))
  result.__qualname__ = name
  result.__kwdefaults__ = keywords
  if wrapped is not None:
    result.__wrapped__ = wrapped
  return result


@dataclass(slots=True)
class _Tree:
  leaves: tuple
  spec: object

  def get(self, values):
    leaves = [values[x.index] if type(x) is _Ref else x for x in self.leaves]
    # The common case is a flat positional call. Keep general PyTree
    # reconstruction for arbitrary registered node types and nested results.
    return (leaves, {}) if self.spec is None else tree_unflatten(leaves, self.spec)


class Program:
  def __init__(self, inputs, constants, commands, result):
    self.inputs, self.constants, self.result = inputs, constants, result
    # A live reference to a FakeTensor is also a live framework allocation.
    # Retire temporaries at their final use, including unconsumed outputs.
    last = {}
    next_slot = inputs.num_leaves
    for i, (_, args, count, _) in enumerate(commands):
      for ref in args.leaves:
        if type(ref) is _Ref:
          last[ref.index] = i
      for slot in range(next_slot, next_slot + abs(count)):
        last[slot] = i
      next_slot += abs(count)
    for ref in result.leaves:
      if type(ref) is _Ref:
        last.pop(ref.index, None)
    drops = [[] for _ in commands]
    for slot, i in last.items():
      drops[i].append(slot)
    from ._shape_blocks import lower
    self.commands = [(*command, drop) for command, drop in zip(commands, drops)]
    self.steps = tuple(lower(self.commands, inputs.num_leaves))

  def __call__(self, arguments):
    values, spec = tree_flatten(arguments)
    if spec != self.inputs:
      raise Unsupported('changed argument tree')
    for index, expected in self.constants:
      actual = values[index]
      if type(actual) is not type(expected) or actual != expected:
        raise Unsupported(f'changed static argument {index}')
    with contextlib.ExitStack() as stack:
      return self._run(values, stack)

  def _run(self, values, stack):
    scopes = []
    for i, step in self.steps:
      if type(step) is not tuple:
        step.apply(values)
        continue
      func, args, n, spec, drop = step
      try:
        a, kw = args.get(values)
        if func is _begin:
          nested = stack.enter_context(contextlib.ExitStack())
          scopes.append((nested, nested.enter_context(a[0](*a[1:], **kw))))
        elif func is _end:
          nested, state = scopes.pop()
          if a:
            state['outputs'] = a[0]
          nested.close()
          del state
        else:
          result = func(*a, **kw)
          if n < 0:
            values.append(result)
          elif spec is not None:
            outputs, actual = tree_flatten(result)
            structure, constants = spec
            if actual != structure:
              raise Unsupported('changed result structure')
            for position, expected in constants:
              value = outputs[position]
              if type(value) is not type(expected) or value != expected:
                raise Unsupported(f'changed static result {position}')
            values.extend(outputs)
            del outputs
          del result
        del a, kw
        for slot in drop:
          values[slot] = None
      except Exception as error:
        error.add_note(f'metadata instruction {i} {getattr(func, "__name__", type(func).__name__)}')
        raise
    return self.result.get(values)


def _literal(value):
  """Only immutable scalars may be guarded as input constants."""
  return (value is None or value is Ellipsis or type(value) in
          (int, bool, float, str, bytes, range, torch.dtype, torch.device, torch.layout,
           torch.memory_format) or isinstance(value, (DType, enum.Enum)))


def _symbol(value, modules):
  # A symbol is resolved against the owner or operation catalogue on load.
  if isinstance(value, torch.nn.Module):
    return id(value) in modules
  if isinstance(value, (type, types.CodeType, types.MethodDescriptorType, types.WrapperDescriptorType)):
    return True
  if type(value) is types.MethodType:
    return id(value.__self__) in modules or isinstance(value.__self__, type)
  if type(value) is types.MethodWrapperType:
    return isinstance(value.__self__, types.GetSetDescriptorType)
  if type(value) is types.BuiltinFunctionType:
    return value.__self__ is None or isinstance(value.__self__, (types.ModuleType, type))
  return type(value) is types.FunctionType and not _local_function(value)


class Recorder(torch.overrides.TorchFunctionMode):
  def __init__(self, arguments, bindings, modules):
    self.bindings = bindings
    self.modules = modules
    super().__init__()
    self.commands = []
    self.tensors = {}
    self.opaque = {}
    self.unsupported = None
    values, self.inputs = tree_flatten(arguments)
    self.count = len(values)
    self.constants = []
    for i, value in enumerate(values):
      if isinstance(value, torch.Tensor):
        self.tensors[id(value)] = weakref.ref(value), _Ref(i)
      else:
        if not (_literal(value) or _symbol(value, self.modules)):
          self.reject(value, f'input {i}')
        else:
          self.constants.append((i, value))

  def has_tensor(self, value):
    entry = self.tensors.get(id(value))
    return entry is not None and entry[0]() is value

  def reject(self, value, location):
    if self.unsupported is None:
      self.unsupported = f'{location}: unsupported operand {type(value).__qualname__}'

  def emit(self, function, args, kwargs=None, count=-1):
    tree, _ = self.arguments(args, kwargs)
    self.commands.append((function, tree, count, None))
    ref = _Ref(self.count)
    self.count += abs(count)
    return ref

  def arguments(self, args, kwargs):
    if not kwargs and all(x is None or type(x) in (_Size, int, bool, float, str, slice,
                                                   types.BuiltinFunctionType)
                          or isinstance(x, torch.Tensor) for x in args):
      flat, spec = args, None
    else:
      flat, spec = tree_flatten((args, kwargs or {}))
    return _Tree(tuple(self.leaf(x) for x in flat), spec), flat

  def encode(self, obj):
    values, spec = tree_flatten(obj)
    return _Tree(tuple(self.leaf(x) for x in values), spec)

  def leaf(self, value):
    if type(value) is _Size:
      return value.ref
    if value is None or type(value) in (int, bool, float, str):
      return value
    if id(value) in self.opaque:
      return self.opaque[id(value)][1]
    if _local_function(value):
      return self.emit(_restore_function, (value.__code__, value.__globals__['__name__'], value.__qualname__,
                       tuple(c.cell_contents for c in (value.__closure__ or ())),
                       value.__defaults__, value.__kwdefaults__, getattr(value, '__wrapped__', None)))
    if dataclasses.is_dataclass(value) and not isinstance(value, (type, DType)):
      fields = {x.name: getattr(value, x.name) for x in dataclasses.fields(value) if x.init}
      ref = self.emit(_object, (type(value), fields))
      if value.__dataclass_params__.frozen:
        self.opaque[id(value)] = value, ref
      return ref
    if type(value) is slice:
      return self.emit(slice, (value.start, value.stop, value.step))
    if isinstance(value, torch.Tensor):
      if self.has_tensor(value):
        return self.tensors[id(value)][1]
      if getattr(value, 'fake_mode', None) is not None:
        self.unsupported = self.unsupported or f'unknown fake tensor {value.shape}'
        return None
      target = self.bindings.get(id(value))
      if target is None:
        self.unsupported = self.unsupported or 'unnamed tensor state'
        return None
      index = self.emit(_state_tensor, target)
      self.tensors[id(value)] = weakref.ref(value), index
      return index
    if _literal(value) or _symbol(value, self.modules):
      return value
    self.reject(value, f'instruction {len(self.commands)} operand')
    return None

  def guard(self, op, a, b, value):
    self.emit(_assert, (op, a, b, value), count=0)

  def integer(self, value, function, args):
    return _Size(value, self.emit(function, args))

  def call(self, func, args, kwargs):
    # Torch removes the mode for its own callbacks. For an opaque primitive
    # remove it explicitly so nested operations do not re-enter this tracer.
    pop = (torch.overrides._pop_mode_temporarily if torch.overrides._get_current_function_mode() is self
           else contextlib.nullcontext)
    with _activate(None), pop():
      if _local_function(func):
        func, args = _invoke, (func, *args)
      elif not _symbol(func, self.modules):
        # A bound target can capture the previous input just like an operand.
        self.reject(func, f'instruction {len(self.commands)} target')
      tree, flat = self.arguments(args, kwargs)
      # A Torch API can probe an index before dispatch. Supply plain integers
      # to its implementation while keeping the original references above.
      if any(type(x) in (_Size, slice) for x in flat):
        plain = [_plain(x) for x in flat]
        args, kwargs = (plain, {}) if tree.spec is None else tree_unflatten(plain, tree.spec)
      result = func(*args, **kwargs)
      if isinstance(result, torch.Tensor):
        self.tensors[id(result)] = weakref.ref(result), _Ref(self.count)
        self.count += 1
        self.commands.append((func, tree, -1, None))
        return result
      leaves, spec = tree_flatten(result)
      first = self.count
      self.count += len(leaves)
      constants = []
      self.commands.append((func, tree, len(leaves), (spec, constants)))
      changed = False
      for i, x in enumerate(leaves):
        if isinstance(x, torch.Tensor):
          self.tensors[id(x)] = weakref.ref(x), _Ref(first+i)
        elif not isinstance(x, type) and dataclasses.is_dataclass(x) and x.__dataclass_params__.frozen:
          # Immutable tokens returned by a staged operation (e.g. random
          # streams) must reach consumers by slot, not as first-run literals.
          self.opaque[id(x)] = x, _Ref(first + i)
        elif (type(x) is int and func not in (torch.Tensor.dim, torch.Tensor.ndimension,
                                             torch.Tensor.element_size)
              and getattr(func, '__self__', None) is not torch.Tensor.ndim):
          leaves[i] = _Size(x, _Ref(first + i))
          changed = True
        elif x is None or isinstance(x, (bool, int, float, str, torch.dtype, torch.device, torch.layout)):
          # Non-symbolic observations (e.g. is_contiguous) may choose a branch.
          constants.append((i, x))
        elif _literal(x):
          constants.append((i, x))
        else:
          self.reject(x, f'instruction {len(self.commands)-1} result {i}')
      if changed:
        values = tree_unflatten(leaves, spec)
        return values
      return result

  def __torch_function__(self, func, types, args=(), kwargs=None):
    if _current.get() is not self:
      return func(*args, **(kwargs or {}))
    return self.call(func, args, kwargs or {})

  def trace(self, invoke):
    with self, _activate(self):
      result = invoke()
    output = self.encode(result)
    program = None if self.unsupported else Program(self.inputs, self.constants, self.commands, output)
    return result, program


class MetadataFamily:
  """Own the model schedule and the programs of its phase entry points."""
  def __init__(self, *, capacity=4):
    if type(capacity) is not int or capacity < 1:
      raise ValueError('metadata specialization capacity must be positive')
    self.capacity = capacity
    self.specializations = {}
    self.programs = {}
    self.effects = {}
    self.slots = None
    self.owner = None

  def start(self, owner, *, signature=None):
    if self.owner is not None and self.owner() is not owner:
      raise Unsupported('changed metadata program owner')
    self.owner = weakref.ref(owner)
    return Invocation(self, owner, signature)


class Invocation:
  def __init__(self, family, owner, signature):
    self.signature = signature
    self.point = getattr(signature, 'extents', None)
    self.invalidated = set()
    self.failed_region = None
    self.owner = owner
    self.bindings = None
    self.family = family
    self.candidates = {}
    self.hits = []
    self.rejections = {}
    self.seen = set()
    self.scan_index = 0
    from ._effect_program import EffectSlots
    self.counts = Counter()
    self.slots = EffectSlots(family.slots, self.counts)
    self.image = self.image_status = None

  def attach_cache(self, cache, identity, *, exports=()):
    """Use the same guarded signature for live and portable programs."""
    if self.signature is not None:
      from ._program_image import attach
      attach(self, cache, (self.signature.image_key(), identity), exports)

  def retry(self, regions):
    """Fresh observations and effects, retaining validated sibling programs."""
    retry = self.family.start(self.owner, signature=self.signature)
    retry.invalidated = self.invalidated.union(regions)
    retry.image_status = self.image_status
    return retry

  def run(self, name, arguments, invoke):
    if name in self.seen:
      raise Unsupported(f'ambiguous region identity {name}')
    self.seen.add(name)
    if self.image and name == 'model':
      from ._program_image import restore
      restore(self)
    overrides = self.family.specializations.get(self.point, {})
    program = overrides.get(name, self.family.programs.get(name))
    if program is not None and name not in self.invalidated:
      try:
        result = program(arguments)
      except Unsupported:
        if self.failed_region is None:
          self.failed_region = name
        raise
      self.hits.append(name)
      return result
    if self.bindings is None:
      from .state_contract import named_tensor_state
      self.bindings = {}
      self.modules = {id(module) for module in self.owner.modules()}
      for _, path, tensor in named_tensor_state(self.owner):
        module, _, attr = path.rpartition('.')
        self.bindings[id(tensor)] = self.owner.get_submodule(module), attr
    recorder = Recorder(arguments, self.bindings, self.modules)
    result, program = recorder.trace(invoke)
    if program is not None:
      self.candidates[name] = program
    else:
      self.rejections[name] = recorder.unsupported
    return result

  def publish(self):
    if self.invalidated:
      # Specializations are local, bounded and never replace the portable
      # family image. In particular a failed attempt cannot poison siblings.
      branches = self.family.specializations
      updated = branches.pop(self.point, {})
      for name in self.invalidated:
        updated.pop(name, None)
      updated.update(self.candidates)
      if len(branches) >= self.family.capacity:
        branches.pop(next(iter(branches)))
      branches[self.point] = updated
    else:
      self.family.programs.update(self.candidates)
      if self.point in self.family.specializations:
        branches = self.family.specializations
        branches[self.point] = branches.pop(self.point)
    self.family.slots = self.slots.commit()
    if self.image:
      from ._program_image import publish
      publish(self)
    self.bindings = self.modules = None

  def report(self):
    return dict(kind='metadata-program', instantiated=self.hits, recorded=list(self.candidates),
                rejected=self.rejections, retraced=sorted(self.invalidated), effects=dict(self.counts), image=self.image_status)


def discover_cohort(invocation, discover, reset, exchange):
  """Publish only a successful all-rank attempt, deferring local raises to the vote."""
  while True:
    failure = caught = None
    try:
      discover()
    except Exception as exc:
      caught = exc
      detail = f'{type(exc).__name__}: {exc}'[:256] + str(getattr(exc, '__notes__', ()))[:400]
      failure = dict(reason=detail, fatal=not isinstance(exc, Unsupported),
                     region=invocation.failed_region if invocation.point is not None else None)
    votes = exchange('compile.metadata-program', failure) if exchange else (failure,)
    errors = [x for x in votes if x is not None]
    if not errors:
      invocation.publish()
      return invocation.report()
    fatal = next((x for x in errors if isinstance(x, dict) and x['fatal']), None)
    if fatal:
      if caught is not None and failure['fatal']:
        raise caught
      raise RuntimeError(f"metadata discovery failed on peer: {fatal['reason']}")
    # No graph effects, registrations or temporaries survive a failed attempt.
    # Retry only if every failing worker identified a new guarded region.
    regions = {x.get('region') if isinstance(x, dict) else None for x in errors}
    rejected = failure['reason'] if failure else 'peer changed branch'
    invocation.candidates.clear()
    invocation.hits.clear()
    if None in regions or not regions.difference(invocation.invalidated):
      invocation.rejections['specialization'] = rejected
      reset(None)
      discover()
      return invocation.report()
    invocation = invocation.retry(regions)
    reset(invocation)
