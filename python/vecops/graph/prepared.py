# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Model-owned CPU programs prepared before inference, with explicit state slots.

An initializer computes invocation-scoped values once. A steady
program consumes those values as tensor inputs, never as captured constants.
Both programs outlive individual invocations and their conditioning values.
Capture/lowering is forbidden outside the explicit preparation scope.
"""
from __future__ import annotations

import json
from itertools import chain
import os
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


_session = ContextVar('vecops_prepared_graph_session', default=None)


class _MetadataTemplateMiss(Exception):
  """A symbolic region cannot join a distributed template restore."""


def current_session():
  return _session.get()


def _rebind_resident_views(records, sources, relocated):
  """Rebase outstanding capture aliases onto the relocated state storages."""
  from torch._subclasses.fake_tensor import is_fake

  aliases = {}

  def rebind(tensor):
    if is_fake(tensor):
      return tensor
    old = tensor.untyped_storage()
    storage = relocated.get(old._cdata)
    if storage is None:
      return tensor
    if id(tensor) in aliases:
      return aliases[id(tensor)][1]
    if storage.nbytes() != old.nbytes() or storage.device != old.device:
      raise ValueError('resident state relocation changed capture storage geometry')
    with torch.no_grad(), torch.inference_mode(torch.is_inference(tensor)):
      view = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
          storage, tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()))
      if tensor.is_conj():
        view = view.conj()
      if tensor.is_neg():
        view = torch._neg_view(view)
      view.requires_grad_(tensor.requires_grad)
    aliases[id(tensor)] = tensor, view
    return view

  tables = [sources]
  for record in records:
    capture = record['capture']
    tables.extend((capture._torch_replay_tape.tensors, getattr(capture, '_metadata_sources', {})))
  for table in tables:
    for key, tensor in table.items():
      table[key] = rebind(tensor)


class _AddressPrototypes:
  """Metadata storage uses reserved addresses, without allocating CPU payload."""
  _reserve_batch_bytes = 1 << 30

  def __init__(self,runtime,view,pool,prepared,bindings):
    self.runtime,self.view,self.pool,self.prepared=runtime,view,pool,prepared
    self.bindings=bindings
    self.storages,self.addresses={},[]

  def _reserve(self, size):
    from vecops.memory import native as m
    quantum=max([self.pool.granularity_bytes or 1,*self.pool.page_sizes_bytes])
    plan=m.PlacementPlan();plan.address_space=self.pool.address_space
    plan.stripe_bytes=quantum;plan.weights={self.pool.id:1}
    placement=self.runtime.resolve_placement(self.view,plan,size,m.BackingMode.private_memory,
        [m.AccessMode.read,m.AccessMode.write])
    region=m.VirtualRegion();region.id='prototype';region.address_space=placement.address_space
    region.bytes=(size+placement.page_bytes-1)//placement.page_bytes*placement.page_bytes
    region.page_bytes=placement.page_bytes
    slot=m.AddressSlot();slot.id=region.id;slot.region=region.id;slot.size_bytes=region.bytes
    slot.placement=placement
    layout=m.AddressLayout();layout.regions=[region];layout.slots=[slot]
    addresses=self.runtime.prepare_addresses(self.view,layout)
    self.addresses.append(addresses)
    return addresses.slot_buffer(slot.id)

  def reserve_unbound(self, sizes, sources):
    """Reserve disjoint slices together, then give each slice its own storage."""
    quantum=max([self.pool.granularity_bytes or 1,*self.pool.page_sizes_bytes])
    rows=[];extent=0

    def flush():
      try:
        buffer=self._reserve(extent)
      except RuntimeError as error:
        if len(rows)==1 or not str(error).startswith('os_error: reserve aligned address:'):
          raise
        # Separate reservations still work if the VA space is fragmented.
        for key,_offset,size in rows:
          self.storages[key]=torch.frombuffer(self._reserve(size),dtype=torch.uint8,count=size).untyped_storage()
      else:
        for key,offset,size in rows:
          self.storages[key]=torch.frombuffer(buffer,dtype=torch.uint8,count=size,offset=offset).untyped_storage()

    for key,size in sizes.items():
      if not size or key in self.storages or key in sources:
        continue
      binding = self.prepared.program.bindings.get(key)
      if binding is not None and binding.slot is not None:
        continue
      length=(size+quantum-1)//quantum*quantum
      if rows and extent+length>self._reserve_batch_bytes:
        flush()
        rows=[];extent=0
      rows.append((key,extent,size))
      extent+=length
    if rows:
      flush()

  def tensor(self,key,metadata,size,source=None):
    binding=self.prepared.program.bindings.get(key)
    dtype=getattr(torch,metadata.dtype.removeprefix('torch.'))
    if binding is not None and binding.slot is not None:
      return self.prepared.tensor(key,metadata.shape,dtype,metadata.strides,
          byte_offset=metadata.storage_offset*metadata.element_size)
    if key not in self.storages:
      if source is not None:
        self.storages[key]=source.untyped_storage()
      elif not size:
        self.storages[key]=torch.empty(0,dtype=torch.uint8, device='cpu').untyped_storage()
      else:
        raw=torch.frombuffer(self._reserve(size),dtype=torch.uint8,count=size)
        self.storages[key]=raw.untyped_storage()
    return torch.empty(0,dtype=dtype, device='cpu').set_(self.storages[key],metadata.storage_offset,
        metadata.shape,metadata.strides)


def collect_cache_tensors(owner, values, *, excluded=()):
  """Collect cache outputs in binding order without returning resident state."""
  result = []
  seen = {id(value) for _, value in owner.named_parameters()}
  seen.update(id(value) for _, value in owner.named_buffers())
  seen.update(id(value) for value in excluded)
  def visit(value):
    if id(value) in seen:
      return
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
      result.append(value)
    elif isinstance(value, dict):
      for child in value.values():
        visit(child)
    elif isinstance(value, (list, tuple)):
      for child in value:
        visit(child)
  for value in values:
    visit(value)
  return tuple(result)


def cache_tensor_replacements(original, replacement):
  """Build the transform for cache values and the concrete Tensor bindings."""
  replacements = {id(old): new for old, new in zip(original, replacement)}
  def replace(value):
    if isinstance(value, torch.Tensor):
      return replacements.get(id(value), value)
    if isinstance(value, dict):
      return {key: replace(child) for key, child in value.items()}
    if isinstance(value, tuple):
      return tuple(replace(child) for child in value)
    if isinstance(value, list):
      return [replace(child) for child in value]
    return value
  return replacements, replace


def _clone(value, *, preserve=()):
  # Pass-through outputs and views must retain their input alias relationships.
  # Comparing accessed spans avoids treating disjoint slots in a large planner
  # arena as pass-through outputs merely because they share a StorageImpl.
  protected = {id(x) for x in preserve}
  def span(x):
    if x.numel() == 0:
      return None
    start = x.untyped_storage().data_ptr() + x.storage_offset()*x.element_size()
    end = start + (1+sum((n-1)*s for n,s in zip(x.shape, x.stride())))*x.element_size()
    return start, end
  intervals = [interval for x in preserve if (interval := span(x)) is not None]
  def clone(x):
    if not isinstance(x, torch.Tensor) or id(x) in protected:
      return x
    interval = span(x)
    if interval is None:
      return x
    if interval is not None and any(interval[0] < end and start < interval[1] for start,end in intervals):
      return x
    return x.clone()
  return tree_map(clone, value)


@contextmanager
def _without_dispatch_modes():
  # The program already contains native matmuls and planned scratch. Eager
  # router modes must not alter binding of the prepared program.
  from torch.utils._python_dispatch import _disable_current_modes
  with _disable_current_modes():
    yield


class _CaptureCall:
  def __init__(self, owner, function):
    self.owner, self.function = owner, function

  def named_parameters(self, **kwargs):
    return self.owner.named_parameters(**kwargs)

  def named_buffers(self, **kwargs):
    return self.owner.named_buffers(**kwargs)

  def __call__(self, *args):
    return self.function(*args)


@dataclass
class _Program:
  owner_id: int
  initialize: object
  steady: object
  metadata: tuple
  spec: object
  static: tuple
  seed_input: torch.Tensor
  initial_seed_count: int
  steady_seed_count: int
  values: tuple | None = None
  calls: int = 0
  borrow_outputs: bool = False
  native_pointwise: bool = True
  cache_read_only: bool = False
  logical_calls: int | None = None
  memory_phase: str | None = None
  shared_body: bool = False
  auto_cache: bool = False
  scan_calls: int = 0
  scan_steps: int = 0


@dataclass(slots=True)
class _BoundPreparedCall:
  session: PreparedSession
  program: _Program
  invariant_key: tuple
  invariant_binding: tuple
  dynamic_indices: tuple
  dynamic_specs: tuple
  invariant_inputs: tuple
  _scans: dict = field(default_factory=dict, init=False)

  def _check_scope(self):
    session = self.session
    if current_session() is not session or session._invariants.get(self.invariant_key) is not self.invariant_binding:
      raise RuntimeError('bound prepared call expired')
    phase = self.program.memory_phase
    if phase is not None:
      from .metadata_regions import current_phase
      if session._active_phase != phase or current_phase() != phase:
        raise RuntimeError('prepared graph executes outside its admitted memory phase')

  def _arguments(self, values):
    if len(values) != len(self.dynamic_indices):
      raise ValueError('bound prepared call has the wrong number of dynamic arguments')
    inputs = list(self.invariant_inputs)
    for i, value in zip(self.dynamic_indices, values, strict=True):
      if not isinstance(value, torch.Tensor) or (
          tuple(value.shape), tuple(value.stride()), value.dtype, value.device,
          value.storage_offset(), value.untyped_storage().nbytes()
      ) != self.program.metadata[i]:
        raise ValueError('bound prepared call input metadata changed')
      inputs[i] = value
    return tuple(inputs)

  def __call__(self, *inputs):
    self._check_scope()
    if len(inputs) != len(self.dynamic_specs):
      raise ValueError('bound prepared call has the wrong number of dynamic arguments')
    flat = []
    for value, expected in zip(inputs, self.dynamic_specs, strict=True):
      leaves, spec = tree_flatten(value)
      if spec != expected:
        raise ValueError('bound prepared call input pytree changed')
      flat.extend(leaves)
    return self.session._execute_program(self.program, self._arguments(flat))

  def scan(self, carry, rows, *, output=None, output_dtypes=None):
    """Feed leading dynamic inputs from the carry, then bind an explicit row."""
    from ._scan import ScanRows

    self._check_scope()
    if not isinstance(rows, ScanRows) or rows.packed is not None:
      raise TypeError('a prepared scan expects explicit ScanRows bindings')
    if not rows.rows:
      return carry
    program = self.program
    if program.initial_seed_count or program.steady_seed_count:
      raise ValueError('prepared scans require explicit per-iteration random inputs')

    initial, carry_spec = tree_flatten(carry)
    if not initial or not all(isinstance(value, torch.Tensor) for value in initial):
      raise TypeError('prepared scan carry requires Tensor leaves')
    first_inputs = self._arguments((*initial, *tree_flatten(rows.rows[0])[0]))
    for row in rows.rows[1:]:
      self._arguments((*initial, *tree_flatten(row)[0]))

    def selected(result):
      leaves, spec = tree_flatten(output(result) if output is not None else result)
      if spec != carry_spec:
        raise ValueError('prepared scan result changed the carry pytree')
      return tuple(leaves)

    remaining = rows.rows
    if program.values is None:
      initial = selected(self.session._execute_program(program, first_inputs))
      if output_dtypes is not None:
        initial = tuple(tensor.to(dtype) for tensor, dtype in zip(initial, output_dtypes, strict=True))
      remaining = remaining[1:]
    if not remaining:
      return tree_unflatten(initial, carry_spec)
    self._arguments((*initial, *tree_flatten(remaining[0])[0]))
    remaining = ScanRows(remaining)
    constants = (*self.invariant_inputs, *program.values, program.seed_input)
    bindings = tuple(value for value in constants if value is not None)
    carry = tree_unflatten(initial, carry_spec)
    row_spec = tree_flatten(remaining.rows[0])[1]
    dtypes = None if output_dtypes is None else tuple(output_dtypes)
    key = (len(remaining.rows), carry_spec, row_spec, id(output), dtypes)
    with _without_dispatch_modes():
      try:
        entry = self._scans.get(key)
        if entry is None:
          executable = program.steady.prepare_scan(carry, remaining,
              dynamic_indices=self.dynamic_indices, fixed_inputs=bindings,
              output=output, output_dtypes=dtypes)
          self._scans[key] = (output, executable)
        else:
          _, executable = entry
        result = executable(carry, remaining, fixed_inputs=bindings)
      except BaseException:
        if program.shared_body:
          program.values = None
          self._scans.clear()
        raise
    program.calls += len(remaining.rows)
    program.scan_calls += 1
    program.scan_steps += len(remaining.rows)
    self.session.replays += len(remaining.rows)
    return result


def _run_program(program, tensors, seed_position, advance_seed):
  program.seed_input.fill_(seed_position)
  try:
    if program.values is None:
      result, program.values = program.initialize.run_tensors((*tensors, program.seed_input))
      seed_position += program.initial_seed_count
      advance_seed(seed_position)
      if not program.shared_body:
        return result
      program.seed_input.fill_(seed_position)
    result = program.steady.run_tensors((*tensors, *program.values, program.seed_input))
    advance_seed(seed_position + program.steady_seed_count)
    return result
  except BaseException:
    if program.shared_body:
      program.values = None
    raise


@dataclass(frozen=True)
class SessionContract:
  """Resolved runtime identity and the policies used for graph lowering."""

  identity: object
  native_donation: bool = False
  buffer_alignment: int | None = None


def _default_contract():
  from vecops import memory
  runtime = memory.current_runtime() or memory.default_runtime()
  return SessionContract((runtime.contract(), torch.get_num_threads()))


@contextmanager
def _session_cache_scope(*, transfer=False):
  from ._value_cache import CacheBindings, cache_scope
  with cache_scope(bindings=CacheBindings() if transfer else None):
    yield


def _session_cached_tensors(owner, *, excluded=()):
  from ._value_cache import current_cache_bindings
  bindings = current_cache_bindings()
  return collect_cache_tensors(owner, bindings.values() if bindings is not None else (),
                               excluded=excluded)


def _session_rebind_cache(original, replacement):
  from ._value_cache import current_cache_bindings
  bindings = current_cache_bindings()
  if bindings is not None:
    bindings.rebind_tensors(*cache_tensor_replacements(original, replacement))


def _reserved_by_pool(recipe):
  amounts = {}
  for item in recipe.backings:
    amounts[item.pool] = amounts.get(item.pool, 0) + item.bytes
  return amounts


def _reserve_framework_budget(runtime, view, arena, pools, peak, *, local_only=False,
                              reclaim_idle=False):
  from vecops.planner.compiler import allocation_pool_scopes, reserve_budget_latest

  if local_only:
    # Priority and authority are independent. A peer service group on this
    # socket can fund a window before falling back to on-demand growth.
    outside = set(view.borrow_pools)
    pools = tuple(pool for pool in pools if pool not in outside)
  scopes = allocation_pool_scopes(view, pools)
  for index, eligible in enumerate(scopes):
    def reserve():
      return reserve_budget_latest(runtime, view, peak, eligible, arena=arena)
    try:
      try:
        return reserve()
      except MemoryError:
        # To try the same scope again, give back only unused backing.
        if not reclaim_idle or not arena.trim(0):
          raise
        return reserve()
    except MemoryError:
      if index + 1 == len(scopes):
        raise
  raise MemoryError('no allocatable framework budget pools')


class _FrameworkArenaBudget:
  """Carry the whole peak from preparation and reacquire it for later calls."""
  def __init__(self, runtime, view, arena, pools, peak, recipe, lease, *, consensus=None,
               capacity_failure=None):
    self.runtime, self.view, self.arena = runtime, view, arena
    self.pools, self.peak = tuple(pools), peak
    self.pending = recipe, lease
    self.consensus = consensus
    self.capacity_failure = capacity_failure

  def activate(self):
    """Try local funding for the whole peak on this invocation."""

    if self.pending is not None:
      recipe, lease = self.pending
    else:
      admission = _admit_framework_budget(
          lambda: _reserve_framework_budget(self.runtime, self.view, self.arena, self.pools,
              self.peak, local_only=True),
          fallback_available=True, consensus=self.consensus,
          capacity_failure=self.capacity_failure)
      if admission is None:
        return False, None
      lease, recipe = admission
    self.pending = None
    if lease is None:
      return True, None
    try:
      self.runtime.activate_arena_budget(self.arena, recipe, lease)
    finally:
      # Neither this object nor an exception traceback may keep credit alive.
      del lease
    return True, self.arena


def _phase_transition(agree, phase, operation, action, *, completed=True):
  """Announce local failure before peers start the next common phase.

  A body exception is already being propagated by the phase context. In
  that case participate in the exit vote without replacing the exception.
  """
  error = None
  try:
    action()
  except BaseException as failure:
    error = failure
  if agree is not None:
    try:
      ok = agree((phase, operation), completed and error is None)
    except BaseException as failure:
      if error is None:
        raise
      error.add_note(f'phase agreement failed: {failure}')
    else:
      if not ok and completed and error is None:
        raise RuntimeError(f'peer failed during framework phase {phase!r} ({operation})')
  if error is not None:
    raise error


class _PhasedFrameworkArenaBudget:
  """Redeem only the currently executing window from its rank's CPU arena."""

  def __init__(self, runtime, view, arena, pools, windows, history, *, checkpoints=(), consensus=None,
               capacity_failure=None):
    self.runtime, self.view, self.arena = runtime, view, arena
    self.pools = tuple(pools)
    self.windows = tuple((row['phase'], row['new_allocation_bytes']) for row in windows)
    self.history = history
    self.checkpoints, self.consensus = tuple(checkpoints), consensus
    self.capacity_failure = capacity_failure
    self.cursor = 0
    self.active = None

  def preflight(self):
    """Probe ordered reservations after native roots have been admitted.

    Use one maximum per rank between shared checkpoints. Members may run
    different tails in the same interval. Hold the provisional lease through
    the vote, then refund it everywhere before probing the next interval.
    This checks incremental demand at preparation time, not future MemFree.
    """
    if not self.checkpoints:
      return {}
    peaks = dict.fromkeys((None, *self.checkpoints), 0)
    checkpoint = None
    for phase, demand in self.windows:
      if phase in self.checkpoints:
        checkpoint = phase
      peaks[checkpoint] = max(peaks[checkpoint], demand)
    for phase, demand in peaks.items():
      def reserve():
        if not demand:
          return None, None
        return _reserve_framework_budget(self.runtime, self.view, self.arena, self.pools,
                                         demand)
      try:
        admission = _admit_framework_budget(
            reserve, fallback_available=False,
            consensus=lambda ok: self.consensus((phase, 'preflight'), ok),
            capacity_failure=self.capacity_failure, stage='framework capacity preflight')
      except (MemoryError, RuntimeError) as error:
        error.add_note(f'preflight after checkpoint {phase!r}, local incremental bytes={demand}')
        raise
      del admission
      if not self.consensus((phase, 'preflight-refund'), True):
        raise RuntimeError(f'peer failed to refund framework preflight at {phase!r}')
    return peaks

  def start(self):
    self.cursor = 0
    self.history.clear()
    self._enter(None)

  def advance(self, phase, *, activate_native=None):
    coordinated = phase in self.checkpoints
    if coordinated:
      # Earlier credit must be refunded across the cohort before re-admission.
      _phase_transition(self.consensus, phase, 'refund', self.finish)
    else:
      self.finish()
    try:
      self._enter(phase, coordinated=coordinated, activate_native=activate_native)
    except BaseException:
      self.finish()
      raise

  def _enter(self, phase, *, coordinated=False, activate_native=None):
    if phase is None and (self.cursor == len(self.windows) or self.windows[self.cursor][0] is not None):
      return
    if self.cursor == len(self.windows) or self.windows[self.cursor][0] != phase:
      raise RuntimeError('framework budget window differs from the prepared phase order')
    index = self.cursor
    self.cursor += 1
    demand = self.windows[index][1]
    row = dict(window=index, phase=phase, requested_bytes=demand)
    self.history.append(row)
    if not demand and not coordinated:
      if activate_native is not None:
        activate_native()
      return
    try:
      def reserve():
        if not demand:
          return None, None
        return _reserve_framework_budget(self.runtime, self.view, self.arena, self.pools, demand,
                                         local_only=True, reclaim_idle=True)

      # After a directed handoff ranks can advance independently. Actual
      # allocations compete for capacity without holding speculative credit.
      admission = None
      if self.consensus is None or coordinated:
        admission = _admit_framework_budget(reserve, fallback_available=True,
            consensus=(lambda ok: self.consensus((phase, 'admission'), ok)) if coordinated else None,
            capacity_failure=self.capacity_failure if coordinated else None)

      def activate():
        if admission is None:
          from vecops.memory import native
          row['admission'] = 'on demand'
          recipe = native.MemoryRecipe()
          recipe.participant = self.runtime.participant
          recipe.layout_generation = 1
          lease = self.runtime.reserve(self.view, recipe, None)
        else:
          lease, recipe = admission
        if lease is not None:
          try:
            self.runtime.activate_arena_budget(self.arena, recipe, lease)
            self.active = row
          finally:
            del lease
          row['reserved_bytes'] = sum(item.bytes for item in recipe.backings)
          row['reserved_by_pool'] = _reserved_by_pool(recipe)

        if activate_native is not None:
          activate_native()

      try:
        _phase_transition(self.consensus if coordinated else None, phase, 'activation', activate)
      finally:
        # A retained traceback must not retain a rejected pending lease.
        admission = None
    except Exception as error:
      error.add_note(f'while admitting framework budget for phase {phase!r}, window {index}')
      row['error'] = str(error)
      raise

  def leave(self, phase, completed, *, deactivate_native=None):
    """Refund after the last native user, including a failed suspension."""
    def release():
      try:
        if deactivate_native is not None:
          deactivate_native()
      finally:
        self.finish()
      if completed:
        self._enter(None)

    try:
      _phase_transition(self.consensus if phase in self.checkpoints else None,
                        phase, 'exit', release, completed=completed)
    except BaseException:
      self.finish()
      raise

  def finish(self):
    if self.active is not None:
      row, self.active = self.active, None
      row['redeemed_bytes'] = self.arena.finish_budget()


def _admit_framework_budget(reserve, *, fallback_available, consensus, capacity_failure=None,
                            stage='framework capacity admission'):
  """Refund provisional credit on every rank before a capacity fallback."""

  lease = recipe = error = None
  try:
    lease, recipe = reserve()
  except Exception as failure:
    error = failure
  agree = consensus if consensus is not None else bool
  try:
    if agree(error is None):
      return lease, recipe
  finally:
    lease = None
  if agree(fallback_available and (error is None or isinstance(error, MemoryError))):
    return None
  if consensus is not None and capacity_failure is not None:
    coordinated = capacity_failure(stage, error)
    if coordinated is not None:
      raise coordinated from error
  if error is not None:
    raise error
  raise RuntimeError('peer framework capacity admission failed')


def _dump_graph(name, stage, executable):
  from vecops._build_session import current_build_session
  session = current_build_session()
  if session is None or session.graph_directory is None:
    return
  import re
  directory = session.graph_directory / f'rank-{int(os.environ.get("RANK", "0"))}'
  directory.mkdir(parents=True, exist_ok=True)
  stem = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:160] + "." + stage
  (directory / f'{stem}.ir').write_text(executable.ir)
  (directory / f'{stem}.json').write_text(
      json.dumps(executable.allocator_policy, indent=2, default=str) + '\n')


@dataclass(frozen=True)
class SessionPolicy:
  """Application decisions consumed by the VecOps preparation session."""

  runtime_contract: Callable = _default_contract
  framework_pool: Callable = lambda: None
  working_pools: Callable = lambda runtime, view: tuple(view.allocatable_pools)
  framework_pools: Callable = lambda runtime, pool: (pool,)
  execution_context: Callable = nullcontext
  cache_scope: Callable = _session_cache_scope
  cached_tensors: Callable = _session_cached_tensors
  rebind_cached_tensors: Callable = _session_rebind_cache
  seed_position: Callable = lambda: 0
  advance_seed: Callable = lambda position: None
  address_only_template_restore: bool = False
  phase_local_cache: Callable = lambda region, phase: False
  phase_local_cache_pools: Callable = lambda region, phase, requirement, framework_pool: ()
  phase_local_output: Callable = lambda region, phase, requirement: False
  phase_output_span: Callable = lambda region, phase, framework_pool: None
  phase_working_pools: Callable = lambda pools, framework_pool, phases, regions: pools
  framework_phase_checkpoints: tuple[str, ...] = ()
  report_failure: Callable[[BaseException], object] | None = None


class PreparedSession:
  """Executable lifetime is model/shape lifetime, independent of invocation-scoped values.

  Preparation must run with the same shapes, layouts, weights, process groups
  and worker/workspace configuration as replay. Changing the configuration
  requires an explicit new prepare; a miss during inference raises.
  """
  def __init__(self, template_cache=None, *, policy=None, prepare_resident_state=None):
    self.template_cache = template_cache
    self.policy = policy if policy is not None else SessionPolicy()
    self._prepare_resident_state = prepare_resident_state
    self.native_donation = None
    self.programs = {}
    self.variants = {}
    self.preparing = False
    self.captures = self.replays = 0
    self.prepare_seconds = 0.
    self.recording_seed = None
    self.recording_seed_count = 0
    self._invocation_lock = threading.Lock()
    self.reclaim_scratch = False
    self.release_idle = None
    self._parked = False
    self._invariants = {}
    self._runtime_contract = None
    self.logical_calls = {}
    self.metadata_preparing = False
    self.metadata_programs = []
    self._restore_templates_only = False
    self._address_only_restore = False
    self._skip_metadata_template_load = False
    self.preparation_mode = 'real'
    self.metadata_trace_seconds = self.metadata_bind_seconds = 0.
    self.native_metadata_plans = []
    self.metadata_frontend_reused = False
    self.metadata_region_variants = 0
    self.metadata_projection_regions = 0
    self.memory_program = None
    self.previous_layout = None
    self.resource_program = None
    self.framework_budget_lease = None
    self._managed_framework_budget = None
    self._framework_windows = None
    self._phased_framework_budget = None
    self._metadata_prototypes = None
    self._framework_budget_bytes = 0
    self._framework_budget_components = {}
    self._native_thread = None
    self._closed = False
    self._phase_order=()
    self._phase_agree = None
    self._phase_transports = ()
    self._checkpoints = ()
    self._scoped_native=[]
    self._phase_cursor=-1
    self._active_phase=None

  @property
  def active(self):
    """True while an invocation or preparation owns the session."""
    return self._invocation_lock.locked()

  def detach_output(self, value):
    """Keep graph-owned outputs valid after switching to another variant."""
    memory = self.memory_program
    if memory is not None and isinstance(value, torch.Tensor) and value.numel():
      address = value.data_ptr()
      for slot in memory.recipe.addresses.slots:
        start = memory.addresses.slot(slot.id).value
        if start <= address < start + slot.size_bytes:
          return value.clone()
    return value

  def _reserve_resume_budget(self):
    """Fund the next invocation before retaining inactive physical pages."""
    budget = self._managed_framework_budget
    if budget is None:
      return False
    if budget.pending is None:
      lease, recipe = _reserve_framework_budget(budget.runtime, budget.view, budget.arena,
                                                 budget.pools, budget.peak, local_only=True)
      budget.pending = recipe, lease
    return True

  def _set_parked(self, parked, *, reclaim=False):
    """Only for workers which own all aliases and stop between invocations."""
    if not self._invocation_lock.acquire(blocking=False):
      raise RuntimeError('cannot switch an executing session')
    try:
      if self._closed:
        raise RuntimeError('prepared graphs are closed')
      if self._parked == parked and not (parked and reclaim):
        return
      released = False
      memory = self.memory_program
      if parked:
        if not self._parked:
          self._stop_scoped_native()
        if self._managed_framework_budget is not None:
          self._managed_framework_budget.pending = None
        if reclaim and memory is not None:
          released = memory._park_scratch()
      elif memory is not None:
        memory._resume_scratch()
      self._parked = parked
      return released
    finally:
      self._invocation_lock.release()

  def close(self,*,_during_prepare=False):
    """Stop graph/native consumers before dropping root and pending ownership.

    Escaped output Tensor storages retain their actual physical binding. Closing
    a model prevents subsequent replay but cannot invalidate those storages.
    """
    if self._closed:return
    acquired=self._invocation_lock.acquire(blocking=False)
    if not acquired and not (_during_prepare and self.preparing and current_session() is self):
      raise RuntimeError('cannot close prepared graphs during an invocation')
    try:
      if self._closed:return
      self._stop_scoped_native()
      seen=set()
      leases=list(self.native_metadata_plans)
      for program in self.programs.values():
        for executable in (program.initialize,program.steady):
          if executable is not None:
            leases.extend(owner for owner in getattr(executable,'_owners',())
                if hasattr(owner,'suspend_buffers'))
      for lease in reversed(leases):
        if id(lease) not in seen:
          seen.add(id(lease));lease.suspend_buffers()
      for lease in reversed(self.native_metadata_plans):
        if hasattr(lease,'close'):lease.close()
      for program in reversed(tuple(self.programs.values())):
        for executable in (program.steady,program.initialize):
          if executable is not None:
            executable.close()
      self.programs.clear();self.variants.clear();self.metadata_programs.clear()
      self.native_metadata_plans.clear();self._scoped_native.clear();self._invariants.clear()
      if self.memory_program is not None:self.memory_program.close()
      self.memory_program=None;self.resource_program=None
      self._metadata_prototypes=None;self.framework_budget_lease=None
      self._managed_framework_budget=None
      self._framework_windows=None
      self._phased_framework_budget=None
      self._prepare_resident_state=None
      self._phase_agree = None
      self._phase_transports = ()
      self._closed=True
    finally:
      if acquired:self._invocation_lock.release()

  @contextmanager
  def _metadata_trace_context(self, workspace_requests):
    from vecops.graph._metadata import metadata_mode
    with torch.compiler.set_stance('force_eager'), metadata_mode() as mode:
      with self.policy.execution_context(), workspace_requests:
        yield mode

  def prepare_metadata_model(self, model, example, *, regions=None):
    """Record a model or restore its verified templates, then bind storage."""
    import torch.distributed as dist
    from .metadata_regions import NativeWorkspaceRequests
    from vecops import _C
    # Weight packing may have used ordinary eager instances before the model
    # signature was known. Retire their fallback roots before joint admission.
    _C._clear_eager_workspace_cache()
    workspace_requests = NativeWorkspaceRequests()
    self.metadata_frontend_reused = regions is not None
    self.metadata_region_variants = len(regions.regions) if regions is not None else 0
    started = time.perf_counter()
    self.preparation_mode = 'metadata'
    self.metadata_preparing = True
    self._native_thread = threading.get_ident()
    try:
      with torch.inference_mode():
        address_only = (self.policy.address_only_template_restore
            and self.template_cache is not None and regions is not None
            and (not dist.is_initialized() or str(dist.get_backend()).lower() == 'vecops')
            and regions.supports_address_only_restore())
        if address_only:
          workspace_requests, _ = regions.prepare(
              self, address_only_restore=True, restore_regions=self._prepare_restored_regions)
        else:
          with self._metadata_trace_context(workspace_requests) as mode:
            if regions is None:
              fake_example = tree_map(lambda x: mode.from_tensor(x) if isinstance(x,torch.Tensor) else x,example)
              result=model(fake_example)
              # Keep returned aliases alive through the final lifetime receipt.
              workspace_requests.framework.export()
            else:
              workspace_requests, _ = regions.prepare(self, restore_regions=self._prepare_restored_regions)
    except BaseException:
      self.close(_during_prepare=True)
      raise
    finally:
      self.metadata_preparing = False
    self.metadata_trace_seconds = time.perf_counter()-started
    started = time.perf_counter()
    with _without_dispatch_modes():
      self._bind_metadata_programs(workspace_requests)
    self.metadata_bind_seconds = time.perf_counter()-started
    self.prepare_seconds = self.metadata_trace_seconds+self.metadata_bind_seconds

  def _adopt_metadata_region(self, region):
    """Bind initializer/steady views recorded by the first model discovery."""
    from .metadata_regions import _TensorGeometry
    spec=region.spec
    static=tuple((i,x)for i,x in enumerate(region.leaves)if not isinstance(x,_TensorGeometry))
    metadata=region.tensor_metadata
    options=region.options
    borrow_outputs=options.get('borrow_outputs',False)
    native_pointwise=options.get('native_pointwise',True)
    cache_read_only=options.get('cache_read_only',False)
    initializer=options.get('initializer')
    auto_cache=options.get('auto_cache',False)
    variants=self.variants.get(region.name,())
    variant_name=region.name if not variants else f'{region.name}:variant-{len(variants)}'
    cache=self.template_cache
    cache_key=cache.key('metadata-v1:'+variant_name,spec,metadata,static,
        (borrow_outputs,native_pointwise,cache_read_only,self.native_donation,region.math_precision)
        + ((initializer,) if initializer is not None else ())
        + (('auto-cache-v1',) if auto_cache else ()))if cache else None
    if cache_key:cache.misses+=1
    program=_Program(id(region.owner),None,None,metadata,spec,static,None,
        region.seed_counts[0],region.seed_counts[1],calls=region.calls,
        borrow_outputs=borrow_outputs,native_pointwise=native_pointwise,cache_read_only=cache_read_only,
        shared_body=initializer is not None or region.auto_cache_split, auto_cache=auto_cache)
    program.logical_calls=region.logical_calls or self.logical_calls.get(region.name)
    self.programs[variant_name]=program
    self.variants.setdefault(region.name,[]).append(program)
    self.metadata_programs.append(dict(name=region.name,phase=getattr(region,'phase',None),program=program,
        captures=tuple(region.projections),owner=region.owner,cache_key=cache_key,cache_hit=False,
        options=dict(borrow_readonly_state=True,native_pointwise=native_pointwise,
            native_operators=options.get('native_operators'),borrow_outputs=borrow_outputs,
            native_donation=self.native_donation and native_pointwise)))
    self.captures+=2
    self.metadata_projection_regions+=1

  def _prepare_restored_regions(self, prepare, *, address_only=False):
    """Agree on template restore before any rank binds collective resources."""
    import torch.distributed as dist
    distributed = dist.is_initialized() and str(dist.get_backend()).lower() == 'vecops'
    if not distributed and not address_only:
      return prepare()
    from copy import copy

    previous_programs = self.programs.copy()
    previous_variants = {name: values.copy() for name, values in self.variants.items()}
    previous_entries = self.metadata_programs.copy()
    if self.template_cache is not None:
      previous_cache = copy(self.template_cache)
    self._restore_templates_only = True
    self._address_only_restore = address_only
    self._restore_source_inventory = {}
    try:
      try:
        with _without_dispatch_modes() if address_only else nullcontext():
          prepare(address_only=address_only)
      except _MetadataTemplateMiss:
        restored = False
      except OSError:
        if not address_only:
          raise
        restored = False
      else:
        restored = True
    finally:
      self._restore_templates_only = False
      self._address_only_restore = False
      self._restore_source_inventory = None
    if distributed:
      from vecops.distributed import backend
      restored = backend().preparation_consensus(restored)
    if restored:
      return

    self.programs = previous_programs
    self.variants = previous_variants
    self.metadata_programs = previous_entries
    if self.template_cache is not None:
      self.template_cache.hits = previous_cache.hits
      self.template_cache.misses = previous_cache.misses
      self.template_cache.loaded_entry = previous_cache.loaded_entry
      self.template_cache.reason = 'peer region template unavailable; rebuilding together'
    self._skip_metadata_template_load = True
    try:
      if not address_only:
        return prepare()
      from .metadata_regions import NativeWorkspaceRequests
      with self._metadata_trace_context(NativeWorkspaceRequests()):
        return prepare()
    finally:
      self._skip_metadata_template_load = False

  def _set_metadata_execution_count(self, region):
    """Attach discovery frequency to the exact owner/geometry variant."""
    if region.logical_calls is None:
      return
    from .metadata_regions import _TensorGeometry
    metadata=tuple((x.shape,x.strides,x.dtype,x.device,x.offset,x.storage_bytes)
        for x in region.leaves if isinstance(x,_TensorGeometry))
    static=tuple((i,x) for i,x in enumerate(region.leaves) if not isinstance(x,_TensorGeometry))
    matches=[program for program in self.variants.get(region.name,())
        if program.owner_id==id(region.owner) and program.metadata==metadata
        and program.spec==region.spec and program.static==static]
    if len(matches)!=1:
      raise ValueError('metadata execution-count variant contract changed')
    matches[0].logical_calls=region.logical_calls

  def _bind_metadata_programs(self,workspace_requests):
    try:
      return self._bind_metadata_programs_impl(workspace_requests)
    except BaseException as error:
      try:
        self.close(_during_prepare=True)
      except Exception as cleanup_error:
        error.add_note(f'model memory cleanup failed: {cleanup_error}')
      import traceback
      traceback.clear_frames(error.__traceback__)
      raise

  def _bind_metadata_programs_impl(self,workspace_requests):
    from dataclasses import replace
    from vecops import memory,planner
    from vecops.graph._metadata import (
        bind_projected_sources, is_template_prototype, resolve_projected_functions,
    )
    from vecops.graph._replay import _Ref
    from vecops.graph._preparation import BindingCohorts, preparation_phase

    cohorts = BindingCohorts(self.metadata_programs)
    graph_preparation, world = cohorts.root, cohorts.world
    default_transport = cohorts.backend
    consensus = default_transport.preparation_consensus if default_transport is not None else None
    capacity_failure = graph_preparation.capacity_failure if graph_preparation is not None else None
    prepare_resident_state, self._prepare_resident_state = self._prepare_resident_state, None
    runtime=memory.current_runtime() or memory.default_runtime()
    native=getattr(runtime,'native',runtime)
    view=native.view(native.current_scope())
    pools={pool.id:pool for pool in view.graph.pools if pool.id in view.allocatable_pools}
    from vecops.memory.torch import cpu_storage_arena, cpu_storage_pools
    managed_pools = cpu_storage_pools(runtime)
    managed_arena = cpu_storage_arena(runtime)
    framework_pool = self.policy.framework_pool()
    if managed_pools:
      if framework_pool is not None and framework_pool != managed_pools[0]:
        raise ValueError('the framework budget must use the installed CPU allocator preference')
      framework_pool = managed_pools[0]
    if framework_pool is None:
      if len(pools)!=1:
        raise ValueError('the session policy must name the pool budgeted for framework allocations')
      framework_pool=next(iter(pools))
    if framework_pool not in pools:
      raise ValueError('framework pool is outside the allocatable resource view')
    consumers=tuple(agent.id for agent in view.graph.agents
        if agent.id in view.executable_agents and 'host_load_store' in agent.capabilities)
    if not consumers:
      raise ValueError('CPU graph preparation requires an executable host_load_store agent')
    phase_order=tuple(getattr(workspace_requests,'phase_order',()))
    working_pools = self.policy.phase_working_pools(self.policy.working_pools(runtime, view),
        framework_pool, phase_order, tuple(entry['name'] for entry in self.metadata_programs))
    from torch._subclasses.fake_tensor import is_fake
    identities={};sources={};records=[]
    def identity(capture,storage_id,call):
      graph=capture._torch_execution_graph;tape=capture._torch_replay_tape
      original=graph.storages.get(storage_id)
      logical = call+'/'+storage_id
      if original is None or not (original.external or original.persistent or
          any(graph.tensors[key].escapes for key in original.tensors)):
        return logical
      # The first logical occurrence names the root in both a live capture
      # and a restored template. Process-local receipts establish aliasing
      # across occurrences and never become the root's persistent name.
      logical = 'storage:'+logical
      for tensor_id in original.tensors:
        value=tape.tensors.get(tensor_id)
        if value is None:continue
        raw=value.untyped_storage()
        source=getattr(capture,'_metadata_sources',{}).get(raw._cdata)
        if source is None and not (is_fake(value) or is_template_prototype(value)):source=value
        if source is None:source=getattr(value,'constant',None)
        canonical=source.untyped_storage() if source is not None else raw
        result=identities.setdefault(canonical._cdata,logical)
        if source is not None:sources[result]=source
        return result
      origin=getattr(tape,'produced_storage_receipts',{}).get(storage_id)
      # Historical addresses and restored-template synthetic spans are not
      # allocation identities. Require a live weak StorageImpl receipt.
      if origin is not None and not origin.weak.expired():
        for tensor_id in original.tensors:
          span=tape.tensor_spans.get(tensor_id)
          if span is not None and (token:=span[0]>>64) and origin.begin==token<<64:
            return identities.setdefault(token,logical)
      return logical
    from vecops import _C
    executables = _C._GraphExecutables()
    from .template_cache import RegionIndex
    region_index = RegionIndex(self.template_cache) if self.template_cache is not None else None
    for number,entry in enumerate(self.metadata_programs):
      scope = cohorts.site(entry)
      for stage,capture in zip(('initialize','steady'),entry['captures']):
        resolve_projected_functions(capture)
        tape=capture._torch_replay_tape
        if getattr(tape,'_collective_relocations',None):
          from vecops.distributed._template import rebind
          rebind(tape,capture._torch_execution_graph)
        capture._logical_recipe_enabled=bool(
            self.template_cache is not None and entry.get('cache_key'))
        capture._persist_pointwise_recipe = capture._logical_recipe_enabled
        if capture._logical_recipe_enabled and not entry.get('cache_hit'):
          capture._region_index = region_index
        call='region:'+str(number)+':'+stage
        preparation = None if scope is None else scope.at(stage)
        plan=capture.prepare_torch(_preparation=preparation,_executables=executables,**entry['options'])
        requirements=plan.memory_requirements(allowed_pools=working_pools,consumers=consumers)
        # Private native workspace has no Tensor storage to link across
        # calls. Let ProgramCall supply its default call-local identity.
        original_storages=capture._torch_execution_graph.storages
        bindings={req.id:identity(capture,req.id,call) for req in requirements
                  if req.id in original_storages or not req.allocated}
        # All graph input/storage identities, including unowned framework outputs,
        # participate in cross-call alias linking and VA prototype construction.
        for storage_id in plan.execution.storages:
          if storage_id not in bindings:
            bindings[storage_id]=identity(capture,storage_id,call)
        records.append(dict(entry=entry,stage=stage,capture=capture,plan=plan,call=call,
                            bindings=bindings,requirements=requirements,preparation=preparation,
                            transport_storages=plan.communication_storages()))
    # Initializer/steady cache and input aliases are an explicit frontend
    # contract, including restored templates whose spans are synthetic offsets.
    cache_scopes = []
    for initial,steady in zip(records[::2],records[1::2]):
      initial_tape=initial['capture']._torch_replay_tape
      steady_tape=steady['capture']._torch_replay_tape
      initial_args,_=tree_unflatten(initial_tape.input_refs,initial_tape.input_spec)
      steady_args,_=tree_unflatten(steady_tape.input_refs,steady_tape.input_spec)
      result,cache_refs=tree_unflatten(initial_tape.output_leaves,initial_tape.output_spec)
      pairs=list(zip(initial_args[0],steady_args[0]))+list(zip(cache_refs,steady_args[1]))
      pairs.append((initial_args[-1],steady_args[-1]))
      if len(initial_args[0])!=len(steady_args[0]) or len(cache_refs)!=len(steady_args[1]):
        raise ValueError('initializer/steady symbolic input contract changed')
      for source,target in pairs:
        if not isinstance(source,_Ref) or not isinstance(target,_Ref):
          raise ValueError('initializer/steady cache contract requires tensor references')
        source_storage=initial['plan'].execution.tensors[source.id].storage_id
        target_storage=steady['plan'].execution.tensors[target.id].storage_id
        steady['bindings'][target_storage]=initial['bindings'][source_storage]
      entry = initial['entry']
      if self.policy.phase_local_cache(entry['name'], entry.get('phase')):
        # This opt-in covers initializer cache outputs only. Ordinary graph
        # outputs can be held by uncaptured code or returned to the caller.
        initial_execution = initial['plan'].execution
        steady_execution = steady['plan'].execution
        initial_boundary = (*tree_flatten(result)[0], *initial_tape.input_refs)
        excluded = {
            initial['bindings'][initial_execution.tensors[ref.id].storage_id]
            for ref in initial_boundary if isinstance(ref, _Ref)
        }
        excluded.update(
            steady['bindings'][steady_execution.tensors[ref.id].storage_id]
            for ref in steady_tape.output_leaves if isinstance(ref, _Ref)
        )
        cache_ids = {
            initial['bindings'][initial_execution.tensors[ref.id].storage_id]
            for ref in cache_refs if isinstance(ref, _Ref)
        }
        # initializer-only values have no public result lifetime. Carry
        # their actual steady traffic and liveness into the same placement
        # problem as scratch, instead of allocating them on first execution.
        if entry['program'].shared_body and entry['program'].cache_read_only:
          candidates = cache_ids - excluded
          for record in (initial, steady):
            candidates.difference_update(record['bindings'][key] for key in record['transport_storages'])
          local = {storage for storage, key in initial['bindings'].items() if key in candidates}
          plan = initial['plan']
          moved = {req.id for req in plan.own_cache_factories(local)}
          if moved:
            requirements = plan.memory_requirements(allowed_pools=working_pools, consumers=consumers)
            # Preserve the allocator's locality preference when taking ownership.
            # The runtime is still free to spill within the original grant.
            initial['requirements'] = tuple(
                replace(req, preferred_pools=(framework_pool,))
                if (req.id in moved and framework_pool in req.allowed_pools
                    and not req.preferred_pools and not req.placement_hints) else req
                for req in requirements)
        owned_ids = {
            initial['bindings'][req.id] for req in initial['requirements']
            if req.external_role == 'output' and req.allocated and req.id in initial['bindings']
            and not req.export_to and req.sharing_contract is None
        }
        cache_scopes.append((initial, steady, (cache_ids & owned_ids) - excluded))
    from ._slots import canonicalize_slots
    slots = canonicalize_slots(records, sources)
    cache_scopes = [(first, body, {slots.get(key, key) for key in groups})
                    for first, body, groups in cache_scopes]
    if len(set(phase_order))!=len(phase_order):
      raise ValueError('model memory phases require unique ordered identifiers')
    phase_enabled=bool(phase_order) and all(record['entry'].get('phase') in phase_order for record in records)
    phase_local_ids = set()
    phase_buffer_pools = {}
    phase_output_uses = {}
    if phase_enabled:
      for initial, steady, ids in cache_scopes:
        phase = initial['entry']['phase']
        other_records = [record for record in records if record is not initial and record is not steady]
        if any(record['entry']['phase'] == phase for record in other_records):
          # Interleaved variants need a joint cache liveness proof.
          continue
        for record in (initial, steady):
          ids.difference_update(record['bindings'][key] for key in record['transport_storages'])
        for record in other_records:
          ids.difference_update(record['bindings'].values())
        phase_local_ids.update(ids)
        for req in initial['requirements']:
          identity = initial['bindings'].get(req.id)
          if identity in ids and req.allocated:
            required = tuple(self.policy.phase_local_cache_pools(
                initial['entry']['name'], phase, req, framework_pool))
            if required:
              allowed = tuple(pool for pool in required if pool in req.allowed_pools)
              if not allowed:
                raise ValueError('phase-local cache has no feasible requested pool')
              phase_buffer_pools[identity] = allowed
      for record in records:
        if record['stage'] != 'steady' or record['plan'].communication_providers():
          continue
        entry = record['entry']
        phase = entry['phase']
        span = self.policy.phase_output_span(entry['name'], phase, framework_pool)
        scoped_count = 0
        for req in record['requirements']:
          if (req.external_role != 'output' or not req.allocated or req.export_to
              or req.sharing_contract is not None or req.independent_mapping):
            continue
          identity = record['bindings'][req.id]
          last_phase = phase
          if span is None:
            if (not self.policy.phase_local_output(entry['name'], phase, req)
                or any(identity in other['bindings'].values()
                       for other in records if other is not record)):
              continue
          else:
            last_phase, requested_pools = span
            if last_phase not in phase_order or phase_order.index(last_phase) < phase_order.index(phase):
              raise ValueError('scoped output ends before its producer or outside the phase order')
            if requested_pools:
              allowed = tuple(pool for pool in requested_pools if pool in req.allowed_pools)
              if not allowed:
                raise ValueError('scoped output has no feasible requested pool')
              phase_buffer_pools[identity] = allowed
            scoped_count += 1
          phase_local_ids.add(identity)
          # A borrowed use at the final eager consumer holds this slot across
          # intervening phases. Linked captured consumers contribute their own uses.
          uses = phase_output_uses.setdefault(last_phase, {})
          slot = str(len(uses))
          uses[slot] = (identity, planner.BufferRequirement(
              id=slot, bytes=req.bytes, boundary='external', external_role='input',
              ownership='borrowed', alignment=req.alignment))
        if span is not None and scoped_count != 1:
          raise ValueError('scoped output region must have exactly one owned private output')
    elif any(self.policy.phase_output_span(record['entry']['name'],
             record['entry'].get('phase'), framework_pool) is not None for record in records):
      raise ValueError('scoped outputs require an ordered model memory phase schedule')
    # The seed is an explicit mutable input, owned by this model's resource plan.
    seed_ids=set()
    for record in records:
      tape=record['capture']._torch_replay_tape
      tensor_refs=[ref for ref in tape.input_refs if isinstance(ref,_Ref)]
      if tensor_refs:
        seed_id=record['plan'].execution.tensors[tensor_refs[-1].id].storage_id
        seed_ids.add(record['bindings'][seed_id])
    from vecops.planner.framework_budget import framework_call_requirements
    programs={};calls=[];framework=[];framework_phases=[];cursor=0
    for record in records:
      call=record['call'];plan=record['plan'];entry=record['entry']
      requirements = []
      for req in record['requirements']:
        identity = record['bindings'].get(req.id)
        if identity in seed_ids:
          req = replace(req, ownership='runtime_owned', retained=True)
        elif identity in phase_local_ids:
          allowed = phase_buffer_pools.get(identity, req.allowed_pools)
          # The recorded use governs liveness. Backing still follows the
          # ordinary planner, including stripes when one bank cannot fit.
          req = replace(req, retained=False, allowed_pools=allowed)
        elif req.external_role == 'output' and req.allocated:
          req = replace(req, retained=True)
        requirements.append(req)
      requirements = tuple(requirements)
      programs[call]=requirements
      repeats=(max(1,(entry['program'].logical_calls or entry['program'].calls)
                   - (0 if entry['program'].shared_body else 1))
               if record['stage']=='steady' else 1)
      # Build membership once per record; preserve the binding iteration order.
      requirement_ids={req.id for req in requirements}
      calls.append(planner.ProgramCall(call,call,bindings={key:value for key,value in record['bindings'].items()
          if key in requirement_ids},repeat_count=repeats))
      duration=max((end for req in requirements+plan.framework_requirements for _begin,end in req.lifetimes),default=1)
      framework_call = framework_call_requirements(
          plan.framework_requirements, record['bindings'], call=call, begin=cursor,
          duration=duration, repeats=repeats,
          asynchronous=record['transport_storages'])
      framework.extend(framework_call)
      framework_phases.extend([entry.get('phase')] * len(framework_call))
      cursor+=duration*repeats
    eager=workspace_requests.describe()
    from vecops.planner.compiler import ScopedNativeLease,call_time_domains
    self._phase_order=phase_order if phase_enabled else ()
    phase_ranges={}
    if phase_enabled:
      for record in records:
        record['entry']['program'].memory_phase=record['entry']['phase']
      # Empty anchors give phases with only eager calls a real liveness domain.
      # Captured variants keep their model order within each explicit phase.
      programs['model-phase-anchor']=()
      by_call={record['call']:record['entry']['phase'] for record in records}
      ordered=[]
      for index,phase in enumerate(phase_order):
        ordered.append(planner.ProgramCall('model-phase:'+str(index),'model-phase-anchor'))
        ordered.extend(call for call in calls if by_call[call.id]==phase)
        if uses := phase_output_uses.get(phase):
          consumer = 'model-phase-outputs:'+str(index)
          programs[consumer] = tuple(req for _, req in uses.values())
          ordered.append(planner.ProgramCall(consumer, consumer,
              bindings={slot: identity for slot, (identity, _) in uses.items()}))
          by_call[consumer] = phase
      calls=ordered
      domains=call_time_domains(programs,calls,serialized=True)
      for index,phase in enumerate(phase_order):
        begin,end=domains['model-phase:'+str(index)]
        for call in calls:
          if by_call.get(call.id)==phase:end=max(end,domains[call.id][1])
        phase_ranges[phase]=(begin,end)
    eager_requirements=[]
    scoped=[]
    for index,lease in enumerate(eager):
      prefix='eager:'+str(index)
      phases=tuple(getattr(lease,'model_phases',()))
      if phases and phase_enabled:
        if any(phase not in phase_ranges for phase in phases):
          raise ValueError('native lease references an unknown model memory phase')
        first=min(phase_order.index(phase) for phase in phases)
        last=max(phase_order.index(phase) for phase in phases)
        scope=ScopedNativeLease(lease,prefix=prefix,
            lifetime=(phase_ranges[phase_order[first]][0],phase_ranges[phase_order[last]][1]),
            allowed_pools=working_pools,consumers=consumers,
            execution_count=getattr(lease,'model_calls',1))
        eager_requirements.extend(scope.requirements())
        scoped.append((scope,first,last))
      else:
        # No activation/stop ordering proof: preserve the whole-model state.
        eager_requirements.extend(replace(req,retained=True) for req in planner.native_workspace_requirements(
            lease,prefix=prefix,allowed_pools=working_pools,consumers=consumers,
            execution_count=getattr(lease,'model_calls',1)))
    self._scoped_native=scoped
    from vecops.planner.compiler import framework_budget_recipe
    budget_recipe=framework_budget_recipe(framework,pools[framework_pool],participant=native.participant,
        native_module=memory.native)
    observer=getattr(workspace_requests,'framework',None)
    eager_framework=observer.requirements() if observer is not None else ()
    eager_budget=framework_budget_recipe(eager_framework,pools[framework_pool],participant=native.participant,
        native_module=memory.native)
    # These independent clocks have no interleaving proof. Sum their observed
    # peaks, not all allocations, to conservatively admit their possible overlap.
    eager_backings=list(eager_budget.backings)
    for request in eager_backings:request.id='uncaptured-framework-budget'
    self._framework_budget_components={
        'captured_peak_bytes':sum(request.bytes for request in budget_recipe.backings),
        'uncaptured_peak_bytes':sum(request.bytes for request in eager_backings),
        'combination':'sum of peaks (conservative overlap)'}
    budget_recipe.backings=list(budget_recipe.backings)+eager_backings
    if phase_enabled and observer is not None:
      from vecops.planner.framework_budget import framework_phase_recipe
      combined=framework_phase_recipe(framework,framework_phases,observer,phase_order,
          pools[framework_pool],participant=native.participant)
      if combined is not None:
        budget_recipe,bound=combined
        self._framework_budget_components.update(
            combination='maximum of phase bounds (synchronous frontend clock)',
            joint_bound=bound)
    framework_pools = managed_pools or self.policy.framework_pools(runtime, framework_pool)
    self._framework_budget_components['eligible_pools']=list(framework_pools)
    # Own metadata leases before either admission can fail. Cleanup must not
    # depend on collection of a traceback retaining preparation locals.
    self.native_metadata_plans=eager
    contract = self._runtime_contract or self.policy.runtime_contract()
    compiler=planner.GraphMemoryCompiler(native,view,native.snapshot(view),native_module=memory.native,
        preferred_alignment_bytes=contract.buffer_alignment, release_idle=self.release_idle,
        previous=self.previous_layout)
    compiler.reclaim_scratch = self.reclaim_scratch
    # Placement-aware communication can add publication/relay roots. Close that
    # cold resource fixed point before graph capacity is admitted or mapped.
    from vecops.graph._resources import GraphMemoryPreparation
    communication_storages = set()
    unresolved_communication_state = False
    def observe_placements(references):
      nonlocal unresolved_communication_state
      communication_storages.clear()
      unresolved_communication_state = False
      if prepare_resident_state is None:
        return
      for record, referenced in zip(records, references, strict=True):
        if referenced is None:
          unresolved_communication_state = True
          continue
        capture = record['capture']
        tape = capture._torch_replay_tape
        storage_sources = getattr(capture, '_metadata_sources', {})
        for storage_id in referenced:
          storage = record['plan'].execution.storages[storage_id]
          if not (storage.persistent or storage.external):
            continue
          source = sources.get(record['bindings'][storage_id])
          found = source is not None
          if found:
            communication_storages.add(source.untyped_storage()._cdata)
          for tensor_id in storage.tensors:
            value = tape.tensors.get(tensor_id)
            if value is not None:
              if is_fake(value) or is_template_prototype(value):
                value = storage_sources.get(value.untyped_storage()._cdata)
              if value is not None:
                found = True
                communication_storages.add(value.untyped_storage()._cdata)
          if storage.persistent and not found:
            unresolved_communication_state = True
    # The default-group coordinator spans all model participants, including
    # graphs whose individual communication providers use smaller subgroups.
    preparation = GraphMemoryPreparation(compiler,
        ((record['call'], record['plan']) for record in records), programs, calls,
        consumers=consumers, working_pools=working_pools,
        providers=(default_transport,) if default_transport is not None else (),
        cohort=world, consensus=consensus, observe_placements=observe_placements)
    prepared = preparation.admit(scoped_requirements=eager_requirements,
        layout_cache=compiler.model_layout_cache(self.template_cache))
    self._layout_counts = dict(compiler.query_counts)
    self._layout_events = tuple(compiler.layout_events)
    resource_program=prepared.program
    self.memory_program,self.resource_program=prepared,resource_program
    # Native placement is admitted first. Prefer the whole-invocation
    # reservation while it fits, then try proved windows under pressure.
    framework_peak = sum(request.bytes for request in budget_recipe.backings)
    windows = self._framework_budget_components.get('joint_bound', {}).get('windows', ())
    windows_available = bool(managed_arena is not None and windows
                             and all(row['new_allocation_bytes'] is not None for row in windows))
    if consensus is not None:
      windows_available = consensus(windows_available)
    if graph_preparation is not None:
      from vecops.distributed._control import for_backend
      control = for_backend(default_transport)
      checkpoints = tuple(self.policy.framework_phase_checkpoints)
      local_order = tuple(phase for phase in self._phase_order if phase in checkpoints)
      if control.agree(('model checkpoints', checkpoints), local_order == checkpoints):
        self._checkpoints = checkpoints
      self._phase_agree = control.agree
    if windows_available:
      self._framework_windows = _PhasedFrameworkArenaBudget(
          native, view, managed_arena, framework_pools, windows, [],
          checkpoints=self._checkpoints, consensus=self._phase_agree, capacity_failure=capacity_failure)
    demand_available = windows_available or (managed_arena is not None if consensus is None
                                              else consensus(managed_arena is not None))
    admission = _admit_framework_budget(
        lambda: _reserve_framework_budget(native, view, managed_arena, framework_pools,
            framework_peak, local_only=demand_available),
        fallback_available=demand_available, consensus=consensus, capacity_failure=capacity_failure)
    if admission is None:
      framework_budget_bytes = framework_peak
      if windows_available:
        framework_budget_bytes = max(row['new_allocation_bytes'] for row in windows)
        self._framework_budget_components['preflight_intervals'] = [
            dict(checkpoint=name, incremental_bytes=demand)
            for name, demand in self._framework_windows.preflight().items()]
        self._record_framework_windows()
      else:
        self._framework_budget_components['admission'] = 'on demand'
    else:
      budget_lease, budget_recipe = admission
      del admission
      self._framework_budget_components['reserved_by_pool'] = _reserved_by_pool(budget_recipe)
      framework_budget_bytes = sum(request.bytes for request in budget_recipe.backings)
      if managed_arena is not None:
        self._managed_framework_budget = _FrameworkArenaBudget(
            native, view, managed_arena, framework_pools, framework_peak, budget_recipe, budget_lease,
            consensus=consensus if demand_available else None,
            capacity_failure=capacity_failure if demand_available else None)
      else:
        self.framework_budget_lease = budget_lease
    if prepare_resident_state is not None:
      state_error = None
      try:
        if not unresolved_communication_state:
          relocated = prepare_resident_state(communication_storages, sources.values())
          if relocated:
            _rebind_resident_views(records, sources, relocated)
      except Exception as error:
        state_error = error
      if consensus is not None and not consensus(state_error is None):
        raise state_error if state_error is not None else RuntimeError('peer resident state binding failed')
      if state_error is not None:
        raise state_error
    with preparation_phase(graph_preparation, 'metadata-prototypes'):
      prototypes=_AddressPrototypes(native,view,pools[framework_pool],prepared,{})
      # Reserve repeated graph argument/output prototypes in disjoint slices.
      # The first reference still determines each unbound storage's byte extent.
      prototype_sizes = {}
      for record in records:
        execution = record['plan'].execution
        tape = record['capture']._torch_replay_tape
        inputs = (ref for _, ref in zip(tape.input_leaves, tape.input_refs))
        for ref in chain(inputs, tape.output_leaves):
          if isinstance(ref, _Ref):
            storage_id = execution.tensors[ref.id].storage_id
            key = record['bindings'][storage_id]
            prototype_sizes.setdefault(key, execution.storages[storage_id].bytes)
      prototypes.reserve_unbound(prototype_sizes, sources)
      external={}
      def tensor(record,tensor_id):
        info=record['plan'].execution.tensors[tensor_id]
        key=record['bindings'][info.storage_id]
        result=prototypes.tensor(key,info.metadata,record['plan'].execution.storages[info.storage_id].bytes,
            source=sources.get(key))
        if key in resource_program.bindings and resource_program.bindings[key].external is not None:
          external[key]=result
        return result
      for record in records:
        tape=record['capture']._torch_replay_tape
        leaves=[tensor(record,ref.id) if isinstance(ref,_Ref) else value
                for value,ref in zip(tape.input_leaves,tape.input_refs)]
        arguments,keywords=tree_unflatten(leaves,tape.input_spec)
        bind_projected_sources(record['capture'],arguments)
        record['plan'].bind_metadata(arguments,keywords)
        output=tree_unflatten([tensor(record,ref.id) if isinstance(ref,_Ref) else ref
                              for ref in tape.output_leaves],tape.output_spec)
        tape.resource_output_prototypes=output
        record['arguments'],record['output']=arguments,output
        entry=record['entry'];cache=self.template_cache
        if cache is not None and entry.get('cache_key') and not entry.get('cache_hit'):
          from vecops.graph._template import export_capture,TemplateUnsupported
          try:
            record['template']=export_capture(record['capture'],entry['owner'],arguments)
            record['template']['pointwise_recipe']=getattr(record['capture'],'_pointwise_recipe',None)
          except (TemplateUnsupported,ValueError,KeyError) as error:
            cache.reason='metadata template bypassed: '+str(error)

      pending_external={}
      for record in records:
        for req in record['requirements']:
          if req.allocated:
            continue
          key=record['bindings'][req.id]
          if key in resource_program.bindings and resource_program.bindings[key].external is not None and key not in external:
            storage=record['plan'].execution.storages[req.id]
            pending_external.setdefault(key,(record,storage))
      prototypes.reserve_unbound({key:storage.bytes for key,(_record,storage) in pending_external.items()},sources)
      for record,storage in pending_external.values():
        tensor(record,storage.tensors[0])
    # Both native and framework capacity are now admitted. Acquire and map
    # graph roots using their accepted reservations.
    preparation.materialize(prepared, external=external)
    with preparation_phase(graph_preparation, 'eager-bindings'):
      scoped_ids={id(scope.lease) for scope,_first,_last in scoped}
      for index,lease in enumerate(eager):
        if id(lease) not in scoped_ids:
          planner.activate_native_buffers(lease,prepared,prefix='eager:'+str(index))
    for record in records:
      capture=record['capture']
      capture._executor_recipe_enabled=bool(
          self.template_cache is not None and record['entry'].get('cache_key'))
      executable=record['plan'].compile(runtime=native,view=view,memory_program=prepared,
                                        memory_call=record['call'],_preparation=record['preparation'])
      _dump_graph(record['call'], record['stage'], executable)
      program=record['entry']['program']
      if record['stage']=='initialize':
        program.initialize=executable
        program.seed_input=record['arguments'][-1]
        tensors=record['arguments'][0]
        program.metadata=tuple((tuple(x.shape),tuple(x.stride()),x.dtype,x.device,
            x.storage_offset(),x.untyped_storage().nbytes())for x in tensors)
      else:
        program.steady=executable
      program.values=None
    from vecops._build_session import current_build_session
    if session := current_build_session():
      session.events.append(dict(kind='graph-recipe-restore', regions=[
          dict(name=record['entry']['name'], stage=record['stage'],
               template_hit=record['entry'].get('cache_hit', False),
               stage_lookup=getattr(record['capture'], '_stage_lookup', 'parent' if record['entry'].get('cache_hit') else 'disabled'),
               stage_reason=getattr(record['capture'], '_stage_reason', None),
               slot_hit=getattr(record['capture'], '_slot_hit', None),
               ownership_hit=getattr(record['capture'], '_ownership_hit', None),
               stage_hit=getattr(record['capture'], '_stage_hit', False),
               pointwise=getattr(record['capture'], '_pointwise_restore', None),
               logical_hit=getattr(record['capture'], '_logical_recipe_hit', None),
               executor_hit=getattr(record['capture'], '_executor_recipe_hit', None),
               executor_reason=getattr(record['capture'], '_executor_recipe_reason', None),
               executor_packet_present=getattr(record['capture'], '_executor_recipe', None) is not None)
          for record in records]))
    if self.template_cache is not None:
      from vecops.graph._template import export_output_layout,TemplateUnsupported
      published = []
      for initial,steady in zip(records[::2],records[1::2]):
        entry=initial['entry']
        parent=entry.get('recipe_parent')
        if parent is not None:
          captures=(initial['capture'],steady['capture'])
          if any(getattr(capture,'_'+kind+'_recipe_hit',None) is False
                 and getattr(capture,'_'+kind+'_recipe',None) is not None
                 for capture in captures for kind in ('pointwise','executor','logical')):
            self.template_cache.save_recipes(parent, {
                stage:{kind:getattr(capture,'_'+kind+'_recipe',None)
                       for kind in ('pointwise','executor','logical')}
                for stage,capture in zip(('initialize','steady'),captures)})
        if 'template' not in initial or 'template' not in steady:continue
        for record in (initial,steady):
          record['template']['program_digest']=record['capture']._program_digest
          record['template']['stage_key']=getattr(record['capture'], '_stage_key', None)
          hints=getattr(record['capture'],'_executor_recipe',None)
          if hints is not None:
            record['template']['executor_recipe']=hints
          logical=getattr(record['capture'],'_logical_recipe',None)
          if logical is not None:
            record['template']['logical_recipe']=logical
        program=entry['program']
        try:
          saved = self.template_cache.save(entry['cache_key'],dict(metadata_version=2,
              initialize=initial['template'],steady=steady['template'],
              initialize_output=export_output_layout(initial['output'],entry['owner'],initial['arguments']),
              initial_seed_count=program.initial_seed_count,steady_seed_count=program.steady_seed_count,
              shared_body=program.shared_body))
          if saved:
            published.append(saved)
            for record in (initial, steady):
              region_index.publish(saved, record['stage'], record['template'])
        except (TemplateUnsupported,ValueError,KeyError) as error:
          self.template_cache.reason='metadata template bypassed: '+str(error)
      if (self.metadata_projection_regions and len(published)*2 == len(records)
          and getattr(self.template_cache,'projected',False)):
        self.template_cache.publish_regions(published)
    self.resource_program,self.memory_program=resource_program,prepared
    self._framework_budget_bytes=framework_budget_bytes
    self._metadata_prototypes=prototypes
    self.native_metadata_plans=eager
    self._phase_transports = cohorts.transports()
    self.metadata_programs.clear()

  def _metadata_call(self, name, owner, function, args, kwargs, *, native_operators,
                     borrow_outputs, native_pointwise, cache_read_only, initializer=None,
                     auto_cache=False, invariant_args=()):
    from vecops.graph import GraphCapture
    from .metadata_regions import current_phase
    phase=current_phase()
    leaves,spec = tree_flatten((args,kwargs))
    tensors = tuple(x for x in leaves if isinstance(x,torch.Tensor))
    static = tuple((i,x) for i,x in enumerate(leaves) if not isinstance(x,torch.Tensor))
    metadata = tuple((tuple(x.shape),tuple(x.stride()),x.dtype,x.device,
                      x.storage_offset(),x.untyped_storage().nbytes())for x in tensors)
    variants = self.variants.get(name,())
    for entry in self.metadata_programs:
      p = entry['program']
      if entry['name']==name and p.owner_id==id(owner) and p.metadata==metadata and p.spec==spec and p.static==static:
        if p.auto_cache != auto_cache or (not auto_cache and p.shared_body != (initializer is not None)):
          raise ValueError('prepared graph initializer contract changed')
        p.calls += 1
        if entry.get('phase')!=phase:entry['phase']=None
        return entry['result']
    positional,keywords = tree_unflatten(leaves,spec)
    seed = torch.empty((1,),dtype=torch.int64, device='cpu')
    prototype_storage = None
    if self._address_only_restore:
      from ._metadata import template_prototype_storage
      prototype_storage = template_prototype_storage
      seed = seed.set_(prototype_storage(seed.element_size()), 0, (1,), (1,))
    variant_name = name if not variants else f'{name}:variant-{len(variants)}'
    cache = self.template_cache
    cache_key = cache.key('metadata-v1:'+variant_name,spec,metadata,static,
        (borrow_outputs,native_pointwise,cache_read_only,self.native_donation,
         torch.get_float32_matmul_precision()) + ((initializer,) if initializer is not None else ())
        + (('auto-cache-v1',) if auto_cache else ())) if cache else None
    payload = cache.load_region(cache_key) if cache_key and not self._skip_metadata_template_load else None
    if cache_key and self._skip_metadata_template_load:
      cache.misses += 1
    if payload is not None:
      from vecops.graph import _template
      parent = getattr(cache, 'loaded_entry', None)
      if parent is not None and parent[0] != cache_key:
        parent = None
      try:
        if payload['metadata_version'] != 2:
          raise ValueError('unsupported metadata template version')
        shared_body = payload.get('shared_body',False)
        if not auto_cache and shared_body != (initializer is not None):
          raise ValueError('prepared graph initializer contract changed')
        initial,steady = GraphCapture(variant_name+':initialize'),GraphCapture(variant_name+':steady')
        inventory = getattr(self, '_restore_source_inventory', None)
        restore = _template._metadata_restorer(owner, inventory=inventory)
        restore_options = dict(bind_sources=True)
        if prototype_storage is not None:
          restore_options['prototype_storage'] = prototype_storage
        result,values = restore(initial,payload['initialize'],args=(tensors,seed),
            output_layout=payload['initialize_output'],**restore_options)
        body_result=restore(steady,payload['steady'],args=(tensors,values,seed),
            return_outputs=shared_body,**restore_options)
        if shared_body:result=body_result
        # The metadata restorer constructs only symbolic tapes. Restore the
        # optional lowering hints alongside the initializer/steady contract;
        # compile_torch independently validates them before local rebinding.
        recipes = cache.load_recipes(parent) if parent is not None else {}
        for stage,capture in (('initialize',initial),('steady',steady)):
          overrides = recipes.get(stage, {})
          if parent is not None:
            capture._program_digest = payload[stage]['program_digest']
            capture._stage_key = payload[stage]['stage_key']
          for kind in ('pointwise','executor','logical'):
            field = kind + '_recipe'
            setattr(capture, '_'+field, overrides.get(kind, payload[stage].get(field)))
      except (ValueError,KeyError,TypeError,AttributeError) as error:
        cache.reason = 'metadata template rejected: ' + str(error)
        cache.misses += 1
      else:
        p = _Program(id(owner),None,None,metadata,spec,static,None,
            payload['initial_seed_count'],payload['steady_seed_count'],calls=1,
            borrow_outputs=borrow_outputs,native_pointwise=native_pointwise,cache_read_only=cache_read_only,
            shared_body=shared_body,auto_cache=auto_cache)
        p.logical_calls = self.logical_calls.get(name)
        self.programs[variant_name] = p
        self.variants.setdefault(name,[]).append(p)
        self.metadata_programs.append(dict(name=name,phase=phase,program=p,tensors=tensors,result=result,
            captures=(initial,steady),owner=owner,cache_key=cache_key,cache_hit=True,
            recipe_parent=parent,
            options=dict(borrow_readonly_state=True,native_pointwise=native_pointwise,
                native_operators=native_operators,borrow_outputs=borrow_outputs,
                native_donation=self.native_donation and native_pointwise)))
        cache.hits += 1
        return result
    if self._restore_templates_only:
      raise _MetadataTemplateMiss(name)
    def invoke():
      return function(*positional,**keywords)
    def cold(flat,seed):
      self.recording_seed,self.recording_seed_count = seed,0
      try:
        if initializer is not None:
          return None,getattr(owner,initializer)(*positional,**keywords)
        result = invoke()
        return result,self.policy.cached_tensors(owner,excluded=(*tensors,seed))
      finally:
        self.recording_seed = None
    steady = None
    shared_body = initializer is not None
    if auto_cache:
      from vecops.graph._metadata import MetadataRegionProjection
      from vecops.graph.torch import register_inputs, register_module_state
      from torch._guards import detect_fake_mode

      def cache_invariants():
        if self.recording_seed_count:
          return None
        return tuple(value for index in invariant_args for value in tree_flatten(args[index])[0]
                     if isinstance(value, torch.Tensor))

      values = ()
      def record_initial():
        nonlocal values
        result, values = cold(tensors, seed)
        return result

      captured = GraphCapture(variant_name)
      with captured:
        register_inputs(captured, ((tensors, seed), {}))
        register_module_state(captured,owner,fake_mode=detect_fake_mode())
        projection = MetadataRegionProjection(captured,owner,(tensors,seed),name=variant_name)
        try:
          result, split = projection.record_call(record_initial, cache_invariants=cache_invariants)
          if split is None:
            projection.name += ':initialize'
            initial = projection.finish((result,values))
          else:
            values, initial, steady = split
            shared_body = True
        except BaseException:
          projection.abort()
          raise
    else:
      initial = GraphCapture(variant_name+':initialize')
      result,values = initial.capture_torch_metadata(_CaptureCall(owner,cold),tensors,seed)
    initial_seed_count = self.recording_seed_count
    def warm(flat,slots,seed):
      self.recording_seed,self.recording_seed_count = seed,0
      try:
        if initializer is not None:
          return function(*positional,cache_values=slots,**keywords)
        return invoke()
      finally:
        self.recording_seed = None
    if steady is None:
      steady = GraphCapture(variant_name+':steady')
      body_result=steady.capture_torch_metadata(_CaptureCall(owner,warm),tensors,values,seed)
      if initializer is not None:result=body_result
    p = _Program(id(owner),None,None,metadata,spec,static,None,initial_seed_count,
                 self.recording_seed_count,calls=1,borrow_outputs=borrow_outputs,
                 native_pointwise=native_pointwise,cache_read_only=cache_read_only,
                 shared_body=shared_body,auto_cache=auto_cache)
    p.logical_calls = self.logical_calls.get(name)
    self.programs[variant_name] = p
    self.variants.setdefault(name,[]).append(p)
    self.metadata_programs.append(dict(name=name,phase=phase,program=p,tensors=tensors,result=result,
        owner=owner,cache_key=cache_key,cache_hit=False,
        captures=(initial,steady),options=dict(borrow_readonly_state=True,
            native_pointwise=native_pointwise,native_operators=native_operators,
            borrow_outputs=borrow_outputs,native_donation=self.native_donation and native_pointwise)))
    self.captures += 2
    return result

  def preparation_iterations(self, name, count):
    """Sample recurrent regions while retaining full inference reuse weights.

    Only explicitly named model recurrence boundaries use this method. Layer
    stacks retain all independently weighted layers. The prepare result is
    discarded and application RNG state is restored by the caller.
    """
    if self.preparing:
      self.logical_calls[name] = count
      return min(count, 2)
    return count

  def begin_inference(self):
    self._phase_cursor=-1
    self._active_phase=None
    self.replays = 0
    self._invariants.clear()
    for program in self.programs.values():
      program.values = None
      program.calls = 0
      program.scan_calls = program.scan_steps = 0

  def _record_framework_windows(self):
    budget = self._framework_windows
    self._framework_budget_components.update(
        admission='execution windows', execution_windows=budget.history,
        collective_checkpoints=budget.checkpoints)

  def stats(self):
    return dict(preparation_mode=self.preparation_mode,
                metadata_frontend_reused=self.metadata_frontend_reused,
                metadata_region_variants=self.metadata_region_variants,
                metadata_projection_regions=self.metadata_projection_regions,
                metadata_trace_seconds=self.metadata_trace_seconds,
                metadata_bind_seconds=self.metadata_bind_seconds,
                native_metadata_plans=len(self.native_metadata_plans),
                memory_phases=list(self._phase_order),
                native_activation_scopes=[dict(prefix=scope.prefix,
                    first_phase=self._phase_order[first],last_phase=self._phase_order[last],
                    lifetime=list(scope.lifetime)) for scope,first,last in self._scoped_native],
                memory_program=(dict(layout_queries=getattr(self, '_layout_counts', {}),
                    layout_events=getattr(self, '_layout_events', ()),
                    capacity_groups=dict(self.resource_program.peak_bytes_by_capacity_group),
                    virtual_bytes=sum(region.bytes for region in self.resource_program.memory.addresses.regions),
                    framework_budget_bytes=self._framework_budget_bytes,
                    framework_budget_components=dict(self._framework_budget_components))
                    if self.resource_program is not None else None),
                template_cache=(dict(hits=self.template_cache.hits, misses=self.template_cache.misses,
                writes=self.template_cache.writes, fallback=self.template_cache.reason,
                identity_seconds=getattr(self.template_cache, 'identity_seconds', None)) if self.template_cache else None),
                programs=len(self.programs), captures=self.captures, native_donation=self.native_donation,
                scratch_placement=self._runtime_contract.buffer_alignment if self._runtime_contract is not None else None,
                replays=self.replays, prepare_seconds=self.prepare_seconds,
                regions={key: dict(calls=p.calls, initialized=p.values is not None,
                           shared_body=p.shared_body,
                           scan_calls=p.scan_calls, scan_steps=p.scan_steps,
                           structured_scans={stage: executable.allocator_policy.get('structured_scans', ())
                               for stage, executable in (('initialize', p.initialize), ('steady', p.steady))},
                           donation_counts={stage: {kind: executable.allocator_policy.get(kind, 0)
                               for kind in ('native_pointwise_donations', 'native_kernel_donations')}
                               for stage, executable in (('initialize', p.initialize), ('steady', p.steady))})
                         for key, p in self.programs.items()})

  @contextmanager
  def scope(self, *, prepare=False):
    if self._closed:
      raise RuntimeError('prepared graphs are closed')
    if current_session() is not None:
      raise RuntimeError('nested prepared graph sessions are unsupported')
    if not self._invocation_lock.acquire(blocking=False):
      raise RuntimeError('prepared graph invocations cannot overlap')
    try:
      if self._parked:
        raise RuntimeError('prepared graphs are parked')
      if self._native_thread is not None and self._native_thread!=threading.get_ident():
        raise RuntimeError('prepared eager registrations require their preparation thread')
      contract = self.policy.runtime_contract()
      if self._runtime_contract is None and prepare:
        self._runtime_contract = contract
        self.native_donation = contract.native_donation
      elif self._runtime_contract is not None and self._runtime_contract != contract:
        raise RuntimeError('prepared graph worker/runtime contract changed; prepare a new graph owner')
      self.begin_inference()
      for lease in self.native_metadata_plans:
        if hasattr(lease,'select'):lease.select()
      self.preparing = prepare
      token = _session.set(self)
    except BaseException:
      try:self._unselect_native()
      finally:self._invocation_lock.release()
      raise
    arena = None
    phased_budget = None
    primary = None
    try:
      if not prepare:
        def start_budget():
          nonlocal arena, phased_budget
          whole = self._managed_framework_budget
          funded = False
          if whole is not None:
            funded, arena = whole.activate()
            if funded:
              for name in ('execution_windows', 'collective_checkpoints', 'redeemed_bytes'):
                self._framework_budget_components.pop(name, None)
              self._framework_budget_components['admission'] = 'whole invocation'
          if not funded:
            if self._framework_windows is not None:
              phased_budget = self._phased_framework_budget = self._framework_windows
              self._record_framework_windows()
              phased_budget.start()
            elif whole is not None:
              self._framework_budget_components['admission'] = 'on demand'
        _phase_transition(self._phase_agree if self._checkpoints else None,
                          'invocation', 'activation', start_budget)
      yield self
    except BaseException as error:
      primary = error
      raise
    finally:
      _session.reset(token)
      self.preparing = False
      def release_budget():
        for program in self.programs.values():
          program.values = None
        self._invariants.clear()
        self._active_phase = None
        if phased_budget is not None:
          self._phased_framework_budget = None
          phased_budget.finish()
        elif arena is not None:
          self._framework_budget_components['redeemed_bytes'] = arena.finish_budget()

      failure = primary
      try:
        for cleanup in (self._stop_scoped_native, self._unselect_native, release_budget):
          try:
            cleanup()
          except BaseException as error:
            if failure is None:
              failure = error
            else:
              failure.add_note(f'invocation cleanup failed: {error}')
      finally:
        self._invocation_lock.release()
      if failure is not None and primary is None:
        raise failure

  def _unselect_native(self):
    error=None
    for lease in self.native_metadata_plans:
      try:
        if hasattr(lease,'unselect'):lease.unselect()
      except BaseException as failure:
        if error is None:error=failure
    if error is not None:raise error

  def _stop_scoped_native(self):
    error=None
    for scope,_first,_last in reversed(self._scoped_native):
      try:scope.suspend()
      except BaseException as failure:
        if error is None:error=failure
    if error is not None:raise error

  def enter_phase(self,name):
    """Initialize eager native state only when its certified phase becomes live."""
    if not self._phase_order or self.preparing or self.metadata_preparing:return
    if current_session() is not self or self._closed:
      raise RuntimeError('model memory phase requires its owning live invocation')
    if name not in self._phase_order:
      raise RuntimeError('model memory phase differs from the prepared schedule')
    index=self._phase_order.index(name)
    if self._active_phase is not None or index<=self._phase_cursor:
      raise RuntimeError('model memory phases must follow their prepared order')
    def activate():
      for scope, first, last in self._scoped_native:
        if last < index:
          scope.suspend()
        if first <= index <= last:
          scope.activate(self.memory_program)
    try:
      if self._phased_framework_budget is not None:
        self._phased_framework_budget.advance(name, activate_native=activate)
      else:
        _phase_transition(self._phase_agree if name in self._checkpoints else None,
                          name, 'activation', activate)
    except BaseException as error:
      try:
        self._stop_scoped_native()
      except BaseException as cleanup:
        error.add_note(f'native activation rollback failed: {cleanup}')
      raise
    self._phase_cursor=index
    self._active_phase=name

  def fail_phase(self, name, error):
    """Break data waits before the independent exit vote.

    Cancellation does not release any operand. The communicator retains its
    outstanding transfers through shutdown and the normal scope still unwinds.
    """
    # A job supervisor can interrupt remote work even when a missing peer
    # prevents the exit vote. A launcher can terminate this worker directly
    # from its callback, so attach the source event before notifying it.
    if self._phase_transports:
      try:
        import torch.distributed as dist
        error.add_note(f'VecOps phase failure rank={dist.get_rank()} phase={name} time_ns={time.time_ns()}')
      except Exception as diagnostic:
        error.add_note(f'phase failure identity unavailable: {diagnostic}')
    if self.policy.report_failure is not None:
      try:
        self.policy.report_failure(error)
      except Exception as diagnostic:
        error.add_note(f'phase failure publication failed: {diagnostic}')
    if not self._phase_transports:
      return
    import traceback
    try:
      traceback.print_exception(error)
      sys.stderr.flush()
    except Exception as diagnostic:
      error.add_note(f'phase failure report failed: {diagnostic}')
    for transport in self._phase_transports:
      try:
        transport.abort()
      except Exception as abort_error:
        error.add_note(f'communicator cancellation failed: {abort_error}')

  def leave_phase(self,name,*,completed=True):
    """Stop the last native user before another phase may reuse its pages."""
    if not self._phase_order or self.preparing or self.metadata_preparing:return
    if self._active_phase!=name:
      raise RuntimeError('model memory phase leave does not match its entry')
    def deactivate():
      try:
        for scope, _, last in self._scoped_native:
          if last == self._phase_cursor:
            scope.suspend()
      finally:
        for region, variants in self.variants.items():
          if variants and all(program.memory_phase == name for program in variants):
            for program in variants:
              program.values = None
              self._invariants.pop((region, program.owner_id), None)
        self._active_phase = None
    if self._phased_framework_budget is not None:
      self._phased_framework_budget.leave(name, completed, deactivate_native=deactivate)
    else:
      _phase_transition(self._phase_agree if name in self._checkpoints else None,
                        name, 'exit', deactivate, completed=completed)

  def release_region_cache(self, name, owner):
    """Drop invocation values when a nested sampling scope exits."""
    if self.preparing or self.metadata_preparing:
      return
    for program in self.variants.get(name, ()):
      if program.owner_id == id(owner):
        program.values = None
    self._invariants.pop((name, id(owner)), None)

  def bind_call(self, name, owner, function, *args, dynamic_args, **policy):
    """Bind invariant positional arguments for a single prepared invocation.

    The returned callable accepts replacement Tensor pytrees for the specified
    positional indices, in their supplied order. Invariants keep their original
    bindings for the life of the invocation.
    """
    if self.preparing or self.metadata_preparing:
      raise RuntimeError('bind_call requires a prepared inference invocation')
    dynamic_args = tuple(dynamic_args)
    invariant_args = tuple(i for i in range(len(args)) if i not in dynamic_args)
    if (not dynamic_args or not invariant_args or len(set(dynamic_args)) != len(dynamic_args)
        or any(type(i) is not int or not 0 <= i < len(args) for i in dynamic_args)):
      raise ValueError('bind_call requires distinct dynamic arguments and invariant arguments')
    for i in dynamic_args:
      leaves = tree_flatten(args[i])[0]
      if not leaves or any(not isinstance(value, torch.Tensor) for value in leaves):
        raise ValueError('bound dynamic arguments require Tensor pytrees')
    return self.call(name, owner, function, *args, invariant_args=invariant_args,
                     _bind_dynamic_args=dynamic_args, **policy)

  def _execute_program(self, program, tensors):
    with _without_dispatch_modes():
      result = _run_program(program,tensors,self.policy.seed_position(),self.policy.advance_seed)
    program.calls += 1
    self.replays += 1
    return result

  def call(self, name, owner, function, *args, native_operators=None,
           invariant_args=(), borrow_outputs=False, native_pointwise=True,
           cache_read_only=False, initializer=None, auto_cache=False, _bind_dynamic_args=(), **kwargs):
    if current_session() is not self:
      raise RuntimeError('prepared graph calls require their owning invocation scope')
    if self.metadata_preparing:
      with self.policy.cache_scope(transfer=True):
        return self._metadata_call(name,owner,function,args,kwargs,native_operators=native_operators,
            borrow_outputs=borrow_outputs,native_pointwise=native_pointwise,cache_read_only=cache_read_only,
            initializer=initializer,auto_cache=auto_cache,invariant_args=invariant_args)
    leaves, spec = tree_flatten((args, kwargs))
    # Initializer slots may depend on these arguments. Tensor contents must
    # remain immutable for this invocation; retaining the leaves also prevents
    # Python id reuse from disguising a replacement. A new scope reinitializes
    # them, so independent examples/seeds never share conditioning values.
    if invariant_args:
      children = spec.children() if hasattr(spec, 'children') else spec.children_specs
      positional = children[0]
      arg_specs = positional.children() if hasattr(positional, 'children') else positional.children_specs
      starts, offset = [], 0
      for arg_spec in arg_specs:
        starts.append(offset)
        offset += arg_spec.num_leaves
      invariant_leaves = tuple(x for i in invariant_args
          for x in leaves[starts[i]:starts[i] + arg_specs[i].num_leaves])
      key = (name, id(owner))
      signature = (tuple(invariant_args), tuple(arg_specs[i] for i in invariant_args),
                   tuple(id(x) if isinstance(x, torch.Tensor) else (type(x), x)
                         for x in invariant_leaves))
      previous = self._invariants.get(key)
      if previous is not None and previous[0] != signature:
        raise ValueError(f'prepared graph {name!r} invariant conditioning changed within an invocation')
      if previous is None:
        self._invariants[key] = (signature, invariant_leaves)
    tensors = tuple(x for x in leaves if isinstance(x, torch.Tensor))
    static = tuple((i, x) for i, x in enumerate(leaves) if not isinstance(x, torch.Tensor))
    for _, value in static:
      if not (value is None or type(value) in (int, float, bool, str)
              or isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format))):
        raise TypeError(f'prepared graph arguments must expose tensor leaves through pytree; got {type(value).__name__}')
    metadata = tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device,
                      x.storage_offset(), x.untyped_storage().nbytes()) for x in tensors)
    variants = self.variants.get(name, ())
    program = next((p for p in variants if p.owner_id == id(owner) and p.metadata == metadata
                    and p.spec == spec and p.static == static), None)
    if program is not None and program.memory_phase is not None:
      from .metadata_regions import current_phase
      if self._active_phase!=program.memory_phase or current_phase()!=program.memory_phase:
        raise RuntimeError('prepared graph executes outside its admitted memory phase')
    if program is not None and program.borrow_outputs != borrow_outputs:
      raise ValueError('prepared graph output ownership policy changed; prepare explicitly')
    if program is not None and program.cache_read_only != cache_read_only:
      raise ValueError('prepared graph cache mutability policy changed; prepare explicitly')
    if program is not None and (program.auto_cache != auto_cache
          or (not auto_cache and program.shared_body != (initializer is not None))):
      raise ValueError('prepared graph initializer contract changed; prepare explicitly')
    if program is not None and program.native_pointwise != native_pointwise:
      raise ValueError('prepared graph pointwise lowering policy changed; prepare explicitly')
    if program is None:
      if not self.preparing:
        if variants:
          raise ValueError(f'prepared graph {name!r} input metadata/static arguments changed; prepare explicitly')
        raise RuntimeError(f'graph {name!r} is not prepared; run prepare_graphs before inference')
      if initializer is not None:
        raise RuntimeError('shared prepared bodies require metadata preparation')
      from vecops.graph import GraphCapture
      variant_name = name if not variants else f'{name}:variant-{len(variants)}'
      # Reconstruct once. Batch/conditioning container identities are cache
      # keys: rebuilding them for the warm capture would record cache misses
      # and recompute initialization on every steady replay.
      positional, keywords = tree_unflatten(leaves, spec)
      def invoke(flat):
        return function(*positional, **keywords)
      started = time.perf_counter()
      seed_position = self.policy.seed_position()
      seed_input = torch.tensor([seed_position], dtype=torch.int64, device='cpu')
      from vecops.graph._template import (
        TemplateUnsupported,
        export_capture,
        restore_capture,
      )
      cache = self.template_cache
      cache_key = cache.key(variant_name, spec, metadata, static,
          (borrow_outputs, native_pointwise, cache_read_only, self.native_donation)) if cache else None
      payload = cache.load(cache_key) if cache_key else None
      initial_template = steady_template = None
      loaded = False
      compile_options = dict(borrow_readonly_state=True, native_pointwise=native_pointwise,
          native_operators=native_operators, borrow_outputs=borrow_outputs,
          native_donation=self.native_donation and native_pointwise)
      if payload is not None and payload.get('initialize') is not None:
        try:
          with _without_dispatch_modes(), torch.random.fork_rng(devices=[]):
            initialize = restore_capture(GraphCapture(variant_name+':initialize'),
                payload['initialize'], owner, (tensors, seed_input))
            initial = initialize.compile_torch(**compile_options)
            result, values = initial(tensors, seed_input)
            steady = restore_capture(GraphCapture(variant_name+':steady'),
                payload['steady'], owner, (tensors, values, seed_input))
            executable = steady.compile_torch(**compile_options)
            initial_seed_count, steady_seed_count = payload['seed_counts']
            result = _clone(result, preserve=(*tensors,
                *(x for _,x in owner.named_parameters()), *(x for _,x in owner.named_buffers())))
          loaded = True
          cache.hits += 1
          print(f'[prepared-graph] {name}: loaded capture templates', flush=True)
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
          cache.reason = f'template rejected: {error}'
          cache.misses += 1
      if not loaded:
        steady_loaded = False
        print(f'[prepared-graph rank={os.environ.get("RANK", "0")}] {name}: capture initializer', flush=True)
        with _without_dispatch_modes(), self.policy.cache_scope(transfer=True):
          initialize = GraphCapture(variant_name + ':initialize')
          def cold(flat, seed):
            self.recording_seed, self.recording_seed_count = seed, 0
            try:
              result = invoke(flat)
              return result, self.policy.cached_tensors(owner, excluded=(*tensors, seed))
            finally:
              self.recording_seed = None
          cold_call = _CaptureCall(owner, cold)
          result, values = initialize.capture_torch(cold_call, tensors, seed_input)
          initial_seed_count = self.recording_seed_count
          if cache_key:
            try:
              initial_template = export_capture(initialize, owner, (tensors, seed_input))
            except (TemplateUnsupported, TypeError, ValueError) as error:
              cache.reason = str(error)
              print(f'[prepared-graph] {name}: template bypassed: {error}', flush=True)
          initial = initialize.compile_torch(**compile_options)
          cold_call.function = None
          if borrow_outputs:
            # Functional prototypes have ordinary independent storages. The
            # initializer's owned buffers may be padded/shared; bind the steady
            # graph to those actual output slots, never to prototype capacities.
            result, owned_values = initial(tensors, seed_input)
            self.policy.rebind_cached_tensors(values, owned_values)
            values = owned_values
          # Protect the cold result from preparation's next invocation reusing
          # an output slot. This copy is outside formal inference.
          result = _clone(result, preserve=(*tensors,
              *(x for _,x in owner.named_parameters()), *(x for _,x in owner.named_buffers())))
          if payload is not None and payload.get('steady') is not None:
            try:
              steady = restore_capture(GraphCapture(variant_name+':steady'),
                  payload['steady'], owner, (tensors, values, seed_input))
              executable = steady.compile_torch(**compile_options)
              steady_seed_count = payload['seed_counts'][1]
              steady_loaded = True
              cache.hits += 1
              print(f'[prepared-graph] {name}: loaded steady capture template', flush=True)
            except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
              cache.reason = f'steady template rejected: {error}'
              cache.misses += 1
          if not steady_loaded:
            steady = GraphCapture(variant_name + ':steady')
            print(f'[prepared-graph rank={os.environ.get("RANK", "0")}] {name}: capture steady', flush=True)
            # The cache values are explicit graph inputs even though Python's warm
            # cache lookup reaches them through the same preparation scope.
            def warm(flat, slots, seed):
              self.recording_seed, self.recording_seed_count = seed, 0
              try:
                return invoke(flat)
              finally:
                self.recording_seed = None
            warm_call = _CaptureCall(owner, warm)
            steady.capture_torch(warm_call, tensors, values, seed_input)
            steady_seed_count = self.recording_seed_count
            if cache_key:
              try:
                steady_template = export_capture(steady, owner, (tensors, values, seed_input))
              except (TemplateUnsupported, TypeError, ValueError) as error:
                cache.reason = str(error)
                print(f'[prepared-graph] {name}: template bypassed: {error}', flush=True)
            executable = steady.compile_torch(**compile_options)
            warm_call.function = None
        self.captures += 1 + (not steady_loaded)
        if steady_template is not None:
          cache.save(cache_key, dict(initialize=initial_template, steady=steady_template,
              seed_counts=[initial_seed_count, steady_seed_count]))
      self.prepare_seconds += time.perf_counter() - started
      print(f'[prepared-graph rank={os.environ.get("RANK", "0")}] {name}: prepared in {time.perf_counter() - started:.3f}s', flush=True)
      _dump_graph(variant_name, 'initialize', initial)
      _dump_graph(variant_name, 'steady', executable)
      program = _Program(id(owner), initial, executable, metadata, spec, static, seed_input,
                         initial_seed_count, steady_seed_count, values=values, calls=1,
                         borrow_outputs=borrow_outputs, native_pointwise=native_pointwise,
                         cache_read_only=cache_read_only)
      program.logical_calls = self.logical_calls.get(name)
      self.programs[variant_name] = program
      self.variants.setdefault(name, []).append(program)
      self.policy.advance_seed(seed_position + initial_seed_count)
      return result
    if not _bind_dynamic_args:
      return self._execute_program(program, tensors)

    if kwargs:
      raise ValueError('bound prepared calls require positional inputs')
    dynamic_specs = tuple(arg_specs[i] for i in _bind_dynamic_args)
    indices = []
    for i, argument_spec in zip(_bind_dynamic_args, dynamic_specs, strict=True):
      start = sum(isinstance(x, torch.Tensor) for x in leaves[:starts[i]])
      indices.extend(range(start, start + argument_spec.num_leaves))
    bound_inputs = list(tensors)
    for i in indices:
      bound_inputs[i] = None
    return _BoundPreparedCall(self, program, key, self._invariants[key], tuple(indices),
                              dynamic_specs, tuple(bound_inputs))
