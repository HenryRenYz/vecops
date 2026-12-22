# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Storage-free native workspace requests observed during metadata forward."""
from types import SimpleNamespace
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import itertools
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_unflatten
from ._value_cache import CacheBindings, cache_scope
from ._metadata_program import MetadataFamily, descriptor, primitive, stage, scoped, mapped



_regions = ContextVar('vecops_metadata_regions', default=None)
_phase = ContextVar('vecops_memory_phase', default=None)
_phase_observers = ContextVar('vecops_memory_phase_observers', default=())


def current_regions():
  return _regions.get()


def validation_cache(namespace):
  """Worker-owned validation facts, only under a frozen model identity."""
  frozen = getattr(current_regions(), 'frozen_identity', None)
  return None if frozen is None else frozen.setdefault(namespace, set())


def current_phase():
  return _phase.get()


@contextmanager
def memory_phase(name, *, session_provider=None):
  """One ordered, nonoverlapping model phase with synchronous native users.

  The frontend records this same boundary during metadata discovery and actual
  execution. A phase label is opaque to vecops; it is not a hardware domain.
  Unknown/unscoped requests retain their whole-model lifetime.
  """
  if not isinstance(name,str) or not name:
    raise ValueError('memory phase needs a nonempty name')
  if current_phase() is not None:
    raise RuntimeError('nested memory phases are unsupported')
  from ._metadata_program import _current, _begin, _end
  trace = _current.get()
  if trace is not None:
    trace.emit(_begin, (memory_phase, name), count=0)
  observers=_phase_observers.get()
  for observer in observers:
    observer._record_phase(name)
  token=_phase.set(name)
  entered=False
  primary = None
  if session_provider is None:
    from .prepared import current_session
    session_provider = current_session
  prepared = session_provider()
  try:
    if prepared is not None and not prepared.metadata_preparing:
      prepared.enter_phase(name)
      entered=True
    yield
  except BaseException as error:
    primary = error
    error.add_note(f"while executing prepared phase {name}")
    if entered:
      prepared.fail_phase(name, error)
    raise
  finally:
    try:
      if entered:
        prepared.leave_phase(name, completed=primary is None)
    except BaseException as failure:
      if primary is None:
        raise
      primary.add_note(f'phase {name} cleanup failed: {failure}')
    finally:
      try:
        for observer in reversed(observers):
          observer._finish_phase(name)
      finally:
        _phase.reset(token)
        if trace is not None:
          trace.emit(_end, (), count=0)


class _FrameworkStorageReceipt:
  """Own one Fake/meta Storage wrapper and certify native owner counts.

  The wrapper keeps its StorageImpl valid for an immediate use_count query; no
  integer weak handle is retained/freed. One strong owner is this wrapper. A
  second native Storage/Tensor owner or any observed live Tensor alias prevents
  refund. Multiple hermetic wrappers therefore remain conservative. Only Fake
  metadata reaches this class, so holding its wrapper retains no real payload.
  """
  def __init__(self,storage,tensor,notify):
    self.storage=storage
    self.wrappers={}
    self.observed={}
    self.aliases=[]
    self.notify=notify
    self.observe(storage,tensor)

  def matches(self,storage):
    previous=self.wrappers.get(id(storage))
    return previous is not None and previous() is storage

  def observe(self,storage,tensor):
    if not self.matches(storage):
      self.wrappers[id(storage)]=weakref.ref(storage,self.notify)
    previous=self.observed.get(id(tensor))
    if previous is None or previous() is not tensor:
      self.observed[id(tensor)]=weakref.ref(tensor)
      self.aliases.append(torch._C._WeakTensorRef(tensor))

  def expired(self):
    self.aliases=[ref for ref in self.aliases if not ref.expired()]
    if self.aliases:return False
    # The local strong wrapper certifies pointer validity throughout this native
    # call. Its address is neither a persistent weak handle nor serialized data.
    count=torch._C._storage_Use_Count(self.storage._cdata)
    return count==1

  def __copy__(self):return self
  def __deepcopy__(self,memo):return self
  def __reduce_ex__(self,protocol):
    raise TypeError('live framework storage receipts cannot be serialized')


class FrameworkStorageObserver(TorchDispatchMode):
  """Metadata-only lifetimes for new, uncaptured framework storage.

  Inputs first encountered as arguments belong to the caller/another compiled
  region. Only fresh result storages are budgeted. Wrapper and native Tensor
  receipts certify observed aliases have died; callbacks request checks, never authorize
  a refund. Recorder-held boundary objects are conservatively kept live.
  """
  def __init__(self, include=lambda:True):
    super().__init__()
    self.include=include
    self.clock=0
    self.records=[]
    self._known={}
    self._live={}
    self._tensors={}
    self._pending=set()
    self._restored=False
    self._input_conversions=[]
    self._phase_windows=[]
    self._active_phase=None
    self._restored_timeline=None
    if not callable(getattr(torch._C,'_storage_Use_Count',None)):
      raise RuntimeError('framework metadata needs native Storage use-count queries')

  def _flush(self,all_live=False,after_event=False):
    keys=list(self._live) if all_live else tuple(self._pending)
    self._pending.clear()
    for key in keys:
      entry=self._live.get(key)
      if entry is not None and entry[0].expired():
        self.records[entry[1]]['end']=max(self.clock+int(all_live or after_event),self.records[entry[1]]['begin']+1)
        del self._live[key]

  def _watch(self,tensor,key):
    identity=id(tensor)
    previous=self._tensors.get(identity)
    if previous is not None and previous() is tensor:return
    owner=weakref.ref(self)
    def released(reference):
      observer=owner()
      if observer is not None:
        if observer._tensors.get(identity) is reference:observer._tensors.pop(identity,None)
        observer._pending.add(key)
    self._tensors[identity]=weakref.ref(tensor,released)

  def _storage(self,tensor,argument=False):
    from torch._subclasses.fake_tensor import is_fake
    if not isinstance(tensor,torch.Tensor) or tensor.device.type!='cpu':return None
    if not is_fake(tensor):
      if not argument:return None
      from torch._guards import detect_fake_mode
      mode=detect_fake_mode()
      if mode is None:return None
      # Non-infra modes see real module Parameters before FakeTensorMode
      # converts them. Preserve that conversion through the operation so an
      # output view is recognized as borrowed state, rather than a new root.
      with torch._C.DisableTorchFunction():
        tensor = getattr(mode, "state_proxy", mode.from_tensor)(tensor)
      self._input_conversions.append(tensor)
    with torch._C.DisableTorchFunction():
      storage=tensor.untyped_storage()
      if storage.device.type!='meta':
        raise RuntimeError('framework metadata receipts cannot retain real storage payload')
      size=storage.nbytes()
      if type(size) is not int or size<0:raise ValueError('framework metadata requires a static storage capacity')
      return storage,size,tensor

  def _identity(self,storage,tensor):
    key=storage._cdata
    receipt=self._known.get(key)
    if receipt is None or (not receipt.matches(storage) and receipt.expired()):
      # Strong meta Storage receipts reserve identity, without real payload.
      # A different wrapper can represent the same native storage; use_count
      # prevents treating a still-owned alias as a fresh allocation.
      previous=self._live.pop(key,None)
      if previous is not None:
        self.records[previous[1]]['end']=max(self.clock,self.records[previous[1]]['begin']+1)
      owner=weakref.ref(self)
      def released(_reference):
        observer=owner()
        if observer is not None:observer._pending.add(key)
      receipt=_FrameworkStorageReceipt(storage,tensor,released)
      self._known[key]=receipt
      return key,receipt,True
    receipt.observe(storage,tensor)
    return key,receipt,False

  def observed_allocation(self, tensor):
    """Only fresh framework results may be represented by a storage receipt."""
    if isinstance(tensor, torch.Tensor):
      storage = tensor.untyped_storage()
      entry = self._live.get(storage._cdata)
      if entry is not None and entry[0].matches(storage):
        return entry[0]
    return None

  def before(self,arguments):
    if self._restored:raise RuntimeError('restored framework receipts cannot record another forward')
    self.clock+=1
    self._input_conversions=[]
    self._flush()
    for tensor in tree_flatten(arguments)[0]:
      result=self._storage(tensor,argument=True)
      if result is None:continue
      storage,_size,observed=result
      key,_receipt,_new=self._identity(storage,observed)
      if key in self._live:self._watch(observed,key)

  def after(self,result):
    for tensor in tree_flatten(result)[0]:
      described=self._storage(tensor)
      if described is None:continue
      storage,size,observed=described
      key,receipt,new=self._identity(storage,observed)
      if new:
        index=len(self.records)
        self.records.append(dict(bytes=size,begin=self.clock,end=None))
        self._live[key]=(receipt,index)
      if key in self._live:
        receipt,index=self._live[key]
        self.records[index]['bytes']=max(size,self.records[index]['bytes'])
        self._watch(observed,key)
    self._input_conversions=[]
    self._flush(after_event=True)

  def __torch_dispatch__(self,operation,types,args=(),kwargs=None):
    if not self.include():return operation(*args,**(kwargs or {}))
    self.before((args,kwargs or {}))
    result=operation(*args,**(kwargs or {}))
    self.after(result)
    return result

  def export(self):
    self._flush(all_live=True)
    end=self.clock+1
    return dict(version=2,records=[dict(bytes=row['bytes'],begin=row['begin'],
        end=row['end'] if row['end'] is not None else end) for row in self.records if row['bytes']])

  def restore(self,data):
    if not isinstance(data,dict) or set(data)!={'version','records'} or data['version']!=2:
      raise ValueError('unsupported framework storage receipt contract')
    records=data['records']
    if not isinstance(records,list):raise ValueError('framework storage receipts must be a list')
    for row in records:
      if (not isinstance(row,dict) or set(row)!={'bytes','begin','end'} or
          any(type(row[key]) is not int for key in row) or not 0<row['bytes']<1<<64 or
          not 0<=row['begin']<row['end']<1<<64):
        raise ValueError('invalid framework storage lifetime receipt')
    self.records=[dict(row) for row in records]
    self.clock=max((row['end'] for row in records),default=1)
    self._restored=True
    self._phase_windows=[]
    self._active_phase=None
    self._restored_timeline=None

  def begin_phase(self,name):
    """Mark a synchronous frontend boundary on the observer's own clock.

    A boundary checks actual alias receipts; it does not end live allocations.
    The allocation clock remains independent of captured graph event clocks.
    """
    if self._restored or self._active_phase is not None:
      raise RuntimeError('framework phase cannot begin on this observer')
    if any(row['phase']==name for row in self._phase_windows):
      raise ValueError('framework phase may occur only once')
    self.clock+=1
    self._pending.update(self._live)
    self._flush()
    self._phase_windows.append(dict(phase=name,begin=self.clock,end=None))
    self._active_phase=name

  def end_phase(self,name):
    if self._active_phase!=name:
      raise RuntimeError('framework phase end differs from its entry')
    self.clock+=1
    self._pending.update(self._live)
    self._flush()
    self._phase_windows[-1]['end']=self.clock
    self._active_phase=None

  def phase_timeline(self):
    """Complete phase/gap partition, or None without a finished clock proof."""
    if self._restored:
      data=self._restored_timeline
      return None if data is None else dict(version=1,end=data['end'],
          windows=[dict(row) for row in data['windows']])
    if self._active_phase is not None or not self._phase_windows:return None
    windows=[];cursor=0
    for row in self._phase_windows:
      if cursor<row['begin']:windows.append(dict(phase=None,begin=cursor,end=row['begin']))
      windows.append(dict(row));cursor=row['end']
    end=self.clock+1
    if cursor<end:windows.append(dict(phase=None,begin=cursor,end=end))
    return dict(version=1,end=end,windows=windows)

  def restore_phase_timeline(self,data):
    """Validate a value-only complete clock alongside restored storage receipts."""
    if data is None:return
    if not self._restored:
      raise RuntimeError('framework storage receipts must be restored first')
    if (not isinstance(data,dict) or set(data)!={'version','end','windows'}
        or type(data['version']) is not int or data['version']!=1 or type(data['end']) is not int
        or not 0<data['end']<1<<64 or not isinstance(data['windows'],list)):
      raise ValueError('invalid framework phase clock')
    cursor=0;seen=set();windows=[]
    for row in data['windows']:
      if (not isinstance(row,dict) or set(row)!={'phase','begin','end'}
          or any(type(row[k]) is not int for k in ('begin','end'))
          or row['begin']!=cursor or not cursor<row['end']<=data['end']):
        raise ValueError('invalid framework phase partition')
      name=row['phase']
      if name is not None:
        if not isinstance(name,str) or not name or name in seen:
          raise ValueError('invalid framework phase identifier')
        seen.add(name)
      windows.append(dict(row));cursor=row['end']
    if cursor!=data['end'] or any(row['end']>cursor for row in self.records):
      raise ValueError('incomplete framework phase clock')
    self.clock=cursor-1
    self._restored_timeline=dict(version=1,end=cursor,windows=windows)

  def requirements(self):
    from vecops.planner.compiler import BufferRequirement
    return tuple(BufferRequirement('uncaptured-framework:'+str(index),row['bytes'],
        lifetimes=((row['begin'],row['end']),)) for index,row in enumerate(self.export()['records']))


class NativeWorkspaceRequests(TorchDispatchMode):
  """Describe uncaptured native workspaces for the model's joint memory program.

  Ordinary eager calls use these exact prepared instances after the compiler
  binds their buffers. Their order has no hidden allocation priority.
  """
  def __init__(self):
    super().__init__()
    self.requests = {}
    self.request_phases = {}
    self.request_calls = {}
    self._phase_order = []
    self._observer_tokens = []
    self.framework = FrameworkStorageObserver()

  @property
  def phase_order(self):
    return tuple(self._phase_order)

  def _record_phase(self,name):
    if name in self._phase_order:
      raise ValueError('a model phase may occur only once in the recorded forward')
    self._phase_order.append(name)
    self.framework.begin_phase(name)

  def _finish_phase(self,name):
    self.framework.end_phase(name)

  def __enter__(self):
    result=super().__enter__()
    self._observer_tokens.append(_phase_observers.set((*_phase_observers.get(),self)))
    return result

  def __exit__(self,*args):
    try:
      return super().__exit__(*args)
    finally:
      _phase_observers.reset(self._observer_tokens.pop())

  def _record_request(self,key,operation,arguments,phases,calls=1):
    self.requests.setdefault(key,(operation,tuple(arguments)))
    self.request_phases.setdefault(key,set()).update(phases)
    self.request_calls[key]=self.request_calls.get(key,0)+calls

  def record(self, operation, arguments):
    from vecops.graph.torch import tensor_metadata
    descriptors, key = [], []
    for value in arguments:
      if isinstance(value, torch.Tensor):
        m = tensor_metadata(value)
        descriptors.append(SimpleNamespace(metadata=m))
        key.append((m.shape, m.strides, m.dtype))
      else:
        descriptors.append(value)
        key.append(value)
    self._record_request((str(operation._schema),tuple(key)),operation,descriptors,{current_phase()})

  def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
    from vecops import _schema_bridge
    from vecops.graph import current_capture
    uncaptured = current_capture() is None
    if uncaptured:self.framework.before((args,kwargs or {}))
    result = operation(*args,**(kwargs or {}))
    if uncaptured:self.framework.after(result)
    if not uncaptured or tuple(operation._schema.name.split('::',1)) not in _schema_bridge._registrations:
      return result
    arguments = []
    for i,parameter in enumerate(operation._schema.arguments):
      value = args[i] if i<len(args) else (kwargs or {}).get(parameter.name,parameter.default_value)
      arguments.append(value)
    self.record(operation, arguments)
    return result

  def describe(self):
    """Register metadata-only plans; no workspace or grid is instantiated.

    Eager leases carry their observed phase span. Without a complete phase
    proof these buffers remain live throughout the prepared model.
    """
    from vecops import _schema_bridge
    plans = []
    try:
      for key,(operation,arguments) in self.requests.items():
        prepared = _schema_bridge.prepare_replay_plan(operation,arguments,lambda x:x.metadata,
            describe_only=True,for_eager=True)
        if prepared is None:
          raise RuntimeError(f'uncaptured native operator has no buffer contract: {operation}')
        plan = prepared[0]
        phases=self.request_phases.get(key,{None})
        plan.model_phases=(() if None in phases else tuple(p for p in self.phase_order if p in phases))
        plan.model_calls=self.request_calls.get(key,1)
        plans.append(plan)
    except BaseException:
      for plan in reversed(plans):
        plan.close()
      raise
    return plans


@dataclass
class _Region:
  name: str
  owner: object
  function: object
  leaves: tuple
  spec: object
  options: dict
  calls: int = 1
  math_precision: str = field(default_factory=torch.get_float32_matmul_precision)
  projections: list = field(default_factory=list)
  values: tuple = ()
  seed_counts: list = field(default_factory=list)
  tensor_metadata: tuple = ()
  first_args: tuple = ()
  phase: str | None = None
  logical_calls: int | None = None
  call_events: list = field(default_factory=list, repr=False)
  shard: object = None
  cache_state: object = field(default=None, repr=False)
  auto_cache_split: bool = False
  repeated_body: object = field(default=None, repr=False)


@dataclass(frozen=True)
class _TensorGeometry:
  shape: tuple
  strides: tuple
  dtype: object
  device: object
  offset: int
  storage_bytes: int
  object_token: int
  storage_token: int

  @property
  def signature(self):
    return self.shape, self.strides, self.dtype, self.device, self.offset, self.storage_bytes


def _cached_tensors(owner, *, excluded):
  from .prepared import collect_cache_tensors
  from ._value_cache import current_cache_bindings
  bindings = current_cache_bindings()
  return collect_cache_tensors(owner, bindings.values() if bindings is not None else (),
                               excluded=excluded)


@dataclass(frozen=True)
class RegionCapturePolicy:
  """Application context carried across a regional metadata continuation.

  Context values are plain dataclasses on export. The restore callback
  validates and rebuilds the application context from that data.
  """

  cache_scope: Callable = lambda *, state: cache_scope(bindings=state)
  new_cache_state: Callable = CacheBindings
  cached_tensors: Callable = _cached_tensors
  execution_context: Callable = nullcontext
  describe_context: Callable = lambda: None
  bind_context: Callable = lambda context: nullcontext()
  restore_context: Callable = lambda context: context
  continuations: Mapping[str, str] = field(default_factory=dict)
  relocatable_operators: Callable = lambda name, operators: not operators
  native_operators: Callable = dict


class MetadataRegions:
  """Continue discovery at qualified executable boundaries without computation.

  A cold unified trace projects initializer/steady tapes from the same events
  as the planning graph. Executable regions observe complete loop/subbatch
  semantics, while request-only sampling remains valid outside those regions.
  The fallback and discovery-cache-hit paths carry weak storage geometry into
  a fresh strict FakeTensorMode. Current state is rebound after placement;
  neither path executes numerical kernels or reuses pre-relocation addresses.
  """
  def __init__(self, policy: RegionCapturePolicy | None = None):
    self.policy = policy if policy is not None else RegionCapturePolicy()
    self.reset_observation()

  def reset_observation(self):
    """Drop the whole unpublished group, including lifetimes and weak identities."""
    self.regions = []
    self.family = None
    self.resident_state_facts = None
    self._projection = None
    self.recording_seed = None
    self.recording_seed_count = 0
    self.workspaces = NativeWorkspaceRequests()
    self._pending_workspaces = {}
    self._pending_workspace_phases = {}
    self._pending_workspace_calls = {}
    self._pending_workspace_events = {}
    self._phase_order = []
    self._depth = 0
    self.workspaces.framework.include=lambda:self._depth==0
    self._consumed = False
    self._restored = False
    self._tokens = itertools.count()
    self._objects = {}
    self._storages = {}
    self._input_receipts = {}

  @property
  def phase_order(self):
    return tuple(self._phase_order)

  @property
  def projecting(self):
    """Whether discovery is recording executable region semantics."""
    return self._projection is not None

  def _record_phase(self,name):
    if name in self._phase_order:
      raise ValueError('a model phase may occur only once in the recorded forward')
    self._phase_order.append(name)
    self.workspaces.framework.begin_phase(name)

  def _finish_phase(self,name):
    self.workspaces.framework.end_phase(name)

  @staticmethod
  def _record_execution(events, name):
    from vecops.graph import current_capture
    capture = current_capture()
    if capture is not None:
      marker = capture.record_marker('metadata_execution', name)
      events.append((capture, marker.id))

  def _finish_execution_counts(self):
    """Recover per-variant call frequencies from completed sampled loops.

    Markers lie outside a region's projected tape, so enclosing recurrence
    weights multiply its calls without counting its internal loops twice.
    Parent capture references are dropped after resolving their integer counts.
    """
    from vecops.graph import event_execution_weights
    weights = {}
    def count(events):
      total = 0
      for capture, event in events:
        if id(capture) not in weights:
          if any(loop.end_event is None for loop in capture.loops):
            raise ValueError('metadata execution counts require completed loops')
          weights[id(capture)] = event_execution_weights(capture)
        total += weights[id(capture)][event]
      if total <= 0 or int(total) != total:
        raise ValueError('metadata execution count must be an exact positive integer')
      return int(total)
    for region in self.regions:
      if region.call_events:
        region.logical_calls = count(region.call_events)
        region.call_events.clear()
    for key, events in self._pending_workspace_events.items():
      if events:
        self._pending_workspace_calls[key] = count(events)
    self._pending_workspace_events.clear()

  def for_state_rebind(self):
    """Repeat preparation with fresh tapes and the same observed eager calls."""
    if self._consumed:
      raise RuntimeError('cannot copy a consumed metadata region collection')
    self._finish_execution_counts()
    result = type(self)(self.policy)
    # Keep callable/communicator identities in this process. Tapes, addresses
    # and FakeTensorMode objects must be rebuilt against the new model storage.
    result.regions = [_Region(r.name, r.owner, r.function, r.leaves, r.spec,
                              dict(r.options), r.calls, r.math_precision,
                              phase=r.phase, logical_calls=r.logical_calls, shard=r.shard,
                              cache_state=self.policy.new_cache_state())
                      for r in self.regions]
    result._pending_workspaces = self._pending_workspaces.copy()
    result._pending_workspace_calls = self._pending_workspace_calls.copy()
    result._pending_workspace_phases = {k: set(v) for k,v in self._pending_workspace_phases.items()}
    result._phase_order = list(self._phase_order)
    result.workspaces.framework.restore(self.workspaces.framework.export())
    result.workspaces.framework.restore_phase_timeline(self.workspaces.framework.phase_timeline())
    return result

  def export(self, model):
    """Address-free continuation for a validated model discovery cache."""
    from dataclasses import asdict
    from torch.utils._pytree import treespec_dumps
    from vecops.graph._template import encode
    self._finish_execution_counts()
    names={id(module):name for name,module in model.named_modules()}
    regions=[]
    for region in self.regions:
      methods = self.policy.continuations
      if (region.name not in methods or region.owner is not getattr(region.function, '__self__', None)
          or region.function.__name__!=methods[region.name]):
        raise ValueError('unsupported discovery continuation contract')
      native_names=sorted((region.options.get('native_operators') or {}).keys())
      if not self.policy.relocatable_operators(region.name, native_names):
        raise ValueError('discovery continuation requires relocatable communication')
      leaves=[]
      for value in region.leaves:
        if isinstance(value,_TensorGeometry):
          row=asdict(value);row['dtype']=str(value.dtype);row['device']=str(value.device)
          leaves.append({'tensor':row})
        else:leaves.append({'value':encode(value)})
      options={k:encode(v) for k,v in region.options.items() if k!='native_operators'}
      regions.append(dict(name=region.name,owner=names[id(region.owner)],method=region.function.__name__,
          leaves=leaves,spec=treespec_dumps(region.spec),options=options,calls=region.calls,logical_calls=region.logical_calls or region.calls,
          native_operators=native_names,math_precision=region.math_precision,phase=region.phase,
          shard=asdict(region.shard) if region.shard is not None else None))
    workspaces=[]
    for key,(registration,arguments) in self._pending_workspaces.items():
      workspaces.append(dict(registration=[registration.library,registration.name],arguments=[
          {'tensor':asdict(value.metadata)} if hasattr(value,'metadata') else {'value':encode(value)}
          for value in arguments],phases=[p for p in self.phase_order
              if p in self._pending_workspace_phases.get(key,set())],
          unscoped=None in self._pending_workspace_phases.get(key,{None}),
          calls=self._pending_workspace_calls.get(key,1)))
    return dict(workspace_contract_version=1,execution_contract_version=1,phase_contract_version=1,phase_order=list(self.phase_order),regions=regions,workspaces=workspaces,
        framework_storage=self.workspaces.framework.export(),
        framework_clock=self.workspaces.framework.phase_timeline())

  def restore(self, payload, model, *, registrations=None):
    from torch.utils._pytree import treespec_loads
    from vecops.graph._template import decode
    from vecops.graph.ir import TensorMetadata
    from vecops import _schema_bridge
    if payload.get('workspace_contract_version')!=1:
      raise ValueError('discovery continuation has no current native workspace coverage contract')
    if payload.get('execution_contract_version')!=1:
      raise ValueError('discovery continuation has no current execution-count contract')
    if payload.get('phase_contract_version')!=1:
      raise ValueError('discovery continuation has no current phase contract')
    order=payload['phase_order']
    if (not isinstance(order,list) or any(not isinstance(p,str) or not p for p in order)
        or len(set(order))!=len(order)):
      raise ValueError('invalid discovery phase order')
    modules=dict(model.named_modules())
    regions=[]
    for row in payload['regions']:
      if row['math_precision'] not in {'highest','high','medium'}:
        raise ValueError('unsupported region math precision')
      owner=modules[row['owner']]
      methods = self.policy.continuations
      if row['name'] not in methods or row['method']!=methods[row['name']]:
        raise ValueError('unsupported discovery continuation')
      leaves=[]
      for value in row['leaves']:
        if 'tensor' not in value:
          leaves.append(decode(value['value']));continue
        geometry=dict(value['tensor'])
        geometry.update(shape=tuple(geometry['shape']),strides=tuple(geometry['strides']),
            dtype=getattr(torch,geometry['dtype'].removeprefix('torch.')),device=torch.device(geometry['device']))
        leaves.append(_TensorGeometry(**geometry))
      options={key:decode(value) for key,value in row['options'].items()}
      options['native_operators']={}
      native_names=row.get('native_operators',[])
      if native_names:
        if not self.policy.relocatable_operators(row['name'], native_names):
          raise ValueError('unsupported restored region communication contract')
        current = self.policy.native_operators()
        if sorted(current)!=native_names:
          raise ValueError('restored communication schemas changed')
        options['native_operators']=current
      regions.append(_Region(row['name'],owner,getattr(owner,row['method']),tuple(leaves),
                             treespec_loads(row['spec']),options,row['calls'],row['math_precision']))
      regions[-1].shard = self.policy.restore_context(row['shard'])
      regions[-1].cache_state = self.policy.new_cache_state()
      logical_calls=row.get('logical_calls')
      if (type(logical_calls) is not int or type(row['calls']) is not int
          or row['calls']<1 or logical_calls<row['calls']):
        raise ValueError('invalid region execution-count contract')
      regions[-1].logical_calls=logical_calls
      regions[-1].phase=row['phase']
      if regions[-1].phase is not None and regions[-1].phase not in order:
        raise ValueError('region phase is outside recorded phase order')
    pending={}
    pending_phases={};pending_calls={}
    for i,row in enumerate(payload['workspaces']):
      key=tuple(row['registration'])
      registration=(registrations or {}).get(key) or _schema_bridge._registrations[key]
      arguments=[]
      for value in row['arguments']:
        if 'tensor' in value:
          m=dict(value['tensor']);m['shape']=tuple(m['shape']);m['strides']=tuple(m['strides'])
          arguments.append(SimpleNamespace(metadata=TensorMetadata(**m)))
        else:arguments.append(decode(value['value']))
      pending[i]=(registration,tuple(arguments))
      phases=row['phases']
      if (not isinstance(phases,list) or len(set(phases))!=len(phases)
          or any(p not in order for p in phases) or not isinstance(row['unscoped'],bool)
          or type(row['calls']) is not int or row['calls']<1):
        raise ValueError('invalid workspace phase contract')
      pending_phases[i]=set(phases)|({None} if row['unscoped'] else set())
      if not pending_phases[i]:raise ValueError('workspace has no observed lifetime')
      pending_calls[i]=row['calls']
    if 'framework_storage' not in payload:
      raise ValueError('discovery continuation has no framework storage receipt contract')
    self.workspaces.framework.restore(payload['framework_storage'])
    self.workspaces.framework.restore_phase_timeline(payload.get('framework_clock'))
    clock=self.workspaces.framework.phase_timeline()
    if clock is not None and [row['phase'] for row in clock['windows'] if row['phase'] is not None]!=order:
      raise ValueError('framework clock differs from discovery phase order')
    self.regions,self._pending_workspaces=regions,pending
    self._phase_order=list(order)
    self._pending_workspace_phases,self._pending_workspace_calls=pending_phases,pending_calls
    self._restored = True

  def discard_restore(self):
    self._restored = False
    self.resident_state_facts = None
    self.workspaces=NativeWorkspaceRequests()
    self.workspaces.framework.include=lambda:self._depth==0
    self.regions.clear()
    self._input_receipts.clear()
    self._pending_workspace_events.clear()
    self._pending_workspaces.clear()
    self._pending_workspace_phases.clear()
    self._pending_workspace_calls.clear()
    self._phase_order.clear()

  def _describe(self, value):
    if not isinstance(value, torch.Tensor):
      return value
    from torch.multiprocessing.reductions import StorageWeakRef
    identity = id(value)
    previous = self._objects.get(identity)
    if previous is None or previous[0]() is not value:
      previous = (weakref.ref(value), next(self._tokens))
      self._objects[identity] = previous
    storage = value.untyped_storage()
    source = self._storages.get(storage._cdata)
    if source is None or source[0].expired():
      source = (StorageWeakRef(storage), next(self._tokens))
      self._storages[storage._cdata] = source
    return _TensorGeometry(tuple(value.shape), tuple(value.stride()), value.dtype,
        value.device, value.storage_offset(), storage.nbytes(), previous[1], source[1])

  @contextmanager
  def scope(self):
    if current_regions() is not None:
      raise RuntimeError('nested metadata region collection is unsupported')
    token = _regions.set(self)
    phase_token=None
    try:
      phase_token = _phase_observers.set((*_phase_observers.get(),self))
      with self.workspaces.framework:
        yield self
    finally:
      for region in self.regions:
        region.cache_state.clear()
        region.repeated_body = None
      if phase_token is not None:_phase_observers.reset(phase_token)
      _regions.reset(token)

  def call(self, name, owner, function, discover, args, options):
    from torch._subclasses.fake_tensor import is_fake
    leaves, spec = tree_flatten((args, {}))
    if any(isinstance(x, torch.Tensor) and not is_fake(x) for x in leaves):
      raise RuntimeError('metadata region collection requires fake tensor inputs')
    leaves = tuple(self._describe(x) for x in leaves)
    def signature(values):
      return tuple(x.signature if isinstance(x, _TensorGeometry) else (type(x), x) for x in values)
    key = signature(leaves)
    shard = self.policy.describe_context()
    region = next((r for r in self.regions if r.name == name and r.owner is owner
                   and r.spec == spec and signature(r.leaves) == key), None)
    if region is None:
      region = _Region(name, owner, function, leaves, spec, dict(options),
                       cache_state=self.policy.new_cache_state())
      region.shard = shard
      region.phase=current_phase()
      self.regions.append(region)
    else:
      if shard != region.shard:
        raise ValueError('metadata region shard changed for the same input geometry')
      if options.get('initializer') != region.options.get('initializer'):
        raise ValueError('metadata region initializer changed for the same input geometry')
      region.calls += 1
      if region.phase!=current_phase():region.phase=None
    self._record_execution(region.call_events, name)
    self._depth += 1
    try:
      from vecops.graph import current_capture
      if (parent := current_capture()) is None:
        return discover()
      if len(region.projections) < 2:
        if not region.projections and region.options.get('initializer') is not None:
          self._record_region(parent, region, args)
        return self._record_region(parent, region, args)
      if (region.options.get('repeat_metadata', False)
          and (region.options.get('initializer') is not None or region.auto_cache_split)):
        invariant = region.options.get('invariant_args', ())
        if all(self._same_argument(region.first_args[i], args[i]) for i in invariant):
          from vecops.graph._metadata_repeat import MetadataInvocation, MetadataRepeatUnsupported
          if region.repeated_body is None:
            region.repeated_body = MetadataInvocation.from_projection(region.projections[-1])
          invocation = region.repeated_body
          tensors = tuple(x for x in tree_flatten((args, {}))[0] if isinstance(x, torch.Tensor))
          seed = invocation.original_inputs[-1]
          try:
            return invocation.instantiate(parent, invocation.projected_arguments(
                (tensors, region.values, seed)))
          except MetadataRepeatUnsupported:
            # An unproven alias/geometry contract needs ordinary observation.
            pass
      if region.options.get('initializer') is not None:
        return region.function(*args, cache_values=region.values)
      with self.policy.cache_scope(state=region.cache_state):
        return region.function(*args) if region.auto_cache_split else discover()
    finally:
      self._depth -= 1

  @staticmethod
  def _same_argument(first, current):
    first_leaves, first_spec = tree_flatten(first)
    leaves, spec = tree_flatten(current)
    return first_spec == spec and all(
        old is new if isinstance(old, torch.Tensor) else type(old) is type(new) and old == new
        for old, new in zip(first_leaves, leaves, strict=True))

  def _record_region(self, parent, region, args):
    from vecops._build_session import build_frontier
    role='initialize'if not region.projections else'steady'
    with (self.policy.cache_scope(state=region.cache_state),
          build_frontier('unified-metadata-record',validate=False,name=region.name+':'+role)):
      return self._record_region_impl(parent,region,args)

  def _record_region_impl(self, parent, region, args):
    from vecops.graph._metadata import MetadataRegionProjection
    from vecops.graph._discovery import discover_recorded_requests
    tensors=tuple(x for x in tree_flatten((args,{}))[0]if isinstance(x,torch.Tensor))
    first=not region.projections
    initializer=region.options.get('initializer')
    auto = first and initializer is None and region.options.get('auto_cache', False)
    if first:
      region.first_args=args
      region.tensor_metadata=tuple((tuple(x.shape),tuple(x.stride()),x.dtype,x.device,
          x.storage_offset(),x.untyped_storage().nbytes())for x in tensors)
    before=self.policy.cached_tensors(region.owner,excluded=tensors) if first and initializer is None else ()
    seed=torch.empty((1,),dtype=torch.int64, device='cpu')
    flat_args=(tensors,seed) if first else (tensors,region.values,seed)
    projection=MetadataRegionProjection(parent,region.owner,flat_args,name=region.name+(':initialize'if first else ':steady'))
    def invoke():
      if initializer is None:
        return region.function(*args)
      if first:
        region.values = getattr(region.owner, initializer)(*args)
        return None
      return region.function(*args, cache_values=region.values)

    def cache_invariants():
      if self.recording_seed_count:
        return None
      return tuple(value for index in region.options.get('invariant_args', ())
                   for value in tree_flatten(args[index])[0] if isinstance(value, torch.Tensor))

    self._projection=projection
    self.recording_seed,self.recording_seed_count=seed,0
    try:
      body = invoke
      if self.family is not None:
        def body():
          name = region.name + (':initial' if first else ':steady')
          inputs = (args, region.values, seed)
          if first and initializer is not None:
            region.values = self.family.run(name, inputs, lambda: getattr(region.owner, initializer)(*args))
            return None
          return self.family.run(name, inputs, invoke)
      result, split = projection.record_call(body, cache_invariants=cache_invariants if auto else None)
      if split is not None:
        region.values, initial, steady = split
        region.auto_cache_split = True
        captures, seed_counts = (initial,steady), (0,0)
      else:
        if first and initializer is None:
          region.values=tuple(self.policy.cached_tensors(region.owner,excluded=(*tensors,seed,*before)))
        captures = (projection.finish((result,region.values)if first else result),)
        seed_counts = (self.recording_seed_count,)
      for capture in captures:
        retained=capture._torch_replay_tape.native_operators
        retained.update({key:value for key,value in (region.options.get('native_operators')or {}).items()if key not in retained})
      region.projections.extend(captures)
      region.seed_counts.extend(seed_counts)
    except BaseException:
      projection.abort()
      raise
    finally:
      self._projection=None
      self.recording_seed=None
    if region.options.get('native_pointwise',True):
      for capture in captures:
        discover_recorded_requests(capture, borrow_outputs=region.options.get('borrow_outputs', False))
    if len(region.projections) == 2:
      # Only invariants still participate in identity checks. The first
      # invocation is no longer needed to synthesize a missing steady tape.
      invariant = {i % len(region.first_args) for i in region.options.get('invariant_args', ())}
      region.first_args = tuple(value if i in invariant else None
                                for i, value in enumerate(region.first_args))
      for capture in region.projections:
        self._describe_projected_inputs(capture._torch_replay_tape)
    return result

  def _describe_projected_inputs(self, tape):
    """Remove recorder-only owners without changing the model's live views.

    Repeated invocations supply their own input bindings. Keep state, seeds
    and captured producers intact. Framework receipts already own the meta
    storage wrapper, so no additional TensorImpl or storage owner is needed.
    """
    for i, (value, ref) in enumerate(zip(tape.input_leaves, tape.input_refs, strict=True)):
      receipt = self.workspaces.framework.observed_allocation(value)
      if (receipt is not None and getattr(value, 'constant', None) is None
          and not (value.requires_grad or value.is_conj() or value.is_neg())
          and value.layout == torch.strided and value.is_inference()):
        geometry = self._describe(value)
        self._input_receipts[geometry.storage_token] = receipt
        tape.input_leaves[i] = tape.tensors[ref.id] = geometry

  def finish_discovery(self):
    """Record a necessary but unobserved steady variant outside the model IR."""
    self._finish_execution_counts()
    from torch._guards import detect_fake_mode
    from vecops.graph import GraphCapture
    from vecops.graph.torch import register_inputs,register_module_state,record_torch
    from vecops.graph._discovery import _compiler_bookkeeping
    mode=detect_fake_mode()
    for region in self.regions:
      if len(region.projections)!=1:continue
      # Preserve model liveness/access frequencies: this variant is needed by
      # the executor, but was not another iteration in the observed model.
      with _compiler_bookkeeping(),mode,self.policy.execution_context(),self.policy.bind_context(region.shard):
        parent=GraphCapture(region.name+':complete-variant')
        with parent:
          register_inputs(parent,(region.first_args,region.values))
          register_module_state(parent, region.owner, fake_mode=mode, lazy=True)
          with record_torch(parent):
            self._depth+=1
            try:self._record_region(parent,region,region.first_args)
            finally:
              self._depth -= 1
              parent._pending_state.clear()
        parent.finish()

  def observe_native(self, registration, arguments):
    if self._projection is not None:
      self._projection.record_native(registration,arguments)
      return
    # Projection owns native calls inside captured regions. An ATen redirect
    # outside those regions is an ordinary eager user and must be admitted too.
    if self._depth:
      return
    # Store all runtime scalars as well as tensor geometry. Artifact request
    # deduplication deliberately ignores scalars; workspace queries may not.
    from vecops.graph.torch import tensor_metadata
    descriptors, key = [], []
    for value in arguments:
      if isinstance(value, torch.Tensor):
        m = tensor_metadata(value)
        descriptors.append(SimpleNamespace(metadata=m))
        key.append((m.shape, m.strides, m.dtype))
      else:
        descriptors.append(value)
        key.append(value)
    key=(registration.library,registration.name,tuple(key))
    self._pending_workspaces.setdefault(key,(registration,tuple(descriptors)))
    self._pending_workspace_phases.setdefault(key,set()).add(current_phase())
    self._pending_workspace_calls[key]=self._pending_workspace_calls.get(key,0)+1
    self._record_execution(self._pending_workspace_events.setdefault(key, []),
        registration.library+'::'+registration.name)

  def supports_address_only_restore(self):
    """Check that the recorded continuation can use CPU-only template geometry."""
    return self._restored and all(
        not isinstance(value, _TensorGeometry) or value.device.type == 'cpu'
        for region in self.regions for value in region.leaves)

  def prepare(self, graphs, *, address_only_restore=False, restore_regions=None):
    from torch._guards import detect_fake_mode
    mode = detect_fake_mode()
    if address_only_restore:
      if (mode is not None or restore_regions is None
          or not self.supports_address_only_restore()):
        raise RuntimeError('address-only restore requires a restored CPU continuation')
    elif mode is None or not getattr(mode, '_vecops_metadata_no_numeric', False):
      raise RuntimeError('metadata regions require strict metadata_mode()')
    if self._consumed:
      raise RuntimeError('metadata regions have already been consumed')
    self._finish_execution_counts()
    self._consumed = True
    self.workspaces._phase_order=list(self.phase_order)
    for pending_key,(registration, arguments) in self._pending_workspaces.items():
      operation = registration.torch_op[0]
      if operation is None:
        raise RuntimeError('metadata workspace bridge is not ready')
      # Descriptors are already storage free and include schema defaults/specs.
      key = (str(operation._schema), len(self.workspaces.requests))
      self.workspaces._record_request(key,operation,arguments,
          self._pending_workspace_phases.get(pending_key,{None}),
          self._pending_workspace_calls.get(pending_key,1))
    self._pending_workspaces.clear()
    self._pending_workspace_phases.clear()
    self._pending_workspace_calls.clear()
    # Recreate alias groups without allocating CPU payloads. Do not carry an
    # old FakeTensorMode's parameter memo across resource-backed state relocation.
    def prepare_regions(*, address_only=False):
      from ._metadata import template_prototype_storage
      storages = {key: receipt.storage for key, receipt in self._input_receipts.items()}
      objects = {}
      def fresh(value):
        if not isinstance(value, _TensorGeometry):
          return value
        if value.object_token not in objects:
          if value.storage_token not in storages:
            storages[value.storage_token] = (
                template_prototype_storage(value.storage_bytes) if address_only
                else torch.empty(value.storage_bytes, dtype=torch.uint8,
                                 device=value.device).untyped_storage())
          objects[value.object_token] = torch.empty(0, dtype=value.dtype, device=value.device).set_(
              storages[value.storage_token], value.offset, value.shape, value.strides)
        return objects[value.object_token]

      for region in self.regions:
        if len(region.projections)==2:
          for capture in region.projections:
            tape = capture._torch_replay_tape
            tape.input_leaves = [fresh(value) for value in tape.input_leaves]
            tape.tensors = {key: fresh(value) for key, value in tape.tensors.items()}
          graphs._adopt_metadata_region(region)
          continue
        args, kwargs = tree_unflatten([fresh(x) for x in region.leaves], region.spec)
        precision = torch.get_float32_matmul_precision()
        if precision != region.math_precision:
          raise RuntimeError(
              f'metadata region {region.name!r} requires Torch FP32 matmul precision '
              f'{region.math_precision}; process uses {precision}')
        phase_token = _phase.set(region.phase)
        try:
          with self.policy.bind_context(region.shard):
            options = {key: value for key, value in region.options.items() if key != 'repeat_metadata'}
            for _ in range(region.calls):
              graphs.call(region.name, region.owner, region.function, *args,
                          **options, **kwargs)
          graphs._set_metadata_execution_count(region)
        finally:
          _phase.reset(phase_token)

    started = time.perf_counter()
    try:
      if self._restored and restore_regions is not None:
        restore_regions(prepare_regions, address_only=address_only_restore)
      else:
        prepare_regions()
    finally:
      self.regions.clear()
      self._objects.clear()
      self._storages.clear()
      self._input_receipts.clear()
    return self.workspaces, time.perf_counter()-started
