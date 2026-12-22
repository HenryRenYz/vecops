# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Thin Python ownership adapters for the C++ memory resource runtime.

Resource discovery, capacity admission, physical allocation and mapping live in
C++. Graph policies consume ``native`` value objects and the runtime queries;
this module neither recognizes CPU hierarchy names nor ranks memory tiers.
"""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from hashlib import sha256
from threading import RLock

from .. import _C

native = _C.memory


def _contract_value(item, native_fields=None):
  """Encode public native value fields without addresses, epochs or owners."""
  if item is None or type(item) in (str, bool, int, float):
    return item
  if native_fields is None:
    native_fields = {}
  if isinstance(item, dict):
    return {key: _contract_value(value, native_fields) for key, value in sorted(item.items())}
  if isinstance(item, (tuple, list)):
    return [_contract_value(value, native_fields) for value in item]
  if isinstance(getattr(item, 'name', None), str):
    return [type(item).__name__, item.name]
  cls = type(item)
  # Native graph rows have fixed public attributes per type. Discover the
  # names once per contract, and read each row's values independently.
  if cls.__module__ == native.__name__ and not hasattr(item, '__dict__'):
    names = native_fields.get(cls)
    if names is None:
      names = native_fields[cls] = tuple(name for name in dir(item) if not name.startswith('_'))
  else:
    names = (name for name in dir(item) if not name.startswith('_'))
  return {name: _contract_value(value, native_fields) for name in names
          if not callable(value := getattr(item, name))}


def _hardware_path(reference):
  text = str(reference)
  if not text.startswith('sdk:'):
    return Path(reference).expanduser().absolute()
  name = text.removeprefix('sdk:')
  if not name or name != Path(name).name or not name.endswith('.toml'):
    raise ValueError('a hardware SDK resource must name one installed TOML file')
  package = Path(_C.__file__).absolute().parent
  path = package / '_sdk/share/vecops/memory/hardware' / name
  if not path.is_file():
    raise FileNotFoundError(f'installed vecops hardware resource {name!r} is missing from {package}')
  return path


def read_hardware_template(reference: str | Path) -> str:
  """Read canonical hardware TOML with its referenced fragment resolved.

  Explicit paths and ``sdk:<filename>.toml`` use the same native reader.
  The assembled text identifies shared service and placement declarations.
  """
  from .._compiler import require_native_build_api

  require_native_build_api()
  return native.read_hardware_template(str(_hardware_path(reference)))


def inspect_linux_placement(hardware_file: str | Path | None = None, *, options=None):
  """Bind actual Linux resources for launch validation without a ledger."""
  from .._compiler import require_native_build_api

  require_native_build_api()
  return native.inspect_linux_runtime(
    None if hardware_file is None else str(_hardware_path(hardware_file)),
    native.LinuxRuntimeOptions() if options is None else options)


def configuration_identity(hardware=None, policy=None, calibration=None):
  """Return content identities for a Linux runtime's three configuration sources."""
  if (policy or calibration) and not hardware:
    raise ValueError('memory policy and calibration require a hardware template')
  return {
    'hardware': None if hardware is None else sha256(read_hardware_template(hardware).encode()).hexdigest(),
    'policy': None if policy is None else sha256(Path(policy).read_bytes()).hexdigest(),
    'calibration': None if calibration is None else sha256(Path(calibration).read_bytes()).hexdigest(),
  }


def value(type_name: str, **fields):
  """Construct a native value; byte quantities and offsets remain integers."""
  result = getattr(native, type_name)()
  for name, item in fields.items():
    setattr(result, name, item)
  return result


class Runtime:
  """Own one native runtime; construction from a certified runtime is explicit.

  Multi-process launchers pass the same private ``capacity_directory`` in native
  ``LinuxRuntimeOptions`` to coordinate physical roots on this host. Policies and
  hardware templates contain no rank-local address or hostname.
  """

  def __init__(self, runtime):
    if not isinstance(runtime, native.MemoryRuntime):
      raise TypeError('Runtime requires a native MemoryRuntime')
    self.native = runtime
    self._configuration = {}
    self._fixed_scope_runtime = None
    self._fixed_contract = None
    self._fixed_contract_fingerprint = None
    self._arena_selection = RLock()
    self._automatic_pools = {}
    self._placement_candidates = {}

  @classmethod
  def discover(cls, hardware_file: str | Path | None = None, *, options=None):
    from .._compiler import require_native_build_api

    require_native_build_api()
    configuration = configuration_identity(hardware_file)
    result = cls(native.discover_linux_runtime(
      None if hardware_file is None else str(_hardware_path(hardware_file)),
      native.LinuxRuntimeOptions() if options is None else options))
    if configuration != configuration_identity(hardware_file):
      raise ValueError('hardware template changed while opening the Linux runtime')
    result._configuration = {'hardware': configuration['hardware']}
    result._fixed_scope_runtime = result.native
    return result

  @classmethod
  def open(cls, hardware_file: str | Path, *, policy_file=None, calibration_file=None, options=None):
    from .._compiler import require_native_build_api

    require_native_build_api()
    configuration = configuration_identity(hardware_file, policy_file, calibration_file)
    result = cls(native.open_runtime(str(_hardware_path(hardware_file)),
      None if policy_file is None else str(policy_file),
      None if calibration_file is None else str(calibration_file),
      native.LinuxRuntimeOptions() if options is None else options))
    if configuration != configuration_identity(hardware_file, policy_file, calibration_file):
      raise ValueError('memory configuration changed while opening the Linux runtime')
    result._configuration = configuration
    result._fixed_scope_runtime = result.native
    return result

  @property
  def policy_configured(self) -> bool:
    """Whether an application policy file was used to open this runtime."""
    return self._configuration.get('policy') is not None

  def contract(self):
    """Stable cache identity for resources, process grants and configured limits.

    Current free bytes, ledger epochs, participant IDs and virtual addresses do
    not describe program semantics and are excluded. Admission still uses a
    fresh snapshot when a cached graph is instantiated.
    """
    if self.native is not self._fixed_scope_runtime:
      contract, limits = self._resource_contract()
    else:
      # The Linux factories bind the graph, grants and hard limits for the
      # runtime's lifetime. Free capacity still comes from live snapshots.
      with self._arena_selection:
        if self._fixed_contract is None:
          contract, limits = self._resource_contract()
          self._fixed_contract = json.dumps(contract), tuple(limits)
        else:
          encoded, limits = self._fixed_contract
          contract = json.loads(encoded)
    return dict(contract, limits=list(limits), configuration=dict(self._configuration))

  def contract_fingerprint(self):
    """Return the SHA-256 of the canonical JSON public resource contract."""
    with self._arena_selection:
      fixed = type(self) is Runtime and self.native is self._fixed_scope_runtime
      cached = self._fixed_contract_fingerprint if fixed else None
      if cached is not None and cached[0] == self._configuration:
        return cached[1]
      data = json.dumps(self.contract(), sort_keys=True, separators=(',', ':'),
                        allow_nan=False)
      digest = sha256(data.encode()).hexdigest()
      # Linux factories bind this scope and its configuration before exposing
      # the runtime. Dynamic runtimes keep taking a fresh contract.
      if fixed:
        self._fixed_contract_fingerprint = dict(self._configuration), digest
      return digest

  def _resource_contract(self):
    view = self.view()
    return ({'graph': _contract_value(view.graph),
      'executable_agents': list(view.executable_agents),
      'allocatable_pools': list(view.allocatable_pools),
      'allocation_tiers': dict(view.allocation_tiers),
      'borrow_pools': sorted(view.borrow_pools),
      'accessible_pools': list(view.accessible_pools),
      'execution_slots': dict(view.execution_slots)},
      sorted(self.native.group_hard_limits().items()))

  def __getattr__(self, name):
    return getattr(self.native, name)

  def view(self, scope=None):
    return self.native.view(self.native.current_scope() if scope is None else scope)

  def snapshot(self, view=None, *, caches=()):
    return self.native.snapshot(self.view() if view is None else view, list(caches))

  def create_arena(self, domain: str, *, view=None, allowed_pools: Sequence[str] = (),
                   hard_limit: int | float = 1.0, initial: int | float = 0,
                   grow_by_bytes: int = 16 << 20, retain_idle_bytes: int = 64 << 20,
                   page_bytes: int = 0, remappable: bool = True, allow_growth: bool = True,
                   allow_domain_fallback: bool = True):
    options = value('ArenaOptions', domain=domain, allowed_pools=list(allowed_pools),
      hard_limit=value('Limit', bytes_or_capacity_fraction=hard_limit),
      initial=value('Preallocate', bytes_or_limit_fraction=initial),
      grow_by_bytes=grow_by_bytes, retain_idle_bytes=retain_idle_bytes, page_bytes=page_bytes,
      backing=native.BackingMode.shareable_remappable if remappable else native.BackingMode.private_memory,
      allow_growth=allow_growth, allow_domain_fallback=allow_domain_fallback)
    return self.native.create_arena(self.view() if view is None else view, options)

  def configured_pool(self, preferred_pool):
    """Return the uniquely registered explicit arena for this pool, if present."""
    with self._arena_selection:
      matching = []
      automatic = {pool.native.id for pool in self._automatic_pools.values()}
      for identity in self.arena_ids():
        if identity in automatic:
          continue
        arena = self.arena(identity)
        if preferred_pool in arena.allowed_pools:
          matching.append(arena)
      if len(matching) > 1:
        raise ValueError('multiple registered arenas cover the preferred pool')
      return Pool(matching[0], self) if matching else None

  def pool_for(self, preferred_pool, *, allowed_pools=(), require_configured=False):
    """Find a registered arena, or create one for the unconfigured pool/domain."""
    view = self.view()
    if preferred_pool not in view.allocatable_pools:
      raise ValueError('preferred pool is outside the allocation grant')
    pools = set(allowed_pools)
    if pools and (preferred_pool not in pools or pools.difference(view.allocatable_pools)):
      raise ValueError('requested pools must include the preference and stay within the allocation grant')
    with self._arena_selection:
      existing = self.configured_pool(preferred_pool)
      if existing is not None:
        return existing
      if require_configured:
        raise ValueError('configured memory policy has no arena for the preferred pool')
      domains = [domain for domain in view.graph.domains if preferred_pool in domain.members]
      if len(domains) > 1:
        raise ValueError('multiple allocation domains contain the preferred pool; select an arena')
      domain = domains[0].id if domains else preferred_pool
      domain_members = set(domains[0].members) if domains else {preferred_pool}
      explicit = tuple(sorted(pools)) if pools.difference(domain_members) else ()
      key = explicit or domain
      if key not in self._automatic_pools:
        # Eager reductions often cycle several large output Storage objects.
        # Retain the working set until trim or a competing runtime admission.
        self._automatic_pools[key] = Pool(self.create_arena(
            '' if explicit else domain, view=view, allowed_pools=explicit,
            retain_idle_bytes=1 << 30), self)
      return self._automatic_pools[key]

  def import_tensor(self, tensor, *, symbol: str, pool: str | None = None, read_only=False, view=None):
    """Import a CPU storage owner without inferring placement from its address.

    The descriptor uses the real accessible byte span, including positive stride
    gaps. Backend physical-identity checks still decide whether operands alias.
    """
    if tensor.device.type != 'cpu' or tensor.layout.__str__() != 'torch.strided':
      raise ValueError('host runtime requires a strided CPU tensor')
    if any(stride < 0 for stride in tensor.stride()):
      raise ValueError('negative tensor strides are unsupported')
    if tensor.numel() == 0:
      raise ValueError('empty tensors need no imported memory range')
    elements = 1 + sum((size-1)*stride for size, stride in zip(tensor.shape, tensor.stride()))
    address = value('VirtualAddress', address_space='host', value=tensor.data_ptr())
    external = native.ExternalMemoryView(symbol, address, elements*tensor.element_size(),
      tensor.untyped_storage(), pool, read_only)
    return self.native.import_memory(self.view() if view is None else view, external)


def tensor_view(buffer, *, shape, dtype, byte_offset: int = 0, strides=None):
  """Create a Torch view whose Storage retains the native buffer owner.

  PreparedAddresses buffers may represent reserved VA before materialization.
  The program binds physical storage before the returned tensor is accessed and
  retains the corresponding MemoryBinding through all uses/escaped outputs.
  """
  import math
  import torch
  if byte_offset < 0:
    raise ValueError('negative buffer offset')
  shape = tuple(int(size) for size in shape)
  if any(size < 0 for size in shape):
    raise ValueError('negative tensor size')
  element_bytes = torch.empty(0, dtype=dtype, device='cpu').element_size()
  if byte_offset % element_bytes:
    raise ValueError('buffer offset is not element aligned')
  if strides is None:
    count = math.prod(shape)
  else:
    strides = tuple(int(stride) for stride in strides)
    if len(strides) != len(shape) or any(stride < 0 for stride in strides):
      raise ValueError('strides must be nonnegative and match tensor rank')
    count = 0 if 0 in shape else 1 + sum((size-1)*stride for size, stride in zip(shape,strides))
  if count == 0:
    return torch.empty_strided(shape, strides, dtype=dtype, device='cpu') if strides is not None else torch.empty(shape,dtype=dtype, device='cpu')
  result = torch.frombuffer(buffer, dtype=dtype, count=count, offset=byte_offset)
  return result.reshape(shape) if strides is None else result.as_strided(shape,strides)


__all__ = ['Runtime', 'native', 'tensor_view', 'value']

# The active application owns the runtime lifetime; graph preparation and eager
# allocation resolve the same context rather than creating independent ledgers.
import contextvars
import os
import threading
from contextlib import contextmanager

_active_runtime = contextvars.ContextVar('vecops_memory_runtime', default=None)
_default_lock = threading.Lock()
_default_by_pid = {}


def current_runtime():
  return _active_runtime.get()


def default_runtime():
  pid = os.getpid()
  with _default_lock:
    if pid not in _default_by_pid:
      runtime = Runtime(native.default_workspace_runtime())
      runtime._configuration = configuration_identity(
        os.environ.get('VECOPS_MEMORY_HARDWARE') or None,
        os.environ.get('VECOPS_MEMORY_POLICY') or None,
        os.environ.get('VECOPS_MEMORY_CALIBRATION') or None)
      # default_workspace_runtime owns the same immutable Linux grants as open/discover.
      runtime._fixed_scope_runtime = runtime.native
      _default_by_pid[pid] = runtime
    return _default_by_pid[pid]


@contextmanager
def use_runtime(runtime):
  """Select one authority for graph, pools and ordinary native eager calls.

  This synchronous scope is thread-affine and must close in LIFO order; do not
  suspend an asyncio task while the scope is active. Cached fallback workspaces
  retire at each boundary, while explicit program bindings retain their owners.
  """
  if isinstance(runtime, native.MemoryRuntime):
    runtime = Runtime(runtime)
  if not isinstance(runtime, Runtime):
    raise TypeError('use_runtime requires a Runtime or native MemoryRuntime')
  scope = native._WorkspaceRuntimeScope(runtime.native)
  token = _active_runtime.set(runtime)
  try:
    yield runtime
  finally:
    try:
      scope.close()
    finally:
      _active_runtime.reset(token)


__all__ += ['current_runtime', 'default_runtime', 'use_runtime']


class Pool:
  """Eager tensor factory backed by one native arena.

  Dropping the final Tensor storage owner returns its page-aligned allocation to
  the C++ arena. Exported native aliases and in-flight completion tokens retain
  their ranges independently. ``trim`` discards eligible idle pages while active
  ranges retain their addresses.
  """
  def __init__(self, arena, runtime=None):
    if not isinstance(arena, native.MemoryArena):
      raise TypeError('Pool requires a native MemoryArena')
    self.native = arena
    self.runtime = runtime

  @classmethod
  def create(cls, runtime, domain, **options):
    runtime = runtime if isinstance(runtime, Runtime) else Runtime(runtime)
    return cls(runtime.create_arena(domain, **options), runtime)

  @property
  def page_bytes(self):
    return self.native.page_bytes

  def snapshot(self):
    return self.native.snapshot()

  def allocation_pools(self, *, preferred_pool=None, allow_domain_fallback=True, allowed_pools=()):
    """Resolve allocation candidates with the same policy as native allocation."""
    return tuple(self.native.allocation_pools(value('AllocateRequest', bytes=0, preferred_pool=preferred_pool,
      allow_domain_fallback=allow_domain_fallback, allowed_pools=list(allowed_pools))))

  def allocate(self, bytes, *, preferred_pool=None, allow_domain_fallback=True,
               allow_split=False, allowed_pools=(), placement=None):
    if placement is not None:
      from ._placement import PlacementHint, runtime_pools, select_pools
      if not isinstance(placement, PlacementHint):
        raise TypeError('placement must be a PlacementHint')
      if preferred_pool is not None or allowed_pools or not allow_domain_fallback:
        raise ValueError('placement replaces explicit arena pool selection options')
      if self.runtime is None:
        if placement.locality is not None:
          raise ValueError('locality requires a runtime-backed Pool')
        allowed_pools, preferences = select_pools(self.native.allowed_pools, (placement.record(),))
      else:
        allowed_pools, preferences = runtime_pools(self.runtime, placement, grant=self.native.allowed_pools)
      allowed_pools = (*preferences, *(pool for pool in allowed_pools if pool not in preferences))
    return self.native.allocate(value('AllocateRequest', bytes=bytes, preferred_pool=preferred_pool,
      allow_domain_fallback=allow_domain_fallback, allow_split=allow_split, allowed_pools=list(allowed_pools)))

  def empty(self, shape, *, dtype=None, preferred_pool=None, allow_domain_fallback=True,
            allow_split=False, allowed_pools=(), strides=None, requires_grad=False, placement=None):
    return _empty(shape, dtype, strides, requires_grad,
      lambda bytes: self.allocate(bytes, preferred_pool=preferred_pool,
        allow_domain_fallback=allow_domain_fallback, allow_split=allow_split,
        allowed_pools=allowed_pools, placement=placement))

  def trim(self, retain_idle_bytes=0):
    return self.native.trim(retain_idle_bytes)


__all__ += ['Pool']

def allocate(bytes, *, placement=None, runtime=None, allow_split=False):
  """Allocate from the current host runtime with a soft or hard placement hint."""
  from ._placement import single_pool_candidates
  if type(bytes) is not int or not 0 < bytes < 1 << 64:
    raise ValueError('allocation requires positive uint64 bytes')
  runtime = runtime or current_runtime() or default_runtime()
  with runtime._arena_selection:
    size_class = 1 << min(20, bytes.bit_length() - 1)
    key = placement, size_class
    if key not in runtime._placement_candidates:
      runtime._placement_candidates[key] = tuple(name for name, _, _ in
        single_pool_candidates(runtime, placement, bytes=size_class, mode=native.BackingMode.private_memory))
    candidates = runtime._placement_candidates[key]
  failure = None
  tried = set()
  for name in candidates:
    pool = runtime.configured_pool(name) if runtime.policy_configured else runtime.pool_for(name)
    if pool is None or pool.native.id in tried:
      continue
    tried.add(pool.native.id)
    allowed = tuple(candidate for candidate in candidates if candidate in pool.native.allowed_pools)
    try:
      return pool.allocate(bytes, allowed_pools=allowed, allow_split=allow_split)
    except RuntimeError as error:
      if not native._placement_capacity_rejected(str(error).partition(': ')[0]):
        raise
      failure = error
  if failure is not None:
    raise failure
  raise ValueError('placement has no eligible host pools')


def _empty(shape, dtype, strides, requires_grad, allocate_storage):
  import math
  import torch
  dtype = torch.get_default_dtype() if dtype is None else dtype
  shape = (shape,) if isinstance(shape, int) else tuple(shape)
  if any(type(size) is not int or size < 0 for size in shape):
    raise ValueError('tensor dimensions must be nonnegative integers')
  if strides is None:
    count = math.prod(shape)
  else:
    strides = tuple(strides)
    if len(strides) != len(shape) or any(type(stride) is not int or stride < 0 for stride in strides):
      raise ValueError('strides must be nonnegative integers matching tensor rank')
    count = 0 if 0 in shape else 1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
  element_bytes = torch.empty(0, dtype=dtype, device='cpu').element_size()
  if count == 0:
    result = (torch.empty_strided(shape, strides, dtype=dtype, device='cpu') if strides is not None
              else torch.empty(shape, dtype=dtype, device='cpu'))
  else:
    if count * element_bytes >= 1 << 64:
      raise OverflowError('tensor size exceeds uint64 byte range')
    result = tensor_view(allocate_storage(count * element_bytes), shape=shape, dtype=dtype, strides=strides)
  return result.requires_grad_(requires_grad)


def empty(shape, *, dtype=None, strides=None, requires_grad=False, placement=None, runtime=None, allow_split=False):
  """Create a Torch CPU tensor with its storage placed before the first write."""
  return _empty(shape, dtype, strides, requires_grad,
      lambda bytes: allocate(bytes, placement=placement, runtime=runtime, allow_split=allow_split))


def relocate(tensor, placement, *, runtime=None, allow_split=False):
  """Copy a strided CPU tensor into a newly placed contiguous storage."""
  import torch
  if tensor.device.type != 'cpu' or tensor.layout != torch.strided or tensor.is_quantized:
    raise ValueError('relocate requires an ordinary strided CPU tensor')
  target = empty(tensor.shape, dtype=tensor.dtype, placement=placement, runtime=runtime,
                 allow_split=allow_split)
  return target.copy_(tensor)


def set_placement_hint(tensor, placement):
  """Attach placement to an unbound graph storage, shared by all its views."""
  from ._placement import PlacementHint
  from ..graph import current_capture
  if not isinstance(placement, PlacementHint):
    raise TypeError('placement must be a PlacementHint')
  capture = current_capture()
  if capture is None:
    raise ValueError('placement hints after allocation require graph capture; use relocate for a live tensor')
  storage = capture.storages[capture.tensors[capture.tensor_id(tensor)].storage_id]
  if storage.external or storage.persistent:
    raise ValueError('placement hints require graph-owned storage; relocate borrowed storage explicitly')
  records = storage.annotations.setdefault('placement_hints', [])
  if not any(tuple(names) == placement.required and tuple(prefs) == placement.preferred and
             locality == placement.locality for names, prefs, locality in records):
    records.append(placement.record())
  return tensor


__all__ += ['allocate', 'empty', 'relocate', 'set_placement_hint']
