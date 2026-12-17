# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Install the native CPU Storage allocator in an inference worker."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from threading import Lock

from .._installed_torch import installed_extension

_lock = Lock()
_binding = None
_installed = None


def cpu_storage_pools(runtime):
  """Return the installed worker allocator's ordered, effective pool set."""
  owner = os.getpid(), getattr(runtime, 'native', runtime)
  installed = _installed
  if installed is not None and installed[:2] == owner:
    return installed[2]
  return ()


def cpu_storage_arena(runtime):
  """Return the arena that can redeem this worker's framework budget."""
  owner = os.getpid(), getattr(runtime, 'native', runtime)
  installed = _installed
  return installed[3] if installed is not None and installed[:2] == owner else None


def install_cpu_allocator(runtime, *, preferred_pool, allowed_pools=()):
  """Route subsequent Torch CPU Storage allocations into the selected arena."""
  import torch

  global _binding, _installed
  with _lock:
    if _binding is None:
      installed = installed_extension('libvecops_torch_rt.so', torch)
      if installed is None or not installed[1].get('allocator'):
        raise RuntimeError('the VecOps SDK must include the native Torch CPU allocator')
      extension, _ = installed
      spec = spec_from_file_location('vecops.libvecops_torch_rt', extension)
      module = module_from_spec(spec)
      spec.loader.exec_module(module)
      _binding = module
    pool = runtime.pool_for(preferred_pool, allowed_pools=allowed_pools,
                            require_configured=runtime.policy_configured)
    allowed = tuple(name for name in allowed_pools if name in pool.native.allowed_pools)
    candidates = pool.allocation_pools(preferred_pool=preferred_pool, allowed_pools=allowed)
    _binding.install(pool.native, preferred_pool, candidates)
    _installed = (os.getpid(), runtime.native, candidates, pool.native)


def install_framework_cpu_allocator(runtime):
  """Install the CPU Storage allocator using the active framework pool grant."""
  from ._placement import single_pool_candidates
  from ._resource import native
  from .placement import _managed_framework_pools, default_working_pools, framework_preferred_pool

  preferred = framework_preferred_pool()
  if preferred is None:
    (preferred, *_) = default_working_pools(runtime, include_domain_fallback=False)
  candidates = _managed_framework_pools(runtime, preferred)
  if preferred not in candidates:
    candidates = (preferred, *candidates)
  configured = runtime.configured_pool(preferred)
  if configured is None:
    backing = native.BackingMode.shareable_remappable
  else:
    backing = configured.native.backing_mode
    candidates = tuple(pool for pool in candidates if pool in configured.native.allowed_pools)
  ordered = tuple(pool for pool, _, _ in single_pool_candidates(runtime, grant=candidates, mode=backing))
  if preferred not in ordered:
    raise ValueError('preferred framework pool cannot back the CPU Storage arena')
  install_cpu_allocator(runtime, preferred_pool=preferred, allowed_pools=ordered)
