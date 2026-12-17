# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Generic C++ memory resources, arenas, mappings and Python ownership helpers.

Machine-specific discovery facts are backend descriptors. The public planning
surface uses agents, memory pools, capacity groups, paths and explicit owners.
"""
from ._resource import (
  Pool,
  Runtime,
  allocate,
  configuration_identity,
  empty,
  relocate,
  set_placement_hint,
  current_runtime,
  default_runtime,
  inspect_linux_placement,
  read_hardware_template,
  native,
  tensor_view,
  use_runtime,
)

from ._placement import PlacementHint, prefer, require


def worker_buffer_alignment(access_alignment: int) -> int:
  """Return the native alignment for independently written worker buffers.

  The execution planner pads each worker's slot stride to this alignment.
  The result includes the platform's inter-NUMA isolation quantum.
  """
  from .. import _C

  from .._compiler import require_native_build_api

  require_native_build_api()
  if type(access_alignment) is not int:
    raise TypeError("access_alignment must be an integer")
  return _C._worker_buffer_alignment(access_alignment)


__all__ = [
  'PlacementHint', 'Pool', 'Runtime', 'allocate', 'empty', 'prefer', 'relocate', 'require', 'set_placement_hint', 'current_runtime', 'default_runtime', 'native', 'tensor_view', 'use_runtime',
  'configuration_identity', 'inspect_linux_placement', 'read_hardware_template', 'worker_buffer_alignment',
]
