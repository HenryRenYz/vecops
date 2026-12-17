# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Communication policy; hardware and process grants belong to MemoryRuntime."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from ..memory import PlacementHint


_SCHEMA = 'communication-policy/0.1'
_PROFILE_FIELDS = frozenset({'calibration', 'shared_page_profile'})


def _plain(value):
  if isinstance(value, Mapping):
    return {key: _plain(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [_plain(item) for item in value]
  return value


def _freeze(value):
  if isinstance(value, Mapping):
    return MappingProxyType({key: _freeze(item) for key, item in value.items()})
  if isinstance(value, (tuple, list)):
    return tuple(map(_freeze, value))
  return value


@dataclass(frozen=True)
class Policy:
  path: str | None = None
  communication: Mapping = field(default_factory=dict)
  fingerprint: str = field(init=False)

  def __post_init__(self):
    if not isinstance(self.communication, Mapping):
      raise ValueError('communication must be a mapping')
    comm = _plain(self.communication)
    self._validate(comm)
    workload = {key: value for key, value in comm.items() if key not in _PROFILE_FIELDS}
    identity = {'schema': _SCHEMA, 'communication': workload}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() if workload else 'automatic'
    object.__setattr__(self, 'communication', _freeze(comm))
    object.__setattr__(self, 'fingerprint', fingerprint)

  @classmethod
  def load(cls, path=None):
    path = path or os.environ.get('VECOPS_COMM_CONFIG')
    if not path:
      return cls()
    try:
      import tomllib
    except ImportError:
      import tomli as tomllib
    path = Path(path).expanduser().resolve()
    with path.open('rb') as stream:
      data = tomllib.load(stream)
    if unknown := set(data) - {'schema', 'communication'}:
      raise ValueError(f'unknown communication policy sections: {sorted(unknown)}; hardware belongs to MemoryRuntime')
    if data.get('schema', _SCHEMA) != _SCHEMA:
      raise ValueError('unsupported communication policy schema')
    return cls(str(path), data.get('communication', {}))

  @staticmethod
  def _validate(comm):
    supported = {'algorithm', 'initial_capacity_bytes', 'relay_threshold_bytes', 'chunk_bytes', 'small_copy',
                 'timeout_ms', 'calibration', 'shared_page_profile', 'copy_schedule', 'early_snapshot', 'minimum_gain',
                 'stage_us', 'sync_warmup', 'sync_rounds', 'sdma_min_bytes', 'sdma_min_strided_run_bytes',
                 'sdma_cross_engine_only', 'sdma_numa_nodes',
                 'all_to_all'}
    if unknown := set(comm) - supported:
      raise ValueError(f'unsupported communication policy fields: {sorted(unknown)}')
    if comm.get('algorithm', 'auto') not in {'auto', 'flat'}:
      raise ValueError('unknown communication algorithm; automatic candidates require resource/cost evidence')
    if comm.get('copy_schedule', 'auto') not in {'auto', 'peer'}:
      raise ValueError('copy_schedule must be auto or peer')
    for key in ('early_snapshot', 'sdma_cross_engine_only'):
      if key in comm and type(comm[key]) is not bool:
        raise ValueError(f'{key} must be a bool')
    nodes = comm.get('sdma_numa_nodes', [])
    if (not isinstance(nodes, list) or any(type(node) is not int or not 0 <= node <= 0xffffffff
                                           for node in nodes) or len(set(nodes)) != len(nodes)):
      raise ValueError('sdma_numa_nodes must be a list of distinct nonnegative Linux NUMA IDs')
    for key in ('initial_capacity_bytes', 'chunk_bytes', 'timeout_ms'):
      if key in comm and (type(comm[key]) is not int or comm[key] <= 0):
        raise ValueError(f'{key} must be a positive integer')
    if 'small_copy' in comm:
      band = comm['small_copy']
      if (not isinstance(band, dict) or set(band) != {'max_bytes', 'chunk_bytes'} or
          any(type(value) is not int or value <= 0 for value in band.values())):
        raise ValueError('small_copy requires positive integer max_bytes and chunk_bytes')
    for key in ('relay_threshold_bytes', 'sync_warmup', 'sdma_min_bytes', 'sdma_min_strided_run_bytes'):
      if key in comm and (type(comm[key]) is not int or comm[key] < 0):
        raise ValueError(f'{key} must be a nonnegative integer')
    if type(comm.get('sync_rounds', 7)) is not int or not 3 <= comm.get('sync_rounds', 7) <= 31:
      raise ValueError('sync_rounds must be an integer in [3,31]')
    if comm.get('sync_warmup', 3) > 31:
      raise ValueError('sync_warmup must not exceed 31')
    if 'stage_us' in comm and (type(comm['stage_us']) not in (float, int)
                             or not math.isfinite(comm['stage_us']) or comm['stage_us'] < 0):
      raise ValueError('stage_us must be finite and nonnegative')
    gain = comm.get('minimum_gain', .05)
    if type(gain) not in (float, int) or not math.isfinite(gain) or not 0 <= gain < 1:
      raise ValueError('minimum_gain must be in [0,1)')
    for key in _PROFILE_FIELDS:
      if key in comm and (not isinstance(comm[key], str) or not comm[key].strip()):
        raise ValueError(f'{key} must name a profile file')
    if 'all_to_all' in comm:
      tuning = comm['all_to_all']
      numeric = {'partition', 'min_remote_peers', 'min_lane_pressure', 'push_min_bytes',
                 'push_max_bytes', 'push_wave_peers', 'pull_min_bytes', 'pull_lane_numerator',
                 'pull_lane_denominator'}
      rules = ('fabric_rule', 'payload_service_rule')
      if not isinstance(tuning, dict) or set(tuning) - numeric - {*rules, 'staged'}:
        raise ValueError('invalid AllToAll calibration fields')
      if any(type(tuning[key]) is not int or not 0 <= tuning[key] <= (1 << 63)-1
             for key in numeric & tuning.keys()):
        raise ValueError('AllToAll calibration requires nonnegative integer dimensions')
      if any(not isinstance(tuning.get(key, ''), str) for key in rules) or type(tuning.get('staged', False)) is not bool:
        raise ValueError('invalid AllToAll fabric rule or staged setting')
      if not tuning.get('min_remote_peers') or not tuning.get('min_lane_pressure'):
        raise ValueError('AllToAll calibration requires a positive peer and lane pressure floor')
      if not 0 < tuning.get('pull_lane_numerator', 1) <= tuning.get('pull_lane_denominator', 1) <= 0xffffffff:
        raise ValueError('invalid AllToAll pull lane ratio')
      if tuning.get('push_wave_peers') and not 0 < tuning.get('push_min_bytes', 0) <= tuning.get('push_max_bytes', 0):
        raise ValueError('invalid AllToAll push byte range')
      if tuning.get('pull_lane_numerator', 1) < tuning.get('pull_lane_denominator', 1) and not tuning.get('pull_min_bytes'):
        raise ValueError('AllToAll pull tuning requires a positive byte floor')

  def profile_path(self, key):
    if not (name := self.communication.get(key)):
      return None
    path = Path(name).expanduser()
    return path if path.is_absolute() or self.path is None else Path(self.path).parent / path

  def describe(self):
    return {'path': self.path, 'fingerprint': self.fingerprint, 'communication': _plain(self.communication)}


@dataclass(frozen=True)
class Hints:
  """Explicit performance policy; never grant alias or lifetime permissions."""
  reuse: str = 'unknown'
  tag: str = ''
  copy_levels: tuple[int, ...] | None = None

  def __post_init__(self):
    if self.copy_levels is not None and (not self.copy_levels or any(type(v) is not int or v not in (0, 1) for v in self.copy_levels)):
      raise ValueError('copy_levels must be a nonempty tuple of share=0/copy=1 modes')


@dataclass
class Options:
  config: str | None = None
  threads: int = 0
  timeout_ms: int | None = None
  comm_cpu: int | None = None
  payload_placement: PlacementHint | None = None

  def operation_timeout_ms(self, policy, *, default=120_000):
    timeout = self.timeout_ms
    if timeout is None:
      timeout = policy.communication.get('timeout_ms', default)
    if type(timeout) is not int or timeout <= 0:
      raise ValueError('VecOps communication timeout must be a positive integer')
    return timeout

  def for_world_group(self):
    # The native deadline should surface its error before c10d's outer wait.
    timeout = self.operation_timeout_ms(Policy.load(self.config))
    return replace(self, timeout_ms=timeout), timedelta(milliseconds=timeout, seconds=60)

  @classmethod
  def from_file(cls, path, **kwargs):
    Policy.load(path)
    return cls(str(Path(path).expanduser().resolve()), **kwargs)
