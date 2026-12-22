# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold binding for the dynamic CPU byte-copy grids and exported lanes."""
from functools import lru_cache
import os

from . import _build_session
from ._lane_artifact import export_lane, resolve_artifact, resolve_lane

_COPY_GRAIN = 65536
_affine_full_writes = set()


def byte_copy_kernel(vector_token):
  from ._installation import preparation_compiler

  return _byte_copy_kernel(vector_token, preparation_compiler(), _build_session.kernel_binding_scope())


@lru_cache(maxsize=64)
def _byte_copy_kernel(vector_token, compiler, generation):
  # A team/ISA artifact covers all row layouts, worker grants and grains.
  from vecops import language as T

  @T.jit(out_idx=[1], compiler=compiler)
  def factory():
    Rows, Width = T.dynamic(lower=0), T.dynamic(lower=0)
    SourceStride, TargetStride = T.dynamic(lower=0), T.dynamic(lower=0)

    @T.template(source='graph/_CacheTransfer.cpp', recipe_id='prepared-byte-transfer')
    def kernel(source:T.Tensor((Rows, Width), (SourceStride, 1), T.uint8),
               target:T.Tensor((Rows, Width), (TargetStride, 1), T.uint8),
               lanes:T.Tensor((1,), (1,), T.int64), grain:T.int64):
      pass
    return kernel

  return factory()


def prepare_byte_copy_lane(vector_token=None):
  """Resolve the raw callback in the shared byte transfer artifact."""
  if vector_token is None:
    from vecops._arm_vector_state import get_vector_state
    vector_token = get_vector_state().env_token
  return _prepare_byte_copy_lane(vector_token, byte_copy_parallelism(), _build_session.kernel_binding_scope())


def byte_copy_arguments():
  import vecops

  return (vecops.TensorMeta((1, 1), dtype='uint8'),
          vecops.TensorMeta((1, 1), dtype='uint8', access=vecops.TensorAccess.output),
          vecops.TensorMeta((1,), dtype='int64'), _COPY_GRAIN)


def collect_byte_copy(*, record_graph=True):
  """Request the same row artifact used by weight publication and replay."""
  from ._arm_vector_state import get_vector_state
  from ._installed_kernels import installed_kernel
  from ._precompile import maybe_collect_call

  token = get_vector_state().env_token
  if installed := installed_kernel('byte_rows', token, copy_workers=byte_copy_parallelism()):
    maybe_collect_call(installed.operator, installed.definition, byte_copy_arguments(), {}, record_graph=record_graph)
  else:
    compiled = byte_copy_kernel(token)
    maybe_collect_call(compiled.operator.native, compiled.kernel_def._native(),
                       byte_copy_arguments(), compiled._core.specialization_values,
                       source=str(compiled.operator.source), record_graph=record_graph)


def _copy_call(arguments, values=None):
  from vecops import _C

  *tensors, grain = arguments
  return _C.KernelCall([*(tensor._native() for tensor in tensors),
                        _C.Scalar.signed_integer(grain, _C.DType.int64)], values or {})


def record_byte_copy(root, worker_counts):
  from ._arm_vector_state import get_vector_state
  from ._installed_kernels import record_kernel

  compiled = byte_copy_kernel(get_vector_state().env_token)
  return record_kernel(root, compiled, _copy_call(byte_copy_arguments(), compiled._core.specialization_values),
                       worker_counts)


@lru_cache(maxsize=64)
def _prepare_byte_copy_lane(vector_token, parallelism, generation):
  from ._installed_kernels import installed_kernel

  symbol = 'vecops_graph_byte_copy_lane_v1'
  arguments = byte_copy_arguments()
  if installed := installed_kernel('byte_rows', vector_token, copy_workers=parallelism):
    return export_lane(installed.operator._resolve_artifact(_copy_call(arguments), parallelism), symbol)
  compiled = byte_copy_kernel(vector_token)
  call = _copy_call(arguments, compiled._core.specialization_values)
  return resolve_lane(compiled.operator, call, parallelism, symbol)


def byte_copy_parallelism():
  import torch

  from ._thread_pool import requested_workers
  return min(torch.get_num_threads(), requested_workers())


def _provider_key():
  # Torch binds the provider at schema registration. The adaptive process
  # pool and a fixed native team can have the same requested width today,
  # but they have different lifetime and resizing contracts.
  from . import _C, _schema_bridge

  mode = os.environ.get('VECOPS_THREAD_POOL', 'torch').strip().lower() or 'torch'
  selected = _schema_bridge._native_thread_pool
  if mode == 'native' and selected is not None and getattr(selected, "value", selected) == _C.cpu_thread_pool_address():
    return 'native_adaptive'
  return mode


@lru_cache(maxsize=64)
def _byte_row_operation(vector_token, parallelism, provider, generation):
  from ._installed_kernels import installed_kernel
  from ._schema_bridge import _load_pending_torch_bridges

  if installed := installed_kernel('byte_rows', vector_token, copy_workers=parallelism):
    name = f"copy_{installed.digest[:24]}_{provider.replace('-', '_')}_{parallelism}"
    operation = installed.register_torch(name, 'vecops_graph_transfer')
    installed.operator._resolve_artifact(_copy_call(byte_copy_arguments()), parallelism)
    _load_pending_torch_bridges()
    return operation._vecops_torch_op_holder[0]
  return _copy_operation(byte_copy_kernel(vector_token), byte_copy_arguments(), parallelism, provider)


def _copy_operation(compiled, arguments, parallelism, provider):
  """Bind the selected Torch provider without varying the source kernel."""
  from vecops._schema_bridge import compile_pending_torch_bridges, register_torch_operator

  operator = compiled.operator
  # Torch's registry pins the provider for a schema. A change in provider
  # width needs another registration, while the native artifact contract
  # remains shared by every copy plan using that team.
  name = f"copy_{compiled._core.cache_digest[:24]}_{provider.replace('-', '_')}_{parallelism}"
  operation = register_torch_operator('vecops_graph_transfer', name, operator,
      compiled.kernel_def._native(), compiler=operator.compiler, source=str(operator.source))
  resolve_artifact(operator, _copy_call(arguments, compiled._core.specialization_values), parallelism)
  compile_pending_torch_bridges()
  return operation._vecops_torch_op_holder[0]


@lru_cache(maxsize=64)
def _affine_copy_operation(rank, dtype, vector_token, parallelism, provider, generation):
  import vecops
  from vecops import language as T

  @T.jit(out_idx=[1])
  def factory():
    def axes():
      return tuple(T.dynamic(lower=0) for _ in range(rank))

    @T.template(source='graph/_AffineTransfer.cpp', recipe_id='affine-byte-transfer')
    def kernel(source:T.Tensor(axes(), axes(), dtype), target:T.Tensor(axes(), axes(), dtype),
               lanes:T.Tensor((1,), (1,), T.int64), grain:T.int64):
      pass
    return kernel

  geometry = (1,) * rank
  arguments = (vecops.TensorMeta(geometry, dtype=dtype),
               vecops.TensorMeta(geometry, dtype=dtype, access=vecops.TensorAccess.output),
               vecops.TensorMeta((1,), dtype='int64'), _COPY_GRAIN)
  operation = _copy_operation(factory(), arguments, parallelism, provider)
  _affine_full_writes.add(operation)
  return operation


def affine_full_write_arguments(function):
  """Indices completely written in logical element order by the affine grid."""
  return (1,) if function in _affine_full_writes else ()


def _copy_lanes(nbytes, parallelism, bytes_per_lane):
  return min(parallelism, max(1, (nbytes + bytes_per_lane - 1) // bytes_per_lane))


def prepare_affine_byte_copy(source, target=None):
  """Bind a copy for the source prototype's rank and dtype.

  The runtime operands have matching shapes and disjoint backing ranges.
  An optional target checks the pair's metadata during preparation.
  """
  import torch
  from vecops._arm_vector_state import get_vector_state
  from vecops._dtype import normalize_dtype

  if target is not None and (source.shape != target.shape or source.dtype != target.dtype):
    raise ValueError('affine copy requires matching shapes and dtypes')
  parallelism = byte_copy_parallelism()
  provider = _provider_key()
  operation = _affine_copy_operation(source.ndim, normalize_dtype(str(source.dtype).removeprefix('torch.')),
                                     get_vector_state().env_token, parallelism, provider,
                                     _build_session.kernel_binding_scope())
  lanes = torch.full((1,), _copy_lanes(source.nbytes, parallelism, _COPY_GRAIN), dtype=torch.int64, device='cpu')

  def copy(source, target):
    operation(source, target, lanes, _COPY_GRAIN)

  return copy


def prepare_byte_rows(*, grain=_COPY_GRAIN, bytes_per_lane=None, payload_bytes=None):
  """Bind disjoint CPU byte rows and optionally limit lanes by payload size.

  A zero grain divides the payload at destination cache-line boundaries.
  The same artifact covers all row sizes, lane grants and grain values.
  Supply ``payload_bytes`` to prepare a known lane count at binding time.
  """
  import torch
  from vecops._arm_vector_state import get_vector_state

  parallelism = byte_copy_parallelism()
  operation = _byte_row_operation(get_vector_state().env_token, parallelism,
                                  _provider_key(),
                                  _build_session.kernel_binding_scope())
  if bytes_per_lane is None or payload_bytes is not None:
    count = parallelism if bytes_per_lane is None else _copy_lanes(payload_bytes, parallelism, bytes_per_lane)
    lanes = torch.full((1,), count, dtype=torch.int64, device='cpu')

    def copy(source, target):
      operation(source, target, lanes, grain)
  else:
    lane_counts = {}

    def copy(source, target):
      count = _copy_lanes(source.numel(), parallelism, bytes_per_lane)
      lanes = lane_counts.get(count)
      if lanes is None:
        lanes = lane_counts[count] = torch.full((1,), count, dtype=torch.int64, device='cpu')
      operation(source, target, lanes, grain)

  return copy
