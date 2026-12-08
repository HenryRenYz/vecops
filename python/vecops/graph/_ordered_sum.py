# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Runtime-compiled ordered FP32 fold for immutable shared rank rows."""
from functools import lru_cache

from .._lane_artifact import resolve_lane


@lru_cache(None)
def prepare_ordered_sum_lane(parallelism, vector_token):
  from vecops import _C, language as T, TensorAccess, TensorMeta

  @T.jit(out_idx=[1])
  def factory():
    Ranks, Elements = T.dynamic(lower=1), T.dynamic(lower=1)
    SumWorkers = T.Const(parallelism)

    @T.template(source='_OrderedSum.cpp', recipe_id='ordered-float32-rank-fold-v1')
    def kernel(rows: T.Tensor((Ranks, Elements), dtype=T.float32),
               output: T.Tensor((Elements,), dtype=T.float32)):
      SumWorkers

    return kernel

  compiled = factory()
  arguments = (
      TensorMeta((1, 1), dtype='float32'),
      TensorMeta((1,), dtype='float32', access=TensorAccess.output))
  call = _C.KernelCall([argument._native() for argument in arguments], compiled._core.specialization_values)
  return resolve_lane(compiled.operator, call, parallelism, 'vecops_graph_ordered_sum_float32_lane_v1')
