# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Runtime-compiled ordered FP32 fold for immutable shared rank rows."""
from functools import lru_cache


@lru_cache(None)
def prepare_ordered_sum_lane(parallelism, vector_token):
  from vecops import language as T, TensorAccess, TensorMeta
  from ._output_transfer import _raw_lane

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
  compiled.explicit_torch_function()
  return _raw_lane(compiled, (
      TensorMeta((1, 1), dtype='float32'),
      TensorMeta((1,), dtype='float32', access=TensorAccess.output)),
      'vecops_graph_ordered_sum_float32_lane_v1')
