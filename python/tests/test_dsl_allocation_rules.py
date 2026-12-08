# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Mutable locals cannot smuggle runtime scalar payloads into replay shapes."""

import pytest
import vecops.language as T
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.frontend.parser import lower


@pytest.mark.parametrize("conditional", [False, True])
def test_allocation_mutated_metadata_local_is_not_a_replay_key(conditional):
  @T.template
  def kernel(A: T.Tensor((7,), dtype=T.float32), extra: int,
             Out: T.Tensor((1,), dtype=T.float32, access="output")):
    extent = A.shape[0]
    if conditional:
      if extra > 0:
        extent = extent + extra
    else:
      extent = extent + extra
    scratch = T.alloc((extent,))
    for i in T.grid(extent):
      T.store(scratch[i], T.load(A[i % 7]))
    T.store(Out[0], T.reduce_add(T.load(scratch)))

  with pytest.raises(TypeError, match="metadata-only capacity bound"):
    CPUBackend().lower(kernel.ir, (2,))


def test_allocation_immutable_metadata_expression_remains_legal():
  rows = T.dynamic(lower=0)

  @T.template
  def kernel(A: T.Tensor((rows, 7), dtype=T.float32)):
    extent = A.shape[0] + 2
    T.alloc((T.worker_capacity(), extent, *A.shape[1:]))

  lower(kernel.ir)


def test_allocation_site_can_follow_payload_dependent_early_return():
  @T.template
  def kernel(skip: T.int32):
    if skip:
      return
    T.alloc((4,))

  lower(kernel.ir)


def test_tuple_slice_rejects_runtime_bound():
  @T.template
  def kernel(A: T.Tensor((7, 9), dtype=T.float32), begin: int):
    T.alloc(A.shape[begin:])

  with pytest.raises(TypeError, match="tuple slice bounds"):
    lower(kernel.ir)
