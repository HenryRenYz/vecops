# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Allocation and history fixtures for workspace compiler tests."""

import vecops.language as T


def branch_local_buffer_template():
  n = T.dynamic(lower=1)

  @T.template
  def kernel(A: T.Tensor((n,), dtype=T.float32), C: T.Tensor((n,), dtype=T.float32, access="output"), flag: int):
    old = T.load(A)
    if flag > 0:
      scratch = T.alloc((n,), dtype=T.float32)
      for _ in T.serial(3, unroll=1):
        T.store(scratch, old + 1)
      T.store(C, T.load(scratch))
    else:
      T.store(C, old)
    # An overlapping C write must not make old observe the updated input.
    T.store(C, T.load(C) + old)

  return kernel
