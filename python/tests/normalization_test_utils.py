# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Numerical oracles and guarded-region assertions for normalization tests."""

import numpy as np
from vecops.language._compiler import ir as I
from vecops.language._compiler.ir.traversal import nodes


def streaming_guard(kernel):
  return next(
    (
      node
      for node in nodes(kernel.body)
      if isinstance(node, I.If)
      and any(isinstance(child, I.For) and child.target.startswith("dsl_o_map_stream_") for child in nodes(node.body))
    ),
    None,
  )


def normalization_reference(inputs, kind):
  x = inputs.astype(np.float64)
  if kind in {"centered", "moments"}:
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
  if kind == "rmsnorm":
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)
  exponential = np.exp(x - x.max(axis=-1, keepdims=True))
  return exponential / exponential.sum(axis=-1, keepdims=True)
