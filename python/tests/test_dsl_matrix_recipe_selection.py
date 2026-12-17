# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Matrix recipe and alias preservation coverage."""

import pytest
import vecops.language as T
from matrix_recipe_test_utils import matrix_template as template
from matrix_recipe_test_utils import statement_nodes as nodes
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend


@pytest.mark.parametrize("target", ["AVX512", "SME"])
def test_explicit_vector_recipe_retains_inline_dispatch(target):
  artifact = CPUBackend().lower(
    template(implementation="vector").ir, (), target=target
  )
  assert not any(isinstance(node, I.ExitRegion) and node.outlined for node in nodes(artifact.kernel.body))


@pytest.mark.parametrize("target", ["AVX512", "SME"])
def test_pointwise_kernel_keeps_default_mask_normalization(target):
  @T.template
  def pointwise(
    A: T.Tensor((17,), dtype=T.float32),
    C: T.Tensor((17,), dtype=T.float32, access="output"),
  ):
    T.store(C, T.load(A) + 1)

  artifact = CPUBackend().lower(pointwise.ir, (), target=target)
