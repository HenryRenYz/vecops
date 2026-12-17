# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Source-level contracts for visible normalization, workspace and SDPA."""

import re

import vecops.language as T
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def test_row_statistics_are_hoisted_out_of_elementwise_consumers():
  @T.template
  def kernel(
    A: T.Tensor((17, 65), dtype=T.float32),
    Mask: T.Tensor((17, 65), dtype=T.int32),
    C: T.Tensor((17, 65), dtype=T.float32, access="output"),
  ):
    T.store(C, T.library.softmax(A, Mask, accuracy="fast") * 2 + 1)

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  assert "dsl_o_map_1_row" in source
  assert "denominator" in source
  assert "axis_acc" not in source
  assert "ops::Softmax" not in source


def test_streamed_attention_keeps_named_vectors_and_inline_callbacks():
  @T.template
  def kernel(
    Q: T.Tensor((3, 16), dtype=T.bfloat16),
    K: T.Tensor((13, 16), dtype=T.bfloat16),
    V: T.Tensor((13, 7), dtype=T.bfloat16),
    C: T.Tensor((3, 7), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(Q, K, V, C, block_k=4, causal=True)

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  assert not re.search(r"(?:Vec|Mask)<[^;\n]+>\s+\w+\s*\[", source)
  assert not re.search(r"(?:array|vector)<\s*vecops::vec::(?:Vec|Mask)", source)
  for line in source.splitlines():
    if "[&](" in line:
      assert "VECOPS_INLINE_LAMBDA" in line or "VECOPS_KERNEL_LAMBDA" in line
  assert "ops::Attention" not in source
  assert "dsl_recipe_dot_" in source
  assert "vecops::vec::fmadd" in source


def test_streamed_attention_selects_a_blocked_rescale_for_sve():
  from vecops._arm_vector_state import VectorState

  @T.template
  def kernel(Q: T.Tensor((32, 8), dtype=T.float32), K: T.Tensor((32, 8), dtype=T.float32),
             V: T.Tensor((32, 4), dtype=T.float32), C: T.Tensor((32, 4), dtype=T.float32, access="output")):
    T.library.scaled_dot_product_attention(Q, K, V, C, block_k=32)

  arm = CPUBackend().lower(kernel.ir, (3,), target="SME",
                           options={"_vector_state": VectorState(64, 64)}).source
  x86 = CPUBackend().lower(kernel.ir, (3,), target="AVX512").source
  assert re.search(r"auto dsl_f_delta_\d+\s*=", arm)
  assert re.search(r"auto dsl_f_rescale_\d+\s*=", x86)
  assert "auto dsl_f_rescale_" not in arm


def test_executor_only_kernels_keep_an_empty_scratch_contract():
  @T.template
  def kernel(C: T.Tensor((11,), dtype=T.int64, access="output")):
    for i in T.grid(11):
      C[i] = i

  source = CPUBackend().lower(kernel.ir, ()).source
  assert "#define VECOPS_DSL_SCRATCH_PLAN 1" in source
  assert "#define VECOPS_DSL_LEADER_PLAN" not in source
  assert "dsl_workspace.thread_pool()" in source
  assert "alloc_scratch" not in source


def test_constant_helper_returns_keep_compile_time_identity():
  @T.func
  def constant():
    count = 7
    return count == 7

  @T.template
  def kernel(C: T.Tensor((1,), dtype=T.int64, access="output"), stop: int):
    T.static_assert(constant())
    value = 0
    for i in T.serial(stop):
      value = value + i
    C[0] = value

  source = CPUBackend().lower(kernel.ir, ()).source
  assert "helper_result" not in source
  assert re.search(r"auto dsl_f_value_\d+ = std::int64_t\{0\}", source)


def test_constant_between_grids_needs_no_publication_barrier():
  @T.template
  def kernel(
    C: T.Tensor((11,), dtype=T.float32, access="output"),
    D: T.Tensor((11,), dtype=T.float32, access="output"),
  ):
    for i in T.grid(11):
      C[i] = float(i)
    scale = 3.0
    for i in T.grid(11):
      D[i] = float(i) * scale

  source = CPUBackend().lower(kernel.ir, ()).source
  assert "shared grid team" in source
  assert "publish single-worker scalar" not in source


def test_attention_exp_masks_invalid_scores_before_validation(tmp_path):
  import numpy as np
  from dsl_test_utils import make_compiler
  from vecops.language._library.attention import _update_attention_rows

  @T.template
  def kernel(S: T.Tensor((1, 37), dtype=T.float32), K: T.Tensor((37,), dtype=T.bool_),
             P: T.Tensor((1, 37), dtype=T.float32, access="output"),
             M: T.Tensor((1,), dtype=T.float32, access="inout"), D: T.Tensor((1,), dtype=T.float32, access="inout"),
             C: T.Tensor((1,), dtype=T.float32, access="output")):
    _update_attention_rows(S, P, M, D, C, scale=1.0, bias=None, key_mask=K, query_mask=None,
                           causal=False, query_offset=0, key_offset=0, accuracy="estimate")

  compiler = make_compiler(jobs=2, cflags=("-UNDEBUG",), cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  scores = np.zeros((1, 37), dtype=np.float32)
  scores[0, 0] = 9
  mask = np.ones(37, dtype=bool)
  mask[0] = False
  probability = np.empty_like(scores)
  maximum = np.array([-np.inf], dtype=np.float32)
  denominator = np.zeros(1, dtype=np.float32)
  correction = np.empty_like(denominator)
  compiled(scores, mask, probability, maximum, denominator, correction)
  np.testing.assert_array_equal(probability[0], mask.astype(np.float32))
  np.testing.assert_array_equal(denominator, [36])


def test_attention_two_dimensional_mask_and_explicit_strategies(tmp_path):
  import numpy as np
  from dsl_test_utils import make_compiler

  def template(strategy, sparse):
    @T.template
    def kernel(Q: T.Tensor((3, 2), dtype=T.float32), K: T.Tensor((5, 2), dtype=T.float32),
               V: T.Tensor((5, 2), dtype=T.float32), M: T.Tensor((3, 5), dtype=T.bool_),
               I: T.Tensor((3,), dtype=T.int32), C: T.Tensor((3, 2), dtype=T.float32, access="output")):
      T.library.scaled_dot_product_attention(
        Q, K, V, C, block_k=2, scale=1.0, attention_mask=M,
        block_indices=I if sparse else None, strategy=strategy, accuracy="strict", implementation="vector",
      )
    return kernel

  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  q = np.zeros((3, 2), dtype=np.float32)
  k = np.zeros((5, 2), dtype=np.float32)
  v = np.arange(10, dtype=np.float32).reshape(5, 2)
  mask = np.asarray([[True, False, True, False, False], [False] * 5, [True] * 5])
  indices = np.asarray([2, 0, -1], dtype=np.int32)
  dense = np.stack((v[[0, 2]].mean(axis=0), np.zeros(2), v.mean(axis=0)))
  sparse = np.stack((v[0], np.zeros(2), v[[4, 0, 1]].mean(axis=0)))
  for strategy, indexed, expected in (("streaming", False, dense), ("materialized", False, dense),
                                      ("materialized", True, sparse)):
    compiled = T.compile(template(strategy, indexed), compiler=compiler)
    out = np.empty_like(q)
    compiled(q, k, v, mask, indices, out)
    np.testing.assert_allclose(out, expected, rtol=1e-6)
