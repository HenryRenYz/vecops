# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Composable AF3 math and streamed attention, including empty/masked tiles."""

import numpy as np
import pytest
import vecops
import vecops.language as T
from vecops.packing import PackedBFormat


@pytest.mark.parametrize(("packing", "streaming_bytes"), [("amx", None), ("sme", 32), ("sme", 64)])
@pytest.mark.parametrize(("workers", "shares"), [(36, False), (6, False), (5, True), (4, True)])
def test_shared_attention_kv_uses_worker_waves(packing, streaming_bytes, workers, shares):
  # Two heads with three query tiles each make six independent tasks.
  groups, backing_bytes = T.library.plan_shared_attention_kv(
    batches=1, heads=2, queries=67, query_tile=32, keys=79, key_dim=16,
    value_dim=16, storage=PackedBFormat(packing, T.bfloat16, streaming_bytes), workers=workers,
  )
  assert (groups > 0) is shares
  assert (backing_bytes > 0) is shares


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_sigmoid(compiler, dtype):
  @T.template
  def kernel(A: T.Tensor((37,), dtype=dtype), C: T.Tensor((37,), dtype=T.float32, access="output")):
    T.store(C, T.library.sigmoid(A, exp_accuracy="strict"))

  a = np.linspace(-80, 80, 37).astype(dtype)
  c = np.empty(37, dtype=np.float32)
  T.compile(kernel, compiler=compiler)(a, c)
  expected = 1 / (1 + np.exp(-a.astype(np.float64)))
  np.testing.assert_allclose(c, expected, rtol=2e-5, atol=2e-7)


def test_rmsnorm_silu(compiler):
  @T.template
  def kernel(A: T.Tensor((3, 19), dtype=T.float32), C: T.Tensor((3, 19), dtype=T.float32, access="output")):
    x = T.library.rmsnorm(A, eps=0.0001)
    T.store(C, T.library.silu(x, exp_accuracy="strict"))

  a = np.random.default_rng(11).normal(size=(3, 19)).astype(np.float32)
  c = np.empty_like(a)
  T.compile(kernel, compiler=compiler)(a, c)
  x = a / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + 0.0001)
  np.testing.assert_allclose(c, x / (1 + np.exp(-x)), rtol=3e-6, atol=2e-7)


@pytest.mark.parametrize("width", [0, 19])
def test_masked_softmax(compiler, width):
  @T.template
  def kernel(
    A: T.Tensor((3, width), dtype=T.float32),
    Mask: T.Tensor((3, width), dtype=T.int32),
    C: T.Tensor((3, width), dtype=T.float32, access="output"),
  ):
    T.store(C, T.library.softmax(A, Mask, accuracy="strict"))

  rng = np.random.default_rng(12)
  a = rng.normal(size=(3, width)).astype(np.float32)
  mask = rng.integers(0, 2, size=(3, width), dtype=np.int32)
  mask[1] = 0
  c = np.empty_like(a)
  T.compile(kernel, compiler=compiler)(a, mask, c)
  expected = np.zeros_like(a)
  for row in range(3):
    valid = mask[row] != 0
    if valid.any():
      p = np.exp(a[row, valid].astype(np.float64) - a[row, valid].max())
      expected[row, valid] = p / p.sum()
  np.testing.assert_allclose(c, expected, rtol=3e-6, atol=1e-7)


def attention_reference(q, k, v, bias, qm, km, causal, query_offset=0):
  scores = q.astype(np.float64) @ k.astype(np.float64).T / np.sqrt(q.shape[1]) + bias
  valid = (qm[:, None] != 0) & (km[None, :] != 0)
  if causal:
    valid &= np.arange(q.shape[0])[:, None] + query_offset >= np.arange(k.shape[0])[None, :]
  out = np.zeros((q.shape[0], v.shape[1]), dtype=np.float64)
  for row in range(q.shape[0]):
    keep = valid[row]
    if keep.any():
      p = np.exp(scores[row, keep] - scores[row, keep].max())
      out[row] = p @ v[keep].astype(np.float64) / p.sum()
  return out


def test_masked_softmax_row_predicate(compiler):
  @T.template
  def kernel(
    A: T.Tensor((3, 7), dtype=T.float32),
    Mask: T.Tensor((3,), dtype=T.int32),
    C: T.Tensor((3, 7), dtype=T.float32, access="output"),
  ):
    predicate = T.expand_dims(T.load(Mask) != 0, 1)
    T.store(C, T.library.softmax(A, predicate, accuracy="strict"))

  a = np.arange(21, dtype=np.float32).reshape(3, 7) / 10
  mask = np.array([1, 0, 1], dtype=np.int32)
  c = np.empty_like(a)
  T.compile(kernel, compiler=compiler)(a, mask, c)
  p = np.exp(a - a.max(axis=1, keepdims=True))
  expected = p / p.sum(axis=1, keepdims=True)
  expected[1] = 0
  np.testing.assert_allclose(c, expected, rtol=3e-6, atol=1e-7)


@pytest.mark.parametrize("keys,causal", [(0, False), (13, False), (13, True)])
def test_online_attention_masks_epilogue(compiler, keys, causal):
  @T.func
  def affine(value, operands):
    scale, offset = operands
    return value * scale + offset

  @T.template
  def kernel(
    Q: T.Tensor((3, 8), dtype=T.float32),
    K: T.Tensor((keys, 8), dtype=T.float32),
    V: T.Tensor((keys, 5), dtype=T.float32),
    Bias: T.Tensor((3, keys), dtype=T.float32),
    QM: T.Tensor((3,), dtype=T.int32),
    KM: T.Tensor((keys,), dtype=T.int32),
    C: T.Tensor((3, 5), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(
      Q,
      K,
      V,
      C,
      bias=Bias,
      query_mask=QM,
      key_mask=KM,
      causal=causal,
      query_offset=7,
      block_k=4,
      accuracy="strict",
      implementation="vector",
      epilogue=affine,
      epilogue_operands=(0.5, 1),
    )

  rng = np.random.default_rng(13)
  q = rng.normal(size=(3, 8)).astype(np.float32)
  k = rng.normal(size=(keys, 8)).astype(np.float32)
  v = rng.normal(size=(keys, 5)).astype(np.float32)
  bias = rng.normal(size=(3, keys)).astype(np.float32)
  qm = np.array([1, 0, 1], dtype=np.int32)
  km = np.ones(keys, dtype=np.int32)
  km[:4] = 0  # First block has no valid keys; later blocks must recover.
  c = np.empty((3, 5), dtype=np.float32)
  compiled = T.compile(kernel, compiler=compiler)
  compiled(q, k, v, bias, qm, km, c)
  expected = attention_reference(q, k, v, bias, qm, km, causal, query_offset=7) * 0.5 + 1
  np.testing.assert_allclose(c, expected, rtol=5e-6, atol=5e-7)
  assert "ops::Attention" not in compiled.generated_source


def test_online_attention_bfloat16(compiler):
  torch = pytest.importorskip("torch")

  @T.template
  def kernel(
    Q: T.Tensor((2, 16), dtype=T.bfloat16),
    K: T.Tensor((9, 16), dtype=T.bfloat16),
    V: T.Tensor((9, 7), dtype=T.bfloat16),
    C: T.Tensor((2, 7), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(Q, K, V, C, block_k=8, accuracy="strict", probability_dtype="float32")

  rng = torch.Generator().manual_seed(14)
  q = torch.randn(2, 16, generator=rng).bfloat16()
  k = torch.randn(9, 16, generator=rng).bfloat16()
  v = torch.randn(9, 7, generator=rng).bfloat16()
  c = torch.empty(2, 7)
  T.compile(kernel, compiler=compiler)(q, k, v, c)
  expected = torch.softmax(q.float() @ k.float().T / 4, dim=-1) @ v.float()
  np.testing.assert_allclose(c.numpy(), expected.numpy(), rtol=5e-6, atol=1e-6)


def test_cache_bounded_dense_attention_with_mask_and_key_tail(compiler):
  torch = pytest.importorskip("torch")
  rows, keys, width = 16, 69, 32

  @T.template
  def kernel(
    Q: T.Tensor((rows, width), dtype=T.bfloat16),
    K: T.Tensor((keys, width), dtype=T.bfloat16),
    V: T.Tensor((keys, width), dtype=T.bfloat16),
    Mask: T.Tensor((keys,), dtype=T.bool_),
    QueryMask: T.Tensor((rows,), dtype=T.bool_),
    C: T.Tensor((rows, width), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(
      Q, K, V, C, block_k=32, accuracy="estimate", key_mask=Mask, query_mask=QueryMask,
    )

  random = torch.Generator().manual_seed(25)
  q = torch.randn((rows, width), generator=random).bfloat16()
  k = torch.randn((keys, width), generator=random).bfloat16()
  v = torch.randn((keys, width), generator=random).bfloat16()
  key_mask = torch.arange(keys) % 4 != 0
  query_mask = torch.arange(rows) % 3 != 0
  output = torch.empty((rows, width))
  function = T.compile(kernel, compiler=compiler)
  function(q, k, v, key_mask, query_mask, output)
  scores = (q.float() @ k.float().T) / width ** 0.5
  scores[:, ~key_mask] = -torch.inf
  expected = torch.softmax(scores, dim=-1) @ v.float()
  expected[~query_mask] = 0
  torch.testing.assert_close(output, expected, atol=3e-3, rtol=1e-2)
  function(q, k, v, torch.zeros_like(key_mask), query_mask, output)
  assert torch.count_nonzero(output) == 0


def test_auto_dense_attention_matches_shared_worker_panels(compiler):
  from arm_test_utils import sme_fa64_available
  from dsl_test_utils import amx_available_for_test

  torch = pytest.importorskip("torch")
  rows, width, workers, tiles = 32, 48, 2, 3
  target = compiler.target.lower()
  if not ((target in {"native", "sme"} and sme_fa64_available()) or
          (target in {"native", "amx"} and amx_available_for_test())):
    pytest.skip("this target does not choose materialized dense BF16 attention")

  @T.template
  def cache_budget(Info: T.Tensor((1,), dtype=T.int64, access="output")):
    Info[0] = T.cache_bytes("L2") // 4

  info = np.empty(1, dtype=np.int64)
  T.compile(cache_budget, compiler=compiler)(info)
  budget = int(info[0])
  score_bytes = rows * (4 + 2 * 2)
  dense_bytes = score_bytes + 2 * (width + width)
  crossing = min(budget // score_bytes, max(768, budget // dense_bytes + 1))
  if not 79 * dense_bytes <= budget < crossing * dense_bytes:
    pytest.skip("hardware L2 has no useful gap between these attention working sets")

  def variant(keys, representation):
    @T.template
    def run(Q: T.Tensor((tiles, rows, width), dtype=T.bfloat16),
            K: T.Tensor((1, 1, keys, width), dtype=T.bfloat16),
            V: T.Tensor((1, 1, keys, width), dtype=T.bfloat16),
            Out: T.Tensor((tiles, rows, width), dtype=T.bfloat16, access="output")):
      if representation != "direct":
        panels = T.library.pack_shared_attention_kv(K, V, format="auto", groups=1)
      for tile in T.grid(tiles, workers=workers):
        packed = (None if representation == "direct" else
                  T.library.shared_attention_kv_views(panels, (keys, width), (keys, width), 0, 0, format="auto"))
        if representation == "packed-only":
          key, value = T.transpose(packed[0]), packed[1]
        else:
          key, value = K[0, 0], V[0, 0]
        T.library.scaled_dot_product_attention(
          Q[tile], key, value, Out[tile], block_k=32, accuracy="estimate",
          packed_kv=packed,
        )

    return T.compile(run, compiler=compiler)

  random = torch.Generator().manual_seed(3625)
  query = torch.randn((tiles, rows, width), generator=random).bfloat16()
  for keys in (79, crossing):
    key = torch.randn((1, 1, keys, width), generator=random).bfloat16()
    value = torch.randn((1, 1, keys, width), generator=random).bfloat16()
    scores = query.float() @ key[0, 0].float().T / width ** 0.5
    expected = torch.softmax(scores, dim=-1) @ value[0, 0].float()
    result = {}
    for representation in ("direct", "dense-and-packed", "packed-only"):
      output = torch.empty_like(query)
      variant(keys, representation)(query, key, value, output)
      torch.testing.assert_close(output.float(), expected, atol=3e-3, rtol=1e-2)
      result[representation] = output
    assert torch.equal(result["direct"], result["dense-and-packed"])
