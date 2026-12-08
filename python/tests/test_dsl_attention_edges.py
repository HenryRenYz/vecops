# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Attention composition through indexing, strided views, grids and AMX."""

import numpy as np
import pytest
import vecops
import vecops.language as T
from dsl_test_utils import amx_available_for_test, make_compiler


@pytest.fixture(scope="module")
def compiler(tmp_path_factory):
  root = tmp_path_factory.mktemp("dsl-attention-edges")
  return make_compiler(
    target="Native", jobs=4, cache_dir=root / "cache", build_dir=root / "build"
  )


def test_indexed_attention_in_grid(compiler, monkeypatch):
  monkeypatch.setenv("VECOPS_NUM_THREADS", "4")

  @T.template
  def kernel(
    Q: T.Tensor((5, 8), dtype=T.float32),
    K: T.Tensor((7, 8), (16, 2), T.float32),
    V: T.Tensor((7, 5), (10, 2), T.float32),
    Idx: T.Tensor((9,), dtype=T.int64),
    C: T.Tensor((5, 5), dtype=T.float32, access="output"),
  ):
    selected_k = T.alloc((9, 8))
    selected_v = T.alloc((9, 5))
    row = T.expand_dims(T.load(Idx), 1)
    T.store(selected_k, T.gather(K, (row, T.indices((9, 8), axis=1))))
    T.store(selected_v, T.gather(V, (row, T.indices((9, 5), axis=1))))
    for tile in T.grid(3):
      T.library.scaled_dot_product_attention(
        Q[tile * 2 : tile * 2 + 2, :],
        selected_k,
        selected_v,
        C[tile * 2 : tile * 2 + 2, :],
        block_k=4,
        accuracy="strict",
        implementation="vector",
      )

  rng = np.random.default_rng(15)
  q = rng.normal(size=(5, 8)).astype(np.float32)
  k = rng.normal(size=(7, 16)).astype(np.float32)[:, ::2]
  v = rng.normal(size=(7, 10)).astype(np.float32)[:, ::2]
  idx = np.array([3, 2, 6, 4, 0, 3, 1, 5, 3], dtype=np.int64)
  c = np.empty((5, 5), dtype=np.float32)
  compiled = T.compile(kernel, compiler=compiler)
  logits = q.astype(np.float64) @ k[idx].astype(np.float64).T / np.sqrt(8)
  p = np.exp(logits - logits.max(axis=1, keepdims=True))
  expected = (p / p.sum(axis=1, keepdims=True)) @ v[idx]
  for budget in (4, 1, 4):
    with vecops.cpu_thread_limit(budget):
      compiled(q, k, v, idx, c)
    np.testing.assert_allclose(c, expected, rtol=7e-6, atol=1e-6)


@pytest.mark.skipif(not amx_available_for_test(), reason="explicit AMX implementation requires an x86 AMX target")
def test_attention_default_bfloat16_probabilities(compiler):
  torch = pytest.importorskip("torch")

  @T.template
  def kernel(
    Q: T.Tensor((2, 16), dtype=T.bfloat16),
    K: T.Tensor((9, 16), dtype=T.bfloat16),
    V: T.Tensor((9, 7), dtype=T.bfloat16),
    C: T.Tensor((2, 7), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(Q, K, V, C, block_k=8, accuracy="strict", implementation="amx")

  torch.manual_seed(16)
  q = torch.randn(2, 16).bfloat16()
  k = torch.randn(9, 16).bfloat16()
  v = torch.randn(9, 7).bfloat16()
  c = torch.empty(2, 7)
  T.compile(kernel, compiler=compiler)(q, k, v, c)
  expected = torch.softmax(q.float() @ k.float().T / 4, dim=-1) @ v.float()
  np.testing.assert_allclose(c.numpy(), expected.numpy(), rtol=0.008, atol=0.003)


def test_attention_dynamic_empty_axes(compiler):
  rows, keys = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(
    Q: T.Tensor((rows, 8), dtype=T.float32),
    K: T.Tensor((keys, 8), dtype=T.float32),
    V: T.Tensor((keys, 5), dtype=T.float32),
    C: T.Tensor((rows, 5), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(Q, K, V, C, block_k=4, accuracy="strict", implementation="vector")

  compiled = T.compile(kernel, compiler=compiler)
  for m, n in ((0, 0), (0, 9), (3, 0)):
    q, k, v = np.zeros((m, 8), np.float32), np.zeros((n, 8), np.float32), np.zeros((n, 5), np.float32)
    c = np.full((m, 5), -7, np.float32)
    compiled(q, k, v, c)
    np.testing.assert_array_equal(c, np.zeros_like(c))


@pytest.mark.parametrize("target,widen", [("AVX512", False), ("SME", True)])
def test_reused_attention_key_mask_layout(target, widen):
  from dsl_test_utils import matrix_test_target
  from vecops.language._compiler import ir as I
  from vecops.language._compiler.backends.cpu.policies import source_schedule_policies
  from vecops.language._compiler.frontend.parser import lower
  from vecops.language._compiler.ir.traversal import nodes

  @T.template
  def kernel(Mask: T.Tensor((45,), (2,), T.bool_),
             Output: T.Tensor((2,), dtype=T.int64, access="output")):
    mask = T.library.prepare_attention_key_mask(Mask)
    for tile in T.serial(2, unroll=1):
      keep = T.load(mask)
      T.store(Output[tile], T.mask_count(keep if mask.dtype == T.bool_ else keep != 0))

  policy = source_schedule_policies(matrix_test_target(target))
  frontend = lower(kernel.ir, schedule_policies=policy)
  temporaries = [node.view for node in nodes(frontend.body) if isinstance(node, I.Allocate)]
  assert [view.dtype for view in temporaries] == ([T.int32] if widen else [])
  if widen:
    assert tuple(I.constant(dim) for dim in temporaries[0].shape) == (45,)
    assert isinstance(frontend.body.statements[0], I.Allocate)


def test_attention_block_stream_preserves_order_repetition_and_ragged_tail(compiler):
  @T.template
  def kernel(
    Q: T.Tensor((3, 8), dtype=T.float32),
    K: T.Tensor((11, 8), dtype=T.float32),
    V: T.Tensor((11, 5), dtype=T.float32),
    Blocks: T.Tensor((5,), dtype=T.int32),
    C: T.Tensor((3, 5), dtype=T.float32, access="output"),
  ):
    T.library.scaled_dot_product_attention(
      Q, K, V, C, block_k=4, block_indices=Blocks, accuracy="strict", implementation="vector",
    )

  rng = np.random.default_rng(25)
  q = rng.normal(size=(3, 8)).astype(np.float32)
  k = rng.normal(size=(11, 8)).astype(np.float32)
  v = rng.normal(size=(11, 5)).astype(np.float32)
  out = np.empty((3, 5), dtype=np.float32)
  compiled = T.compile(kernel, compiler=compiler)
  for selection in ([2, 0, 2, -1, 99], [1, 2, 0, 1, 0], [-1, 99, 99, 99, 99]):
    selected_rows = [key for block in selection[:selection.index(-1) if -1 in selection else len(selection)]
                     for key in range(block * 4, min((block + 1) * 4, len(k)))]
    compiled(q, k, v, np.array(selection, np.int32), out)
    if selected_rows:
      scores = q.astype(np.float64) @ k[selected_rows].astype(np.float64).T / np.sqrt(8)
      prob = np.exp(scores - scores.max(axis=1, keepdims=True))
      expected = prob @ v[selected_rows] / prob.sum(axis=1, keepdims=True)
    else:
      expected = np.zeros_like(out)
    np.testing.assert_allclose(out, expected, rtol=7e-6, atol=1e-6)
  with pytest.raises(RuntimeError, match="attention block index out of range"):
    compiled(q, k, v, np.array([3, -1, -1, -1, -1], np.int32), out)


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("accuracy", ["fast", "strict"])
def test_shared_full_kv_keeps_reduction_and_ragged_tail(compiler, selected, accuracy):
  torch = pytest.importorskip("torch")

  @T.template
  def kernel(
    Q: T.Tensor((4, 32), dtype=T.bfloat16),
    K: T.Tensor((65, 32), dtype=T.bfloat16),
    V: T.Tensor((65, 48), dtype=T.bfloat16),
    Blocks: T.Tensor((4,), dtype=T.int32),
    KM: T.Tensor((65,), dtype=T.bool_),
    C: T.Tensor((4, 48), dtype=T.float32, access="output"),
    R: T.Tensor((4, 48), dtype=T.float32, access="output"),
  ):
    packed_k = T.pack(T.transpose(K), side="B")
    packed_v = T.pack(V, side="B")
    blocks = Blocks if selected else None
    T.library.scaled_dot_product_attention(
      Q, K, V, C, block_k=32, block_indices=blocks, key_mask=KM,
      packed_kv=(packed_k, packed_v), accuracy=accuracy,
    )
    T.library.scaled_dot_product_attention(
      Q, K, V, R, block_k=32, block_indices=blocks, key_mask=KM, accuracy=accuracy,
    )

  rng = torch.Generator().manual_seed(402)
  q, k, v = [(torch.rand(shape, generator=rng) - 0.5).bfloat16() for shape in [(4, 32), (65, 32), (65, 48)]]
  c, r = torch.empty(4, 48), torch.empty(4, 48)
  mask = torch.arange(65) % 3 != 0
  blocks = torch.tensor([2, 0, 2, -1], dtype=torch.int32)
  compiled = T.compile(kernel, compiler=compiler)
  compiled(q, k, v, blocks, mask, c, r)
  torch.testing.assert_close(c, r, atol=2e-4, rtol=0.003)
  compiled(q, k, v, blocks, torch.zeros_like(mask), c, r)
  torch.testing.assert_close(c, torch.zeros_like(c), atol=0, rtol=0)


@pytest.mark.parametrize("lazy", (False, True))
@pytest.mark.parametrize("accuracy", ("strict", "fast"))
def test_attention_block_stream_with_native_dot_and_bool_masks(compiler, lazy, accuracy):
  torch = pytest.importorskip("torch")

  @T.template
  def kernel(
    Q: T.Tensor((32, 32), dtype=T.bfloat16),
    K: T.Tensor((45, 32), dtype=T.bfloat16),
    V: T.Tensor((45, 32), dtype=T.bfloat16),
    QueryMask: T.Tensor((32,), dtype=T.bool_),
    KeyMask: T.Tensor((45,), dtype=T.bool_),
    Blocks: T.Tensor((3,), dtype=T.int32),
    C: T.Tensor((32, 32), dtype=T.float32, access="output"),
    Count: T.Tensor((3,), dtype=T.int64, access="output"),
  ):
    packed = T.library.pack_attention_blocks(K, V, block_k=32, lazy=lazy)
    prepared_key_mask = T.library.prepare_attention_key_mask(KeyMask)
    T.library.scaled_dot_product_attention(
      Q, K, V, C, block_k=32, block_indices=Blocks, query_mask=QueryMask, key_mask=prepared_key_mask,
      packed_blocks=packed, accuracy=accuracy,
    )
    T.store(Count[0], T.mask_count(T.load(KeyMask)))
    T.store(Count[1], T.mask_count(T.load(KeyMask) != False))
    T.store(Count[2], T.mask_count(T.load(KeyMask) == False))

  rng = torch.Generator().manual_seed(9535)
  q, k, v = [torch.randn((rows, 32), generator=rng).bfloat16() for rows in (32, 45, 45)]
  qm, km = torch.arange(32) != 17, torch.arange(45) % 3 != 0
  c, count = torch.empty(32, 32), torch.empty(3, dtype=torch.int64)
  compiled = T.compile(kernel, compiler=compiler)
  compiled(q, k, v, qm, km, torch.tensor([1, 1, -1], dtype=torch.int32), c, count)
  keep = torch.arange(45) >= 32
  keep &= km
  logits = q.float() @ k[keep].float().T / np.sqrt(32)
  expected = torch.softmax(logits, dim=-1) @ v[keep].float()
  expected[~qm] = 0
  torch.testing.assert_close(c, expected, rtol=0.008, atol=0.003)
  assert count.tolist() == [km.sum().item(), km.sum().item(), (~km).sum().item()]
  compiled(q, k, v, qm, km, torch.tensor([-1, 2, 2], dtype=torch.int32), c, count)
  torch.testing.assert_close(c, torch.zeros_like(c), rtol=0, atol=0)
  with pytest.raises(RuntimeError, match="attention block index out of range"):
    compiled(q, k, v, qm, km, torch.tensor([1, 2, -1], dtype=torch.int32), c, count)
  with pytest.raises(RuntimeError, match="attention block index out of range"):
    compiled(q, k, v, qm, km, torch.tensor([2, -1, -1], dtype=torch.int32), c, count)


@pytest.mark.parametrize("lazy", (False, True))
def test_attention_packed_value_panels_use_the_live_block_prefix(compiler, lazy):
  torch = pytest.importorskip("torch")
  keys = T.dynamic(lower=33, upper=64)

  @T.template
  def kernel(
    Q: T.Tensor((16, 32), dtype=T.bfloat16),
    K: T.Tensor((keys, 32), dtype=T.bfloat16),
    V: T.Tensor((keys, 65), dtype=T.bfloat16),
    Blocks: T.Tensor((4,), dtype=T.int32),
    C: T.Tensor((16, 65), dtype=T.float32, access="output"),
  ):
    packed = T.library.pack_attention_blocks(K, V, block_k=32, lazy=lazy)
    T.library.scaled_dot_product_attention(Q, K, V, C, block_k=32, block_indices=Blocks, packed_blocks=packed)

  rng = torch.Generator().manual_seed(1251)
  q = torch.randn(16, 32, generator=rng).bfloat16()
  k_full = torch.randn(64, 32, generator=rng).bfloat16()
  v_full = torch.randn(64, 65, generator=rng).bfloat16()
  c = torch.empty(16, 65)
  compiled = T.compile(kernel, compiler=compiler)
  for count in (64, 45):
    k, v = k_full[:count], v_full[:count]
    for selection, blocks in (([1, 0, -1, 99], (1, 0)), ([1, 0, 1, 0], (1, 0, 1, 0))):
      selected_rows = torch.cat([torch.arange(block * 32, min((block + 1) * 32, count)) for block in blocks])
      logits = q.float() @ k[selected_rows].float().T / np.sqrt(32)
      expected = torch.softmax(logits, dim=-1) @ v[selected_rows].float()
      compiled(q, k, v, torch.tensor(selection, dtype=torch.int32), c)
      torch.testing.assert_close(c, expected, rtol=0.008, atol=0.003)
  compiled(q, k_full, v_full, torch.tensor([-1, 99, 99, 99], dtype=torch.int32), c)
  torch.testing.assert_close(c, torch.zeros_like(c), rtol=0, atol=0)
  with pytest.raises(RuntimeError, match="attention block index out of range"):
    compiled(q, k_full, v_full, torch.tensor([0, 2, -1, -1], dtype=torch.int32), c)
