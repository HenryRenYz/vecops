# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""The operator contract is independent of shape, partition and worker placement."""

import os
import subprocess
import sys

import pytest

from vecops.ops import random as R


def test_keys_are_stable_composable_and_serializable():
  parent = R.key(2026)
  assert parent == R.key(2026)
  assert R.key(-1) == R.key(2**64 - 1)
  child = R.fold_in(parent, "example", -512, "步骤", 2**100)
  assert child == R.fold_in(R.fold_in(parent, "example", -512), "步骤", 2**100)
  assert len({child, parent, R.fold_in(parent, "1"), R.fold_in(parent, 1)}) == 4
  assert R.fold_in(parent, "ab", "c") != R.fold_in(parent, "a", "bc")
  assert child == R.Key.from_bytes(child.to_bytes())
  assert child.to_bytes().hex() == "56524b010ee10c18b2c1775504a70211c7202c93"
  first, second = R.split(parent)
  assert (first, second) == R.split(parent, 7)[:2]
  assert R.split(parent, 0) == ()
  assert len({first, second, parent, R.fold_in(parent, 0)}) == 4
  with pytest.raises(ValueError, match="format"):
    R.Key.from_bytes(b"VRK\x02" + bytes(16))
  with pytest.raises(TypeError, match="seed must be an integer"):
    R.key(True)
  with pytest.raises(TypeError, match="unbound"):
    R.fold_in(R.slice_key(parent, (1,)), "label")


def test_slice_metadata_and_large_dynamic_address_space():
  stream = R.key(7)
  part = R.slice_key(stream, (9, 11, 12), (slice(None, None, -1), ..., slice(1, 9, 3)))
  assert part.shape == (9, 11, 3)
  assert part.descriptor == R.StreamDescriptor(stream, (8 * 11) * 12 + 1, 3, 3, ((11, 12), (9, -132)))
  large = R.slice_key(stream, (2**30, 2**30), (slice(-2, None), slice(-1, None)))
  assert large.shape == (2, 1)
  assert large.descriptor == R.StreamDescriptor(stream, 2**60 - 2**30 - 1, 2, 2**30, ())
  with pytest.raises(ValueError, match="more than"):
    R.slice_key(stream, (2**32, 2**32))
  with pytest.raises(TypeError, match="rank-preserving"):
    R.slice_key(stream, (2, 3), (1, slice(None)))
  with pytest.raises(ValueError, match="step"):
    R.slice_key(stream, (2,), slice(None, None, 0))
  with pytest.raises(IndexError, match="too many"):
    R.slice_key(stream, (2,), (slice(None), slice(None)))


@pytest.fixture(scope="module")
def torch():
  return pytest.importorskip("torch")


def _assert_same_bits(torch, observed, expected):
  assert observed.shape == expected.shape and observed.dtype == expected.dtype
  left = observed.contiguous().reshape(-1).view(torch.uint8)
  right = expected.contiguous().reshape(-1).view(torch.uint8)
  assert torch.equal(left, right)


def test_threefry_known_answer_and_dtype_projection(torch):
  zero = R.Key.from_bytes(b"VRK\x01" + bytes(16))
  words = R.random_bits(129, key=zero)
  assert words[:2].tolist() == [0xC2B6E3A8C2C69865, 0x6F81ED42F350084D]
  for bits in (8, 16, 32):
    dtype = getattr(torch, f"uint{bits}")
    observed = R.random_bits(129, key=zero, dtype=dtype)
    assert observed.tolist() == [word & ((1 << bits) - 1) for word in words.tolist()]


@pytest.mark.parametrize("kind", ["rand", "randn", "random_bits"])
def test_uneven_shards_cover_full_tensor(torch, kind):
  sampler = getattr(R, kind)
  stream = R.fold_in(R.key(2**64 - 1), "uneven_shards", 3)
  for shape in ((3, 4, 5, 23), (5, 123), (2, 3, 2, 4, 3, 1, 7)):
    full = sampler(shape, key=stream)
    first = 1
    last = shape[-1] // 2 + 1
    inner = (Ellipsis, slice(first, last))
    shard = sampler(key=R.slice_key(stream, shape, inner))
    _assert_same_bits(torch, shard, full[inner])
    blocks = [
      sampler(key=R.slice_key(stream, shape, slice(a, b)))
      for a, b in ((0, 1), (1, shape[0] - 1), (shape[0] - 1, shape[0]))
    ]
    _assert_same_bits(torch, torch.cat(blocks), full)


@pytest.mark.parametrize("kind", ["rand", "randn", "random_bits"])
def test_signed_steps_and_huge_global_indices(torch, kind):
  sampler = getattr(R, kind)
  k = R.key(90)
  full = sampler(5, 13, 87, key=k)
  selected = sampler(key=R.slice_key(k, full.shape, (slice(None, None, -1), slice(2, 12, 3), slice(80, 0, -5))))
  expected = full.flip(0)[:, 2:12:3].index_select(2, torch.arange(80, 0, -5))
  _assert_same_bits(torch, selected, expected)
  begin = 2**60 - 91
  parent = sampler(key=R.slice_key(k, (2**60,), slice(begin, begin + 83)))
  child = sampler(key=R.slice_key(k, (2**60,), slice(begin + 4, begin + 83, 3)))
  _assert_same_bits(torch, parent[4::3], child)


@pytest.mark.parametrize("name", ["float32", "float64", "float16", "bfloat16"])
def test_float_range_and_partial_pairs(torch, name):
  dtype = getattr(torch, name)
  k = R.key(5)
  for sampler in (R.rand, R.randn):
    full = sampler(131, key=k, dtype=dtype)
    for start, stop in [(0, 1), (1, 2), (4, 67), (11, 12), (13, 116), (130, 131)]:
      shard = sampler(key=R.slice_key(k, (131,), slice(start, stop)), dtype=dtype)
      _assert_same_bits(torch, full[start:stop], shard)
    assert torch.isfinite(full).all()
    if sampler is R.rand:
      assert torch.all((full >= 0) & (full < 1))


def test_sampling_statistics_and_torch_rng_isolation(torch):
  k = R.key(1413)
  before = torch.random.get_rng_state()
  u = R.rand(200_000, key=k)
  z = R.randn(200_000, key=k)
  assert torch.equal(before, torch.random.get_rng_state())
  assert abs(float(u.mean()) - 0.5) < 0.005
  assert abs(float(u.var()) - 1 / 12) < 0.002
  assert abs(float(z.mean())) < 0.01
  assert abs(float(z.std()) - 1.0) < 0.01
  assert abs(float((z[:-1] * z[1:]).mean())) < 0.015
  assert float((z.abs() > 2).float().mean()) == pytest.approx(0.0455, abs=0.002)


def test_scalar_empty_outputs_and_like(torch):
  k = R.key(4)
  assert R.randn(key=k).shape == ()
  assert R.randn(key=R.slice_key(k, ())).item() == R.randn(1, key=k).item()
  assert R.rand(key=R.slice_key(k, (4, 0, 8))).shape == (4, 0, 8)
  assert R.rand(0, 3, key=k).shape == (0, 3)
  base = torch.full((8, 15), -123.0)
  output = base[1:6, 1:14:2].T
  assert R.randn(key=k, out=output) is output
  expected = R.randn(output.shape, key=k)
  _assert_same_bits(torch, output, expected)
  assert torch.all(base[:, ::2] == -123)
  assert torch.all(base[0] == -123)
  like = R.randn_like(output, key=k)
  _assert_same_bits(torch, like, expected)
  t = torch.empty(7, 5).T
  assert R.rand_like(t, key=k).stride() == t.stride()
  with pytest.raises(ValueError, match="non-overlapping"):
    R.rand(key=k, out=torch.empty(1).expand(2, 3))
  with pytest.raises(ValueError, match="bound key"):
    R.rand((), key=R.slice_key(k, (1,)))
  with pytest.raises(ValueError, match="match the requested"):
    R.rand(8, key=k, out=torch.empty(11))
  with pytest.raises(TypeError, match="unsupported dtype"):
    R.rand(4, key=k, dtype=torch.int64)
  with pytest.raises(ValueError, match="supports CPU"):
    R.rand(4, key=k, device="cuda")


def test_independent_process_and_repartition(torch, tmp_path):
  stream = R.fold_in(R.key(700), "request", 19)
  shape = (5, 39)
  reference = R.randn(shape, key=stream)
  program = """
import sys
from pathlib import Path
from vecops.ops import random as R
key = R.fold_in(R.key(700), "request", 19)
assert key == R.Key.from_bytes(bytes.fromhex(sys.argv[1]))
lo, hi = map(int, sys.argv[2:4])
out = R.randn(key=R.slice_key(key, (5, 39), (Ellipsis, slice(lo, hi))))
Path(sys.argv[4]).write_bytes(out.numpy().tobytes())
"""
  python = [sys.executable, "-S"] if sys.flags.no_site else [sys.executable]
  for lo, hi, hash_seed in [(0, 17, "10"), (17, 39, "50")]:
    output = tmp_path / f"shard-{lo}.bin"
    subprocess.run(
      [*python, "-c", program, stream.to_bytes().hex(), str(lo), str(hi), str(output)],
      env={**os.environ, "PYTHONHASHSEED": hash_seed}, capture_output=True, check=True,
    )
    assert output.read_bytes() == reference[:, lo:hi].contiguous().numpy().tobytes()


def test_worker_count_and_grid_tile_boundaries(torch, torch_threads):
  k = R.key(143)
  shape = (11, 32_771)
  selected = (Ellipsis, slice(3, 27_679))
  tile = R.slice_key(k, shape, selected)
  torch_threads(1)
  full = R.randn(shape, key=k)
  bits = R.random_bits(shape, key=k)
  torch_threads(4)
  _assert_same_bits(torch, R.randn(shape, key=k), full)
  _assert_same_bits(torch, R.randn(key=tile), full[selected])
  _assert_same_bits(torch, R.random_bits(shape, key=k), bits)
  for start, stop in [(32_767, 32_769), (32_766, 32_801), (65_533, 65_541)]:
    shard = R.slice_key(k, (full.numel(),), slice(start, stop))
    _assert_same_bits(torch, R.randn(key=shard), full.reshape(-1)[start:stop])


def test_dynamic_shapes_and_axis_counts_share_kernel_identity(torch):
  import vecops

  stream = R.key(129)
  with vecops.collect_compile_requests() as collector:
    for shape in ((2, 9), (3, 4, 7), (5, 33, 2, 45)):
      R.randn(shape, key=R.fold_in(stream, len(shape)))
  assert len({(request.name, request.source) for request in collector.requests}) == 1

  with vecops.collect_compile_requests() as collector:
    for shape in ((3, 9), (3, 4, 7), (3, 1, 4, 2, 5, 15)):
      slices = (slice(None, None, 2), Ellipsis, slice(1, -1))
      local = R.slice_key(stream, shape, slices)
      assert R.randn(key=local).shape == local.shape
  assert len({(request.name, request.source) for request in collector.requests}) == 1


def test_graph_input_is_discovered_without_a_managed_workspace(torch):
  import vecops
  from vecops.graph._metadata import metadata_mode
  from vecops.graph.metadata_regions import NativeWorkspaceRequests

  stream = R.key(22)
  shard = R.slice_key(stream, (5, 19), slice(1, 3))
  expected = R.randn(key=shard)
  _assert_same_bits(torch, R.randn(key=shard, graph_input=True), expected)

  workspace = NativeWorkspaceRequests()
  with vecops.collect_compile_requests() as collector, metadata_mode(), workspace:
    collector.torch_call_observer = lambda *_: pytest.fail("producer captured as a managed operator")
    assert R.randn(key=shard, graph_input=True).shape == (2, 19)
  assert len(collector.requests) == 1
  assert not workspace.requests

  with metadata_mode(), workspace:
    assert R.randn(key=shard, graph_input=True).shape == (2, 19)
  assert not workspace.requests

  columns = R.slice_key(stream, (5, 19), (slice(None), slice(1, 3)))
  with pytest.raises(ValueError, match="contiguous logical interval"):
    R.randn(key=columns, graph_input=True)


def test_prepared_random_words_keep_stream_and_origin_dynamic(torch):
  from vecops.graph import GraphCapture

  def generate(words):
    return R.randn_from_key_words(words, out=torch.empty((2, 19)))

  parent = R.key(22)
  keys = [R.slice_key(R.fold_in(parent, step), (5, 19), slice(step, step + 2))
          for step in range(3)]
  with torch.inference_mode():
    capture = GraphCapture('normal.words')
    first = torch.tensor(R.key_words(keys[0]))
    _assert_same_bits(torch, capture.capture_torch(generate, first), R.randn(key=keys[0]))
    replay = capture.compile_torch()
    for key in keys[::-1]:
      _assert_same_bits(torch, replay(torch.tensor(R.key_words(key))), R.randn(key=key))


def test_runtime_key_words_reject_overflow_and_overlap_before_writing(torch):
  result = torch.full((5,), -9.0)
  for origin in (-1, torch.iinfo(torch.int64).max - 3):
    words = torch.tensor([origin, 0, 0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="random stream origin out of range"):
      R.randn_from_key_words(words, out=result)
    assert result.tolist() == [-9.0] * 5

  words = torch.tensor([0, 7, 2], dtype=torch.int64)
  with pytest.raises(RuntimeError, match="random output overlaps the key words"):
    R.randn_from_key_words(words, out=words.view(torch.float64))
  assert words.tolist() == [0, 7, 2]


@pytest.mark.parametrize("kind", ["rand", "randn", "random_bits"])
def test_narrow_strided_rows_and_dynamic_axis_count(torch, kind):
  sampler = getattr(R, kind)
  k = R.key(962)
  shape = (19, 12, 11, 8, 7)
  slices = (slice(17, None, -2), slice(2, 11, 2), slice(9, None, -2), slice(1, 7), slice(6, 0, -2))
  local = R.slice_key(k, shape, slices)
  full = sampler(shape, key=k)
  expected = full
  for axis, (extent, selection) in enumerate(zip(shape, slices)):
    indices = torch.arange(*selection.indices(extent))
    expected = expected.index_select(axis, indices)
  _assert_same_bits(torch, sampler(key=local), expected)
