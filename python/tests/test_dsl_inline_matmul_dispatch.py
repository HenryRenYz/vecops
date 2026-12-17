# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Inline matrix dispatch preserves native and SIMD tails, seeds and aliases."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import matrix_test_target
from matrix_recipe_test_utils import check_native_tail_seed_epilogue_and_alias, numeric_template
from matrix_recipe_test_utils import matrix_template as template
from matrix_recipe_test_utils import statement_nodes as nodes
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend


@pytest.mark.parametrize("implementation", ["vector", "auto"])
def test_dot_epilogue_broadcasts_dynamic_bias_on_both_axes(implementation, tmp_path):
  import ml_dtypes
  from dsl_test_utils import make_compiler

  bias_rows, bias_cols = T.dynamic(lower=1), T.dynamic(lower=1)

  @T.template
  def kernel(
    a: T.Tensor((32, 32), dtype=T.bfloat16),
    b: T.Tensor((32, 32), dtype=T.bfloat16),
    bias: T.Tensor((bias_rows, bias_cols), (32, 1), dtype=T.float32),
    out: T.Tensor((32, 32), dtype=T.float32, access="output"),
  ):
    T.store(out, T.dot(a, b, implementation=implementation) + T.load(bias))

  compiled = T.compile(kernel, compiler=make_compiler(jobs=1, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  a = np.ones((32, 32), dtype=ml_dtypes.bfloat16)
  storage = np.arange(1024, dtype=np.float32).reshape(32, 32)
  out = np.empty_like(storage)
  for m, n in [(1, 32), (32, 1), (1, 1), (32, 32)]:
    bias = storage[:m, :n]
    compiled(a, a, bias, out)
    np.testing.assert_array_equal(out, np.broadcast_to(32 + bias, out.shape))


def test_inline_dispatch_keeps_architectural_owners_inside_the_kernel():
  artifact = CPUBackend().lower(template().ir, (), target=matrix_test_target("AVX512"))
  assert any(isinstance(node, I.HardwareRegion) and node.kind == "amx" for node in nodes(artifact.kernel.body))
  assert "dsl_recipe_dot_fallback" not in artifact.source


@pytest.fixture(scope="module")
def native_inline_dispatch(tmp_path_factory):
  import vecops
  from dsl_test_utils import amx_available_for_test, make_compiler

  if not amx_available_for_test():
    pytest.skip("requires an AMX target to exercise native matrix dispatch")
  root = tmp_path_factory.mktemp("inline-matrix-dispatch")
  compiled = T.compile(
    numeric_template(),
    compiler=make_compiler(jobs=2, cache_dir=root / "cache", build_dir=root / "build"),
  )
  arguments = (
    vecops.TensorMeta((33, 65), dtype="bfloat16"),
    vecops.TensorMeta((65, 35), dtype="bfloat16"),
    vecops.TensorMeta((1, 35), dtype="float32"),
    vecops.TensorMeta((33, 35), dtype="float32", access=vecops.TensorAccess.output),
  )
  with vecops.collect_compile_requests() as collector:
    compiled.operator(*arguments, **compiled._core.specialization_values)
  assert len(collector.requests) == 1
  vecops.compile_batch(collector.requests, parallelism=2, execution_parallelism=1)
  return compiled


@pytest.mark.parametrize(
  "m,n,k,alias",
  [
    (1, 8, 0, "prior"),
    (1, 8, 1, "prior"),
    (1, 8, 65, "prior"),
    (8, 1, 65, "prior"),
    (1, 8, 65, "A"),
    (1, 8, 65, "B"),
    (32, 32, 17, "prior"),
    (33, 35, 65, "prior"),
    (33, 35, 65, "A"),
    (33, 35, 65, "B"),
  ],
)
def test_native_inline_dispatch_preserves_tail_seed_epilogue_and_alias(native_inline_dispatch, m, n, k, alias):
  check_native_tail_seed_epilogue_and_alias(native_inline_dispatch, m, n, k, alias)


def test_online_amx_packing_boundary_does_not_escape_to_standalone_packers(monkeypatch):
  from vecops.language._compiler.backends.cpu import packing

  def packed_template(compute):
    m, n, k = (T.dynamic(lower=0) for _ in range(3))

    @T.template
    def kernel(
      A: T.Tensor((m, k), dtype=T.bfloat16),
      B: T.Tensor((k, n), dtype=T.bfloat16),
      P: T.Tensor((4096,), dtype=T.bfloat16, access="output"),
      C: T.Tensor((m, n), dtype=T.float32, access="output"),
    ):
      T.pack_into(B, P, side="B", format="amx")
      if compute:
        b = T.packed_view(P, (k, n), side="B", format="amx")
        T.store(C, T.dot(T.load(A), b, implementation="amx"))

    return kernel

  observed = []
  original = packing.expand_helper

  class PackingCaptured(Exception):
    pass

  def record(helper, *args, **kwargs):
    _, body = original(helper, *args, **kwargs)
    calls = [node for node in nodes(I.Block(body)) if isinstance(node, I.ExitRegion) and node.outlined]
    observed.append(bool(calls))
    assert all(not any(isinstance(node, I.HardwareRegion) for node in nodes(call.body)) for call in calls)
    raise PackingCaptured

  monkeypatch.setattr(packing, "expand_helper", record)
  for compute in (False, True, False):
    with pytest.raises(PackingCaptured):
      CPUBackend().lower(packed_template(compute).ir, (), target=matrix_test_target("AVX512"))
  assert observed == [False, True, False]


def test_native_online_amx_pack_calls_preserve_layouts_aliases_padding_and_canaries(tmp_path):
  import numpy as np
  from dsl_test_utils import amx_available_for_test, make_compiler

  if not amx_available_for_test():
    pytest.skip("requires native AMX compute and online packing")
  pytest.importorskip("ml_dtypes")
  m, n, k, capacity = (T.dynamic(lower=0) for _ in range(4))
  rs, cs = T.dynamic(), T.dynamic()

  @T.template
  def kernel(
    A: T.Tensor((m, k), dtype=T.bfloat16),
    B: T.Tensor((k, n), (rs, cs), dtype=T.bfloat16),
    P: T.Tensor((capacity,), dtype=T.bfloat16, access="output"),
    C: T.Tensor((m, n), dtype=T.float32, access="output"),
  ):
    T.pack_into(B, P, side="B", format="amx")
    packed = T.packed_view(P, (k, n), side="B", format="amx")
    T.store(C, T.dot(T.load(A), packed, implementation="amx"))

  compiled = T.compile(
    kernel,
    compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"),
  )
  dtype = np.dtype("bfloat16")
  for reduction, columns, layout in ((32, 32, "row"), (32, 32, "column"), (33, 19, "reverse"), (0, 19, "row")):
    for alias in (False, True):
      rows = 17
      chunks = (reduction + 31) // 32
      count = ((columns + 15) // 16) * chunks * 512
      storage = np.full(count + 16, 0x7FC1, dtype=np.uint16).view(dtype)
      values = (np.arange(reduction * columns).reshape(reduction, columns) % 9 - 4).astype(dtype)
      if alias:
        b = storage[: values.size].reshape(values.shape)
        b[...] = values
      else:
        b = values.copy()
      if layout == "column":
        b = b.T.copy().T if not alias else b.reshape(columns, reduction).T
      elif layout == "reverse":
        b = b[:, ::-1]
      before_b = b.copy()
      before_extra = storage.view(np.uint16)[count:].copy()
      a = (np.arange(rows * reduction).reshape(rows, reduction) % 7 - 3).astype(dtype)
      before_a = a.copy()
      output = np.full(rows * columns + 8, 0x7FC12345, dtype=np.uint32).view(np.float32)
      c = output[: rows * columns].reshape(rows, columns)
      expected = np.zeros(count, dtype=np.uint16)
      for kk in range(reduction):
        for column in range(columns):
          base = (column // 16 * chunks + kk // 32) * 512
          offset = kk % 32 // 2 * 32 + column % 16 * 2 + kk % 2
          expected[base + offset] = before_b.view(np.uint16)[kk, column]
      compiled.operator.native(a, b, storage, c, **compiled._core.specialization_values)
      np.testing.assert_array_equal(c, before_a.astype(np.float64) @ before_b.astype(np.float64))
      np.testing.assert_array_equal(storage.view(np.uint16)[:count], expected)
      np.testing.assert_array_equal(storage.view(np.uint16)[count:], before_extra)
      np.testing.assert_array_equal(output.view(np.uint32)[rows * columns :], 0x7FC12345)
      np.testing.assert_array_equal(a.view(np.uint16), before_a.view(np.uint16))
      if not alias:
        np.testing.assert_array_equal(b.view(np.uint16), before_b.view(np.uint16))
