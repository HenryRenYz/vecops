# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Aligned windows keep root panel pitch; unaligned windows keep the decoder."""

import platform

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler, matrix_test_target
from vecops._arm_vector_state import VectorState, get_vector_state
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.frontend.parser import lower
from vecops.language._compiler.ir import DeclareState
from vecops.language._compiler.ir.traversal import nodes


def template(family, *, shift=32, tiled=False, mixed=False):
  ca, cb = T.dynamic(lower=0), T.dynamic(lower=0)

  @T.template
  def kernel(AP: T.Tensor((ca,), dtype=T.bfloat16), BP: T.Tensor((cb,), dtype=T.bfloat16),
             B: T.Tensor((32, 32), dtype=T.bfloat16),
             C: T.Tensor((32, 32), dtype=T.float32, access="output")):
    a = T.packed_view(AP, (96, 160), side="A", format=family)[shift:shift + 32, 32:64]
    b = T.load(B) if mixed else T.packed_view(BP, (160, 96), side="B", format=family)[32:64, shift:shift + 32]
    if tiled:
      T.store(C, T.matmul(a, b, implementation=family))
    else:
      T.store(C, T.dot(a, b, implementation=family))

  return kernel


@pytest.mark.parametrize("family", ["amx", "sme"])
@pytest.mark.parametrize("tiled,mixed", [(False, False), (True, False), (False, True)])
def test_aligned_native_subviews_borrow_root_stride(family, tiled, mixed):
  lowered = CPUBackend().lower(template(family, tiled=tiled, mixed=mixed).ir, (),
                              target=matrix_test_target("AVX512" if family == "amx" else "SME"),
                              options={"_vector_state": VectorState(64, 64)})
  assert "borrowed aligned native packed subview with original panel pitch" in lowered.kernel.diagnostics
  body = lowered.source.partition("void __kernel__")[2]
  assert "packed input buffer too small" in body
  assert "packed input and matrix output may not overlap" in body
  assert "pack_offset" not in body


@pytest.mark.parametrize("family", ["amx", "sme"])
def test_unaligned_native_subviews_retain_decoder(family):
  lowered = CPUBackend().lower(template(family, shift=3).ir, (),
                              target=matrix_test_target("AVX512" if family == "amx" else "SME"),
                              options={"_vector_state": VectorState(64, 64)})
  assert "borrowed aligned native packed subview with original panel pitch" not in lowered.kernel.diagnostics
  assert "pack_offset" in lowered.source.partition("void __kernel__")[2]


def runtime_prefix_template(family, alignment):
  length = T.dynamic(alignment=alignment, lower=0, upper=96)

  @T.template
  def kernel(AP: T.Tensor((8192,), dtype=T.bfloat16), BP: T.Tensor((8192,), dtype=T.bfloat16),
             Prefix: T.Tensor((length,), dtype=T.uint8),
             C: T.Tensor((32, 32), dtype=T.float32, access="output")):
    k = Prefix.shape[0]
    left = T.packed_view(AP, (64, 128), side="A", format=family)[32:64, :k]
    right = T.packed_view(BP, (128, 64), side="B", format=family)[:k, 32:64]
    T.store(C, T.dot(left, right, implementation=family))

  return kernel


@pytest.mark.parametrize("family", ["amx", "sme"])
@pytest.mark.parametrize("alignment", [1, 32])
def test_runtime_packed_prefix_preserves_pitch_only_for_complete_groups(family, alignment):
  kernel = runtime_prefix_template(family, alignment)
  lowered = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("AVX512" if family == "amx" else "SME"),
                              options={"_vector_state": VectorState(64, 64)})
  borrowing = "borrowed aligned native packed subview with original panel pitch"
  body = lowered.source.partition("void __kernel__")[2]
  assert (borrowing in lowered.kernel.diagnostics) == (alignment == 32)
  assert ("pack_offset" not in body) == (alignment == 32)


def runtime_origin_template(family, alignment):
  origin = T.dynamic(alignment=alignment, lower=0, upper=64)

  @T.template
  def kernel(AP: T.Tensor((96 * 160,), dtype=T.bfloat16),
             BP: T.Tensor((160 * 96,), dtype=T.bfloat16),
             Origin: T.Tensor((origin,), dtype=T.uint8),
             C: T.Tensor((32, 32), dtype=T.float32, access="output")):
    start = Origin.shape[0]
    end = start + 32
    a = T.packed_view(AP, (96, 160), side="A", format=family)[start:end, start:end]
    b = T.packed_view(BP, (160, 96), side="B", format=family)[start:end, start:end]
    T.store(C, T.dot(a, b, implementation=family))

  return kernel


@pytest.mark.parametrize("family", ["amx", "sme"])
@pytest.mark.parametrize("alignment", [1, 32])
def test_runtime_packed_origins_require_aligned_panels_and_groups(family, alignment):
  template = runtime_origin_template(family, alignment)
  lowered = CPUBackend().lower(template.ir, (), target=matrix_test_target("AVX512" if family == "amx" else "SME"),
                              options={"_vector_state": VectorState(64, 64)})
  borrowing = "borrowed aligned native packed subview with original panel pitch"
  body = lowered.source.partition("void __kernel__")[2]
  assert (borrowing in lowered.kernel.diagnostics) == (alignment == 32)
  assert ("pack_offset" not in body) == (alignment == 32)


@pytest.mark.parametrize("family", ["amx", "sme"])
def test_grid_selected_packed_panels_stay_packed(family):
  @T.template
  def kernel(A: T.Tensor((32, 128), dtype=T.bfloat16),
             BP: T.Tensor((128 * 96,), dtype=T.bfloat16),
             C: T.Tensor((32, 96), dtype=T.float32, access="output")):
    assert T.view_disjoint(BP, C)
    weights = T.packed_view(BP, (128, 96), side="B", format=family)
    for group in T.grid(3):
      begin = (group * 6 // 3) * 16
      end = T.min(96, ((group + 1) * 6 // 3) * 16)
      T.store(C[:, begin:end], T.dot(A, weights[:, begin:end], implementation=family))

  lowered = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("AVX512" if family == "amx" else "SME"),
                              options={"_vector_state": VectorState(64, 64)})
  assert "borrowed aligned native packed subview with original panel pitch" in lowered.kernel.diagnostics
  assert "pack_offset" not in lowered.source.partition("void __kernel__")[2]


def packed_state_template(family, *, sliced, observed=False, side="B"):
  capacity = T.dynamic(lower=0, upper=2048)
  length = T.dynamic(lower=0, upper=32)
  reassign = False

  @T.template
  def kernel(BP: T.Tensor((capacity,), dtype=T.bfloat16),
             Prefix: T.Tensor((length,), dtype=T.uint8),
             C: T.Tensor((32, 32), dtype=T.bfloat16, access="output")):
    private = T.alloc((BP.shape[0],), dtype=T.bfloat16)
    T.copy(BP, private)
    value = T.packed_view(private, (32, 32), side=side, format=family)
    if sliced:
      value = value[:, :Prefix.shape[0]]
    for i in T.serial(1, unroll=1):
      if observed:
        T.store(C[:, :Prefix.shape[0]] if sliced else C, value)
      else:
        T.store(C[i, :], 1)
      # The frontend promotes this name before eliminating the dead branch.
      if reassign:
        value = T.load(C)

  return kernel


@pytest.mark.parametrize("family", ["amx", "sme"])
@pytest.mark.parametrize("sliced,observed", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("side", ["A", "B"])
def test_packed_state_only_decodes_when_observed(family, sliced, observed, side):
  kernel = packed_state_template(family, sliced=sliced, observed=observed, side=side)
  assert any(isinstance(node, DeclareState) for node in nodes(lower(kernel.ir).body))
  lowered = CPUBackend().lower(kernel.ir, (), target=matrix_test_target("AVX512" if family == "amx" else "SME"),
                              options={"_vector_state": VectorState(64, 64)})
  assert any(isinstance(node, DeclareState) for node in nodes(lowered.kernel.body)) == observed
  body = lowered.source.partition("void __kernel__")[2]
  assert "packed input buffer too small" in body
  assert ("pack_offset" in body or "load_amx_a_panel" in body) == observed


def test_dead_packed_state_still_rejects_an_invalid_capacity(tmp_path):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  family = "sme" if platform.machine().lower() in {"aarch64", "arm64"} else "amx"
  kernel = packed_state_template(family, sliced=True)
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(kernel, compiler=compiler)
  output = np.zeros((32, 32), dtype=bf16)
  prefix = np.zeros(17, dtype=np.uint8)
  with pytest.raises((ValueError, RuntimeError), match="packed input buffer too small"):
    compiled(np.zeros(1, dtype=bf16), prefix, output)
  np.testing.assert_array_equal(output, 0)
  compiled(np.zeros(2048, dtype=bf16), prefix, output)
  np.testing.assert_array_equal(output[0], 1)


def pack(value, side, family, span):
  spatial, reduction = value.shape if side == "A" else value.shape[::-1]
  logical = value if side == "A" else value.T
  group, kr = 2, 32
  if family == "amx":
    out = np.full(((spatial + 15) // 16, (reduction + kr - 1) // kr, 16, kr), np.nan, dtype=value.dtype)
    for s in range(spatial):
      for k in range(reduction):
        if side == "A":
          out[s // 16, k // kr, s % 16, k % kr] = logical[s, k]
        else:
          out[s // 16, k // kr, k % kr // group, s % 16 * group + k % group] = logical[s, k]
  else:
    out = np.full(((spatial + span - 1) // span, (reduction + group - 1) // group, span * group), np.nan, dtype=value.dtype)
    for s in range(spatial):
      for k in range(reduction):
        out[s // span, k // group, s % span * group + k % group] = logical[s, k]
  return out.reshape(-1)


def test_runtime_prefix_numerics_and_zero_preserve_root_pitch(tmp_path):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  family = "sme" if platform.machine().lower() in {"aarch64", "arm64"} else "amx"
  span = (get_vector_state().sme_bytes or 0) // 2 if family == "sme" else 16
  if family == "sme" and span != 32:
    pytest.skip("catalog uses a 32-row physical panel")
  a = ((np.arange(64 * 128).reshape(64, 128) % 13 - 6) / 8).astype(bf16)
  b = ((np.arange(128 * 64).reshape(128, 64) % 11 - 5) / 8).astype(bf16)
  ap, bp = pack(a, "A", family, span), pack(b, "B", family, span)
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(runtime_prefix_template(family, 32), compiler=compiler)
  output = np.empty((32, 32), dtype=np.float32)
  for k in (0, 32, 64, 96):
    compiled(ap, bp, np.empty(k, dtype=np.uint8), output)
    np.testing.assert_array_equal(output, a[32:64, :k].astype(np.float32) @ b[:k, 32:64].astype(np.float32))


def test_runtime_origin_numerics_preserve_root_pitch(tmp_path):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  family = "sme" if platform.machine().lower() in {"aarch64", "arm64"} else "amx"
  span = (get_vector_state().sme_bytes or 0) // 2 if family == "sme" else 16
  if family == "sme" and span != 32:
    pytest.skip("catalog uses a 32-row physical panel")
  a = ((np.arange(96 * 160).reshape(96, 160) % 13 - 6) / 8).astype(bf16)
  b = ((np.arange(160 * 96).reshape(160, 96) % 11 - 5) / 8).astype(bf16)
  ap, bp = pack(a, "A", family, span), pack(b, "B", family, span)
  compiler = make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  compiled = T.compile(runtime_origin_template(family, 32), compiler=compiler)
  output = np.empty((32, 32), dtype=np.float32)
  for start in (64, 0, 32, 64):
    compiled(ap, bp, np.empty(start, dtype=np.uint8), output)
    interval = slice(start, start + 32)
    np.testing.assert_array_equal(
      output, a[interval, interval].astype(np.float32) @ b[interval, interval].astype(np.float32)
    )


@pytest.mark.parametrize("tiled,mixed", [(False, False), (True, False), (False, True)])
def test_native_subview_numerics_original_pitch_and_alias_rejection(tiled, mixed, tmp_path):
  bf16 = pytest.importorskip("ml_dtypes").bfloat16
  family = "sme" if platform.machine().lower() in {"aarch64", "arm64"} else "amx"
  span = 2 * (get_vector_state().sme_bytes or 64) // 4
  if family == "sme" and span != 32:
    pytest.skip("catalog uses a 32-row physical panel")
  a = ((np.arange(96 * 160).reshape(96, 160) % 13 - 6) / 8).astype(bf16)
  b = ((np.arange(160 * 96).reshape(160, 96) % 11 - 5) / 8).astype(bf16)
  ap, bp = pack(a, "A", family, span), pack(b, "B", family, span)
  right = b[32:64, 32:64].copy()
  out = np.empty((32, 32), dtype=np.float32)
  compiled = T.compile(template(family, tiled=tiled, mixed=mixed),
                       compiler=make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build"))
  def call(c):
    compiled.operator.native(ap, bp, right, c, **compiled._core.specialization_values)
  call(out)
  np.testing.assert_array_equal(out, a[32:64, 32:64].astype(np.float32) @ right.astype(np.float32))
  before = ap.view(np.uint8).copy()
  with pytest.raises(Exception, match="may not overlap"):
    call(ap.view(np.float32)[:1024].reshape(32, 32))
  np.testing.assert_array_equal(ap.view(np.uint8), before)
