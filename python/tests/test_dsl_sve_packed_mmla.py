# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Ordinary-SVE MMLA consumes SME-packed input without owning ZA.

Cross compilation checks real ISA routes; target execution remains required
for correctness/performance conclusions. Register values are never arrays.
"""


import pytest
import vecops.language as T
from arm_test_utils import sme_available
from dsl_test_utils import make_compiler
from sve_packed_test_utils import packed_mmla_template
from vecops._arm_vector_state import get_vector_state
from vecops.language._compiler.backends.cpu.capabilities import CPP_TYPES


def _body(source, marker):
  start = source.index("{", source.index(marker) + len(marker))
  depth = 1
  for position in range(start + 1, len(source)):
    depth += (source[position] == "{") - (source[position] == "}")
    if depth == 0:
      return source[start + 1 : position]
  raise AssertionError(f"unclosed block following {marker}")


def _cross_wrapper(source, dtype, output):
  acc = "float32" if dtype == "bfloat16" else "int32"
  definitions = [
    '#include "vecops/Kernel.h"',
    "namespace vecops::spec { inline constexpr auto Parallelism = vecops::meta::cint<1>; }",
    source,
    (
      'extern "C" void packed_mmla(void* raw_a,void* ap,void* bp,void* dp,void* cp,void* biasp, '
      "vecops::nint_t m,vecops::nint_t n,vecops::nint_t k,vecops::nint_t psa,vecops::nint_t psb,"
      "vecops::nint_t d0,vecops::nint_t d1,vecops::nint_t c0,vecops::nint_t c1) {"
    ),
  ]
  for name, pointer, element, shape, stride in (
    ("A", "raw_a", dtype, "vecops::meta::Any{m},vecops::meta::Any{k}", "vecops::meta::Any{k},vecops::meta::cint<1>"),
    ("AP", "ap", dtype, "vecops::meta::Any{psa}", "vecops::meta::cint<1>"),
    ("BP", "bp", dtype, "vecops::meta::Any{psb}", "vecops::meta::cint<1>"),
    ("D", "dp", acc, "vecops::meta::Any{m},vecops::meta::Any{n}", "vecops::meta::Any{d0},vecops::meta::Any{d1}"),
    ("C", "cp", output, "vecops::meta::Any{m},vecops::meta::Any{n}", "vecops::meta::Any{c0},vecops::meta::Any{c1}"),
    ("Bias", "biasp", acc, "vecops::meta::cint<1>,vecops::meta::Any{n}", "vecops::meta::Any{n},vecops::meta::cint<1>"),
  ):
    definitions.append(
      f"auto {name}=vecops::tensor::make_tensor(static_cast<{CPP_TYPES[T.DType(element)]}*>({pointer}),"
      f"vecops::tensor::make_shape({shape}),vecops::tensor::make_strides({stride}));"
    )
  definitions.extend(("__kernel__(A,AP,BP,D,C,Bias);", "}"))
  return "\n".join(definitions)


@pytest.mark.skipif(not sme_available(), reason="target ordinary-SVE/SME packing geometry required")
@pytest.mark.parametrize(
  "dtype,output", (("bfloat16", "float32"), ("bfloat16", "bfloat16"), ("int8", "int32"), ("uint8", "int32"))
)
def test_mmla_arm_native_shapes_tails_fusion_and_strides(dtype, output, tmp_path):
  import numpy as np

  if dtype == "bfloat16":
    pytest.importorskip("ml_dtypes")
  state = get_vector_state()
  assert state.sme_bytes is not None
  acc = "float32" if dtype == "bfloat16" else "int32"
  kp, panel = (2 if dtype == "bfloat16" else 4), state.sme_bytes // 2
  compiler = make_compiler(target="Native", jobs=4, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")
  kernel = T.compile(packed_mmla_template(dtype, output), compiler=compiler)
  rng = np.random.default_rng(194)

  def pack(array):
    spatial, k = array.shape
    packed = np.zeros(((spatial + panel - 1) // panel, (k + kp - 1) // kp, panel, kp), dtype=dtype)
    for row in range(spatial):
      for col in range(k):
        packed[row // panel, col // kp, row % panel, col % kp] = array[row, col]
    return packed.reshape(-1)

  def output_array(m, n, layout):
    itemsize = np.dtype(output).itemsize
    strides = (n, 1) if layout == "row" else (1, m) if layout == "column" else (2 * n + 3, 2)
    backing = np.empty(max(1, (m - 1) * strides[0] + (n - 1) * strides[1] + 1), dtype=output)
    positive = np.ndarray((m, n), dtype=output, buffer=backing, strides=tuple(s * itemsize for s in strides))
    return positive[::-1, ::-1] if layout == "negative" else positive

  maximum = 1025 if dtype == "bfloat16" else 513
  for m, n in ((2, 2), (2, 4), (2, 8), (4, 2), (4, 4), (8, 2)):
    for k in (0, 1, 2, 3, 4, 5, 257, maximum, maximum + 1):
      lo = 0 if dtype == "uint8" else -3
      a, b = rng.integers(lo, 4, size=(m, k)), rng.integers(lo, 4, size=(k, n))
      a = (a / 8 if dtype == "bfloat16" else a).astype(dtype)
      b = (b / 8 if dtype == "bfloat16" else b).astype(dtype)
      ap, bp = pack(a), pack(b.T)
      bias = rng.integers(-2, 3, size=(1, n)).astype(acc)
      for layout in ("row", "column", "strided", "negative"):
        c = output_array(m, n, layout)
        for prior_mode in ("full", "broadcast", "alias", "broadcast_alias"):
          if prior_mode in {"alias", "broadcast_alias"} and output != acc:
            continue
          if prior_mode in {"alias", "broadcast_alias"}:
            c[:] = rng.integers(-3, 4, size=(m, n))
            d = np.broadcast_to(c[:1], (m, n)) if prior_mode == "broadcast_alias" else c
          elif prior_mode == "broadcast":
            d = np.broadcast_to(rng.integers(-3, 4, size=(1, n)).astype(acc), (m, n))
          else:
            d = rng.integers(-3, 4, size=(m, n)).astype(acc)
          expected = np.maximum(a.astype(acc) @ b.astype(acc) + d.copy() + bias, 0).astype(output)
          kernel.operator.native(a, ap, bp, d, c, bias, **kernel._core.specialization_values)
          np.testing.assert_array_equal(c, expected, err_msg=f"{dtype}/{output}, {(m, n, k)}, {layout}/{prior_mode}")
