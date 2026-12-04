# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Canonical dtype names do not depend on optional framework imports."""

import subprocess
import sys

import pytest
import vecops
import vecops.language as T
from vecops._dtype import DTYPE_CONSTANTS, dtype_itemsize, dtype_name, framework_dtype, is_native_dtype


DTYPE_NAMES = tuple(dtype_name(dtype) for dtype in DTYPE_CONSTANTS.values())


@pytest.mark.parametrize(
  "name",
  [
    "bool",
    "bool_",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
  ],
)
def test_canonical_dtype_name(name):
  expected = getattr(vecops, "bool_" if name == "bool" else name)
  assert vecops.normalize_dtype(name) == expected
  assert T.DType(name).abi == expected
  assert vecops.normalize_dtype(T.DType(name)) == expected
  canonical = "bool" if name == "bool_" else name
  assert dtype_name(expected) == canonical
  assert T.DType(name).itemsize == dtype_itemsize(expected)


def test_language_dtype_exports_follow_the_shared_registry():
  for name, dtype in DTYPE_CONSTANTS.items():
    assert getattr(T, name) is T.DType(dtype)
    assert name in T.__all__
    assert is_native_dtype(dtype)
  assert not is_native_dtype("float32")
  assert not is_native_dtype(None)


def test_canonical_names_without_framework_imports():
  result = subprocess.run(
    [
      sys.executable,
      "-c",
      """
import sys
import vecops
import vecops.language as T
from vecops._dtype import _NAMES
for name, expected in _NAMES.items():
    assert vecops.normalize_dtype(name) == expected
    assert T.DType(name).abi == expected
assert 'numpy' not in sys.modules
assert 'torch' not in sys.modules
""",
    ],
    check=False,
    capture_output=True,
    text=True,
  )
  assert result.returncode == 0, result.stdout + result.stderr


def test_unknown_dtype_name_is_rejected():
  with pytest.raises(TypeError, match="unsupported dtype"):
    vecops.normalize_dtype("not-a-dtype")


@pytest.mark.parametrize("name", tuple(DTYPE_NAMES))
def test_torch_dtypes_and_jit_keys(name):
  torch = pytest.importorskip("torch")
  actual = getattr(torch, name, None)
  if actual is None:
    pytest.skip(f"Torch does not expose {name}")
  from vecops.language.expr import cache_key, normalize_value

  expected = vecops.normalize_dtype(name)
  assert vecops.normalize_dtype(actual) == expected
  assert framework_dtype(T.DType(name), "torch") == actual
  assert cache_key(normalize_value(name, name="dtype")) == cache_key(normalize_value(actual, name="dtype"))


@pytest.mark.parametrize("name", tuple(n for n in DTYPE_NAMES if n != "bfloat16"))
def test_numpy_dtypes_and_native_views(name):
  np = pytest.importorskip("numpy")
  from vecops.language.expr import cache_key, normalize_value

  actual = np.dtype(name)
  expected = vecops.normalize_dtype(name)
  assert vecops.normalize_dtype(actual) == expected
  assert framework_dtype(T.DType(name), "numpy") == actual
  assert dtype_itemsize(actual) == actual.itemsize
  assert cache_key(normalize_value(name, name="dtype")) == cache_key(normalize_value(actual, name="dtype"))
  view = vecops._C.TensorView(np.zeros(3, dtype=actual))
  assert view.dtype == expected


def test_unspecified_and_non_native_dtypes_are_not_concrete():
  np = pytest.importorskip("numpy")
  with pytest.raises(TypeError, match="unsupported dtype"):
    vecops.normalize_dtype(None)
  swapped = np.dtype("float32").newbyteorder("S")
  with pytest.raises(TypeError, match="native-endian"):
    vecops.normalize_dtype(swapped)
  with pytest.raises(TypeError, match="native-endian"):
    vecops._C.TensorView(np.zeros(3, dtype=swapped))
  with pytest.raises(TypeError, match="unsupported NumPy dtype"):
    vecops._C.TensorView(np.zeros(3, dtype="V2"))


def test_jit_normalizes_dtype_names_and_keeps_ordinary_strings():
  from vecops.language.expr import normalize_value

  assert normalize_value("not-a-dtype") == "not-a-dtype"
  # Framework aliases must not change ordinary string JIT keys on import.
  assert normalize_value("d") == "d"
  assert normalize_value("bfloat16") is T.bfloat16
  assert normalize_value(T.bfloat16, name="other") is T.bfloat16
  with pytest.raises(TypeError, match="unsupported dtype"):
    T.Tensor((1,), dtype="Element")


def test_numpy_bfloat16_extension_and_jit_keys():
  np = pytest.importorskip("numpy")
  ml_dtypes = pytest.importorskip("ml_dtypes")
  from vecops.language.expr import cache_key, normalize_value

  actual = np.dtype(ml_dtypes.bfloat16)
  assert vecops.normalize_dtype(actual) == vecops.bfloat16
  assert vecops.normalize_dtype(ml_dtypes.bfloat16) == vecops.bfloat16
  assert framework_dtype(T.DType("bfloat16"), "numpy") == actual
  assert cache_key(normalize_value("bfloat16")) == cache_key(normalize_value(ml_dtypes.bfloat16))
  assert vecops._C.TensorView(np.zeros(3, dtype=actual)).dtype == vecops.bfloat16


def test_numpy_bfloat16_without_extension_fails_explicitly():
  result = subprocess.run(
    [
      sys.executable,
      "-c",
      """
import sys
import numpy
from vecops._dtype import framework_dtype
try:
    framework_dtype('bfloat16', 'numpy')
except TypeError as error:
    assert 'registered extension' in str(error)
else:
    raise AssertionError('BF16 must not fall back to another dtype')
assert 'ml_dtypes' not in sys.modules
assert 'torch' not in sys.modules
""",
    ],
    check=False,
    capture_output=True,
    text=True,
  )
  assert result.returncode == 0, result.stdout + result.stderr


def test_torch_bridge_covers_all_vecops_dtypes():
  from vecops._schema_bridge import _argument_contract

  definition = vecops.KernelDef(
    "dtype_bridge_coverage",
    [vecops.ValueDef(name, getattr(vecops, "bool_" if name == "bool" else name)) for name in DTYPE_NAMES],
  )._native()
  assert [dtype for flags, dtype, output in _argument_contract(definition)] == [
    parameter.dtype for parameter in definition.inputs
  ]


def test_framework_storage_dtypes_are_not_kernel_dtypes():
  np = pytest.importorskip("numpy")
  torch = pytest.importorskip("torch")

  assert framework_dtype("torch.bfloat16", "torch") == torch.bfloat16
  assert framework_dtype("torch.complex64", "torch", allow_framework_only=True) == torch.complex64
  assert framework_dtype("complex64", "numpy", allow_framework_only=True) == np.dtype("complex64")
  with pytest.raises(TypeError, match="unsupported dtype"):
    framework_dtype("complex64", "numpy")
  with pytest.raises(TypeError, match="unsupported dtype"):
    framework_dtype(torch.complex64, "torch")
  with pytest.raises(TypeError, match="unsupported dtype"):
    framework_dtype("not-a-dtype", "torch", allow_framework_only=True)


def test_memory_numpy_uses_shared_dtype_adapter():
  np = pytest.importorskip("numpy")
  if not hasattr(vecops, "memory"):
    pytest.skip("native memory support is unavailable")
  from vecops.memory import numpy as memory_numpy

  class Pool:
    def __init__(self):
      self.sizes = []

    def allocate(self, size, **options):
      self.sizes.append(size)
      return bytearray(size)

  pool = Pool()
  for value, expected in [
    (vecops.float32, np.dtype("float32")),
    (T.DType("uint16"), np.dtype("uint16")),
    (np.complex64, np.dtype("complex64")),
  ]:
    output = memory_numpy.zeros(3, dtype=value, pool=pool)
    assert output.dtype == expected
    assert pool.sizes[-1] == 3 * expected.itemsize
    np.testing.assert_array_equal(output, 0)


def test_dtype_objects_reach_kernel_vector_and_backend():
  import copy

  from vecops.language._compiler.ir import View
  from vecops.language._compiler.ir.traversal import nodes

  @T.func
  def make_vector():
    return T.Vector(T.bfloat16, N=8)

  def factory(dtype):
    @T.template
    def kernel(x: T.Tensor((35,), dtype=dtype),
               y: T.Tensor((35,), dtype=T.float32, access="output")):
      T.static_assert(x.dtype == T.bfloat16 and x.dtype.is_floating)
      T.static_assert(x.dtype.itemsize == 2)
      T.static_assert(make_vector().dtype == x.dtype)
      T.store(y, T.load(x, dtype=T.float32))

    return kernel

  constant, shorthand = factory(T.bfloat16), factory("bfloat16")
  assert constant.ir.canonical() == shorthand.ir.canonical()
  assert copy.deepcopy(T.bfloat16) is T.bfloat16
  artifact = constant.lower(target="AVX512").artifact
  assert {value.dtype for value in nodes(artifact.kernel.body) if isinstance(value, View)} == {
    T.bfloat16, T.float32
  }
  assert artifact.lowered.regions
  assert all(isinstance(region.dtype, T.DType) for region in artifact.lowered.regions)
  assert "vecops::bfloat16_t" in artifact.source
