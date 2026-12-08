# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Matrix values preserve write order, lexical reads, and coordinate maps."""

import platform
from types import SimpleNamespace

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops._arm_vector_state import VectorState
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.matrix_values import stage_matrix_values
from vecops.language._compiler.environment import freeze
from vecops.language._compiler.frontend.parser import lower
from vecops.language._compiler.ir.traversal import nodes
from vecops.language._compiler.backends.cpu.matrix_orientation import orient_matmul


@pytest.fixture
def compiler(tmp_path):
  return make_compiler(jobs=2, cache_dir=tmp_path / "cache", build_dir=tmp_path / "build")


@pytest.mark.parametrize("product", [T.dot, T.matmul], ids=["dot", "matmul"])
def test_matrix_value_leaves_explicit_aliasing_stores_observable(compiler, product):
  matrix = T.Tensor((2, 2), dtype=T.float32)
  output = T.Tensor((2, 2), dtype=T.float32, access="output")

  @T.template
  def kernel(a: matrix, b: matrix, alias: matrix, c: output):
    result = product(a, b, implementation="vector")
    T.store(c, result)
    T.store(c, result + T.load(alias))

  compiled = T.compile(kernel, compiler=compiler)
  left = right = np.ones((2, 2), dtype=np.float32)
  c = np.full((2, 2), 3, dtype=np.float32)
  compiled(left, right, c, c)
  np.testing.assert_array_equal(c, np.full((2, 2), 4, dtype=np.float32))


@pytest.mark.parametrize("product", [T.dot, T.matmul], ids=["dot", "matmul"])
def test_matrix_intrinsic_has_two_positional_operands(product):
  matrix = T.Tensor((2, 2), dtype=T.float32)

  @T.template
  def tuple_operand(a: matrix, b: matrix, c: matrix):
    product((a, b), c)

  @T.template
  def positional_seed(a: matrix, b: matrix, c: matrix):
    T.store(c, product(a, b, 0))

  for kernel in (tuple_operand, positional_seed):
    with pytest.raises((TypeError, ValueError), match="expects two matrix operands"):
      lower(kernel.ir)


def test_common_product_stages_once_before_exhaustive_branch(compiler):
  left = T.Tensor((3, 4), dtype=T.float32)
  right = T.Tensor((4, 5), dtype=T.float32)
  output = T.Tensor((3, 5), dtype=T.float32, access="output")

  @T.template
  def kernel(a: left, b: right, c: output, mode: T.int32):
    result = T.dot(a, b, implementation="vector")
    if mode == 1:
      T.store(c, result + 1)
    elif mode == 2:
      epilogue = result * 2
      T.store(c, epilogue)
    else:
      T.store(c, result - 1)

  environment = freeze({}, target="Native")
  ir = stage_matrix_values(lower(kernel.ir), SimpleNamespace(environment=environment)).ir
  scratch = [s for s in ir.body.statements if isinstance(s, I.Allocate)]
  assert len(scratch) == 1
  assert all(not isinstance(s, I.Allocate) or s is scratch[0] for s in nodes(ir.body))
  assert ir.body.statements.index(scratch[0]) < next(
    index for index, statement in enumerate(ir.body.statements) if isinstance(statement, I.If)
  )

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(12, dtype=np.float32).reshape(3, 4)
  b = np.arange(20, dtype=np.float32).reshape(4, 5)
  c = np.empty((3, 5), dtype=np.float32)
  for mode, expected in [(1, a @ b + 1), (2, (a @ b) * 2), (3, a @ b - 1)]:
    compiled(a, b, c, mode)
    np.testing.assert_array_equal(c, expected)


@pytest.mark.parametrize("layout", ["expand", "indices", "reshape", "captured"])
def test_column_major_matrix_preserves_epilogue_coordinates(compiler, layout):
  left = T.Tensor((3, 4), dtype=T.float32)
  right = T.Tensor((4, 5), dtype=T.float32)
  gain = T.Tensor((3,), dtype=T.float32, access="inout")
  output = T.Tensor((3, 5), (1, 3), dtype=T.float32, access="output")

  @T.template
  def kernel(a: left, b: right, g: gain, c: output):
    if layout == "reshape":
      modifier = T.reshape(T.load(g), (3, 1))
    else:
      modifier = T.expand_dims(T.load(g), 1)
    if layout == "indices":
      modifier = modifier + T.cast(T.indices((3, 5), axis=0), T.float32)
    if layout == "captured":
      T.store(g, T.full((3,), 100.0))
    result = T.matmul(a, b, implementation="vector")
    T.store(c, result + modifier)

  options = {}
  context = SimpleNamespace(options=options, environment=freeze(options, target="Native"))
  ir = stage_matrix_values(lower(kernel.ir), context).ir
  store = orient_matmul(ir, context).body.statements[-1]
  assert I.constant(store.destination.strides[1]) == 1

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(12, dtype=np.float32).reshape(3, 4)
  b = np.arange(20, dtype=np.float32).reshape(4, 5)
  g = np.asarray([2, 3, 6], dtype=np.float32)
  c = np.empty((3, 5), dtype=np.float32, order="F")
  expected = a @ b + g[:, None]
  if layout == "indices":
    expected += np.arange(3)[:, None]
  compiled(a, b, g, c)
  np.testing.assert_array_equal(c, expected)


def test_column_major_matrix_promotes_trailing_bias(compiler):
  @T.template
  def kernel(a: T.Tensor((3, 4), dtype=T.float32),
             b: T.Tensor((4, 5), dtype=T.float32),
             bias: T.Tensor((2, 5), dtype=T.float32),
             c: T.Tensor((3, 5), (1, 3), dtype=T.float32, access="output")):
    value = T.matmul(a, b, implementation="vector")
    T.store(c, value + T.load(bias[1, :]))

  compiled = T.compile(kernel, compiler=compiler)
  a = np.arange(12, dtype=np.float32).reshape(3, 4)
  b = np.arange(20, dtype=np.float32).reshape(4, 5)
  bias = np.arange(10, dtype=np.float32).reshape(2, 5)
  c = np.empty((3, 5), dtype=np.float32, order="F")
  compiled(a, b, bias, c)
  np.testing.assert_array_equal(c, a @ b + bias[1])


def test_two_product_epilogue_transposes_the_final_values(compiler):
  rows, columns, reduction = 19, 13, 7

  @T.template
  def kernel(a: T.Tensor((rows, reduction), dtype=T.float32),
             b: T.Tensor((reduction, columns), dtype=T.float32),
             g: T.Tensor((reduction, columns), dtype=T.float32),
             keep: T.Tensor((rows,), dtype=T.bool_),
             output: T.Tensor((rows, columns), (1, rows), dtype=T.float32, access="output")):
    value = T.dot(a, b)
    gate = T.dot(a, g)
    T.store(output, T.where(T.expand_dims(T.load(keep), 1), value * gate, 0))

  compiled = T.compile(kernel, compiler=compiler)
  assert any("matrix epilogue(s) for contiguous transpose writeback" in message
             for message in compiled.kernel_ir.diagnostics)
  random = np.random.default_rng(432)
  a = random.integers(-2, 3, (rows, reduction)).astype(np.float32)
  b = random.integers(-2, 3, (reduction, columns)).astype(np.float32)
  g = random.integers(-2, 3, (reduction, columns)).astype(np.float32)
  keep = np.arange(rows) % 3 != 0
  output = np.empty((rows, columns), dtype=np.float32, order="F")
  compiled(a, b, g, keep, output)
  np.testing.assert_array_equal(output, np.where(keep[:, None], (a @ b) * (a @ g), 0))


@pytest.mark.parametrize("packing,expected", [("A", "B"), ("B", "A"), ("AB", "AB")])
def test_matrix_orientation_transposes_packing_roles_and_block_sizes(packing, expected):
  left = T.Tensor((3, 4), dtype=T.float32)
  right = T.Tensor((4, 5), dtype=T.float32)
  output = T.Tensor((3, 5), (1, 3), dtype=T.float32, access="output")

  @T.template
  def kernel(a: left, b: right, c: output):
    T.store(c, T.matmul(a, b, BM=2, BN=3, BK=4, packing=packing, implementation="vector"))

  options = {}
  environment = freeze(options, target="Native")
  ir = orient_matmul(lower(kernel.ir), SimpleNamespace(options=options, environment=environment))
  store = next(s for s in ir.body.statements if isinstance(s, I.Store))
  product = store.value
  assert tuple(operand.data.storage for operand in product.args) == ("b", "a")
  assert (product.data.block_m, product.data.block_n, product.data.block_k) == (3, 2, 4)
  assert product.data.packing == expected


def _sme_mirrored_dot(side):
  packed = T.Tensor((64 * 32,), dtype=T.float32)
  if side == "A":
    @T.template
    def kernel(p: packed, b: T.Tensor((64, 33), (1, 64), dtype=T.float32),
               c: T.Tensor((16, 33), (1, 16), dtype=T.float32, access="output")):
      assert T.view_disjoint(b, c)
      a = T.packed_view(p, (16, 64), side="A", format="sme")
      T.store(c, T.dot(a, b, implementation="sme"))
  else:
    @T.template
    def kernel(a: T.Tensor((33, 64), dtype=T.float32), p: packed,
               c: T.Tensor((33, 16), dtype=T.float32, access="output")):
      assert T.view_disjoint(a, c)
      b = T.packed_view(p, (64, 16), side="B", format="sme")
      T.store(c, T.dot(a, b, implementation="sme"))
  return kernel


@pytest.mark.parametrize("side", ["A", "B"])
def test_sme_mirrored_narrow_products_share_register_recipe(side):
  artifact = CPUBackend().lower(
    _sme_mirrored_dot(side).ir, (), target="SME", options={"_vector_state": VectorState(64, 64)}
  )
  assert "SME narrow FP32 dot transposes A within its compute owner" in artifact.kernel.diagnostics


@pytest.mark.skipif(platform.machine() != "aarch64", reason="requires native SME with 64-byte streaming vectors")
@pytest.mark.parametrize("side", ["A", "B"])
def test_sme_mirrored_narrow_physical_product(compiler, side):
  compiled = T.compile(_sme_mirrored_dot(side), compiler=compiler)
  resident = (np.arange(16 * 64, dtype=np.float32).reshape(16, 64) % 11 - 5) / 8
  raw = (np.arange(33 * 64, dtype=np.float32).reshape(33, 64) % 7 - 3) / 8
  physical = np.full((64, 32), np.nan, dtype=np.float32)
  physical[:, :16] = resident.T
  if side == "A":
    output = np.empty((16, 33), dtype=np.float32, order="F")
    compiled(physical.flatten(), raw.T, output)
    np.testing.assert_array_equal(output, resident @ raw.T)
  else:
    output = np.empty((33, 16), dtype=np.float32)
    compiled(raw, physical.flatten(), output)
    np.testing.assert_array_equal(output, raw @ resident.T)
