# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Assertions on executable transpose recipes, independent of C++ names."""

import vecops.language as T
from vecops._arm_vector_state import VectorState
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.affine import affine, canonical_integer, expand_definitions
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.capabilities import CPP_TYPES
from vecops.language._compiler.ir.traversal import nodes


def transpose_plan(artifact):
  return next(iter(artifact.backend_ir.transposes.values()))


def static_schedule(artifact, operation):
  program = transpose_plan(artifact).sme_program
  for statement in nodes(program):
    if isinstance(statement, I.If):
      calls = [s for s in statement.body.statements if isinstance(s, I.ArchitectureCall)]
      if any(call.operation == operation for call in calls):
        return statement
  raise AssertionError(f"missing static {operation} schedule")


def normalized_calls(artifact, operation):
  """Compare SSA expressions, not the numbering of emitted metadata names."""
  program = transpose_plan(artifact).sme_program
  definitions = {s.target: s.value for s in nodes(program) if isinstance(s, I.Assign) and s.declare}

  def scalar(value):
    def key(value):
      return value.type, value.op, tuple(map(key, value.args)), repr(value.data)

    return key(canonical_integer(expand_definitions(value, definitions)))

  return [
    (s.tile, scalar(s.slice_index), scalar(s.view.offset), tuple(map(scalar, s.view.shape)))
    for s in nodes(program)
    if isinstance(s, I.ArchitectureCall) and s.operation == operation
  ]


def assert_static_pairs(artifact, operation, width, pitch):
  branch = static_schedule(artifact, operation)
  calls = [s for s in branch.body.statements if isinstance(s, I.ArchitectureCall)]
  first, second = ("sme.load", "sme.write_hor") if operation == "sme.load" else ("sme.read_ver", "sme.store")
  assert [s.operation for s in calls] == [op for _ in range(width // 2) for op in (first, first, second, second)]
  sliced = [s for s in calls if s.slice_index is not None]
  assert [I.constant(s.slice_index) for s in sliced] == list(range(width))
  assert not any(isinstance(s, I.For) for s in nodes(branch.body))
  program = transpose_plan(artifact).sme_program
  definitions = {s.target: s.value for s in nodes(program) if isinstance(s, I.Assign) and s.declare}
  induction = {s.target for s in nodes(program) if isinstance(s, I.For)}
  offsets = [s.view.offset for s in calls if s.view is not None]
  constants = [I.constant(affine(expand_definitions(offset, definitions), induction, {})[1]) for offset in offsets]
  assert constants == [index * pitch for index in range(width)]
  assert any(isinstance(s, I.For) for s in nodes(branch.otherwise)), "cold fringes retain bounded loops"
  return branch


def sme_transpose_template(source="float32", output="float32", compute="float32", *, batch=False, scope=False):
  m, n, b = (T.dynamic(lower=0) for _ in range(3))
  rank = 3 if batch else 2
  source_shape = (b, m, n) if batch else (m, n)
  output_shape = (b, n, m) if batch else (n, m)
  source_strides = tuple(T.dynamic() for _ in range(rank))
  output_strides = tuple(T.dynamic() for _ in range(rank))

  @T.template
  def kernel(
    A: T.Tensor(source_shape, source_strides, source),
    C: T.Tensor(output_shape, output_strides, output, access="output"),
  ):
    if scope:
      with T.sme.region():
        T.store(C, T.load(T.transpose(A), dtype=compute), implementation="sme")
    elif batch:
      T.store(C, T.load(T.transpose(A, axes=(0, 2, 1)), dtype=compute))
    else:
      T.store(C, T.load(T.transpose(A), dtype=compute))

  return kernel


def transpose_cross_wrapper(source, source_dtype, output_dtype):
  return (
    "#include <vecops/Kernel.h>\n"
    "namespace vecops::spec { inline constexpr auto Parallelism=vecops::meta::cint<1>; }\n"
    + source
    + '\nextern "C" void transpose_ssa(void* ap,void* cp,vecops::nint_t m,vecops::nint_t n,'
    "vecops::nint_t as0,vecops::nint_t as1,vecops::nint_t cs0,vecops::nint_t cs1) {\n"
    + f"auto A=vecops::tensor::make_tensor(static_cast<{CPP_TYPES[T.DType(source_dtype)]}*>(ap),"
    "vecops::tensor::make_shape(vecops::meta::Any{m},vecops::meta::Any{n}),"
    "vecops::tensor::make_strides(vecops::meta::Any{as0},vecops::meta::Any{as1}));\n"
    + f"auto C=vecops::tensor::make_tensor(static_cast<{CPP_TYPES[T.DType(output_dtype)]}*>(cp),"
    "vecops::tensor::make_shape(vecops::meta::Any{n},vecops::meta::Any{m}),"
    "vecops::tensor::make_strides(vecops::meta::Any{cs0},vecops::meta::Any{cs1}));\n"
    "__kernel__(A,C);\n}\n"
  )


VLA_CONVERSIONS = tuple(
  (source, output, "float64" if "float64" in (source, output) else "float32")
  for source in ("int8", "float16", "float32", "float64")
  for output in ("int8", "float16", "float32", "float64")
  if source != output
)


def vla_transpose_template(
  source="float16",
  output="float32",
  compute="float32",
  *,
  shape=(16, 16),
  implementation="auto",
  arbitrary_strides=False,
  expression="load",
):
  m, n = shape
  source_strides = tuple(T.dynamic() for _ in range(2)) if arbitrary_strides else (n, 1)
  output_strides = tuple(T.dynamic() for _ in range(2)) if arbitrary_strides else (m, 1)

  @T.template
  def kernel(
    A: T.Tensor((m, n), source_strides, source),
    C: T.Tensor((n, m), output_strides, output, access="output"),
  ):
    if expression == "load":
      T.library.transpose_copy(A, C, compute_dtype=compute, implementation=implementation)
    else:
      value = T.load(T.transpose(A), dtype=compute)
      if expression == "affine":
        value = value * 0.5 + 1
      elif expression == "cast":
        value = T.cast(value, dtype=T.float16)
      T.store(C, value, implementation=implementation)

  return kernel


def lower_vla_transpose(template, *, vl=64, svl=64, target="SME", cost=None):
  options = {"_vector_state": VectorState(vl, svl)}
  if cost is not None:
    options["cpu_cost_target"] = cost
  return CPUBackend().lower(template.ir, (), target=target, options=options)


def transpose_output_store(artifact):
  return next(
    node
    for node in nodes(artifact.kernel.body)
    if isinstance(node, I.Store) and node.destination.storage == "C" and len(node.destination.shape) == 2
  )


HALF_FULL_INPUT_OPTION = "cpu_transpose_sme_const_half_full_input"


HALF_OUTPUT_OPTION = "cpu_transpose_sme_const_half_output"


def half_full_input_template(
  *, source_pitch=131, output_pitch=64, capture=False, batch=False, shape=None, types=None, transformed=False
):
  m, n = (T.dynamic(lower=0), T.dynamic(lower=0)) if shape is None else shape
  source_pitch = T.dynamic() if source_pitch is None else source_pitch
  output_pitch = T.dynamic() if output_pitch is None else output_pitch
  memory, destination, compute = ("float32", "float16", "float32") if types is None else types
  if batch:
    a_shape, c_shape = (4, m, n), (4, n, m)
    a_strides, c_strides = (T.dynamic(), source_pitch, 1), (T.dynamic(), output_pitch, 1)
  else:
    a_shape, c_shape = (m, n), (n, m)
    a_strides, c_strides = (source_pitch, 1), (output_pitch, 1)

  @T.template
  def kernel(
    A: T.Tensor(a_shape, a_strides, memory, access="inout" if capture else "input"),
    C: T.Tensor(c_shape, c_strides, destination, access="output"),
  ):
    if batch:
      for item in T.grid(4, schedule="static"):
        T.store(C[item], T.load(T.transpose(A[item]), dtype=compute), implementation="sme")
    else:
      value = T.load(T.transpose(A), dtype=compute)
      if capture:
        T.store(A, 42)
      if transformed:
        T.store(C, value + 1)
      else:
        T.store(C, value, implementation="sme")

  return kernel
