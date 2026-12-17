# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Conservative static-metadata lowering of floating point ATen operations.

The caller owns output storage; exact same-index aliases are supported. No ATen dispatcher or allocator is
entered by these grids. Each operation preserves its original dtype boundary;
this is scheduling composition, not algebraic expression fusion.
"""
from functools import lru_cache

from ._torch_effects import constant_initializer, effects, schema_key


_BINARY = {
    ('aten::' + name + suffix, overload): opcode
    for name, opcode in (('add', 1), ('sub', 2), ('mul', 3), ('div', 4), ('true_divide', 4))
    for suffix, overloads in (('', ('Tensor', 'Scalar', 'out', 'Scalar_out')),
                              ('_', ('Tensor', 'Scalar')))
    for overload in overloads
}
_UNARY = {
    ('aten::' + name, overload): opcode
    for name, overload, opcode in (
        ('relu', '', 5), ('relu_', '', 5), ('relu', 'out', 5),
        ('neg', '', 6), ('neg_', '', 6), ('neg', 'out', 6),
        ('pow', 'Tensor_Scalar', 21), ('pow_', 'Scalar', 21), ('pow', 'Tensor_Scalar_out', 21),
        ('sqrt', '', 22), ('sqrt_', '', 22), ('sqrt', 'out', 22),
    )
}
_COPY = {('aten::' + name, overload) for name, overload in (
    ('_to_copy', ''), ('clone', ''), ('contiguous', ''),
    ('_to_copy', 'out'), ('clone', 'out'),
    ('to', 'dtype'), ('to', 'device'), ('to', 'dtype_layout'),
)}
_COPY_FROM = {('aten::copy_', ''), ('aten::copy_', 'Tensor'), ('aten::copy', ''), ('aten::copy', 'out')}
_FILL_SCALAR = {('aten::fill_', 'Scalar'), ('aten::fill', 'Scalar'), ('aten::fill', 'Scalar_out')}
_FILL_TENSOR = {('aten::fill_', 'Tensor'), ('aten::fill', 'Tensor'), ('aten::fill', 'Tensor_out')}


def contiguous_layout(shape, strides):
  expected = 1
  for size, stride in reversed(tuple(zip(shape, strides))):
    if size != 1 and stride != expected:
      return False
    expected *= size
  return True


def nonoverlapping_layout(shape, strides):
  if any(size == 0 for size in shape):
    return True
  span = 1
  for size, stride in sorted(((n, s) for n, s in zip(shape, strides) if n > 1), key=lambda x: x[1]):
    if stride < span:
      return False
    span += (size - 1) * stride
  return True


def kernel(operation, a_shape, a_strides, a_dtype, b_shape, b_strides, b_dtype,
           output_shape, output_strides, output_dtype, parallelism, vector_token):
  # Graph guards still check exact tensor metadata. Artifacts need only rank,
  # dtype, broadcasting and layout contracts; runtime sizes/outer strides do
  # not change the mathematical operation or its rounding boundaries.
  def contract(shape, strides, dtype):
    return (tuple(1 if dtype == 'bool' and axis == len(shape)-1 else None
                  for axis in range(len(shape))),
            tuple(stride if axis == len(strides)-1 else None
                  for axis, stride in enumerate(strides)))
  factory = _factory(operation, *contract(a_shape, a_strides, a_dtype), a_dtype,
                 *contract(b_shape, b_strides, b_dtype), b_dtype,
                 *contract(output_shape, output_strides, output_dtype), output_dtype,
                 contiguous_layout(output_shape, output_strides), parallelism, vector_token)
  compiled = factory()
  compiled.explicit_torch_function()
  return compiled


@lru_cache(None)
def _factory(operation, a_shape, a_strides, a_dtype, b_shape, b_strides, b_dtype,
            output_shape, output_strides, output_dtype, output_contiguous, parallelism, vector_token):
  import vecops.language as T

  @T.jit(out_idx=[2])
  def factory():
    Operation = T.Const(operation)
    OutputContiguous = T.Const(int(output_contiguous))
    def dimensions(values):
      return tuple(T.dynamic(lower=0) if x is None else x for x in values)

    @T.template(source='_Pointwise.cpp', recipe_id='graph-pointwise-v5-runtime-extents')
    def entry(a: T.Tensor(dimensions(a_shape), dimensions(a_strides), a_dtype),
              b: T.Tensor(dimensions(b_shape), dimensions(b_strides), b_dtype),
              output: T.Tensor(dimensions(output_shape), dimensions(output_strides), output_dtype),
              alpha: T.float64):
      Operation, OutputContiguous
    return entry

  return factory


def select(schema, arguments, result, metadata):
  """Return (opcode, lhs-ref, rhs-ref, alpha) or None for unsupported semantics."""
  key = schema_key(schema)
  floating = {'torch.float32', 'torch.bfloat16', 'torch.float16'}
  def broadcast_bool(ref):
    if not hasattr(ref, 'id'):
      return False
    m = metadata(ref)
    return m.dtype == 'torch.bool' and (not m.shape or m.shape[-1] == 1)
  if not hasattr(result, 'id') or metadata(result).dtype not in floating:
    return None
  def operand(ref):
    m = metadata(ref)
    return m.dtype in floating or (
        m.dtype == 'torch.float64' and not m.shape and metadata(result).dtype == 'torch.float32')
  fill = constant_initializer(schema, arguments)
  fill_shape = result
  if key in _FILL_SCALAR:
    fill, fill_shape = arguments[1], arguments[0]
  elif key == ('aten::zero_', ''):
    fill, fill_shape = 0, arguments[0]
  if type(fill) in (int, float):
    # The scalar ABI is FP64. Avoid double rounding of large integer fills
    # whose direct int64->float32 conversion differs from int64->FP64->FP32.
    if type(fill) is int and abs(fill) > (1 << 53):
      return None
    return 20, fill_shape, fill_shape, float(fill)
  if key in _FILL_TENSOR:
    a, b = arguments[:2]
    if hasattr(b, 'id') and not metadata(b).shape and metadata(b).dtype in floating:
      return 23, a, b, 0.
    return None
  if key in _COPY_FROM:
    a = arguments[1]
    if hasattr(a, 'id') and (operand(a) or broadcast_bool(a)):
      return 0, a, a, 0.
    return None
  if key in _COPY:
    a = arguments[0]
    contract = effects(schema)
    pinned = 'pin_memory' in contract.options and arguments[contract.options.index('pin_memory')]
    if not pinned and (operand(a) or broadcast_bool(a)) and a.id != result.id:
      return 0, a, a, 0.
  if opcode := _UNARY.get(key):
    a = arguments[0]
    m = metadata(a)
    if (m.dtype in floating and (opcode != 21 or arguments[1] == 2)
        and (opcode != 22 or not m.shape)):
      return opcode, a, a, 0.
  if code := _BINARY.get(key):
    a, b = arguments[:2]
    if not hasattr(a, 'id') or not (operand(a) or
                                  (code == 3 and broadcast_bool(a))):
      return None
    alpha = 1.
    if code in (1, 2):
      alpha = arguments[2] if len(arguments) > 2 else schema.arguments[2].default_value
    if type(alpha) not in (int, float):
      return None
    if hasattr(b, 'id'):
      if not (operand(b) or (code == 3 and broadcast_bool(b))):
        return None
      return code, a, b, float(alpha)
    # Wrapped scalars are converted to the arithmetic dtype before applying
    # alpha. This single-scalar kernel cannot encode both operands.
    if type(b) in (int, float) and alpha == 1 and (type(b) is float or abs(b) <= (1 << 53)):
      return code + 10, a, a, float(b)
  return None
