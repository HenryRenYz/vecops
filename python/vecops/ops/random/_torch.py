# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Torch validation, storage and dispatch for the random stream API."""

from __future__ import annotations

from ...language import DType, bfloat16, float16, float32, float64, invoke_torch, uint8, uint16, uint32, uint64
from ._key import Key
from ._stream import Distribution, SliceKey, key_words, shape_tuple


def _shape(size, key, out):
  if len(size) == 1 and isinstance(size[0], (tuple, list)):
    size = size[0]
    explicit = True
  else:
    explicit = bool(size)
  expected = key.shape if isinstance(key, SliceKey) else None
  if not explicit:
    if expected is not None:
      return expected
    if out is not None:
      return tuple(out.shape)
  shape = shape_tuple(size)
  if expected is not None and shape != expected:
    raise ValueError("size does not match the bound key's shape")
  return shape


def _check_out(torch, out):
  if out.layout != torch.strided or out.requires_grad or out.is_neg() or out.is_conj():
    raise ValueError("out must be a strided tensor without grad, negative or conjugate views")
  if out.numel() == 0 or out.is_contiguous():
    return
  # Validate the writable layout without treating every padded view as overlapping.
  span = 1
  for stride, extent in sorted(zip(out.stride(), out.shape)):
    if extent > 1:
      if stride < span:
        raise ValueError("out strides must establish a non-overlapping layout")
      span += (extent - 1) * stride


def _sample(kind, size, key, dtype, device, out, *, graph_input=False):
  import torch

  if not isinstance(key, (Key, SliceKey)):
    raise TypeError("key must be a vecops random Key or SliceKey")
  if out is not None and not isinstance(out, torch.Tensor):
    raise TypeError("out must be a torch.Tensor")
  shape = _shape(size, key, out)
  if dtype is None:
    dtype = out.dtype if out is not None else (torch.uint64 if kind == Distribution.BITS else torch.get_default_dtype())
  device = (out.device if out is not None else torch.get_default_device()) if device is None else torch.device(device)
  if device.type != "cpu":
    raise ValueError("vecops random currently supports CPU tensors")
  supported = (
    (uint8, uint16, uint32, uint64) if kind == Distribution.BITS
    else (float16, bfloat16, float32, float64)
  )
  try:
    element_type = DType(dtype) if isinstance(dtype, torch.dtype) else None
  except TypeError:
    element_type = None
  if element_type not in supported:
    raise TypeError(f"unsupported dtype {dtype} for {kind.name.lower()} sampling")
  if out is not None:
    if tuple(out.shape) != shape or out.dtype != dtype or out.device.type != device.type:
      raise ValueError("out must match the requested shape, dtype and device")
    _check_out(torch, out)
  else:
    out = torch.empty(shape, dtype=dtype, device=device)
  descriptor = key.descriptor if isinstance(key, SliceKey) else None
  if graph_input and (not out.is_contiguous() or (descriptor is not None and not descriptor.contiguous)):
    raise ValueError("random graph inputs require a contiguous logical interval and output")
  if out.numel() == 0:
    return out

  from ._kernels import compiled

  # The stream is written in canonical logical order. Padded and transposed
  # outputs use a contiguous staging tensor and one ordered copy.
  dense = out if out.is_contiguous() else torch.empty(shape, dtype=dtype, device=device)
  if descriptor is None or descriptor.contiguous:
    words = key_words(key)
    if graph_input:
      from torch._subclasses.fake_tensor import is_fake
      from vecops import is_precompiling

      if is_fake(dense):
        if is_precompiling():
          # Register the bridge in the same build frontier. Collect the
          # scratch-free producer without requesting a managed graph lease.
          kernel = compiled(kind, element_type, "flat")
          kernel.explicit_torch_function()
          kernel.operator(dense.view(-1), *words)
        return out
    invoke_torch(compiled, (kind, element_type, "flat"), (dense.view(-1), *words))
  else:
    if descriptor.width < 16 and descriptor.axes:
      layout = "tiled_rows"
    else:
      layout = "rows" if descriptor.step == 1 else "stepped"
    projection = torch.tensor(descriptor.axes, dtype=torch.int64, device=device).reshape(-1, 2)
    arguments = (dense.view(-1, descriptor.width), projection, descriptor.origin, descriptor.step,
                 *descriptor.key._signed_words())
    invoke_torch(compiled, (kind, element_type, layout), arguments)
  if dense is not out:
    out.copy_(dense)
  return out


def rand(*size, key: Key | SliceKey, dtype=None, device=None, out=None, graph_input=False):
  """Draw uniform values in [0, 1) into a CPU torch.Tensor.

  Set ``graph_input`` when an eager producer supplies a tensor to a separate
  prepared graph. Metadata preparation observes its shape and compiles the
  producer without including it in that graph's workspace plan. This requires
  a contiguous logical interval and contiguous output storage.
  """
  return _sample(Distribution.UNIFORM, size, key, dtype, device, out, graph_input=graph_input)


def randn(*size, key: Key | SliceKey, dtype=None, device=None, out=None, graph_input=False):
  """Draw standard normals into a CPU torch.Tensor with the options of :func:`rand`."""
  return _sample(Distribution.NORMAL, size, key, dtype, device, out, graph_input=graph_input)


def randn_from_key_words(words, *, out):
  """Fill a contiguous CPU tensor from a runtime int64 stream descriptor.

  ``words`` is a CPU int64 tensor of shape ``(3,)`` created from ``key_words``.
  The flat logical interval for ``out`` must fit in int64. Values are read by
  the native operator, so one prepared graph can replay different streams.
  The caller owns the non-aliasing output storage.
  """
  import torch

  if not isinstance(words, torch.Tensor) or not isinstance(out, torch.Tensor):
    raise TypeError("random key words and out must be Torch tensors")
  if (words.device.type != "cpu" or words.dtype != torch.int64 or words.shape != (3,)
      or words.layout != torch.strided or not words.is_contiguous()
      or words.is_neg() or words.is_conj()):
    raise ValueError("random key words require a contiguous CPU int64 tensor of shape (3,)")
  if (out.device.type != "cpu" or not out.is_contiguous()
      or out.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
    raise ValueError("random key words require a contiguous CPU floating output")
  _check_out(torch, out)
  if out.numel():
    from ._kernels import compiled

    invoke_torch(compiled, (Distribution.NORMAL, DType(out.dtype), "flat_key"), (out.view(-1), words))
  return out


def random_bits(*size, key: Key | SliceKey, dtype=None, device=None, out=None):
  """Draw raw unsigned bits, using the low bits for widths below uint64."""
  return _sample(Distribution.BITS, size, key, dtype, device, out)


def _like(kind, input, key, dtype, device, memory_format):
  import torch

  out = torch.empty_like(
    input, dtype=dtype, device=device,
    memory_format=torch.preserve_format if memory_format is None else memory_format,
  )
  return _sample(kind, (tuple(input.shape),), key, out.dtype, out.device, out)


def rand_like(input, *, key: Key | SliceKey, dtype=None, device=None, memory_format=None):
  """Draw uniform values with the input tensor's default dtype, device and layout."""
  return _like(Distribution.UNIFORM, input, key, dtype, device, memory_format)


def randn_like(input, *, key: Key | SliceKey, dtype=None, device=None, memory_format=None):
  """Draw standard normals with the input tensor's default dtype, device and layout."""
  return _like(Distribution.NORMAL, input, key, dtype, device, memory_format)
