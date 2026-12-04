# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Tensor staging for adapters. Semantic reference values live in reference.py."""

from dataclasses import dataclass
from math import prod

from ..reference import expected_values, input_shards, output_shards


TORCH_DTYPES = dict(u8="uint8", i32="int32", i64="int64", fp32="float32", fp16="float16", bf16="bfloat16")
_CHECK_ELEMENTS = 256 * 1024


@dataclass
class TensorBundle:
    parts: tuple
    joined: object = None
    guards: tuple = ()


def _joined(allocate, shapes, dtype, axis):
    if len({len(shape) for shape in shapes}) == 1 and all(
        shape[:axis] + shape[axis + 1:] == shapes[0][:axis] + shapes[0][axis + 1:]
        for shape in shapes
    ):
        lengths = [shape[axis] for shape in shapes]
        shape = list(shapes[0])
        shape[axis] = sum(lengths)
        whole = allocate(shape, dtype=dtype)
        return TensorBundle(tuple(whole.split(lengths, dim=axis)), whole)
    raise ValueError("logical shards cannot be concatenated along the selected axis")


def _individual(allocate, shape, dtype, layout):
    if layout == "offset":
        backing = allocate(prod(shape) + 2, dtype=dtype)
        return backing[1:-1].view(shape), (backing[:1], backing[-1:])
    if layout == "strided":
        if not shape:
            raise ValueError("strided shards require at least one axis")
        backing = allocate((*shape[:-1], shape[-1] * 2), dtype=dtype)
        return backing[..., ::2], (backing[..., 1::2],)
    if layout == "transposed":
        if len(shape) < 2:
            raise ValueError("transposed shards require at least two axes")
        backing = allocate((*shape[:-2], shape[-1], shape[-2]), dtype=dtype)
        return backing.transpose(-1, -2), ()
    return allocate(shape, dtype=dtype), ()


def _bundle(allocate, specs, dtype, layout, *, join_axis=0, join=True):
    if not specs:
        return TensorBundle(())
    if join and layout in ("contiguous", "ragged"):
        return _joined(allocate, [spec.shape for spec in specs], dtype, join_axis)
    pairs = [_individual(allocate, spec.shape, dtype, layout) for spec in specs]
    parts = tuple(part for part, _ in pairs)
    return TensorBundle(parts, parts[0] if len(parts) == 1 and layout != "list" else None,
                        tuple(guard for _, guards in pairs for guard in guards))


def _blocks(view, offset=0):
    """Bound reference scratch independently of the operand size or strides."""
    if view.is_contiguous():
        flat = view.view(-1)
        for start in range(0, flat.numel(), _CHECK_ELEMENTS):
            yield flat[start:start + _CHECK_ELEMENTS], offset + start
    elif view.numel() <= _CHECK_ELEMENTS:
        yield view, offset
    else:
        row_elements = prod(view.shape[1:])
        for index, row in enumerate(view.unbind(0)):
            yield from _blocks(row, offset + index * row_elements)


class Buffers:
    def __init__(self, case, rank, *, input_allocate=None, output_allocate=None):
        import torch

        self.case, self.torch = case, torch
        self.input_specs = tuple(input_shards(case, rank))
        self.output_specs = tuple(output_shards(case, rank))
        dtype = getattr(torch, TORCH_DTYPES[case.dtype])
        self.source = _bundle(input_allocate or torch.empty, self.input_specs, dtype, case.input_layout,
                              join=case.operation != "p2p")
        if case.ownership == "inplace" and self.input_specs and self.output_specs:
            if len(self.input_specs) != 1 or len(self.output_specs) != 1:
                raise ValueError(f"unsupported in-place operand mapping for rank {rank}")
            self.target = self.source
        else:
            self.target = _bundle(
                output_allocate or torch.empty, self.output_specs, dtype, case.output_layout,
                join_axis=case.axis if case.operation == "all_gather" else 0,
                join=case.operation != "p2p",
            )
        self._guards = self.source.guards + self.target.guards

    def _values(self, spec, block, start, generation):
        torch = self.torch
        indices = torch.arange(start, start + block.numel(), dtype=torch.int64)
        return expected_values(self.case, spec, indices, generation).reshape(block.shape)

    def reset(self, generation, *, producer_delta=0):
        for guard in self._guards:
            guard.zero_()
        # Initialize output first since an output can alias the input.
        for part in self.target.parts:
            part.zero_()
        for spec, part in zip(self.input_specs, self.source.parts, strict=True):
            for block, start in _blocks(part):
                values = self._values(spec, block, start, generation)
                block.copy_(values - producer_delta if producer_delta else values)

    def validate(self, generation, *, produced=None, result_delta=0, verify_inputs=True,
                 producer_delta=0):
        checks = [(self.output_specs, self.target.parts if produced is None else produced,
                   result_delta, "output")]
        if verify_inputs and self.case.ownership != "inplace":
            checks.append((self.input_specs, self.source.parts, -producer_delta, "input"))
        for specs, parts, delta, role in checks:
            for index, (spec, part) in enumerate(zip(specs, parts, strict=True)):
                if tuple(part.shape) != tuple(spec.shape):
                    raise ValueError(f"{role} shard {index} has incorrect shape {tuple(part.shape)}")
                for block, start in _blocks(part):
                    values = self._values(spec, block, start, generation)
                    if delta:
                        values = values + delta
                    if not self.torch.equal(block, values.to(block.dtype)):
                        raise ValueError(f"{role} shard {index} at offset {start} is incorrect")
        for guard in self._guards:
            if self.torch.count_nonzero(guard).item():
                raise ValueError("an operand's padding or offset guard was overwritten")


class IndependentCompute:
    """Repeatable CPU or memory workload with persistent operands."""

    def __init__(self, spec, torch):
        self.spec = spec
        if spec.kind == "cpu":
            # elements means number of FP32 elements in each square matrix,
            # rounded down to the nearest dimension; receipt records the size.
            from math import isqrt
            size = isqrt(spec.elements)
            self.left = torch.ones((size, size), dtype=torch.float32)
            self.right = torch.full_like(self.left, 2.0)
            self.out = torch.empty_like(self.left)
            self.operation = torch.mm
            self.expected = 2 * size
        else:
            self.left = torch.ones(spec.elements, dtype=torch.float32)
            self.right = torch.full_like(self.left, 2.0)
            self.out = torch.empty_like(self.left)
            self.operation = torch.add
            self.expected = 3
        self.arguments = (self.left, self.right, self.out)

    def run(self, *arguments):
        left, right, out = arguments or self.arguments
        for _ in range(self.spec.repeats):
            self.operation(left, right, out=out)

    def reset(self):
        self.out.zero_()

    def validate(self):
        if not (self.out == self.expected).all().item():
            raise ValueError("independent compute result is incorrect")
