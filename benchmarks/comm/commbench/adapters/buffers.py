# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Tensor staging for adapters. Semantic reference values live in reference.py."""

from dataclasses import dataclass
from math import prod

from ..reference import expected_values, input_shards, output_shards, pattern_offset_term
from . import ROUND_TRIP_OUTPUTS


TORCH_DTYPES = dict(u8="uint8", i32="int32", i64="int64", fp32="float32", fp16="float16", bf16="bfloat16")
_CHECK_ELEMENTS = 256 * 1024


@dataclass
class TensorBundle:
    parts: tuple
    joined: object = None
    guards: tuple = ()

    def describe(self):
        def describe_tensor(tensor):
            return dict(shape=list(tensor.shape), strides=list(tensor.stride()),
                        offset=tensor.storage_offset(), contiguous=tensor.is_contiguous())

        return dict(joined=describe_tensor(self.joined) if self.joined is not None else None,
                    parts=[describe_tensor(tensor) for tensor in self.parts])


def external_endpoint_bundles(slots, *, pipeline_output=None):
    """Expose the actual endpoint views without revealing adapter scratch."""
    for slot, buffers in enumerate(slots):
        yield slot, "input", buffers.source
        if pipeline_output is None:
            yield slot, "output", buffers.target
        else:
            yield slot, "intermediate_output", buffers.target
            yield slot, "output", pipeline_output


def _joined(allocate, shapes, dtype, axis, continuity, view):
    if len(shapes) == 1:
        whole, guards = _individual(allocate, shapes[0], dtype, continuity, view)
        return TensorBundle((whole,), whole, guards)
    if len({len(shape) for shape in shapes}) == 1 and all(
        shape[:axis] + shape[axis + 1:] == shapes[0][:axis] + shapes[0][axis + 1:]
        for shape in shapes
    ):
        lengths = [shape[axis] for shape in shapes]
        shape = list(shapes[0])
        shape[axis] = sum(lengths)
        whole, guards = _individual(allocate, tuple(shape), dtype, continuity, view)
        return TensorBundle(tuple(whole.split(lengths, dim=axis)), whole, guards)
    raise ValueError("logical shards cannot be concatenated along the selected axis")


def _individual(allocate, shape, dtype, continuity, view):
    if view == "transposed":
        if len(shape) < 2:
            raise ValueError("transposed shards require at least two axes")
        backing = allocate((*shape[:-2], shape[-1], shape[-2]), dtype=dtype)
        tensor, guards = backing.transpose(-1, -2), ()
    else:
        physical_shape = (*shape[:-1], shape[-1] * 2) if continuity == "strided" and shape else shape
        if view == "offset":
            backing = allocate(prod(physical_shape) + 2, dtype=dtype)
            tensor = backing[1:-1].view(physical_shape)
            guards = (backing[:1], backing[-1:])
        else:
            tensor, guards = allocate(physical_shape, dtype=dtype), ()
        if continuity == "strided" and shape:
            guards += (tensor[..., 1::2],)
            tensor = tensor[..., ::2]
    if tensor.numel() > 1 and tensor.is_contiguous() != (continuity == "contiguous"):
        raise ValueError(f"requested {continuity} tensor view is ineffective for shape {shape}")
    return tensor, guards


def _bundle(allocate, specs, dtype, layout, continuity, view, *, join_axis=0, join=True):
    if not specs:
        return TensorBundle(())
    if join and layout != "list":
        return _joined(allocate, [spec.shape for spec in specs], dtype, join_axis, continuity, view)
    pairs = [_individual(allocate, spec.shape, dtype, continuity, view) for spec in specs]
    parts = tuple(part for part, _ in pairs)
    return TensorBundle(parts, parts[0] if len(parts) == 1 and layout != "list" else None,
                        tuple(guard for _, guards in pairs for guard in guards))


def _blocks(view, offset=0, *, flatten=True):
    """Bound reference scratch independently of the operand size or strides."""
    if flatten and view.is_contiguous():
        flat = view.view(-1)
        for start in range(0, flat.numel(), _CHECK_ELEMENTS):
            yield flat[start:start + _CHECK_ELEMENTS], offset + start
    elif view.numel() <= _CHECK_ELEMENTS:
        yield view, offset
    else:
        row_elements = prod(view.shape[1:])
        rows_per_block = _CHECK_ELEMENTS // row_elements
        if rows_per_block:
            for start in range(0, view.shape[0], rows_per_block):
                yield view[start:start + rows_per_block], offset + start * row_elements
        else:
            for index in range(view.shape[0]):
                yield from _blocks(view[index], offset + index * row_elements, flatten=False)


class Buffers:
    def __init__(self, case, rank, *, input_allocate=None, output_allocate=None):
        import torch

        self.case, self.torch = case, torch
        self.input_specs = tuple(input_shards(case, rank))
        self.output_specs = tuple(output_shards(case, rank))
        dtype = getattr(torch, TORCH_DTYPES[case.dtype])
        self.source = _bundle(input_allocate or torch.empty, self.input_specs, dtype, case.input_layout,
                              case.input_contiguity, case.input_view,
                              join=case.operation != "p2p")
        if case.ownership == "inplace" and self.input_specs and self.output_specs:
            if len(self.input_specs) != 1 or len(self.output_specs) != 1:
                raise ValueError(f"unsupported in-place operand mapping for rank {rank}")
            self.target = self.source
        else:
            self.target = _bundle(
                output_allocate or torch.empty, self.output_specs, dtype, case.output_layout,
                case.output_contiguity, case.output_view,
                join_axis=case.axis if case.operation == "all_gather" else 0,
                join=case.operation != "p2p",
            )
        self._guards = self.source.guards
        if self.target is not self.source:
            self._guards += self.target.guards

    def describe(self):
        return dict(input=self.source.describe(), output=self.target.describe(),
                    in_place=self.source is self.target)

    def auxiliary(self, side, allocate, *, packed=False):
        case = self.case
        if side == "input":
            specs, axis = self.input_specs, 0
        else:
            specs = self.output_specs
            axis = case.axis if case.operation == "all_gather" else 0
        dtype = getattr(self.torch, TORCH_DTYPES[case.dtype])
        bundle = _bundle(allocate or self.torch.empty, specs, dtype, "joined",
                         "contiguous" if packed else getattr(case, side + "_contiguity"),
                         "default" if packed else getattr(case, side + "_view"), join_axis=axis)
        self._guards += bundle.guards
        return bundle

    def _value_blocks(self, checks, generation):
        groups = {}
        for specs, parts, delta, role in checks:
            for index, (spec, part) in enumerate(zip(specs, parts, strict=True)):
                shape = tuple(part.shape)
                if shape != spec.shape:
                    raise ValueError(f"{role} shard {index} has incorrect shape {shape}")
                # Matching block geometry gives the same logical offsets even
                # when noncontiguous views have different physical strides.
                groups.setdefault((shape, part.is_contiguous()), []).append((index, spec, part, delta, role))

        for group in groups.values():
            streams = (_blocks(part) for _, _, part, _, _ in group)
            for slices in zip(*streams, strict=True):
                first, start = slices[0]
                indices = self.torch.arange(start, start + first.numel(), dtype=self.torch.int64)
                offset_term = pattern_offset_term(indices)
                for (index, spec, _, delta, role), (block, _) in zip(group, slices, strict=True):
                    values = expected_values(self.case, spec, indices, generation, offset_term=offset_term)
                    if delta:
                        values = values + delta
                    yield block, values.reshape(block.shape), start, role, index

    def reset(self, generation, *, producer_delta=0):
        for guard in self._guards:
            guard.fill_(113)
        # Initialize output first since an output can alias the input.
        for part in self.target.parts:
            part.zero_()
        checks = ((self.input_specs, self.source.parts, -producer_delta, "input"),)
        for block, values, _, _, _ in self._value_blocks(checks, generation):
            block.copy_(values)

    def _communication_checks(self, producer_delta):
        checks = [(self.output_specs, self.target.parts, 0, "output")]
        if self.case.ownership != "inplace":
            checks.append((self.input_specs, self.source.parts, -producer_delta, "input"))
        return checks

    def validate(self, generation, *, consumed=None, result_delta=0, producer_delta=0):
        checks = self._communication_checks(producer_delta)
        if consumed is not None:
            checks.append((self.output_specs, consumed, result_delta, "consumer output"))
        self._validate_checks(generation, checks)

    def validate_round_trip(self, generation, produced):
        checks = self._communication_checks(0)
        checks.append((self.input_specs, produced, 0, "round-trip output"))
        self._validate_checks(generation, checks)
        return ROUND_TRIP_OUTPUTS

    def _validate_checks(self, generation, checks):
        for block, values, start, role, index in self._value_blocks(checks, generation):
            if not self.torch.equal(block, values.to(block.dtype)):
                raise ValueError(f"{role} shard {index} at offset {start} is incorrect")
        for guard in self._guards:
            for block, _ in _blocks(guard):
                if not (block == 113).all().item():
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
