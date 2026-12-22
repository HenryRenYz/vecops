# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shape-polymorphic packing for native matrix B panels."""

from functools import lru_cache

from . import language as T
from .packing import native_b_format, native_format, packed_b_elements, packed_b_layout


def _pack_weight_b(input_type, output_type, packed_format, panel, k_tile):
    batch, n, k = (T.dynamic(lower=0) for _ in range(3))
    length = packed_b_elements(n, k, panel, k_tile)
    source = T.Tensor((batch, n, k), (T.dynamic(lower=0), T.dynamic(lower=0), 1), input_type)
    output = T.Tensor((batch, length), (T.maximum(1, length), 1), output_type, access="output")

    def kernel(X: source, Y: output):
        # Packing takes a separate output backing for vectorized stores.
        assert T.view_disjoint(X, Y), "input and packed weights overlap"
        panel_size = T.packed_size((X.shape[2], panel), dtype=output_type, side="B", format=packed_format)
        grain_bytes = 128 * 1024
        panels_per_task = T.max(1, grain_bytes // T.max(1, panel_size * output_type.itemsize))
        columns_per_task = panel * panels_per_task
        tiles = T.ceildiv(X.shape[1], columns_per_task)
        workers = T.where(X.shape[0] * Y.shape[1] * output_type.itemsize <= grain_bytes, 1, 0)
        for b, tile in T.grid(X.shape[0], tiles, workers=workers):
            begin = tile * columns_per_task
            count = T.min(columns_per_task, X.shape[1] - begin)
            offset = tile * panels_per_task * panel_size
            extent = T.ceildiv(count, panel) * panel_size
            T.pack_into(T.transpose(X[b, begin:begin + count, :]), Y[b, offset:offset + extent],
                   side="B", format=packed_format, dtype=output_type)

    return T.template(kernel)


@lru_cache(maxsize=32)
def _pack_factory(compiler):
    return T.jit(_pack_weight_b, out_idx=[1], compiler=compiler)


def pack_weight_b(input_type, output_type, packed_format, panel, k_tile):
    from ._installation import preparation_compiler
    from ._installed_kernels import bound_installed_kernel

    input_type, output_type = T.DType(input_type), T.DType(output_type)
    args = (input_type, output_type, packed_format, panel, k_tile)
    if installed := bound_installed_kernel(_pack_key(*args)):
        return installed
    return _pack_factory(preparation_compiler())(*args)


def _pack_key(input_type, output_type, packing, panel, k_tile):
    return f'pack_b:{input_type}:{output_type}:{packing}:{panel}:{k_tile}'


def _default_packs():
    from . import TensorAccess, TensorMeta

    packing = native_format(required=False)
    if packing is None:
        return

    pairs = [(T.bfloat16, T.bfloat16), (T.float32, T.bfloat16)]
    if packing == "sme":
        pairs.append((T.float32, T.float32))
    for input_type, output_type in pairs:
        format = native_b_format(output_type, packing=packing)
        length = packed_b_layout(1, 1, format).elements
        args = (input_type, output_type, packing, format.panel, format.k_tile)
        yield _pack_key(*args), args, (
            TensorMeta((1, 1, 1), dtype=input_type),
            TensorMeta((1, length), dtype=output_type, access=TensorAccess.output),
        )


def collect_default_weight_packs():
    """Request native BF16 and FP32 weight packs under the current ISA policy."""
    from ._installed_kernels import installed_kernel
    from ._installation import preparation_compiler

    for key, args, metadata in _default_packs():
        if installed_kernel(key) is not None:
            continue
        compiled = _pack_factory(preparation_compiler())(*args)
        compiled.operator(
            *metadata,
            **compiled._core.specialization_values,
        )


def record_weight_packs(root, worker_counts):
    from . import _C
    from ._installation import preparation_compiler
    from ._installed_kernels import record_kernel

    records = {}
    for key, args, metadata in _default_packs():
        compiled = _pack_factory(preparation_compiler())(*args)
        call = _C.KernelCall([item._native() for item in metadata], compiled._core.specialization_values)
        records[key] = record_kernel(root, compiled, call, worker_counts)
    return records
