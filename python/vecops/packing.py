# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Descriptions of native packed matrix B operands."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

from . import language as T
from ._shape_trace import ShapeScalar
from ._arm_vector_state import get_vector_state
from .language._compiler.backends.cpu.cost import resolve_target


_MAX_BYTES = (1 << 63) - 1
_SME_PACKING_WIDTHS = frozenset({16, 32, 64, 128, 256})
_PACKED_B_VERSION = 1


@dataclass(frozen=True)
class PackedBFormat:
    """Native layout and target requirements shared by matrices of one dtype."""

    name: str
    dtype: T.DType
    streaming_bytes: int | None
    panel: int = field(init=False)
    k_tile: int = field(init=False)
    row_tile: int = field(init=False)
    version: int = field(init=False)

    def __post_init__(self):
        dtype = T.DType(self.dtype)
        if self.name == "amx" and dtype is T.bfloat16 and self.streaming_bytes is None:
            row_tile = panel = 16
            k_tile = 64 // dtype.itemsize
        elif (self.name == "sme" and dtype in {T.bfloat16, T.float16, T.float32}
              and self.streaming_bytes in _SME_PACKING_WIDTHS):
            row_tile = self.streaming_bytes // 4
            panel, k_tile = 2 * row_tile, 4 // dtype.itemsize
        else:
            raise ValueError(f"invalid packed B format {self.name!r}, dtype {dtype}, or SME vector length")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "row_tile", row_tile)
        object.__setattr__(self, "panel", panel)
        object.__setattr__(self, "k_tile", k_tile)
        object.__setattr__(self, "version", _PACKED_B_VERSION)


@dataclass(frozen=True)
class PackedBLayout:
    """Immutable logical [N, K] and exact physical backing for one packed matrix."""

    n: int
    k: int
    format: PackedBFormat
    elements: int = field(init=False)
    bytes: int = field(init=False)

    def __post_init__(self):
        if not isinstance(self.format, PackedBFormat):
            raise TypeError("packed matrix B requires a PackedBFormat")
        n, k = self.n, self.k
        if (any(type(x) is not int and not isinstance(x, ShapeScalar) for x in (n, k))
                or n < 0 or k < 0):
            raise ValueError("packed matrix B extents N and K must be nonnegative integers")
        padded_n, padded_k = _padded(n, self.format.panel), _padded(k, self.format.k_tile)
        elements = padded_n * padded_k
        total_bytes = elements * self.format.dtype.itemsize
        if padded_n > _MAX_BYTES or padded_k > _MAX_BYTES or total_bytes > _MAX_BYTES:
            raise OverflowError("packed matrix B exceeds signed 64-bit extent or storage")
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "bytes", total_bytes)


class PackedBWeight(NamedTuple):
    """Tensor payload paired with the logical B layout shared by its matrix groups."""

    layout: PackedBLayout
    tensor: object


def checked_packed_b(packed, n, k, groups, device, *, format):
    """Bind logical extents, leading group shape, current format and physical backing."""
    import torch

    if not isinstance(packed, PackedBWeight):
        raise TypeError("packed B requires a weight with its logical layout")
    layout, tensor = packed
    if (layout.n, layout.k) != (n, k):
        raise ValueError(f"packed projection [{layout.n},{layout.k}] does not match expected [{n},{k}]")
    if layout.format != format:
        raise ValueError("packed projection format does not match the current execution target")
    if (tensor.shape != (*groups, layout.elements) or not tensor.is_contiguous()
            or tensor.stride(-1) != 1 or tensor.dtype != getattr(torch, format.dtype.name) or tensor.device != device):
        raise ValueError("packed projection backing does not match shape, strides, dtype or device")
    return tensor


def _native_packing_target(required):
    target = resolve_target("Native")
    if target.architecture == "x86" and {"HAS_AMX_TILE", "HAS_AMX_BF16"}.issubset(target.matrix_features):
        return "amx", (None, None)
    if target.architecture == "arm" and "HAS_SME" in target.matrix_features:
        state = get_vector_state()
        if state.sme_bytes in _SME_PACKING_WIDTHS:
            return "sme", (state.sve_bytes, state.sme_bytes)
    if required:
        raise RuntimeError("no supported native matrix B packing target")
    return None, (None, None)


def native_format(*, required=True):
    """Select a usable persistent B format for the current thread, if available."""
    return _native_packing_target(required)[0]


def native_b_vector_lengths(format):
    """Check a packed format and return the SVE/SME lengths for its dispatch key."""
    if not isinstance(format, PackedBFormat):
        raise TypeError("native matrix B requires a PackedBFormat")
    selected, lengths = _native_packing_target(True)
    if format.name != selected:
        raise ValueError(f"{format.name!r} packed B requires a matching execution target")
    if format.version != _PACKED_B_VERSION or format.streaming_bytes != lengths[1]:
        raise ValueError("packed matrix B format does not match the current target or streaming VL")
    return lengths


@lru_cache(maxsize=32)
def _storage_format(packing, dtype, streaming_bytes):
    return PackedBFormat(packing, dtype, streaming_bytes)


def native_b_format(dtype, *, packing=None, required=True):
    """Resolve a packed storage dtype, panel/tile widths and current SME SVL.

    An explicit packing must name the host's executable format. Unsupported
    dtypes may use required=False when selecting an application's fallback.
    """
    if packing not in {None, "amx", "sme"}:
        raise ValueError(f"unknown packed matrix B format: {packing!r}")
    selected, lengths = _native_packing_target(required)
    if selected is None:
        return None
    if packing is not None and packing != selected:
        raise ValueError(f"{packing!r} packed B requires a matching execution target")
    dtype = T.DType(dtype)
    if selected == "amx" and dtype is T.bfloat16:
        return _storage_format(selected, dtype, None)
    if selected == "sme" and dtype in {T.bfloat16, T.float16, T.float32}:
        return _storage_format(selected, dtype, lengths[1])
    if required:
        raise ValueError(f"{selected.upper()} does not provide packed matrix B for {dtype}")
    return None


def _padded(extent, tile):
    return ((extent + tile - 1) // tile) * tile


def packed_b_layout(n, k, format):
    """Calculate exact panel capacity before allocating a packed backing.

    Format is returned by native_b_format. N and K are nonnegative
    logical extents. The allocation and byte offsets use signed 64-bit sizes.
    """
    return PackedBLayout(n, k, format)


def native_b_geometry(dtype, packing=None):
    """Return the column panel and reduction widths for a packed storage dtype."""
    format = native_b_format(dtype, packing=packing)
    return format.panel, format.k_tile


def pack_b_kernel(input_dtype, format):
    """Return the shape-polymorphic VecOps pack operator for a resolved format.

    The explicit output accepts [batch, packed_elements]. The source is
    [batch, N, K], with a contiguous innermost dimension.
    """
    from ._weight_pack import pack_weight_b

    native_b_vector_lengths(format)
    return pack_weight_b(input_dtype, format.dtype, format.name, format.panel, format.k_tile)


def packed_b_elements(n, k, panel, k_tile):
    """Elements in a complete B backing, for concrete or symbolic axes."""
    return _padded(n, panel) * _padded(k, k_tile) if type(n) is type(k) is int else (
        (T.ceildiv(n, panel) * panel) * (T.ceildiv(k, k_tile) * k_tile)
    )
