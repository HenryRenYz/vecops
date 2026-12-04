# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cost-based CPU decisions; no duplicated opcode lists or hidden thresholds."""

from .... import _dtype as DT
from ... import ir as I


def prefer_amx_stream_b(product, environment):
  """Select the load hint for a resident, reused native weight panel."""
  minimum = environment.costs.policy("amx_stream_b_min_bytes", 0)
  a, b = product.args[:2]
  if (not minimum or product.data.tiled or a.type.dtype != DT.bfloat16
      or b.op != "packed_load" or b.data.format not in {"amx", "auto"}):
    return False
  k, n = map(I.constant, b.type.shape)
  if type(k) is not int or type(n) is not int or k <= 0 or n < 32:
    return False
  width = 16
  reduction = 64 // b.type.dtype.itemsize
  packed_bytes = ((n + width - 1) // width * width
                  * ((k + reduction - 1) // reduction * reduction)
                  * b.type.dtype.itemsize)
  return packed_bytes >= minimum


def prefer_sme_paired_fringe(product, environment):
  """Retain paired FP32 tiles on a shape with a single complete short axis."""
  a, b = product.args[:2]
  if product.data.tiled or a.type.dtype != DT.float32 or not environment.vector_state.sme_bytes:
    return False
  width = environment.vector_state.sme_bytes // DT.float32.itemsize
  m, n = I.constant(a.type.shape[0]), I.constant(b.type.shape[1])
  return n == width or m == width and type(n) is int and n >= 2 * width


def sme_narrow_fp32(product, destination, streaming_bytes, current, disjoint, *, packed_side):
  """Test either orientation of the register-staged one-word FP32 leaf."""
  if (
    len(product.args) != 2 or product.data.tiled or product.data.implementation not in {"auto", "sme"}
    or not streaming_bytes or product.type.dtype != destination.dtype or product.type.dtype != DT.float32
  ):
    return False
  a, b = product.args
  raw, packed = (a, b) if packed_side == "B" else (b, a)
  output_axis = 1 if packed_side == "B" else 0
  k_axis = 1 if packed_side == "B" else 0
  width = streaming_bytes // DT.float32.itemsize
  reduction = I.constant(raw.type.shape[k_axis])
  return (
    width > 0 and type(reduction) is int and width <= reduction <= 8 * width
    and raw.type.dtype == packed.type.dtype == DT.float32
    and raw.op == "load" and not raw.args and raw.data.dtype == DT.float32 and raw.data.region is not None
    and packed.op == "packed_load" and packed.data.side == packed_side
    and packed.data.format in {"sme", "auto"} and not packed.data.origins
    and I.constant(packed.type.shape[output_axis]) == width
    and I.constant(raw.data.strides[k_axis]) == I.constant(destination.strides[output_axis]) == 1
    and current(raw) and current(packed) and disjoint(raw.data, destination)
  )


def recompute_limit(cost, model, *, packed=False):
  """Extra computation must pay for saved temporary traffic and setup.

  Budgets are heuristic vector-tile traffic equivalents. The lower bound
  protects against allocation/layout overhead omitted by the coarse estimate.
  Unlike an expensive-op list, this varies continuously with total DAG work.
  """
  kind = "packed" if packed else "raw"
  budget = model.policy(kind + "_fusion_traffic_budget", 32 if packed else 256)
  floor = model.policy(kind + "_fusion_min_reloads", 2 if packed else 32)
  margin = model.policy("fusion_safety_margin", 1.0)
  return max(floor, 1 + budget * margin / max(cost, 1e-12))
