# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cost-based CPU decisions; no duplicated opcode lists or hidden thresholds."""

from .... import _dtype as DT
from ... import ir as I


def source_schedule_policies(target):
  """Static schedules available to source-parsed library helpers."""
  amx_bf16 = "HAS_AMX_BF16" in target.matrix_features
  sme_fa64 = "HAS_SME_FA64" in target.matrix_features
  return {
    "attention_blocked_rescale": target.isa in {"sve", "sme"},
    "attention_materialize_dense": amx_bf16 or sme_fa64,
    "attention_assemble_sparse": amx_bf16,
    "attention_assemble_packed": sme_fa64,
    "attention_widen_reused_key_mask": sme_fa64,
  }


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
  """Keep complete FP32 accumulator tile pairs when another tile is partial."""
  a, b = product.args[:2]
  streaming_bytes = environment.vector_state.sme_bytes
  if product.data.tiled or not streaming_bytes:
    return False
  width = streaming_bytes // DT.float32.itemsize
  m, n = I.constant(a.type.shape[0]), I.constant(b.type.shape[1])
  paired = 2 * width
  if (product.type.dtype == DT.float32 and (a.op == "packed_load" or b.op == "packed_load")
      and type(m) is int and type(n) is int and m >= paired and n >= paired
      and (m % paired or n % paired)):
    return True
  return a.type.dtype == DT.float32 and (n == width or (m == width and type(n) is int and n >= paired))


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
