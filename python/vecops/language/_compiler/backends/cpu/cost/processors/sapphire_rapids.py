# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Conservative SPR dependency estimate; frequency is not baked into cycles."""

from ...... import _dtype as DT
from .....cost.model import CostProfile, CostRule, OperationCost
from .....operations.pointwise import FUSED_SIGNS

SAPPHIRE_RAPIDS = CostProfile(
  "sapphire-rapids",
  (
    *(
      CostRule(OperationCost(1, 4, provenance="estimated SPR FMA dependency latency"), (("operation", name),))
      for name in FUSED_SIGNS
    ),
    CostRule(
      OperationCost(1 / 32, 1, provenance="estimated AMX bf16 MAC throughput per 16-lane word"),
      (("operation", "dot"), ("implementation", "grid-word-mac"), ("input_dtype", DT.bfloat16)),
    ),
    *(
      CostRule(
        OperationCost(1 / 64, 1, provenance="estimated AMX int8 MAC throughput per 16-lane word"),
        (("operation", "dot"), ("implementation", "grid-word-mac"), ("input_dtype", dtype)),
      )
      for dtype in (DT.int8, DT.uint8)
    ),
  ),
  # Resident BF16 B panels of this size benefited from a streaming load on
  # SPR. Smaller hot panels and other processor profiles retain normal loads.
  policies=(("amx_stream_b_min_bytes", 32768),),
)
