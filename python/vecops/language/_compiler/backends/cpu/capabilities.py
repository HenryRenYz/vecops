# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""CPU C++ type spelling and target representation capabilities."""

from .... import _dtype as DT


CPP_TYPES = {
  DT.float16: "vecops::float16_t",
  DT.bfloat16: "vecops::bfloat16_t",
  DT.float32: "float",
  DT.float64: "double",
  DT.bool_: "bool",
  **{dtype: f"std::{dtype.name}_t" for dtype in DT.DTYPE_CONSTANTS.values() if dtype.is_integer},
}
