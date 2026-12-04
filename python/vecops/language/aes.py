# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""AES transformations of independent 16-byte logical blocks."""

from .dsl import Intrinsic

dec_last = Intrinsic("aes.dec_last")
dec_round = Intrinsic("aes.dec_round")
enc_last = Intrinsic("aes.enc_last")
enc_round = Intrinsic("aes.enc_round")
expand_key = Intrinsic("aes.expand_key")
inv_mix_columns = Intrinsic("aes.inv_mix_columns")
mix_columns = Intrinsic("aes.mix_columns")

__all__ = ["dec_last", "dec_round", "enc_last", "enc_round", "expand_key", "inv_mix_columns", "mix_columns"]
