# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Stateless random tensor generation using explicit, sliceable stream keys."""

from ._key import Key, fold_in, key, split
from ._stream import SliceKey, StreamDescriptor, key_words, slice_key
from ._torch import rand, rand_like, randn, randn_from_key_words, randn_like, random_bits

__all__ = [
  "Key", "SliceKey", "StreamDescriptor", "key", "fold_in", "split", "slice_key",
  "rand", "randn", "random_bits", "rand_like", "randn_like", "key_words", "randn_from_key_words",
]
