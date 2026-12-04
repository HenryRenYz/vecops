# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Contracts for native functions with output parameters or distinct input tags."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ... import _dtype as DT
from .pointwise import PointwiseOptions


@dataclass(frozen=True)
class RegisterIntrinsic:
  name: str
  arity: int
  domain: str
  outputs: int = 1
  convention: str = "return"
  keywords: tuple[str, ...] = ()
  block_lanes: int = 1
  subnormals: str | None = None


_POPULATION_OPTIONS = ("mask", "first", "other", "zero")
_TRIG_OPTIONS = ("accuracy", "assume", "preserve_subnormals") + _POPULATION_OPTIONS
_POINTWISE = (
  RegisterIntrinsic("mul_lohi", 2, "integer", 2, "out", _POPULATION_OPTIONS),
  RegisterIntrinsic("sincos", 1, "float", 2, "out", _TRIG_OPTIONS, subnormals=DT.bfloat16),
  RegisterIntrinsic("sincospi", 1, "float", 2, "out", _TRIG_OPTIONS, subnormals=DT.bfloat16),
  RegisterIntrinsic("threefry2", 4, "counter", 2, "update"),
  RegisterIntrinsic("threefry4", 8, "counter", 4, "update"),
  RegisterIntrinsic("philox2", 3, "counter", 2, "update"),
  RegisterIntrinsic("philox4", 6, "counter", 4, "update"),
  RegisterIntrinsic("uniform_closed_open", 1, "unsigned", keywords=("dtype",)),
  RegisterIntrinsic("uniform_open", 1, "unsigned", keywords=("dtype",)),
  RegisterIntrinsic("box_muller", 2, "unsigned", 2, "out", ("dtype", "accuracy")),
  RegisterIntrinsic("gaussian_inverse_cdf", 1, "unsigned", keywords=("dtype", "accuracy")),
)

_AES = (
  *(
    RegisterIntrinsic("aes." + name, 2, "byte", keywords=("before_key", "shared_key"), block_lanes=16)
    for name in ("enc_round", "enc_last", "dec_round", "dec_last")
  ),
  *(RegisterIntrinsic("aes." + name, 1, "byte", block_lanes=16) for name in ("mix_columns", "inv_mix_columns")),
  RegisterIntrinsic("aes_counter", 0, "byte", keywords=("shared_key",), block_lanes=16),
  RegisterIntrinsic("aes.expand_key", 1, "byte"),
)

REGISTER_INTRINSICS = MappingProxyType({signature.name: signature for signature in (*_POINTWISE, *_AES)})


@dataclass(frozen=True)
class RegisterCall:
  signature: RegisterIntrinsic
  identity: str
  options: PointwiseOptions | None = None
  before_key: bool = False
  shared_key: bool = False
  rounds: int = 0


@dataclass(frozen=True)
class RegisterResult:
  call: RegisterCall
  index: int
