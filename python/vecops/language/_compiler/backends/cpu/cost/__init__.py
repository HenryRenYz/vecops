# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Resolve CPU profiles from the compilation target, not the build host."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ....cost.defaults import DEFAULT
from ....cost.model import CostModel
from ....cost.profiles import register_profile, snapshot
from .generic import GENERIC
from .processors.sapphire_rapids import SAPPHIRE_RAPIDS
from .sme import SME
from .sve import SVE
from .x86 import AVX512, X86

for _profile in (DEFAULT, GENERIC, X86, AVX512, SVE, SME, SAPPHIRE_RAPIDS):
  register_profile(_profile)


@dataclass(frozen=True)
class CPUTarget:
  architecture: str = "generic"
  isa: str = "generic"
  processor: str = "generic"
  vector_bits: int | None = None
  matrix_features: tuple[str, ...] = ()


@lru_cache(maxsize=64)
def resolve_target(target="generic", *, processor=None):
  name = target.lower()
  architecture, isa, bits = "generic", "generic", None
  features = set()
  if name.startswith("native"):
    machine = platform.machine().lower()
    try:
      facts = Path("/proc/cpuinfo").read_text().lower()
    except OSError:
      facts = ""
    cpu_flags = set(facts.split())
    feature_flags = {
      "amx_tile": "HAS_AMX_TILE", "amx_bf16": "HAS_AMX_BF16", "amx_int8": "HAS_AMX_INT8",
      "amx_fp16": "HAS_AMX_FP16", "sme": "HAS_SME", "smefa64": "HAS_SME_FA64", "smef64f64": "HAS_SME_F64F64",
      "smei16i64": "HAS_SME_I16I64", "sme2": "HAS_SME2",
    }
    features.update(macro for flag, macro in feature_flags.items() if flag in cpu_flags)
    if machine in {"x86_64", "amd64"}:
      architecture = "x86"
      isa, bits = ("avx512", 512) if "avx512f" in facts else ("avx2", 256) if "avx2" in facts else ("scalar", 64)
      if processor is None and ("sapphire rapids" in facts or "w9-3495x" in facts):
        processor = "sapphire-rapids"
    elif machine in {"aarch64", "arm64"}:
      architecture = "arm"
      isa = "sme" if "sme" in facts else "sve" if "sve" in facts else "neon"
  elif name in {"avx", "avx2", "avx512", "avxaes", "avx2aes", "avx2vaes", "avx512vaes"}:
    isa = "avx512" if name.startswith("avx512") else "avx2" if name.startswith("avx2") else "avx"
    architecture, bits = "x86", 512 if isa == "avx512" else 256
  elif name in {"sve", "sve2", "sme", "neon", "sveaes", "sve2aes", "sveaes2"}:
    architecture, isa = "arm", "sve" if name.startswith("sve") else name
    if isa == "sme":
      features.update(("HAS_SME", "HAS_SME_FA64"))
  elif name == "scalar":
    isa, bits = "scalar", 64
  elif name != "generic":
    raise ValueError(f"unknown CPU cost target {target!r}; pass an explicit CPUTarget")
  return CPUTarget(architecture, isa, processor or "generic", bits, tuple(sorted(features)))


def build_model(catalog, target, overrides=()):
  registered = snapshot()
  names = ["default", "cpu"]
  if target.architecture == "x86":
    names.append("x86")
    if target.isa == "avx512":
      names.append("avx512")
  elif target.isa in {"sve", "sme"}:
    names.append("sve")
    if target.isa == "sme":
      names.append("sme")
  if target.processor in registered:
    names.append(target.processor)
  profiles = tuple(registered[name] for name in names)
  for override in overrides:
    profiles += (registered[override] if isinstance(override, str) else override,)
  return CostModel(profiles, catalog)
