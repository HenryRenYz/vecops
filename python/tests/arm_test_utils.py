# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared native ARM state controls and cross-compiler test probes."""

import ctypes
import errno
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest
from dsl_test_utils import arm_cross_cxx_include_flags
from vecops._arm_vector_state import get_vector_state

native_arm = pytest.mark.skipif(
  platform.machine().lower() not in {"aarch64", "arm64"} or sys.platform != "linux",
  reason="native Linux AArch64 vector-state test",
)
PR_SVE_SET_VL = 50
PR_SVE_GET_VL = 51
PR_SME_SET_VL = 63
PR_SME_GET_VL = 64
VL_LEN_MASK = 0xFFFF


class ArmVectorControl:
  """Change only a caller with no live vector/ZA state; preserve raw flags."""

  def __init__(self, probe):
    self.probe = probe
    self.libc = ctypes.CDLL(None, use_errno=True)
    self.libc.prctl.restype = ctypes.c_int
    self.original_sve = self.raw(PR_SVE_GET_VL)
    self.original_sme = self.raw(PR_SME_GET_VL)

  @property
  def original_pair(self):
    return self.original_sve & VL_LEN_MASK, self.original_sme & VL_LEN_MASK

  def raw(self, option, value=0):
    result = self.libc.prctl(
      ctypes.c_int(option), ctypes.c_ulong(value), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)
    )
    if result < 0:
      error = ctypes.get_errno()
      raise OSError(error, os.strerror(error))
    return result

  def assert_no_streaming_owner(self):
    assert self.probe.read_svcr() & 3 == 0, "changing VL/SVL with a live SM/ZA region would be unsafe"

  def set_length(self, option, value):
    self.assert_no_streaming_owner()
    return self.raw(option, value)

  def supported(self, option):
    lengths = set()
    for requested in (16, 32, 64, 128, 256):
      try:
        lengths.add(self.set_length(option, requested) & VL_LEN_MASK)
      except OSError as error:
        if error.errno != errno.EINVAL:
          raise
    return sorted(lengths)

  def select(self, pair):
    assert self.set_length(PR_SVE_SET_VL, pair[0]) & VL_LEN_MASK == pair[0]
    assert self.set_length(PR_SME_SET_VL, pair[1]) & VL_LEN_MASK == pair[1]
    self.assert_pair(pair)

  def assert_pair(self, pair):
    self.assert_no_streaming_owner()
    current = get_vector_state()
    assert (current.sve_bytes, current.sme_bytes) == pair

  def restore(self):
    self.set_length(PR_SVE_SET_VL, self.original_sve)
    self.set_length(PR_SME_SET_VL, self.original_sme)
    assert self.raw(PR_SVE_GET_VL) == self.original_sve
    assert self.raw(PR_SME_GET_VL) == self.original_sme


@pytest.fixture
def arm_vector_control(tmp_path):
  state = get_vector_state()
  if state.sve_bytes is None or state.sme_bytes is None:
    pytest.skip("current CPU/OS must support SVE and SME")
  # This read-only scalar probe contains no Vec/ZA values and no SMSTART.
  # It guards every SET operation, including exceptional-path restoration.
  source = tmp_path / "svcr.c"
  source.write_text(
    '#include <stdint.h>\nuint64_t read_svcr(void) { uint64_t v; __asm__ __volatile__("mrs %0, svcr" : "=r"(v)); return v; }\n',
    encoding="utf-8",
  )
  probe_path = tmp_path / "svcr.so"
  subprocess.run(
    [
      os.environ.get("CC", "clang"),
      "-march=armv9-a+sve2+sme",
      "-O2",
      "-shared",
      "-fPIC",
      str(source),
      "-o",
      str(probe_path),
    ],
    check=True,
    capture_output=True,
    text=True,
  )
  probe = ctypes.CDLL(str(probe_path))
  probe.read_svcr.restype = ctypes.c_uint64
  control = ArmVectorControl(probe)
  try:
    yield control
  finally:
    control.restore()


def compile_arm_assembly(tmp_path, source, wrapper, *, vl, svl):
  clang = os.environ.get("VECOPS_TEST_ARM_CROSS_CLANG")
  sysroot = os.environ.get("VECOPS_TEST_ARM_CROSS_SYSROOT")
  if not clang or not sysroot:
    pytest.skip("set VECOPS_TEST_ARM_CROSS_CLANG/SYSROOT for real ARM codegen")
  root = Path(__file__).resolve().parents[2]
  cpp = tmp_path / "optimized.cpp"
  cpp.write_text(wrapper(source), encoding="utf-8")
  assembly = cpp.with_suffix(".s")
  command = [
    clang,
    "--target=aarch64-linux-gnu",
    f"--sysroot={sysroot}",
    "-march=armv9.2-a+sme+sme-f64f64+bf16",
    "-std=c++20",
    "-O3",
    "-S",
    "-ffp-contract=off",
    "-DNDEBUG",
    "-DVECOPS_TARGET_SME_FA64=1",
    "-DVECOPS_TARGET_SME_F64F64=1",
    f"-DVECOPS_TARGET_FIXED_STREAMING_SVE_BITS={svl * 8}",
    f"-DVECOPS_KERNEL_SVE_BYTES={vl}",
    f"-DVECOPS_KERNEL_SME_BYTES={svl}",
    "-I",
    str(root / "include"),
    "-I",
    str(root / "include/vecops"),
    *arm_cross_cxx_include_flags(sysroot),
    str(cpp),
    "-o",
    str(assembly),
  ]
  result = subprocess.run(command, capture_output=True, text=True, check=False)
  cpp.with_suffix(".log").write_text(result.stdout + result.stderr, encoding="utf-8")
  assert result.returncode == 0, result.stderr[-6000:]
  return assembly.read_text(encoding="utf-8")


def sme_available():
  if os.uname().machine.lower() not in {"aarch64", "arm64"}:
    return False
  try:
    return "sme" in Path("/proc/cpuinfo").read_text(encoding="utf-8").split()
  except OSError:
    return False

def sme_fa64_available():
  if not sme_available():
    return False
  try:
    features = Path("/proc/cpuinfo").read_text(encoding="utf-8").split()
  except OSError:
    return False
  return any(flag in features for flag in ("smefa64", "sme_fa64"))
