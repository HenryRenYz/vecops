# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Unified shared-header policy at both the Python and native boundaries."""

import platform
from pathlib import Path

import pytest
import vecops
import vecops.language as T
from vecops import _C
from vecops._identity import compiler_identity
from vecops._prepare_cache import _compiler_record
from vecops.language._compiler.cache import _compiler_key


def test_policy_selection_and_identity(tmp_path, monkeypatch):
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  monkeypatch.delenv("VECOPS_PCH", raising=False)
  assert vecops.Compiler().pch == "auto"
  monkeypatch.setenv("VECOPS_PCH", "always")
  assert vecops.Compiler().pch == "always"
  for invalid in ("sometimes", "AUTO", "", True):
    with pytest.raises(ValueError, match="PCH policy"):
      vecops.Compiler(pch=invalid)
  policies = [vecops.Compiler(pch=mode).snapshot() for mode in ("auto", "always", "never")]
  assert len({_compiler_key(c) for c in policies}) == 3
  assert len({compiler_identity(c) for c in policies}) == 1
  for c in policies:
    assert c._native_config().toolchain.pch == _C.PchPolicy.__members__[c.pch]
    assert _compiler_record(c)["kwargs"]["pch"] == c.pch


@pytest.mark.skipif(platform.machine() != "x86_64", reason="x86 target without SME")
def test_header_lifecycle(tmp_path, monkeypatch):
  torch = pytest.importorskip("torch")
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  for key in ("CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CPATH", "CXXFLAGS", "CPPFLAGS",
              "GCC_EXEC_PREFIX", "COMPILER_PATH", "CMAKE_TOOLCHAIN_FILE"):
    monkeypatch.delenv(key, raising=False)
  # No installed preparation should mask the cold/warm transitions.
  monkeypatch.setattr("vecops._installation.installed_preparation", lambda *args: None)
  monkeypatch.setattr("vecops._installation._directory", lambda: tmp_path / "isolated-sdk")

  def builds(mode, n):
    @T.template
    def kernel(x: T.Tensor((n,), dtype=T.float32), y: T.Tensor((n,), dtype=T.float32, access="output")):
      T.store(y[:], T.load(x[:]) + 1.0)

    op = T.compile(kernel, out_idx=[1], compiler=vecops.Compiler(pch=mode))
    x = torch.arange(n, dtype=torch.float32)
    torch.testing.assert_close(op(x), x + 1)
    reports = [event for event in op.get_build_report() if event["phase"].startswith("kernels: build")]
    if not reports:
      return None
    graph = Path(reports[-1]["log_path"]).parent / "build.ninja"
    return "pch-v1" in graph.read_text()

  vecops.Compiler(pch="never").prepare(common_headers=True)
  assert builds("auto", 64) is False
  assert builds("always", 64) is None  # a module hit skips even forced PCH creation
  assert not list(tmp_path.rglob("prefix.h"))
  assert builds("always", 80) is True
  prefix, = tmp_path.rglob("prefix.h")
  assert "__ARM_FEATURE_SME" not in prefix.read_text()
  assert "vecops/execution/KernelSupport.h" in prefix.read_text()
  assert "vecops/execution/KernelPacking.h" in prefix.read_text()
  assert "vecops/execution/SourceWorkspaceState.h" in prefix.read_text()
  assert "vecops/execution/SourceWorkspacePlan.h" not in prefix.read_text()
  assert builds("auto", 96) is True
  assert builds("never", 112) is False
  assert len(list((tmp_path / "kernel-toolchains-v1").glob("*/ready"))) == 1
  vecops.Compiler().prepare(common_headers=True)
  assert list(tmp_path.rglob("prefix.h")) == [prefix]
