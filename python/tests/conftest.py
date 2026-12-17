# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Isolated compiler and capacity policy for Python tests."""
import pytest
from arm_test_utils import arm_vector_control as arm_vector_control
from dsl_test_utils import benchmark_imports, make_compiler


@pytest.fixture(scope="module")
def compiler(request, tmp_path_factory):
  """One native compiler per test module with private build and artifact directories."""
  root = tmp_path_factory.mktemp(request.module.__name__)
  return make_compiler(jobs=4, cache_dir=root / "cache", build_dir=root / "build")


@pytest.fixture
def benchmark_path():
  """Allow runner-local lazy sibling imports during a benchmark test."""
  with benchmark_imports():
    yield


@pytest.fixture
def torch_threads():
  """Restore Torch's process-wide intra-op count even when the test fails."""
  torch = pytest.importorskip("torch")
  previous = torch.get_num_threads()
  try:
    yield torch.set_num_threads
  finally:
    if torch.get_num_threads() != previous:
      torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def capacity_namespace(tmp_path_factory, monkeypatch):
  # Spawned ranks inherit the namespace of their owning test.
  directory = tmp_path_factory.mktemp("capacity-authority")
  directory.chmod(0o700)
  monkeypatch.setenv("VECOPS_MEMORY_CAPACITY_DIRECTORY", str(directory))
