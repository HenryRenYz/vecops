# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Scheduling hints, separate from artifact validity or execution semantics."""

import json
import math
import os
import re
import subprocess
from functools import cache
from pathlib import Path


_QUOTED_INCLUDE = re.compile(rb'^\s*#\s*include\s*"([^"\r\n]+)"')


def _source_sizes():
  @cache
  def read(path):
    if not path.is_file():
      return 0, ()
    try:
      with path.open('rb') as handle:
        size = 0
        includes = []
        for line in handle:
          size += len(line)
          if match := _QUOTED_INCLUDE.match(line):
            include = Path(os.fsdecode(match[1]))
            if not include.is_absolute():
              includes.append(path.parent / include)
    except OSError:
      return 0, ()
    return size, tuple(includes)

  @cache
  def total(source):
    pending, seen = [source], set()
    size = 0
    while pending:
      try:
        path = pending.pop().resolve()
      except (OSError, RuntimeError):
        continue
      if path in seen:
        continue
      seen.add(path)
      local, includes = read(path)
      size += local
      pending.extend(includes)
    return size

  return total


def source_costs():
  """Return a per-queue estimator using historical seconds and source size."""
  try:
    costs = json.loads(cost_profile_path().read_text())
  except (OSError, ValueError):
    costs = {}
  if not isinstance(costs, dict):
    costs = {}
  source_bytes = _source_sizes()

  def estimate(source):
    if not source:
      return 0
    path = Path(source)
    cost = costs.get(str(path))
    if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0:
      return cost
    return source_bytes(path) / 1000
  return estimate


def order_requests(requests):
  estimate = source_costs()
  return tuple(sorted(requests, key=lambda request: estimate(request.source), reverse=True))


def observe_batch(log_path):
  """Read optional hints without throwing from a native build observer."""
  try:
    return _observe_batch(log_path)
  except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
    return {}


def _observe_batch(log_path):
  """Extract source costs from Ninja's recorded object command durations."""
  build = Path(log_path).parent
  rows = (build / ".ninja_log").read_text().splitlines()
  commands = json.loads(subprocess.check_output(
      ["ninja", "-C", str(build), "-t", "compdb", "compile"], text=True, timeout=5))
  sources = {}

  def absolute(path, directory):
    path = Path(path)
    return str((path if path.is_absolute() else directory / path).resolve())

  for command in commands:
    directory = Path(command["directory"])
    path = Path(absolute(command["file"], directory))
    if path.name == "vecops_adapter.cpp":
      includes = re.findall(r'#include "([^"]+\.cpp)"', path.read_text())
      if not includes:
        continue
      path = Path(absolute(includes[0], path.parent))
    sources[absolute(command["output"], directory)] = str(path)
  costs = {}
  for row in rows:
    fields = row.split("\t")
    if len(fields) >= 5 and (output := absolute(fields[3], build)) in sources:
      source = sources[output]
      seconds = (int(fields[1])-int(fields[0])) / 1000
      if seconds >= 0:
        costs[source] = max(costs.get(source, 0), seconds)
  return costs


def cost_profile_path():
  from ._compiler import default_cache_dir
  configured = os.environ.get("VECOPS_BUILD_COST_PROFILE")
  return Path(configured).expanduser() if configured else default_cache_dir() / "build-costs-v1.json"


def save_observed_costs(costs):
  """Update ordinary cache history for subsequent cold misses."""
  if not costs or os.environ.get("VECOPS_BUILD_COST_PROFILE"):
    return
  from ._cache_lock import file_lock
  path = cost_profile_path()
  try:
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path.with_suffix(".lock"), timeout=0):
      try:
        records = json.loads(path.read_text())
      except (OSError, ValueError):
        records = {}
      if not isinstance(records, dict):
        records = {}
      records.update(costs)
      temporary = path.with_suffix(f".{os.getpid()}.new")
      temporary.write_text(json.dumps(records, sort_keys=True, indent=2) + "\n")
      temporary.replace(path)
  except OSError:
    # An unavailable scheduling-hint file cannot invalidate a successful build.
    return
