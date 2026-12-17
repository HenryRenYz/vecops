# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Pointwise conversion templates and assembly checks."""

import re

import vecops.language as T

MARKER = "private pointwise register layout: paired native 16->32 conversions"


def restore_ordered_options(source):
  """The physical plan may change only conversion options and its marker."""
  result = re.sub(rf"^\s*/\* {re.escape(MARKER)} \*/\n", "", source, flags=re.MULTILINE)
  return result.replace(", vecops::vec::cvt::unordered", "")


def library_template(storage, operation, affine):
  N = T.dynamic(lower=0)

  @T.template
  def kernel(
    A: T.Tensor((3, N), (T.dynamic(), 1), storage),
    G: T.Tensor((N,), dtype=storage),
    B: T.Tensor((N,), dtype=storage),
    C: T.Tensor((3, N), (T.dynamic(), 1), storage, access="output"),
  ):
    value = T.load(A, dtype=T.float32)
    if operation == "softmax":
      result = T.library.softmax(value, accuracy="strict")
    else:
      result = T.library.layernorm(value, variance=operation)
    if affine:
      result = result * T.load(G, dtype=T.float32) + T.load(B, dtype=T.float32)
    T.store(C, result)

  return kernel


def linear_pointwise_loops(assembly):
  """Identify innermost full converting loops, not cold snapshot gathers.

  The retained alias branch may legitimately call native mask-tuple helpers.
  A straight-line complete loop contains direct half-memory inputs/output,
  arithmetic, and just its final conditional back edge.
  """
  lines = assembly.splitlines()
  labels = {line.split(":", 1)[0]: index for index, line in enumerate(lines) if line.startswith(".LBB")}
  loops = []
  for end, line in enumerate(lines):
    match = re.search(r"^\s*b\.[a-z]+\s+(\.LBB\w+)", line)
    if not match or match[1] not in labels or labels[match[1]] >= end:
      continue
    start = labels[match[1]]
    block = "\n".join(lines[start : end + 1])
    if (
      re.search(r"\bld1h\b", block)
      and re.search(r"\bst1h\b", block)
      and re.search(r"\bfmul\b", block)
      and not any(item.startswith(".LBB") for item in lines[start + 1 : end])
    ):
      loops.append(block)
  return loops
