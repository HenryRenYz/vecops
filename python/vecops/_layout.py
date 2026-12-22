# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Sufficient non-overlap test in element coordinates."""


def disjoint_axes(axes, *, limit=None):
  """Each (min step, max step, max extent) must clear all smaller axes.

  Callers handle emptiness, step signs and whether computing the bounds
  can trap. Exact layouts use equal lower and upper steps.
  """
  covered = 1
  for lower, upper, extent in sorted(axes):
    if lower < covered:
      return False
    covered += (extent - 1) * upper
    if limit is not None and covered > limit:
      return False
  return True
