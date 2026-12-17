# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Tests for read-only, thread-scoped ARM vector-state detection."""

from vecops import _C
from vecops._arm_vector_state import VectorState, get_vector_state


def test_get_vector_state_preserves_independent_widths(monkeypatch):
  monkeypatch.setattr(_C, "current_thread_vector_lengths", lambda: (64, 32))
  assert get_vector_state() == VectorState(64, 32)


def test_reader_reports_unavailable_and_changed_native_widths(monkeypatch):
  readings = iter(((0, 0), (48, 80), (48, 16)))
  monkeypatch.setattr(_C, "current_thread_vector_lengths", lambda: next(readings))

  assert get_vector_state() == VectorState(None, None)
  first, second = get_vector_state(), get_vector_state()
  assert first == VectorState(48, 80)
  assert second == VectorState(48, 16)
  assert first.env_token != second.env_token
