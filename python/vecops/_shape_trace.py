# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Scoped handoff from shape tracing to operations with a concrete ABI."""
from contextvars import ContextVar


class ConcreteTarget(Exception):
  """Request specialization before executing a fixed-geometry operation."""


current_shape_trace = ContextVar('vecops_shape_trace', default=None)


def tracing(arguments):
  tracer = current_shape_trace.get()
  if tracer is None:
    return False
  import torch
  from torch.utils._pytree import tree_leaves
  return any(isinstance(x, torch.fx.Proxy) and x.tracer is tracer for x in tree_leaves(arguments))


def specialize(name, target, *args, **kwargs):
  """Keep a fixed ABI as a call in FX until the input layout is known."""
  tracer = current_shape_trace.get()
  if tracer is None:
    raise RuntimeError('missing shape trace')
  tracer.specializations.setdefault(name, None)
  return tracer.create_proxy('call_function', target, args, kwargs)


class ShapeScalar:
  """An integer expression that must not be coerced to an index in host arithmetic."""
  __slots__ = ()


current_metadata_trace = ContextVar('vecops_metadata_trace', default=None)
