# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Discover graph lowering requests during the existing FakeTensor trace.

The observer shares the real replay selector. It creates artifact requests,
never graph buffers or executable bindings. Real initializer/steady capture
still proves storage ownership and aliases after the shared build frontier.
"""

from .._thread_pool import requested_workers
from contextlib import contextmanager
from types import SimpleNamespace


@contextmanager
def _compiler_bookkeeping():
  """Keep factory elaboration out of an enclosing semantic memory trace."""
  from torch.utils._python_dispatch import _disable_current_modes

  from .capture import _active_capture
  token = _active_capture.set(None)
  try:
    with _disable_current_modes():
      yield
  finally:
    _active_capture.reset(token)


def collect_region(function, *args, borrow_outputs=False, **kwargs):
  """Use the semantic recorder for standalone regions without an executable tape."""
  from vecops import _precompile
  collector = _precompile.current_collector()
  if collector is None or not collector.discover_graph_artifacts:
    return function(*args, **kwargs)

  import torch
  from contextlib import nullcontext
  from torch.utils._pytree import tree_map_only
  from .capture import current_capture, GraphCapture
  from .torch import record_torch, tensor_leaves
  from ._replay import _Instruction, _Ref

  parent = current_capture()
  graph = parent if parent is not None else GraphCapture()
  tape = SimpleNamespace(instructions=[])
  previous = getattr(graph, '_artifact_observer', None)

  def encode(value):
    return tree_map_only(torch.Tensor, lambda t: _Ref(graph.tensor_id(t)), value)

  def record(op, positional, keywords, output, event, contract):
    if previous is not None:
      previous(op, positional, keywords, output, event, contract)
    if isinstance(output, torch.Tensor) and not contract.metadata_query:
      values = contract.bind(encode(positional), encode(keywords), output, encode)
      tape.instructions.append(_Instruction(event.id, op, values, _Ref(graph.tensor_id(output)), ''))

  with graph if parent is None else nullcontext():
    graph._artifact_observer = record
    try:
      with record_torch(graph):
        result = function(*args, **kwargs)
    finally:
      graph._artifact_observer = previous
    escaping = {graph.tensors[key].storage_id for t in tensor_leaves(result)
                if (key := graph._object_entry(t)) is not None}
  _select(collector, graph, tape, borrow_outputs, escaping=escaping)
  return result


def _select(collector, graph, tape, borrow_outputs, *, escaping=None):
  from vecops import TensorMeta
  from vecops._arm_vector_state import get_vector_state
  from ._pointwise_plan import select_tape
  workers = requested_workers()
  vector = get_vector_state().env_token

  def tensor_meta(ref):
    m = graph.tensors[ref.id].metadata
    return TensorMeta(m.shape or (1,), strides=m.strides or (1,), dtype=m.dtype.removeprefix('torch.'))

  with _compiler_bookkeeping():
    selection = select_tape(tape, graph, workers, vector, borrow_outputs, escaping=escaping)
    for compiled, a, b, target, alpha in selection[0].values():
      compiled(tensor_meta(a), tensor_meta(b), tensor_meta(target), alpha)
      collector.graph_kernels[id(compiled)] = compiled
  return selection, workers, vector


def discover_recorded_requests(capture, *, borrow_outputs=False):
  """Select artifacts from an already recorded tape, without another observer."""
  from vecops import _precompile
  collector = _precompile.current_collector()
  if collector is None or not collector.discover_graph_artifacts:
    raise ValueError('recorded request discovery requires an active collector')
  from vecops._build_session import current_build_session
  from ._pointwise_plan import DiscoveredSelection, tape_policy
  tape, graph = capture._torch_replay_tape, capture._torch_execution_graph
  selection, workers, vector = _select(collector, graph, tape, borrow_outputs)
  # Per-process handoff for this exact finalized projection. Binding only
  # relocates source tensors and resolves equivalent dispatcher schemas.
  if session := current_build_session():
    from vecops.language._compiler.environment import registry_fingerprint
    from weakref import ref
    capture._discovered_pointwise = DiscoveredSelection(
        ref(session), graph, tape.instructions, len(tape.instructions),
        tape_policy(workers, vector, borrow_outputs), registry_fingerprint(), selection)
