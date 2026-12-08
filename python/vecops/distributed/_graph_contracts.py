# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Validate the protocol-specific communication effects of a replay tape."""

_tensor_transfers = {}
_synchronous_shm = frozenset(f'vecops_comm::{name}' for name in ('run', 'consume', 'exchange', 'p2p'))


def requires_progress_spin(graph, executor_namespace):
  """Keep the worker awake for asynchronous or opaque replay operators.

  Synchronous SHM operators notify the worker if they submit a device copy
  and wait for its receipt before returning. They need no advance wake-up.
  Inspect the lowered graph because a captured transfer may become synchronous.
  """
  local_namespaces = ('aten::', 'prim::', f'{executor_namespace}::')
  blocks = [graph]
  while blocks:
    for node in blocks.pop().nodes():
      name = node.kind()
      if name == 'prim::VecopsAction':
        name = node.s('vecops_action_operator')
      if name in _tensor_transfers or not (
          name in _synchronous_shm or name.startswith(local_namespaces)):
        return True
      blocks.extend(node.blocks())
  return False


def register_tensor_transfer(launch, wait, *, match_binding=False):
  """Register an asynchronous launch and wait pair.

  """
  if launch == wait:
    raise ValueError('asynchronous launch and wait must be different operators')
  pair = {launch: (launch, False, match_binding), wait: (launch, True, match_binding)}
  if any(_tensor_transfers.get(name, phase) != phase for name, phase in pair.items()):
    raise ValueError(f'conflicting asynchronous transfer registration for {launch} and {wait}')
  _tensor_transfers.update(pair)


def may_wait_for_peer(name):
  """Whether a graph communication effect can wait for another rank."""
  if name == 'vecops_comm::start_publication':
    # SHM publication can wait for peer arrivals before submitting the copy.
    return True
  if (phase := _tensor_transfers.get(name)) is not None:
    return phase[1]
  return name.startswith(('vecops_comm::', '_c10d_functional::', 'c10d::'))


def validate_replay_leases(execution, tape, functions):
  # Classify each dispatcher overload once. Tapes without these protocols
  # need no per-instruction pass beyond collecting native operator owners.
  exchange = set()
  p2p = set()
  tensor_transfers = {}
  for function in functions:
    name = function._schema.name
    if name == 'vecops_comm::exchange':
      exchange.add(function)
    elif name == 'vecops_comm::p2p':
      p2p.add(function)
    elif name in _tensor_transfers:
      tensor_transfers[function] = _tensor_transfers[name]
  if exchange:
    from vecops.distributed._resident import validate_exchange_leases
    phases = {instruction.event_id: instruction.arguments for instruction in tape.instructions
              if instruction.function in exchange}
    validate_exchange_leases(execution, phases, (*tape.input_refs, *tape.output_leaves))
  if p2p:
    from vecops.distributed._p2p_replay import validate_p2p_leases
    phases = {instruction.event_id: instruction.arguments for instruction in tape.instructions
              if instruction.function in p2p}
    validate_p2p_leases(execution, phases, tape.output_leaves, tape.instructions)
  if tensor_transfers:
    from ._transfer_leases import validate_tensor_transfers
    from vecops.graph._torch_effects import effects
    view_ops = {op for op in functions if (info := effects(op._schema)).view or info.may_copy}
    views = {op.event_id for op in tape.instructions if op.function in view_ops}
    phases = {op.event_id: (tensor_transfers[op.function], op)
              for op in tape.instructions if op.function in tensor_transfers}
    validate_tensor_transfers(execution, phases, views, (*tape.input_refs, *tape.output_leaves))
