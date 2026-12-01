# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Validate the protocol-specific communication effects of a replay tape."""

_tensor_transfers = {}
_route_describers = {}
_synchronous_shm = frozenset(f'vecops_comm::{name}' for name in (
    'run', 'consume', 'exchange', 'p2p', 'p2p_copy',
    'p2p_send_add', 'p2p_send_copy', 'p2p_recv_copy'))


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
      if name in _tensor_transfers or not (
          name in _synchronous_shm or name.startswith(local_namespaces)):
        return True
      blocks.extend(node.blocks())
  return False


def register_tensor_transfer(launch, wait, *, match_binding=False, route_descriptor=None):
  """Register an asynchronous launch and wait pair.

  A route descriptor supplies a group, launch kind, and optional candidate.
  Such launches reserve their last integer argument for the agreed count.
  """
  if launch == wait:
    raise ValueError('asynchronous launch and wait must be different operators')
  pair = {launch: (launch, False, match_binding), wait: (launch, True, match_binding)}
  if any(_tensor_transfers.get(name, phase) != phase for name, phase in pair.items()):
    raise ValueError(f'conflicting asynchronous transfer registration for {launch} and {wait}')
  _tensor_transfers.update(pair)
  if route_descriptor is not None:
    _route_describers[launch] = route_descriptor


def prepare_replay_communication(plans):
  """Resolve registered collective choices once for the supplied graph plans."""
  plans = tuple(plan for plan in plans if plan._collective_routes is None)
  if not plans:
    return
  if not _route_describers:
    for plan in plans:
      plan._collective_routes = {}
    return

  from ._mpi_routes import prepare

  routes = prepare(plans, _route_describers)
  for plan, choices in zip(plans, routes, strict=True):
    plan._collective_routes = choices


def may_wait_for_peer(name):
  """Whether a graph communication effect can wait for another rank."""
  if name == 'vecops_comm::start_publication':
    # SHM publication can wait for peer arrivals before submitting the copy.
    return True
  if (phase := _tensor_transfers.get(name)) is not None:
    return phase[1]
  if name == 'vecops_comm::mpi_start':
    return False
  return name.startswith(('vecops_comm::', '_c10d_functional::', 'c10d::'))


def validate_replay_leases(execution, tape, functions):
  # Classify each dispatcher overload once. Tapes without these protocols
  # need no per-instruction pass beyond collecting native operator owners.
  exchange = set()
  mpi = {}
  p2p = set()
  tensor_transfers = {}
  mpi_names = {'vecops_comm::mpi_start': 0, 'vecops_comm::mpi_ready': 1, 'vecops_comm::mpi_retire': 2}
  for function in functions:
    name = function._schema.name
    if name == 'vecops_comm::exchange':
      exchange.add(function)
    elif name == 'vecops_comm::p2p':
      p2p.add(function)
    elif name in mpi_names:
      mpi[function] = mpi_names[name]
    elif name in _tensor_transfers:
      tensor_transfers[function] = _tensor_transfers[name]
  if exchange:
    from vecops.distributed._resident import validate_exchange_leases
    phases = {instruction.event_id: instruction.arguments for instruction in tape.instructions
              if instruction.function in exchange}
    validate_exchange_leases(execution, phases, (*tape.input_refs, *tape.output_leaves))
  if mpi:
    from vecops.distributed._mpi_replay import validate_mpi_leases
    phases = {instruction.event_id: (phase, instruction.arguments) for instruction in tape.instructions
              if (phase := mpi.get(instruction.function)) is not None}
    validate_mpi_leases(execution, phases, tape.output_leaves)
  if p2p:
    from vecops.distributed._p2p_replay import validate_p2p_leases
    phases = {instruction.event_id: instruction.arguments for instruction in tape.instructions
              if instruction.function in p2p}
    validate_p2p_leases(execution, phases, tape.output_leaves)
  if tensor_transfers:
    from ._transfer_leases import validate_tensor_transfers
    from vecops.graph.torch import STATIC_VIEW_OPS
    view_ops = {op for op in functions if op._schema.name in STATIC_VIEW_OPS}
    views = {op.event_id for op in tape.instructions if op.function in view_ops}
    phases = {op.event_id: (tensor_transfers[op.function], op)
              for op in tape.instructions if op.function in tensor_transfers}
    validate_tensor_transfers(execution, phases, views, (*tape.input_refs, *tape.output_leaves))
