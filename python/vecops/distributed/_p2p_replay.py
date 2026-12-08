# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Replay a prepared directed edge without exposing its mapped storage."""
from enum import IntEnum


class _Phase(IntEnum):
  acquire = 0
  send = 1
  send_wait = 2
  recv = 3
  recv_ready = 4
  recv_retire = 5


def validate_p2p_leases(execution, phases, outputs, instructions):
  """Prove that payload access stays inside the producer or consumer graph."""
  endpoints = {(endpoint, ref.id) for endpoint, _, ref in phases.values()}
  if len(endpoints) != 1:
    raise ValueError('a point-to-point boundary graph must bind one endpoint and slot')
  _, identity = next(iter(endpoints))
  storage = execution.tensors[identity].storage_id
  if not execution.storages[storage].external:
    raise ValueError('point-to-point graph payload must use prepared external storage')
  if any(hasattr(ref, 'id') and execution.tensors[ref.id].storage_id == storage
         for ref in outputs):
    raise ValueError('point-to-point graph outputs cannot alias the prepared payload')

  # Side effects stay in the native replay even when the graph has no outputs.
  # Cross-graph ordering (post, consume, and completion) is checked by the
  # communicator's generation and lease state on every invocation.
  # FakeTensor records device/layout/dtype observation as dispatcher events.
  # They do not access payload bytes and are absent from the replay tape.
  events = (event for event in execution.events if not event.attributes.get('metadata_query'))
  first = next(events)
  sequence = tuple(args[1] for args in phases.values())
  if sequence not in ((_Phase.acquire, _Phase.send), (_Phase.recv_ready, _Phase.recv_retire),
                      (_Phase.send_wait,), (_Phase.recv,)) or first.id != next(iter(phases)):
    raise ValueError('invalid point-to-point graph phase sequence')
  active = sequence[0] if len(sequence) == 2 else None
  wrote = False
  full_writes = {('aten.add.out', 'out'), ('aten.copy_.default', 'self')}
  native_writes = {}
  if active == _Phase.acquire:
    from .. import _schema_bridge
    from .._byte_transfer import affine_full_write_arguments
    from ..graph._pointwise import contiguous_layout

    slot = execution.tensors[identity].metadata
    if contiguous_layout(slot.shape, slot.strides):
      for instruction in instructions:
        function = instruction.function
        full = affine_full_write_arguments(function)
        if not full:
          continue
        schema = function._schema
        registration = _schema_bridge._registrations.get(tuple(schema.name.split('::', 1)))
        if registration is None or not registration.materialized or registration.torch_op[0] is not function:
          continue
        contract = _schema_bridge._argument_contract(registration.kernel_def)
        native_writes[instruction.event_id] = {schema.arguments[index].name for index in full
                                              if contract[index][0] == 2 and contract[index][2]}
  for event in events:
    if event.id in phases:
      active = None
      continue
    for use in event.uses:
      if (execution.tensors[use.tensor_id].storage_id != storage
          or use.access.value in {'alias', 'allocate'}):
        continue
      if active is None or (use.access.writes and active == _Phase.recv_ready):
        raise ValueError('point-to-point receive payload is read-only between ready and retire')
      if active == _Phase.acquire:
        overwrite = (use.tensor_id == identity and ((event.name, use.argument) in full_writes or
                     use.argument in native_writes.get(event.id, ())))
        if use.access.value != 'write' and not overwrite:
          raise ValueError('point-to-point producer must populate the payload without reading it')
        wrote |= use.tensor_id == identity
  if sequence[0] == _Phase.acquire and not wrote:
    raise ValueError('point-to-point producer must write the complete prepared payload')


class _Endpoint:
  def __init__(self, backend, peer, tag, sending, shape, dtype):
    self.id, self._slot = backend.bind_point_to_point_graph(peer, tag, sending, shape, dtype)
    self._backend = backend

  def _compile(self, name, body, args, *, control_phase=None):
    from ..graph import GraphCapture
    from ..graph._metadata import bind_metadata, metadata_mode
    from ._build import load

    capture = GraphCapture(f'p2p-{name}')
    inputs = (self._slot, *args)
    with metadata_mode() as mode:
      capture.capture_torch_metadata(body, *(mode.from_tensor(value) for value in inputs))
    bind_metadata(capture, inputs)
    native = load()
    replay = capture.compile_torch(native_pointwise=True,
                                   native_operators={'vecops_comm::p2p': native})

    from ..graph._replay import _check_context
    if control_phase is None:
      def run(*values):
        return replay.run_tensors((self._slot, *values))
    else:
      # The validated graph has one effect with a statically bound slot and
      # no live tensor outputs. Submit its native command directly.
      if len(replay.graph.events) != 1:
        raise ValueError('direct point-to-point command must contain one graph effect')
      phase = int(control_phase)

      def run():
        _check_context()
        native.p2p_phase(self.id, phase, self._slot)

    def execute(*values):
      try:
        return run(*values)
      except BaseException:
        self._backend.abort()
        raise
    return execute

  def _phase(self, phase, slot):
    import torch
    torch.ops.vecops_comm.p2p.default(self.id, int(phase), slot)


def compile_send(peer, tag, shape, dtype, producer, inputs, *, group=None):
  """Return (submit, wait) for a prepared edge with a full-write producer."""
  from . import backend
  endpoint = _Endpoint(backend(group), peer, tag, True, shape, dtype)

  def publish(slot, *values):
    endpoint._phase(_Phase.acquire, slot)
    producer(slot, *values)
    endpoint._phase(_Phase.send, slot)

  def wait(slot):
    endpoint._phase(_Phase.send_wait, slot)

  return (endpoint._compile('send', publish, inputs),
          endpoint._compile('send-wait', wait, (), control_phase=_Phase.send_wait))


def compile_recv(peer, tag, shape, dtype, consumer, inputs, *, group=None):
  """Return (post, consume) for a prepared edge with a read-only consumer."""
  from . import backend
  endpoint = _Endpoint(backend(group), peer, tag, False, shape, dtype)

  def post(slot):
    endpoint._phase(_Phase.recv, slot)

  def consume(slot, *values):
    endpoint._phase(_Phase.recv_ready, slot)
    result = consumer(slot, *values)
    endpoint._phase(_Phase.recv_retire, slot)
    return result

  return (endpoint._compile('recv', post, (), control_phase=_Phase.recv),
          endpoint._compile('recv-consume', consume, inputs))


def compile_recv_into(peer, tag, output, *, group=None):
  """Return (post, wait) to export into a compatible caller-owned output.

  Replay keeps the captured Tensor layout, including its storage offset, and
  can rebind the output to another storage with that layout.
  """
  import torch
  from .._byte_transfer import prepare_byte_rows

  if (output.device.type != 'cpu' or output.layout != torch.strided or not output.is_contiguous()
      or output.is_quantized or output.is_nested or output.is_conj() or output.is_neg()):
    raise ValueError('point-to-point export requires a plain contiguous CPU output')
  size = output.numel() * output.element_size()
  operation = prepare_byte_rows(bytes_per_lane=64 << 10, payload_bytes=size)

  def bytes_view(tensor):
    return tensor.reshape(-1).view(torch.uint8).reshape(1, size)

  def copy(slot, target):
    operation(bytes_view(slot), bytes_view(target))

  return compile_recv(peer, tag, tuple(output.shape), output.dtype, copy, (output,), group=group)
