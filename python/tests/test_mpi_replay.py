# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""The replay planner must prove communication-slot access before execution."""

import pytest
import torch

from vecops.distributed import MpiReplay
from vecops.graph import GraphCapture
from vecops.graph._metadata import bind_metadata, metadata_mode


@pytest.mark.parametrize('fault, message', [
    ('read-early', 'read-only between ready and retire'),
    ('write-send', 'cannot overwrite'),
    ('escape', 'cannot alias a registered slot'),
    ('no-retire', 'must retire its slots'),
])
def test_mpi_replay_rejects_unsafe_leases_without_submitting(fault, message):
  transport = MpiReplay((64,64,128,64), 1000)
  compiled_ops = transport.native_operators()
  mapping = torch.zeros(192, dtype=torch.uint8)
  args = mapping[:64], mapping[64:128], mapping[128:]

  def exchange(slot, source, output):
    transport.start(slot, source, output)
    if fault == 'write-send':
      source.fill_(3)
    if fault == 'read-early':
      early = output.clone()
    transport.ready(slot, source, output)
    result = early if fault == 'read-early' else output.clone()
    if fault != 'no-retire':
      transport.retire(slot, source, output)
    return output if fault == 'escape' else result

  capture = GraphCapture('reject-unsafe-mpi-replay')
  with metadata_mode() as mode:
    capture.capture_torch_metadata(exchange, *(mode.from_tensor(tensor) for tensor in args))
  bind_metadata(capture, args)
  with pytest.raises(ValueError, match=message):
    capture.compile_torch(native_operators=compiled_ops)
