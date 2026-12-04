# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Prepared P2P producers separate metadata queries from payload reads."""

import pytest


def compile_producer(producer):
  import torch
  from vecops.distributed._build import load
  from vecops.distributed._p2p_replay import _Phase
  from vecops.graph import GraphCapture
  from vecops.graph._metadata import bind_metadata, metadata_mode

  native = load()

  def send(slot, source):
    p2p = torch.ops.vecops_comm.p2p.default
    p2p(1, int(_Phase.acquire), slot)
    producer(slot, source)
    p2p(1, int(_Phase.send), slot)

  capture = GraphCapture('point-to-point producer lease')
  args = (torch.empty(8, dtype=torch.uint8), torch.arange(8, dtype=torch.uint8))
  with metadata_mode() as mode:
    capture.capture_torch_metadata(send, *(mode.from_tensor(value) for value in args))
  bind_metadata(capture, args)
  return capture.compile_torch(native_operators={'vecops_comm::p2p':native})


def test_copy_producer_writes_the_whole_prepared_slot():
  graph = compile_producer(lambda slot, source: slot.copy_(source))
  try:
    assert graph.ir.count('vecops_comm::p2p') == 2
    assert 'aten::copy_' in graph.ir and 'prim::device' not in graph.ir
  finally:
    graph.close()


@pytest.mark.parametrize('kind', ['self', 'self-view', 'partial', 'missing'])
def test_prepared_slot_still_requires_a_write_without_payload_reads(kind):
  def produce(slot, source):
    if kind == 'self':
      slot.copy_(slot)
    elif kind == 'self-view':
      slot.copy_(slot.view_as(slot))
    elif kind == 'partial':
      slot[:4].copy_(source[:4])
    else:
      _ = slot.device

  with pytest.raises(ValueError, match='must (populate|write the complete)'):
    compile_producer(produce)
