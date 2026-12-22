# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Progress policy follows effects in the lowered executable graph."""
import pytest


@pytest.mark.parametrize(('operator', 'spin'), [
    ('aten::add', False),
    ('executor::static_view', False),
    ('vecops_comm::run', False),
    ('vecops_comm::start_publication', True),
    ('external::enqueue', True),
])
def test_replay_progress_in_nested_block(operator, spin):
  import torch
  from vecops.distributed._graph_contracts import requires_progress_spin

  graph = torch._C.parse_ir(f"""graph(%condition : bool):
    prim::If(%condition)
      block0():
        {operator}()
        -> ()
      block1():
        -> ()
    return ()""")
  assert requires_progress_spin(graph, 'executor') is spin


def test_compute_replay_leaves_dedicated_worker_idle(monkeypatch):
  import torch
  from vecops.distributed import _progress
  from vecops.graph import GraphCapture

  class Progress:
    dedicated = True

    def replay_hooks(self, spin):
      assert spin is False
      return (0, 0, 0, 0)

  monkeypatch.setattr(_progress, '_context', Progress())
  x = torch.arange(12, dtype=torch.float32)
  capture = GraphCapture('compute without offload')
  capture.capture_torch(lambda t: t + 1, x)
  capture._torch_replay_tape.resource_output_prototypes = x + 1
  capture._executor_recipe_enabled = True
  for cached in (False, True):
    replay = capture.compile_torch()
    try:
      assert capture._executor_recipe_hit is cached
      assert torch.equal(replay.run_tensors((x,)), x + 1)
    finally:
      replay.close()

def test_native_replay_scope_balanced_on_success_and_error():
  import ctypes
  import threading
  import torch
  from vecops.graph._replay import _load_executor

  tensor = torch.ones(4)
  observed = []
  callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

  @callback
  def enter(context):
    observed.append(('enter', threading.get_native_id(), context))

  @callback
  def leave(context):
    observed.append(('leave', threading.get_native_id(), context))

  context = ctypes.c_int()
  address = ctypes.addressof(context)
  pointer = lambda f: ctypes.cast(f, ctypes.c_void_p).value
  executor = _load_executor()("""graph(%x : Tensor):
    %output : (Tensor) = prim::TupleConstruct(%x)
    return (%output)""", [tensor], address, 0, pointer(enter), pointer(leave), [], False, [], [], [])
  expected = [(phase, threading.get_native_id(), address) for phase in ('enter', 'leave')]
  output, = executor.run([tensor])
  assert torch.equal(output, tensor)
  assert observed == expected
  with pytest.raises(RuntimeError, match='native island index'):
    executor.run_profiled([tensor], 0)
  assert observed == expected * 2
  with pytest.raises(RuntimeError, match='input count'):
    executor.run([])
  assert observed == expected * 2
