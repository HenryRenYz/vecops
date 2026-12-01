# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Progress policy follows effects in the lowered executable graph."""
import pytest


@pytest.mark.parametrize(('operator', 'spin'), [
    ('aten::add', False),
    ('executor::static_view', False),
    ('vecops_comm::run', False),
    ('vecops_comm::start_publication', True),
    ('vecops_comm::mpi_start', True),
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

    def cooperative_hook(self):
      return (0, 0)

    def run_replay(self, *args):
      pytest.fail('a compute-only replay started the communication spin scope')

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
