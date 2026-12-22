# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Graph facts feed generic resource compilation without fixed memory tiers."""
from vecops import graph,planner


class Tensor:
  pass


def test_storage_traffic_counts_payload_not_metadata_views():
  capture=graph.GraphCapture('traffic')
  a,b=Tensor(),Tensor()
  metadata=graph.TensorMetadata(shape=(16,),strides=(1,),dtype='uint8',device='cpu',element_size=1,logical_bytes=16)
  with capture:
    capture.tensor(a,metadata,storage_identity=('input',1),storage_bytes=16,external=True)
    capture.tensor(b,metadata,storage_identity=('result',1),storage_bytes=16)
    capture.record_operator('copy',inputs=[(a,graph.AccessKind.read,'source')],outputs=[b])
    capture.record_operator('aten.size',inputs=[(b,graph.AccessKind.read,'metadata')],outputs=[])
  execution=capture.finish()
  storage=execution.tensors[capture.tensor_id(a)].storage_id
  assert planner.storage_traffic(execution)[storage]==16
  assert planner.graph_digest(execution)==execution.content_digest()
  requirements=planner.requirements_from_graph(execution)
  assert len(requirements)==2
  assert next(req for req in requirements if req.id==storage).ownership=='borrowed'


def test_compiler_public_api_contains_generic_policy_and_native_data():
  assert {'GraphMemoryCompiler','BufferRequirement','ProgramCall','PreparedProgram'}<=set(planner.__all__)
  assert not {'MemoryTier','MachineProfile','PlanSession','BufferSession'}&set(planner.__all__)


def test_layout_cache_rounds_only_fresh_physical_headroom():
  from types import SimpleNamespace
  from vecops.planner.compiler import GraphMemoryCompiler
  engine=GraphMemoryCompiler.__new__(GraphMemoryCompiler)
  engine._budget_constraints=()
  engine._budget_pools={}
  def budget(key, system, hard, shared=None):
    return SimpleNamespace(capacity_group=key,system_available_bytes=system,
        hard_limit_bytes=hard,committed_bytes=12,unbacked_reserved_bytes=4,
        shared_remaining_bytes=shared)
  engine.budgets=SimpleNamespace(groups=[
      budget('physical',105,200),budget('hard',110,120),budget('shared',110,200,33)])
  engine._budget_groups={'physical':(109,4),'hard':(108,4),'shared':(37,4)}
  rounded=engine._budget_groups.copy()
  engine._round_layout_budget(rounded,16)
  assert rounded=={'physical':(100,4),'hard':(108,4),'shared':(37,4)}
  old={'constraints':[],'bounds':[('group','physical',112,116)]}
  assert not engine._layout_budget_matches(old,16)
  stable={'constraints':[],'bounds':[('group','physical',100,104)]}
  assert engine._layout_budget_matches(stable,0,groups=rounded)
  assert not engine._layout_budget_matches(stable,0)


def test_priority_prices_only_live_byte_time_without_changing_authority():
  from vecops.planner.compiler import BufferRequirement, _packing_priority, _normal_lifetimes
  # The first and last events can be arbitrarily far apart. Overlaps are
  # charged once, and disjoint intervening work can reuse the same bytes.
  short = BufferRequirement('short', 1024, read_bytes=4096,
      lifetimes=_normal_lifetimes(((0, 2), (1, 3), (500, 501))))
  wide = BufferRequirement('wide', 1024, read_bytes=8192, lifetimes=((0, 20),))
  static = BufferRequirement('resident', 1024, read_bytes=1024, lifetimes=((0, 501),),
                             boundary='external', external_role='state', retained=True)
  remote = BufferRequirement('transfer', 1024, independent_mapping=True, allowed_pools=('shared',))
  rows = [static, wide, remote, short]
  assert sorted(rows, key=lambda r: _packing_priority(r, time_weighted=True)) == [
      remote, short, wide, static]
  assert sorted(rows, key=lambda r: _packing_priority(r, time_weighted=False)) == [
      static, remote, wide, short]
  assert remote.allowed_pools == ('shared',)
