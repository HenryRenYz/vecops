# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Plan related memory proofs in one shared final lexical traversal."""

from dataclasses import dataclass, replace
from types import MappingProxyType

from ... import ir as I
from ...analysis.affine import metadata_queries
from ...analysis.scoped_geometry import prove_writable_layout
from ...ir.traversal import lexical_blocks, same_sequence
from ...operations import current
from ...passes.manager import register_pass
from .alignment import make_alignment_collector
from .broadcasts import make_broadcast_collector
from .loop_versioning import make_loop_version_collector
from .partitions import make_partition_collector, walk_lexical_scopes


@dataclass(frozen=True)
class MemoryProofs:
  partitions: object
  broadcasts: object
  geometry: object
  alignment: object
  loop_versions: object
  writable_stores: object


def _metadata(vectors):
  parameters = tuple(
    (name, parameter, tuple(d.canonical() for d in getattr(parameter, "shape", ())),
     tuple(d.canonical() for d in getattr(parameter, "concrete_strides", ())))
    for name, parameter in vectors.kernel.parameters.items()
  )
  shapes = tuple((identity, region.shape) for identity, region in vectors.plans.items())
  return parameters, tuple(vectors.kernel.bindings.items()), shapes


@dataclass(frozen=True)
class MemoryProofWitness:
  """The lexical conditions under which a read-only proof set was derived."""

  catalog: object
  target: object
  metadata: tuple
  blocks: tuple
  proofs: MemoryProofs

  def matches(self, vectors, environment):
    if self.catalog is not environment.operations or self.target != environment.codegen_target:
      return False
    if self.metadata != _metadata(vectors):
      return False
    blocks = tuple(lexical_blocks(vectors.kernel.body).blocks.values())
    return len(self.blocks) == len(blocks) and all(
      a is b and same_sequence(before, after)
      for (a, before), (b, after) in zip(self.blocks, blocks)
    )


def collect_memory_proofs(kernel, *, region_shapes=None, align_stores=False, loop_target=None, context=None):
  partition, finish_partition = make_partition_collector()
  broadcast, finish_broadcast = make_broadcast_collector(region_shapes)
  alignment, finish_alignment = (
    make_alignment_collector(kernel) if align_stores else (None, lambda: MappingProxyType({}))
  )
  loop_version, finish_loop_version = make_loop_version_collector(kernel, current(), loop_target)
  writable, unproved = {}, set()

  def observe(statement, scope):
    partition(statement, scope)
    broadcast(statement, scope)
    if alignment is not None:
      alignment(statement, scope)
    if loop_version is not None:
      loop_version(statement, scope)
    stores = statement.stores if isinstance(statement, (I.ElementwiseGroup, I.ReductionGroup)) else (statement,)
    for store in stores:
      if type(store) is I.Store:
        view = store.destination
        if prove_writable_layout(view.shape, view.strides, scope.facts, total=scope.safe):
          writable[id(store)] = store
        else:
          unproved.add(id(store))

  with metadata_queries(context=context):
    walk_lexical_scopes(kernel, observe)
  extents = finish_broadcast()
  return MemoryProofs(
    finish_partition(), extents.proofs, extents.geometry, finish_alignment(), finish_loop_version(),
    MappingProxyType({identity: store for identity, store in writable.items() if identity not in unproved}),
  )


@register_pass("cpu-plan-memory-proofs", stage="cpu-memory", after=("cpu-plan-storage", "cpu-plan-register-programs"))
def plan_memory_proofs(prepared, context):
  loop_versions = context.options.get("cpu_loop_versioning", True)
  if type(loop_versions) is not bool:
    raise TypeError("cpu_loop_versioning must be bool")
  proofs = collect_memory_proofs(
    prepared.vectors.kernel,
    context=context, region_shapes={identity: region.shape for identity, region in prepared.vectors.plans.items()},
    align_stores=context.environment.codegen_target.architecture == "x86",
    loop_target=context.environment.codegen_target if loop_versions else None,
  )
  return replace(
    prepared,
    memory_proof_witness=MemoryProofWitness(
      context.environment.operations, context.environment.codegen_target,
      _metadata(prepared.vectors), tuple(lexical_blocks(prepared.vectors.kernel.body, context).blocks.values()), proofs,
    ),
    partition_proofs=proofs.partitions,
    broadcast_proofs=proofs.broadcasts,
    scalar_geometry=proofs.geometry,
    store_alignment_proofs=proofs.alignment,
    loop_versions=proofs.loop_versions,
    writable_stores=proofs.writable_stores,
  )
