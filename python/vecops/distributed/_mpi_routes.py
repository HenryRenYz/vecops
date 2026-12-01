# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold MPI graph route agreement over the participants' launch records."""
from .mpi import BACKEND


def describe(execution, *, outputs, inputs, kind, name, out_splits, in_splits, direct):
  """Describe one native graph launch and its optional fixed-count operand."""
  import torch.distributed as dist

  if not dist.is_initialized():
    return None
  group = dist.distributed_c10d._resolve_process_group(name)
  if str(dist.get_backend(group)).lower() != BACKEND:
    return None
  candidate = None
  if kind == 'all_to_all_single' and direct and len(outputs) == len(inputs) == 1:
    source = execution.tensors[inputs[0].id]
    destination = execution.tensors[outputs[0].id]
    inp, out = source.metadata, destination.metadata
    peers = dist.get_world_size(group)
    size = inp.logical_bytes
    if (source.storage_id != destination.storage_id and inp.dtype == out.dtype
        and type(size) is int and type(out.logical_bytes) is int and size == out.logical_bytes
        and size % peers == 0 and 0 < size // peers <= (1 << 31) - 1
        and _equal_splits(inp.shape, in_splits, peers)
        and _equal_splits(out.shape, out_splits, peers)):
      candidate = (str(inp.dtype), size // peers)
  return group, kind, candidate


def _equal_splits(shape, splits, peers):
  if not shape or type(shape[0]) is not int or shape[0] % peers:
    return False
  return (not splits or len(splits) == peers
          and all(part == shape[0] // peers for part in splits))


def prepare(plans, describers):
  """Exchange ordered launch records once per group, before replay.

  A candidate signature compares the wire dtype and byte count on every rank.
  Agree on the complete ordered launch sequence before matching individual
  sites. This also covers graphs restored from a rank-local metadata cache.
  """
  from collections import defaultdict
  import torch.distributed as dist

  sites = defaultdict(list)
  selections = [{} for _ in plans]
  for index, plan in enumerate(plans):
    for ordinal, instruction in enumerate(plan.capture._torch_replay_tape.instructions):
      describe = describers.get(instruction.function._schema.name)
      description = describe(plan.execution, instruction.arguments) if describe else None
      if description is not None:
        group, kind, candidate = description
        sites[group].append((index, ordinal, (plan.capture.name, kind), candidate))
  # A common order also handles process groups with overlapping membership.
  group_name = dist.distributed_c10d._get_process_group_name
  for group in sorted(sites, key=group_name):
    records = sites[group]
    local = tuple((site, candidate) for _, _, site, candidate in records)
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, local, group=group)
    order = tuple(site for site, _ in local)
    if any(tuple(site for site, _ in peer) != order for peer in gathered):
      continue
    for slot, (index, ordinal, _, candidate) in enumerate(records):
      if candidate is not None and all(peer[slot][1] == candidate for peer in gathered):
        selections[index][ordinal] = candidate[1]
  return selections
