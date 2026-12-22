# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Equal-shard collectives with shape proofs on the exported, packed operands."""
from hashlib import sha256

import torch
import torch.distributed as dist


def transfer(tensor, group, source, target=None):
  if type(source) is not int or target is not None and type(target) is not int:
    raise ValueError('collective axes must be integers')
  world = dist.get_world_size(group)
  name = dist.distributed_c10d._get_process_group_name(group)
  tensor.tracer.groups.setdefault(name, (group, []))[1].append((source, target))
  ops = torch.ops._c10d_functional
  if target is None:
    packed = tensor.movedim(source, 0).contiguous()
    result = ops.all_gather_into_tensor.default(packed, world, name)
    return ops.wait_tensor.default(result).movedim(0, source).contiguous()
  local = tensor.size(target) // world
  sizes = [local] * world
  packed = tensor.movedim(target, 0).contiguous()
  result = ops.all_to_all_single.default(packed, sizes, sizes, name)
  blocks = ops.wait_tensor.default(result).unflatten(0, (world, local))
  # The extra leading world dimension shifts forward but not reverse indices.
  gather = source if source >= 0 else source - 1
  shard = target + 1 if target >= 0 else target
  return blocks.movedim(1, shard).movedim(0, gather).flatten(gather, gather + 1).contiguous()


def prove(module, groups, axes):
  """Only transfer counts derived from input axes. Never read example sizes."""
  import sympy
  from ..graph._shape_facts import ShapeFacts, literal, symbol_key

  nodes = tuple(module.graph.nodes)
  inputs = [n.meta['val'] for n in nodes if n.op == 'placeholder']
  roots, facts = {}, ShapeFacts()
  for i, axis, low, high, factor, *_ in axes:
    dim = inputs[i].shape[axis]
    if not isinstance(dim, torch.SymInt):
      raise ValueError(f'export specialized input {i} axis {axis}')
    facts.bind(dim, -(-max(low, 0) // factor) * factor, high // factor * factor, factor)
    base = symbol_key(dim) / factor
    if isinstance(base, sympy.Symbol):
      roots.setdefault(base, (i, axis, factor))
  plans = {}
  ops = torch.ops._c10d_functional
  for name, (group, transfers) in groups.items():
    signatures, used = [], set()
    for node in nodes:
      if node.target not in (ops.all_gather_into_tensor.default, ops.all_to_all_single.default):
        continue
      if node.args[-1] != name:
        continue
      if len(signatures) >= len(transfers):
        raise ValueError('untracked dynamic collective')
      source, target = transfers[len(signatures)]
      operand = node.args[0].meta['val']
      rank = operand.ndim
      if target is not None:
        first = operand.shape[0]
        fact = facts.infer(symbol_key(first)) if isinstance(first, torch.SymInt) else literal(first)
        if source % rank == target % rank or fact is None or not fact.multiple_of(dist.get_world_size(group)):
          raise ValueError('reshard requires distinct axes and an evenly divisible target axis')
      if (target is None) != (node.target == ops.all_gather_into_tensor.default):
        raise ValueError('collective order changed during export')
      shape = []
      for dim in operand.shape:
        if not isinstance(dim, torch.SymInt):
          shape.append(int(dim))
          continue
        expr = symbol_key(dim)
        if not expr.free_symbols <= roots.keys():
          raise ValueError('data-dependent collective extent cannot be verified before communication')
        # Stable across processes even when export assigned different symbol IDs.
        used.update(roots[s] for s in expr.free_symbols)
        names = {s: sympy.Symbol('input_%d_%d_%d' % roots[s]) for s in expr.free_symbols}
        shape.append(str(expr.xreplace(names)))
      signatures.append((source, target, str(operand.dtype), shape))
    if len(signatures) != len(transfers):
      raise ValueError('collective removed during export')
    plans[name] = group, sha256(repr(signatures).encode()).digest(), tuple(sorted(used))
  return plans


def agree(groups, inputs):
  """A failed local guard still participates in every known group ballot."""
  failed = inputs is None
  for name, (group, signature, roots) in groups.items():
    if dist.distributed_c10d._resolve_process_group(name) is not group:
      raise RuntimeError('dynamic collective group was replaced')
    digest = bytes(32)
    if inputs is not None:
      sizes = tuple(inputs[i].shape[axis] for i, axis, _ in roots)
      digest = sha256(signature + repr(sizes).encode()).digest()
    cookie = torch.tensor(list(digest), dtype=torch.uint8)
    ballots = torch.empty((dist.get_world_size(group), cookie.numel()), dtype=cookie.dtype)
    dist.all_gather_into_tensor(ballots.view(-1), cookie, group=group)
    failed |= not torch.equal(ballots, cookie.expand_as(ballots))
  if failed and inputs is not None:
    raise ValueError('peer collective tensor extents, dtypes or input guards disagree')
