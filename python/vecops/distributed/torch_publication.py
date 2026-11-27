# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: MIT
"""Publish Torch leaves while keeping their shared storage and view contract."""
from dataclasses import dataclass

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


@dataclass(frozen=True)
class _TensorView:
  storage: int
  dtype: torch.dtype
  offset: int
  shape: tuple[int, ...]
  strides: tuple[int, ...]


def _storage_table(value):
  leaves, spec = tree_flatten(value)
  storage_indices = {}
  storages, views = [], []
  for leaf in leaves:
    if not isinstance(leaf, torch.Tensor):
      views.append(leaf)
      continue
    if (leaf.device.type != 'cpu' or leaf.layout != torch.strided or leaf.requires_grad
        or leaf.is_quantized or leaf.is_conj() or leaf.is_neg()):
      raise ValueError('published preparation tensors must be plain CPU tensors without gradients')
    storage = leaf.untyped_storage()
    index = storage_indices.get(storage._cdata)
    if index is None:
      index = storage_indices[storage._cdata] = len(storages)
      storages.append(torch.empty(0, dtype=torch.uint8, device='cpu').set_(
          storage, 0, (storage.nbytes(),), (1,)))
    views.append(_TensorView(index, leaf.dtype, leaf.storage_offset(),
                            tuple(leaf.shape), tuple(leaf.stride())))
  return (spec, views), storages


def _from_storage_table(table, storages):
  spec, views = table
  leaves = [
      torch.empty(0, dtype=view.dtype, device='cpu').set_(
          storages[view.storage].untyped_storage(), view.offset, view.shape, view.strides)
      if isinstance(view, _TensorView) else view for view in views
  ]
  return tree_unflatten(leaves, spec)


def publish_readonly_tree(value, *, is_source, src, broadcast_metadata, publish_readonly_tensors,
                          preferred_pool=None, private_copy=False, private_tensors=(),
                          published_sources=None):
  """Publish one storage per root and exchange the view table as control data."""
  table = storages = error = private_indices = None
  if is_source:
    try:
      table, storages = _storage_table(value)
      selected = {t.untyped_storage()._cdata for t in private_tensors}
      private_indices = tuple(i for i, t in enumerate(storages)
                              if t.untyped_storage()._cdata in selected)
    except ValueError as exc:
      error = str(exc)
  table, error, private_indices = broadcast_metadata([table, error, private_indices])
  if error is not None:
    raise ValueError(error)
  placements = []
  options = {}
  if published_sources is not None and not private_copy:
    # Older vecops installations can still publish, with unknown placement.
    from inspect import signature
    if 'placements' in signature(publish_readonly_tensors).parameters:
      options['placements'] = placements
  mappings = publish_readonly_tensors(
      storages, src=src, preferred_pool=preferred_pool, **options)
  if options:
    for index, (storage, placement) in enumerate(zip(mappings, placements, strict=True)):
      if index not in private_indices:
        published_sources[storage.untyped_storage()._cdata] = placement
  if private_copy or private_indices:
    mappings = [storage.clone() if private_copy or i in private_indices else storage
                for i, storage in enumerate(mappings)]
  return _from_storage_table(table, mappings)
