# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Address-free state identities for prepared graph templates."""
import torch


class UnsupportedState(ValueError):
  pass


def state_alias_contract(model, args=()):
  """Logical state/input aliases, stable across disjoint arena relocation.

  Neither absolute addresses nor a shared arena's StorageImpl identity belong
  in a persistent model key. Only object sharing and overlapping logical byte
  spans matter; offsets are relative to each connected overlap component.
  """
  from torch.utils._pytree import tree_flatten
  tensors={**{'parameter:'+k:v for k,v in model.named_parameters(remove_duplicate=False)},
           **{'buffer:'+k:v for k,v in model.named_buffers(remove_duplicate=False)}}
  tensors.update({'input:'+str(i):v for i,v in enumerate(tree_flatten(args)[0])
                  if isinstance(v,torch.Tensor)})
  objects={};groups={}
  for name,tensor in tensors.items():
    objects.setdefault(id(tensor),[]).append(name)
    if tensor.layout != torch.strided:
      raise UnsupportedState('state alias contract requires strided tensors')
    elements = tensor.numel()
    if not elements:
      continue
    storage = tensor.untyped_storage()
    item_size = tensor.element_size()
    offset = tensor.storage_offset() * item_size
    # Standard contiguous tensors span exactly numel elements, even if a
    # size-one dimension has an unusual stride. Read explicit strides for
    # tensor subclasses and non-contiguous views.
    if type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.is_contiguous():
      span = elements * item_size
    else:
      span = (1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))) * item_size
    device = tensor.device
    if device.type == 'meta':
      key = str(device), storage._cdata
      low = offset
    else:
      key = str(device), None
      low = storage.data_ptr() + offset
    high = low + span
    groups.setdefault(key,[]).append((low,high,name))
  overlaps=[]
  for rows in groups.values():
    component=[];begin=end=0
    def flush():
      if len(component)>1:
        overlaps.append(sorted((name,low-begin,high-begin)for low,high,name in component))
    for low,high,name in sorted(rows):
      if component and low>=end:flush();component=[]
      if not component:begin=low
      component.append((low,high,name));end=max(end,high)
    flush()
  return dict(objects=sorted(sorted(names)for names in objects.values()if len(names)>1),
              overlaps=sorted(overlaps))


def memory_resource_contract(runtime=None):
  """Compact stable resources and limits for capture cache keys."""
  from vecops.memory import current_runtime
  runtime = current_runtime() if runtime is None else runtime
  if runtime is None:
    return None
  fingerprint = getattr(runtime, 'contract_fingerprint', None)
  if fingerprint is None:
    return runtime.contract()
  return ('vecops-resource-contract-v1', fingerprint())
