# SPDX-FileCopyrightText: 2026 HenryRenYz and af3-torchneo contributors
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Address-free state identities for prepared graph templates."""
import torch
from itertools import chain


class UnsupportedState(ValueError):
  pass


def named_tensor_state(module):
  """Yield each parameter, buffer and direct Tensor attribute by binding path."""
  # Preserve custom enumeration. Standard nn.Module uses the same ordered
  # registration tree for all three inventories, including shared children.
  standard = all(
      getattr(getattr(module, name, None), '__func__', None) is getattr(torch.nn.Module, name)
      for name in ('named_parameters', 'named_buffers', 'named_modules', '_named_members')
  )
  if standard:
    modules = tuple((f'{name}.' if name else '', child)
                    for name, child in module.named_modules(remove_duplicate=False))
    for kind, registrations in (('parameter', '_parameters'), ('buffer', '_buffers')):
      for prefix, child in modules:
        for name, value in getattr(child, registrations).items():
          if value is not None:
            yield kind, prefix + name, value
  else:
    yield from (('parameter', name, value) for name, value in module.named_parameters(remove_duplicate=False))
    yield from (('buffer', name, value) for name, value in module.named_buffers(remove_duplicate=False))
    if not hasattr(module, 'named_modules'):
      return
    modules = ((f'{name}.' if name else '', child)
               for name, child in module.named_modules(remove_duplicate=False))
  for prefix, child in modules:
    for attribute, value in vars(child).items():
      if isinstance(value, torch.Tensor):
        yield 'attribute', prefix + attribute, value


def state_alias_contract(model, args=(), *, inventory=None):
  """Logical state/input aliases, stable across disjoint arena relocation.

  Neither absolute addresses nor a shared arena's StorageImpl identity belong
  in a persistent model key. Only object sharing and overlapping logical byte
  spans matter; offsets are relative to each connected overlap component.
  """
  if inventory is None:
    tensors = (('parameter:'+k, v) for k,v in model.named_parameters(remove_duplicate=False))
    buffers = (('buffer:'+k, v) for k,v in model.named_buffers(remove_duplicate=False))
    tensors = chain(tensors, buffers)
  else:
    tensors = ((kind+':'+name, value) for kind,name,value in inventory if kind != 'attribute')
  return StateAliasObservation(tensors).contract(args)


class StateAliasObservation:
  """Observe model tensors once for model-only and model-plus-input contracts."""

  def __init__(self, tensors):
    self.objects, self.groups = self._observe(tensors)

  @staticmethod
  def _observe(tensors):
    objects={};groups={}
    for name,tensor in tensors:
      objects.setdefault(id(tensor),[]).append(name)
      if tensor.layout != torch.strided:
        raise UnsupportedState('state alias contract requires strided tensors')
      elements = tensor.numel()
      if not elements:
        continue
      storage = tensor.untyped_storage()
      item_size = tensor.element_size()
      offset = tensor.storage_offset() * item_size
      # Read explicit strides for tensor subclasses and non-contiguous views.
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
      groups.setdefault(key,[]).append((low,low+span,name))
    return objects, groups

  def contract(self, args=()):
    from torch.utils._pytree import tree_flatten
    objects, groups = self.objects, self.groups
    if args:
      inputs = (('input:'+str(i), v) for i,v in enumerate(tree_flatten(args)[0])
                if isinstance(v,torch.Tensor))
      input_objects, input_groups = self._observe(inputs)
      objects = {key: values + input_objects.pop(key, [])
                 for key, values in objects.items()} | input_objects
      groups = {key: values + input_groups.pop(key, [])
                for key, values in groups.items()} | input_groups
    return self._contract(objects, groups)

  @staticmethod
  def _contract(objects, groups):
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


def tensor_contract(tensor):
  """Guard the address-independent part of a strided tensor binding."""
  if tensor.layout != torch.strided:
    raise UnsupportedState('graph inputs must be strided')
  return (type(tensor), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype,
          tensor.device, tensor.storage_offset(), tensor.untyped_storage().nbytes(),
          tensor.requires_grad, tensor.is_conj(), tensor.is_neg())


def input_contract(args, *, state=()):
  """Value guard for constants, layout and physical alias guard for tensors.

  No input storage, data pointer or example tensor escapes this observation.
  """
  from torch.utils._pytree import tree_flatten
  leaves, spec = tree_flatten(args)
  bindings = []
  storages = {}
  for value in leaves:
    if isinstance(value, torch.Tensor):
      group = storages.setdefault(value.untyped_storage()._cdata, len(storages))
      bindings.append((tensor_contract(value), group))
    elif value is None or type(value) in (int, float, bool, str, bytes, torch.device, torch.dtype):
      bindings.append((type(value), repr(value)))
    else:
      raise UnsupportedState(f'unsupported graph input {type(value).__qualname__}')
  return spec, tuple(bindings), StateAliasObservation(state).contract((args,))


def tensor_bindings(inventory):
  """Guard *live* state after relocation. Inference tensors must be immutable."""
  for kind, name, tensor in inventory:
    storage = tensor.untyped_storage()
    yield (kind, name, id(tensor), storage._cdata, storage.data_ptr(),
           None if tensor.is_inference() else tensor._version, tensor_contract(tensor))


class LiveTensorGuard:
  """One immutable model inventory with an interval index for input checks."""

  def __init__(self, inventory):
    self.bindings = tuple(tensor_bindings(inventory))
    self.ranges = {}
    for _, _, tensor in inventory:
      storage = tensor.untyped_storage()
      start = storage.data_ptr()
      if start and storage.nbytes():
        self.ranges.setdefault(tensor.device, []).append((start, start + storage.nbytes()))
    for device, spans in self.ranges.items():
      merged = []
      for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
          merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
          merged.append((start, end))
      self.ranges[device] = merged

  def matches(self, inventory):
    from itertools import zip_longest
    return all(old == new for old, new in zip_longest(self.bindings, tensor_bindings(inventory)))

  def overlaps(self, example):
    from bisect import bisect_left
    from torch.utils._pytree import tree_leaves
    for value in tree_leaves(example):
      if not isinstance(value, torch.Tensor):
        continue
      storage = value.untyped_storage()
      start = storage.data_ptr()
      if start and storage.nbytes():
        spans = self.ranges.get(value.device, ())
        i = bisect_left(spans, (start + storage.nbytes(),))
        if i and spans[i - 1][1] > start:
          return True
    return False
