# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Named dimensions shared by tensor trees, compiled calls and distributed sessions."""
from dataclasses import astuple, dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class FamilySignature:
  """A reusable structural key plus the current point in its dynamic domain."""
  spec: object
  layout: tuple
  partition: object
  extents: tuple = field(compare=False, hash=False)

  def image_key(self):
    from torch.utils._pytree import treespec_dumps
    return (self.partition, treespec_dumps(self.spec),
            [([n if type(n) is int else astuple(n) for n in shape], order,
              str(dtype), str(device), grad)
             for shape, order, dtype, device, grad in self.layout])


class ShapeDomain:
  """Map tensor paths (one key or a tuple of keys) to constrained dimensions."""

  def __init__(self, shapes, *, relations=None):
    from .compiled import Dim
    from vecops.language import Dynamic, any as anonymous
    symbols, unnamed, paths = {}, {}, {}
    reserved = {d.name for group in shapes.values() for d in group.values()
                if isinstance(d, (Dynamic, Dim)) and d.name}
    for name, axes in shapes.items():
      path = name if isinstance(name, tuple) else (name,)
      if not path or path in paths or not all(type(p) in (str, int) for p in path):
        raise ValueError(f'invalid or repeated dynamic tensor path {name!r}')
      normalized = {}
      for axis, dim in axes.items():
        if isinstance(dim, Dynamic):
          label = dim.name
          if not label:
            label = f'_axis_{len(reserved)}'
            while label in reserved:
              label += '_'
            reserved.add(label)
            if dim is not anonymous:
              label = unnamed.setdefault(id(dim), label)
          dim = Dim(label, min=dim.lower, max=dim.upper, alignment=dim.alignment)
        if type(axis) is not int or axis < 0 or not isinstance(dim, Dim):
          raise ValueError(f'{name} requires nonnegative axes bound to Dim objects')
        if symbols.setdefault(dim.name, dim) != dim:
          raise ValueError(f'inconsistent bounds for {dim.name}')
        normalized[axis] = dim
      paths[path] = MappingProxyType(normalized)
    self.paths = MappingProxyType(paths)
    self.symbols = MappingProxyType(symbols)

    self._relations = None if relations is None else self.compile(relations)
    if self._relations and any(k not in symbols for k, _ in self._relations.outputs):
      raise ValueError('shape relation must constrain a declared dimension')

  def compile(self, expressions):
    """Compile a mapping of output names to integer expressions once."""
    from ._shape_program import Builder
    builder = Builder(self.symbols)
    return builder.compile(expressions(MappingProxyType(builder.inputs)))

  def validate(self, sizes):
    if self._relations:
      for name, expected in self._relations(sizes).items():
        if sizes[name] != expected:
          raise ValueError(f'{name}={sizes[name]} violates shape relation, expected {expected}')

  def bind(self, tree):
    """Return the ordered live extents after checking bounds and equality."""
    values = {}
    for path, axes in self.paths.items():
      value = tree
      try:
        for key in path:
          value = value[key]
        shape = value.shape
      except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f'missing tensor at {path}') from error
      self.bind_tensor(path, shape, axes, values)
    self.validate(values)
    return dict(sorted(values.items()))

  @staticmethod
  def bind_tensor(path, shape, axes, values):
    for axis, dim in axes.items():
      if axis >= len(shape):
        raise ValueError(f'{path} axis {axis} exceeds its rank')
      n = shape[axis]
      if type(n) is not int or not dim.accepts(n) or values.setdefault(dim.name, n) != n:
        raise ValueError(f'{path}[{axis}]={n} violates {dim}')

  def capacities(self, tree):
    return {k: self.symbols[k].specialize(v).last for k, v in self.bind(tree).items()}

  def family_key(self, tree, *, dynamic=None, partition=None):
    """Key a dense non-aliasing tensor tree, optionally fixing some axes."""
    from torch.utils._pytree import tree_flatten_with_path
    from ._dynamic import _layout
    sizes = self.bind(tree)
    leaves, spec = tree_flatten_with_path(tree)
    signature, storages = [], set()
    for path, tensor in leaves:
      if not hasattr(tensor, 'untyped_storage') or tensor.storage_offset():
        return None
      order = _layout(tensor)
      storage = tensor.untyped_storage()
      if order is None or storage._cdata in storages or storage.nbytes() != tensor.numel()*tensor.element_size():
        return None
      storages.add(storage._cdata)
      axes = self.paths.get(tuple(getattr(k, 'key', getattr(k, 'idx', None)) for k in path), {})
      dims = tuple(axes[i] if i in axes and (dynamic is None or axes[i].name in dynamic) else n
                   for i, n in enumerate(tensor.shape))
      signature.append((dims, order, tensor.dtype, tensor.device, tensor.requires_grad))
    return FamilySignature(spec, tuple(signature), partition, tuple(sorted(sizes.items())))
