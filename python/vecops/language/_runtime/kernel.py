# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Compiled kernel calls and lazy Torch bridge adaptation."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from ... import _build_session
from ..._dtype import DType as SchemaDType
from ..._dtype import framework_dtype
from ..._operator import DeferredOperator, Operator
from ..._schema import KernelDef
from ..._shape_trace import ConcreteTarget, specialize, tracing, current_metadata_trace
from .._debug.report import InspectionMixin
from ..expr import _TorchTensorSpecialization
from ..template import TemplateFunction
from ..types import TensorType
from .allocation import _allocate
from .binding import _AUTO, _bind_runtime_symbol, _metadata


def _guard_torch_bindings(factory):
  # PyTorch 2.9 guards are evaluated in the calling thread before reusing a
  # captured graph. ContextVar.get cannot itself be traced by Dynamo.
  try:
    from torch._dynamo.guards import install_guard
    from torch._dynamo.source import GlobalSource
    from torch._guards import TracingContext
  except ImportError as error:
    raise RuntimeError("VecOps Torch capture requires Dynamo binding-guard support") from error

  from ..._arm_vector_state import get_vector_state

  context = TracingContext.get()
  snapshots = getattr(context, "_vecops_binding_snapshots", None)
  if snapshots is None:
    snapshots = context._vecops_binding_snapshots = {}
    scope = _build_session.kernel_binding_scope()
    vectors = get_vector_state()

    def install(builder, guard):
      def check(_):
        return (_build_session.kernel_binding_scope() == scope and get_vector_state() == vectors
                and all(probe() == observed for probe, observed in snapshots.items()))

      try:
        add_guard = builder.guard_manager.root.add_lambda_guard
      except AttributeError as error:
        raise RuntimeError("VecOps Torch capture requires Dynamo binding-guard support") from error
      label = ["VecOps JIT binding scope, vector state and factories"]
      try:
        add_guard(check, label)
      except TypeError:
        try:
          add_guard(check, label, None)
        except TypeError as error:
          raise RuntimeError("VecOps Torch capture requires Dynamo binding-guard support") from error

    install_guard(GlobalSource("__name__").make_guard(install))
  probe = getattr(factory, "_binding_snapshot", None)
  if probe is not None and probe not in snapshots:
    snapshots[probe] = probe()


def _trace_torch_binding(factory, specializations):
  _guard_torch_bindings(factory)
  operation, bound = factory(*specializations).explicit_torch_binding()
  namespace, name = operation._schema.name.split("::", 1)
  return namespace, name, bound


_trace_torch_binding._dynamo_marked_constant = True


def torch_tensor_specializations(arguments):
  """Return tensor shape, element strides and dtype for explicit Torch binding.

  Scalar positions yield ``None``. During Torch tracing and for tensor
  subclasses, use normal JIT specialization checks on the metadata.
  """
  import torch

  compiling = torch.compiler.is_compiling()
  if not compiling and tracing(arguments):
    return specialize('operand metadata', torch_tensor_specializations, arguments)
  specs = []
  for argument in arguments:
    if type(argument) is torch.Tensor and not compiling and argument.device.type == 'cpu':
      specs.append(_TorchTensorSpecialization((tuple(argument.shape), argument.stride(), argument.dtype)))
    elif isinstance(argument, torch.Tensor):
      specs.append((tuple(argument.shape), argument.stride(), argument.dtype))
    else:
      specs.append(None)
  return tuple(specs)


def _eager_tensor_guard(arguments):
  """Match ordinary CPU tensor metadata without retaining any input storage."""
  import torch

  from ..._schema_bridge import _tensor_metadata_guard

  return _tensor_metadata_guard(torch, arguments)


def invoke_torch(factory, specializations, arguments, *, tensor_specializations=False):
  """Call an explicit-output Torch kernel, optionally prepending operand metadata.

  With ``tensor_specializations=True``, the factory receives a tuple of operand
  metadata followed by ``specializations``. Eager JIT calls can reuse the exact
  layout binding without reconstructing the tuple. Tracing retains its guarded
  binding path, and tensor subclasses and other layouts use normal lookup.
  """
  import torch

  compiling = torch.compiler.is_compiling()
  if not compiling and (trace := current_metadata_trace.get()) is not None:
    return trace.call(invoke_torch, (factory, specializations, arguments),
                      dict(tensor_specializations=tensor_specializations))
  if not compiling and tracing(arguments):
    deferred = tensor_specializations or tracing(specializations)
    if not deferred:
      kernel = factory(*specializations)
      if isinstance(kernel, CompiledKernel):
        return kernel._symbolic_call(torch, list(arguments))

    # Factory configuration includes immutable DSL objects which are not
    # FX constants. Pass only live operands through the graph. Keep no
    # proxies, state tensors or example layouts in the factory closure.
    from torch.utils._pytree import tree_flatten, tree_unflatten
    leaves, tree = tree_flatten(specializations)
    dynamic = tuple(i for i, x in enumerate(leaves) if isinstance(x, (torch.fx.Proxy, torch.Tensor)))
    constants = tuple(None if i in dynamic else x for i, x in enumerate(leaves))

    def explicit_kernel(values, operands):
      specs = list(constants)
      for i, value in zip(dynamic, values, strict=True):
        specs[i] = value
      return invoke_torch(factory, tree_unflatten(specs, tree), operands,
                          tensor_specializations=tensor_specializations)

    return specialize('tensor specialization' if deferred else 'explicit kernel',
                      explicit_kernel, tuple(leaves[i] for i in dynamic), arguments)
  if tensor_specializations:
    arguments = tuple(arguments)
    if not compiling and (prepared := getattr(factory, "_explicit_tensor_binding", None)) is not None:
      return prepared(specializations, arguments)(*arguments)
    specializations = (torch_tensor_specializations(arguments), *specializations)
  if compiling:
    namespace, name, bound = _trace_torch_binding(factory, specializations)
    operation = getattr(getattr(torch.ops, namespace), name).default
    return operation(*arguments, *bound)
  binding = getattr(factory, "_explicit_binding", None)
  function = binding(specializations) if binding is not None else factory(*specializations).explicit_torch_function()
  return function(*arguments)


@dataclass
class _CompiledCore:
  operator: Operator
  definition: KernelDef
  out_idx: tuple[int, ...]
  specialization_values: dict[str, Any]
  specialization_order: tuple[str, ...]
  cache_digest: str
  registration_digest: str
  torch_wrapper: Any = None

  def torch(self):
    if self.torch_wrapper is None:
      from ..._schema_bridge import register_torch_operator

      self.torch_wrapper = register_torch_operator(
        "vecops_language",
        f"k_{self.registration_digest[:24]}",
        self.operator,
        self.definition._native(),
        compiler=self.operator.compiler,
        spec_order=self.specialization_order,
        source=str(self.operator.source) if self.operator.source is not None else None,
        _separate_cache_roots=True,
      )
    return self.torch_wrapper


class CompiledKernel(InspectionMixin):
  """A bound template instance backed by a cached source-kernel operator."""

  def __init__(self, core: _CompiledCore, template: TemplateFunction) -> None:
    self._core = core
    self.template = template
    self.kernel_def = core.definition
    if template.ir.source is not None:
      self.source = template.ir.source
    self.out_idx = core.out_idx
    self.__signature__ = template.ir.signature
    self._explicit_torch_function = None

  @property
  def operator(self) -> Operator:
    return self._core.operator

  def _ensure_compiler_details(self, *, ir=False):
    operator = self._core.operator
    if isinstance(operator, DeferredOperator):
      operator.native
      if ir:
        operator.lowering.inspect(operator)
        report_owner = operator.lowering.result
        if self is not report_owner:
          self.debug._session = report_owner.debug._session
          self.debug.diagnostics = report_owner.debug.diagnostics

  def __getattr__(self, name):
    if name in ("source", "generated_source", "kernel_ir", "vector_ir", "backend_ir"):
      self._ensure_compiler_details(ir=name.endswith("_ir"))
      operator = self._core.operator
      owner = operator.lowering.result if isinstance(operator, DeferredOperator) else self
      return owner.__dict__.get(name)
    raise AttributeError(name)

  def explicit_torch_function(self):
    """Return a graph-capture-friendly callable for explicit output calls.

    The returned function accepts every template parameter positionally,
    including output tensors.  It bypasses Python argument binding and output
    allocation, which makes the call suitable for hot paths and TorchDynamo
    graphs after template elaboration has selected this specialization.
    """
    if self._explicit_torch_function is None:
      target = self._core.torch()
      specializations = tuple(
        framework_dtype(self._core.specialization_values[name], "torch")
        if self._core.definition.values[name] is SchemaDType
        else self._core.specialization_values[name]
        for name in self._core.specialization_order
      )

      def invoke(*args):
        return target(*args, *specializations)

      self._explicit_torch_function = invoke
    return self._explicit_torch_function

  def explicit_torch_binding(self):
    """Return the raw Torch op and positional specs after bridge preparation."""
    wrapper = self._core.torch()
    if not wrapper._vecops_ready[0]:
      raise RuntimeError(
        "the Torch bridge must be compiled before graph capture; invoke or precompile this kernel once first"
      )
    specializations = tuple(
      framework_dtype(self._core.specialization_values[name], "torch")
      if self._core.definition.values[name] is SchemaDType
      else self._core.specialization_values[name]
      for name in self._core.specialization_order
    )
    return wrapper._vecops_torch_op_holder[0], specializations

  def _arguments(self, args, kwargs):
    parameters = tuple(self.template.ir.signature.parameters.values())

    def bind(compact_outputs: bool):
      remaining = dict(kwargs)
      ordered = [_AUTO] * len(parameters)
      position = 0
      for index, parameter in enumerate(parameters):
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
          continue
        if compact_outputs and index in self.out_idx:
          continue
        if position < len(args):
          if parameter.name in remaining:
            raise TypeError(f"multiple values for kernel argument {parameter.name!r}")
          ordered[index] = args[position]
          position += 1
      if position != len(args):
        raise TypeError(f"kernel expected at most {position} positional arguments")
      for index, parameter in enumerate(parameters):
        if parameter.name in remaining:
          if ordered[index] is not _AUTO:
            raise TypeError(f"multiple values for kernel argument {parameter.name!r}")
          ordered[index] = remaining.pop(parameter.name)
        elif ordered[index] is _AUTO and index not in self.out_idx:
          if parameter.default is not inspect.Parameter.empty:
            ordered[index] = parameter.default
          else:
            raise TypeError(f"missing required kernel argument {parameter.name!r}")
      if remaining:
        raise TypeError(f"unexpected kernel argument {next(iter(remaining))!r}")
      return ordered

    try:
      return bind(False)
    except TypeError as explicit_error:
      if not self.out_idx:
        raise
      try:
        return bind(True)
      except TypeError:
        raise explicit_error

  def _materialize_outputs(self, ordered):
    annotations = self.template.ir.annotations
    parameters = tuple(self.template.ir.signature.parameters.values())
    environment: dict[str, int] = {}
    reference = None
    inferred_dtype = None
    for parameter, value in zip(parameters, ordered):
      if value is _AUTO or value is None:
        continue
      annotation = annotations.get(parameter.name, parameter.annotation)
      if not isinstance(annotation, TensorType):
        continue
      metadata = _metadata(value)
      if metadata is None:
        continue
      shape, strides, dtype, _ = metadata
      if reference is None:
        reference = value
        inferred_dtype = dtype
      if len(shape) != len(annotation.shape) or len(strides) != len(annotation.concrete_strides):
        raise ValueError(f"tensor {parameter.name!r} has the wrong rank")
      for declared, observed in zip(annotation.shape, shape):
        _bind_runtime_symbol(declared, observed, environment)
      for declared, observed in zip(annotation.concrete_strides, strides):
        _bind_runtime_symbol(declared, observed, environment)
    for index in self.out_idx:
      if ordered[index] is _AUTO or ordered[index] is None:
        parameter = parameters[index]
        annotation = annotations[parameter.name]
        ordered[index] = _allocate(annotation, environment, reference, inferred_dtype)
    return ordered

  def _symbolic_call(self, torch, ordered):
    """Derive outputs from declared symbols without reading example sizes."""
    from ..expr import Dynamic
    from .binding import _evaluate

    annotations = self.template.ir.annotations
    names = tuple(self.template.ir.signature.parameters)
    environment = {}
    reference = None
    for name, value in zip(names, ordered, strict=True):
      tensor = annotations.get(name)
      if not isinstance(tensor, TensorType) or not isinstance(value, torch.fx.Proxy):
        continue
      if reference is None:
        reference = value
      for axis, dim in enumerate(tensor.shape):
        if isinstance(dim, Dynamic) and dim.name:
          environment.setdefault(dim.name, value.size(axis))
    for index in self.out_idx:
      if ordered[index] is not _AUTO and ordered[index] is not None:
        continue
      tensor = annotations[names[index]]
      if reference is None:
        raise ConcreteTarget("native output placement")
      try:
        shape = tuple(_evaluate(dim, environment) for dim in tensor.shape)
        strides = tuple(_evaluate(dim, environment) for dim in tensor.concrete_strides)
      except ValueError as error:
        raise ConcreteTarget("native output shape") from error
      options = {} if tensor.dtype is None else {"dtype": framework_dtype(tensor.dtype, "torch")}
      ordered[index] = reference.new_empty_strided(shape, strides, **options)
    wrapper = self._core.torch()
    if not wrapper._vecops_ready[0]:
      wrapper._vecops_prepare()
    operation, specs = self.explicit_torch_binding()
    operation(*ordered, *specs)
    outputs = tuple(ordered[index] for index in self.out_idx)
    return outputs[0] if len(outputs) == 1 else outputs or None

  def __call__(self, *args, **kwargs):
    torch = __import__("sys").modules.get("torch")
    if torch is not None and tracing((args, kwargs)):
      return self._symbolic_call(torch, self._arguments(args, kwargs))
    ordered = self._materialize_outputs(self._arguments(args, kwargs))
    use_torch = torch is not None and any(isinstance(value, torch.Tensor) for value in ordered)
    target = self._core.torch() if use_torch else self._core.operator
    specializations = self._core.specialization_values
    if use_torch:
      specializations = {
        name: framework_dtype(value, "torch") if self._core.definition.values[name] is SchemaDType else value
        for name, value in specializations.items()
      }
    try:
      target(*ordered, **specializations)
    except Exception as error:
      error.debug_info = self.debug
      raise
    outputs = tuple(ordered[index] for index in self.out_idx)
    if not outputs:
      return None
    return outputs[0] if len(outputs) == 1 else outputs

  def compile_for(self, *args, **kwargs) -> None:
    ordered = self._materialize_outputs(self._arguments(args, kwargs))
    try:
      self._core.operator.compile_for(*ordered, **self._core.specialization_values)
    except Exception as error:
      error.debug_info = self.debug
      raise
