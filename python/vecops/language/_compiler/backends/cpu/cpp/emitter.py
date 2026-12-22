# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""C++ emission: emitter."""

from __future__ import annotations

import re
from dataclasses import replace

from ..... import _dtype as DT
from .....expr import Dynamic
from .....types import TensorType
from .... import ir as I
from ....analysis.facts import abi_metadata_aliases, abi_metadata_constants
from ....ir.traversal import nodes
from ....operations import use_catalog
from ..capabilities import CPP_TYPES
from .collectives import CollectiveEmitter
from .control import ControlEmitter
from .conversion import ConversionEmitter
from .expressions import ExpressionsEmitter
from .grid import GridEmitter
from .hardware import HardwareEmitter
from .memory import STREAM_STORE_SUPPORT, MemoryEmitter
from .packed_memory import PackedMemoryEmitter
from .primitives import PrimitivesEmitter
from .printing import PrintEmitter
from .register_intrinsics import RegisterIntrinsicsEmitter
from .registers import RegistersEmitter
from .state import StateEmitter
from .support import _PREAMBLE, _SME_MATH_POLICY
from .transpose import TransposeEmitter
from .vectors import VectorsEmitter
from .workspace import WorkspaceEmitter


class CPUEmitter(
  ExpressionsEmitter,
  ConversionEmitter,
  MemoryEmitter,
  VectorsEmitter,
  ControlEmitter,
  TransposeEmitter,
  HardwareEmitter,
  PackedMemoryEmitter,
  GridEmitter,
  StateEmitter,
  PrimitivesEmitter,
  CollectiveEmitter,
  PrintEmitter,
  RegistersEmitter,
  RegisterIntrinsicsEmitter,
  WorkspaceEmitter,
):
  def __init__(self, prepared):
    self.prepared = prepared
    self.environment = prepared.vectors.manager.options["_compiler_environment"]
    vector_ir = prepared.vectors
    self.vector_ir = vector_ir
    self.emitted_regions = []
    self.ir = vector_ir.kernel
    self.abi_metadata_constants = abi_metadata_constants(self.ir)
    self.abi_metadata_aliases = abi_metadata_aliases(self.ir)
    self.lines = []
    self.indent = 0
    self.counter = 0
    self.invariant_alias_predicates = {}
    self.serial_guard_depth = 0
    self.active_loop_versions = set()
    self.chunk_cache = {}
    self.allocated = set()
    self.tag_dtypes = {}
    self.fixed_tag_lanes = {}
    self.tag_geometry = {}
    self.active_loads = {}
    self.packed_valid = set()
    self.packed_backings = {}
    for node in nodes(self.ir.body):
      if isinstance(node, I.Expr) and node.op == "packed_load" and node.args:
        self.packed_backings.setdefault(id(node.args[0]), []).append(node.data)
    self.snapshots = {}
    self.snapshot_owners = {}
    self.snapshot_base_pointers = {}
    self.storage_views = {}
    # Only ABI tensor descriptors are immutable for the invocation. Scratch
    # Buffer addresses can change on resize and must never enter these maps.
    self.parameter_metadata = {}
    self.parameter_pointers = {}
    self.materialized = {}
    self.reduction_materialized = {}
    self.hardware_scope = None
    self.serial_amx_tiles = None
    self.amx_configuration_ids = {}
    self.hardware_scalar_bindings = {}
    # Only singly defined, immutable geometry may be reconstructed across
    # an outlined architectural owner. Runtime metadata stays snapshotted.
    self.hardware_geometry_definitions = prepared.immutable_geometry
    self.uses_streaming_math_policy = False
    self.preserve_bf16_dot_subnormals = vector_ir.manager.options.get("cpu_preserve_bf16_dot_subnormals", False)
    if type(self.preserve_bf16_dot_subnormals) is not bool:
      raise TypeError("cpu_preserve_bf16_dot_subnormals must be bool")
    self.buffer_declarations = {}
    storage = prepared.storage
    self.referenced_storage = getattr(storage, "referenced", None)
    self.branch_buffer_scopes = storage.scopes if storage is not None else {}
    self.scratch_slots = storage.slots if storage is not None else {}
    self.init_scratch()
    self.active_buffer_branches = {}
    self.parallel_depth = 0
    self.grid_root_aliases = {}
    self.grid_program_unit = None
    # Identity-indexed emission caches also see transient panel/proxy Exprs.
    # Hold strong references until emission ends: CPython can otherwise reuse
    # an id and attach another ISA branch's out-of-scope scratch/coordinates.
    self.expression_lifetimes = {}
    self.uses_executor = any(
      (isinstance(s, I.Grid) and not self.grid_serial_only(s)) or isinstance(s, I.Team)
      for s in nodes(self.ir.body, skip=(I.Expr, I.View))
    )
    self.uses_worker_capacity = any(
      isinstance(s, I.Expr) and s.op == "worker_capacity" for s in nodes(self.ir.body)
    )

  def retain_expression(self, value):
    self.expression_lifetimes[id(value)] = value
    return value

  def value_capture(self, *statements):
    """Print immediate captures of the immutable bindings in a callback plan."""
    values = ["&"]
    if self.hardware_scope is None and not self.hardware_scalar_bindings:
      for statement in statements:
        plan = self.prepared.private_captures.get(id(statement))
        if plan is None:
          continue
        values.extend(plan.scalars)
        values.extend(self.parameter_metadata[name] for name in plan.metadata if name in self.parameter_metadata)
        values.extend(self.parameter_pointers[name] for name in plan.pointers if name in self.parameter_pointers)
        values.extend(self.snapshots[id(read)][1] for read in plan.snapshot_reads if id(read) in self.snapshots)
    return ", ".join(dict.fromkeys(values))

  def vector_size(self, tag):
    """Constant captured lanes without binding Vec to a fixed-width type."""
    streaming = self.hardware_scope is not None and self.hardware_scope[0] == "sme"
    domain = ", true" if streaming else ""
    return f"vecops_dsl::vector_size<{tag}{domain}>({tag}{{}})"

  def allocate_buffer(self, dtype, name, shape, *, statement=None):
    # Invocation-local scratch reuse across serial loops, never process/global
    # state. Each textual allocation site has its own independently sized slot.
    owner = self.active_buffer_branches.get(self.branch_buffer_scopes.get(name))
    slot = self.scratch_slots.get(name, name)
    if owner is None:
      declarations, indent = self.buffer_declarations, 1
    else:
      indent, declarations = owner
    capacity = None
    checked = True
    if statement is not None:
      plan = self.prepared.storage
      planned = plan.scratch.get(id(statement)) if plan is not None else self.scratch_geometry.allocation(statement)
      if planned is None:
        raise TypeError(f"scratch site {name!r} has no metadata-only capacity bound")
      capacity, checked = planned.shape, planned.checked
    binding = self.scratch_binding(slot, dtype, shape, slot=slot, capacity=capacity)
    declarations.setdefault(slot, f"{'  ' * indent}{binding}")
    if slot != name:
      declarations[name] = f"{'  ' * indent}auto& {name} = {slot}; /* nonoverlapping scratch lifetimes */"
    if checked:
      self.check_scratch(name, shape)

  def branch_block(self, block):
    """Construct branch-private descriptors only when that branch executes."""
    insertion = len(self.lines)
    declarations = {}
    key = id(block)
    previous = self.active_buffer_branches.get(key)
    self.active_buffer_branches[key] = self.indent, declarations
    self.block(block)
    self.lines[insertion:insertion] = list(declarations.values())
    if previous is None:
      del self.active_buffer_branches[key]
    else:
      self.active_buffer_branches[key] = previous

  def unique(self, prefix="v"):
    self.counter += 1
    return f"dsl_c_{prefix}_{self.counter}"

  def line(self, text):
    self.lines.append("  " * self.indent + text)

  def opening(self, text):
    self.line(text + " {")
    self.indent += 1

  def opening_hardware_owner(self, kind, session, callback):
    """Own architectural state and select its translation-unit call policy.

    ISA availability alone does not imply execution in streaming mode. Only
    an emitted SME owner requires vector-only exceptional helpers inline.
    Select the policy before any includes, including optional debug headers.
    """
    if kind == "sme":
      self.uses_streaming_math_policy = True
    self.opening(
      f"{session}.with_resources(vecops::execution::{kind}::Region{{}}, {callback} VECOPS_INLINE_LAMBDA_NOEXCEPT"
    )

  def close(self):
    self.indent -= 1
    self.line("}")

  def data_arguments(self, body, snapshots, declaration):
    """Find data-only tensor inputs in the closed, generated entry.

    Omit snapshot definitions when testing liveness. Any other reference
    except an exact .data() read keeps the real tensor. DataArgument provides
    a second, compile-time check even if new emitter code bypasses snapshots.
    """
    if not snapshots or self.environment.codegen_target.architecture != "x86":
      return set()
    candidates = {name for name, _ in snapshots.values()}
    text = "\n".join((*self.lines[declaration + 1:], *(line for line in body[1:] if line not in snapshots)))
    for name, local in snapshots.values():
      if name in candidates and local in text:
        candidates.remove(name)
    if candidates:
      references = re.compile(r"\b(?:" + "|".join(map(re.escape, candidates)) + r")\b(?!\.data\(\))")
      candidates.difference_update(references.findall(text))
    return candidates

  def generate(self):
    self.line("#include <bit>")
    self.line('#include "vecops/util/ScalarConvert.h"')
    parameters = []
    for name, annotation in self.ir.parameters.items():
      if isinstance(annotation, TensorType):
        parameters.append(f"vecops::tensor::TensorLike auto {name}")
        shape = tuple(
          I.Expr(I.ScalarType(DT.int64), "raw", data=f"{name}.size({axis})") for axis in range(len(annotation.shape))
        )
        strides = tuple(
          I.Expr(I.ScalarType(DT.int64), "raw", data=f"{name}.stride({axis})") for axis in range(len(annotation.shape))
        )

        self.storage_views[name] = I.View(name, annotation.dtype, shape, strides, I.literal(0))
      else:

        parameters.append(f"{CPP_TYPES[annotation]} {name}")
    parameters.insert(0, "vecops::execution::WorkspaceContext& dsl_workspace")
    resident = self.prepared.resident_grid
    self.source_grid = resident is not None
    dispatch = "const vecops::execution::GridInvocation& dsl_invocation"
    kernel_name = "__vecops_dsl_resident_lane__" if self.source_grid else "__kernel__"
    body_parameters = (parameters[0], dispatch, *parameters[1:]) if self.source_grid else parameters
    declaration = len(self.lines)
    self.opening(f"void {kernel_name}({', '.join(body_parameters)})")
    snapshot_parameters = self.vector_ir.manager.options.get("cpu_parameter_metadata_snapshot", True)
    if not isinstance(snapshot_parameters, bool):
      raise TypeError("cpu_parameter_metadata_snapshot must be bool")
    snapshots = {}
    if snapshot_parameters:
      self.line("/* invocation-invariant ABI tensor metadata, not tensor contents */")
      # Materialize data pointers only for planned value captures. Keeping
      # ordinary inline accesses on the descriptor avoids an unnecessary
      # pointer/metadata materialization interaction in native optimization.
      captured_pointers = frozenset(name for plan in self.prepared.private_captures.values() for name in plan.pointers)
      for name, annotation in self.ir.parameters.items():
        if not isinstance(annotation, TensorType):
          continue
        if name in captured_pointers:
          pointer = self.unique(f"parameter_{name}_data")
          self.line(f"[[maybe_unused]] const auto {pointer} = {name}.data();")
          self.parameter_pointers[name] = pointer
        for operation in ("size", "stride"):
          dimensions = annotation.shape if operation == "size" else annotation.concrete_strides
          for axis, dimension in enumerate(dimensions):
            expression = f"{name}.{operation}({axis})"
            local = self.unique(f"parameter_{name}_{operation}_{axis}")
            # Runtime-index access reads PackedStorage directly. Reify a
            # Dynamic axis through its existing meta::Value conversion so
            # native optimizers retain the validated bounds/alignment that
            # kernel facts already used. Const axes already fold as written.
            value = (
              f"static_cast<std::int64_t>({name}.template {operation}<{axis}>())"
              if isinstance(dimension, Dynamic)
              else expression
            )
            self.line(f"[[maybe_unused]] const auto {local} = {value};")
            self.parameter_metadata[expression] = local
            snapshots[self.lines[-1]] = name, local
    if self.vector_ir.manager.options.get("debug_timeline", False):
      import json

      self.line("const auto* dsl_allocation_observer = dsl_workspace.allocation_observer();")
      self.line(f"vecops_dsl::TraceScope dsl_kernel_trace(dsl_allocation_observer,{json.dumps(self.ir.name)});")
    if self.uses_executor:
      self.line("const auto* dsl_grid_pool = dsl_workspace.thread_pool();")
      capacity = "dsl_invocation.capacity" if self.source_grid else "vecops::execution::grid_capacity"
      self.line(f"const auto dsl_grid_capacity={capacity}(dsl_grid_pool,dsl_entry_worker_capacity);")
    insertion = len(self.lines)
    if resident is None:
      self.block(self.ir.body)
    else:
      proofs = self.disjoint_roots = {}
      for check in resident.preflight:
        self.disjoint_roots = self.alias_proofs(check.condition)
      self.block(I.Block(list(resident.statements)))
      self.disjoint_roots = proofs
    cached = [f"  bool {name}_ready = false; bool {name}_value = false;" for name in self.invariant_alias_predicates.values()]
    self.lines[insertion:insertion] = cached + list(self.buffer_declarations.values())
    self.close()
    kernel = self.lines
    self.lines = kernel[:declaration]
    self.scratch_descriptor(parameters)
    body = kernel[declaration:]
    # The adapter always receives complete descriptors. Narrow only the
    # inner computation and only when both it and scratch use data alone.
    program = self.grid_program_unit
    projected = self.data_arguments(body, snapshots, declaration) if program is None else set()
    if projected:
      def signature(fields):
        return ", ".join(f"auto {name}" if (name := field.rsplit(" ", 1)[-1]) in projected else field
                         for field in fields)

      self.lines[declaration] = f"auto __vecops_dsl_scratch__({signature(parameters)}) {{"
      body = [line for line in body if line not in snapshots or snapshots[line][0] not in projected]
      body[0] = f"void __vecops_dsl_compute__({signature(body_parameters)}) {{"

    if self.scratch_requests or self.uses_worker_capacity or self.uses_executor:
      arguments = ", ".join(("dsl_workspace", *self.ir.parameters))
      body[1:1] = [
        (
          "  [[maybe_unused]] const auto [dsl_scratch_slots, dsl_entry_worker_capacity] = "
          f"__vecops_dsl_scratch__({arguments});"
        )
      ]
    # Delimit complete function bodies explicitly. The native adapter can
    # emit declarations without parsing braces in arbitrary generated C++.
    unit = body if program is None else program
    unit[0] += " // vecops-compute-v1"
    unit[-1] += " // vecops-end-compute"
    boundary = ["// vecops-adapter-only-v1"]
    if program is None:
      self.lines.extend((*body, *boundary))
    else:
      self.lines[declaration:declaration] = [*program, *boundary, "// vecops-grid-program-v1"]
      self.lines.extend(body)
    if projected:
      self.line("// vecops-data-arguments-v1 " + "".join(
        "1" if name in projected else "0" for name in self.ir.parameters
      ))
      self.opening(f"void {kernel_name}({', '.join(body_parameters)})")
      forwarded = ["dsl_workspace"]
      if resident is not None:
        forwarded.append("dsl_invocation")
      forwarded.extend(f"vecops_dsl::DataArgument{{{name}.data()}}" if name in projected else name
                       for name in self.ir.parameters)
      self.line(f"__vecops_dsl_compute__({', '.join(forwarded)});")
      self.close()
    if resident is not None:
      self.resident_grid_capacity(resident, parameters)
      if resident.preflight:
        metadata, pointers = self.parameter_metadata, self.parameter_pointers
        self.parameter_metadata, self.parameter_pointers = {}, {}
        self.opening(f"void __vecops_dsl_resident_preflight__({', '.join(parameters[1:])})")
        self.block(I.Block([replace(check.source, condition=check.condition) for check in resident.preflight]))
        self.close()
        self.parameter_metadata, self.parameter_pointers = metadata, pointers
      self.opening(f"void __kernel__({', '.join(parameters)})")
      if resident.preflight:
        self.line(f"__vecops_dsl_resident_preflight__({', '.join(self.ir.parameters)});")
      arguments = ", ".join(("dsl_workspace", "{}", *self.ir.parameters))
      self.line(f"{kernel_name}({arguments});")
      self.close()
    headers = (_SME_MATH_POLICY if self.uses_streaming_math_policy else "") + '#include "vecops/execution/Atomic.h"\n'
    if any(isinstance(n, I.Print) for n in nodes(self.ir.body)) and self.vector_ir.manager.options.get(
      "debug_prints", True
    ):
      headers += '#include "vecops/execution/Print.h"\n'
    headers = (
      '#define VECOPS_DSL_SCRATCH_PLAN 1\n#include "vecops/execution/WorkspaceContext.h"\n' + headers
    )
    if not self.uses_executor:
      headers = '#define VECOPS_DSL_LEADER_PLAN 1\n' + headers
    elif self.source_grid:
      headers = (
        '#define VECOPS_DSL_RESIDENT_GRID_PLAN 1\n'
        f'#define VECOPS_DSL_RESIDENT_GRID_CURSORS {len(resident.cursors)}\n'
        f'#define VECOPS_DSL_RESIDENT_GRID_JOINED {int(len(resident.grids) > 1)}\n'
      ) + headers
      if resident.preflight:
        headers = '#define VECOPS_DSL_RESIDENT_GRID_PREFLIGHT 1\n' + headers
    if getattr(self, "uses_stream_store_fence", False):
      headers += STREAM_STORE_SUPPORT
    notices = (
      "// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors\n"
      "// SPDX-License-Identifier: MIT\n"
      "// Generated support code is project-owned; user kernel logic retains its original terms.\n"
    )
    source = headers + _PREAMBLE + "\n".join(self.lines) + "\n"
    # The native splitter enforces this promise by compiling without
    # vecops_spec.h. Leave explicit extension references on the old ABI.
    # A literal prefix lets the regex engine skip most of a large kernel.
    # This also catches vecops_spec.h and conservatively rejects suffixes.
    if not re.search(r"spec\b", source):
      notices = "// vecops-standalone-compute-v1\n" + notices
    return notices + source


def generate(prepared, inplace=()):
  emitter = CPUEmitter(prepared)
  with use_catalog(emitter.environment.operations):
    source = emitter.generate()
  # The source adapter consumes the same call-value ordinals as KernelDef.
  pairs = ", ".join(f"VecopsKernelInplaceV1{{{source}, {destination}}}" for source, destination in inplace)
  return (source + f"\n#include <array>\n#include \"vecops/runtime/KernelPlanAbi.h\"\n"
          f"inline constexpr std::array<VecopsKernelInplaceV1, {len(inplace)}> "
          f"vecops_dsl_inplace_contracts{{{pairs}}};\n"), emitter.emitted_regions
