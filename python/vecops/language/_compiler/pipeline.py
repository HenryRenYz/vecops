# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Explicit builtin loading and pipeline assembly; no compilation-global IR."""

import importlib
import threading

from .passes.manager import PassGroup, PassInvocation, PassManager, registered_passes

_builtin_lock = threading.RLock()
_builtin_registry = None
_BUILTIN_MODULES = (
  "passes.kernel.canonicalize",
  "passes.kernel.cleanup",
  "passes.kernel.forwarding",
  "passes.kernel.facts",
  "passes.kernel.motion",
  "passes.kernel.regions",
  "passes.kernel.transforms",
  "passes.kernel.layout",
  "backends.cpu.matrix_orientation",
  "passes.kernel.iteration",
  "passes.kernel.indexed",
  "passes.kernel.consumers",
  "passes.kernel.reuse",
  "passes.kernel.fusion",
  "passes.kernel.unroll",
  "passes.kernel.pipeline",
  "backends.cpu.recipes",
  "backends.cpu.matrix_values",
  "backends.cpu.packing",
  "backends.cpu.layout_recipes",
  "passes.vector",
  "backends.cpu.passes",
  "backends.cpu.transpose",
  "backends.cpu.grid_pass",
  "backends.cpu.state",
  "backends.cpu.register_layout",
  "backends.cpu.registers",
  "backends.cpu.hardware",
  "backends.cpu.storage",
  "backends.cpu.captures",
  "backends.cpu.invariants",
  "backends.cpu.value_projections",
  "backends.cpu.memory_proofs",
  "backends.cpu.alignment",
  "passes.verification",
)


def load_builtin_passes():
  """Load the builtins once, before taking registry snapshots.

  All builtin registration imports are owned here. Removing a registered pass
  deliberately does not cause a later compile to silently register it again.
  """
  global _builtin_registry
  with _builtin_lock:
    if _builtin_registry is None:
      for module in _BUILTIN_MODULES:
        importlib.import_module(f"{__package__}.{module}")
      _builtin_registry = registered_passes()


def uses_builtin_passes():
  """Only the original built-in registry can be reconstructed by a worker."""
  load_builtin_passes()
  return _original_registry(registered_passes())


def _original_registry(current):
  return len(current) == len(_builtin_registry) and all(
    known is actual for known, actual in zip(_builtin_registry, current)
  )


_PERSISTENT_PASS_DEFAULTS = {"loop_fusion": True, "max_fused_reductions": 2}


def persistent_pass_options(options):
  """Return canonical built-in values, or the first process-local option."""
  if "loop_fusion" in options and type(options["loop_fusion"]) is not bool:
    raise TypeError("loop_fusion must be a bool")
  if "max_fused_reductions" in options:
    limit = options["max_fused_reductions"]
    if type(limit) is not int or limit < 1:
      raise ValueError("max_fused_reductions must be a positive integer")
  if unknown := options.keys() - _PERSISTENT_PASS_DEFAULTS.keys():
    return None, ", ".join(sorted(map(repr, unknown)))
  return tuple((name, options[name]) for name, default in sorted(_PERSISTENT_PASS_DEFAULTS.items())
               if name in options and options[name] != default), None


def kernel_pipeline(pipeline=None, *, options=None, _registry_snapshot=None):
  load_builtin_passes()
  registry = registered_passes() if _registry_snapshot is None else _registry_snapshot

  def manager(sequence=None, *, stage="kernel"):
    return PassManager(sequence, stage=stage, options=options, _registry_snapshot=registry)

  automatic = pipeline is None
  if automatic:
    options = dict(options or {})
    rounds = options.get("cleanup_iterations", 4)
    if type(rounds) is not int or not 1 <= rounds <= 16:
      raise ValueError("cleanup_iterations must be in [1,16]")

    cleanup_passes = []
    for spec in manager(stage="kernel-cleanup").specs:
      if spec.name == "verify-kernel":
        continue
      if spec.name == "dead-code-elimination":
        cleanup_passes.extend(("fold-value-transforms", "canonicalize-memory", "expression-cse"))
      cleanup_passes.append(PassInvocation(spec.name, stage="kernel-cleanup"))

    def cleanup(name):
      return PassGroup(
        name,
        tuple(cleanup_passes),
        max_iterations=rounds,
      )

    sequence = [PassInvocation("verify-kernel", stage="kernel-cleanup")]
    for spec in manager().specs:
      sequence.append(spec.name)
      if spec.name == "expression-cse":
        sequence.append(cleanup("normalize-cleanup"))
      elif spec.name == "cpu-expand-layout-recipes":
        # Recipes can introduce checked lane accesses after source normalization.
        # Apply the same proof before vector lowering consumes their geometry.
        if any(item.name == "normalize-simd-access" for item in registry):
          sequence.append("normalize-simd-access")
        sequence.extend(
          (
            cleanup("recipe-cleanup"),
            PassInvocation("verify-kernel", stage="kernel-cleanup"),
            PassGroup(
              "loop-optimization", tuple(spec.name for spec in manager(stage="kernel-loop").specs), stage="kernel-loop"
            ),
            cleanup("loop-cleanup"),
          )
        )
      elif spec.name == "unroll-serial":
        sequence.append(cleanup("unroll-cleanup"))
      elif spec.name == "plan-software-pipeline":
        sequence.extend(
          (
            cleanup("pipeline-cleanup"),
            "plan-computation-reuse",
            PassInvocation("verify-kernel", stage="kernel-cleanup"),
          )
        )
    pipeline = sequence
  selected = pipeline if isinstance(pipeline, PassManager) else manager(pipeline)
  if selected.stage != "kernel":
    raise ValueError("kernel optimization requires a kernel-stage PassManager")
  if (automatic and _original_registry(registry)
      and all(getattr(spec.callback, "__module__", "").startswith(__package__ + ".") for spec in registry)):
    from .passes.kernel.incremental import CleanupWorklist

    selected._cleanup_worklist = CleanupWorklist
  return selected


def optimize(ir, *, pipeline=None, options=None):
  return kernel_pipeline(pipeline, options=options).run(ir)


def cpu_vector_pipeline(*, options=None, _registry_snapshot=None):
  """CPU policy selection belongs to this backend, not to the frontend/IR."""
  load_builtin_passes()
  return PassManager(
    stage="vector", options={"backend": "cpu", **dict(options or {})}, _registry_snapshot=_registry_snapshot
  )


def cpu_memory_pipeline(*, options=None, _registry_snapshot=None):
  """Freeze layout/access planning independently of source emission."""
  load_builtin_passes()
  return PassManager(
    stage="cpu-memory", options={"backend": "cpu", **dict(options or {})}, _registry_snapshot=_registry_snapshot
  )
