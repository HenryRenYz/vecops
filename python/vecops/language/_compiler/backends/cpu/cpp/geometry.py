# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Emit shared scalar geometry in evaluation order, including guarded arms."""

from dataclasses import replace

from .... import ir as I
from ....analysis.facts import ValueFacts
from ..capabilities import CPP_TYPES
from ..geometry import GeometryDAG, total_geometry


class GeometryEmission:
  def __init__(self, emitter, values, facts=None):
    self.emitter = emitter
    self.dag = GeometryDAG()
    self.roots = [self.dag.number(value) for value in values]
    self.uses = self.dag.uses(self.roots)
    self.available = {}
    self.total = []
    facts = facts or ValueFacts.from_kernel(emitter.ir)
    checked = getattr(emitter, "describing_scratch", False)
    for value, args in self.dag.nodes:
      safe = total_geometry(value) or (
        not checked and value.op in {"add", "sub", "mul"}
        and facts.integer_semantics_modeled(value) and facts.arithmetic_fits(value)
      )
      self.total.append(safe and all(self.total[n] for n in args))

  def share_total(self):
    """Only nonthrowing, representable computations can dominate all arms."""
    for index, (value, args) in enumerate(self.dag.nodes):
      if self.total[index] and self.uses[index] > 1 and (args or value.op in {"streaming_lanes", "cache_bytes"}):
        self.render(index, self.available)

  def emit(self, value, available=None):
    return self.render(self.dag.number(value), self.available if available is None else available)

  def render(self, index, available):
    if index in available:
      return available[index]
    emitter = self.emitter
    value, args = self.dag.nodes[index]
    if value.op in {"and", "or", "where"} and not all(self.total[n] for n in args[1:]):
      test = self.render(args[0], available)
      name = emitter.unique("g")
      if value.op == "where":
        emitter.line(f"{CPP_TYPES[value.type.dtype]} {name};")
        emitter.opening(f"if ({test})")
        emitter.line(f"{name}={self.render(args[1], dict(available))};")
        emitter.close()
        emitter.opening("else")
        emitter.line(f"{name}={self.render(args[2], dict(available))};")
        emitter.close()
      else:
        emitter.line(f"bool {name}={test};")
        emitter.opening(f"if ({'' if value.op == 'and' else '!'}{name})")
        emitter.line(f"{name}={self.render(args[1], dict(available))};")
        emitter.close()
      available[index] = name
      return name

    # Render only one level at a time; a referenced child is a typed metadata
    # local from this scope. Ordinary scalar emission still owns operation semantics.
    arguments = tuple(
      arg if arg.op == "literal" else I.Expr(arg.type, "raw", data=self.render(n, available))
      for arg, n in zip(value.args, args, strict=True)
    )
    text = emitter.scalar(replace(value, args=arguments)) if args else emitter.scalar(value)
    if self.uses[index] > 1 and (args or value.op in {"streaming_lanes", "cache_bytes"}):
      name = emitter.unique("g")
      emitter.line(f"const auto {name}={text};")
      available[index] = name
      return name
    return text
