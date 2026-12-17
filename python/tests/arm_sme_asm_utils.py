# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Strict, interprocedural checks for compiler-emitted manual SME owners.

This module deliberately has no vecops/native-extension dependency. Equal
captured vector domains retain one no-call owner. Other domains require a
fixed scalar entry, exactly one resolved private call, and a same-SVL compute
body. These are code-generation checks, not target execution or ABI evidence.
"""

from __future__ import annotations

import re


def assembly_functions(assembly: str) -> dict[str, str]:
  """Read complete function ranges, including internal and cold labels."""
  result = {}
  for declaration in re.finditer(r"^\s*\.type\s+([^,\s]+),\s*[@%]function\s*$", assembly, re.MULTILINE):
    name = declaration[1]
    end = re.search(rf"^\s*\.size\s+{re.escape(name)},", assembly[declaration.end() :], re.MULTILINE)
    assert end is not None, f"missing function boundary: {name}"
    assert name not in result, f"duplicate function: {name}"
    result[name] = assembly[declaration.end() : declaration.end() + end.start()]
  return result


def _instructions(body: str):
  instructions, labels = [], {}
  for line in body.splitlines():
    line = line.split("//", 1)[0].strip()
    if not line or line in {"#APP", "#NO_APP"}:
      continue
    label = re.fullmatch(r"([^\s:]+):", line)
    if label:
      assert label[1] not in labels, label[1]
      labels[label[1]] = len(instructions)
    elif not line.startswith("."):
      parts = line.split(None, 1)
      op = parts[0]
      # GNU AArch64 prints bne, beq, etc. LLVM spells these b.ne, b.eq.
      if re.fullmatch(r"b(?:eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)", op):
        op = f"b.{op[1:]}"
      instructions.append((op, parts[1].strip() if len(parts) == 2 else ""))
  assert instructions, "empty owner"
  return instructions, labels


def _check_cfg(name: str, body: str, *, kind: str, callee: str | None = None):
  instructions, labels = _instructions(body)
  assert sum(op == "smstart" for op, _ in instructions) == 1, (name, "entry count")
  # LLVM may duplicate the close into mutually exclusive return blocks.
  # Require one close per execution path, not one spelling in the function.
  assert any(op == "smstop" for op, _ in instructions), (name, "missing exit")
  for op, operands in instructions:
    assert op not in {"blr", "br"}, (name, "indirect call/branch", op, operands)
    if kind != "entry":
      assert op != "bl", (name, "outlined compute call", operands)
  # Single: starts with SM/ZA off. Entry: same, but changes SM only.
  # Body: called with SM on and ZA off; must preserve SM and close its own ZA.
  initial_sm = kind == "body"
  pending = [(0, initial_sm, False, 0, 0, 0)]
  visited, returns = set(), set()
  while pending:
    state = pending.pop()
    if state in visited:
      continue
    visited.add(state)
    index, sm, za, starts, calls, stops = state
    assert 0 <= index < len(instructions), (name, "control flow escapes function", state)
    op, operands = instructions[index]
    if op == "bl":
      assert kind == "entry" and sm and not za and calls == 0 and operands == callee, (
        name,
        "unexpected call",
        operands,
      )
      calls = 1
    elif op == "smstart":
      assert starts == 0, (name, "repeated state entry")
      if kind == "single":
        assert not sm and not za and operands == "", (name, op, operands)
        sm, za = True, True
      elif kind == "entry":
        assert not sm and not za and operands == "sm", (name, op, operands)
        sm = True
      else:
        assert sm and not za and operands == "za", (name, op, operands)
        za = True
      starts = 1
    elif op == "smstop":
      assert stops == 0, (name, "repeated state exit")
      if kind == "single":
        assert sm and za and operands == "", (name, op, operands)
        sm, za = False, False
      elif kind == "entry":
        assert sm and not za and calls == 1 and operands == "sm", (name, op, operands)
        sm = False
      else:
        assert sm and za and operands == "za", (name, op, operands)
        za = False
      stops = 1
    elif op == "ret":
      assert (sm, za, starts, calls, stops) == (initial_sm, False, 1, int(kind == "entry"), 1), (
        name,
        "unbalanced return",
        state,
      )
      returns.add(index)
      continue
    if op not in {"smstart", "smstop"} and (re.search(r"\bza(?:\d|\b)", operands) or op.endswith("mopa")):
      assert sm and za, (name, "ZA operation outside active interval", op, operands)
    successors = [index + 1]
    if op == "b" or op.startswith("b.") or op in {"cbz", "cbnz", "tbz", "tbnz"}:
      target = operands.rsplit(",", 1)[-1].strip()
      assert target in labels, (name, "out-of-function branch", op, operands)
      successors = [labels[target]] if op == "b" else [labels[target], index + 1]
    pending.extend((successor, sm, za, starts, calls, stops) for successor in successors)
  assert returns, f"no validated return: {name}"
  reachable = {state[0] for state in visited}
  assert all(index in reachable for index, (op, _) in enumerate(instructions) if op in {"smstart", "smstop"}), (
    name,
    "unreachable state boundary",
  )
  return instructions


def assert_sme_owners(assembly: str, expected: int, *, equal_domains: bool):
  """Validate every owner and return its actual compute-body assembly.

  ``equal_domains`` must come from fixed or invocation-checked captured build
  metadata, not from an assumption about a machine's usual vector length.
  """
  functions = assembly_functions(assembly)
  owners = {name: body for name, body in functions.items() if "with_streaming_za" in name}
  assert len(owners) == expected, tuple(owners)
  bodies, seen = {}, set()
  for name, outer in owners.items():
    if equal_domains:
      _check_cfg(name, outer, kind="single")
      bodies[name] = outer
      continue
    instructions, _ = _instructions(outer)
    calls = [operands for op, operands in instructions if op == "bl"]
    assert len(calls) == 1, (name, "entry must have exactly one private call", calls)
    callee = calls[0]
    assert "streaming_za_body" in callee and callee in functions and callee not in seen, (name, callee)
    seen.add(callee)
    for op, operands in instructions:
      assert op not in {"addvl", "addpl", "rdvl", "rdsvl", "addsvl", "addspl"}, (name, op)
      assert not re.search(r"\b(?:z|p)\d+(?:\b|\.)", operands), (name, "scalable outer state", op, operands)
      assert "mul vl" not in operands and "mul svl" not in operands, (name, operands)
    _check_cfg(name, outer, kind="entry", callee=callee)
    _check_cfg(callee, functions[callee], kind="body")
    bodies[name] = functions[callee]
  private = {name for name in functions if "streaming_za_body" in name}
  assert private == seen, ("unbound or unexpected private compute body", private - seen)
  return bodies


SME_OWNER_ENTRY_PATTERN = (
  r"\w+\.with_resources\(vecops::execution::sme::Region\{\}, "
  r"\[&\]\(auto& \w+\) VECOPS_INLINE_LAMBDA_NOEXCEPT"
)


def matrix_owner_bodies(assembly, *, vl, svl):
  """Return validated compute bodies, not unequal-domain scalar entries.

  Discovery validates every actual owner but does not assert source-to-object
  completeness. Tests with a known family count use assert_inlined_matrix_owners.
  Captured execution domains remain explicit; never infer them from assembly.
  """
  count = sum("with_streaming_za" in name for name in assembly_functions(assembly))
  return list(assert_sme_owners(assembly, count, equal_domains=vl == svl).values())


def assert_inline_owner(body, index):
  calls = re.findall(r"^\s*(?:bl|blr)\b[^\n]*", body, re.MULTILINE)
  assert not calls, f"owner {index} still contains non-inlined calls: {calls[:12]}"
  spills = re.findall(r"^\s*(?:str|ldr|stp|ldp)\s+(?:z\d|p\d)[^\n]*\[sp[^\n]*", body, re.MULTILINE)
  assert not spills, f"owner {index} spills scalable vector state: {spills[:12]}"


def assert_packing_owner(body, index):
  """Recognize a ZA horizontal-load/vertical-transfer packing program.

  Storage-width ZA views alias the same physical rows: byte/halfword loads
  followed by word reads do not require a particular numbered word tile.
  Owner state boundaries are checked by assert_sme_owners before this helper.
  """
  assert_inline_owner(body, index)
  assert not re.search(r"^\s*\w*mopa\b", body, re.MULTILINE), f"packing owner {index} contains matrix compute"
  assert re.search(r"^\s*ld1[bhwd]\s+.*\bza\d+h\.", body, re.MULTILINE), (
    f"packing owner {index} lost its horizontal ZA input"
  )
  assert re.search(r"^\s*(?:mov|mova|st1[bhwd])\s+.*\bza\d+v\.", body, re.MULTILINE), (
    f"packing owner {index} lost its vertical ZA output"
  )


def assert_inlined_matrix_owners(assembly, count, *, vl, svl, allow_packing=False):
  """Check the complete family, retaining a nonempty matrix compute subset.

  Only callers whose source algorithm includes packing opt into packing-only
  owners; all other family tests continue to require MOPA in every owner.
  """
  owners = assert_sme_owners(assembly, count, equal_domains=vl == svl)
  matrix_owners = []
  for index, owner in enumerate(owners.values()):
    assert_inline_owner(owner, index)
    if allow_packing and not re.search(r"^\s*\w*mopa\b", owner, re.MULTILINE):
      assert_packing_owner(owner, index)
      continue
    assert re.search(r"^\s*\w*mopa\b", owner, re.MULTILINE), f"owner {index} lost its matrix instructions"
    matrix_owners.append(owner)
    assert len(re.findall(r"^\s*smstart\b", owner, re.MULTILINE)) == 1
    assert re.search(r"^\s*smstop\b", owner, re.MULTILINE)
    assert re.search(r"\bza[0-9][hv]\.", owner), f"owner {index} lost accumulator input/output"
  assert matrix_owners, "the emitted family lost all matrix compute owners"


def assembly_body(assembly, symbol):
  match = re.search(rf"^{symbol}:.*?^\s*\.size\s+{symbol}\b", assembly, re.MULTILINE | re.DOTALL)
  assert match, f"missing complete assembly body for {symbol}"
  return match.group()
