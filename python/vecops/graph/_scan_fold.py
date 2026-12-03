# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Fold a measured scan into one SSA body without changing its memory plan."""

from bisect import bisect_left
from itertools import takewhile, zip_longest
from struct import pack


def regions(execution, instructions):
  # Each iteration must be present, in the same order as the executable
  # tape. A request-discovery sample cannot certify a runtime loop.
  selected = [loop for loop in execution.loops if loop.attributes.get("structured_replay")]
  if not selected:
    return ()
  positions = {event.id: event.index for event in execution.events}
  order = [positions[instruction.event_id] for instruction in instructions]
  if order != sorted(order):
    return ()
  result = []
  end = 0
  for loop in selected:
    if (type(loop.trip_count) is not int or loop.trip_count < 2
        or len(loop.samples) != loop.trip_count):
      continue
    try:
      cuts = [(bisect_left(order, positions[sample.begin_event]),
               bisect_left(order, positions[sample.end_event])) for sample in loop.samples]
    except KeyError:
      continue
    if cuts[0][0] < end or any(first >= stop for first, stop in cuts):
      continue
    if any(left[1] != right[0] for left, right in zip(cuts, cuts[1:])):
      continue
    end = cuts[-1][1]
    result.append((loop.name, (cuts[0][0], *(stop for _, stop in cuts))))
  return tuple(result)


_ROW_ATTRIBUTES = {"vecops_plan_address", "vecops_effect_id",
                   "vecops_effect_after", "vecops_action_token", "vecops_recipe_sites"}


def _signature(node):
  attrs = tuple((name, getattr(node, node.kindOf(name))(name))
                for name in node.attributeNames() if name not in _ROW_ATTRIBUTES)
  return (node.kind(), node.schema(), tuple(str(v.type()) for v in node.outputs()), attrs)


def _literal(value):
  if value.node().kind() != "prim::Constant":
    return None
  item = value.toIValue()
  if str(value.type()) == "Device":
    item = str(item)
  elif type(item) is float:
    item = pack("!d", item)
  elif type(item) not in (int, bool, str, type(None)):
    if type(item) is list and all(type(part) is int for part in item):
      item = tuple(item)
    else:
      return None
  return str(value.type()), item


def _is_resident_candidate(node):
  return node.hasAttribute("vecops_plan_address") and not node.outputsSize()


def _native_boundary(nodes):
  for node in nodes:
    if node.kind() == "prim::Constant" or node.kind().endswith("::static_view"):
      continue
    if node.kind() == "prim::ListConstruct" and all(
        use.user.hasAttribute("vecops_plan_argument_paths") for use in node.output().uses()):
      continue
    return _is_resident_candidate(node)
  return False


def fold(graph, markers, cuts, invocation_inputs):
  """Return (number of iterations, failure reason). Failure leaves dataflow intact."""
  import torch

  bounds = [markers[cut] for cut in cuts]
  nodes = list(graph.nodes())
  order = {node: i for i, node in enumerate(nodes)}
  start = bounds[0]
  root_inputs = set(graph.inputs())
  hoist = []
  rows = []
  for left, right in zip(bounds, bounds[1:]):
    row = []
    for node in nodes[order[left] + 1:order[right]]:
      kind = node.kind()
      if (kind == "prim::Constant" or (
          kind.endswith("::static_view") and node.inputsAt(0) in root_inputs
          and all(item.node().kind() == "prim::Constant" for item in list(node.inputs())[1:]))):
        hoist.append(node)
      else:
        row.append(node)
    rows.append(row)
  first, last = rows[0], rows[-1]
  if not first or any(len(row) != len(first) for row in rows):
    if (len(rows) > 2 and len(last) > len(first)
        and all(_is_resident_candidate(node) for node in first)
        and all(len(row) == len(first) for row in rows[1:-1])
        and any(node.kind() in {"aten::empty", "aten::empty_like", "aten::empty_strided"}
                for node in last)):
      count, reason = fold(graph, markers, cuts[:-1], invocation_inputs)
      if count:
        return count, "final iteration retains its output allocations"
      return 0, reason
    return 0, f"different operator counts: {sorted(set(map(len, rows)))}"
  left = _native_boundary(first)
  right = _native_boundary(reversed(last))
  joins_boundary = ((left and right)
      or (left and _native_boundary(reversed(nodes[:order[start]])))
      or (right and _native_boundary(nodes[order[bounds[-1]] + 1:])))
  if any(tuple(node.blocks()) or any(name.startswith("vecops_shared_measure_")
                                  for name in node.attributeNames()) for node in first):
    return 0, "nested region or measurement"
  signatures = tuple(map(_signature, first))
  for number, row in enumerate(rows[1:], start=1):
    for original, other in zip(signatures, map(_signature, row)):
      if original != other:
        return 0, f"different operator contracts in row {number}: {original[0]} vs {other[0]}"
  prologue = []
  resident_only = all(_is_resident_candidate(node) for node in first)
  if joins_boundary:
    # Rotate at existing dispatch boundaries. Keep the original first head
    # and final tail outside the loop. Each other tail runs in the same
    # resident team as the following head. These edge operations are
    # out-style plans: their Tensor dependencies remain in the arena.
    prefix = sum(1 for _ in takewhile(_is_resident_candidate, first))
    suffix = sum(1 for _ in takewhile(_is_resident_candidate, reversed(last)))
    if not resident_only and (
        prefix + suffix >= len(first) or (left and not prefix) or (right and not suffix)):
      return 0, "scan would split a resident island"
    if not resident_only:
      prologue = first[:prefix]
      rows = [row[prefix:] + following[:prefix] for row, following in zip(rows, rows[1:])]
      rows.append(last[prefix:len(last) - suffix])
      first, last = rows[0], rows[-1]

  local = [{value: (i, j) for i, node in enumerate(row)
            for j, value in enumerate(node.outputs())} for row in rows]
  row_nodes = {node for row in rows for node in row}
  hoisted = set(hoist)

  def entering(value):
    return (value in root_inputs or value.node() in hoisted
            or order.get(value.node(), len(nodes)) < order[start])

  carry = {}
  columns = {}
  scalar_columns = {}
  operands = {}
  tensor = torch._C.TensorType.get()
  scalar_types = {"bool", "int", "float"}
  input_types = {}
  for index, group in enumerate(zip_longest(*rows)):
    if group[-1] is None:
      group = group[:-1]
    inputs = [tuple(node.inputs()) for node in group]
    if any(len(row) != len(inputs[0]) for row in inputs):
      return 0, "different arity"
    for slot, column in enumerate(zip(*inputs)):
      references = tuple(positions.get(value) for positions, value in zip(local, column))
      if references[0] is not None and all(ref == references[0] for ref in references):
        operands[index, slot] = ("local", references[0])
      elif any(ref is not None for ref in references):
        return 0, "different local dataflow"
      elif len(column) > 1 and entering(column[0]) and (previous := local[0].get(column[1])) is not None:
        if any(local[i].get(value) != previous for i, value in enumerate(column[1:])):
          return 0, "different carry dataflow"
        if carry.setdefault(previous, column[0]) != column[0]:
          return 0, "ambiguous carry initialization"
        operands[index, slot] = ("carry", previous)
      elif all(entering(value) for value in column):
        literals = tuple(map(_literal, column)) if len(set(column)) > 1 else ()
        if not literals or (literals[0] is not None and all(x == literals[0] for x in literals)):
          operands[index, slot] = ("invariant", column[0])
        elif all(value.type().isSubtypeOf(tensor) for value in column):
          padded = column if len(column) == len(rows) else (*column, column[-1])
          operands[index, slot] = ("row", columns.setdefault(padded, len(columns)))
        elif (all(literal is not None for literal in literals)
              and literals[0][0] in scalar_types
              and all(literal[0] == literals[0][0] for literal in literals)):
          padded = column if len(column) == len(rows) else (*column, column[-1])
          operands[index, slot] = ("scalar", scalar_columns.setdefault(padded, len(scalar_columns)))
        else:
          return 0, f"different scalar arguments or tensor types: {group[0].kind()}"
      else:
        return 0, "dependency crosses more than one iteration"
    # A plan's operand/effect ABI is part of the signatures. Its address
    # is patched per row. Ordinary dispatch has no such address.
    if any(node.hasAttribute("vecops_plan_address") != group[0].hasAttribute("vecops_plan_address")
           for node in group[1:]):
      return 0, "different plan kinds"
    input_types[index] = len(inputs[0])

  for row in local[:-1]:
    if any(use.user not in row_nodes for value in row for use in value.uses()):
      return 0, "an intermediate iteration escapes"
  final = {position: value for value, position in local[-1].items()
           if any(use.user not in row_nodes for use in value.uses())}
  # Escaping values which are not themselves recurrence inputs still need a
  # result slot. The positive constant trip count dominates the optional cast.
  state = dict(carry)
  state.update((position, None) for position in final if position not in carry)
  for node in hoist:
    node.moveBefore(start)
  for node in prologue:
    node.moveBefore(start)

  def insert(kind, args, types):
    node = graph.insertNode(graph.create(kind, list(args), len(types)))
    for output, typ in zip(node.outputs(), types):
      output.setType(typ)
    return node

  with graph.insert_point_guard(start):
    tables = []
    tensor_list = torch._C.ListType.ofTensors()
    fixed_inputs = set(list(graph.inputs())[invocation_inputs:])
    fixed = [(column, slot) for column, slot in columns.items()
             if all(value in fixed_inputs for value in column)]
    dynamic = [(column, slot) for column, slot in columns.items()
               if any(value not in fixed_inputs for value in column)]
    for bindings, persistent in ((fixed, True), (dynamic, False)):
      if bindings:
        column_values, slots = zip(*bindings)
        lists = [insert("prim::ListConstruct", values, (tensor_list,)).output()
                 for values in zip(*column_values)]
        table = insert("prim::ListConstruct", lists, (torch._C.ListType(tensor_list),))
        if persistent:
          table.i_("vecops_scan_fixed_table", invocation_inputs)
        tables.append((table.output(), slots))
    scalars = [
        insert("prim::ListConstruct", column, (torch._C.ListType(column[0].type()),)).output()
        for column in scalar_columns
    ]
    stay = graph.insertConstant(True)
    initial = [value if value is not None else graph.insertConstant(None) for value in state.values()]
    loop = insert("prim::Loop", [graph.insertConstant(len(rows)), stay, *initial], ())
    if resident_only:
      # The island compiler consumes these rows together with adjacent
      # plans, preserving a single physical submission where applicable.
      loop.i_("vecops_scan_resident", 1)
    block = loop.addBlock()
    iteration = block.addInputToBlock().setType(torch._C.IntType.get())
    carried = {}
    state_types = {}
    for (row, col), value in state.items():
      typ = first[row].outputsAt(col).type() if value is None else value.type()
      if value is None and not isinstance(typ, torch._C.OptionalType):
        typ = torch._C.OptionalType(typ)
      carried[row, col] = block.addInputToBlock().setType(typ)
      state_types[row, col] = typ
    with graph.insert_point_guard(block.returnNode()):
      picked = {}
      for row_table, slots in tables:
        row = insert("aten::__getitem__", (row_table, iteration), (tensor_list,)).output()
        unpacked = insert("prim::ListUnpack", (row,), (tensor,) * len(slots))
        picked.update(zip(slots, unpacked.outputs()))
      scalar_row = [insert("aten::__getitem__", (values, iteration),
                           (values.type().getElementType(),)).output() for values in scalars]
      new = {}
      namespaces = {"local": new, "carry": carried, "row": picked, "scalar": scalar_row}
      for index, original in enumerate(first):
        arguments = []
        for slot in range(input_types[index]):
          kind, key = operands[index, slot]
          arguments.append(key if kind == "invariant" else namespaces[kind][key])
        clone = graph.createClone(original, lambda value: value)
        clone.removeAllInputs()
        for value in arguments:
          clone.addInput(value)
        graph.insertNode(clone)
        if original.hasAttribute("vecops_plan_address"):
          addresses = [row[index].i("vecops_plan_address") if index < len(row) else 0
                       for row in rows]
          if original.hasAttribute("vecops_effect_id"):
            # Effect identities are per captured invocation, even when
            # multiple iterations share one native plan storage address.
            actual = [row[index] if index < len(row) else None for row in rows]
            ids = [node.i("vecops_effect_id") if node is not None else -1 for node in actual]
            after = [node.s("vecops_effect_after") if node is not None
                     and node.hasAttribute("vecops_effect_after") else "-" for node in actual]
            clone.s_("vecops_scan_effect_ids", ",".join(map(str, ids)))
            clone.s_("vecops_scan_effect_after", ";".join(after))
            if original.hasAttribute("vecops_action_token"):
              tokens = [node.i("vecops_action_token") if node is not None else -1
                        for node in actual]
              clone.s_("vecops_scan_action_tokens", ",".join(map(str, tokens)))
          if original.hasAttribute("vecops_recipe_sites"):
            sites = [row[index].s("vecops_recipe_sites") if index < len(row) else "-1"
                     for row in rows]
            clone.s_("vecops_recipe_sites", ",".join(sites))
          if (original.hasAttribute("vecops_effect_id")
              or original.hasAttribute("vecops_recipe_sites")
              or any(addr != addresses[0] for addr in addresses[1:])):
            clone.s_("vecops_scan_plan_addresses", ",".join(map(str, addresses)))
        new.update(((index, i), value) for i, value in enumerate(clone.outputs()))
      block.registerOutput(stay)
      for key in state:
        block.registerOutput(new[key])
    for key, typ in state_types.items():
      output = loop.addOutput().setType(typ)
      if key in final:
        if state[key] is None:
          output = insert("prim::unchecked_cast", (output,), (final[key].type(),)).output()
        for use in list(final[key].uses()):
          if use.user not in row_nodes:
            use.user.replaceInput(use.offset, output)
  for row in reversed(rows):
    for node in reversed(row):
      node.destroy()
  for node in reversed(hoist):
    if not node.hasUses():
      node.destroy()
  return len(rows), None
