# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lower explicitly captured scan bodies without comparing unrolled traces."""

from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScanBody:
  name: str
  count: int
  begin: tuple[int, int]
  end: tuple[int, int]
  initial: tuple[str, ...]
  final: tuple[str, ...]
  selects: tuple[str, ...]
  packed_selects: tuple[str, ...]
  rows: tuple[tuple[str, ...], ...]
  reverse: bool


def regions(execution, instructions):
  loops = [loop for loop in execution.loops if loop.attributes.get("scan_body")]
  if not loops:
    return ()
  positions = {event.id: event.index for event in execution.events}
  order = [positions[instruction.event_id] for instruction in instructions]
  if order != sorted(order):
    raise ValueError("structured scan requires an ordered instruction tape")
  result = []
  for loop in loops:
    sample, = loop.samples
    def boundary(event):
      position = positions[event]
      return bisect_left(order, position), position
    begin = boundary(sample.begin_event)
    end = boundary(sample.end_event)
    result.append(ScanBody(loop.name, loop.trip_count, begin, end,
                           tuple(sample.input_tensors), tuple(sample.output_tensors),
                           tuple(loop.attributes.get("scan_selects", ())),
                           tuple(loop.attributes.get('scan_packed_selects', ())),
                           tuple(map(tuple, loop.attributes["scan_rows"])), loop.attributes["reverse"]))
  # Inner bodies must become loops before their enclosing bodies are moved.
  return tuple(reversed(result))


def emit(graph, begin, end, scan, scratch):
  """Move a recorded body into an SSA loop and rebind its boundary values."""
  import torch

  if begin.owningBlock() != end.owningBlock() or not begin.isBefore(end):
    raise ValueError(f"{scan.name}: invalid scan body boundaries")
  entering = tuple(begin.inputs())
  leaving = tuple(end.inputs())
  incoming = entering[:len(scan.initial)]
  row_values = entering[len(incoming):]
  outgoing = leaving[:len(scan.final)]
  select_end = len(outgoing) + len(scan.selects)
  selectors = leaving[len(outgoing):select_end]
  packed_selectors = leaving[select_end:]
  columns = iter(row_values)
  rows = tuple(tuple(next(columns) for _ in column) for column in scan.rows)
  begin.removeAllInputs()
  end.removeAllInputs()
  body = []
  node = end.prev()
  while node != begin:
    body.append(node)
    node = node.prev()
  body.reverse()
  inside = set(body)
  live_outs = set(outgoing)

  def in_body(node):
    while node is not None:
      if node in inside:
        return True
      node = node.owningBlock().owningNode()
    return False

  for node in body:
    for output in node.outputs():
      if output in live_outs:
        continue
      for use in output.uses():
        if not in_body(use.user):
          raise ValueError(f"{scan.name}: scan body has outputs outside its carry")
  if not body:
    if incoming != outgoing:
      raise ValueError(f"{scan.name}: empty scan body changes its carry bindings")
    return
  if any(value.node() not in inside and value != initial and value not in scratch
         for initial, value in zip(incoming, outgoing, strict=True)):
    raise ValueError(f"{scan.name}: scan carry escapes the loop body through an invariant")
  if any(value.node() not in inside or value.node().kind() != 'aten::as_strided' for value in selectors):
    raise ValueError(f"{scan.name}: scan row selection is outside the body")
  if any(value.node() not in inside or value.node().kind() != 'aten::select' for value in packed_selectors):
    raise ValueError(f"{scan.name}: packed scan row selection is outside the body")
  if rows and (len(rows) != len(selectors)
               or any(value.node() in inside for column in rows for value in column)):
    raise ValueError(f"{scan.name}: scan row bindings must dominate the body")
  carries = dict(zip(incoming, outgoing, strict=True))
  if any(carries[initial] != final for initial, final in zip(incoming, outgoing, strict=True)):
    raise ValueError(f"{scan.name}: repeated carry inputs diverge inside the body")

  with graph.insert_point_guard(begin):
    stay = graph.insertConstant(True)
    trip_count = graph.insertConstant(scan.count)
    last = graph.insertConstant(scan.count - 1) if scan.reverse and (selectors or packed_selectors) else None
    tables = [graph.insertNode(graph.create("prim::ListConstruct", list(column), 1))
              .output().setType(torch._C.ListType.ofTensors()) for column in rows]
    # End on the original planned backing regardless of trip-count parity.
    # The opposite bank stays out of the new iteration's write set.
    banks = [(original, alternate) if scan.count % 2 else (alternate, original)
             for original, alternate in scratch.items()]
    loop = graph.insertNode(graph.create("prim::Loop",
                                         [trip_count, stay, *carries,
                                          *(value for bank in banks for value in bank)], 0))
  block = loop.addBlock()
  integer = torch._C.IntType.get()
  index = block.addInputToBlock().setType(integer)
  mapping = {old: block.addInputToBlock().setType(old.type()) for old in carries}
  rotated = []
  for original in scratch:
    active = block.addInputToBlock().setType(original.type())
    spare = block.addInputToBlock().setType(original.type())
    mapping[original] = active
    rotated.extend((spare, active))
  # Change only uses inside this lexical body, including nested loops. Values
  # used by the loop operands or by siblings retain their original binding.
  for original, replacement in mapping.items():
    for use in original.uses():
      if in_body(use.user):
        use.user.replaceInput(use.offset, replacement)
  for initial, previous in carries.items():
    result = loop.addOutput().setType(initial.type())
    if previous.node() in inside:
      for use in previous.uses():
        if not in_body(use.user):
          use.user.replaceInput(use.offset, result)

  tensor_selects = {value.node() for value in packed_selectors}
  table_bindings = {value.node(): table for value, table in zip(selectors, tables, strict=True)}
  return_node = block.returnNode()
  with graph.insert_point_guard(return_node):
    if last is not None:
      index = graph.insertNode(graph.create("aten::sub", [last, index], 1)).output().setType(integer)
    for node in body:
      if node in table_bindings:
        original = node.output()
        item = graph.insertNode(graph.create("aten::__getitem__", [table_bindings[node], index], 1))
        replacement = item.output().setType(original.type())
        original.replaceAllUsesWith(replacement)
        mapping[original] = replacement
        continue
      if node in tensor_selects:
        node.replaceInput(2, index)
      node.moveBefore(return_node)
  block.registerOutput(stay)
  for previous in carries.values():
    block.registerOutput(mapping.get(previous, previous))
  for value in rotated:
    block.registerOutput(value)
    loop.addOutput().setType(value.type())
  for original in table_bindings:
    original.destroy()
