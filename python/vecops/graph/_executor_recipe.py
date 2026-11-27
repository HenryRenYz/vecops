# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Serialized Torch graph bodies with process-local native operands removed."""
import re


_ADDRESS_MARKER = 'vecops_plan_address='
_INTEGER_MARKER = ' : int = prim::Constant[value='
_ADDRESS = re.compile(r'\b' + _ADDRESS_MARKER + r'(-?[0-9]+)')
_INTEGER = re.compile(r'%([\w.]+)' + re.escape(_INTEGER_MARKER) + r'(-?[0-9]+)\]\(\)')
_COLLECTIVES = {'vecops_comm::run', 'vecops_comm::consume'}


def collective_operands(instructions):
  handles = {}
  for ordinal, instruction in enumerate(instructions):
    name = instruction.function._schema.name
    if name.startswith('vecops_comm::'):
      if name not in _COLLECTIVES or type(instruction.arguments[0]) is not int:
        return None
      handles[ordinal] = instruction.arguments[0]
  return handles


def plan_contract(prepared):
  result = []
  for ordinal,(lease,flags,dtypes,outputs) in sorted(prepared.items()):
    paths = getattr(lease, 'argument_paths', None)
    result.append([ordinal, list(flags), list(dtypes), list(outputs),
                   list(paths) if paths is not None else None])
  return result


def _relocate(ir, names, values, addresses, *, exporting):
  """Match exact SSA constant definitions and native plan attributes."""
  if type(ir) is not str:
    ir = str.__str__(ir)
  edits = []
  seen = set()
  if names:
    cursor = 0
    while (marker := ir.find(_INTEGER_MARKER, cursor)) >= 0:
      # The SSA name cannot cross a previous marker containing spaces.
      begin = ir.rfind('%', cursor, marker)
      cursor = marker + len(_INTEGER_MARKER)
      match = _INTEGER.match(ir, begin) if begin >= 0 else None
      if match is None or match.start(2) != cursor or (name := match[1]) not in names:
        continue
      if name in seen:
        raise ValueError('duplicate executor relocation constant')
      seen.add(name)
      value = values[names[name]]
      if int(match[2]) != (value if exporting else 0):
        raise ValueError('executor relocation constant changed')
      edits.append((*match.span(2), f'{0 if exporting else value}'))

  remaining = iter(addresses)
  cursor = 0
  while (marker := ir.find(_ADDRESS_MARKER, cursor)) >= 0:
    cursor = marker + len(_ADDRESS_MARKER)
    match = _ADDRESS.match(ir, marker)
    if match is None:
      continue
    address = next(remaining, None)
    if address is None or int(match[1]) != (address if exporting else 0):
      raise ValueError('executor native relocation changed')
    edits.append((*match.span(1), f'{0 if exporting else address}'))

  if seen != names.keys() or next(remaining, None) is not None:
    raise ValueError('executor relocation count changed')
  # Every edit covers only its numeric token. Copy the unchanged IR once.
  parts = []
  cursor = 0
  for begin, end, replacement in sorted(edits):
    parts.extend((ir[cursor:begin], replacement))
    cursor = end
  parts.append(ir[cursor:])
  return ''.join(parts)


def export(ir, contract, plans, native_order, names, handles, noops):
  if (native_order != sorted(plans) or len(names) != len(handles)
      or set(names.values()) != handles.keys()):
    return None
  try:
    ir = _relocate(ir, names, handles, (plans[n][0].abi_address for n in native_order),
                   exporting=True)
  except ValueError:
    return None
  return dict(version=1, contract=contract, ir=ir, plans=plan_contract(plans),
              handles=names, noops=noops)


def restore(packet, contract, plans, handles, instruction_count):
  if not isinstance(packet,dict) or packet.get('version') != 1 or packet.get('contract') != contract:
    return None
  try:
    names, noops = packet['handles'], packet['noops']
    if (not isinstance(names,dict) or len(names) != len(handles)
        or set(names.values()) != handles.keys()
        or type(noops) is not int or not 0 <= noops <= instruction_count
        or packet['plans'] != plan_contract(plans)):
      return None
    return _relocate(packet['ir'], names, handles,
        (plans[n][0].abi_address for n in sorted(plans)), exporting=False), noops
  except (ValueError, TypeError, KeyError, AttributeError):
    return None
