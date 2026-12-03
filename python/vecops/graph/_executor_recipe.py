# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Serialized Torch graph bodies with process-local native operands removed."""
import re


_ADDRESS_MARKER = 'vecops_plan_address='
_INTEGER_MARKER = ' : int = prim::Constant[value='
_ADDRESS = re.compile(r'\b' + _ADDRESS_MARKER + r'(-?[0-9]+)')
_INTEGER = re.compile(r'%([\w.]+)' + re.escape(_INTEGER_MARKER) + r'(-?[0-9]+)\]\(\)')
_COLLECTIVES = {'vecops_comm::run', 'vecops_comm::consume'}
_SITES = re.compile(r'\bvecops_recipe_sites="([0-9,-]+)"')
_SCAN_ADDRESSES = re.compile(r'\bvecops_scan_plan_addresses="([0-9,-]+)"')
_EFFECT_ID = re.compile(r'\bvecops_effect_id=([0-9]+)')
_EFFECT_AFTER = re.compile(r'\bvecops_effect_after="([0-9,]+)"')
_SCAN_EFFECTS = re.compile(r'\bvecops_scan_effect_ids="([0-9,-]+)"')
_SCAN_AFTER = re.compile(r'\bvecops_scan_effect_after="([0-9,;-]+)"')


def collective_operands(instructions, prepared_actions=()):
  handles = {}
  for ordinal, instruction in enumerate(instructions):
    if ordinal in prepared_actions:
      # The paired native effect refers to the prepared lease by site ID.
      # Its original dispatcher identity is never emitted as an operand.
      continue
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
                   list(paths) if paths is not None else None,
                   getattr(lease,'graph_action_name',None),
                   getattr(lease,'graph_action_phase',None),
                   getattr(lease,'graph_action_token',None),
                   sorted(getattr(lease,'graph_action_after',()))])
  return result


def _verify_effect_column(line, ordinals, effects):
  active = ordinals[0] in effects
  if active and any(site>=0 and site not in effects for site in ordinals):
    raise ValueError('executor effect column has a missing row')
  after = [','.join(map(str,effects.get(site,()))) or '-' for site in ordinals]
  expected = (str(ordinals[0]) if active else None,
              after[0] if active and after[0]!='-' else None,
              ','.join(map(str,ordinals)) if active and len(ordinals)>1 else None,
              ';'.join(after) if active and len(ordinals)>1 else None)
  actual = tuple(match[1] if match else None for match in (
      field.search(line) for field in (_EFFECT_ID,_EFFECT_AFTER,_SCAN_EFFECTS,_SCAN_AFTER)))
  if actual!=expected:
    raise ValueError('executor graph effect dependencies changed')


def _site_edits(ir, plans, effects, *, exporting):
  seen = set()
  begin = 0
  for line in ir.splitlines(keepends=True):
    site, address, column = _SITES.search(line), _ADDRESS.search(line), _SCAN_ADDRESSES.search(line)
    if site or address or column:
      if not site or not address:
        raise ValueError('executor site has no native relocation or identifier')
      ordinals = list(map(int,site[1].split(',')))
      if ordinals[0]<0 or (len(ordinals)>1 and not column):
        raise ValueError('executor site column changed')
      _verify_effect_column(line,ordinals,effects)
      expected = []
      for row,ordinal in enumerate(ordinals):
        if ordinal==-1 and row==len(ordinals)-1:
          expected.append(0)
        elif ordinal not in plans or ordinal in seen:
          raise ValueError('unknown or duplicate executor relocation site')
        else:
          seen.add(ordinal)
          expected.append(plans[ordinal])
      for match,addresses in ((address,expected[:1]),(column,expected)):
        if match is None:
          continue
        original = ','.join(map(str,addresses))
        zero = ','.join('0' for _ in addresses)
        if match[1]!=(original if exporting else zero):
          raise ValueError('executor native relocation changed')
        low,high=match.span(1)
        yield begin+low,begin+high,zero if exporting else original
    begin+=len(line)
  if seen!=plans.keys():
    raise ValueError('executor site relocation count changed')


def _relocate(ir, names, values, addresses, *, exporting, columns=False, effects=None):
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

  if seen != names.keys():
    raise ValueError('executor relocation count changed')
  if columns:
    effect_dependencies = {site:after for site,_,after in effects or ()}
    if len(effect_dependencies)!=len(effects or ()):
      raise ValueError('duplicate executor effect site')
    edits.extend(_site_edits(ir,addresses,effect_dependencies,exporting=exporting))
  else:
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
    if next(remaining,None) is not None:
      raise ValueError('executor relocation count changed')
  # Every edit covers only its numeric token. Copy the unchanged IR once.
  parts = []
  cursor = 0
  for begin, end, replacement in sorted(edits):
    parts.extend((ir[cursor:begin], replacement))
    cursor = end
  parts.append(ir[cursor:])
  return ''.join(parts)


def export(ir, contract, plans, native_order, names, handles, noops,
           *, columns=False, scans=(), effects=None):
  if (native_order != sorted(plans) or len(names) != len(handles)
      or set(names.values()) != handles.keys()):
    return None
  try:
    addresses = ({n:plans[n][0].abi_address for n in native_order} if columns
                 else (plans[n][0].abi_address for n in native_order))
    ir = _relocate(ir,names,handles,addresses,exporting=True,columns=columns,effects=effects)
  except ValueError:
    return None
  packet = dict(version=2 if columns else 1, contract=contract, ir=ir,
                plans=plan_contract(plans), handles=names, noops=noops)
  if columns:
    packet.update(scans=list(scans),effects=effects)
  return packet


def restore(packet, contract, plans, handles, instruction_count):
  if (not isinstance(packet,dict) or packet.get('version') not in (1,2)
      or packet.get('contract') != contract):
    return None
  try:
    names, noops = packet['handles'], packet['noops']
    if (not isinstance(names,dict) or len(names) != len(handles)
        or set(names.values()) != handles.keys()
        or type(noops) is not int or not 0 <= noops <= instruction_count
        or packet['plans'] != plan_contract(plans)):
      return None
    columns = packet['version']==2
    if columns and (not isinstance(packet.get('scans'),list)
                    or len(packet['scans'])>instruction_count):
      return None
    addresses = ({n:plans[n][0].abi_address for n in plans} if columns
                 else (plans[n][0].abi_address for n in sorted(plans)))
    return _relocate(packet['ir'],names,handles,addresses,exporting=False,columns=columns,
                     effects=packet.get('effects')),noops
  except (ValueError, TypeError, KeyError, AttributeError):
    return None
