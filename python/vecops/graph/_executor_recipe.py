# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Serialized Torch graph bodies with process-local native operands removed."""
import hashlib
import json


VERSION = 5

COLLECTIVE_PLAN_OPERANDS = {
    'vecops_comm::run': 0,
    'vecops_comm::consume': 0,
    'vecops_comm::start_publication': 2,
    'vecops_comm::wait_publication': 3,
}


def collective_operands(instructions, prepared_actions=(), *, folded_starts=()):
  """Collect the handles of dispatcher operands that will be emitted into IR."""
  handles = {}
  for ordinal, instruction in enumerate(instructions):
    if ordinal in prepared_actions:
      # The paired native effect refers to the prepared lease by site ID.
      # Its original dispatcher identity is never emitted as an operand.
      continue
    name = instruction.function._schema.name
    if ordinal in folded_starts:
      # The synchronous run at the matching wait consumes the plan.
      if name != 'vecops_comm::start_publication':
        return None
      continue
    if name.startswith('vecops_comm::'):
      position = COLLECTIVE_PLAN_OPERANDS.get(name)
      if (position is None or position >= len(instruction.arguments)
          or type(instruction.arguments[position]) is not int):
        return None
      handles[ordinal] = instruction.arguments[position]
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


def _receipt(packet):
  # Bind the validated operand table to the exact address-free image,
  # including effect sites. Never persist the objects or current addresses.
  digest = hashlib.sha256(packet['ir'].encode())
  metadata = [packet[key] for key in ('handles', 'plans', 'contract', 'noops')]
  digest.update(json.dumps([metadata, packet.get('effects'), packet.get('scans')],
                           separators=(',', ':'), sort_keys=True).encode())
  return digest.hexdigest()


def export(ir, contract, plans, sites, handles, noops, *, scans=(), effects=None):
  """Only logical slot numbers occur in the IR and effect operands."""
  if sorted(sites) != sorted(plans):
    return None
  packet = dict(version=VERSION, contract=contract, ir=ir, plans=plan_contract(plans),
                handles=sorted(handles), noops=noops, scans=list(scans), effects=effects)
  packet['receipt'] = _receipt(packet)
  return packet


def restore(packet, contract, plans, handles, instruction_count):
  if not isinstance(packet, dict) or packet.get('version') != VERSION or packet.get('contract') != contract:
    return None
  try:
    noops = packet['noops']
    if (packet['handles'] != sorted(handles) or type(noops) is not int
        or not 0 <= noops <= instruction_count or packet['plans'] != plan_contract(plans)
        or not isinstance(packet['scans'], list) or len(packet['scans']) > instruction_count
        or packet['receipt'] != _receipt(packet)):
      return None
    return packet['ir'], noops
  except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
    return None
