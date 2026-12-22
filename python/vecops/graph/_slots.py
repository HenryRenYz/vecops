# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Names for existing storage equivalence classes at the planner boundary."""


def canonicalize_slots(records, sources):
  # A tape can mention a storage that the lowered program never requests.
  # A synthetic restore prototype need not alias that dead occurrence. Name
  # each proven group at its first live requirement; never infer aliases from
  # equal shape, byte extent, symbolic storage number or physical address.
  names = {}
  for record in records:
    bindings = record['bindings']
    for requirement in record['requirements']:
      group = bindings.get(requirement.id)
      if group is not None and group.startswith('storage:'):
        names.setdefault(group, 'slot:' + record['call'] + '/' + requirement.id)
  if len(set(names.values())) != len(names):
    raise ValueError('duplicate logical definition of a storage slot')
  for record in records:
    bindings = record['bindings']
    for key, group in bindings.items():
      if group in names:
        bindings[key] = names[group]
  for old, new in names.items():
    if old in sources:
      sources[new] = sources.pop(old)
  return names
