# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Size-independent analyses. These records never authorize code or physical reuse."""
from hashlib import sha256


def _key(kind, fields):
  return kind + '-' + sha256(repr(fields).encode()).hexdigest()


def slots(tape, inputs, scans, refs, store):
  """Only def/use order determines the external tensor slots.

  Keep the exact factory predicate local. A scalar argument such as pin_memory
  can change the eligibility of an allocation without changing its data flow.
  """
  rows = ((tuple(refs(op.arguments)), tuple(refs(op.result))) for op in tape.instructions)
  outputs = tuple(refs(tape.output_leaves))
  scan_values = tuple(x for scan in scans for column in scan.rows for x in column)
  record = None
  if store is not None:
    rows = tuple(rows)
    key = _key('slots', (inputs, rows, scan_values, outputs))
    record = store.load(key)
  if (isinstance(record, list) and all(type(x) is str and x in tape.tensors for x in record)
      and len(set(record)) == len(record) and not set(inputs).intersection(record)):
    return record, True
  known = set(inputs)
  order = []

  def use(ids):
    for x in ids:
      if x not in known:
        known.add(x)
        order.append(x)

  for arguments, results in rows:
    use(arguments)
    known.update(results)
  use(scan_values)
  use(outputs)
  if store is not None:
    store.save(key, order)
  return order, False if store is not None else None


def ownership_key(execution, instructions, eligible, mutable, protected, contracts, outputs, factories, refs):
  """Project exactly the inputs of the lifetime and ownership proof.

  View compatibility is validated separately on every instantiation. Neither
  storage traffic nor lowered kernels can be recovered under this key.
  """
  from ._torch_effects import EFFECTS_VERSION
  events = [(e.id, e.index, [(u.tensor_id, u.access.value, e.payload_access(u).value) for u in e.uses])
            for e in execution.events]
  storages = [(s.id, s.external, s.persistent, tuple(s.tensors)) for s in execution.storages.values()]
  tensors = [(t.id, t.storage_id, t.escapes, t.metadata.requires_grad) for t in execution.tensors.values()]
  # Preserve argument positions for every native candidate, including repeated
  # operands and non-tensor positions. The provider admits only flat ABIs here.
  sites = [(i, tuple(pairs), [tuple(refs(a)) for a in instructions[i].arguments])
           for i, pairs in contracts.items()]
  return _key('ownership', (EFFECTS_VERSION, events, storages, tensors,
      [op.event_id for op in instructions], sites, sorted(protected), sorted(factories),
      [(i, a.id, b.id, out.id) for i, (_, a, b, out, _) in eligible.items()],
      sorted(mutable), [(i, [x.id for x in values]) for i, values in outputs.items()]))
