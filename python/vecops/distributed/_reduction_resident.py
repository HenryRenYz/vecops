# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold adapter for resident reductions recorded by the ordinary backend."""
from math import prod
from dataclasses import dataclass


@dataclass
class _ReductionAction:
  native: object
  code: object
  argument_paths = ('1:0', '2:0')
  graph_action_name = 'comm.reduce'
  _workspace = 'reduction-scratch'

  @property
  def abi_address(self):
    return self.native.abi_address

  @property
  def buffer_requirements(self):
    size = self.native.workspace_bytes
    if not size:
      return ()
    return (dict(name=self._workspace, bytes=size, alignment=self.native.workspace_alignment,
                 replicas=1, replica_stride=0, domain='global', retained=False),)

  def activate_buffers(self, bindings, owner):
    if not self.native.workspace_bytes:
      if bindings:
        raise ValueError('host-local reduction has no private workspace')
      return
    if bindings.keys() != {self._workspace}:
      raise ValueError('mixed reduction needs its exact planned partial rows')
    workspace = bindings[self._workspace]
    self.native.bind_workspace(workspace['address'], workspace['bytes'], owner)

  def suspend_buffers(self):
    self.native.suspend_workspace()


def prepare(module, identity, outputs, inputs, describe):
  if len(outputs) != 1 or len(inputs) != 1:
    return None
  output, source = describe(outputs[0]), describe(inputs[0])
  sizes = source.shape
  count = prod(sizes)
  if not count:
    return None
  eligible = (sizes == output.shape and source.dtype == output.dtype
              and all(str(t.device) == 'cpu' for t in (source, output)))
  workers, ordered_sum = module.reduction_workers(identity, eligible)
  if not workers:
    return None
  from vecops._arm_vector_state import get_vector_state
  from vecops._dtype import normalize_dtype
  from vecops.graph._ordered_sum import prepare_ordered_sum_lane
  from vecops.graph._output_transfer import prepare_byte_copy_lane

  error, copy, sum_kernel, copy_code, sum_code = None, 0, 0, None, None
  try:
    token = get_vector_state().env_token
    copy, copy_code = prepare_byte_copy_lane(workers, token)
    if ordered_sum:
      sum_kernel, sum_code = prepare_ordered_sum_lane(workers, token)
  except Exception as failure:
    error = failure
  try:
    native = module.prepare_reduction(identity, source.logical_bytes, workers,
                                      int(normalize_dtype(source.dtype.removeprefix('torch.'))),
                                      copy, sum_kernel)
  except RuntimeError as failure:
    if error is not None:
      raise error from failure
    raise
  lease = _ReductionAction(native, (copy_code, sum_code))
  return lease, [2, 1], [0, 0], []
