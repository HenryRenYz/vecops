# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""MPI process groups driven by the rank's Vecops communication owner."""

import socket
import traceback

from ._build import load
from ._progress import communication_cpu, progress_context

BACKEND = 'vecops_mpi'


def pack_contiguous(tensor):
  """Use a direct MPI operand or pack it into graph-plannable storage."""
  if tensor.is_contiguous():
    return tensor
  import torch
  packed = torch.empty_like(tensor, memory_format=torch.contiguous_format)
  packed.copy_(tensor)
  return packed


def prepare_copies(kind, outputs, inputs):
  """Describe direct or staged byte transport before recording a launch.

  The current provider contract takes contiguous runs. Packing/unpacking use
  ordinary tensor operators on the compute team and appear in the memory plan.
  """
  import torch

  output_views = list(outputs)
  inplace = kind in {'broadcast', 'sum'}
  input_views = [] if inplace else [pack_contiguous(tensor) for tensor in inputs]
  copies = []
  for index, tensor in enumerate(outputs):
    if tensor.is_contiguous():
      continue
    if inplace:
      if len(outputs) != 1 or (inputs and (len(inputs) != 1 or tensor is not inputs[0])):
        raise ValueError('MPI in-place collective requires one tensor')
      temporary = pack_contiguous(tensor)
    else:
      temporary = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    output_views[index] = temporary
    copies.append((tensor, temporary))
  return output_views, input_views, copies


def initialize(*, rank=None, world_size=None, address=None):
  """Bootstrap MPI and register a CPU world using the preselected provider.

  All ranks enter before creating other groups on the same communication
  owner. The TCP store is used for c10d and SHM bootstrap metadata.
  """
  import torch.distributed as dist

  module = load()
  if not hasattr(module, 'MpiSession'):
    raise RuntimeError('set VECOPS_COMM_MPI_CXX before loading Vecops communication')
  if dist.is_initialized():
    raise RuntimeError('initialize Vecops MPI before any c10d world')
  session = module.MpiSession(progress_context(communication_cpu()))
  try:
    if rank is not None and rank != session.rank or world_size is not None and world_size != session.size:
      raise ValueError(f'MPI rank/world {session.rank}/{session.size} differs from {rank}/{world_size}')

    def create(options, _):
      return module.mpi_backend(session, options.group_rank, options.group_size,
                                options.global_ranks_in_group)

    dist.Backend.register_backend(BACKEND, create, extended_api=True, devices=['cpu'])
    if session.size == 1:
      store = dist.HashStore()
    else:
      if session.rank == 0:
        host = address or socket.gethostname()
        store = dist.TCPStore(host, 0, session.size, is_master=True, wait_for_workers=False)
        session.share_store_address(host, store.port)
      else:
        host, port = session.share_store_address('', 0)
        store = dist.TCPStore(host, port, session.size)
    dist.init_process_group(BACKEND, store=store, rank=session.rank, world_size=session.size)
  except BaseException:
    traceback.print_exc()
    session.abort()
    raise
  return session
