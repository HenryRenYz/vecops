# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Run with two local ranks and an MPI-enabled Vecops installation."""
import os

import torch
import torch.distributed as dist

from vecops.distributed.mpi import initialize


def check_completed_inputs(rank, world):
    storage = torch.UntypedStorage
    inputs = []
    outputs = []
    works = []
    for iteration in range(16):
        source = torch.full((4096,), rank + iteration, dtype=torch.float32)
        output = torch.empty((world, source.numel()), dtype=source.dtype)
        inputs.append(source.untyped_storage()._weak_ref())
        outputs.append(output.untyped_storage()._weak_ref())
        works.append(dist.all_gather_into_tensor(output.flatten(), source, async_op=True))
        del source, output
        dist.barrier()
    ready = torch.empty(1, dtype=torch.int32)
    for _ in range(32):
        ready.fill_(sum(work.is_completed() for work in works))
        dist.all_reduce(ready)
        if ready.item() == world * len(works):
            break
    else:
        raise RuntimeError('the AllGather requests did not progress')
    retained = sum(not storage._expired(pointer) for pointer in inputs)
    assert all(not storage._expired(pointer) for pointer in outputs)
    for iteration, work in enumerate(works):
        result, = work.result()
        assert result.reshape(world, -1)[:, 0].tolist() == list(range(iteration, iteration + world))
    for pointer in inputs + outputs:
        storage._free_weak_ref(pointer)
    return retained


def main():
    torch.set_num_threads(1)
    if os.getenv('COMM_TEST_DEDICATED'):
        eligible = sorted(os.sched_getaffinity(0))
        rank = next(int(os.environ[name])
                    for name in ('PMI_RANK', 'PMIX_RANK', 'OMPI_COMM_WORLD_RANK')
                    if name in os.environ)
        os.environ['VECOPS_COMM_CPU'] = str(eligible[rank])
    session = initialize(address='127.0.0.1')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2
    marked = torch.full((1,), -1)
    stalled = dist.irecv(marked, 1, tag=123) if rank == 0 else None
    pointers = []
    storage = torch.UntypedStorage
    ready = torch.empty(1, dtype=torch.int32)
    for iteration in range(48):
        payload = torch.full((4096,), iteration if rank == 0 else -1, dtype=torch.float32)
        pointers.append(payload.untyped_storage()._weak_ref())
        work = dist.broadcast(payload, 0, async_op=True)
        for _ in range(32):
            ready.fill_(int(work.is_completed()))
            dist.all_reduce(ready)
            if ready.item() == world:
                break
        else:
            raise RuntimeError('the broadcast did not progress')
        assert payload[0].item() == iteration
        del work, payload
        dist.barrier()
    still_retained = sum(not storage._expired(pointer) for pointer in pointers)
    if stalled is not None:
        assert not stalled.is_completed()
    dist.barrier()
    if rank == 1:
        dist.isend(torch.tensor([47]), 0, tag=123).wait()
    else:
        assert stalled.wait() and marked.item() == 47
    dist.barrier()
    held_work_retained = check_completed_inputs(rank, world)
    print(f'rank {rank}, retained completed inputs with Work held = {held_work_retained}', flush=True)
    dist.destroy_process_group()
    session.finalize()
    assert all(storage._expired(pointer) for pointer in pointers)
    for pointer in pointers:
        storage._free_weak_ref(pointer)
    print(f'rank {rank}, retained completed buffers with recv pending = {still_retained}', flush=True)
    assert still_retained <= 3
    assert held_work_retained == 0


if __name__ == '__main__':
    main()
