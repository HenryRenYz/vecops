# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Run with two local ranks and an MPI-enabled Vecops installation."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import os
import threading
import time

import torch
import torch.distributed as dist

from vecops.distributed.mpi import BACKEND, initialize


def main():
    torch.set_num_threads(1)
    if os.getenv('COMM_TEST_DEDICATED'):
        rank = next(int(os.environ[name])
                    for name in ('PMI_RANK', 'PMIX_RANK', 'OMPI_COMM_WORLD_RANK')
                    if name in os.environ)
        os.environ['VECOPS_COMM_CPU'] = str(sorted(os.sched_getaffinity(0))[rank])
    session = initialize(address='127.0.0.1')
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    retired = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for iteration in range(24):
            group = dist.new_group([0, 1], backend=BACKEND)
            expected = 1000 + iteration
            if rank == 0:
                result = torch.empty(1, dtype=torch.int64)
                work = dist.irecv(result, 1, group=group)
                entered = threading.Event()

                def wait():
                    entered.set()
                    return work.wait(timedelta(seconds=5)) if iteration % 2 else work.wait()

                waiting = pool.submit(wait)
                assert entered.wait(timeout=5)
                dist.barrier()
                dist.destroy_process_group(group)
                assert waiting.result(timeout=5) and result.item() == expected
                retired.append(work)
            else:
                dist.barrier()
                time.sleep(0.002)
                assert dist.isend(torch.tensor([expected]), 0, group=group).wait()
                dist.destroy_process_group(group)
    dist.destroy_process_group()
    session.finalize()
    assert all(work.is_completed() and work.wait() for work in retired)
    print(f'rank {rank}: concurrent wait drained; completed work remains usable', flush=True)


if __name__ == '__main__':
    main()
