# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""MPI harness for ordered rank and host folds in one resident reduction."""
from contextlib import contextmanager
import json
import os
import sys
from threading import get_native_id
from time import perf_counter

import torch
import torch.distributed as dist

from vecops import distributed
from vecops.distributed._mpi_session import _launcher_hosts
from vecops.distributed._progress import communication_cpu
from vecops.graph import GraphCapture
from vecops.graph._metadata import bind_metadata, metadata_mode


def check_async_order(rank, size):
    value = torch.tensor([rank + 1.], dtype=torch.float32)
    gathered = torch.empty(size, dtype=value.dtype)
    dist.all_reduce(value)
    transmitted = torch.tensor([rank + 23.], dtype=value.dtype)
    dist.all_gather_into_tensor(gathered, transmitted)
    for _ in range(4):
        value.fill_(rank + 1.)
        reduced = dist.all_reduce(value, async_op=True)
        if rank % 2:
            reduced.wait()
        received = dist.all_gather_into_tensor(gathered, transmitted, async_op=True)
        received.wait()
        reduced.wait()
        assert value.item() == size * (size + 1) / 2
        assert torch.equal(gathered, torch.arange(size, dtype=value.dtype) + 23)


@contextmanager
def expected_owner(owner, dedicated):
    bridge = distributed.load_communication()
    counts = dict(cpu=0, mpi=0)
    bridge.begin_phase_trace()
    try:
        yield counts
    finally:
        receipt = bridge.end_phase_trace()
    assert not receipt['dropped_intervals']
    for interval in receipt['intervals']:
        if interval['kind'] == 'mpi':
            counts['mpi'] += 1
            assert interval['thread'] == owner, interval
        if interval['kind'] == 'cpu':
            counts['cpu'] += 1
            if dedicated:
                assert interval['thread'] != owner, interval
    assert counts['cpu'], 'the nonempty reduction produced no CPU operation intervals'


def run(case='float32'):
    os.environ['VECOPS_COMM_PROFILE_PHASES'] = '1'
    session = distributed.initialize_mpi()
    rank, size = session.rank, session.size
    assert not distributed.backend().is_local
    comm_cpu = communication_cpu()
    dedicated = comm_cpu >= 0
    owner = distributed.statistics()['progress_owner_tid']
    if dedicated:
        assert owner != get_native_id() and os.sched_getaffinity(owner) == {comm_cpu}
    else:
        assert owner == get_native_id()
    if case == 'float32':
        check_async_order(rank, size)
    dtype, kind, reduction = {
        'float32': (torch.float32, 'sum', dist.ReduceOp.SUM),
        'int32': (torch.int32, 'product', dist.ReduceOp.PRODUCT),
        'float64': (torch.float64, 'min', dist.ReduceOp.MIN),
    }[case]

    def views():
        if case == 'float32':
            backing = torch.empty(786434, dtype=dtype)
            return backing[:-1], backing[1:]
        backing = torch.empty((259, 98), dtype=dtype)
        return backing[:, ::2], backing[:, 1::2]

    source, target = views()

    def inputs(value, generation, peer=rank):
        if dtype.is_floating_point:
            value.fill_((peer + generation) / 3)
            value[:12:3] = (2**24, 1, -2**24, 1)[peer % 4]
            value[1:12:3] = -0.0
            value[2:12:3] = float('nan') if peer == 1 else 1.0
        else:
            value.fill_(2**24 + peer + generation)
        return value

    hosts = {}
    for peer, identity in enumerate(_launcher_hosts(size)):
        hosts.setdefault(identity, []).append(peer)

    def numerical_reference(generation):
        accumulate = {'sum': torch.add, 'product': torch.mul, 'min': torch.minimum}[kind]
        result = None
        for peers in hosts.values():
            partial = torch.zeros(source.shape, dtype=dtype) if case == 'float32' else None
            for peer in peers:
                row = inputs(torch.empty(source.shape, dtype=dtype), generation, peer)
                partial = row if partial is None else accumulate(partial, row)
            result = partial if result is None else accumulate(result, partial)
        return result

    def function(output, value):
        return distributed.launch(kind, [output], [value], output=output)

    # Capture registers a strided plan. Keep the ordinary contiguous reference
    # admitted before the group's layout seal as well.
    reference = torch.empty(source.shape, dtype=dtype)
    distributed.backend().prepare(kind, [reference], [reference], [], [], 0)
    plan = GraphCapture(f'resident-mixed-reduction-{case}')
    with metadata_mode() as mode:
        plan.capture_torch_metadata(function, mode.from_tensor(target), mode.from_tensor(source))
    bind_metadata(plan, (target, source))
    graph = plan.compile_torch(native_operators=distributed.native_operators())
    try:
        assert any(key.endswith('/reduction-scratch') for key in graph.memory_program.program.bindings)
        distributed.seal()
        assert [action[1] for action in graph.native_graph_actions()] == ['comm.reduce']
        intervals = []
        eager_mpi = graph_mpi = 0
        for generation in range(4):
            expect = inputs(reference, generation)
            with expected_owner(owner, dedicated) as eager:
                dist.all_reduce(expect, op=reduction)
            eager_mpi += eager['mpi']
            independent = numerical_reference(generation)
            assert torch.allclose(expect, independent, rtol=0, atol=0, equal_nan=True), rank
            inputs(source, generation)
            with expected_owner(owner, dedicated) as replay:
                started = perf_counter()
                actual = graph.run_tensors((target, source))
                intervals.append(perf_counter()-started)
            graph_mpi += replay['mpi']
            assert actual.data_ptr() == target.data_ptr()
            assert torch.allclose(actual, expect, rtol=0, atol=0, equal_nan=True), rank
            if dtype.is_floating_point:
                assert torch.equal(actual.signbit(), expect.signbit())
            source, target = views()
        actions = graph.native_graph_actions()
        assert len(actions) == 1 and actions[0][-1] >= 4 * 3, actions
        print(json.dumps(dict(rank=rank, size=size, case=case, dedicated=dedicated,
                              progress_owner_tid=owner, eager_mpi=eager_mpi, graph_mpi=graph_mpi,
                              actions=actions, wall_seconds=intervals)), flush=True)
    finally:
        graph.close()
        dist.destroy_process_group()
        session.finalize()


if __name__ == '__main__':
    run(sys.argv[2] if len(sys.argv) > 2 else 'float32')
