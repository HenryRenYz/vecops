# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""MPI harness for ordered rank and host folds in one resident reduction."""
import json
import os
import sys
from time import perf_counter

import torch
import torch.distributed as dist

from vecops import distributed
from vecops.distributed._mpi_session import _launcher_hosts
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


def run(case='float32'):
    session = distributed.initialize_mpi()
    rank, size = session.rank, session.size
    assert not distributed.backend().is_local
    dedicated = 'VECOPS_COMM_CPU' in os.environ
    if case == 'float32' and not dedicated:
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
    try:
        graph = plan.compile_torch(native_operators=distributed.native_operators())
    except RuntimeError as error:
        if not dedicated or 'copy-free MPI owner' not in str(error):
            raise
        original = inputs(reference, 0).clone()
        try:
            dist.all_reduce(reference, op=reduction)
        except RuntimeError as eager_error:
            assert 'copy-free MPI owner' in str(eager_error), eager_error
            assert torch.allclose(reference, original, rtol=0, atol=0, equal_nan=True)
        else:
            raise AssertionError('eager reduction accepted an unqualified MPI owner')
        print(json.dumps(dict(rank=rank, size=size, rejected=str(error), eager_rejected=True)), flush=True)
        dist.destroy_process_group()
        session.finalize()
        return
    assert not dedicated
    try:
        assert any(key.endswith('/reduction-scratch') for key in graph.memory_program.program.bindings)
        distributed.seal()
        assert [action[1] for action in graph.native_graph_actions()] == ['comm.reduce']
        intervals = []
        for generation in range(4):
            expect = inputs(reference, generation)
            dist.all_reduce(expect, op=reduction)
            independent = numerical_reference(generation)
            assert torch.allclose(expect, independent, rtol=0, atol=0, equal_nan=True), rank
            inputs(source, generation)
            started = perf_counter()
            actual = graph.run_tensors((target, source))
            intervals.append(perf_counter()-started)
            assert actual.data_ptr() == target.data_ptr()
            assert torch.allclose(actual, expect, rtol=0, atol=0, equal_nan=True), rank
            if dtype.is_floating_point:
                assert torch.equal(actual.signbit(), expect.signbit())
            source, target = views()
        actions = graph.native_graph_actions()
        assert len(actions) == 1 and actions[0][-1] >= 4 * 3, actions
        print(json.dumps(dict(rank=rank, size=size, case=case, actions=actions, wall_seconds=intervals)), flush=True)
    finally:
        graph.close()
        dist.destroy_process_group()
        session.finalize()


if __name__ == '__main__':
    run(sys.argv[2] if len(sys.argv) > 2 else 'float32')
