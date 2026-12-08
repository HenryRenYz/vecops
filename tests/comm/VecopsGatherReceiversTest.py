# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exercise receiver-owned Gather outputs under the job's MPI process group."""

from itertools import product
import json

import torch
import torch.distributed as dist

from vecops import distributed
from vecops.graph import GraphCapture
from vecops.graph._metadata import metadata_mode
from vecops.graph._template import export_capture, restore_capture, restore_metadata_capture


def _view(length, strided):
    if strided:
        backing = torch.full((2 * length,), -1, dtype=torch.int32)
        return backing[::2], backing[1::2]
    return torch.full((length,), -1, dtype=torch.int32), None


def _arguments(rank, counts, receivers, input_strided, output_strided, joined):
    value, guard = _view(counts[rank], input_strided)
    guards = [guard]
    outputs = []
    if rank in receivers:
        for length in (sum(counts),) if joined else counts:
            output, guard = _view(length, output_strided)
            outputs.append(output)
            guards.append(guard)
    return value, tuple(outputs), tuple(x for x in guards if x is not None)


def _capture(name, operands, counts, receivers, kind, restore):
    def body(value, compute_source, compute_target, *outputs):
        work = distributed.launch(kind, outputs, (value,), output_splits=counts,
                                  gather_receivers=receivers, async_op=True)
        torch.add(compute_source, 1, out=compute_target)
        work.wait()
        return outputs

    capture = GraphCapture(name)
    capture.capture_torch(body, *operands)
    if restore:
        owner = torch.nn.Module()
        packet = json.loads(json.dumps(export_capture(capture, owner, operands)))
        starts = [recipe for recipe in packet['collectives'].values()
                  if recipe['operation'] == 'vecops_comm::start_publication']
        start, = starts
        assert start['options']['gather_receivers'] == list(receivers), start
        assert start['options']['output_splits'] == list(counts), start
        stale = json.loads(json.dumps(packet))
        for recipe in stale['collectives'].values():
            recipe['version'] = 1
            recipe['options'].pop('gather_receivers', None)
        try:
            restore_capture(GraphCapture(name + '/stale'), stale, owner, operands)
        except ValueError as error:
            assert 'unsupported collective template contract' in str(error), error
        else:
            raise AssertionError('accepted a stale collective recipe')
        with metadata_mode():
            try:
                restore_metadata_capture(GraphCapture(name + '/stale-metadata'), stale, owner, operands)
            except ValueError as error:
                assert 'unsupported collective template contract' in str(error), error
            else:
                raise AssertionError('accepted a stale collective metadata recipe')
        capture = restore_capture(GraphCapture(name + '/restored'), packet, owner, operands)
    return capture.compile_torch(native_operators=distributed.native_operators(), native_pointwise=True,
                                 borrow_outputs=True)


def exercise(rank, size):
    assert size >= 3, 'use enough ranks for a nonreceiver and two directed receivers'
    native = distributed.backend()
    reports = []
    for rooted in (False, True):
        receivers = (size - 1,) if rooted else (1, size - 1)
        counts = (5,) * size if rooted else tuple(0 if peer == 2 else peer + 3 for peer in range(size))
        for input_strided, output_strided in product((False, True), repeat=2):
            joined = not rooted and input_strided != output_strided
            kind = 'all_gatherv' if joined else 'all_gather'
            value, outputs, guards = _arguments(rank, counts, receivers, input_strided, output_strided, joined)
            compute_source = torch.tensor([1., 3.])
            compute_target = torch.empty_like(compute_source)
            operands = (value, compute_source, compute_target, *outputs)
            options = (list(counts), [], 0, list(receivers))
            plan = native.prepare(kind, list(outputs), [value], *options)
            if joined and output_strided and rank in receivers:
                overlapping = torch.empty(1, dtype=value.dtype).expand(sum(counts))
                try:
                    native.prepare(kind, [overlapping], [value], *options)
                except RuntimeError as error:
                    assert 'overlapping joined AllGather output view' in str(error), error
                else:
                    raise AssertionError('joined Gather accepted overlapping output shards')
            edges = native.route_receipt(plan)['edges']
            payload = [edge for edge in edges if edge['bytes']]
            assert all(edge['destination'] in receivers for edge in payload), payload
            if not native.is_local and rank not in receivers and counts[rank]:
                assert any(edge['source'] == rank for edge in payload), payload

            def reset(epoch):
                value.copy_(torch.arange(counts[rank], dtype=value.dtype) + 10 * rank + epoch * 100)
                for output in outputs:
                    output.fill_(-1)

            def check(epoch):
                assert torch.equal(value, torch.arange(counts[rank], dtype=value.dtype) + 10 * rank + epoch * 100)
                if rank in receivers:
                    expected = [torch.arange(n, dtype=value.dtype) + 10 * peer + epoch * 100
                                for peer, n in enumerate(counts)]
                    if joined:
                        expected = [torch.cat(expected)]
                    assert all(torch.equal(observed, prescribed)
                               for observed, prescribed in zip(outputs, expected, strict=True))
                else:
                    assert not outputs
                assert all((guard == -1).all() for guard in guards)

            for epoch in (1, 2):
                reset(epoch)
                if rooted:
                    work = dist.gather(value, gather_list=list(outputs) or None, dst=receivers[0], async_op=epoch == 2)
                else:
                    out = outputs[0] if joined and outputs else list(outputs) or None
                    work = distributed.all_gatherv_to(out, value, counts, receivers, async_op=epoch == 2)
                if epoch == 2:
                    work.wait()
                check(epoch)

            for restored in (False, True):
                name = f'gather/{rooted}/{input_strided}/{output_strided}/{restored}'
                graph = _capture(name, operands, counts, receivers, kind, restore=restored)
                try:
                    actions = graph.native_graph_actions()
                    assert [action[1] for action in actions] == ['comm.submit', 'comm.await'], actions
                    for epoch in (3, 4):
                        reset(epoch)
                        compute_target.zero_()
                        before = native.statistics().get('profile_mpi_post_calls')
                        graph.run_tensors(operands)
                        check(epoch)
                        assert torch.equal(compute_target, compute_source + 1)
                        if not native.is_local and not counts[rank] and rank not in receivers and before is not None:
                            assert native.statistics()['profile_mpi_post_calls'] == before
                finally:
                    graph.close()
            reports.append(dict(rooted=rooted, input_strided=input_strided, output_strided=output_strided,
                                joined=joined, mpi_edges=sum(edge['transport'] == 'mpi' for edge in payload),
                                shm_edges=sum(edge['transport'] == 'local' for edge in payload)))
    if native.is_local:
        counts = (5,) * size
        receivers = (size - 1,)
        bridge = distributed.load_communication()
        for kind in ('receivers', 'counts', None):
            declared_receivers = (1, *receivers) if kind == 'receivers' and rank == 0 else receivers
            declared_counts = (6, *counts[1:]) if kind == 'counts' and rank == 0 else counts
            value, outputs, _ = _arguments(rank, declared_counts, declared_receivers, False, False, False)
            plan = native.prepare('all_gather', list(outputs), [value], list(declared_counts), [], 0,
                                  list(declared_receivers))
            assert bridge.graph_publication_consensus(plan, True) == (kind is None)

    receivers = (size - 1,)
    counts = (1,) * size
    value = torch.tensor([complex(rank, rank + 1)], dtype=torch.complex64)
    outputs = tuple(torch.empty_like(value) for _ in counts) if rank in receivers else ()
    distributed.all_gatherv_to(list(outputs) or None, value, counts, receivers)
    compute_source = torch.ones(2)
    operands = (value, compute_source, torch.empty_like(compute_source), *outputs)
    graph = _capture('gather/complex', operands, counts, receivers, 'all_gather', restore=False)
    try:
        assert graph.native_graph_actions() == []
        graph.run_tensors(operands)
        assert [output.item() for output in outputs] == (
            [complex(peer, peer + 1) for peer in range(size)] if rank in receivers else [])
    finally:
        graph.close()
    return dict(cases=reports, complex_graph_fallback=True,
                cold_mismatch_checks=native.is_local)


if __name__ == '__main__':
    session = distributed.initialize_mpi()
    try:
        print(json.dumps(dict(rank=session.rank, **exercise(session.rank, session.size))), flush=True)
        dist.barrier()
    except BaseException:
        import traceback
        traceback.print_exc()
        session.abort()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        session.finalize()
