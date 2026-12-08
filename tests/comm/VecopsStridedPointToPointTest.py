# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Exercise the same eager P2P view contract on local and remote edges."""

from collections import Counter
from itertools import product
import json
from time import monotonic
import traceback

import torch
import torch.distributed as dist

from vecops import distributed as vd
from vecops.distributed._progress import communication_cpu


def _buffer(count, strided, dtype):
    step = 2 if strided else 1
    backing = torch.full((step * count + 5,), -17, dtype=dtype)
    view = backing[2:2 + step * count:step]
    guards = (backing[:2], backing[2 + step * count:])
    if strided:
        guards += (backing[3:2 + step * count:2],)
    return view, guards


def _poll(work):
    deadline = monotonic() + 10
    while not work.is_completed():
        assert monotonic() < deadline, 'point-to-point did not finish while polling'


def _transfer(peer, rank, count, input_strided, output_strided, tag, *, paired):
    dtype = torch.int32
    source, source_guards = _buffer(count, input_strided, dtype)
    first, first_guards = _buffer(count, output_strided, dtype)
    second, second_guards = _buffer(count, output_strided, dtype)
    source.copy_(torch.arange(count, dtype=dtype) + 100 * rank)
    bridge = vd.load_communication()
    bridge.begin_phase_trace()
    first_work = vd.recv(first, peer, tag=tag, async_op=True)
    send = vd.send(source, peer, tag=tag, async_op=True)
    source.add_(1000)
    # A paired SHM sender can advance the first receive while waiting for
    # peer credit. Paired SHM receivers have only one live lease per edge.
    second_send = vd.send(source, peer, tag=tag, async_op=True)
    if paired:
        _poll(first_work)
    second_work = vd.recv(second, peer, tag=tag, async_op=True)
    source.fill_(-23)

    assert second_work.wait() is second
    assert torch.equal(second, torch.arange(count, dtype=dtype) + 100 * peer + 1000)
    second.fill_(-31)
    assert second_work.is_completed() and second_work.wait() is second
    assert second.eq(-31).all()
    second_send.wait()
    _poll(first_work)
    assert torch.equal(first, torch.arange(count, dtype=dtype) + 100 * peer)
    # Reopening the completed Work would overwrite this sentinel if unpack
    # ran a second time through the other completion entry point.
    first.fill_(-29)
    assert first_work.wait() is first and first_work.is_completed()
    assert first.eq(-29).all()
    send.wait()
    receipt = bridge.end_phase_trace()
    assert not receipt['dropped_intervals']
    spans = receipt['intervals']
    sites = Counter(span['site'] for span in spans)
    if sites['mpi.request']:
        assert sites['eager.p2p_snapshot'] == (2 if count else 0), sites
        assert sites['eager.p2p_wire_allocate'] == (2 if count and output_strided else 0), sites
        assert sites['eager.p2p_unpack'] == (2 if count and output_strided else 0), sites
        assert not sites['shm.p2p_layout_copy'], sites
        owner = vd.statistics().get('progress_owner_tid')
        if communication_cpu() >= 0 and owner is not None:
            assert all(span['thread'] == owner for span in spans if span['site'] == 'mpi.request')
            assert all(span['thread'] != owner for span in spans if span['kind'] == 'cpu')
    else:
        assert not sites['eager.p2p_snapshot'] and not sites['eager.p2p_unpack'], sites
        assert bool(sites['shm.p2p_layout_copy']) == bool(count and (input_strided or output_strided)), sites
    assert all(guard.eq(-17).all().item() for guard in source_guards + first_guards + second_guards)
    return sites


def _mismatch_then_retry(peer, rank):
    tag = 173
    bridge = vd.load_communication()
    bad, guards = _buffer(13, True, torch.float32)
    bridge.begin_phase_trace()
    receive = vd.recv(bad, peer, tag=tag, async_op=True)
    send = vd.send(torch.arange(13, dtype=torch.int32), peer, tag=tag, async_op=True)
    _poll(receive)
    try:
        receive.wait()
    except RuntimeError as error:
        assert 'dtype or size mismatch' in str(error), error
    else:
        raise AssertionError('P2P accepted a mismatched wire dtype')
    send.wait()
    trace = bridge.end_phase_trace()
    assert all(not span['site'].startswith('eager.p2p_unpack') for span in trace['intervals'])
    assert all(view.eq(-17).all() for view in (*guards, bad))
    _transfer(peer, rank, 13, True, True, tag, paired=False)


def _multidimensional(peer, rank):
    # Broadcasted reads are legal. A non-overlapping permuted receiver is
    # written in logical order, retaining the alternating columns.
    source = (torch.arange(6, dtype=torch.int32)[:, None] + 10 * rank).expand(6, 2)
    backing = torch.full((4, 6), -17, dtype=source.dtype)
    output = backing[::2].T
    receive = vd.recv(output, peer, tag=174, async_op=True)
    send = vd.send(source, peer, tag=174, async_op=True)
    receive.wait()
    send.wait()
    assert torch.equal(output, (torch.arange(6, dtype=source.dtype)[:, None] + 10 * peer).expand(6, 2))
    assert backing[1::2].eq(-17).all()


def exercise(rank, size):
    assert size == 5
    pairs = ((0, 2), (3, 4))
    peer = next((b if a == rank else a for a, b in pairs if rank in (a, b)), None)
    # Large enough for the unprepared overflow arena and for multiple CPU
    # lanes. Repeat equivalent sizes with cold paired endpoints.
    regimes = (('dynamic', (0, 11, 2**18 + 13)), ('paired', (0, 11, 2**18 + 13)))
    checked = 0
    traced = Counter()
    overflow = vd.statistics()['p2p_dynamic_allocations']
    for arm, (name, counts) in enumerate(regimes):
        cases = list(product(counts, (False, True), (False, True)))
        tags = [110 + 20 * arm + i for i in range(len(cases))]
        if name == 'paired':
            vd.prepare_point_to_point_edges([(src, dst, tag, case[0] * 4, torch.int32)
                                             for a, b in pairs for src, dst in ((a, b), (b, a))
                                             for tag, case in zip(tags, cases)])
        if peer is not None:
            for bad in (torch.empty(1).expand(11), torch.empty((2, 1)).expand(2, 1 << 20),
                        torch.empty(8).as_strided((4, 5), (1, 1))):
                try:
                    vd.recv(bad, peer, tag=109, async_op=True)
                except (ValueError, RuntimeError) as error:
                    assert 'overlapping point-to-point output view' in str(error), error
                else:
                    raise AssertionError('P2P accepted a multiply-written receive view')
            for tag, (count, input_strided, output_strided) in zip(tags, cases):
                traced.update(_transfer(peer, rank, count, input_strided, output_strided, tag,
                                        paired=name == 'paired'))
                checked += 1
        dist.barrier()
    vd.prepare_point_to_point_edges([])
    mismatch_retry = bool(traced['mpi.request'])
    if mismatch_retry:
        _mismatch_then_retry(peer, rank)
    if peer is not None:
        _multidimensional(peer, rank)
    overflow = vd.statistics()['p2p_dynamic_allocations'] - overflow
    assert overflow == (8 if peer is not None and not mismatch_retry else 0), overflow
    return dict(checked=checked, mpi_mismatch_retry=mismatch_retry,
                multidimensional=peer is not None, shm_overflow_sends=overflow, trace=dict(traced))


if __name__ == '__main__':
    session = vd.initialize_mpi()
    try:
        print(json.dumps(dict(rank=session.rank, **exercise(session.rank, session.size))), flush=True)
    except BaseException:
        traceback.print_exc()
        session.abort()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        session.finalize()
