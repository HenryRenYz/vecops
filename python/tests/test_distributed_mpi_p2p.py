# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

"""Run on two MPI hosts with VECOPS_TEST_MPI_P2P=1 in either owner mode."""

import os
from time import monotonic
import traceback

import pytest


def _mismatched_and_valid_messages(vd, torch, peer):
    # Exact-length wrong dtype, wrong length above eager-provider thresholds,
    # an equal-length byte stream with a different local shape, and empty.
    sources = [
        torch.full((8,), 5 + peer, dtype=torch.int32),
        torch.full((1 << 20,), 19 + peer, dtype=torch.int32),
        torch.full((16, 8), 23 + peer, dtype=torch.float32),
        torch.empty(0, dtype=torch.int32),
    ]
    outputs = [
        torch.full((8,), -37., dtype=torch.float32),
        torch.full((512,), -37, dtype=torch.int32),
        torch.full((128,), -37., dtype=torch.float32),
        torch.empty(0, dtype=torch.int32),
    ]
    tag = 209
    recvs = [vd.recv(output, peer, tag=tag, async_op=True) for output in outputs]
    sends = [vd.send(source, peer, tag=tag, async_op=True) for source in sources]
    # Later waits must advance earlier failures and preserve per-tag order.
    for index in reversed(range(len(recvs))):
        if index < 2:
            with pytest.raises(RuntimeError, match="dtype or size mismatch"):
                recvs[index].wait()
            assert outputs[index].eq(-37).all()
        else:
            assert recvs[index].wait() is outputs[index]
    for work in reversed(sends):
        work.wait()
    assert outputs[2].eq(24 - peer).all()


def _independent_tags(vd, torch, peer):
    earlier = torch.empty(1, dtype=torch.int32)
    later = torch.empty_like(earlier)
    recv_earlier = vd.recv(earlier, peer, tag=215, async_op=True)
    recv_later = vd.recv(later, peer, tag=217, async_op=True)
    send_later = vd.send(torch.full_like(later, 41), peer, tag=217, async_op=True)
    deadline = monotonic() + 10
    while not (recv_later.is_completed() and send_later.is_completed()):
        assert monotonic() < deadline
    recv_later.wait()
    send_later.wait()
    assert later.item() == 41
    send_earlier = vd.send(torch.full_like(earlier, 47), peer, tag=215, async_op=True)
    recv_earlier.wait()
    send_earlier.wait()
    assert earlier.item() == 47


def _snapshot_before_wait(vd, torch, rank, peer):
    count = (1 << 18) + 13
    backing = torch.full((count + 6,), -1, dtype=torch.int32)
    payload = backing[3:3 + count]
    empty = backing[3:3]
    signal = torch.zeros((), dtype=torch.int32)
    expected = torch.arange(count, dtype=torch.int32)
    edges = [(0, 1, 221, payload.nbytes, payload.dtype), (0, 1, 222, 0, empty.dtype)]
    for prepared in (False, True):
        if prepared:
            vd.prepare_point_to_point_edges(edges)
        if rank == 0:
            payload.copy_(expected)
            data_work = vd.send(payload, peer, tag=221, async_op=True)
            empty_work = vd.send(empty, peer, tag=222, async_op=True)
            payload.fill_(-2)
            # The receiver does not post the payload receive until mutation
            # has happened. This independent tag does not wait for either send.
            vd.send(signal, peer, tag=223)
            empty_work.wait()
            data_work.wait()
        else:
            vd.recv(signal, peer, tag=223)
            data_work = vd.recv(payload, peer, tag=221, async_op=True)
            empty_work = vd.recv(empty, peer, tag=222, async_op=True)
            empty_work.wait()
            data_work.wait()
            assert torch.equal(payload, expected)
            assert backing[:3].eq(-1).all() and backing[-3:].eq(-1).all()
            payload.fill_(-1)
    vd.prepare_point_to_point_edges([])


def _prepared_and_reconfigured(vd, torch, rank, peer):
    tag = 211
    scalar = torch.float32
    source = torch.empty((16, 8), dtype=scalar)
    target = torch.empty(128, dtype=scalar)
    wrong = scalar if rank == 0 else torch.int32
    with pytest.raises(RuntimeError, match="endpoint agreement failed"):
        vd.prepare_point_to_point_edges([(0, 1, tag, source.nbytes, wrong)], graph_payloads=True)
    with pytest.raises(RuntimeError, match="endpoint agreement failed"):
        vd.prepare_point_to_point_edges([(0, 1, tag, source.nbytes, scalar)], graph_payloads=(rank == 0))
    vd.prepare_point_to_point_edges([(0, 1, tag, source.nbytes, scalar)], graph_payloads=True)

    if rank == 0:
        submit, wait = vd.compile_send(peer, tag, source.shape, scalar,
                                       lambda slot, tensor: slot.copy_(tensor), (source,))
    else:
        post, export = vd.compile_recv_into(peer, tag, target)
    before = vd.statistics().get("profile_mpi_post_calls")
    for i in range(3):
        if rank == 0:
            source.fill_(31 + i)
            if i == 1:
                vd.send(source, peer, tag=tag)
            else:
                submit(source)
                wait()
        elif i == 2:
            vd.recv(target, peer, tag=tag)
        else:
            post()
            export(target)
        if rank == 1:
            assert target.eq(31 + i).all()
    if before is not None:
        assert vd.statistics()["profile_mpi_post_calls"] - before == 3

    vd.prepare_point_to_point_edges([], graph_payloads=False)
    with pytest.raises(RuntimeError, match="graph layout must be prepared"):
        if rank == 0:
            vd.compile_send(peer, tag, source.shape, scalar,
                            lambda slot, tensor: slot.copy_(tensor), (source,))
        else:
            vd.compile_recv_into(peer, tag, target)
    replacement = torch.full((99,), 57 if rank == 0 else 0, dtype=torch.int32)
    if rank == 0:
        vd.send(replacement, peer, tag=tag)
    else:
        vd.recv(replacement, peer, tag=tag)
        assert replacement.eq(57).all()

    vd.prepare_point_to_point_edges([(0, 1, tag, replacement.nbytes, torch.int32)])
    if rank == 0:
        with pytest.raises(RuntimeError, match="graph layout must be prepared"):
            vd.compile_send(peer, tag, replacement.shape, replacement.dtype,
                            lambda slot, tensor: torch.add(tensor, 0, out=slot), (replacement,))
    before = vd.statistics().get("profile_mpi_post_calls")
    if rank == 0:
        vd.send(replacement.fill_(63), peer, tag=tag)
    else:
        vd.recv(replacement, peer, tag=tag)
        assert replacement.eq(63).all()
    if before is not None:
        assert vd.statistics()["profile_mpi_post_calls"] - before == 1


@pytest.mark.skipif(os.environ.get("VECOPS_TEST_MPI_P2P") != "1",
                    reason="requires an explicit two-rank MPI allocation across two hosts")
def test_mpi_tagged_tensor_contract():
    import torch
    import torch.distributed as dist
    from vecops import distributed as vd
    from vecops.distributed._progress import communication_cpu, replay_owner

    session = vd.initialize_mpi()
    try:
        assert session.size == 2
        # With VECOPS_COMM_CPU pinned by the launcher the same nonempty
        # prepared/eager messages and the 4 MiB rejection drain must pass.
        assert replay_owner().dedicated == (communication_cpu() >= 0)
        _mismatched_and_valid_messages(vd, torch, 1 - session.rank)
        _independent_tags(vd, torch, 1 - session.rank)
        _snapshot_before_wait(vd, torch, session.rank, 1 - session.rank)
        _prepared_and_reconfigured(vd, torch, session.rank, 1 - session.rank)
    except BaseException:
        traceback.print_exc()
        session.abort()
    dist.destroy_process_group()
    session.finalize()
