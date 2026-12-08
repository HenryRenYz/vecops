# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Tagged CPU messages progress independently of the collective queue."""
from datetime import timedelta

import pytest


def _worker(rank, rendezvous, capacity, mode):
    import torch
    import torch.distributed as dist
    from vecops import distributed, memory

    torch.set_num_threads(2)
    options = memory.native.LinuxRuntimeOptions()
    options.capacity_directory = capacity
    options.participant = f"p2p-rank-{rank}"
    runtime = memory.Runtime.discover(options=options)
    distributed.register_backend()
    with memory.use_runtime(runtime):
        dist.init_process_group("vecops", init_method="file://" + rendezvous,
                                rank=rank, world_size=2, timeout=timedelta(seconds=20))
        peer = 1 - rank
        native = distributed.backend()
        try:
            if mode in {"abandon_default", "abandon_prepared"}:
                if mode == "abandon_prepared":
                    distributed.prepare_point_to_point(8, rank)
                    distributed.seal()
                store = dist.distributed_c10d._get_default_store()
                if rank:
                    work = dist.irecv(torch.empty(2), peer, tag=4)
                    send = dist.isend(torch.ones(2), peer, tag=4)
                    send.wait()
                    store.set("p2p-send-completed", "1")
                    store.get("p2p-recv-abandoned")
                    with pytest.raises(RuntimeError, match="peer aborted"):
                        work.wait()
                else:
                    work = dist.irecv(torch.empty(2), peer, tag=4)
                    store.get("p2p-send-completed")
                    del work
                    store.set("p2p-recv-abandoned", "1")
                return
            if mode == "mismatch":
                store = dist.distributed_c10d._get_default_store()
                if rank:
                    work = dist.irecv(torch.empty(2), peer, tag=4)
                    with pytest.raises(RuntimeError, match="dtype or size mismatch"):
                        work.wait()
                    store.set("p2p-mismatch-observed", "1")
                else:
                    work = dist.isend(torch.ones(2, dtype=torch.int32), peer, tag=4)
                    work.wait()
                    store.get("p2p-mismatch-observed")
                    with pytest.raises(RuntimeError, match="peer aborted"):
                        dist.isend(torch.ones(2), peer, tag=5)
                return
            messages = [(7, 0), (9, 113), (7, 11), (7, 7), (10, 221184 // 4)]
            if mode in {"overflow", "prepared_large"}:
                messages = [(7, 0), (7, (1 << 20) // 4)]
            if mode.startswith("graph"):
                from vecops.distributed import compile_recv, compile_recv_into, compile_send

                shape = (33, 3) if mode != "graph" else (32, 3)
                dtype = {"graph_int32": torch.int32, "graph_bfloat16": torch.bfloat16,
                         "graph_complex64": torch.complex64}.get(mode, torch.float32)
                x, y = torch.ones(shape, dtype=dtype), torch.ones(shape, dtype=dtype)
                edges = [(rank_id, 1 - rank_id, 7, x.nbytes, dtype) for rank_id in range(2)]
                distributed.prepare_point_to_point_edges(edges, graph_payloads=True)

                def produce(slot, a, b):
                    torch.add(a, b, out=slot)

                bridge = distributed.load_communication()
                from vecops.graph import GraphCapture
                compile_graph = GraphCapture.compile_torch
                produced_nodes = []

                def record(capture, **options):
                    replay = compile_graph(capture, **options)
                    if capture.name == "p2p-send":
                        produced_nodes.append(replay.allocator_policy["native_pointwise_nodes"])
                    return replay

                GraphCapture.compile_torch = record

                with pytest.raises(ValueError, match="outputs cannot alias"):
                    compile_recv(peer, 7, shape, x.dtype, lambda slot: slot[1:], ())
                with pytest.raises(ValueError, match="read-only"):
                    compile_recv(peer, 7, shape, x.dtype, lambda slot: (slot.zero_(), None)[1], ())
                with pytest.raises(ValueError, match="complete prepared payload"):
                    compile_send(peer, 7, shape, x.dtype, lambda slot: None, ())

                if dtype == torch.int32:
                    from vecops import language as T
                    from vecops._byte_transfer import prepare_affine_byte_copy

                    @T.template
                    def update(slot: T.Tensor(shape, dtype=T.int32, access="inout")):
                        T.store(slot[0, :], T.load(slot[0, :]) + 1)

                    @T.template
                    def incomplete(slot: T.Tensor(shape, dtype=T.int32, access="output"),
                                   source: T.Tensor(shape, dtype=T.int32)):
                        T.store(slot[0, :], T.load(source[0, :]))

                    for kernel, arguments in ((update, ()), (incomplete, (x,))):
                        mutate = T.compile(kernel).explicit_torch_function()
                        with pytest.raises(ValueError, match="must populate|complete prepared payload"):
                            compile_send(peer, 7, shape, dtype, mutate, arguments)

                    copy = prepare_affine_byte_copy(x)
                    with pytest.raises(ValueError, match="must populate|complete prepared payload"):
                        compile_send(peer, 7, shape, dtype,
                                     lambda slot, source: copy(source[1:], slot[1:]), (x,))
                    bytes_copy = prepare_affine_byte_copy(x.view(torch.uint8))
                    with pytest.raises(ValueError, match="must populate|complete prepared payload"):
                        compile_send(peer, 7, shape, dtype,
                                     lambda slot, source: bytes_copy(source.view(torch.uint8), slot.view(torch.uint8)),
                                     (x,))
                    with pytest.raises(ValueError, match="read-only"):
                        compile_recv(peer, 7, shape, dtype, lambda slot, source: copy(source, slot), (x,))

                send, wait = compile_send(peer, 7, shape, x.dtype, produce, (x, y))
                post, recv = compile_recv(peer, 7, shape, x.dtype, lambda slot: slot * 2, ())
                distributed.seal()
                saved = []
                for value in (10, 20, 30):
                    post()
                    send(x.fill_(value + rank), y)
                    saved.append(recv())
                    wait()
                for value, result in zip((10, 20, 30), saved):
                    assert torch.equal(result, torch.full_like(x, 2 * (value + peer + 1)))
                output = torch.empty((2, *shape), dtype=dtype)[1]
                post_copy, recv_copy = compile_recv_into(peer, 7, output)
                post_copy()
                send(x.fill_(40 + rank), y)
                recv_copy(output)
                wait()
                assert torch.equal(output, torch.full_like(x, 41 + peer))
                assert produced_nodes == ([1] if dtype in (torch.float32, torch.bfloat16) else [0])
                assert not hasattr(bridge, "p2p_send_add") and not hasattr(bridge, "p2p_recv_copy")
                rebound = torch.empty((2, *shape), dtype=dtype)[1]
                post_copy()
                send(x.fill_(50 + rank), y)
                recv_copy(rebound)
                wait()
                assert torch.equal(rebound, torch.full_like(x, 51 + peer))
                assert torch.equal(output, torch.full_like(x, 41 + peer))
                stats = distributed.statistics()
                assert stats["p2p_graph_sends"] == stats["p2p_graph_receives"] == 5
                assert stats["p2p_dynamic_allocations"] == 0
                if mode == "graph_bfloat16":
                    values = torch.arange(x.numel(), dtype=dtype).reshape(shape)
                    post_copy()
                    send(values + rank, values * -0.5)
                    recv_copy(output)
                    wait()
                    assert torch.equal(output, values * 0.5 + peer)
                return
            paired = mode == "paired"
            prepared = mode == "prepared"
            if paired:
                edges = [(0, 1, 7, 8, torch.int32), (1, 0, 7, 8, torch.int32)]
                with pytest.raises(RuntimeError, match="edge agreement failed"):
                    distributed.prepare_point_to_point_edges(edges if rank == 0 else edges[:1])
                distributed.prepare_point_to_point_edges(edges)
                distributed.seal()
                for value in (10, 20, 30):
                    source = torch.full((2,), value + rank, dtype=torch.int32)
                    first = torch.empty_like(source)
                    receive = dist.irecv(first, peer, tag=7)
                    send = dist.isend(source, peer, tag=7)
                    source.fill_(value + rank + 1000)
                    assert send.is_completed()
                    send.wait()
                    # Both ranks submit their next snapshot before waiting
                    # the old receive. The prior slot still needs receiver
                    # retirement, so the caller must advance its own receive.
                    send = dist.isend(source, peer, tag=7)
                    source.zero_()
                    send.wait()
                    assert receive.is_completed()
                    receive.wait()
                    receive.wait()
                    second = torch.empty_like(first)
                    receive = distributed.recv(second, peer, tag=7, async_op=True)
                    assert receive.wait() is second
                    assert receive.is_completed()
                    assert first.tolist() == [value + peer] * 2
                    assert second.tolist() == [value + peer + 1000] * 2
                stats = distributed.statistics()
                assert stats["p2p_prepared_edges"] == 2
                assert stats["p2p_prepared_sends"] == stats["p2p_prepared_receives"] == 6
                assert stats["p2p_dynamic_allocations"] == 0
                return
            if prepared or mode == "prepared_large":
                collective = torch.tensor([rank + 1.0])
                dist.all_reduce(collective)  # keep the collective plan valid after seal.
                distributed.prepare_point_to_point(max(count for _, count in messages) * 4, 1)
                distributed.seal()
            if mode == "overflow":
                dist.barrier()
                baseline = sum(group.committed_bytes for group in runtime.snapshot().groups)
                dist.barrier()
            runs = 2 if prepared or mode == "prepared_large" else 1
            for iteration in range(runs):
                received = [torch.empty(count, dtype=torch.int32) for _, count in messages]
                recvs = [dist.irecv(tensor, peer, tag=tag)
                         for tensor, (tag, _) in zip(received, messages)]
                sends = []
                for i, (tag, count) in enumerate(messages):
                    source = torch.full((count,), 100 * rank + i + 1000 * iteration, dtype=torch.int32)
                    sends.append(dist.isend(source, peer, tag=tag))
                    source.fill_(-1)
                for work in reversed(sends):
                    assert work.is_completed()
                    work.wait()
                for work in reversed(recvs):
                    work.wait()
                    work.wait()
                for i, tensor in enumerate(received):
                    assert torch.equal(tensor, torch.full_like(tensor, 100 * peer + i + 1000 * iteration))
            extra_messages = 0
            if mode == "overflow":
                dist.barrier()
                assert sum(group.committed_bytes for group in runtime.snapshot().groups) > baseline
                target = torch.empty(1, dtype=torch.int32)
                receive = dist.irecv(target, peer, tag=8)
                send = dist.isend(torch.tensor([rank], dtype=torch.int32), peer, tag=8)
                send.wait()
                receive.wait()
                assert target.item() == peer
                dist.barrier()
                assert sum(group.committed_bytes for group in runtime.snapshot().groups) == baseline
                extra_messages = 1
            collective = torch.tensor([rank + 1.0])
            dist.all_reduce(collective)
            assert collective.item() == 3
            stats = distributed.statistics()
            assert stats["sends"] == stats["receives"] == len(messages) * runs + extra_messages
            payload = (sum(count for _, count in messages) * runs + extra_messages) * 4
            assert stats["p2p_send_bytes"] == stats["p2p_receive_bytes"] == payload
            assert stats["p2p_staging_slots"] == (1 if runs == 2 else 5)
            assert stats["p2p_dynamic_allocations"] == (1 if mode == "overflow" else 0)
        finally:
            dist.destroy_process_group()
            shutdown = native.statistics()
            assert shutdown["shutdown_confirmed"], shutdown["shutdown_error"]
            assert sum(group.committed_bytes for group in runtime.snapshot().groups) == 0


@pytest.mark.parametrize("mode", ["default", "prepared", "paired", "overflow", "prepared_large",
                                  "graph", "graph_bfloat16",
                                  "graph_int32", "graph_complex64",
                                  "mismatch", "abandon_default", "abandon_prepared"])
def test_tagged_point_to_point(tmp_path, mode):
    import torch.multiprocessing as mp
    from vecops.distributed import load_communication

    load_communication()
    mp.spawn(_worker, args=(str(tmp_path / "store"), str(tmp_path / "capacity"), mode),
             nprocs=2, join=True)
