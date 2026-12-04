# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Run through MPI under the real job's host roster and memory authority."""

import ctypes
import json
import os
import time

import torch
import torch.distributed as dist

from vecops import distributed as vd


def run():
    session = vd.initialize_mpi()
    rank, size = session.rank, session.size
    assert size >= 2
    assert dist.get_backend() == 'vecops'
    native = vd.backend()

    for epoch in range(4):
        source = torch.arange(rank + 1, dtype=torch.int32) + 1000 * epoch + 10 * rank
        backing = [torch.full((peer + 1, 2), -1, dtype=source.dtype) for peer in range(size)]
        output = [tensor[:, 0] for tensor in backing]
        handle = native.prepare('all_gather', output, [source], [], [], 0)
        if epoch == 0:
            receipt = native.route_receipt(handle)
            for edge in receipt['edges']:
                assert (edge['transport'] == 'mpi') == (edge['source_host'] != edge['destination_host'])
            print('VECOPS_ROUTE ' + json.dumps(receipt), flush=True)
        torch.ops.vecops_comm.run(handle, output, [source])
        for peer, part in enumerate(backing):
            expected = torch.arange(peer + 1, dtype=source.dtype) + 1000 * epoch + peer * 10
            assert torch.equal(part[:, 0], expected) and (part[:, 1] == -1).all()

    first_output = torch.empty(size, dtype=torch.int64)
    second_output = torch.empty_like(first_output)
    first_input = torch.tensor([rank], dtype=torch.int64)
    second_input = first_input + 19
    first = dist.all_gather_into_tensor(first_output, first_input, async_op=True)
    second = dist.all_gather_into_tensor(second_output, second_input, async_op=True)
    second.wait()
    first.wait()
    assert torch.equal(first_output, torch.arange(size)) and torch.equal(second_output, first_output + 19)

    handle = native.prepare('all_gather_into_tensor', [first_output], [first_input], [], [], 0)
    tickets = [
        torch.ops.vecops_comm.start_publication([first_output], [first_input], handle),
        torch.ops.vecops_comm.start_publication([second_output], [second_input], handle),
    ]
    # On a mixed group the later wait must also drive any older local range
    # still awaiting publication or retirement on the rank's event loop.
    torch.ops.vecops_comm.wait_publication(tickets[1], [second_output], [second_input], handle)
    torch.ops.vecops_comm.wait_publication(tickets[0], [first_output], [first_input], handle)
    assert torch.equal(first_output, torch.arange(size)) and torch.equal(second_output, first_output + 19)

    library = torch.library.Library('vecops_test_mixed_consumer', 'DEF')
    library.define('consume(Tensor addresses, Tensor(a!) output) -> ()')
    def consume(addresses, destination):
        for index, address in enumerate(addresses.tolist()):
            destination[index] = ctypes.c_int64.from_address(address).value
    library.impl('consume', consume, 'CPU')
    borrowed = torch.empty(size, dtype=torch.int64)
    for epoch in range(2):
        vd.consume_all_gather(first_input + epoch, borrowed,
                              'vecops_test_mixed_consumer::consume', owners=(library,))
        assert torch.equal(borrowed, torch.arange(size) + epoch)

    receivers = [0, size - 1]
    shape = sum(range(1, size + 1)) if rank in receivers else 0
    directed = torch.empty(shape, dtype=source.dtype)
    vd.all_gatherv_to(directed, source, range(1, size + 1), receivers)
    if rank in receivers:
        expected = torch.cat([torch.arange(peer + 1, dtype=source.dtype) + 3000 + 10 * peer
                              for peer in range(size)])
        assert torch.equal(directed, expected)

    outbound = [torch.full(((rank + peer) % 3, 3), 10 * rank + peer, dtype=torch.int32)
                for peer in range(size)]
    inbound = [torch.full(((rank + peer) % 3, 6), -1, dtype=torch.int32) for peer in range(size)]
    dist.all_to_all([tensor[:, ::2] for tensor in inbound], outbound)
    for peer, tensor in enumerate(inbound):
        assert (tensor[:, ::2] == 10 * peer + rank).all() and (tensor[:, 1::2] == -1).all()

    size_per_peer = 7
    splits = [size_per_peer] * size
    outbound = torch.arange(size * size_per_peer, dtype=torch.int32) + 10000 * rank
    inbound = torch.empty_like(outbound)
    vd.launch('all_to_all_single', [inbound], [outbound], output=inbound,
              output_splits=splits, input_splits=splits, async_op=True).wait()
    for peer, tensor in enumerate(inbound.view(size, size_per_peer)):
        expected = torch.arange(size_per_peer, dtype=outbound.dtype) + rank * size_per_peer + 10000 * peer
        assert torch.equal(tensor, expected)

    for uneven in (False, True):
        counts = [(rank + peer) % 3 + 1 if uneven else 2 for peer in range(size)]
        packed = torch.full((sum(counts), 6), -1, dtype=torch.int32)
        for peer, part in enumerate(packed[:, ::2].split(counts)):
            part.fill_(100 * rank + peer)
        result = torch.full_like(packed, -2)
        sources, destinations = packed[:, ::2], result[:, ::2]
        vd.launch('all_to_all_single', [destinations], [sources], output=destinations,
                  output_splits=counts, input_splits=counts, async_op=True).wait()
        for peer, part in enumerate(result[:, ::2].split(counts)):
            assert (part == 100 * peer + rank).all()
        assert (result[:, 1::2] == -2).all()

    payload = torch.tensor([812 if rank == size - 1 else -1])
    dist.broadcast(payload, src=size - 1)
    assert payload.item() == 812
    # In a hierarchical plan, a receive into shared backing must publish to
    # the other local ranks during the compute interval, before any wait.
    large = torch.full((1024,), 81 if rank == 0 else -1, dtype=torch.int64)
    route = native.route_receipt(native.prepare('broadcast', [large], [large], [], [], 0))
    edges = route['edges']
    ingress = (any(edge['transport'] == 'mpi' and edge['destination'] == rank for edge in edges) and
               any(edge['transport'] == 'local' and edge['source'] == rank and edge['dependency'] is not None
                   for edge in edges))
    dist.barrier()
    before_delay = native.statistics()
    published = before_delay['owner_ready_publications']
    if rank == 0:
        time.sleep(0.2)
    pending = dist.broadcast(large, src=0, async_op=True)
    if ingress and int(os.environ.get('VECOPS_COMM_CPU', '-1')) >= 0:
        deadline = time.monotonic() + 5
        while native.statistics()['owner_ready_publications'] == published and time.monotonic() < deadline:
            time.sleep(.01)
        after_delay = native.statistics()
        assert after_delay['owner_ready_publications'] > published
        if 'profile_owner_no_progress_skips' in before_delay:
            assert after_delay['profile_owner_no_progress_skips'] > before_delay['profile_owner_no_progress_skips']
        print(f'VecOps rank {rank} published a delayed ingress before wait', flush=True)
    pending.wait()
    assert (large == 81).all()
    dist.scatter(payload, [torch.tensor([900 + peer]) for peer in range(size)] if rank == 0 else None, src=0)
    assert payload.item() == 900 + rank
    payload.fill_(rank + 1)
    dist.all_reduce(payload)
    assert payload.item() == size * (size + 1) // 2
    assert vd.broadcast_metadata({'case': 7} if rank == size - 1 else None, src=size - 1) == {'case': 7}
    assert not native.preparation_consensus(rank != size - 1)
    assert native.preparation_consensus(True)

    if rank == 0:
        message = torch.tensor([107])
        pending = vd.send(message, size - 1, tag=357, async_op=True)
        message.zero_()
        pending.wait()
    elif rank == size - 1:
        message = torch.zeros(1, dtype=torch.int64)
        vd.recv(message, 0, tag=357)
        assert message.item() == 107
    edges = [(peer, (peer + 1) % size, 531, 8, torch.int64) for peer in range(size)]
    vd.prepare_point_to_point_edges(edges, graph_payloads=True)
    outgoing = torch.tensor([rank], dtype=torch.int64)
    zeros = torch.zeros_like(outgoing)
    incoming = torch.empty_like(outgoing)
    def producer(slot, source, zero):
        torch.add(source, zero, out=slot)
    send_prepared, finish_prepared = vd.compile_send(
        (rank + 1) % size, 531, outgoing.shape, outgoing.dtype, producer, (outgoing, zeros))
    post_prepared, read_prepared = vd.compile_recv_into((rank - 1) % size, 531, incoming)
    for step in range(2):
        outgoing.fill_(rank + 100 * step)
        post_prepared()
        send_prepared(outgoing, zeros)
        read_prepared(incoming)
        finish_prepared()
        assert incoming.item() == (rank - 1) % size + 100 * step

    dist.barrier()
    del native
    dist.destroy_process_group()
    session.finalize()
    assert first_output[0].item() == 0
    assert tickets[1].numel() > 0  # Finished graph tickets may outlive transport shutdown.
    print(f'VecOps rank {rank}/{size} passed', flush=True)


if __name__ == '__main__':
    run()
