# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Two-rank CPU protocol replay with identical payloads and explicit pinning."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import tempfile
import time
from types import SimpleNamespace

from ReplayGraphWorkspace import cpu_set


def worker(rank, args, directory):
    cpus = cpu_set(args.cpus[rank])
    os.sched_setaffinity(0, cpus)
    os.environ.update(VECOPS_THREAD_POOL='native', VECOPS_NUM_THREADS=str(len(cpus)),
                      VECOPS_THREAD_POOL_CPU_LIST=','.join(map(str, sorted(cpus))))
    combined = {}
    for protocol, port in zip(args.protocol, args.ports, strict=True):
        combined.update(measure_protocol(rank, cpus, SimpleNamespace(
            protocol=protocol, port=port, rounds=args.rounds, warmup=args.warmup,
            peer_bytes=args.peer_bytes)))
    Path(directory, f'{rank}.json').write_text(json.dumps(combined))


def measure_protocol(rank, cpus, args):
    import torch
    import torch.distributed as dist
    from vecops import distributed
    from vecops.graph import GraphCapture

    torch.set_num_threads(len(cpus))
    distributed.register_backend()
    dist.init_process_group('vecops', init_method=f'tcp://127.0.0.1:{args.port}',
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    peer = 1 - rank
    run = {}
    try:
        def measure(name, operation, *, result=None, expected=None):
            for _ in range(args.warmup):
                operation()
            dist.barrier()
            before = distributed.statistics()
            intervals = []
            for _ in range(args.rounds):
                start = time.monotonic_ns()
                operation()
                intervals.append((start, time.monotonic_ns()))
            after = distributed.statistics()
            if result is not None and not torch.all(result == expected).item():
                raise RuntimeError(f'{name} result differs on rank {rank}')
            run[name] = dict(samples=intervals, copy_bytes=after['copy_bytes']-before['copy_bytes'],
                             capacity_growths=after['capacity_growths']-before['capacity_growths'])
            dist.barrier()

        if args.protocol == 'collective':
            measure('eager-barrier', dist.barrier)
            source = torch.full((8,), rank + 1., dtype=torch.float32)
            destination = torch.empty_like(source)
            broadcast = source.clone()
            measure('eager-broadcast', lambda: dist.broadcast(broadcast, 0), result=broadcast, expected=1)

            def capture(name, operation):
                graph = GraphCapture(name)
                graph.capture_torch(operation, source, destination)
                return graph.compile_torch(native_operators=distributed.native_operators())

            def barrier(src, dst):
                distributed.launch('barrier', [], [])
                return src

            def sum_out(src, dst):
                distributed.launch('sum', [dst], [src])
                return dst

            def small_gather(src, dst):
                distributed.launch('all_gather', list(dst.unbind(0)), [src])
                return dst

            for name, operation, expected in (
                    ('resident-barrier', barrier, None),
                    ('resident-sum', sum_out, 3)):
                with_graph = capture(name, operation)
                measure(name, lambda: with_graph(source, destination),
                        result=destination if expected is not None else None, expected=expected)
                with_graph.close()

            destination = torch.empty((2, *source.shape), dtype=source.dtype)
            gather = capture('resident-small-gather', small_gather)
            measure('resident-small-gather', lambda: gather(source, destination),
                    result=destination, expected=torch.tensor([[1.], [2.]]))
            gather.close()
        elif args.protocol.startswith('packed-'):
            placement = args.protocol.removeprefix('packed-')
            count = args.peer_bytes // 2
            source = torch.stack([torch.full((count,), rank * 2 + target, dtype=torch.bfloat16)
                                  for target in range(2)])
            expected = torch.tensor([[rank], [2 + rank]], dtype=source.dtype)
            exchange = distributed.PageExchange((count,), source.dtype, placement=placement,
                                                operation='all_to_all')
            try:
                if placement == 'source':
                    destination = torch.empty_like(source)

                    def packed():
                        exchange.begin()
                        exchange.producer().copy_(source)
                        exchange.pull_into(destination)
                else:
                    destination = exchange.consumer()

                    def packed():
                        exchange.push_from(source)
                        exchange.retire()
                measure(args.protocol, packed, result=destination, expected=expected)
            finally:
                exchange.close()
        else:
            # Small mailbox traffic and the 740aa triangle payload bracket the
            # fixed SHM edge. Each leader sees the matching tag in both directions.
            count = args.peer_bytes // 2
            source = torch.full((count,), rank + 1., dtype=torch.bfloat16)
            destination = torch.empty_like(source)
            tag = 7

            def send_recv(src, dst):
                incoming = dist.irecv(dst, peer, tag=tag)
                outgoing = dist.isend(src, peer, tag=tag)
                incoming.wait()
                outgoing.wait()

            if args.protocol == 'mailbox':
                measure('p2p-mailbox', lambda: send_recv(source, destination),
                        result=destination, expected=peer+1)
                distributed.prepare_point_to_point(args.peer_bytes, 1)
                measure('p2p-fixed-slots', lambda: send_recv(source, destination),
                        result=destination, expected=peer+1)
            else:
                edges = [(0, 1, tag, args.peer_bytes, source.dtype), (1, 0, tag, args.peer_bytes, source.dtype)]
                graph = args.protocol == 'graph-edge'
                distributed.prepare_point_to_point_edges(edges, graph_payloads=graph)
                if graph:
                    zero = torch.zeros_like(source)

                    def produce(slot, src, bias):
                        torch.add(src, bias, out=slot)

                    send, wait = distributed.compile_send(peer, tag, source.shape, source.dtype, produce, (source, zero))
                    post, recv = distributed.compile_recv_into(peer, tag, destination)

                    def graph_send_recv():
                        post()
                        send(source, zero)
                        recv(destination)
                        wait()

                    measure('p2p-graph-edge', graph_send_recv, result=destination, expected=peer+1)
                else:
                    measure('p2p-bound-edge', lambda: send_recv(source, destination),
                            result=destination, expected=peer+1)
    finally:
        dist.destroy_process_group()
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpus', action='append', required=True)
    parser.add_argument('--protocol', action='append',
                        choices=('collective', 'mailbox', 'bound-edge', 'graph-edge',
                                 'packed-source', 'packed-destination'), required=True)
    parser.add_argument('--peer-bytes', type=int, default=64)
    parser.add_argument('--rounds', type=int, default=180)
    parser.add_argument('--warmup', type=int, default=45)
    args = parser.parse_args()
    sets = list(map(cpu_set, args.cpus))
    if len(sets) != 2 or not all(sets) or sets[0] & sets[1]:
        parser.error('provide two disjoint, nonempty CPU sets')
    if min(args.rounds, args.warmup, args.peer_bytes) <= 0 or args.peer_bytes % 2:
        parser.error('rounds and warmup must be positive, and peer bytes a positive multiple of two')
    if len(set(args.protocol)) != len(args.protocol):
        parser.error('select each protocol at most once per launch')
    from torch.multiprocessing import spawn

    with ExitStack() as listeners:
        args.ports = []
        for _ in args.protocol:
            listener = listeners.enter_context(socket.socket())
            listener.bind(('127.0.0.1', 0))
            args.ports.append(listener.getsockname()[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        capacity = Path(directory, 'capacity').resolve()
        capacity.mkdir(mode=0o700)
        os.environ['VECOPS_MEMORY_CAPACITY_DIRECTORY'] = str(capacity)
        spawn(worker, args=(args, directory), nprocs=2, join=True)
        ranks = [json.loads(Path(directory, f'{rank}.json').read_text()) for rank in range(2)]
    args.output.write_text(json.dumps(dict(cpus=args.cpus, rounds=args.rounds, ranks=ranks))+'\n')


if __name__ == '__main__':
    main()
