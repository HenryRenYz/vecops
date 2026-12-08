# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Measure planned SHM collective workspaces."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import tempfile
import time


def cpu_set(value):
    cpus = set()
    for field in value.split(','):
        first, _, last = field.partition('-')
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


@contextmanager
def pin_caller(cpus):
    os.sched_setaffinity(0, {min(cpus)})
    try:
        yield
    finally:
        os.sched_setaffinity(0, cpus)


def page_exchange_kernel(distributed, source, target, workers, *, planned_rank=None, following_barrier=False):
    import torch
    from vecops._arm_vector_state import get_vector_state
    from vecops.graph._pointwise import kernel

    def neg_into(inp, out):
        dtype = str(inp.dtype).removeprefix('torch.')
        compiled = kernel(6, inp.shape, inp.stride(), dtype, inp.shape, inp.stride(), dtype,
                          out.shape, out.stride(), dtype, workers, get_vector_state().env_token)
        sample = torch.empty_strided(inp.shape, inp.stride(), dtype=inp.dtype).zero_()
        result = torch.empty_strided(out.shape, out.stride(), dtype=out.dtype)
        compiled.explicit_torch_function()(sample, sample, result, 0.)
        operation, specs = compiled.explicit_torch_binding()
        return lambda x, y: operation(x, x, y, 0., *specs)

    if planned_rank is not None:
        produce, consume = neg_into(source, source), neg_into(target, target)

        def graph_exchange(inp, out):
            value = torch.empty_like(inp).fill_(planned_rank)
            producer = torch.empty_like(inp)
            consumer = torch.empty_like(out)
            result = torch.empty_like(out)
            produce(value, producer)
            distributed.launch('all_gather', list(consumer.unbind(0)), [producer])
            consume(consumer, result)
            if following_barrier:
                distributed.launch('barrier', [], [])
            return result

        return graph_exchange

    region = distributed.PageExchange(source.shape, source.dtype, operation='all_gather')
    producer, consumer = region.producer(), region.consumer()
    produce, consume = neg_into(source, producer), neg_into(consumer, target)

    def exchange(inp, out):
        region.begin()
        produce(inp, producer)
        region.publish()
        consume(consumer, out)
        region.retire()
        return out

    return exchange


def worker(rank, args, directory):
    cpus = cpu_set(args.cpus[rank])
    os.sched_setaffinity(0, cpus)
    os.environ.update(VECOPS_THREAD_POOL='native', VECOPS_NUM_THREADS=str(len(cpus)),
                      VECOPS_THREAD_POOL_CPU_LIST=','.join(map(str, sorted(cpus))))
    if any(case.startswith('shared-gather-planned') for case in args.case):
        os.environ['VECOPS_SHARED_PAGE_AUDIT'] = str(Path(directory, 'shared-audit'))
    import torch
    import torch.distributed as dist
    from vecops import distributed
    from vecops.graph import GraphCapture

    world = len(args.cpus)
    torch.set_num_threads(args.torch_threads or len(cpus))
    distributed.register_backend()
    address = f'tcp://127.0.0.1:{args.port}' if args.port else f'file://{directory}/store'
    dist.init_process_group('vecops', init_method=address,
                            rank=rank, world_size=world)
    samples = {}
    try:
        for case in args.case:
            planned_pages = case.startswith('shared-gather-planned')
            pages = case == 'shared-gather' or planned_pages
            if case == 'shard-gather' or pages:
                # 740aa Grid bias projection, BF16 [96, padded-768, 4].
                source = torch.full((96, 768, 4), rank, dtype=torch.bfloat16)
                target_shape = (world, 96, 768, 4) if pages else (96, world, 768, 4)
                target = torch.empty(target_shape, dtype=source.dtype)
                kind = 'all_gather'
                outputs = list(target.unbind(0 if pages else 1))
            else:
                # 740aa triangle exchanges of 1.125, 2.25 and 4.5 MiB per peer.
                count = int(case.removeprefix('shard-alltoall-')) * 589824
                source = torch.empty((world, count), dtype=torch.bfloat16)
                for peer in range(world):
                    source[peer].fill_(rank*world + peer)
                target = torch.empty_like(source)
                kind = 'all_to_all_single'
                outputs = [target]

            def collective(inp, out):
                targets = list(out.unbind(1)) if kind == 'all_gather' else [out]
                distributed.launch(kind, targets, [inp])
                return out

            if pages:
                collective = page_exchange_kernel(distributed, source, target, len(cpus),
                    planned_rank=rank if planned_pages else None,
                    following_barrier=case == 'shared-gather-planned-fence')

            def capture_graph():
                captured = GraphCapture('graph-workspace/'+case)
                captured.capture_torch(collective, source, target)
                return captured

            if planned_pages:
                from vecops.distributed._routing import for_backend
                routes = for_backend(distributed.backend())
                routes.shared_profile.clear()
                probe = capture_graph().compile_torch(borrow_outputs=True,
                            native_operators=distributed.native_operators())
                audit = Path(f'{directory}/shared-audit.{rank}.jsonl')
                row = json.loads(audit.read_text().splitlines()[-1])
                if row['case'] is None:
                    raise RuntimeError(f'shard gather did not meet the shared-page contract: {row}')
                # Compare the same forced route on both versions. This is not
                # a calibration database for choosing production AF3 routes.
                routes.shared_profile[row['case']] = {'copy':[100,100,100], 'source':[50,50,50]}
            profile = None
            if args.profile_prepare:
                from cProfile import Profile
                profile = Profile()
            start = time.monotonic_ns()
            captured = capture_graph()
            if profile is not None:
                profile.enable()
            replay = captured.compile_torch(borrow_outputs=planned_pages,
                                            native_operators=distributed.native_operators())
            if planned_pages and not replay.allocator_policy['shared_page_collectives']:
                raise RuntimeError('shard gather replay did not select graph-planned PageExchange')
            prepare_ns = time.monotonic_ns() - start
            if profile is not None:
                profile.disable()
                profile.dump_stats(str(args.output.with_suffix(f'.{case}.rank{rank}.pstats')))
            planned = replay.memory_program
            workspace_bytes = sum(binding.size_bytes for name, binding in planned.program.bindings.items()
                                  if name.startswith('collective-workspace:')) if planned else 0
            dist.barrier()
            for _ in range(args.warmup):
                result = replay(source, target)
            rounds = []
            from vecops._thread_pool import native_thread_pool_region
            affinity = pin_caller(cpus) if args.pin_caller else nullcontext()
            with affinity, native_thread_pool_region(len(cpus), enabled=args.active_pool):
                dist.barrier()
                stat_before = distributed.statistics()
                for _ in range(args.rounds):
                    begin = time.monotonic_ns()
                    result = replay(source, target)
                    rounds.append((begin, time.monotonic_ns()))
            stat_after = distributed.statistics()
            if stat_after['capacity_growths'] != stat_before['capacity_growths']:
                raise RuntimeError(f'{case} grew the transport workspace during replay')
            if case == 'shared-gather' and (max(replay.allocator_policy['native_island_sizes']) < 5 or
                    stat_after['copy_bytes'] != stat_before['copy_bytes']):
                raise RuntimeError('PageExchange must compose five resident actions with zero transport copies')
            if planned_pages and stat_after['copy_bytes'] != stat_before['copy_bytes']:
                raise RuntimeError('graph-planned PageExchange performed a transport copy')
            expected = [peer if kind == 'all_gather' else peer*world + rank for peer in range(world)]
            output_views = (list(result.unbind(0)) if planned_pages else
                            outputs if kind == 'all_gather' else list(target.unbind(0)))
            for view, value in zip(output_views, expected, strict=True):
                if not torch.all(view == value).item():
                    raise RuntimeError(f'{case} has an incorrect output from rank {rank}')
            samples[case] = dict(samples=rounds, prepare_ns=prepare_ns,
                                 planned_workspace_bytes=workspace_bytes,
                                 copy_bytes=stat_after['copy_bytes']-stat_before['copy_bytes'],
                                 row_copy_calls=stat_after['row_copy_calls']-stat_before['row_copy_calls'],
                                 row_copy_bytes=stat_after['row_copy_bytes']-stat_before['row_copy_bytes'],
                                 capacity_growths=stat_after['capacity_growths']-stat_before['capacity_growths'])
            if planned_pages:
                samples[case]['shared_page_collectives'] = replay.allocator_policy['shared_page_collectives']
            if pages and args.profile_shared_rounds:
                islands = replay.allocator_policy['native_island_sizes']
                island = max(range(len(islands)), key=islands.__getitem__)
                dist.barrier()
                traces = []
                for _ in range(args.profile_shared_rounds):
                    _, timing = replay.run_tensors((source, target), profile_native_island=island)
                    traces.append(timing)
                samples[case]['resident_phases'] = traces
            if planned_pages:
                del probe
            if hasattr(replay, 'close'):
                replay.close()
    finally:
        dist.destroy_process_group()
    Path(directory,f'rank-{rank}.json').write_text(json.dumps(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpus', action='append', required=True, help='CPU set, once for each rank')
    parser.add_argument('--case', action='append',
                        choices=('shard-gather', 'shard-alltoall-1', 'shard-alltoall-2', 'shard-alltoall-4', 'shared-gather',
                                 'shared-gather-planned', 'shared-gather-planned-fence'))
    parser.add_argument('--rounds', type=int, default=200)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--profile-prepare', action='store_true', help='record rank-local cold preparation profiles')
    parser.add_argument('--profile-shared-rounds', type=int, default=0,
                        help='profile native shared-page phases after timing rounds')
    parser.add_argument('--tcp', action='store_true', help='use a local TCPStore rendezvous')
    parser.add_argument('--pin-caller', action='store_true', help='keep the replay caller on lane zero during timing')
    parser.add_argument('--active-pool', action='store_true', help='keep native workers awake throughout timing')
    parser.add_argument('--torch-threads', type=int, help='limit ATen worker concurrency independently of the native team')
    args = parser.parse_args()
    args.case = args.case or ('shard-gather', 'shard-alltoall-1', 'shard-alltoall-2', 'shard-alltoall-4')
    sets = list(map(cpu_set, args.cpus))
    if len(sets) < 2 or sum(map(len, sets)) != len(set.union(*sets)):
        parser.error('provide at least two disjoint CPU sets')
    if args.rounds < 1 or args.warmup < 1:
        parser.error('rounds and warmup must be positive')
    if args.torch_threads is not None and not 1 <= args.torch_threads <= min(map(len, sets)):
        parser.error('ATen worker concurrency must fit within each rank CPU set')
    args.port = 0
    if args.tcp:
        from socket import socket
        with socket() as listener:
            listener.bind(('127.0.0.1', 0))
            args.port = listener.getsockname()[1]

    from torch.multiprocessing import spawn
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        capacity = Path(directory, 'capacity').resolve()
        capacity.mkdir(mode=0o700)
        os.environ['VECOPS_MEMORY_CAPACITY_DIRECTORY'] = str(capacity)
        spawn(worker, args=(args, directory), nprocs=len(sets), join=True)
        results = [json.loads(Path(directory, f'rank-{rank}.json').read_text()) for rank in range(len(sets))]
    args.output.write_text(json.dumps(dict(cpus=args.cpus, rounds=args.rounds, pin_caller=args.pin_caller,
                                           active_pool=args.active_pool, torch_threads=args.torch_threads,
                                           ranks=results))+'\n')


if __name__ == '__main__':
    main()
