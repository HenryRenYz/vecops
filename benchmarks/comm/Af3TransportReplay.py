# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Replay communication shapes from the AF3 workload manifest under a rank launcher."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace


def rank_value(*variables, default=None):
    for name in variables:
        if name in os.environ:
            return int(os.environ[name])
    if default is not None:
        return default
    raise ValueError(f'launcher did not set any of {variables}')


def pin(args):
    local = rank_value('LX_LOCAL_RANK', 'LOCAL_RANK', 'OMPI_COMM_WORLD_LOCAL_RANK',
                       'PMI_LOCAL_RANK', 'PMI_RANK', default=0)
    if args.cpu_sets:
        granted = set(json.loads(args.cpu_sets)[local])
    else:
        granted = os.sched_getaffinity(0)
    cpus = sorted(granted)
    if len(cpus) != args.compute + args.comm_workers:
        raise ValueError(f'rank {local} has {len(cpus)} granted CPUs, expected {args.compute + args.comm_workers}')
    if args.comm_workers:
        comm = cpus[-1] if args.comm_cpu is None else args.comm_cpu
        if comm not in granted:
            raise ValueError(f'communication CPU {comm} is outside rank {local} grant')
        compute = [cpu for cpu in cpus if cpu != comm]
        os.environ['VECOPS_COMM_CPU'] = str(comm)
    else:
        if args.comm_cpu is not None:
            raise ValueError('--comm-cpu requires --comm-workers=1')
        comm = None
        compute = cpus
        os.environ.pop('VECOPS_COMM_CPU', None)
    os.sched_setaffinity(0, compute)
    if os.sched_getaffinity(0) != set(compute):
        raise ValueError(f'rank {local} could not bind its full compute set: {compute}')
    os.environ.update(VECOPS_NUM_THREADS=str(args.compute), VECOPS_THREAD_POOL=args.thread_pool,
                      VECOPS_THREAD_POOL_CPU_LIST=','.join(map(str, compute)))
    return compute, [] if comm is None else [comm]


def transport(args, resources):
    import torch.distributed as dist

    from vecops import memory
    from vecops.distributed import initialize_mpi, register_backend

    resources.enter_context(memory.use_runtime(memory.default_runtime()))
    if args.frontend == 'af3':
        from alphafold3.torch import dist as af3_dist

        af3_dist.init(backend='vecops', mpi_launch=args.nodes > 1)
        resources.callback(af3_dist.shutdown)
        return
    if args.nodes > 1:
        resources.callback(initialize_mpi().finalize)
    else:
        register_backend()
        dist.init_process_group('vecops', init_method=args.init_method,
                                rank=rank_value('RANK', default=-1), world_size=rank_value('WORLD_SIZE', default=-1))
    resources.callback(dist.destroy_process_group)


def world_placement(args, rank, world):
    if not args.rank_hosts:
        if args.nodes != 1:
            raise ValueError('multi-node replay requires --rank-hosts from the launcher')
        return world - 1
    hosts = json.loads(args.rank_hosts.read_text())
    host = os.uname().nodename.split('.')[0]
    if (not isinstance(hosts, list) or len(hosts) != world or len(set(hosts)) != args.nodes
            or hosts[rank] != host):
        raise ValueError(f'invalid placement for rank {rank} on {host}: {hosts}')
    return next((peer for peer, peer_host in enumerate(hosts) if peer_host != hosts[0]), world - 1)


def operands(case, rank, world, *, partner):
    import torch
    if 'gather_dim' in case and (case['op'] != 'gather' or 'directed' in case['modes']):
        raise ValueError(f"{case['id']} has an axis outside ordinary AllGather")
    dtype = {
        'bf16': torch.bfloat16, 'fp32': torch.float32, 'u8': torch.uint8,
    }[case.get('dtype', 'bf16' if case['op'] == 'a2a' else 'u8')]
    bytes_per_element = torch.empty((), dtype=dtype).element_size()
    count, remainder = divmod(case['bytes'], bytes_per_element)
    if remainder:
        raise ValueError(f"{case['id']} has a partial element")
    shape = tuple(case.get('shape', [count]))
    if case['op'] == 'barrier':
        return (), (), (), ()
    if case['op'] == 'a2a':
        source = torch.empty((world, *shape), dtype=dtype)
        target = torch.empty_like(source)
        for index, part in enumerate(source.unbind(0)):
            marker = part.view(torch.int16) if dtype == torch.bfloat16 else part
            marker.fill_(rank + index * world)
        return (source,), (target,), tuple(target.unbind(0)), tuple(
            peer + rank * world for peer in range(world))
    source = torch.full(shape, rank + 1, dtype=dtype)
    if source.numel() != count:
        raise ValueError(f"{case['id']} shape does not match its byte count")
    if case['op'] == 'gather':
        if 'directed' in case['modes']:
            senders = min(world, case.get('senders', case['ranks']))
            if rank >= senders:
                source = torch.empty((0,), dtype=dtype)
            if rank == 0:
                target = torch.empty((senders, *shape), dtype=dtype)
                return (source,), (target,), tuple(target.unbind(0)), tuple(range(1, senders + 1))
            return (source,), (torch.empty((0,), dtype=dtype),), (), ()
        if 'gather_dim' in case:
            dim = case['gather_dim']
            if type(dim) is not int or not -len(shape) <= dim < len(shape) or case.get('row_bytes'):
                raise ValueError(f"{case['id']} has incompatible gather geometry")
            dim %= len(shape)
            target = torch.empty((*shape[:dim], world * shape[dim], *shape[dim+1:]), dtype=dtype)
            output = tuple(target.split(shape[dim], dim))
        elif case.get('row_bytes'):
            # Preserve the Grid consumer's strided output views.
            target = torch.empty((shape[0], world, *shape[1:]), dtype=dtype)
            output = tuple(target.unbind(1))
        else:
            target = torch.empty((world, *shape), dtype=dtype)
            output = tuple(target.unbind(0))
        return (source,), (target,), output, tuple(range(1, world + 1))
    if case['op'] == 'sum':
        target = torch.empty_like(source)
        return (source,), (target,), (target,), (world * (world + 1) // 2,)
    if case['op'] == 'broadcast':
        return (source,), (), (source,), (1,)
    if case['op'] == 'p2p':
        target = torch.empty_like(source) if rank == partner else None
        return (source,), (target,), (target,) if target is not None else (), (1,) if target is not None else ()
    raise ValueError(f"unknown case operation {case['op']}")


class Replay:
    def __init__(self, case, *, graph, graph_p2p, partner, overlap_ns, graph_matmul, frontend):
        import torch
        import torch.distributed as dist
        from vecops import distributed

        self.torch, self.dist = torch, dist
        self.op = case['op']
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.partner, self.overlap_ns = partner, overlap_ns
        self.adapter = distributed
        self.group = dist.distributed_c10d._get_default_group()
        if frontend == 'af3':
            from alphafold3.torch import graph_collectives

            self.launch = graph_collectives.launch
            native_operators = graph_collectives.native_operators
        else:
            self.launch = distributed.launch
            native_operators = distributed.native_operators
        self.source, self.target, self.outputs, self.expected = operands(
            case, self.rank, self.world, partner=partner)
        self.gather_dim = case.get('gather_dim')
        self.gather_copyout = bool(case.get('row_bytes'))
        self.gather_marker = None
        if self.gather_dim is not None and self.source[0].numel():
            self.gather_marker = tuple((axis + 1) % size for axis, size in enumerate(self.source[0].shape))
            self.source[0][self.gather_marker] = -(self.rank + 1)
        self.directed = self.op == 'gather' and 'directed' in case['modes']
        self.senders = min(self.world, case.get('senders', case['ranks']))
        self.count = case['bytes'] // self.source[0].element_size() if self.source else 0
        self.graph = None
        self.graph_p2p = False
        self.p2p_submit = self.p2p_wait = None
        self.compute = ()
        self.splits = [1] * self.world if 'explicit-splits' in case['modes'] else []
        if self.op == 'p2p':
            if self.world > 1:
                edges = [(0, self.partner, 0, case['bytes'], self.source[0].dtype)]
                can_prepare = distributed.backend(self.group).can_prepare_point_to_point_edges(edges)
                self.graph_p2p = graph_p2p and 'graph' in case['modes']
                if self.graph_p2p and not can_prepare:
                    raise ValueError('graph-bound P2P edge is outside the prepared buffer capability')
                if can_prepare:
                    distributed.prepare_point_to_point_edges(edges, group=self.group,
                                                             graph_payloads=self.graph_p2p)
                if self.graph_p2p:
                    self.prepare_graph_edge()
            return
        if self.directed:
            return
        self.kind = {'gather':'all_gather', 'a2a':'all_to_all_single', 'broadcast':'broadcast',
                     'barrier':'barrier', 'sum':'sum'}[self.op]
        if (frontend == 'af3' and self.op == 'gather'
                and self.gather_dim is None and not self.gather_copyout):
            self.kind = 'all_gather_into_tensor'
        if graph and self.op in {'gather', 'a2a'}:
            from vecops.graph import GraphCapture

            if graph_matmul:
                left = torch.ones((graph_matmul, graph_matmul))
                self.compute = (left, torch.ones_like(left), torch.empty_like(left))

            def function(inp, out, *compute):
                work = self.launch(self.kind, self.output_views(inp, out), [inp], output=out,
                                   group=self.group, input_splits=self.splits,
                                   output_splits=self.splits, async_op=True)
                if compute:
                    torch.mm(compute[0], compute[1], out=compute[2])
                work.wait()
                return out

            capture = GraphCapture('AF3-comm/' + case['id'])
            capture.capture_torch(function, self.source[0], self.target[0], *self.compute)
            self.graph = capture.compile_torch(native_operators=native_operators(self.group),
                                                borrow_outputs=True)

    def output_views(self, inp, out):
        if self.kind != 'all_gather':
            return [out]
        if self.gather_dim is not None:
            return list(out.split(inp.size(self.gather_dim), self.gather_dim))
        return list(out.unbind(1 if self.gather_copyout else 0))

    def prepare_graph_edge(self):
        error = None
        try:
            if self.rank == 0:
                source, = self.source
                delta = self.torch.zeros_like(source)

                def produce(slot, positions, update):
                    self.torch.add(positions, update, out=slot)

                send, wait = self.adapter.compile_send(
                    self.partner, 0, source.shape, source.dtype, produce, (source, delta), group=self.group)
                self.p2p_submit = partial(send, source, delta)
                self.p2p_wait = SimpleNamespace(wait=wait)
            elif self.rank == self.partner:
                target, = self.target
                post, consume = self.adapter.compile_recv_into(0, 0, target, group=self.group)
                self.p2p_submit = post
                self.p2p_wait = SimpleNamespace(wait=partial(consume, target))
        except Exception as exc:
            error = exc
        if not self.adapter.backend(self.group).preparation_consensus(error is None):
            if error is not None:
                raise error
            raise RuntimeError('a peer could not prepare its graph-bound point-to-point edge')

    def prepare_input(self):
        # The previous AF3 operator initializes the in-place partial result.
        # Replay must restore it between measurements, before rank alignment.
        if self.op == 'sum':
            self.target[0].copy_(self.source[0])

    def issue(self):
        if self.op == 'p2p':
            if self.graph_p2p:
                if self.p2p_submit is not None:
                    self.p2p_submit()
                    return self.p2p_wait
            elif self.world == 1:
                self.target[0].copy_(self.source[0])
            elif self.rank == 0:
                return self.adapter.send(self.source[0], self.partner, group=self.group, async_op=True)
            elif self.rank == self.partner:
                return self.adapter.recv(self.target[0], 0, group=self.group, async_op=True)
            return None
        if self.directed:
            counts = [self.count if peer < self.senders else 0 for peer in range(self.world)]
            return self.adapter.all_gatherv_to(
                self.target[0], self.source[0], counts, (0,), group=self.group, async_op=True)
        if self.graph is not None:
            self.graph.run_tensors((*self.source, *self.target, *self.compute))
            return None
        if self.op == 'barrier':
            return self.dist.barrier(group=self.group, async_op=True)
        if self.op == 'broadcast':
            return self.dist.broadcast(self.source[0], 0, group=self.group, async_op=True)
        inp, = self.target if self.op == 'sum' else self.source
        out, = self.target
        return self.launch(self.kind, self.output_views(inp, out), [inp], output=out,
                           group=self.group, input_splits=self.splits,
                           output_splits=self.splits, async_op=True)

    def payload_codes(self, tensor):
        # Exact rank markers also fit the 16-bit representation of BF16 elements.
        if tensor.dtype == self.torch.bfloat16:
            return tensor.view(self.torch.int16)
        return tensor

    def step(self):
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        request = self.issue()
        issued = time.perf_counter_ns()
        if self.overlap_ns and request is not None:
            end = issued + self.overlap_ns
            while time.perf_counter_ns() < end:
                pass
        waiting = time.perf_counter_ns()
        if request is not None:
            request.wait()
        visible = time.perf_counter_ns()
        return (
            start, issued - start, waiting - issued, visible - waiting,
            time.perf_counter_ns() - visible, time.perf_counter_ns() - start,
            time.process_time_ns() - cpu,
        )

    def validate(self):
        for output, value in zip(self.outputs, self.expected, strict=True):
            if self.op == 'a2a':
                output = self.payload_codes(output)
            if self.gather_marker is not None:
                expected = self.torch.full_like(output, value)
                expected[self.gather_marker] = -value
                valid = self.torch.equal(output, expected)
            else:
                valid = self.torch.all(output == value).item()
            if not valid:
                raise RuntimeError(f'rank {self.rank}: {self.op} result differs from {value}')
        if self.compute and not self.torch.all(self.compute[2] == self.compute[0].shape[0]).item():
            raise RuntimeError(f'rank {self.rank}: independent graph matmul result differs')

    def validate_replay_inputs(self):
        """Check new payloads in untimed invocations using the same buffers."""
        if self.op == 'barrier':
            return 0

        def first(tensor):
            return (0,) * tensor.ndim

        source, = self.source
        if self.op == 'sum' and source.dtype == self.torch.float32:
            # Check every element after each replay. Different periods
            # distinguish shifts by a multiple of either pattern's period.
            positions = self.torch.arange(source.numel(), dtype=self.torch.int32,
                                           device=source.device).view(source.shape)
            output, = self.outputs
            for generation, period in ((1, 4093), (2, 4099)):
                pattern = positions.remainder(period)
                source.copy_(pattern)
                source.add_(self.rank + 1 + generation * 73)
                self.prepare_input()
                self.step()
                offset = self.world * (self.world + 1) // 2 + generation * 73 * self.world
                expected = pattern * self.world + offset
                if not self.torch.equal(output, expected):
                    raise RuntimeError(f'rank {self.rank}: {self.op} replay {generation} has an incorrect payload')
            return 2

        for generation in (1, 2):
            def stamp(value):
                return (value + generation * 73) % 251

            if self.op == 'a2a':
                for peer, part in enumerate(self.payload_codes(source).unbind(0)):
                    part[first(part)] = stamp(self.rank + peer * self.world)
            elif source.numel() and (self.op not in {'p2p', 'broadcast'} or self.rank == 0):
                source[first(source)] = stamp(self.rank + 1)

            self.prepare_input()
            self.step()
            for output, value in zip(self.outputs, self.expected, strict=True):
                if self.op == 'a2a':
                    output = self.payload_codes(output)
                expected = (sum(stamp(peer) for peer in range(1, self.world + 1))
                            if self.op == 'sum' else stamp(value))
                observed = output[first(output)].item()
                if observed != expected:
                    raise RuntimeError(f'rank {self.rank}: {self.op} replay {generation} '
                                       f'received {observed}, expected updated value {expected}')
        return 2

    def copy_counters(self):
        counters = self.adapter.backend(self.group).statistics()
        copy_fields = {'calls', 'copy_bytes', 'sdma_batches', 'sdma_bytes', 'sdma_fallbacks',
                       'sdma_deferred_batches', 'sdma_deferred_bytes', 'sdma_device',
                       'p2p_send_bytes', 'p2p_receive_bytes', 'p2p_graph_sends',
                       'p2p_graph_receives', 'progress_owner_tid'}
        return {key: value for key, value in counters.items()
                if key in copy_fields or key.startswith(('range_cpu_', 'profile_'))}

    def close(self):
        if self.graph is not None:
            self.graph.close()
        self.p2p_submit = self.p2p_wait = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--frontend', choices=['native', 'af3'], default='native')
    parser.add_argument('--compute', type=int, required=True)
    parser.add_argument('--thread-pool', choices=['native', 'torch'], default='native')
    parser.add_argument('--comm-workers', type=int, choices=[0, 1], default=0)
    parser.add_argument('--comm-cpu', type=int, help='communication CPU within this rank grant')
    parser.add_argument('--cpu-sets', help='JSON list of explicit grants indexed by local rank')
    parser.add_argument('--init-method', default='env://')
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--rank-hosts', type=Path, help='launcher JSON list of short hostnames in world-rank order')
    parser.add_argument('--rounds', type=int, default=40)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--graph', action='store_true', help='capture the VecOps AllGather and AllToAll operators')
    parser.add_argument('--graph-p2p', action='store_true',
                        help='replay graph-bound SHM edges with a producer and export consumer')
    parser.add_argument('--overlap-us', type=int, default=0, help='independent caller compute window in microseconds')
    parser.add_argument('--graph-matmul', type=int, default=0, metavar='N',
                        help='independent NxN FP32 matmul between graph submission and wait')
    parser.add_argument('--copy-counters', action='store_true', help='record completed SHM copy counters')
    args = parser.parse_args()
    if args.graph_matmul < 0 or (args.graph_matmul and not args.graph):
        parser.error('--graph-matmul requires --graph')
    compute, comm = pin(args)
    import torch
    import torch.distributed as dist
    torch.set_num_threads(args.compute)
    ordered_cases = json.loads(args.manifest.read_text())
    cases = [case for case in ordered_cases if not args.case or case['id'] in args.case]
    if args.case and len(cases) != len(set(args.case)):
        raise ValueError('one or more case IDs are absent from the workload manifest')
    if args.graph_p2p and not any(case['op'] == 'p2p' and 'graph' in case['modes'] for case in cases):
        parser.error('--graph-p2p requires at least one graph-capable point-to-point case')
    records = {}
    with ExitStack() as resources:
        transport(args, resources)
        import vecops
        origins = {'vecops': str(Path(vecops.__file__).resolve())}
        if args.frontend == 'af3':
            from alphafold3.torch import dist as af3_dist
            origins['af3'] = str(Path(af3_dist.__file__).resolve())
        world_backend = str(dist.get_backend())
        rank, world = dist.get_rank(), dist.get_world_size()
        if args.graph_p2p and world < 2:
            raise ValueError('graph-bound point-to-point replay requires a peer')
        partner = world_placement(args, rank, world)
        for case in cases:
            run = Replay(case, graph=args.graph, graph_p2p=args.graph_p2p, partner=partner,
                         overlap_ns=args.overlap_us * 1000, graph_matmul=args.graph_matmul,
                         frontend=args.frontend)
            try:
                if rank == 0:
                    print(case['id'], flush=True)
                if case['op'] != 'p2p' or world > 1:
                    for _ in range(args.warmup):
                        run.prepare_input()
                        run.step()
                    rounds = []
                    before = run.copy_counters() if args.copy_counters else {}
                    entry_group = run.group
                    for _ in range(args.rounds):
                        run.prepare_input()
                        dist.barrier(group=entry_group)
                        rounds.append(run.step())
                    run.validate()
                    graph_ir = run.graph.ir if run.graph is not None else ''
                    publications = graph_ir.count('vecops_comm::start_publication')
                    if publications != graph_ir.count('vecops_comm::wait_publication'):
                        raise RuntimeError('replay graph has an unmatched SHM publication')
                    records[case['id']] = {'input':case, 'samples':rounds,
                                           'communicator':str(dist.get_backend(run.group)),
                                           'graph_p2p':run.graph_p2p,
                                           'graph_publications':publications,
                                           'entry_alignment':'world'}
                    if case['op'] == 'sum':
                        records[case['id']]['input_reset'] = 'before_entry_barrier'
                    if before:
                        after = run.copy_counters()
                        identifiers = {'sdma_device', 'progress_owner_tid'}
                        for key in identifiers:
                            if key in after:
                                records[case['id']][key] = after[key]
                        counters = {
                            key: after[key] - value for key, value in before.items() if key not in identifiers}
                        if 'calls' in counters:
                            counters['calls'] -= len(rounds)
                        records[case['id']]['copy_counters'] = counters
                        if 'progress_owner_tid' in after:
                            records[case['id']]['copy_counters_phase_scope'] = 'case_and_entry_barriers'
                    # Keep all freshness work beyond the sample and counter windows.
                    dist.barrier()
                    records[case['id']]['validated_replays'] = run.validate_replay_inputs()
                    if case['op'] == 'sum' and run.source[0].dtype == torch.float32:
                        records[case['id']]['replay_validation'] = 'full_rank_and_element_pattern'
            finally:
                run.close()
    result = dict(rank=rank, world=world, host=os.uname().nodename, compute=compute, comm=comm,
                  frontend=args.frontend, backend=world_backend, thread_pool=args.thread_pool, overlap_us=args.overlap_us,
                  graph=args.graph, graph_p2p=args.graph_p2p, graph_matmul=args.graph_matmul,
                  origins=origins, world_backend=world_backend,
                  p2p_peer=partner, records=records,
                  fields=['stamp', 'issue', 'overlap', 'wait', 'materialize', 'total', 'rank_cpu'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'rank-{rank}.json').write_text(json.dumps(result) + '\n')


if __name__ == '__main__':
    main()
