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

    if args.backend == 'shm':
        from vecops.distributed import register_backend
        register_backend()
        dist.init_process_group('vecops', init_method=args.init_method,
                                rank=rank_value('RANK', default=-1), world_size=rank_value('WORLD_SIZE', default=-1))
    elif args.backend == 'af3':
        from alphafold3.torch import dist as af3_dist
        from vecops import memory
        resources.enter_context(memory.use_runtime(memory.default_runtime()))
        if args.store_address:
            os.environ['VECOPS_COMM_MASTER_ADDR'] = args.store_address
        af3_dist.init(backend='mpi')
        resources.callback(af3_dist.shutdown)
        return
    else:
        from vecops.distributed.mpi import initialize
        resources.callback(initialize(address=args.store_address).finalize)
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


def operands(case, rank, world, *, partner, shm):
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
            if shm:
                target = torch.empty((*shape[:dim], world * shape[dim], *shape[dim+1:]), dtype=dtype)
            else:
                packed = torch.empty((world * shape[dim], *shape[:dim], *shape[dim+1:]), dtype=dtype)
                target = packed.movedim(0, dim)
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
    def __init__(self, case, *, shm, graph, graph_p2p, partner, overlap_ns, graph_matmul, af3=False):
        import torch
        import torch.distributed as dist
        self.torch, self.dist = torch, dist
        self.op = case['op']
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.partner = partner
        self.overlap_ns = overlap_ns
        self.group = None
        self.af3 = af3
        if af3:
            from alphafold3.torch import dist as af3_dist
            self.af3_dist = af3_dist
            self.group = getattr(af3_dist, 'data_group', lambda: None)()
            shm = self.group is not None
        self.shm = shm
        self.source, self.target, self.outputs, self.expected = operands(
            case, self.rank, self.world, partner=partner, shm=shm)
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
        self.plan = None
        self.compute = ()
        if graph and graph_matmul and self.op in {'gather', 'a2a'} and not self.directed:
            left = torch.ones((graph_matmul, graph_matmul))
            self.compute = (left, torch.ones_like(left), torch.empty_like(left))
        if self.op == 'p2p' and self.world == 1:
            return
        if shm:
            from vecops import distributed
            self.adapter = distributed
            if self.op == 'p2p':
                self.graph_p2p = graph_p2p and 'graph' in case['modes']
                distributed.prepare_point_to_point_edges(
                    [(0, self.partner, 0, case['bytes'], self.source[0].dtype)],
                    group=self.group, graph_payloads=self.graph_p2p)
                if self.graph_p2p:
                    self.prepare_graph_edge()
                return
            if self.directed:
                return
            kind = {'gather':'all_gather', 'a2a':'all_to_all_single', 'broadcast':'broadcast',
                    'barrier':'barrier', 'sum':'sum'}[self.op]
            source = self.source
            out = self.outputs if self.op == 'gather' else self.target
            if self.op == 'broadcast':
                out = source
            if self.op == 'sum':
                source = out
            self.plan = distributed.backend(self.group).prepare(kind, out, source, [], [], 0)
            self.outputs_arg, self.inputs_arg = list(out), list(source)
            if graph and self.op in {'gather', 'a2a'}:
                from vecops.graph import GraphCapture
                def function(inp, out, *compute):
                    if self.op == 'gather':
                        if self.gather_dim is not None:
                            arguments = list(out.split(inp.size(self.gather_dim), self.gather_dim))
                        else:
                            dim = 1 if self.gather_copyout else 0
                            arguments = list(out.unbind(dim))
                    else:
                        arguments = [out]
                    work = distributed.launch(kind, arguments, [inp], group=self.group, async_op=True)
                    if compute:
                        torch.mm(compute[0], compute[1], out=compute[2])
                    work.wait()
                    return out
                capture = GraphCapture('AF3-comm/' + case['id'])
                capture.capture_torch(function, self.source[0], self.target[0], *self.compute)
                self.graph = capture.compile_torch(
                    native_operators=distributed.native_operators(self.group), borrow_outputs=True)
        elif af3 and graph and self.op in {'gather', 'a2a'} and not self.directed:
            from alphafold3.torch import graph_collectives
            from vecops.graph import GraphCapture
            planned_mpi_pack = str(dist.get_backend()).lower() == 'vecops_mpi'

            def function(inp, out, *compute):
                if self.op == 'gather':
                    if self.gather_dim is not None:
                        # AF3 packs the gather dimension first for MPI and
                        # exposes the received values as a permuted view.
                        inp = inp.movedim(self.gather_dim, 0)
                        if not planned_mpi_pack:
                            inp = inp.contiguous()
                        joined = out.movedim(self.gather_dim, 0)
                    elif self.gather_copyout:
                        joined = torch.empty((self.world, *inp.shape), dtype=inp.dtype)
                    else:
                        joined = out
                    work = graph_collectives.launch('all_gather_into_tensor', [joined], [inp], async_op=True)
                else:
                    work = graph_collectives.launch('all_to_all_single', [out], [inp], async_op=True)
                if compute:
                    torch.mm(compute[0], compute[1], out=compute[2])
                work.wait()
                if self.op == 'gather' and self.gather_copyout:
                    for destination, source in zip(out.unbind(1), joined.unbind(0), strict=True):
                        destination.copy_(source)
                return out

            capture = GraphCapture('AF3-network/' + case['id'])
            capture.capture_torch(function, self.source[0], self.target[0], *self.compute)
            self.graph = capture.compile_torch(native_operators=graph_collectives.native_operators(),
                                                borrow_outputs=True)
        elif self.op == 'gather' and not self.directed:
            if self.gather_dim is not None:
                self.joined = self.target[0].movedim(self.gather_dim, 0)
            elif self.gather_copyout:
                self.joined = torch.empty((self.world, *self.source[0].shape), dtype=self.source[0].dtype)
            else:
                self.joined = self.target[0]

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
        dist = self.dist
        if self.op == 'p2p':
            if self.graph_p2p:
                if self.p2p_submit is not None:
                    self.p2p_submit()
                    return self.p2p_wait
            elif self.world == 1:
                self.target[0].copy_(self.source[0])
            elif self.rank == 0:
                return (self.adapter.send(self.source[0], self.partner, group=self.group, async_op=True) if self.shm
                        else dist.isend(self.source[0], self.partner))
            elif self.rank == self.partner:
                return (self.adapter.recv(self.target[0], 0, group=self.group, async_op=True) if self.shm
                        else dist.irecv(self.target[0], 0))
            return None
        if self.directed:
            source, = self.source
            if self.shm:
                counts = [self.count if peer < self.senders else 0 for peer in range(self.world)]
                return self.adapter.all_gatherv_to(
                    self.target[0], source, counts, (0,), group=self.group, async_op=True)
            if self.rank == 0:
                self.outputs[0].copy_(source)
                return WaitMany(dist.irecv(self.outputs[peer], peer)
                                for peer in range(1, self.senders))
            if self.rank < self.senders:
                return dist.isend(source, 0)
            return None
        if self.graph is not None:
            self.graph.run_tensors((*self.source, *self.target, *self.compute))
            return None
        if self.shm:
            self.torch.ops.vecops_comm.run.default(self.plan, self.outputs_arg, self.inputs_arg)
            return None
        if self.op == 'gather':
            source = self.source[0]
            if self.gather_dim is not None:
                source = source.movedim(self.gather_dim, 0).contiguous()
            return dist.all_gather_into_tensor(self.joined, source, async_op=True)
        if self.op == 'a2a':
            if self.af3:
                return self.af3_dist.all_to_all_single(self.target[0], self.source[0], async_op=True)
            return dist.all_to_all_single(self.target[0], self.source[0], async_op=True)
        if self.op == 'sum':
            return dist.all_reduce(self.target[0], async_op=True)
        if self.op == 'broadcast':
            return dist.broadcast(self.source[0], 0, async_op=True)
        return dist.barrier(async_op=True)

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
        if self.op == 'gather' and self.gather_copyout and not self.shm and not self.directed and self.graph is None:
            for destination, source in zip(self.outputs, self.joined.unbind(0), strict=True):
                destination.copy_(source)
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
        group = self.group
        if not self.shm:
            if not self.af3:
                return {}
            from alphafold3.torch import dist as af3_dist
            overlay = getattr(af3_dist, 'mpi_overlay', lambda: None)()
            if overlay is None or overlay.local_group is None:
                return {}
            group = overlay.local_group
        from vecops.distributed import backend
        counters = backend(group).statistics()
        return {key: counters[key] for key in ('calls', 'copy_bytes', 'sdma_batches', 'sdma_bytes', 'sdma_fallbacks',
                                                 'sdma_deferred_batches', 'sdma_deferred_bytes',
                                                 'sdma_device', 'p2p_send_bytes', 'p2p_receive_bytes',
                                                 'p2p_graph_sends', 'p2p_graph_receives')
                if key in counters}

    def close(self):
        if self.graph is not None:
            self.graph.close()
        self.p2p_submit = self.p2p_wait = None


class WaitMany:
    def __init__(self, requests):
        self.requests = tuple(requests)

    def wait(self):
        for request in self.requests:
            request.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--backend', choices=['shm', 'vecops-mpi', 'af3'], required=True)
    parser.add_argument('--compute', type=int, required=True)
    parser.add_argument('--thread-pool', choices=['native', 'torch'], default='native')
    parser.add_argument('--comm-workers', type=int, choices=[0, 1], default=0)
    parser.add_argument('--comm-cpu', type=int, help='communication CPU within this rank grant')
    parser.add_argument('--cpu-sets', help='JSON list of explicit grants indexed by local rank')
    parser.add_argument('--init-method', default='env://')
    parser.add_argument('--store-address')
    parser.add_argument('--nodes', type=int, default=1)
    parser.add_argument('--rank-hosts', type=Path, help='launcher JSON list of short hostnames in world-rank order')
    parser.add_argument('--rounds', type=int, default=40)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--graph', action='store_true', help='capture the SHM AllGather and AllToAll operators')
    parser.add_argument('--graph-p2p', action='store_true',
                        help='replay graph-bound SHM edges with a producer and export consumer')
    parser.add_argument('--overlap-us', type=int, default=0, help='independent caller compute window in microseconds')
    parser.add_argument('--graph-matmul', type=int, default=0, metavar='N',
                        help='independent NxN FP32 matmul between graph submission and wait')
    parser.add_argument('--copy-counters', action='store_true', help='record completed SHM copy counters')
    args = parser.parse_args()
    if args.graph_matmul < 0 or (args.graph_matmul and (not args.graph or args.backend not in {'af3', 'shm'})):
        parser.error('--graph-matmul requires --graph with the af3 or shm backend')
    if args.graph_p2p and (args.nodes != 1 or args.backend not in {'af3', 'shm'}):
        parser.error('--graph-p2p requires single-node SHM')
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
        if args.backend == 'af3':
            from alphafold3.torch import dist as af3_dist
            origins['af3'] = str(Path(af3_dist.__file__).resolve())
        world_backend = str(dist.get_backend())
        rank, world = dist.get_rank(), dist.get_world_size()
        if args.graph_p2p and (world < 2 or (args.backend == 'af3' and af3_dist.data_group() is None)):
            raise ValueError('graph-bound point-to-point replay requires a local shared-memory group with a peer')
        partner = world_placement(args, rank, world)
        for case in cases:
            run = Replay(case, shm=args.backend == 'shm', graph=args.graph, graph_p2p=args.graph_p2p, partner=partner,
                         overlap_ns=args.overlap_us * 1000, graph_matmul=args.graph_matmul,
                         af3=args.backend == 'af3')
            try:
                if rank == 0:
                    print(case['id'], flush=True)
                if case['op'] != 'p2p' or world > 1:
                    for _ in range(args.warmup):
                        run.prepare_input()
                        run.step()
                    rounds = []
                    before = run.copy_counters() if args.copy_counters else {}
                    local_entry = args.nodes == 1 and run.shm
                    # Both single-node versions align on the payload communicator
                    # before timing the operation.
                    entry_group = run.group if local_entry else None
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
                                           'entry_alignment':'local_shm' if local_entry else 'world'}
                    if case['op'] == 'sum':
                        records[case['id']]['input_reset'] = 'before_entry_barrier'
                    if before:
                        after = run.copy_counters()
                        after_device = after.get('sdma_device')
                        if after_device is not None:
                            records[case['id']]['sdma_device'] = after_device
                        counters = {
                            key: after[key] - value for key, value in before.items() if key != 'sdma_device'}
                        if local_entry:
                            counters['calls'] -= len(rounds)
                        records[case['id']]['copy_counters'] = counters
                    # Keep all freshness work beyond the sample and counter windows.
                    dist.barrier()
                    records[case['id']]['validated_replays'] = run.validate_replay_inputs()
                    if case['op'] == 'sum' and run.source[0].dtype == torch.float32:
                        records[case['id']]['replay_validation'] = 'full_rank_and_element_pattern'
            finally:
                run.close()
    result = dict(rank=rank, world=world, host=os.uname().nodename, compute=compute, comm=comm,
                  backend=args.backend, thread_pool=args.thread_pool, overlap_us=args.overlap_us,
                  graph=args.graph, graph_p2p=args.graph_p2p, graph_matmul=args.graph_matmul,
                  origins=origins, world_backend=world_backend,
                  p2p_peer=partner, records=records,
                  fields=['stamp', 'issue', 'overlap', 'wait', 'materialize', 'total', 'rank_cpu'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'rank-{rank}.json').write_text(json.dumps(result) + '\n')


if __name__ == '__main__':
    main()
