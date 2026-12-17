# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Physical co-ownership, source borrowing, and collective error propagation."""
from datetime import timedelta
import gc

import pytest


def _worker(rank, rendezvous, capacity):
    import torch
    import torch.distributed as dist
    from vecops import distributed, memory

    torch.set_num_threads(2)
    options = memory.native.LinuxRuntimeOptions()
    options.capacity_directory = capacity
    options.participant = f'publication-rank-{rank}'
    runtime = memory.Runtime.discover(options=options)
    distributed.register_backend()
    with memory.use_runtime(runtime):
        dist.init_process_group('vecops', init_method='file://' + rendezvous,
                                rank=rank, world_size=2, timeout=timedelta(seconds=45))
        try:
            # Reserve communication headers first; the remaining delta is the
            # published backing, plus the source root of the explicit borrow.
            dist.barrier()

            def local_bytes():
                return sum(item.committed_bytes for item in runtime.observe(runtime.view()).allocations
                           if item.charged_to_this_runtime)

            baseline = local_bytes()
            source = (torch.arange(5, dtype=torch.uint8), torch.arange(2000, dtype=torch.float32),
                      torch.tensor(7.0), torch.empty(0, 2)) if rank == 0 else None
            placements = []
            result = distributed.publish_readonly_tensors(source, placements=placements)
            assert [sum(size for _, size in spans) for spans, _ in placements] == [5, 8000, 4, 0]
            assert all(rank in readers for _, readers in placements)
            assert torch.equal(result[0], torch.arange(5, dtype=torch.uint8))
            assert torch.equal(result[1], torch.arange(2000, dtype=torch.float32))
            assert result[1].data_ptr() % 64 == 0
            assert result[1].untyped_storage().nbytes() == 8000
            assert result[2].ndim == 0 and float(result[2]) == 7
            assert result[3].shape == (0, 2)
            committed = local_bytes()
            assert (committed > baseline) == (rank == 0)

            # An alias outlives the first handle on the reader. Its lifetime
            # must keep the physical pages charged in the publishing runtime.
            alias = None if rank == 0 else result[1].narrow(0, 7, 4)
            del result
            gc.collect()
            dist.barrier()
            distributed.reap_readonly_publications()
            assert local_bytes() == committed
            if alias is not None:
                assert alias.tolist() == [7, 8, 9, 10]
            del alias
            gc.collect()
            dist.barrier()
            distributed.reap_readonly_publications()
            assert local_bytes() == baseline

            from vecops.distributed import _publication
            original_map = _publication._map

            def reject_mapping(*unused):
                raise ValueError('test rejected reader mapping')

            if rank == 1:
                _publication._map = reject_mapping
            try:
                with pytest.raises(RuntimeError, match='test rejected reader mapping'):
                    distributed.publish_readonly_tensors(source)
                assert local_bytes() == baseline
            finally:
                _publication._map = original_map

            # Both ranks must observe a pre-publication source failure.
            with pytest.raises(RuntimeError, match='test producer failure'):
                distributed.publish_readonly_allocation(None,
                    source_error='test producer failure' if rank == 0 else None)

            allocation = None
            args = ()
            if rank == 0:
                pool = distributed.backend().payload_pool
                arena = runtime.create_arena(pool, remappable=True, retain_idle_bytes=0)
                allocation = memory.Pool(arena).allocate(4000, preferred_pool=pool)
                torch.frombuffer(allocation, dtype=torch.int32).copy_(torch.arange(1000))
                args = ((1000,), torch.int32)
            charged = local_bytes()
            shared = distributed.publish_readonly_allocation(allocation, *args)
            route = distributed.statistics()['read_only_publication']
            assert route['route'] == 'borrow_source' and route['copied_bytes'] == 0
            assert torch.equal(shared, torch.arange(1000, dtype=torch.int32))
            assert local_bytes() == charged
            del allocation, shared
            gc.collect()
            dist.barrier()
            distributed.reap_readonly_publications()
            assert local_bytes() == baseline

            # Every peer owns just its part, yet the shared result is contiguous.
            preferred = distributed.backend().payload_pool
            pool = memory.Pool(runtime.create_arena(preferred, remappable=True, retain_idle_bytes=0))
            rows = pool.page_bytes // 16 if rank == 0 else 3
            dtype = torch.int32
            chunk = pool.allocate(rows * 16, preferred_pool=preferred, allow_split=True)
            producer = memory.tensor_view(chunk, shape=(rows, 4), dtype=dtype)
            producer.fill_(rank + 100)
            charged = local_bytes()

            with pytest.raises(RuntimeError, match='chunk producer failed'):
                distributed.publish_readonly_chunks(
                    chunk if rank == 0 else None, (rows, 4) if rank == 0 else None,
                    dtype if rank == 0 else None,
                    source_error='chunk producer failed' if rank == 1 else None)
            if rank == 0:
                short = pool.allocate(16, preferred_pool=preferred, allow_split=True)
                short_shape = (1, 4)
            else:
                short, short_shape = chunk, (rows, 4)
            with pytest.raises(ValueError, match='non-final rank 0 chunk must be aligned'):
                distributed.publish_readonly_chunks(short, short_shape, dtype)
            del short
            assert local_bytes() == charged

            shared = distributed.publish_readonly_chunks(chunk, (rows, 4), dtype)
            split = pool.page_bytes // 16
            assert shared.is_contiguous() and shared.shape == (split + 3, 4)
            assert torch.all(shared[:split] == 100)
            assert torch.all(shared[split:] == 101)
            assert shared.untyped_storage().nbytes() == pool.page_bytes + 48
            assert local_bytes() == charged
            route = distributed.statistics()['read_only_publication']
            assert route['route'] == 'borrow_chunks' and route['owners'] == [0, 1]
            assert route['copied_bytes'] == 0 and route['pool_bytes'] == {preferred: 2 * pool.page_bytes}
            alias = shared[split:] if rank else None
            del chunk, producer, shared
            gc.collect()
            dist.barrier()
            distributed.reap_readonly_publications()
            assert local_bytes() == charged
            if alias is not None:
                assert alias.tolist() == [[101] * 4] * 3
            del alias
            gc.collect()
            dist.barrier()
            distributed.reap_readonly_publications()
            assert local_bytes() == baseline

            empty = distributed.publish_readonly_chunks(None, (rank, 0), dtype)
            assert empty.shape == (1, 0)
        finally:
            dist.destroy_process_group()


def test_readonly_publication_multiprocess(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_worker, args=(str(tmp_path / 'rendezvous'), str(tmp_path / 'capacity')),
             nprocs=2, join=True)


def test_publication_uses_mutually_accessible_pool_outside_preferred_pair():
    from types import SimpleNamespace
    from vecops.distributed._publication import _cohorts

    graph = SimpleNamespace(
        pools=[SimpleNamespace(id=name, address_space='host') for name in ('a', 'b', 'shared')],
        domains=[SimpleNamespace(members=('a', 'b', 'shared'))],
    )
    rows = [
        {'pool': 'a', 'alloc': ['a', 'shared'], 'access': ['a', 'shared'], 'borrow_pools': []},
        {'pool': 'b', 'alloc': ['b'], 'access': ['b', 'shared'], 'borrow_pools': []},
    ]
    assert _cohorts(graph, rows, src=0, across_domains=False) == [(0, [0, 1], (('shared',),))]
    rows[0]['alloc'].remove('shared')
    with pytest.raises(ValueError, match='no common allocatable publication pool'):
        _cohorts(graph, rows, src=0, across_domains=False)


def _striped_worker(rank, rendezvous, capacity, separate_domains=False):
    import os
    import torch
    import torch.distributed as dist
    from vecops import distributed, memory
    from vecops.memory._resource import value
    from vecops.planner.compiler import reserve_budget_latest

    page = os.sysconf('SC_PAGESIZE')
    banks = ['slice-east', 'slice-west']
    maximum = 64 << 20
    executor = 'executor'
    native = memory.native
    graph = value('ResourceGraph',
        agents=[value('Agent', id=executor, capabilities=['host_load_store'], address_space='host')],
        pools=[value('MemoryPool', id=pool, capacity_bytes=maximum, address_space='host',
                     granularity_bytes=page, page_sizes_bytes=[page], capacity_group=pool)
               for pool in banks],
        capacity_groups=[value('CapacityGroup', id=pool, capacity_bytes=maximum) for pool in banks],
        domains=[] if separate_domains else
                [value('AllocationDomain', id='custom-domain', rule='opaque', members=banks)],
        access=[value('AccessConnection', id=f'direct/{pool}', rule='opaque', agent=executor,
                      pool=pool, access=[native.AccessMode.read, native.AccessMode.write],
                      mapping=native.MappingMode.direct) for pool in banks])
    discovery = value('LinuxDiscovery', graph=graph,
        scope=value('Scope', executable_agents=[executor], allocatable_pools=banks,
                    accessible_pools=banks, execution_slots={executor: 1}),
        pool_bindings=[value('LinuxPoolBinding', pool=pool, numa_nodes=[]) for pool in banks],
        pool_available_bytes=dict.fromkeys(banks, maximum))
    options = value('LinuxRuntimeOptions', participant=f'stripe-rank-{rank}', capacity_directory=capacity)
    runtime = memory.Runtime(native.make_linux_runtime(discovery, options))
    torch.set_num_threads(1)
    distributed.register_backend()
    with memory.use_runtime(runtime):
        dist.init_process_group('vecops', init_method='file://' + rendezvous,
                                rank=rank, world_size=2, timeout=timedelta(seconds=45))
        try:
            if separate_domains:
                _exercise_domain_copies(rank, banks[rank], runtime)
                return

            def by_pool():
                from collections import Counter
                counts = Counter()
                for item in runtime.observe(runtime.view()).allocations:
                    if item.charged_to_this_runtime:
                        for segment in item.placement:
                            counts[segment.pool] += segment.size_bytes
                return counts

            # Different allocation grants can share one physical domain when
            # both readers can still access the two pools.
            arena = runtime.create_arena('custom-domain', allowed_pools=[banks[rank]], page_bytes=page)
            assert arena.allowed_pools == [banks[rank]]
            assert distributed.readonly_domain_page_bytes(banks[rank]) == page
            assert distributed.readonly_domain_page_bytes(banks[rank], eligible=not rank) is None

            before = by_pool()
            expected = torch.arange(4 * page, dtype=torch.int32).view(torch.uint8)
            published = distributed.publish_readonly(expected if rank == 0 else None,
                preferred_pool=banks[rank], stripe_bytes=page)
            assert torch.equal(published, expected)
            assert published.data_ptr() % page == 0
            delta = by_pool() - before
            assert delta == (dict.fromkeys(banks, 8 * page) if rank == 0 else {})
            route = distributed.statistics()['read_only_publication']
            assert route['pool_bytes'] == dict.fromkeys(banks, 8 * page)
            assert route['copied_bytes'] == (16 * page if rank == 0 else 0)
            del published
            gc.collect()
            dist.barrier()
            distributed.reap_readonly_publications()
            assert by_pool() == before

            # Reserve capacity without touching pages. An even 8/8 stripe and
            # either single pool are infeasible, but a 4/12 stripe fits.
            remaining = {banks[0]: 4 * page, banks[1]: 12 * page}
            leases = []
            try:
                if rank == 0:
                    for pool, free in remaining.items():
                        snapshot = runtime.snapshot(runtime.view())
                        available = next(item.allocatable_bytes for item in snapshot.pools if item.pool == pool)
                        lease, _ = reserve_budget_latest(runtime.native, runtime.view(), available - free, [pool])
                        leases.append(lease)
                    del lease
                dist.barrier()
                published = distributed.publish_readonly(expected if rank == 0 else None,
                    preferred_pool=banks[rank], stripe_bytes=page)
                assert torch.equal(published, expected)
                assert distributed.statistics()['read_only_publication']['pool_bytes'] == remaining
                assert by_pool() - before == (remaining if rank == 0 else {})
                del published
                gc.collect()
                dist.barrier()
                distributed.reap_readonly_publications()
                assert by_pool() == before
            finally:
                leases.clear()
        finally:
            dist.destroy_process_group()


def test_readonly_publication_stripes_one_slab(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_striped_worker, args=(str(tmp_path / 'rendezvous'), str(tmp_path / 'capacity')),
             nprocs=2, join=True)


def _exercise_domain_copies(rank, pool, runtime):
    import torch
    import torch.distributed as dist
    from torch.utils._python_dispatch import TorchDispatchMode
    from unittest.mock import patch
    from vecops import _byte_transfer, collect_compile_requests, distributed

    def mapping_permissions(address):
        with open('/proc/self/maps') as maps:
            for row in maps:
                address_range, permissions, *_ = row.split()
                start, stop = (int(bound, 16) for bound in address_range.split('-'))
                if start <= address < stop:
                    return permissions
        raise AssertionError('copy source has no live mapping')

    class CopyAudit(TorchDispatchMode):
        def __init__(self):
            self.calls = []

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            name = function._schema.name
            assert name not in {'aten::copy_', 'aten::clone'}, f'{name} copied publication payload'
            if name.startswith('vecops_graph_transfer::copy_'):
                source = args[0]
                self.calls.append((name, source.numel(), mapping_permissions(source.data_ptr())))
            return function(*args, **(kwargs or {}))

    dist.barrier()
    baseline = sum(row.committed_bytes for row in runtime.observe(runtime.view()).allocations
                   if row.charged_to_this_runtime)
    dtype_bits = torch.tensor([0x7fc000a5, -0x80000000, 0x00000001], dtype=torch.int32)
    empty = torch.empty(0, dtype=torch.int16)
    names = set()
    for length, private in ((65537, False), (131077, True)):
        expected = torch.arange(length, dtype=torch.uint8)
        tensors = (dtype_bits.view(torch.float32), expected, empty) if rank == 0 else None
        with collect_compile_requests() as collector, CopyAudit() as audit:
            floats, payload, unused = distributed.publish_readonly_tensors(
                tensors, preferred_pool=pool, private_copy=private)
        assert not collector.requests
        assert torch.equal(floats.view(torch.int32), dtype_bits) and torch.equal(payload, expected)
        assert unused.shape == (0,) and unused.dtype == torch.int16
        route = distributed.statistics()['read_only_publication']
        assert route['readers'] == [rank]
        assert route['pool_bytes'].keys() == {pool}
        if rank == 1:
            _, size, permissions = audit.calls[0]
            assert size == ((64 + length + 63) // 64) * 64 and permissions == 'r--s'
            assert route['copied_bytes'] == size
        else:
            assert [size for _, size, _ in audit.calls[:2]] == [12, length]
            assert route['copied_bytes'] == 12 + length
        if private:
            assert [size for _, size, _ in audit.calls[-2:]] == [12, length]
            assert all(permissions == 'r--s' for _, _, permissions in audit.calls[-2:])
            payload[0] = 9
            assert expected[0] == 0
        else:
            assert mapping_permissions(payload.data_ptr()) == 'r--s'
        assert len(audit.calls) == (2 if rank == 0 else 1) + (2 if private else 0)
        names.update(name for name, _, _ in audit.calls)
        del floats, payload, unused
        gc.collect()
        dist.barrier()
        distributed.reap_readonly_publications()
        assert sum(row.committed_bytes for row in runtime.observe(runtime.view()).allocations
                   if row.charged_to_this_runtime) == baseline
    assert len(names) == 1

    def reject_kernel(**unused):
        raise RuntimeError('test rejected replica byte kernel')

    if rank == 1:
        context = patch.object(_byte_transfer, 'prepare_byte_rows', reject_kernel)
    else:
        from contextlib import nullcontext
        context = nullcontext()
    with context, pytest.raises(RuntimeError, match='rank 1: RuntimeError: test rejected replica byte kernel'):
        distributed.publish_readonly(expected if rank == 0 else None, preferred_pool=pool)
    gc.collect()
    dist.barrier()
    assert sum(row.committed_bytes for row in runtime.observe(runtime.view()).allocations
               if row.charged_to_this_runtime) == baseline


def test_readonly_publication_copies_cross_process_bytes_with_native_grid(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_striped_worker, args=(str(tmp_path / 'rendezvous'), str(tmp_path / 'capacity'), True),
             nprocs=2, join=True)

def test_placement_slices_exclude_padding_and_span_pool_boundaries():
    from vecops.distributed._publication import _tensor_placements
    receipt = {'handles': [(None, None, 'a'), (None, None, 'b')],
               'spans': [(0, 0, 64), (1, 256, 64), (0, 64, 64)]}
    metadata = [(None, None, 0, 5), (None, None, 64, 72), (None, None, 192, 0)]
    assert list(_tensor_placements(receipt, metadata, [1, 3])) == [
        ((('a', 5),), (1, 3)), ((('b', 64), ('a', 8)), (1, 3)), ((), (1, 3))]
