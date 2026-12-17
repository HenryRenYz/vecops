# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cold publication of immutable CPU tensor values through page mappings."""
from bisect import bisect_right
from collections import Counter
from dataclasses import replace
import json
import math
import threading
import weakref
import warnings


class PublicationState:
    """Own the group sequence and retained roots of read-only publications."""

    def __init__(self, compiler, store, rank, size, authority, page):
        self.compiler = compiler
        self.store, self.rank, self.size = store, rank, size
        self.authority, self.page = authority, page
        self.lock = threading.RLock()
        self.ordinal = 0
        self.roots = []
        self.last = None

    def next_ordinal(self):
        ordinal = self.ordinal
        self.ordinal += 1
        return ordinal

    def reap(self):
        self.roots[:] = [(readers, roots) for readers, roots in self.roots
                        if not self.store.check(readers)]


class _PublicationPhaseError(RuntimeError):
    """A local phase failure exchanged with the whole group."""


def _exchange(planner, prefix, action):
    """Collectively report phase results, including local setup failures."""
    try:
        local = {'value': action()}
    except Exception as error:
        local = {'error': f'{type(error).__name__}: {error}'}
    planner.store.set(prefix + str(planner.rank), json.dumps(local))
    rows = [json.loads(planner.store.get(prefix + str(rank))) for rank in range(planner.size)]
    for rank, row in enumerate(rows):
        if 'error' in row:
            raise _PublicationPhaseError(f"read-only publication failed on rank {rank}: {row['error']}")
    return [row['value'] for row in rows]


def _context(group):
    from vecops.distributed import backend
    from vecops.memory import current_runtime, default_runtime
    from ._routing import for_backend

    native = backend(group)
    if not native.is_local:
        raise ValueError('read-only backing mappings require a host-local group')
    routes = for_backend(native)
    if routes is None:
        raise RuntimeError('publication requires an initialized vecops group')
    publication = routes.publication
    runtime = current_runtime() or default_runtime()
    if runtime.native.capacity_authority() != publication.authority:
        raise RuntimeError('publication runtime is outside the process-group capacity authority')
    return native, publication, runtime



def reap_readonly_publications(*, group=None):
    """Release local roots after all consumer storages have retired."""
    _, planner, _ = _context(group)
    with planner.lock:
        planner.reap()


def _cohorts(graph, rows, src, across_domains):
    domains = sorted((tuple(sorted(domain.members)) for domain in graph.domains),
                     key=lambda members: (len(members), members))
    groups = {}
    for rank, row in enumerate(rows):
        pool = row['pool']
        domain = () if across_domains else next((members for members in domains if pool in members), (pool,))
        groups.setdefault(domain, []).append(rank)
    spaces = {pool.id: pool.address_space for pool in graph.pools}
    result = []
    for domain, members in groups.items():
        leader = src if src in members else members[0]
        common = set.intersection(*(set(rows[rank]['access']) for rank in members))
        address_space = spaces[rows[leader]['pool']]
        allowed = {pool for pool in common.intersection(rows[leader]['alloc'])
                   if spaces[pool] == address_space}
        ordinary = allowed.difference(rows[leader]['borrow_pools'])
        ranks = {rows[rank]['pool'] for rank in members}.intersection(ordinary)
        # Preserve the original local choices before widening within the
        # leader's actual allocation grant. Imported access never grants writes.
        choices = (ranks, ordinary.intersection(domain), ordinary, allowed)
        pools = tuple(dict.fromkeys(tuple(sorted(choices)) for choices in choices if choices))
        if not pools:
            raise ValueError(f'no common allocatable publication pool for ranks {members}')
        result.append((leader, members, pools))
    return result


def _pack(tensors):
    import torch

    size = 0
    metadata, sources, ends = [], [], []
    for tensor in tensors:
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu' or
                tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.is_quantized):
            raise ValueError('publication accepts contiguous strided CPU tensor values')
        element = tensor.element_size()
        count = tensor.numel() * element
        alignment = max(64, element)
        size = (size + alignment - 1) // alignment * alignment
        if count:
            ends.append(size + count)
            sources.append((size, tensor.detach().resolve_conj().resolve_neg().reshape(-1).view(torch.uint8)))
        metadata.append((list(tensor.shape), str(tensor.dtype).removeprefix('torch.'), size, count))
        size += count
    return size, metadata, sources, ends


def _new_replica(runtime, pools, page, stripe, size, copy, *, readers=(), access_cost=None,
                 optimize_placement=False):
    import torch
    from vecops.memory import native
    from vecops.memory._resource import value
    from vecops.planner import BufferRequirement, GraphMemoryCompiler
    from vecops.planner.compiler import _PlanningCapacityError

    view = runtime.view()
    spaces = {pool.address_space for pool in view.graph.pools if pool.id in pools}
    if len(spaces) != 1:
        raise ValueError('one publication slab requires a common address space')
    space = spaces.pop()
    owner = runtime.participant
    exports = tuple(reader for reader in readers if reader != owner)
    contract = value('SharingContract', id='publication', participants=[owner, *exports],
        producers=[owner], consumers=[owner, *exports], protocol='publish-acquire-retire')
    rounded = (size + page - 1) // page * page
    can_adapt = access_cost is not None and len(pools) > 1 and bool(exports)
    optimize = optimize_placement and can_adapt
    placement = None if optimize else value('PlacementPlan', address_space=space,
        stripe_bytes=stripe, weights=dict.fromkeys(pools, 1), cycle=list(pools), phase=0)
    requirement = BufferRequirement('publication', rounded, alignment=page,
        allowed_pools=pools, placement=placement, read_bytes=rounded, read_only=True,
        sharing_contract=contract, export_to=exports, shared_stripe_bytes=stripe if optimize else None,
        boundary='external', external_role='output',
        independent_mapping=True, backing=native.BackingMode.shareable_remappable)
    compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view),
        shared_read_cost=access_cost if optimize_placement else None)
    try:
        prepared = compiler.prepare_model({}, (), serialized=True, scoped_requirements=[requirement])
    except _PlanningCapacityError:
        if optimize or not can_adapt:
            raise
        # The even stripe exhausted a planning budget. Repack within the
        # same pool grants before allocating or writing any backing.
        requirement = replace(requirement, placement=None, shared_stripe_bytes=stripe)
        compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), shared_read_cost=access_cost)
        prepared = compiler.prepare_model({}, (), serialized=True, scoped_requirements=[requirement])
    try:
        prepared.materialize()
        copy(prepared.tensor(requirement.id, (size,), torch.uint8), 0, size)
        ranges = prepared.export_backing_range(requirement.id)
        region, = prepared.recipe.addresses.regions
        receipt = _range_receipt(ranges, rounded, region.page_bytes)
    finally:
        prepared.close()
    return [ranges], receipt


def _range_receipt(ranges, size, page):
    from vecops.memory import native

    return {'handles': [native._describe_shared_backing(backing) for backing, _, _ in ranges],
            'spans': [(index, offset, count) for index, (_, offset, count) in enumerate(ranges)],
            'bytes': size, 'page': page}


def _map(runtime, receipt):
    from vecops.memory import native

    return native._map_shared_tensor_window(runtime.native, receipt['handles'], receipt['spans'],
                                            receipt['bytes'], receipt['page'])


def _readonly_tensor(buffer, dtype):
    import torch

    # Torch cannot express read-only tensor storage. These exported buffers have
    # OS-enforced read-only mappings despite Torch's generic frombuffer warning.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The given buffer is not writable.*', category=UserWarning)
        return torch.frombuffer(buffer, dtype=dtype)


def _bytes(tensor):
    import torch

    return tensor.reshape(-1).view(torch.uint8)


def _copy_payloads(pairs):
    """Copy disjoint byte spans synchronously on the caller's compute team."""
    from vecops._byte_transfer import prepare_byte_rows

    copy = None
    for source, target in pairs:
        if not source.numel():
            continue
        if copy is None:
            copy = prepare_byte_rows(grain=0, bytes_per_lane=65536)
        copy(source.unsqueeze(0), target.unsqueeze(0))


def _packed_payloads(sources, ends, target, first, end):
    # Only the payload ranges are exposed in the returned tensor mappings.
    for i in range(bisect_right(ends, first), len(sources)):
        start, source = sources[i]
        if start >= end:
            break
        a, b = max(first, start), min(end, ends[i])
        yield source[a - start:b - start], target[a - first:b - first]


def _source_alloc(runtime, allocation):
    info = allocation.info
    ranges = allocation.export_range()
    charged = {record.identity for record in runtime.observe(runtime.view()).allocations
               if record.charged_to_this_runtime and record.owner == runtime.participant}
    if any(backing.physical_identity not in charged for backing, _, _ in ranges):
        raise ValueError('source backing is outside the publication runtime charge')
    if sum(count for _, _, count in ranges) != info.mapped_bytes:
        raise ValueError('exported backing geometry disagrees with allocation')
    return [allocation], _range_receipt(ranges, info.mapped_bytes, info.page_bytes)


def _map_and_retain(runtime, planner, prefix, receipt, metadata, roots, readers, *, private_copy=False):
    import torch

    views = None
    retire = prefix + 'retire/'

    def map_local():
        nonlocal views
        window = _map(runtime, receipt)
        callback = weakref.finalize(window, planner.store.set, retire + str(planner.rank), 'done')
        callback.atexit = False
        base = memoryview(window)
        views = tuple(_readonly_tensor(base[offset:offset + count], getattr(torch, dtype)).reshape(shape)
                      if count else torch.empty(shape, dtype=getattr(torch, dtype))
                      for shape, dtype, offset, count in metadata)
        if private_copy:
            result = tuple(torch.empty_like(view) for view in views)
            _copy_payloads((_bytes(view), _bytes(target)) for view, target in zip(views, result))
            views = result

    try:
        _exchange(planner, prefix + 'map/', map_local)
    except _PublicationPhaseError:
        # Drop failed reader views before any writer refunds this publication.
        views = None
        _exchange(planner, prefix + 'drop-failed-map/', lambda: None)
        raise
    if roots:
        reader_keys = [retire + str(reader) for reader in readers]
        planner.roots.append((reader_keys, roots))
    return views


def _tensor_placements(receipt, metadata, readers):
    """Describe payload subranges in virtual order, without exporting live handles."""
    ends, pools = [], []
    end = 0
    for index, _, length in receipt['spans']:
        end += length
        ends.append(end)
        pools.append(receipt['handles'][index][2])
    for _, _, offset, count in metadata:
        index = bisect_right(ends, offset)
        remaining = count
        segments = []
        while remaining:
            length = min(remaining, ends[index] - offset)
            segments.append((pools[index], length))
            offset += length
            remaining -= length
            index += 1
        yield tuple(segments), tuple(readers)


def _pool_bytes(receipt):
    result = Counter()
    for index, _, count in receipt['spans']:
        result[receipt['handles'][index][2]] += count
    return dict(result)


def _publish(tensors, *, src, group, preferred_pool, stripe_bytes, allocation=None, layout=None,
             source_error=None, optimize_placement=False, across_domains=False, placements=None,
             private_copy=False):
    import torch

    from ._publication_placement import shared_read_cost
    native, planner, runtime = _context(group)
    with planner.lock:
        planner.reap()
        ordinal = planner.next_ordinal()
        prefix = f'vecops/readonly/{ordinal}/'
        rank = planner.rank
        view = runtime.view()
        pool = preferred_pool if preferred_pool is not None else native.payload_pool
        sources, ends = (), ()

        def prepare():
            nonlocal sources, ends
            if type(src) is not int or not 0 <= src < planner.size:
                raise ValueError('publication root is outside its process group')
            if source_error is not None:
                if rank != src:
                    raise ValueError('only the publication root may report a producer error')
                raise RuntimeError(source_error)
            if type(optimize_placement) is not bool or type(across_domains) is not bool:
                raise ValueError('publication placement options must be boolean')
            if across_domains and not optimize_placement:
                raise ValueError('across_domains requires optimize_placement')
            if type(stripe_bytes) is not int or stripe_bytes <= 0:
                raise ValueError('publication stripe must be a positive byte count')
            if pool not in view.allocatable_pools:
                raise ValueError('preferred publication pool is outside the allocation grant')
            if rank == src and layout is None:
                size, metadata, sources, ends = _pack(tensors)
            else:
                if tensors is not None or (rank != src and allocation is not None):
                    raise ValueError('only the publication root may supply tensor values')
                size, metadata = None, None
            if layout is not None:
                shape, dtype = layout
                if shape is not None and dtype is not None:
                    if any(type(x) is not int or x < 0 for x in shape):
                        raise ValueError('publication shape must consist of nonnegative integers')
                    size = math.prod(shape) * dtype.itemsize
                    metadata = [(list(shape), str(dtype).removeprefix('torch.'), 0, size)]
                elif rank == src or shape is not None or dtype is not None:
                    raise ValueError('publication shape and dtype must both be supplied on the root')
                if rank == src and (allocation is None or size != allocation.info.requested_bytes):
                    raise ValueError('publication shape/dtype does not cover source allocation')
            return {'kind': 'broadcast', 'src': src, 'pool': pool, 'alloc': view.allocatable_pools,
                    'access': view.accessible_pools, 'borrow_pools': view.borrow_pools, 'page': planner.page,
                    'participant': runtime.participant,
                    'size': size, 'metadata': metadata, 'stripe': stripe_bytes,
                    'borrow': layout is not None, 'optimize_placement': optimize_placement,
                    'across_domains': across_domains, 'private_copy': private_copy}

        rows = _exchange(planner, prefix + 'plan/', prepare)
        if any(row['kind'] != 'broadcast' for row in rows):
            raise ValueError('ranks disagree about read-only publication operation')
        if any((row['src'], row['stripe'], row['borrow'], row['optimize_placement'], row['across_domains'],
                row['private_copy']) !=
               (src, stripe_bytes, layout is not None, optimize_placement, across_domains, private_copy)
               or (layout is not None and row['metadata'] is not None and row['metadata'] != rows[src]['metadata'])
               for row in rows):
            raise ValueError('ranks disagree about read-only publication parameters')
        if len({row['participant'] for row in rows}) != len(rows):
            raise ValueError('publication requires distinct runtime participants')
        size, metadata = rows[src]['size'], rows[src]['metadata']
        if not size:
            if placements is not None:
                placements.extend(((), ()) for _ in metadata)
            return tuple(torch.empty(shape, dtype=getattr(torch, dtype)) for shape, dtype, _, _ in metadata)

        page = max(row['page'] for row in rows)
        stripe = (stripe_bytes + page - 1) // page * page
        if layout is None:
            groups = _cohorts(runtime.physical_graph, rows, src, across_domains)
            own_group = next(entry for entry in groups if rank in entry[1])
            source_group = next(entry for entry in groups if src in entry[1])
        else:
            own_group = (src, list(range(planner.size)), ())
        roots = []

        def replica_for(cohort, copy):
            from vecops.planner.compiler import _PlanningCapacityError

            _, members, candidates = cohort
            readers = tuple(rows[reader]['participant'] for reader in members)
            for index, pools in enumerate(candidates):
                cost = shared_read_cost(planner.compiler, members) if optimize_placement or len(pools) > 1 else None
                try:
                    return _new_replica(runtime, pools, page, stripe, size, copy, readers=readers,
                                        access_cost=cost, optimize_placement=optimize_placement)
                except _PlanningCapacityError:
                    if index == len(candidates) - 1:
                        raise

        def make_source():
            nonlocal roots
            if rank != src:
                return None
            if layout is not None:
                roots, receipt = _source_alloc(runtime, allocation)
                return receipt

            def write(target, first, end):
                _copy_payloads(_packed_payloads(sources, ends, target, first, end))

            roots, receipt = replica_for(source_group, write)
            return receipt

        source = _exchange(planner, prefix + 'write-source/', make_source)[src]

        def make_replica():
            nonlocal roots
            if rank != own_group[0] or rank == src:
                return None
            source_bytes = _readonly_tensor(memoryview(_map(runtime, source)), torch.uint8)
            roots, receipt = replica_for(own_group,
                lambda target, first, end: _copy_payloads(((source_bytes[first:end], target),)))
            return receipt

        replicas = _exchange(planner, prefix + 'write-replicas/', make_replica)
        leader = own_group[0]
        receipt = source if leader == src else replicas[leader]
        views = _map_and_retain(runtime, planner, prefix, receipt, metadata, roots, own_group[1],
                                private_copy=private_copy)
        copied = 0
        if leader == rank and layout is None:
            copied = sum(item[3] for item in metadata) if rank == src else size
        planner.last = {
            'route': 'borrow_source' if layout is not None else
                     'share_across_domains' if across_domains else 'share_within_domain',
            'owner': leader,
            'readers': own_group[1],
            'copied_bytes': copied,
            'pool_bytes': _pool_bytes(receipt),
        }
        if placements is not None:
            placements.extend(_tensor_placements(receipt, metadata, own_group[1]))
        return views


def _broadcast_private_copies(native, tensors, src, group):
    """Replicate independent storage using the ordinary planned broadcast."""
    import torch
    import torch.distributed as dist

    from vecops.distributed import broadcast_metadata

    if type(src) is not int or not 0 <= src < dist.get_world_size(group):
        raise ValueError('publication root is outside its process group')
    rank = dist.get_rank(group)
    source = rank == src
    description = None
    packed = ()
    try:
        if source:
            _, metadata, packed, _ = _pack(tensors)
            description = {'tensors': [(shape, dtype) for shape, dtype, _, _ in metadata]}
        elif tensors is not None:
            raise ValueError('only the publication root may supply tensor values')
    except (TypeError, ValueError) as error:
        local_error = error
    else:
        local_error = None
    if not native.preparation_consensus(local_error is None):
        raise ValueError('invalid private publication operands') from local_error
    description = broadcast_metadata(description, src=src, group=group)
    global_src = dist.get_global_rank(group, src) if group is not None else src

    try:
        result = [
            torch.empty(shape, dtype=getattr(torch, dtype), device='cpu')
            for shape, dtype in description['tensors']]
        if source:
            _copy_payloads((payload, _bytes(target)) for (_, payload), target in
                           zip(packed, (tensor for tensor in result if tensor.numel()), strict=True))
    except Exception as error:
        local_error = error
    else:
        local_error = None
    if not native.preparation_consensus(local_error is None):
        raise RuntimeError('could not materialize private publication tensors') from local_error
    for local in result:
        storage = local.reshape(-1).view(torch.uint8)
        for chunk in storage.split(64 << 20):
            if chunk.numel():
                dist.broadcast(chunk, src=global_src, group=group)
    return tuple(result)


def publish_readonly_tensors(tensors, *, src=0, group=None, preferred_pool=None, stripe_bytes=2 << 20,
                             optimize_placement=False, across_domains=False, placements=None,
                             private_copy=False):
    """Publish CPU tensor values once per authorized receiver domain.

    The group-relative root supplies contiguous tensors. Peers pass None.
    Host-local results own immutable read-only mappings. With private_copy=True, results
    instead own independent mutable CPU storage. Mixed-host private copies
    are materialized by the common broadcast planner.
    Default even stripes fall back to adaptive placement within the same
    authorized pools if the fixed layout exceeds the planning budget.
    optimize_placement compares layouts against the readers' access costs upfront.
    across_domains additionally allows one shared slab across the group.
    An optional output list receives (ordered (pool, byte count) spans, reader ranks) per tensor.
    The next publication reaps retired roots; callers may also reap on demand.
    """
    if private_copy:
        from vecops.distributed import backend

        if placements is not None:
            raise ValueError('private publication does not expose shared placements')
        native = backend(group)
        if not native.is_local:
            return _broadcast_private_copies(native, tensors, src, group)
    return _publish(tensors, src=src, group=group, preferred_pool=preferred_pool,
                    stripe_bytes=stripe_bytes, optimize_placement=optimize_placement,
                    across_domains=across_domains, placements=placements, private_copy=private_copy)


def publish_readonly(tensor, *, src=0, group=None, preferred_pool=None, stripe_bytes=2 << 20,
                     optimize_placement=False, across_domains=False):
    """Single-tensor value API for a read-only broadcast."""
    return publish_readonly_tensors(None if tensor is None else (tensor,), src=src, group=group,
                                    preferred_pool=preferred_pool, stripe_bytes=stripe_bytes,
                                    optimize_placement=optimize_placement, across_domains=across_domains)[0]


def publish_readonly_allocation(allocation, shape=None, dtype=None, *, src=0, group=None, source_error=None):
    """Borrow a finished managed source allocation using read-only mappings.

    Only src supplies the allocation and its shape/dtype. Peers may omit shape
    and dtype, or supply the same values.
    The producer must finish writing before entry and keep it immutable until all
    aliases have retired. Source pages must be in every reader's access grant.
    """
    return _publish(None, src=src, group=group, preferred_pool=None,
                    stripe_bytes=2 << 20, allocation=allocation,
                    layout=(None if shape is None else tuple(shape), dtype), source_error=source_error)[0]


def _join_receipts(rows):
    if any(row['kind'] != 'chunks' for row in rows):
        raise ValueError('ranks disagree about read-only publication operation')
    if len({row['participant'] for row in rows}) != len(rows):
        raise ValueError('publication requires distinct runtime participants')
    first = rows[0]
    tail, dtype = first['shape'][1:], first['dtype']
    if any(row['shape'][1:] != tail or row['dtype'] != dtype for row in rows):
        raise ValueError('published chunks must have identical trailing dimensions and dtype')
    shape = [sum(row['shape'][0] for row in rows), *tail]
    sources = [(rank, row) for rank, row in enumerate(rows) if row['receipt'] is not None]
    logical = sum(row['bytes'] for row in rows)
    if not sources:
        return (shape, dtype, 0, logical), None

    page = max(row['receipt']['page'] for _, row in sources)
    common_access = set.intersection(*(set(row['access']) for row in rows))
    handles, spans = [], []
    for index, (rank, row) in enumerate(sources):
        receipt = row['receipt']
        logical_bytes = row['bytes']
        if index < len(sources) - 1 and logical_bytes % page:
            raise ValueError(f'non-final rank {rank} chunk must be aligned to the common {page}-byte quantum')
        if receipt['bytes'] != (logical_bytes + page - 1) // page * page:
            raise ValueError(f'rank {rank} chunk backing does not match the common {page}-byte quantum')
        if any(handle[2] not in common_access for handle in receipt['handles']):
            raise ValueError(f'rank {rank} chunk backing is outside a reader access grant')
        if any(handle[4] % page or handle[5] % page or page % handle[6] for handle in receipt['handles']):
            raise ValueError(f'rank {rank} backing range is unaligned for the collective window')
        if any(offset % page or count % page for _, offset, count in receipt['spans']):
            raise ValueError(f'rank {rank} backing spans are unaligned for the collective window')
        spans.extend((len(handles) + ordinal, offset, count) for ordinal, offset, count in receipt['spans'])
        handles.extend(receipt['handles'])
    if len({handle[3] for handle in handles}) != 1:
        raise ValueError('published chunks require one common address space')
    rounded = (logical + page - 1) // page * page
    return (shape, dtype, 0, logical), {'handles': handles, 'spans': spans, 'bytes': rounded, 'page': page}


def publish_readonly_chunks(allocation, shape=None, dtype=None, *, group=None, source_error=None):
    """Concatenate one finished shareable allocation per rank without copying.

    Chunks are ordered by group-relative rank along dimension 0. Each producer
    supplies its exact contiguous shape and dtype. The non-final nonempty chunks
    must fill whole common mapping pages. A zero-byte chunk uses allocation=None.
    Every reader gets a fully read-only view of the concatenated range. Producers
    finish local writes before entry and keep source pages immutable until retire.
    A failed producer may report source_error instead of supplying a chunk.
    """
    import torch

    _, planner, runtime = _context(group)
    with planner.lock:
        planner.reap()
        ordinal = planner.next_ordinal()
        prefix = f'vecops/readonly/{ordinal}/'
        roots = []

        def prepare():
            nonlocal roots
            if source_error is not None:
                raise RuntimeError(source_error)
            local_shape = tuple(shape)
            if not local_shape or any(type(dim) is not int or dim < 0 for dim in local_shape):
                raise ValueError('chunk shape must be nonscalar and contain nonnegative integers')
            if not isinstance(dtype, torch.dtype):
                raise ValueError('chunk dtype must be a torch dtype')
            size = math.prod(local_shape) * dtype.itemsize
            receipt = None
            if size:
                if allocation is None or size != allocation.info.requested_bytes:
                    raise ValueError('chunk shape and dtype do not cover the source allocation')
                roots, receipt = _source_alloc(runtime, allocation)
            elif allocation is not None:
                raise ValueError('empty chunk must have no allocation')
            return {'kind': 'chunks', 'shape': local_shape, 'dtype': str(dtype).removeprefix('torch.'),
                    'bytes': size, 'receipt': receipt, 'access': runtime.view().accessible_pools,
                    'participant': runtime.participant}

        rows = _exchange(planner, prefix + 'plan/', prepare)
        metadata, receipt = _join_receipts(rows)
        if receipt is None:
            return torch.empty(metadata[0], dtype=getattr(torch, metadata[1]))
        readers = list(range(planner.size))
        views = _map_and_retain(runtime, planner, prefix, receipt, [metadata], roots, readers)
        planner.last = {
            'route': 'borrow_chunks',
            'owners': [rank for rank, row in enumerate(rows) if row['receipt'] is not None],
            'readers': readers,
            'copied_bytes': 0,
            'pool_bytes': _pool_bytes(receipt),
        }
        return views[0]
