# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Check that a mixed all-gather becomes resident submit and await actions."""

import json
import mmap
import os

import torch
import torch.distributed as dist

from vecops import distributed
from vecops.graph import GraphCapture


def replay_gather_producer(rank, size, backend):
    from vecops.graph._metadata import bind_metadata, metadata_mode

    extent = backend.payload_page // 4
    source = torch.empty(extent, dtype=torch.float32)
    plus_one = torch.ones_like(source)
    external = torch.full_like(source, -77)
    target = torch.empty(size * extent, dtype=source.dtype)
    operands = source, plus_one, external, target

    def prepare(mode):
        def gather(value, increment, caller_storage, output):
            private = mode not in ('caller', 'asymmetric') or (mode == 'asymmetric' and rank != 0)
            shard = torch.empty_like(value) if private else caller_storage
            torch.add(value, increment, out=shard)
            if mode == 'writers':
                torch.relu_(shard)
            pending = distributed.launch('all_gather_into_tensor', [output], [shard],
                                         output=output, async_op=True)
            pending.wait()
            return output

        capture = GraphCapture('mixed-gather-producer-' + mode)
        with metadata_mode() as fake:
            capture.capture_torch_metadata(gather, *(fake.from_tensor(value) for value in operands))
        bind_metadata(capture, operands)
        options = dict(native_operators=distributed.native_operators(), native_pointwise=True)
        if mode == 'provided' and rank == 0:
            from vecops import memory
            from vecops.planner.compiler import GraphMemoryCompiler, ProgramCall

            plan = capture.prepare_torch(**options)
            runtime = memory.default_runtime().native
            view = runtime.view(runtime.current_scope())
            compiler = GraphMemoryCompiler(runtime, view, runtime.snapshot(view), native_module=memory.native)
            requirements = plan.managed_requirements
            call = ProgramCall('gather', 'gather', bindings={req.id:req.id for req in requirements})
            prepared = compiler.prepare_model({'gather':requirements}, [call], serialized=True)
            prepared.materialize()
            return plan.compile(memory_program=prepared, memory_call='gather')
        return capture.compile_torch(**options)

    modes = ('caller', 'direct', 'asymmetric', 'provided', 'writers')
    graphs = {mode:prepare(mode) for mode in modes}
    copied = {}
    try:
        for mode,graph in graphs.items():
            metadata = graph.allocator_policy['native_action_metadata']
            publications = [row for action in metadata for row in action['edges']
                            if row['kind'] == 'producer-publication']
            if mode == 'direct':
                publication, = publications
                assert publication['removed_snapshot_bytes'] == extent * 4, metadata
                assert publication['data_action'] == 'publish-only', publication
                assert publication['binding'] == 'graph-owned-shared-memory', publication
                assert publication['page_bytes'] == backend.payload_page, publication
                assert publication['reuse_after'] == 'local-reader-ack-and-remote-send-completion'
            else:
                assert not publications, metadata
            copied[mode] = []
            for epoch in range(4):
                source.fill_(64 * epoch + rank)
                external.fill_(-77)
                dist.barrier()
                before = backend.statistics()['copy_bytes']
                actual = graph.run_tensors(operands)
                copied[mode].append(backend.statistics()['copy_bytes'] - before)
                for peer, shard in enumerate(actual.view(size, extent)):
                    assert (shard == 64 * epoch + peer + 1).all(), (mode, epoch, peer)
                if mode not in ('caller', 'asymmetric') or (mode == 'asymmetric' and rank != 0):
                    assert (external == -77).all(), mode
        assert all(a-b == extent * 4 for a,b in zip(copied['caller'],copied['direct'],strict=True)), copied
        assert all(copied[mode] == copied['caller'] for mode in modes[2:]), copied
        print(f'VECOPS_RESIDENT_PRODUCER rank={rank} ' + json.dumps(copied), flush=True)
    finally:
        for graph in graphs.values():
            graph.close()


def replay_exchange(rank, size):
    counts = [(rank + peer) % 4 for peer in range(size)]
    source = torch.empty(sum(counts), dtype=torch.int32)
    target = torch.empty_like(source)

    def exchange(input, output):
        distributed.launch('all_to_all_single', [output], [input], output=output,
                           input_splits=counts, output_splits=counts, async_op=True).wait()
        return output

    capture = GraphCapture('rank-incident-exchange')
    capture.capture_torch(exchange, source, target)
    graph = capture.compile_torch(native_operators=distributed.native_operators(), borrow_outputs=True)
    try:
        actions = graph.native_graph_actions()
        assert [action[1] for action in actions] == ['comm.submit', 'comm.await'], actions
        for epoch in range(3):
            for destination, shard in enumerate(source.split(counts)):
                shard.fill_(1000 * epoch + 100 * rank + destination)
            dist.barrier()
            actual = graph.run_tensors((source, target))
            for origin, shard in enumerate(actual.split(counts)):
                assert (shard == 1000 * epoch + 100 * origin + rank).all()
    finally:
        graph.close()


def replay_scatter(rank, size):
    output = torch.empty(rank + 1, dtype=torch.int64)
    sources = tuple(torch.empty(peer + 1, dtype=output.dtype) for peer in range(size)) if rank == 0 else ()

    def scatter(target, *operands):
        distributed.launch('scatter', [target], list(operands), output=target,
                           root=0, async_op=True).wait()
        return target

    capture = GraphCapture('rank-incident-scatter')
    capture.capture_torch(scatter, output, *sources)
    graph = capture.compile_torch(native_operators=distributed.native_operators(), borrow_outputs=True)
    try:
        actions = graph.native_graph_actions()
        assert [action[1] for action in actions] == ['comm.submit', 'comm.await'], actions
        for epoch in range(3):
            for peer, payload in enumerate(sources):
                payload.fill_(500 * epoch + peer + 7)
            dist.barrier()
            actual = graph.run_tensors((output, *sources))
            assert (actual == 500 * epoch + rank + 7).all()
    finally:
        graph.close()


def replay_strided_exchange(rank, size):
    input_storage = torch.full((size, 22, 3), -77, dtype=torch.int32)
    output_storage = torch.full((size, 3, 23), -91, dtype=torch.int32)
    source = input_storage[:, 1::2, :].transpose(1, 2)
    target = output_storage[:, :, 2::2]

    def exchange(input, output):
        distributed.launch('all_to_all_single', [output], [input], output=output,
                           async_op=True).wait()
        return output

    capture = GraphCapture('strided-native-exchange')
    capture.capture_torch(exchange, source, target)
    graph = capture.compile_torch(native_operators=distributed.native_operators(), borrow_outputs=True)
    try:
        actions = graph.native_graph_actions()
        assert [action[1] for action in actions] == ['comm.submit', 'comm.await'], actions
        values = torch.arange(33, dtype=source.dtype).reshape(3, 11)
        for epoch in range(3):
            for peer, shard in enumerate(source):
                shard.copy_(10000 * epoch + 100 * rank + peer * 33 + values)
            dist.barrier()
            result = graph.run_tensors((source, target))
            for peer, shard in enumerate(result):
                assert torch.equal(shard, 10000 * epoch + 100 * peer + rank * 33 + values)
            assert (output_storage[:, :, 1::2] == -91).all()
            assert (output_storage[:, :, 0] == -91).all()
            assert (input_storage[:, ::2, :] == -77).all()
        hot = graph.native_graph_actions()
        assert hot[0][-1] >= 3 and hot[1][-1] >= 3, hot
    finally:
        graph.close()


def replay_strided_gather(rank, size):
    # The per-peer output shards have partial storage coverage. Copying a
    # ready ingress must only fill its packed slice, then unpack after await.
    extent = 385
    storage = [torch.full((extent * 2,), -1, dtype=torch.int32) for _ in range(size)]
    outputs = tuple(tensor[::2] for tensor in storage)
    source = torch.full((extent * 2,), -2, dtype=torch.int32)[1::2]

    def gather(input, *targets):
        pending = distributed.launch('all_gather', list(targets), [input], async_op=True)
        pending.wait()
        return targets

    capture = GraphCapture('strided-ingress-gather')
    capture.capture_torch(gather, source, *outputs)
    graph = capture.compile_torch(native_operators=distributed.native_operators(), borrow_outputs=True)
    try:
        actions = graph.native_graph_actions()
        assert [action[1] for action in actions] == ['comm.submit', 'comm.await'], actions
        for epoch in range(3):
            source.fill_(100 * epoch + rank)
            for tensor in storage:
                tensor[::2].fill_(-3)
            dist.barrier()
            actual = graph.run_tensors((source, *outputs))
            for peer, (view, tensor) in enumerate(zip(actual, storage, strict=True)):
                assert (view == 100 * epoch + peer).all()
                assert (tensor[1::2] == -1).all()
    finally:
        graph.close()


def reject_mapped_operand_overlap(size):
    from vecops.graph._metadata import bind_metadata, metadata_mode

    def gather(source, output):
        distributed.launch('all_gather_into_tensor', [output], [source], output=output,
                           async_op=True).wait()
        return output

    extent = 256
    length = size * extent * 4
    handle = os.memfd_create('vecops-collective-alias')
    try:
        os.ftruncate(handle, length)
        with mmap.mmap(handle, length) as first, mmap.mmap(handle, length) as second:
            source = torch.frombuffer(first, dtype=torch.int32, count=extent)
            target = torch.frombuffer(second, dtype=torch.int32)
            assert source.data_ptr() != target.data_ptr()
            capture = GraphCapture('mapped-collective-overlap')
            with metadata_mode() as mode:
                capture.capture_torch_metadata(gather, mode.from_tensor(source), mode.from_tensor(target))
            bind_metadata(capture, (source, target))
            try:
                capture.compile_torch(native_operators=distributed.native_operators())
            except RuntimeError as error:
                assert 'certify disjoint physical collective operands' in str(error), error
            else:
                raise AssertionError('collective admitted overlapping physical input and output')
            del capture, source, target
    finally:
        os.close(handle)


def replay_with_idle_sites(rank, size, backend):
    from vecops.graph._metadata import bind_metadata, metadata_mode

    def gather(source, output):
        distributed.launch('all_gather_into_tensor', [output], [source], output=output,
                           async_op=True).wait()
        return output

    graphs = []
    source = torch.full((72,), rank + 1, dtype=torch.int32)
    target = torch.empty(size * 72, dtype=source.dtype)
    before = backend.statistics()['profile_graph_owner_slots_visited']
    try:
        for i in range(20):
            capture = GraphCapture(f'idle-collective-site-{i}')
            with metadata_mode() as mode:
                capture.capture_torch_metadata(gather, mode.from_tensor(source), mode.from_tensor(target))
            bind_metadata(capture, (source, target))
            graphs.append(capture.compile_torch(native_operators=distributed.native_operators()))
        assert backend.statistics()['profile_graph_owner_slots_visited'] == before
        dist.barrier()
        result = graphs[4].run_tensors((source, target))
        for peer, shard in enumerate(result.view(size, -1)):
            assert (shard == peer + 1).all()
        counters = backend.statistics()
        assert counters['profile_graph_owner_slots_visited'] > before
        assert counters['profile_graph_owner_peak_active'] == 1
    finally:
        for graph in graphs:
            graph.close()


def same_peer_tag(rank, size):
    if rank == 0:
        first = distributed.send(torch.tensor([379, 401]), size - 1, tag=857, async_op=True)
        second = distributed.send(torch.tensor([415]), size - 1, tag=857, async_op=True)
        second.wait()
        first.wait()
    elif rank == size - 1:
        first = torch.empty(2, dtype=torch.int64)
        second = torch.empty(1, dtype=torch.int64)
        distributed.recv(first, 0, tag=857)
        distributed.recv(second, 0, tag=857)
        assert first.tolist() == [379, 401] and second.tolist() == [415]
    dist.barrier()


def run():
    session = distributed.initialize_mpi()
    rank, size = session.rank, session.size
    backend = distributed.backend()
    assert not backend.is_local
    extent = 288 * 1024 // 2
    source = torch.full((extent,), rank + 1, dtype=torch.bfloat16)
    destination = torch.empty(size * extent, dtype=source.dtype)
    independent = torch.full((32768,), 2, dtype=torch.float32)
    increment = torch.full_like(independent, 3)
    result = torch.empty_like(independent)

    def function(tensor, output, left, right, extra):
        pending = distributed.launch('all_gather_into_tensor', [output], [tensor],
                                     output=output, async_op=True)
        torch.add(left, right, out=extra)
        pending.wait()
        return output, extra

    operands = source, destination, independent, increment, result
    capture = GraphCapture('mixed-resident-gather')
    if os.environ.get('VECOPS_TEST_EXPECT_UNQUALIFIED_MPI') == '1':
        from vecops.graph._metadata import bind_metadata, metadata_mode

        def reject(action):
            try:
                action()
            except RuntimeError as error:
                assert 'requires a qualified copy-free MPI owner' in str(error), error
            else:
                raise AssertionError('dedicated owner admitted an unqualified MPI payload')

        with metadata_mode() as mode:
            capture.capture_torch_metadata(function, *(mode.from_tensor(value) for value in operands))
        bind_metadata(capture, operands)
        reject(lambda: capture.compile_torch(native_operators=distributed.native_operators(),
                                             native_pointwise=True, borrow_outputs=True))
        reject(lambda: dist.all_gather_into_tensor(destination, source))
        reject(lambda: GraphCapture('sampled-gather-reject').capture_torch(function, *operands))
        edges = [(peer, (peer + 1) % size, 374, 4, torch.int32) for peer in range(size)]
        reject(lambda: distributed.prepare_point_to_point_edges(edges, graph_payloads=True))
        dist.barrier()
        print(f'VECOPS_RESIDENT_UNQUALIFIED rank={rank}', flush=True)
        dist.destroy_process_group()
        session.finalize()
        return
    capture.capture_torch(function, *operands)
    graph = capture.compile_torch(native_operators=distributed.native_operators(),
                                  native_pointwise=True, borrow_outputs=True)
    try:
        receipt = graph.native_graph_actions()
        names = [action[1] for action in receipt]
        assert names == ['comm.submit', 'comm.await'], receipt
        assert receipt[0][2] == 'submit' and receipt[1][2] == 'await'
        assert receipt[0][3] == receipt[1][3]
        for epoch in range(3):
            source.fill_(epoch * 17 + rank + 1)
            independent.fill_(epoch + 2)
            dist.barrier()
            gathered, side = graph.run_tensors(operands)
            for peer, shard in enumerate(gathered.view(size, extent)):
                assert (shard == epoch * 17 + peer + 1).all()
            assert (side == epoch + 5).all()
        hot = graph.native_graph_actions()
        assert hot[0][-1] >= 1 and hot[1][-1] >= 1, hot
        print(f'VECOPS_RESIDENT rank={rank} ' + json.dumps(hot), flush=True)
    finally:
        graph.close()
    replay_gather_producer(rank, size, backend)
    replay_exchange(rank, size)
    replay_scatter(rank, size)
    replay_strided_exchange(rank, size)
    replay_strided_gather(rank, size)
    reject_mapped_operand_overlap(size)
    if os.environ.get('VECOPS_COMM_PROFILE_PHASES') == '1':
        replay_with_idle_sites(rank, size, backend)
    same_peer_tag(rank, size)
    dist.destroy_process_group()
    session.finalize()


if __name__ == '__main__':
    run()
