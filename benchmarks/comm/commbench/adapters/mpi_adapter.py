# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Independent direct MPI reference via mpi4py CPU buffers."""

from collections.abc import Callable
from itertools import accumulate
from math import prod

from .buffers import Buffers, IndependentCompute


class MpiAdapter:
    def __init__(self, config):
        self.config = config

    def __enter__(self):
        import torch
        from mpi4py import MPI

        self.torch, self.MPI = torch, MPI
        torch.set_num_threads(self.config.torch_threads)
        self.comm = MPI.COMM_WORLD.Dup()
        self.rank, self.size = self.comm.rank, self.comm.size
        return self

    def __exit__(self, *exception):
        if exception[0] is not None and self.size > 1:
            self.comm.Abort(1)
        self.comm.Free()

    def barrier(self):
        self.comm.Barrier()

    def describe(self):
        return dict(adapter="mpi", MPI=self.MPI.Get_library_version().strip(),
                    thread_level=self.MPI.Query_thread(), torch=self.torch.__version__)

    def unsupported(self, case):
        if case.mode.startswith("graph"):
            return "direct MPI adapter executes eager requests only"
        if self.config.comm_workers:
            return "direct MPI reference uses the calling thread"
        if case.ownership == "read_only_shared":
            return "direct MPI adapter materializes private outputs"
        if case.operation == "directed_gather":
            return "multiple directed gather receivers are unavailable in the direct MPI adapter"
        if case.operation == "all_gather" and case.axis != 0:
            return "direct MPI packed AllGather requires axis 0"
        if case.input_layout not in {"contiguous", "ragged"} or case.output_layout not in {"contiguous", "ragged"}:
            return "direct MPI adapter uses typed or byte views of packed CPU buffers"
        if case.dtype in {"bf16", "fp16"} and case.operation in {"all_reduce", "reduce", "reduce_scatter"}:
            return f"MPI reference has no portable {case.dtype.upper()} numeric reduction datatype"
        if (case.input_pool, case.output_pool) != ("default", "default"):
            return "this adapter has no explicit external tensor pool binding"
        return None

    def prepare(self, case):
        return MpiCase(self, case)


class MpiTasks:
    def __init__(self, mpi, requests):
        self.mpi, self.requests = mpi, list(requests)

    def wait(self):
        self.mpi.Request.Waitall(self.requests)

    def progress(self):
        return self.mpi.Request.Testall(self.requests)


class MpiCase:
    def __init__(self, adapter, case):
        self.adapter, self.case = adapter, case
        self._mpi = adapter.MPI
        self._comm = adapter.comm
        self.rank = adapter.rank
        self.buffers = [Buffers(case, self.rank) for _ in range(case.queue_depth)]
        self.compute = IndependentCompute(case.compute, adapter.torch) if case.compute is not None else None
        self.description = dict(replay="eager_mpi", provider_submit_observation="native_mpi_nonblocking",
                                includes_contract_materialization=case.operation == "broadcast"
                                and case.ownership != "inplace")
        self._calls: list[Callable] = [self._prepare(buf, index) for index, buf in enumerate(self.buffers)]

    def reset(self, generation):
        if self.compute is not None:
            self.compute.reset()
        for slot, buf in enumerate(self.buffers):
            buf.reset(generation * len(self.buffers) + slot)

    def validate(self, generation):
        for slot, buf in enumerate(self.buffers):
            buf.validate(generation * len(self.buffers) + slot)
        if self.compute is not None:
            self.compute.validate()

    def close(self):
        pass

    def submit(self, slot, *, blocking=False):
        tasks = MpiTasks(self._mpi, self._calls[slot]())
        if blocking:
            tasks.wait()
        return tasks

    def _raw(self, tensor):
        return tensor.view(-1).view(self.adapter.torch.uint8).numpy()

    def _prepare_p2p(self, buf, slot):
        mpi, comm = self._mpi, self._comm
        case = self.case
        positions = {(source, target): index for index, (source, target, _)
                     in enumerate(sorted(case.transfers))}
        first_tag = slot * len(positions)
        if first_tag + len(positions) - 1 > comm.Get_attr(mpi.TAG_UB):
            raise ValueError("point-to-point tags exceed MPI_TAG_UB")
        sends = [
            (self._raw(part), target, first_tag + positions[source, target])
            for part, spec in zip(buf.source.parts, buf.input_specs, strict=True)
            for source, target in spec.contributors
        ]
        receives = [
            (self._raw(part), source, first_tag + positions[source, target])
            for part, spec in zip(buf.target.parts, buf.output_specs, strict=True)
            for source, target in spec.contributors
        ]

        def invoke():
            incoming = [comm.Irecv([tensor, mpi.BYTE], source=source, tag=tag)
                        for tensor, source, tag in receives]
            outgoing = [comm.Isend([tensor, mpi.BYTE], dest=target, tag=tag)
                        for tensor, target, tag in sends]
            return incoming + outgoing

        return invoke

    def _prepare(self, buf, slot):
        mpi, comm = self._mpi, self._comm
        case = self.case
        op = case.operation
        root, item_size = case.root, case.bytes_per_element
        source, target = buf.source.joined, buf.target.joined
        if op == "barrier":
            return lambda: (comm.Ibarrier(),)
        if op == "p2p":
            return self._prepare_p2p(buf, slot)
        if op in {"reduce", "all_reduce", "reduce_scatter"}:
            mpi_type = dict(u8=mpi.UINT8_T, i32=mpi.INT32_T, i64=mpi.INT64_T, fp32=mpi.FLOAT)[case.dtype]
            send = mpi.IN_PLACE if target is source else [source.view(-1).numpy(), mpi_type]
            recv = [target.view(-1).numpy(), mpi_type] if target is not None else None
            if op == "reduce":
                return lambda: (comm.Ireduce(send, recv, op=mpi.SUM, root=root),)
            if op == "all_reduce":
                return lambda: (comm.Iallreduce(send, recv, op=mpi.SUM),)
            return lambda: (comm.Ireduce_scatter_block(send, recv, op=mpi.SUM),)
        raw_source, raw_target = (self._raw(value) if value is not None else None
                                  for value in (source, target))
        send = [raw_source, mpi.BYTE] if raw_source is not None else None
        recv = [raw_target, mpi.BYTE] if raw_target is not None else None
        if op == "broadcast":
            def invoke():
                if self.rank == root and source is not target:
                    target.copy_(source)
                return (comm.Ibcast(recv, root=root),)
            return invoke
        if op == "all_gather":
            return lambda: (comm.Iallgather(send, [raw_target, case.shard_bytes, mpi.BYTE]),)
        if op == "all_gatherv":
            counts = [count * item_size for count in case.counts]
            recv = [raw_target, counts, list(accumulate(counts, initial=0))[:-1], mpi.BYTE]
            return lambda: (comm.Iallgatherv(send, recv),)
        if op in {"all_to_all", "all_to_allv"}:
            if op == "all_to_all":
                return lambda: (comm.Ialltoall([raw_source, case.shard_bytes, mpi.BYTE],
                                              [raw_target, case.shard_bytes, mpi.BYTE]),)
            source_sizes = [prod(spec.shape) * item_size for spec in buf.input_specs]
            target_sizes = [prod(spec.shape) * item_size for spec in buf.output_specs]
            send = [raw_source, source_sizes, list(accumulate(source_sizes, initial=0))[:-1], mpi.BYTE]
            recv = [raw_target, target_sizes, list(accumulate(target_sizes, initial=0))[:-1], mpi.BYTE]
            return lambda: (comm.Ialltoallv(send, recv),)
        if op == "gather":
            recv = [raw_target, case.shard_bytes, mpi.BYTE] if self.rank == root else None
            return lambda: (comm.Igather(send, recv, root=root),)
        if op == "scatter":
            send = [raw_source, case.shard_bytes, mpi.BYTE] if self.rank == root else None
            return lambda: (comm.Iscatter(send, recv, root=root),)
        raise RuntimeError(f"missing MPI adapter for {op}")
