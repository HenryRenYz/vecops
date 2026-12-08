# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Independent direct MPI reference via mpi4py CPU buffers."""

from collections.abc import Callable
from contextlib import contextmanager
from itertools import accumulate
from math import prod
from time import perf_counter_ns

from ..observations import TRACE_CLOCK
from ..openmp import initialize_torch
from ._runtime import loaded_runtime_images, mpi_transport_environment
from .buffers import Buffers, IndependentCompute, TensorBundle, external_endpoint_bundles


def _direct_post(operation, *args, **options):
    return operation(*args, **options)


def _supports_layout_materialization(case):
    return case.operation in {"all_gather", "all_gatherv", "all_to_all", "all_to_allv", "all_reduce"} or (
        case.ownership == "inplace" and case.operation in {"reduce", "broadcast"}
    )


class MpiAdapter:
    def __init__(self, config):
        self.config = config
        self.observation = None

    def __enter__(self):
        torch, self.openmp_places = initialize_torch(self.config)
        from mpi4py import MPI

        self.torch, self.MPI = torch, MPI
        self.comm = MPI.COMM_WORLD.Dup()
        self.rank, self.size = self.comm.rank, self.comm.size
        return self

    def __exit__(self, *exception):
        if exception[0] is not None and self.size > 1:
            self.comm.Abort(1)
        self.comm.Free()

    def barrier(self):
        self.comm.Barrier()

    @contextmanager
    def observe_round(self, _level):
        observation = _MpiObservation()
        self.observation = observation
        try:
            yield observation
        finally:
            self.observation = None

    def describe(self):
        return dict(adapter="mpi", MPI=self.MPI.Get_library_version().strip(),
                    thread_level=self.MPI.Query_thread(), torch=self.torch.__version__,
                    openmp_places=self.openmp_places,
                    launcher=self.config.launcher, runtime_images=loaded_runtime_images("libmpi"),
                    mpi_transport_environment=mpi_transport_environment())

    def unsupported(self, case):
        if case.mode.startswith("graph"):
            return "direct MPI adapter executes eager requests only"
        if self.config.comm_workers:
            return "direct MPI reference uses the calling thread"
        if case.ownership == "read_only_shared":
            return "direct MPI adapter materializes private outputs"
        if case.operation == "directed_gather":
            return "multiple directed gather receivers are unavailable in the direct MPI adapter"
        if not _supports_layout_materialization(case) and (
            "list" in (case.input_layout, case.output_layout)
            or "strided" in (case.input_contiguity, case.output_contiguity)
        ):
            return "direct MPI adapter uses typed or byte views of packed CPU buffers"
        if case.pipeline == "pointwise" and "list" in (case.input_layout, case.output_layout):
            return "pointwise producer/consumer execution requires joined buffers"
        if case.pipeline not in (None, "round_trip", "pointwise"):
            return "direct MPI adapter does not expose dependent producer/consumer replay"
        if case.prepared_p2p:
            return "direct MPI adapter does not expose persistent endpoint requests"
        if case.dtype in {"bf16", "fp16"} and case.operation in {"all_reduce", "reduce", "reduce_scatter"}:
            return f"MPI reference has no portable {case.dtype.upper()} numeric reduction datatype"
        if (case.input_pool, case.output_pool) != ("default", "default"):
            return "this adapter has no explicit external tensor pool binding"
        return None

    def prepare(self, case):
        return MpiCase(self, case)


class _MpiObservation:
    def __init__(self):
        self.intervals = []
        self.post_ns = 0
        self.poll_ns = 0
        self.layout_counters = {}

    def add(self, kind, start, stop, *, phase=None):
        entry = dict(kind=kind, start_ns=start, end_ns=stop)
        if phase is not None:
            entry["phase"] = phase
        self.intervals.append(entry)

    def layout_copy(self, phase, start, stop, bytes_moved):
        self.add("cpu", start, stop, phase=phase)
        for suffix, value in (("ns", stop - start), ("bytes", bytes_moved)):
            counter = f"{phase}_{suffix}"
            self.layout_counters[counter] = self.layout_counters.get(counter, 0) + value

    def record(self, start_ns, finish_ns):
        return dict(intervals=self.intervals,
                    coverage={"mpi": "complete", "sdma": "complete", "cpu": "partial", "wait": "partial"},
                    counters={"mpi_post_api_ns": self.post_ns, "mpi_poll_api_ns": self.poll_ns,
                              **self.layout_counters},
                    interval_clock=TRACE_CLOCK,
                    reason="MPI completion is observed at Testall/Waitall, with MPI-internal CPU work unobserved")


class MpiTasks:
    def __init__(self, mpi, requests, observation=None, posted=()):
        self.mpi, self.requests = mpi, list(requests)
        self.observation, self.posted = observation, tuple(posted)

    def _complete(self, now):
        for start in self.posted:
            self.observation.add("mpi", start, now)
        self.posted = ()

    def wait(self):
        if self.observation is None or not self.posted:
            self.mpi.Request.Waitall(self.requests)
        else:
            start = perf_counter_ns()
            self.mpi.Request.Waitall(self.requests)
            now = perf_counter_ns()
            self.observation.add("wait", start, now)
            self._complete(now)

    def progress(self):
        if self.observation is None or not self.posted:
            return self.mpi.Request.Testall(self.requests)
        start = perf_counter_ns()
        done = self.mpi.Request.Testall(self.requests)
        now = perf_counter_ns()
        self.observation.poll_ns += now - start
        if done:
            self._complete(now)
        return done


class _LayoutMaterialization:
    """Per-slot MPI buffers and copies between same-process private tensors."""

    @staticmethod
    def prepare(logical_source, logical_target, auxiliary, *, rank_major_output=False):
        def packed(side, logical, *, rank_major=False):
            if not logical.parts:
                return logical
            if logical.joined is not None and logical.joined.is_contiguous() and (
                not rank_major or all(part.is_contiguous() for part in logical.parts)
            ):
                return logical
            bundle = auxiliary(side, None, packed=True)
            bundle.joined.zero_()  # First touch private staging during preparation.
            if rank_major:
                # MPI receives one contiguous run per rank. Concatenating
                # along an inner axis can interleave the runs in the output.
                flat = bundle.joined.view(-1)
                blocks = flat.split([part.numel() for part in logical.parts])
                parts = tuple(block.view(part.shape) for block, part in zip(blocks, logical.parts, strict=True))
                return TensorBundle(parts, bundle.joined)
            return bundle

        source = packed("input", logical_source)
        # Preserve the original MPI in-place selection for one logical operand.
        target = source if logical_target is logical_source else packed(
            "output", logical_target, rank_major=rank_major_output,
        )
        if source is logical_source and target is logical_target:
            return None
        return _LayoutMaterialization(logical_source, logical_target, source, target)

    def __init__(self, logical_source, logical_target, source, target):
        self.source, self.target = source, target
        self.active = False
        self.pack = self._copies(source, logical_source)
        self.unpack = self._copies(logical_target, target)

    @staticmethod
    def _copies(target, source):
        if target is source:
            return (), 0
        pairs = tuple((dst, src) for dst, src in zip(target.parts, source.parts, strict=True) if dst.numel())
        return pairs, sum(dst.numel() * dst.element_size() for dst, _ in pairs)

    @staticmethod
    def _copy(work, observation, phase):
        pairs, bytes_moved = work
        if not pairs:
            return
        start = perf_counter_ns() if observation is not None else None
        for target, source in pairs:
            target.copy_(source)
        if observation is not None:
            observation.layout_copy(phase, start, perf_counter_ns(), bytes_moved)

    def begin(self, observation):
        if self.active:
            raise RuntimeError("MPI layout slot still owns a request")
        self.active = True
        self._copy(self.pack, observation, "layout_pack")

    def finish(self, observation):
        self._copy(self.unpack, observation, "layout_unpack")
        self.active = False


class _MaterializedMpiTasks:
    def __init__(self, tasks, layout):
        self.tasks = tasks
        self.layout = layout
        self.error = None

    def _advance(self, blocking):
        if self.error is not None:
            raise self.error
        if self.tasks is None:
            return True
        try:
            if blocking:
                self.tasks.wait()
            elif not self.tasks.progress():
                return False
            self.layout.finish(self.tasks.observation)
        except BaseException as error:
            self.error = error
            raise
        self.tasks = None
        return True

    def wait(self):
        self._advance(blocking=True)

    def progress(self):
        return self._advance(blocking=False)


class MpiCase:
    def __init__(self, adapter, case):
        self.adapter, self.case = adapter, case
        self._mpi = adapter.MPI
        self._comm = adapter.comm
        self.rank = adapter.rank
        self.buffers = [Buffers(case, self.rank) for _ in range(case.queue_depth)]
        self.compute = IndependentCompute(case.compute, adapter.torch) if case.compute is not None else None
        self._pipeline_output = None
        sources = [buf.source for buf in self.buffers]
        if case.pipeline == "pointwise":
            buf, = self.buffers
            sources[0] = buf.auxiliary("input", None)
            self._pipeline_output = buf.auxiliary("output", None)
            self._pointwise_input = buf.source.joined, sources[0].joined
            self._pointwise_output = buf.target.joined, self._pipeline_output.joined
        self._layouts = [
            _LayoutMaterialization.prepare(source, buf.target, buf.auxiliary,
                                           rank_major_output=case.operation == "all_gather" and case.axis != 0)
            if _supports_layout_materialization(case) else None
            for buf, source in zip(self.buffers, sources, strict=True)
        ]
        self._calls: list[Callable] = [
            self._prepare(buf, index, source, layout)
            for index, (buf, source, layout) in enumerate(zip(self.buffers, sources, self._layouts, strict=True))
        ]
        if case.pipeline == "round_trip":
            self._prepare_round_trip()
        materialized = any(layout is not None for layout in self._layouts)
        if case.pipeline == "round_trip":
            self.submit = self._submit_round_trip
        elif case.pipeline == "pointwise":
            self._pointwise_collective = self._submit_materialized if materialized else self.submit
            self.submit = self._submit_pointwise
        elif materialized:
            # All slots realize the same layout. Keep staging outside packed submit.
            self.submit = self._submit_materialized
        self.description = dict(replay="eager_mpi", provider_submit_observation="native_mpi_nonblocking",
                                buffer_transport="explicit_layout" if materialized else "packed",
                                includes_contract_materialization=materialized or (
                                    case.operation == "broadcast" and case.ownership != "inplace"
                                ))
        if self._pipeline_output is not None:
            self.description["workload_pipeline"] = case.pipeline

    def _pointwise_add(self, pair, phase):
        source, target = pair
        observation = self.adapter.observation
        if observation is None:
            self.adapter.torch.add(source, 1, out=target)
        else:
            start = perf_counter_ns()
            self.adapter.torch.add(source, 1, out=target)
            observation.add("cpu", start, perf_counter_ns(), phase=phase)

    def _submit_pointwise(self, slot, *, blocking=False):
        if not blocking or slot != 0:
            raise ValueError("MPI pointwise requires one blocking eager slot")
        self._pointwise_add(self._pointwise_input, "pointwise_producer")
        tasks = self._pointwise_collective(slot, blocking=True)
        self._pointwise_add(self._pointwise_output, "pointwise_consumer")
        return tasks

    def _prepare_round_trip(self):
        buf, = self.buffers
        self._pipeline_output = buf.auxiliary("input", None)

        def opposite_auxiliary(side, allocate, *, packed=False):
            return buf.auxiliary("input" if side == "output" else "output", allocate, packed=packed)

        layout = _LayoutMaterialization.prepare(buf.target, self._pipeline_output, opposite_auxiliary)
        self._layouts.append(layout)
        source, target = (buf.target, self._pipeline_output) if layout is None else (layout.source, layout.target)
        self._calls.append(self._prepare_all_to_all(self._raw(source.joined), self._raw(target.joined),
                                                    buf.output_specs, buf.input_specs))
        self._round_trip_legs = tuple(MpiCase._submit_materialized if layout is not None else MpiCase.submit
                                      for layout in self._layouts)

    def _submit_round_trip(self, slot, *, blocking=False):
        if not blocking or slot != 0:
            raise ValueError("MPI round trip needs one blocking eager slot")
        forward, reverse = self._round_trip_legs
        forward(self, 0, blocking=True)
        return reverse(self, 1, blocking=True)

    def endpoint_bundles(self):
        return external_endpoint_bundles(self.buffers, pipeline_output=self._pipeline_output)

    def reset(self, generation):
        if any(layout is not None and layout.active for layout in self._layouts):
            raise RuntimeError("MPI layout slots must complete before reset")
        if self.compute is not None:
            self.compute.reset()
        for slot, buf in enumerate(self.buffers):
            buf.reset(generation * len(self.buffers) + slot, producer_delta=int(self.case.pipeline == "pointwise"))

    def validate(self, generation):
        verified_outputs = None
        for slot, buf in enumerate(self.buffers):
            iteration = generation * len(self.buffers) + slot
            if self.case.pipeline == "round_trip":
                verified_outputs = buf.validate_round_trip(iteration, self._pipeline_output.parts)
            elif self.case.pipeline == "pointwise":
                buf.validate(iteration, consumed=self._pipeline_output.parts, producer_delta=1, result_delta=1)
            else:
                buf.validate(iteration)
        if self.compute is not None:
            self.compute.validate()
        return verified_outputs

    def close(self):
        pass

    def submit(self, slot, *, blocking=False):
        observation = self.adapter.observation
        if observation is None:
            tasks = MpiTasks(self._mpi, self._calls[slot](_direct_post))
        else:
            posted = []

            def post(operation, *args, **options):
                before = perf_counter_ns()
                request = operation(*args, **options)
                now = perf_counter_ns()
                observation.post_ns += now - before
                posted.append(now)
                return request

            tasks = MpiTasks(self._mpi, self._calls[slot](post), observation, posted)
        if blocking:
            tasks.wait()
        return tasks

    def _submit_materialized(self, slot, *, blocking=False):
        layout = self._layouts[slot]
        layout.begin(self.adapter.observation)
        tasks = _MaterializedMpiTasks(MpiCase.submit(self, slot), layout)
        if blocking:
            tasks.wait()
        return tasks

    def _raw(self, tensor):
        flat = tensor.view(-1)
        # Empty and singleton tensors are contiguous even when their stride
        # is not one. Byte reinterpretation still requires unit stride.
        if flat.numel() <= 1 and flat.stride(0) != 1:
            flat = flat.as_strided(flat.shape, (1,))
        return flat.view(self.adapter.torch.uint8).numpy()

    def _prepare_p2p(self, buf, slot):
        mpi, comm = self._mpi, self._comm
        case = self.case
        first_tag = slot * len(case.transfers)
        if first_tag + len(case.transfers) - 1 > comm.Get_attr(mpi.TAG_UB):
            raise ValueError("point-to-point tags exceed MPI_TAG_UB")
        sends = [
            (self._raw(part), target, first_tag + spec.edge_index)
            for part, spec in zip(buf.source.parts, buf.input_specs, strict=True)
            for source, target in spec.contributors
        ]
        receives = [
            (self._raw(part), source, first_tag + spec.edge_index)
            for part, spec in zip(buf.target.parts, buf.output_specs, strict=True)
            for source, target in spec.contributors
        ]

        def invoke(post):
            incoming = [post(comm.Irecv, [tensor, mpi.BYTE], source=source, tag=tag)
                        for tensor, source, tag in receives]
            outgoing = [post(comm.Isend, [tensor, mpi.BYTE], dest=target, tag=tag)
                        for tensor, target, tag in sends]
            return incoming + outgoing

        return invoke

    def _prepare_all_to_all(self, raw_source, raw_target, input_specs, output_specs):
        mpi, comm, case = self._mpi, self._comm, self.case
        if case.operation == "all_to_all":
            return lambda post: (post(comm.Ialltoall, [raw_source, case.shard_bytes, mpi.BYTE],
                                      [raw_target, case.shard_bytes, mpi.BYTE]),)

        def vector(tensor, specs):
            sizes = [prod(spec.shape) * case.bytes_per_element for spec in specs]
            return [tensor, sizes, list(accumulate(sizes, initial=0))[:-1], mpi.BYTE]

        send, recv = vector(raw_source, input_specs), vector(raw_target, output_specs)
        return lambda post: (post(comm.Ialltoallv, send, recv),)

    def _prepare(self, buf, slot, logical_source, layout):
        mpi, comm = self._mpi, self._comm
        case = self.case
        op = case.operation
        root, item_size = case.root, case.bytes_per_element
        source, target = ((logical_source.joined, buf.target.joined) if layout is None else
                          (layout.source.joined, layout.target.joined))
        if op == "barrier":
            return lambda post: (post(comm.Ibarrier),)
        if op == "p2p":
            return self._prepare_p2p(buf, slot)
        if op in {"reduce", "all_reduce", "reduce_scatter"}:
            mpi_type = dict(u8=mpi.UINT8_T, i32=mpi.INT32_T, i64=mpi.INT64_T, fp32=mpi.FLOAT)[case.dtype]
            send = mpi.IN_PLACE if target is source else [source.view(-1).numpy(), mpi_type]
            recv = [target.view(-1).numpy(), mpi_type] if target is not None else None
            if op == "reduce":
                return lambda post: (post(comm.Ireduce, send, recv, op=mpi.SUM, root=root),)
            if op == "all_reduce":
                return lambda post: (post(comm.Iallreduce, send, recv, op=mpi.SUM),)
            return lambda post: (post(comm.Ireduce_scatter_block, send, recv, op=mpi.SUM),)
        raw_source, raw_target = (self._raw(value) if value is not None else None
                                  for value in (source, target))
        if op in {"all_to_all", "all_to_allv"}:
            return self._prepare_all_to_all(raw_source, raw_target, buf.input_specs, buf.output_specs)
        send = [raw_source, mpi.BYTE] if raw_source is not None else None
        recv = [raw_target, mpi.BYTE] if raw_target is not None else None
        if op == "broadcast":
            def invoke(post):
                if self.rank == root and source is not target:
                    observation = self.adapter.observation
                    start = perf_counter_ns() if observation else None
                    target.copy_(source)
                    if observation:
                        observation.add("cpu", start, perf_counter_ns())
                return (post(comm.Ibcast, recv, root=root),)
            return invoke
        if op == "all_gather":
            return lambda post: (post(comm.Iallgather, send, [raw_target, case.shard_bytes, mpi.BYTE]),)
        if op == "all_gatherv":
            counts = [count * item_size for count in case.counts]
            recv = [raw_target, counts, list(accumulate(counts, initial=0))[:-1], mpi.BYTE]
            return lambda post: (post(comm.Iallgatherv, send, recv),)
        if op == "gather":
            recv = [raw_target, case.shard_bytes, mpi.BYTE] if self.rank == root else None
            return lambda post: (post(comm.Igather, send, recv, root=root),)
        if op == "scatter":
            send = [raw_source, case.shard_bytes, mpi.BYTE] if self.rank == root else None
            return lambda post: (post(comm.Iscatter, send, recv, root=root),)
        raise RuntimeError(f"missing MPI adapter for {op}")
