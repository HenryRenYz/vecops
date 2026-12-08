# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""VecOps eager/captured graph and Torch Gloo reference adapters."""

from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from functools import partial
import os
from pathlib import Path
from time import perf_counter_ns

from ..openmp import initialize_torch
from ._runtime import loaded_runtime_images, mpi_transport_environment
from .buffers import Buffers, IndependentCompute, external_endpoint_bundles


def _local_point_to_point(case):
    return case.operation == "p2p" and all(
        case.ranks[source].node == case.ranks[target].node for source, target, _ in case.transfers)


class TorchAdapter:
    def __init__(self, name, config):
        self.name, self.config = name, config

    def __enter__(self):
        torch, self.openmp_places = initialize_torch(self.config)
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.resources = ExitStack()
        self.mpi_session = None
        self._explicit_pools = None
        try:
            if self.name == "vecops":
                from vecops import distributed, memory

                self.vecops = distributed
                self.memory_runtime = memory.default_runtime()
                self.resources.enter_context(memory.use_runtime(self.memory_runtime))
                placement = (memory.require(self.config.payload_memory, locality='local')
                             if self.config.payload_memory else None)
                options = self.vecops.Options(threads=self.config.compute_cores,
                    timeout_ms=self.config.timeout * 1000, payload_placement=placement)
            if self.name == "vecops" and self.config.launcher == "mpi":
                self.mpi_session = self.vecops.initialize_mpi(options=options)
                self.resources.callback(self.mpi_session.finalize)
            else:
                if self.name == "vecops":
                    self.vecops.register_backend()
                rank = int(os.environ.get("RANK", "0"))
                size = int(os.environ.get("WORLD_SIZE", "1"))
                kwargs = dict(rank=rank, world_size=size,
                              timeout=timedelta(seconds=self.config.timeout))
                if size == 1:
                    kwargs["store"] = dist.HashStore()
                else:
                    kwargs["init_method"] = "env://"
                if self.name == "vecops":
                    kwargs["pg_options"] = options
                dist.init_process_group(self.name, **kwargs)
            self.resources.callback(dist.destroy_process_group)
            self.rank, self.size = dist.get_rank(), dist.get_world_size()
            return self
        except BaseException:
            self.resources.close()
            raise

    def __exit__(self, *exception):
        if exception[0] is not None and self.mpi_session is not None and self.size > 1:
            # The rank failure has already been saved by the runner. Peers
            # may still be blocked in transport or a measurement barrier.
            self.mpi_session.abort()
        return self.resources.__exit__(*exception)

    def barrier(self):
        self.dist.barrier()

    def observe_round(self, level, *, synchronous_intervals=()):
        if self.name != "vecops":
            return nullcontext()
        from ..observations import observed_round

        return observed_round(level, statistics=self.vecops.statistics,
                              native=self.vecops.load_communication(), synchronous_intervals=synchronous_intervals)

    def describe(self):
        result = dict(adapter=self.name, torch=self.torch.__version__, launcher=self.config.launcher,
                      openmp_places=self.openmp_places)
        if self.name == "vecops":
            from vecops import __file__ as origin

            statistics = self.vecops.statistics()
            result.update(vecops_module=str(Path(origin).resolve()),
                          runtime_images=self.runtime_images(),
                          payload_pool=statistics.get("payload_pool"),
                          payload_page_bytes=statistics.get("payload_page_bytes"),
                          environment={name: os.environ.get(name) for name in (
                              "VECOPS_THREAD_POOL", "VECOPS_COMM_CONFIG",
                              "VECOPS_MEMORY_HARDWARE", "VECOPS_MEMORY_POLICY", "VECOPS_MEMORY_CALIBRATION",
                          )} | mpi_transport_environment())
        return result

    def runtime_images(self):
        return loaded_runtime_images("_vecops_comm", "libvecops", "libmpi", "executor.so")

    def unsupported(self, case):
        op = case.operation
        graph = case.mode.startswith("graph")
        if case.ownership == "read_only_shared":
            if self.name != "vecops" or len({rank.node for rank in case.ranks}) != 1:
                return "read-only PageExchange requires one host and the VecOps adapter"
            if (op not in {"all_gather", "all_to_all"} or case.queue_depth != 1
                    or case.mode not in {"eager_sync", "graph"} or case.pipeline or case.axis):
                return "read-only PageExchange exposes one uniform exchange with an explicit consumer"
            if not case.elements:
                return "read-only PageExchange requires a nonempty block"
        for requested in {case.input_pool, case.output_pool} - {"default"}:
            if self.name != "vecops" or requested not in self.explicit_pools():
                return f"no qualified rank-local {requested} pool in the runtime allocation grant"
        if case.mode == "eager_progress" and not (self.name == "vecops" and _local_point_to_point(case)):
            return "this adapter exposes caller-side Work progress only for host-local VecOps P2P"
        if graph and self.name != "vecops":
            return "this adapter has no graph replay"
        if graph and case.queue_depth != 1 and op != "p2p":
            return "this graph adapter exposes one compiled replay at a time"
        if graph and op in {"reduce", "reduce_scatter"}:
            return f"native graph transport does not expose {op} through this adapter"
        if (case.mode == "graph_pipeline" or case.pipeline) and (
            op not in {"all_gather", "all_to_all", "all_to_allv"} or
            "list" in (case.input_layout, case.output_layout)
        ):
            return "producer/consumer execution requires joined AllGather or AllToAll buffers"
        if self.name == "vecops" and op in {"reduce", "reduce_scatter"}:
            return f"VecOps c10d does not provide {op}"
        if self.name == "gloo" and op in {"all_gatherv", "directed_gather"}:
            return f"Gloo c10d adapter does not implement {op}"
        if self.name == "gloo" and case.dtype == "bf16" and op in {"reduce", "reduce_scatter"}:
            return "Gloo CPU reference does not promise a BF16 reduction"
        if self.name == "gloo" and "strided" in (case.input_contiguity, case.output_contiguity):
            return "this adapter requires contiguous Gloo tensor views"
        if self.name == "gloo" and op == "all_gather" and case.axis and case.output_layout != "list":
            return "Gloo needs individually contiguous AllGather output views"
        if self.name == "gloo" and op in {"all_to_all", "all_to_allv", "reduce_scatter"} and (
            "list" in (case.input_layout, case.output_layout)
        ):
            return "Gloo uses only the packed tensor operation for this collective"
        if op == "p2p":
            if graph and any(count == 0 for _, _, count in case.transfers):
                return "VecOps graph point-to-point requires positive payload dimensions"
            if case.prepared_p2p and self.name != "vecops":
                return "prepared VecOps endpoints are unavailable through Gloo"
        return None

    def explicit_pools(self):
        if self._explicit_pools is not None:
            return self._explicit_pools
        self._explicit_pools = {}
        profile = os.environ.get("VECOPS_MEMORY_HARDWARE")
        if not profile:
            return self._explicit_pools
        import tomllib

        with Path(profile).open("rb") as stream:
            roles = tomllib.load(stream).get("pools", {})
        view = self.memory_runtime.view()
        agents, allocatable = set(view.executable_agents), set(view.allocatable_pools)
        descriptors = self.memory_runtime.describe_bindings()
        cpus = [row.object for row in descriptors if row.backend == "linux_cpu" and row.object in agents]
        if len(cpus) != 1:
            return self._explicit_pools
        bindings = {row.object: row.labels.get("os_numa") for row in descriptors
                    if row.backend == "linux_numa" and row.object in allocatable}
        local = {pool: node for pool, node in bindings.items() if pool.startswith(cpus[0] + "/")
                 and node is not None}
        for kind in ("ddr", "hbm"):
            candidates = [pool for pool in local
                          if roles.get(pool.rsplit("/", 1)[-1].split("[", 1)[0], {}).get("bind") == "local-" + kind]
            if len(candidates) == 1:
                pool, = candidates
                self._explicit_pools[kind] = dict(pool=pool, os_numa=int(local[pool]), fallback=False)
        return self._explicit_pools

    def allocator(self, requested):
        if requested == "default":
            return None, {"pool": "framework-default", "os_numa": None}
        evidence = self.explicit_pools()[requested]
        identity = evidence["pool"]
        arena = self.memory_runtime.pool_for(identity, allowed_pools=(identity,))
        options = dict(preferred_pool=identity, allow_domain_fallback=False, allowed_pools=(identity,))
        if arena.allocation_pools(**options) != (identity,):
            raise RuntimeError(f"allocation arena cannot pin exactly {identity}")
        return partial(arena.empty, **options), evidence

    def prepare(self, case):
        return TorchCase(self, case)


class Tasks:
    def __init__(self, requests):
        self.requests = tuple(request for request in requests if request is not None)

    def wait(self):
        for request in self.requests:
            request.wait()

    def completed(self):
        if not self.requests or any(not hasattr(request, "is_completed") for request in self.requests):
            return None
        # Visit every request even when the first probe is incomplete.
        return all([request.is_completed() for request in self.requests])

    def progress(self):
        return not self.requests or self.completed()


def _byte_row(tensor, byte_dtype):
    return tensor.view(-1).view(byte_dtype).view(1, -1)


class _VecPayloadCopy:
    def __init__(self, source, target, byte_dtype):
        from vecops._byte_transfer import prepare_affine_byte_copy, prepare_byte_rows

        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError("benchmark payload copy requires matching shapes and dtypes")
        self.byte_dtype = byte_dtype if source.is_contiguous() and target.is_contiguous() else None
        if self.byte_dtype is not None:
            self.operation = prepare_byte_rows(bytes_per_lane=64 << 10, payload_bytes=source.nbytes)
        else:
            self.operation = prepare_affine_byte_copy(source, target)
        self.operands = self._views(source, target)

    def _views(self, source, target):
        if self.byte_dtype is None:
            return source, target
        return _byte_row(source, self.byte_dtype), _byte_row(target, self.byte_dtype)

    def run(self):
        self.operation(*self.operands)

    def capture(self, source, target):
        self.operation(*self._views(source, target))


class TorchCase:
    def __init__(self, adapter, case):
        self.adapter, self.case = adapter, case
        self.rank = adapter.rank
        self.dist, self.torch = adapter.dist, adapter.torch
        input_allocate, input_placement = adapter.allocator(case.input_pool)
        output_allocate, output_placement = adapter.allocator(case.output_pool)
        self.buffers = [Buffers(case, self.rank, input_allocate=input_allocate, output_allocate=output_allocate)
                        for _ in range(case.queue_depth)]
        self.compute = IndependentCompute(case.compute, self.torch) if case.compute is not None else None
        self.graph = None
        self._exchange = None
        self.pipeline = case.pipeline or ("pointwise" if case.mode == "graph_pipeline" else None)
        self.generation = None
        self._graph_point_to_point = None
        op = case.operation
        self._producer_storage = self._pipeline_output = None
        self._pipeline_pack = self._pipeline_export = None
        self._pointwise_intervals = None
        if self.pipeline == "pointwise" and case.mode == "eager_sync" and adapter.name == "vecops":
            self.observe_round = self._observe_pointwise_round
        self._eager_inputs = ()
        if self.pipeline:
            self._prepare_pipeline(input_allocate, output_allocate)
        if op == "p2p" and self.adapter.name == "vecops":
            self._prepare_point_to_point()
        if case.ownership == "read_only_shared":
            self.description = self._prepare_shared_exchange()
        elif op == "p2p" and case.mode.startswith("graph"):
            self.description = self._prepare_p2p_graph()
        elif case.mode.startswith("graph"):
            self.description = self._prepare_graph()
        else:
            if (adapter.name == "vecops" and case.ownership != "inplace" and
                    (op == "all_reduce" or (op == "broadcast" and self.rank == case.root))):
                self._eager_inputs = tuple(_VecPayloadCopy(buf.source.parts[0], buf.target.parts[0], self.torch.uint8)
                                           for buf in self.buffers)
            self.description = dict(
                replay="eager_c10d",
                provider_submit_observation=(
                    "work_handle_only_cooperative_progress" if adapter.name == "vecops" else "c10d_async_work"
                ),
                includes_contract_materialization=(
                    case.ownership != "inplace" and op in {"broadcast", "all_reduce", "reduce"}
                ),
            )
            if op == "p2p" and adapter.name == "vecops":
                self.description["provider_submit_observation"] = (
                    "source_snapshot_on_submit_caller_receive_progress" if _local_point_to_point(case)
                    else "source_snapshot_and_transport_admission_on_submit")
                self.description["prepared_endpoints"] = case.prepared_p2p
        self.description["external_input_placement"] = input_placement
        self.description["external_output_placement"] = output_placement
        self.description["tensor_contract"] = self.buffers[0].describe()
        self.description["workload_pipeline"] = self.pipeline

    def _prepare_pipeline(self, input_allocate, output_allocate):
        buf, = self.buffers
        if self.pipeline == "round_trip":
            self._pipeline_output = buf.auxiliary("input", input_allocate)
            return
        self._pipeline_output = buf.auxiliary("output", output_allocate)
        # An allocating pointwise producer in a Graph permits direct
        # lowering into shared storage. The explicit view is needed when the
        # producer is required to preserve a padded or offset wire layout.
        if (self.pipeline == "pack" or not self.case.mode.startswith("graph") or
                self.case.input_contiguity == "strided" or self.case.input_view != "default"):
            self._producer_storage = buf.auxiliary("input", input_allocate, packed=self.pipeline == "pack")
        if self.pipeline == "pack" and self.adapter.name == "vecops":
            self._pipeline_pack = _VecPayloadCopy(buf.source.joined, self._producer_storage.joined, self.torch.uint8)
            self._pipeline_export = _VecPayloadCopy(buf.target.joined, self._pipeline_output.joined, self.torch.uint8)

    def reset(self, generation):
        self.generation = generation
        if self.compute is not None:
            self.compute.reset()
        for slot, buffers in enumerate(self.buffers):
            buffers.reset(generation * len(self.buffers) + slot, producer_delta=int(self.pipeline == "pointwise"))

    def validate(self, generation):
        verified_outputs = None
        for slot, buffers in enumerate(self.buffers):
            current = generation * len(self.buffers) + slot
            if self.pipeline == "round_trip":
                verified_outputs = buffers.validate_round_trip(current, self._pipeline_output.parts)
            else:
                delta = int(self.pipeline == "pointwise")
                consumed = self._pipeline_output.parts if self.pipeline else None
                buffers.validate(current, consumed=consumed, producer_delta=delta, result_delta=delta)
        if self.compute is not None:
            self.compute.validate()
        return verified_outputs

    def endpoint_bundles(self):
        return external_endpoint_bundles(self.buffers, pipeline_output=self._pipeline_output)

    @contextmanager
    def _observe_pointwise_round(self, level):
        intervals = []
        with self.adapter.observe_round(level, synchronous_intervals=intervals) as observation:
            self._pointwise_intervals = intervals
            try:
                yield observation
            finally:
                self._pointwise_intervals = None

    def close(self):
        if self.graph is not None:
            self.graph.close()
            self.graph = None
        if self._exchange is not None:
            self._shared_copies = ()
            self._exchange.close()
            self._exchange = None
        self._graph_point_to_point = None

    def prearm(self):
        if (self.adapter.name == "vecops" and
                os.environ.get("VECOPS_THREAD_POOL") == "native" and not self.case.compute):
            from vecops import native_thread_pool_region

            return native_thread_pool_region(self.adapter.config.compute_cores)
        return nullcontext()

    def _prepare_shared_exchange(self):
        from vecops._byte_transfer import prepare_affine_byte_copy, prepare_byte_rows
        from vecops.graph import GraphCapture

        buf, = self.buffers
        exchange = self.adapter.vecops.PageExchange(
            self.case.shape, buf.source.parts[0].dtype, operation=self.case.operation)
        self._exchange = exchange

        copy_rows = None
        kernels = set()

        def bind(private_parts, shared_parts, *, produce):
            nonlocal copy_rows
            arguments, commands = [], []
            for private, shared in zip(private_parts, shared_parts, strict=True):
                if private.is_contiguous() and shared.is_contiguous():
                    if copy_rows is None:
                        copy_rows = prepare_byte_rows(bytes_per_lane=64 << 10, payload_bytes=private.nbytes)
                    private, shared = _byte_row(private, self.torch.uint8), _byte_row(shared, self.torch.uint8)
                    copy = copy_rows
                    kernels.add("vecops_byte_rows")
                else:
                    source, target = (private, shared) if produce else (shared, private)
                    copy = prepare_affine_byte_copy(source, target)
                    kernels.add("vecops_affine_bytes")
                arguments.append(private)
                commands.append((shared, copy))
            return tuple(arguments), tuple(commands)

        try:
            producer, consumer = exchange.producer(), exchange.consumer()
            producer_parts = (producer,) if self.case.operation == "all_gather" else producer.unbind(0)
            sources, publish = bind(buf.source.parts, producer_parts, produce=True)
            targets, materialize = bind(buf.target.parts, consumer.unbind(0), produce=False)
            self.arguments = (*sources, *targets)
            self._shared_copies = publish, materialize
            receipt = dict(replay="page_exchange_with_consumer", output_alias_lifetime="until_consumer_returns",
                           shared_producer_strides=list(producer.stride()),
                           shared_consumer_strides=list(consumer.stride()), operand_kernels=sorted(kernels))
            if self.case.mode == "graph":
                self.reset(0)
                capture = GraphCapture("commbench/" + self.case.id)
                begin = perf_counter_ns()
                capture.capture_torch(self._run_shared_exchange, *self.arguments)
                self.graph = capture.compile_torch(native_operators=self.adapter.vecops.native_operators(),
                                                   native_pointwise=True, borrow_outputs=True)
                receipt["compile_and_capture_ns"] = perf_counter_ns() - begin
                receipt["graph_actions"] = self.graph.native_graph_actions()
                receipt["captured_operators"] = [event.attributes.get("schema") or event.name
                                                 for event in capture.events if event.kind == "operator"]
            return receipt
        except BaseException:
            self._abort_shared_exchange()
            raise

    def _run_shared_exchange(self, *arguments):
        exchange = self._exchange
        producer, consumer = self._shared_copies
        source_parts, target_parts = arguments[:len(producer)], arguments[len(producer):]
        exchange.begin()
        for (slot, copy), source in zip(producer, source_parts, strict=True):
            copy(source, slot)
        exchange.publish()
        for target, (slot, copy) in zip(target_parts, consumer, strict=True):
            copy(slot, target)
        exchange.retire()
        return target_parts

    def _prepare_graph(self):
        from vecops.graph import GraphCapture

        buf, = self.buffers
        # Protect the graph's initial real capture from reading uninitialized
        # tensors. Its first call is separate from the first timed replay.
        self.reset(0)
        vd = self.adapter.vecops
        source_joined, target_joined = buf.source.joined is not None, buf.target.joined is not None
        source_parts = (buf.source.joined,) if source_joined else buf.source.parts
        target_parts = (buf.target.joined,) if target_joined else buf.target.parts
        inputs, outputs = len(source_parts), len(target_parts)
        if self.compute is not None:
            extra = self.compute.arguments
        else:
            extra = (() if self._pipeline_output is None else (self._pipeline_output.joined,))
            if self._producer_storage is not None:
                extra += (self._producer_storage.joined,)
        self.arguments = (*source_parts, *target_parts, *extra)

        def body(*arguments):
            src = arguments[:inputs]
            dst = arguments[inputs:inputs + outputs]
            extra = arguments[inputs + outputs:]
            if self.pipeline in {"pointwise", "pack"}:
                wire = extra[1] if self._producer_storage is not None else None
                src = (self._produce(src[0], wire, transfer=self._pipeline_pack, capture=True),)
            kind, call_outputs, call_inputs, options = self._graph_call(
                src, dst, source_joined, target_joined)
            async_op = self.case.graph_submission == "async"
            request = vd.launch(kind, call_outputs, call_inputs, async_op=async_op, **options)
            if self.compute is not None:
                self.compute.run(*extra)
            if async_op:
                request.wait()
            if self.pipeline == "round_trip":
                output = extra[0]
                reverse = vd.launch("all_to_all_single", (output,), dst, async_op=async_op,
                                    input_splits=options["output_splits"],
                                    output_splits=options["input_splits"])
                if async_op:
                    reverse.wait()
                return output
            if self.pipeline:
                return self._produce(dst[0], extra[0], transfer=self._pipeline_export, capture=True)
            return dst

        capture = GraphCapture("commbench/" + self.case.id)
        begin = perf_counter_ns()
        try:
            capture.capture_torch(body, *self.arguments)
            captured = perf_counter_ns()
            operators = [event.attributes.get("schema") or event.name for event in capture.events
                         if event.kind == "operator"]
            collective_ops = [name for name in operators if name.startswith("vecops_comm::")]
            if not collective_ops:
                raise RuntimeError("captured graph has no VecOps communication effect")
            self.graph = capture.compile_torch(native_operators=vd.native_operators(),
                                               native_pointwise=bool(self.pipeline), borrow_outputs=True)
            compiled = perf_counter_ns()
            actions = self.graph.native_graph_actions()
            return dict(replay="compiled_graph", capture_kind="one_real_execution",
                        capture_ns=captured - begin, compile_ns=compiled - captured,
                        graph_actions=actions, captured_operators=operators,
                        graph_publication_split=any("start_publication" in name for name in collective_ops),
                        resident_island_sizes=self.graph.allocator_policy["resident_island_sizes"],
                        pipeline=self.pipeline, requested_graph_submission=self.case.graph_submission)
        except BaseException:
            self.close()
            raise

    def _graph_call(self, src, dst, source_joined, target_joined):
        case, buf = self.case, self.buffers[0]
        op = case.operation
        if op == "barrier":
            return "barrier", (), (), {}
        if op in {"all_gather", "gather"}:
            if op == "all_gather" and target_joined and case.axis == 0 and dst[0].is_contiguous() and src[0].is_contiguous():
                return "all_gather_into_tensor", dst, src, {}
            # A scalar split length returns only one view for a zero-length buffer.
            length = case.shape[case.axis]
            parts = dst[0].split(length or [0] * case.world_size, case.axis) if target_joined else dst
            options = {} if op == "all_gather" else {
                "gather_receivers": (case.root,), "output_splits": (src[0].numel(),) * case.world_size,
            }
            return "all_gather", parts, src, options
        if op == "directed_gather":
            kind = "all_gather" if case.output_layout == "list" else "all_gatherv"
            return kind, dst, src, {
                "gather_receivers": case.receivers, "output_splits": case.counts,
            }
        if op == "all_gatherv":
            if not target_joined or not dst[0].is_contiguous():
                parts = dst[0].split(case.counts, 0) if target_joined else dst
                return "all_gather", parts, src, {}
            return op, dst, src, {"output_splits": case.counts}
        if op in {"all_to_all", "all_to_allv"}:
            in_sizes = [part.shape[0] for part in buf.source.parts]
            out_sizes = [part.shape[0] for part in buf.target.parts]
            if source_joined and target_joined:
                return "all_to_all_single", dst, src, {
                    "input_splits": in_sizes, "output_splits": out_sizes,
                }
            source = src[0].split(in_sizes, 0) if source_joined else src
            target = dst[0].split(out_sizes, 0) if target_joined else dst
            return "all_to_all", target, source, {}
        if op == "all_reduce":
            return "sum", dst, src, {}
        if op == "broadcast":
            return op, dst, src if src else dst, {"root": case.root}
        if op == "scatter":
            source = src[0].split([part.shape[0] for part in buf.source.parts], 0) if source_joined else src
            return op, dst, source, {"root": case.root}
        raise RuntimeError(f"missing graph adapter for {op}")

    def replay(self):
        if self.case.operation == "p2p":
            posts, submits, finishes, waits = self._graph_point_to_point
            for command in posts:
                command()
            for command, tensor in submits:
                command(tensor)
            for command, tensor in finishes:
                command(tensor)
            for command in waits:
                command()
            return
        if self._exchange is None:
            self.graph.run_tensors(self.arguments)
        else:
            # A rank with a failed page exchange must wake peers instead of
            # entering collective close while they still wait in the lease.
            try:
                self.graph.run_tensors(self.arguments)
            except BaseException:
                self._abort_shared_exchange()
                raise

    def _abort_shared_exchange(self):
        exchange = self._exchange
        self._exchange = None
        self._shared_copies = ()
        exchange.abort()

    def _produce(self, source, target=None, *, transfer=None, capture=False):
        if transfer is not None:
            if capture:
                transfer.capture(source, target)
            else:
                transfer.run()
            return target
        if self.pipeline == "pack":
            return target.copy_(source)
        if target is None:
            return self.torch.add(source, 1)
        return self.torch.add(source, 1, out=target)

    def _produce_eager(self, source, target, *, transfer, phase):
        intervals = self._pointwise_intervals
        if intervals is None:
            self._produce(source, target, transfer=transfer)
        else:
            start = perf_counter_ns()
            self._produce(source, target, transfer=transfer)
            intervals.append(dict(kind="cpu", phase=phase, timing_basis="elapsed_call",
                                  start_ns=start, end_ns=perf_counter_ns()))

    def _materialize_input(self, slot, source, target):
        if self._eager_inputs:
            self._eager_inputs[slot].run()
        else:
            target.copy_(source)

    def _prepare_point_to_point(self):
        from .buffers import TORCH_DTYPES

        case = self.case
        dtype = getattr(self.torch, TORCH_DTYPES[case.dtype])
        graph = case.mode.startswith("graph")
        edges = [
            (source, target, slot * len(case.transfers) + index, count * case.bytes_per_element, dtype)
            for slot in range(case.queue_depth)
            for index, (source, target, count) in enumerate(case.transfers)
        ] if graph or case.prepared_p2p else []
        self.adapter.vecops.prepare_point_to_point_edges(edges, graph_payloads=graph)

    def _prepare_p2p_graph(self):
        from vecops._byte_transfer import prepare_affine_byte_copy

        posts, submits, finishes, waits = [], [], [], []
        vd = self.adapter.vecops

        def producer(source):
            copy = prepare_affine_byte_copy(source)

            def write_slot(slot, value):
                copy(value, slot)

            return write_slot

        begin = perf_counter_ns()
        for slot, buf in enumerate(self.buffers):
            offset = slot * len(self.case.transfers)
            for spec, tensor in zip(buf.output_specs, buf.target.parts, strict=True):
                (source, _), = spec.contributors
                tag = offset + spec.edge_index
                if tensor.is_contiguous():
                    post, finish = vd.compile_recv_into(source, tag, tensor)
                else:
                    post, finish = vd.compile_recv(source, tag, tuple(tensor.shape), tensor.dtype,
                                                   prepare_affine_byte_copy(tensor), (tensor,))
                posts.append(post)
                finishes.append((finish, tensor))
            for spec, tensor in zip(buf.input_specs, buf.source.parts, strict=True):
                (_, target), = spec.contributors
                submit, wait = vd.compile_send(target, offset + spec.edge_index, tuple(tensor.shape),
                                               tensor.dtype, producer(tensor), (tensor,))
                submits.append((submit, tensor))
                waits.append(wait)
        self._graph_point_to_point = posts, submits, finishes, waits
        return dict(replay="prepared_point_to_point_graph", compile_ns=perf_counter_ns() - begin,
                    incoming_edges=len(posts), outgoing_edges=len(submits))

    def _point_to_point(self, buf, slot):
        vd = self.adapter.vecops if self.adapter.name == "vecops" else None
        requests = []
        first_tag = slot * len(self.case.transfers)
        for shard, tensor in zip(buf.output_specs, buf.target.parts, strict=True):
            (source, _), = shard.contributors
            tag = first_tag + shard.edge_index
            if vd is None:
                requests.append(self.dist.irecv(tensor, src=source, tag=tag))
            else:
                requests.append(vd.recv(tensor, source, tag=tag, async_op=True))
        for shard, tensor in zip(buf.input_specs, buf.source.parts, strict=True):
            (_, target), = shard.contributors
            tag = first_tag + shard.edge_index
            if vd is None:
                requests.append(self.dist.isend(tensor, dst=target, tag=tag))
            else:
                requests.append(vd.send(tensor, target, tag=tag, async_op=True))
        return Tasks(requests)

    def submit(self, slot, *, blocking=False):
        dist, case = self.dist, self.case
        buf = self.buffers[slot]
        source, target = buf.source, buf.target
        op = case.operation
        options = {"async_op": not blocking}
        if self.pipeline and not blocking:
            raise ValueError("dependent eager communication requires a blocking scenario")
        if self._producer_storage is not None:
            self._produce_eager(source.joined, self._producer_storage.joined,
                                transfer=self._pipeline_pack, phase="pointwise_producer")
            source = self._producer_storage
        if self._exchange is not None:
            try:
                self._run_shared_exchange(*self.arguments)
            except BaseException:
                self._abort_shared_exchange()
                raise
            return Tasks(())
        if op == "p2p":
            tasks = self._point_to_point(buf, slot)
            if blocking:
                tasks.wait()
            return tasks
        if op == "barrier":
            result = dist.barrier(**options)
        elif op == "all_gather":
            if (self.adapter.name == "vecops" and target.joined is not None and case.axis == 0
                    and target.joined.is_contiguous() and source.parts[0].is_contiguous()):
                result = dist.all_gather_into_tensor(target.joined, source.parts[0], **options)
            else:
                result = dist.all_gather(list(target.parts), source.parts[0], **options)
        elif op == "all_gatherv":
            vd = self.adapter.vecops
            if target.joined is None or not target.joined.is_contiguous():
                result = dist.all_gather(list(target.parts), source.parts[0], **options)
            else:
                result = vd.all_gatherv_into_tensor(target.joined, source.parts[0], case.counts, **options)
        elif op == "directed_gather":
            recv = target.joined if target.joined is not None else list(target.parts)
            result = self.adapter.vecops.all_gatherv_to(recv, source.parts[0], case.counts, case.receivers, **options)
        elif op in {"all_to_all", "all_to_allv"}:
            if source.joined is not None and target.joined is not None:
                result = dist.all_to_all_single(
                    target.joined, source.joined,
                    output_split_sizes=[part.shape[0] for part in target.parts],
                    input_split_sizes=[part.shape[0] for part in source.parts], **options,
                )
            else:
                result = dist.all_to_all(list(target.parts), list(source.parts), **options)
        elif op == "broadcast":
            value, = target.parts
            if self.rank == case.root and case.ownership != "inplace":
                self._materialize_input(slot, source.parts[0], value)
            result = dist.broadcast(value, src=case.root, **options)
        elif op == "gather":
            result = dist.gather(source.parts[0], gather_list=list(target.parts) or None,
                                 dst=case.root, **options)
        elif op == "scatter":
            result = dist.scatter(target.parts[0], scatter_list=list(source.parts) or None,
                                  src=case.root, **options)
        elif op in {"all_reduce", "reduce"}:
            # c10d reductions expose a mutable input. Reduce may modify a
            # non-root input, so retain public immutable-source semantics there.
            if target.parts:
                value, = target.parts
                if case.ownership != "inplace":
                    self._materialize_input(slot, source.parts[0], value)
            else:
                value = source.parts[0].clone()
            result = dist.all_reduce(value, **options) if op == "all_reduce" else dist.reduce(
                value, dst=case.root, **options)
        elif op == "reduce_scatter":
            result = dist.reduce_scatter_tensor(target.joined, source.joined, **options)
        else:
            raise RuntimeError(f"missing eager adapter for {op}")
        if self.pipeline == "round_trip":
            dist.all_to_all_single(
                self._pipeline_output.joined, target.joined,
                input_split_sizes=[part.shape[0] for part in target.parts],
                output_split_sizes=[part.shape[0] for part in source.parts],
            )
        elif self.pipeline:
            self._produce_eager(target.joined, self._pipeline_output.joined,
                                transfer=self._pipeline_export, phase="pointwise_consumer")
        return Tasks(()) if blocking else Tasks((result,))
