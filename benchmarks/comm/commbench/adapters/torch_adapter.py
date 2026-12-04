# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""VecOps eager/captured graph and Torch Gloo reference adapters."""

from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from hashlib import file_digest
import os
from pathlib import Path
from time import perf_counter_ns

from .buffers import Buffers, IndependentCompute


def _local_point_to_point(case):
    return case.operation == "p2p" and all(
        case.ranks[source].node == case.ranks[target].node for source, target, _ in case.transfers)


def _loaded_images():
    """Identify the implementation mapped by the process, including overrides."""
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) != 6 or not columns[-1].startswith("/"):
            continue
        path = Path(columns[-1])
        names = ("_vecops_comm", "libvecops", "libmpi", "executor.so")
        if any(name in path.name for name in names):
            paths.add(path)
    images = []
    for path in sorted(paths):
        try:
            with path.open("rb") as stream:
                images.append(dict(path=str(path), sha256=file_digest(stream, "sha256").hexdigest()))
        except OSError:
            images.append(dict(path=str(path), sha256=None))
    return images


class TorchAdapter:
    def __init__(self, name, config):
        self.name, self.config = name, config

    def __enter__(self):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.resources = ExitStack()
        self.mpi_session = None
        self._explicit_pools = None
        try:
            torch.set_num_threads(self.config.torch_threads)
            if self.name == "vecops":
                from vecops import distributed, memory

                self.vecops = distributed
                self.memory_runtime = memory.default_runtime()
                self.resources.enter_context(memory.use_runtime(self.memory_runtime))
            if self.name == "vecops" and self.config.launcher == "mpi":
                self.mpi_session = self.vecops.initialize_mpi()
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
                    kwargs["pg_options"] = self.vecops.Options(
                        threads=self.config.compute_cores, timeout_ms=self.config.timeout * 1000)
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

    def describe(self):
        result = dict(adapter=self.name, torch=self.torch.__version__, launcher=self.config.launcher)
        if self.name == "vecops":
            from vecops import __file__ as origin

            statistics = self.vecops.statistics()
            result.update(vecops_module=str(Path(origin).resolve()),
                          runtime_images=_loaded_images(),
                          payload_pool=statistics.get("payload_pool"),
                          payload_page_bytes=statistics.get("payload_page_bytes"),
                          environment={name: os.environ.get(name) for name in (
                              "VECOPS_THREAD_POOL", "VECOPS_COMM_CONFIG", "VECOPS_COMM_POOL",
                              "VECOPS_MEMORY_HARDWARE",
                              "VECOPS_MEMORY_POLICY", "VECOPS_MEMORY_CALIBRATION", "UCX_TLS",
                              "UCX_NET_DEVICES", "UCX_MAX_RNDV_RAILS",
                          )})
        return result

    def unsupported(self, case):
        op = case.operation
        graph = case.mode.startswith("graph")
        if case.ownership == "read_only_shared":
            return "this adapter materializes private outputs"
        for requested in {case.input_pool, case.output_pool} - {"default"}:
            if self.name != "vecops" or requested not in self.explicit_pools():
                return f"no qualified rank-local {requested} pool in the runtime allocation grant"
        if case.mode == "eager_progress" and not (self.name == "vecops" and _local_point_to_point(case)):
            return "this adapter exposes caller-side Work progress only for host-local VecOps P2P"
        if graph and self.name != "vecops":
            return "this adapter has no graph replay"
        if graph and case.queue_depth != 1:
            return "this graph adapter exposes one compiled replay at a time"
        if graph and op in {"directed_gather", "gather", "p2p", "reduce", "reduce_scatter"}:
            return f"native graph transport does not expose {op} through this adapter"
        if case.mode == "graph_pipeline" and (
            op not in {"all_gather", "all_to_all"} or
            (case.input_layout, case.output_layout) != ("contiguous", "contiguous")
        ):
            return "graph producer/consumer adapter requires joined AllGather or AllToAll buffers"
        if self.name == "vecops" and op in {"gather", "reduce", "reduce_scatter"}:
            return f"VecOps c10d does not provide {op}"
        if self.name == "gloo" and op in {"all_gatherv", "directed_gather"}:
            return f"Gloo c10d adapter does not implement {op}"
        if self.name == "gloo" and case.dtype == "bf16" and op in {"reduce", "reduce_scatter"}:
            return "Gloo CPU reference does not promise a BF16 reduction"
        if self.name == "gloo" and (
            case.input_layout not in {"contiguous", "list", "ragged", "offset"} or
            case.output_layout not in {"contiguous", "list", "ragged", "offset"}
        ):
            return "this adapter requires contiguous Gloo tensor views"
        if self.name == "gloo" and op == "all_gather" and case.axis and case.output_layout != "list":
            return "Gloo needs individually contiguous AllGather output views"
        if self.name == "gloo" and op in {"all_to_all", "all_to_allv", "reduce_scatter"} and (
            case.input_layout not in {"contiguous", "ragged"} or
            case.output_layout not in {"contiguous", "ragged"}
        ):
            return "Gloo uses only the packed tensor operation for this collective"
        if op in {"all_gatherv", "directed_gather"} and case.output_layout not in {"ragged", "contiguous"}:
            return "variable gather requires a joined destination"
        if op == "p2p":
            if (case.input_layout, case.output_layout) != ("contiguous", "contiguous"):
                return "Torch point-to-point requires individually contiguous tensor views"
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
        self.pipeline = case.mode == "graph_pipeline"
        self.generation = None
        self.results = ()
        op = case.operation
        if case.mode.startswith("graph"):
            self.description = self._prepare_graph()
        else:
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
        self.description["external_input_placement"] = input_placement
        self.description["external_output_placement"] = output_placement

    def reset(self, generation):
        self.generation = generation
        if self.compute is not None:
            self.compute.reset()
        for slot, buffers in enumerate(self.buffers):
            buffers.reset(generation * len(self.buffers) + slot, producer_delta=int(self.pipeline))

    def validate(self, generation):
        for slot, buffers in enumerate(self.buffers):
            current = generation * len(self.buffers) + slot
            buffers.validate(current, producer_delta=int(self.pipeline))
            if self.pipeline:
                buffers.validate(current, produced=self.results, result_delta=1, verify_inputs=False)
        if self.compute is not None:
            self.compute.validate()

    def close(self):
        if self.graph is not None:
            self.graph.close()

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
        consume = ()
        if self.pipeline:
            consume = tuple(self.torch.empty_like(value) for value in target_parts)
        extra = self.compute.arguments if self.compute is not None else consume
        self.arguments = (*source_parts, *target_parts, *extra)
        self._consumed = consume

        def body(*arguments):
            src = arguments[:inputs]
            dst = arguments[inputs:inputs + outputs]
            extra = arguments[inputs + outputs:]
            if self.pipeline:
                src = (self.torch.add(src[0], 1),)
            kind, call_outputs, call_inputs, options = self._graph_call(
                src, dst, source_joined, target_joined)
            request = vd.launch(kind, call_outputs, call_inputs, async_op=True, **options)
            if self.compute is not None:
                self.compute.run(*extra)
            request.wait()
            if self.pipeline:
                self.torch.add(dst[0], 1, out=extra[0])
                return extra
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
                                               native_pointwise=self.pipeline, borrow_outputs=True)
            compiled = perf_counter_ns()
            actions = self.graph.native_graph_actions()
            return dict(replay="compiled_graph", capture_kind="one_real_execution",
                        capture_ns=captured - begin, compile_ns=compiled - captured,
                        graph_actions=actions, captured_operators=operators,
                        graph_publication_split=any("start_publication" in name for name in collective_ops),
                        resident_island_sizes=self.graph.allocator_policy["resident_island_sizes"],
                        pipeline=self.pipeline)
        except BaseException:
            self.close()
            raise

    def _graph_call(self, src, dst, source_joined, target_joined):
        case, buf = self.case, self.buffers[0]
        op = case.operation
        if op == "barrier":
            return "barrier", (), (), {}
        if op == "all_gather":
            if target_joined and case.axis == 0 and src[0].is_contiguous():
                return "all_gather_into_tensor", dst, src, {}
            parts = dst[0].split(case.shape[case.axis], case.axis) if target_joined else dst
            # split(int) returns only one empty view for zero-length buffers.
            if target_joined and case.shape[case.axis] == 0:
                parts = dst[0].split([0] * case.world_size, case.axis)
            return op, parts, src, {}
        if op == "all_gatherv":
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
        self.graph.run_tensors(self.arguments)
        if self.pipeline:
            value, = self._consumed
            split = self.case.axis if self.case.operation == "all_gather" else 0
            parts = self.buffers[0].target.parts
            self.results = value.split([part.shape[split] for part in parts], split)

    def _point_to_point(self, buf, slot):
        vd = self.adapter.vecops if self.adapter.name == "vecops" else None
        requests = []
        positions = {(source, target): index for index, (source, target, _)
                     in enumerate(sorted(self.case.transfers))}
        in_ops = [(shard.contributors[0], part) for shard, part
                  in zip(buf.input_specs, buf.source.parts, strict=True)]
        out_ops = [(shard.contributors[0], part) for shard, part
                   in zip(buf.output_specs, buf.target.parts, strict=True)]
        for (source, target), tensor in out_ops:
            tag = slot * len(positions) + positions[source, target]
            if vd is None:
                requests.append(self.dist.irecv(tensor, src=source, tag=tag))
            else:
                requests.append(vd.recv(tensor, source, tag=tag, async_op=True))
        for (source, target), tensor in in_ops:
            tag = slot * len(positions) + positions[source, target]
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
        if op == "p2p":
            tasks = self._point_to_point(buf, slot)
            if blocking:
                tasks.wait()
            return tasks
        if op == "barrier":
            result = dist.barrier(**options)
        elif op == "all_gather":
            if (self.adapter.name == "vecops" and target.joined is not None and case.axis == 0
                    and source.parts[0].is_contiguous()):
                result = dist.all_gather_into_tensor(target.joined, source.parts[0], **options)
            else:
                result = dist.all_gather(list(target.parts), source.parts[0], **options)
        elif op in {"all_gatherv", "directed_gather"}:
            vd = self.adapter.vecops
            recv = target.joined if target.joined is not None else source.parts[0][:0]
            if op == "all_gatherv":
                result = vd.all_gatherv_into_tensor(recv, source.parts[0], case.counts, **options)
            else:
                result = vd.all_gatherv_to(recv, source.parts[0], case.counts, case.receivers, **options)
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
                value.copy_(source.parts[0])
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
                    value.copy_(source.parts[0])
            else:
                value = source.parts[0].clone()
            result = dist.all_reduce(value, **options) if op == "all_reduce" else dist.reduce(
                value, dst=case.root, **options)
        elif op == "reduce_scatter":
            result = dist.reduce_scatter_tensor(target.joined, source.joined, **options)
        else:
            raise RuntimeError(f"missing eager adapter for {op}")
        return Tasks(()) if blocking else Tasks((result,))
