# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Optional AF3 Triangle channel-front pack and AllToAll stage replay.

Run one process per rank with AF3 and VecOps on PYTHONPATH in a configured
VecOps MPI world. The stage uses generated operands at the production padded
shapes. It exercises the real AF3 packing kernel, then stops at the first
AllToAll result. It does not load model parameters or run the contraction.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
from time import perf_counter_ns


@dataclass(frozen=True)
class TriangleShape:
    bucket: int
    ranks: int
    channels: int = 128

    @property
    def rows(self):
        return self.bucket // self.ranks

    @property
    def block(self):
        return self.channels // self.ranks

    @property
    def operand(self):
        return (1, self.channels, self.rows, self.bucket)

    @property
    def wire(self):
        return (self.ranks, 1, 2, self.block, self.rows, self.bucket)


SHAPES = {"t1044": TriangleShape(2560, 16), "dmd": TriangleShape(4096, 8)}


class Pattern:
    """Deterministic BF16-exact values with a generation marker per row slice."""

    def __init__(self, torch, shape):
        self.torch = torch
        # Independent axis fingerprints distinguish row/column transposes,
        # channel ordering, and different segments of the padded residue axis.
        rows = torch.arange(shape.rows, dtype=torch.int16)
        columns = torch.arange(shape.bucket, dtype=torch.int16)
        row_code = (3 * rows + 13 * (rows // 113)).remainder(113)
        column_code = (5 * columns + 17 * (columns // 113)).remainder(113)
        self.plane = row_code[:, None] + column_code[None, :]
        self.channels = torch.arange(shape.channels, dtype=torch.int16)

    def blocks(self, source, branch, start, count):
        # Avoid a second full-size operand and bound scratch for the DMD case.
        for offset in range(0, count, 4):
            channels = self.channels[start + offset:start + min(offset + 4, count)]
            channel_code = 7 * channels + 19 * (channels // 113)
            values = (self.plane + channel_code[:, None, None] + 23 * source + 31 * branch)
            yield offset, (values.remainder_(113) - 56).to(self.torch.bfloat16)

    def markers(self, source, branch, start, count, generation):
        channels = self.channels[start:start + count]
        values = 122 + (5 * channels + 13 * source + 33 * branch + generation).remainder_(113)
        return values.to(self.torch.bfloat16)


def _initialize(torch, shape, pattern, rank):
    operands = tuple(torch.empty(shape.operand, dtype=torch.bfloat16) for _ in range(2))
    for branch, operand in enumerate(operands):
        for offset, values in pattern.blocks(rank, branch, 0, shape.channels):
            operand[0, offset:offset + values.shape[0]].copy_(values)
    return operands


def _set_markers(operands, pattern, rank, generation):
    for branch, operand in enumerate(operands):
        operand[0, :, 0, 0].copy_(pattern.markers(rank, branch, 0, operand.shape[1], generation))


def _check(received, shape, pattern, rank, generation, *, full):
    torch = pattern.torch
    if tuple(received.shape) != shape.wire or received.dtype != torch.bfloat16:
        raise ValueError(f"unexpected Triangle front output {tuple(received.shape)} {received.dtype}")
    start = rank * shape.block
    checked = 0
    for source in range(shape.ranks):
        for branch in range(2):
            part = received[source, 0, branch]
            markers = pattern.markers(source, branch, start, shape.block, generation)
            if not full:
                if not torch.equal(part[:, 0, 0], markers):
                    raise ValueError(f"Triangle front markers differ for source {source}, branch {branch}")
                checked += markers.numel()
                continue
            for offset, values in pattern.blocks(source, branch, start, shape.block):
                end = offset + values.shape[0]
                values[:, 0, 0].copy_(markers[offset:end])
                if not torch.equal(part[offset:end], values):
                    raise ValueError(
                        f"Triangle front data differ for source {source}, branch {branch}, "
                        f"channels {start + offset}:{start + end}"
                    )
                checked += values.numel()
    return checked


def _prepare_graph(torch, shape, operands, pack, resources):
    from alphafold3.torch import dist
    from vecops.graph import GraphCapture
    from vecops.graph._metadata import metadata_mode

    def body(left, right):
        send = torch.empty(shape.wire, dtype=left.dtype)
        received = torch.empty(shape.wire, dtype=left.dtype)
        pack(left, right, send)
        send_flat, recv_flat = send.view(-1), received.view(-1)
        # Standalone capture has no AF3 model preparation session. Use
        # its graph transport dispatch directly for this production op.
        dist._graph_launch("all_to_all_single", [recv_flat], [send_flat],
                           output=recv_flat, async_op=True).wait()
        return received

    capture = GraphCapture("commbench/af3-triangle-channel-front")
    before = perf_counter_ns()
    with metadata_mode() as mode:
        capture.capture_torch_metadata(body, *(mode.from_tensor(item) for item in operands))
    captured = perf_counter_ns()
    operations = [event.attributes.get("schema") or event.name for event in capture.events
                  if event.kind == "operator"]
    collectives = [operator for operator in operations if operator.startswith("vecops_comm::")]
    if not collectives:
        raise RuntimeError("captured Triangle front graph has no VecOps communication")
    plan = capture.prepare_torch(native_operators=dist.native_operators(),
                                 borrow_outputs=True)
    plan.bind_metadata(operands)
    replay = plan.compile()
    resources.callback(replay.close)
    compiled = perf_counter_ns()
    actions = replay.native_graph_actions()
    native_nodes = replay.allocator_policy.get("recorded_cpp_plan_nodes", 0)
    if not native_nodes:
        raise RuntimeError("captured Triangle front graph has no compiled native kernel")
    evidence = {
        "capture_ns": captured - before,
        "compile_ns": compiled - captured,
        "captured_collectives": collectives,
        "native_kernel_nodes": native_nodes,
        "native_graph_actions": actions,
    }
    return replay.run_tensors, evidence


def _measure(dist, shape, operands, pattern, rank, warmup, trials, step):
    output = {"warmup": [], "samples": [], "verified_elements": []}
    for generation in range(warmup + trials):
        _set_markers(operands, pattern, rank, generation)
        dist.barrier()
        start = perf_counter_ns()
        received, phases = step()
        elapsed = perf_counter_ns() - start
        sample = {"complete_ns": elapsed, **phases}
        key = "warmup" if generation < warmup else "samples"
        output[key].append(sample)
        # Check the complete result on the first and final invocation. Every
        # invocation checks generation markers produced by each contributing
        # rank, branch and channel. Checks and preparation stay outside time.
        checked = _check(received, shape, pattern, rank, generation,
                         full=generation in (0, warmup + trials - 1))
        output["verified_elements"].append(checked)
    return output


def run_stage(model, mode, warmup, trials, output, *, placement=None):
    """Run in an initialized AF3 VecOps process group and write a per-rank receipt."""
    import torch
    import vecops
    from alphafold3.torch import dist
    from alphafold3.torch.acceleration.vecops.kernels.dsl_bindings import (
        _run_triangle_channel_exchange,
    )

    shape = SHAPES[model]
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != shape.ranks:
        raise ValueError(f"{model} Triangle front needs {shape.ranks} ranks, got {world}")
    if torch.distributed.get_backend() != "vecops":
        raise ValueError("AF3 Triangle front stage requires the VecOps backend")
    if mode not in {"eager", "graph"} or warmup < 0 or trials < 1 or warmup + trials > 113:
        raise ValueError("choose eager or graph and 1–113 total trials, including warmup")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def pack(left, right, send):
        _run_triangle_channel_exchange(left, right, send, shape.bucket, shape.channels,
                                       shape.ranks, 0, block=shape.block)

    started = perf_counter_ns()
    with torch.inference_mode(), ExitStack() as resources:
        pattern = Pattern(torch, shape)
        operands = _initialize(torch, shape, pattern, rank)
        setup_ns = perf_counter_ns() - started
        if mode == "graph":
            replay, evidence = _prepare_graph(torch, shape, operands, pack, resources)

            def step():
                return replay(operands), {}
        else:
            send = torch.empty(shape.wire, dtype=torch.bfloat16)
            received = torch.empty_like(send)
            send_flat, recv_flat = send.view(-1), received.view(-1)
            evidence = {}

            def step():
                before = perf_counter_ns()
                pack(*operands, send)
                packed = perf_counter_ns()
                dist.all_to_all_single(recv_flat, send_flat)
                return received, {"pack_ns": packed - before,
                                  "collective_ns": perf_counter_ns() - packed}

        measured = _measure(dist, shape, operands, pattern, rank, warmup, trials, step)

    wire_bytes = 2 * shape.block * shape.rows * shape.bucket * 2
    receipt = {
        "schema": "commbench.af3_triangle/1",
        "model": model,
        "mode": mode,
        "stage": "af3-native-triangle-channel-pack+all_to_all_single",
        "rank": rank,
        "world_size": world,
        "host": socket.gethostname(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "backend": str(torch.distributed.get_backend()),
        "torch_version": torch.__version__,
        "vecops_origin": str(Path(vecops.__file__).resolve()),
        "af3_origin": str(Path(dist.__file__).resolve()),
        "placement": placement,
        "input_shape_per_branch": shape.operand,
        "rank_major_wire_shape": shape.wire,
        "wire_bytes_per_peer": wire_bytes,
        "operand_setup_ns": setup_ns,
        **evidence,
        **measured,
    }
    path = output / f"rank-{rank}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(path)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SHAPES, required=True)
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    import torch
    from alphafold3.torch import dist
    from vecops import memory

    torch.set_num_threads(int(os.environ.get("VECOPS_NUM_THREADS", len(os.sched_getaffinity(0)))))
    with memory.use_runtime(memory.default_runtime()):
        dist.init(backend="vecops", mpi_launch=True)
        try:
            run_stage(args.model, args.mode, args.warmup, args.trials, args.output)
        except BaseException:
            dist.shutdown(abort=True)
            raise
        else:
            dist.shutdown()


if __name__ == "__main__":
    main()
