# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Regression checks for realized layouts and dependent benchmark buffers."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .adapters import ROUND_TRIP_OUTPUTS, buffers as buffer_module
from .adapters.buffers import Buffers
from .adapters.mpi_adapter import MpiAdapter, MpiCase, MpiTasks
from .adapters.torch_adapter import TorchAdapter, TorchCase
from .cases import Case, RankPlacement


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Torch is required to check realized tensor views")
class BufferContracts(unittest.TestCase):
    ranks = (RankPlacement(0, 0, 0, 0, 0), RankPlacement(1, 0, 0, 0, 1))

    def test_strided_validation_blocks_are_bounded_in_logical_order(self):
        stepped = torch.arange(46)[1::2]
        padded = torch.arange(48).reshape(8, 6)[:, ::2]
        permuted = torch.arange(48).reshape(3, 4, 4).transpose(0, 2)
        for view, size, lengths in (
            (stepped, 7, [7, 7, 7, 2]),
            (padded, 8, [6, 6, 6, 6]),
            (permuted, 8, [6] * 8),
        ):
            with self.subTest(shape=view.shape, size=size), patch.object(buffer_module, "_CHECK_ELEMENTS", size):
                blocks = list(buffer_module._blocks(view, offset=11))
                self.assertEqual([block.numel() for block, _ in blocks], lengths)
                self.assertEqual([start for _, start in blocks], [11 + sum(lengths[:i]) for i in range(len(lengths))])
                self.assertTrue(torch.equal(torch.cat([block.reshape(-1) for block, _ in blocks]), view.reshape(-1)))
                self.assertTrue(all(block.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()
                                    for block, _ in blocks))

    def test_joined_storage_retains_each_contiguity_direction(self):
        for input_contiguity, output_contiguity in product(("contiguous", "strided"), repeat=2):
            with self.subTest(input=input_contiguity, output=output_contiguity):
                case = Case("partitioned", "all_gather", self.ranks, (3, 5), axis=1, dtype="i32",
                            input_contiguity=input_contiguity, output_contiguity=output_contiguity,
                            output_view="offset")
                buffers = Buffers(case, 0)
                self.assertEqual(buffers.source.joined.is_contiguous(), input_contiguity == "contiguous")
                self.assertEqual(buffers.target.joined.is_contiguous(), output_contiguity == "contiguous")
                self.assertEqual(buffers.target.joined.stride(-1), 2 if output_contiguity == "strided" else 1)
                self.assertEqual(buffers.target.joined.storage_offset(), 1)
                self.assertEqual(tuple(buffers.target.joined.shape), (3, 10))
                self.assertFalse(buffers.target.parts[0].is_contiguous())
                self.assertTrue(all(part.untyped_storage().data_ptr() ==
                                    buffers.target.joined.untyped_storage().data_ptr()
                                    for part in buffers.target.parts))

    def test_multi_source_list_preserves_layout_and_padding(self):
        case = Case("list", "all_gatherv", self.ranks, counts=(3, 9), dtype="i32",
                    output_layout="list", output_contiguity="strided")
        receiver = Buffers(case, 0)
        sender = Buffers(case, 1)
        receiver.reset(4)
        sender.reset(4)
        self.assertIsNone(receiver.target.joined)
        src, dst = receiver.target.parts
        self.assertNotEqual(src.untyped_storage().data_ptr(), dst.untyped_storage().data_ptr())
        self.assertFalse(src.is_contiguous())
        src.copy_(receiver.source.parts[0])
        dst.copy_(sender.source.parts[0])
        receiver.validate(4)
        receiver.target.guards[0].zero_()
        with self.assertRaisesRegex(ValueError, "guard was overwritten"):
            receiver.validate(4)

    def test_pipeline_checks_shared_offsets_and_scans_each_guard_once(self):
        case = Case("pipeline", "all_gather", self.ranks, (2, 13), dtype="i32",
                    output_contiguity="strided")
        receiver, sender = (Buffers(case, rank) for rank in range(2))
        consumed = receiver.auxiliary("output", torch.empty)
        with patch.object(buffer_module, "_CHECK_ELEMENTS", 11):
            receiver.reset(4, producer_delta=1)
            sender.reset(4)
            src, dst = receiver.target.parts
            torch.add(receiver.source.parts[0], 1, out=src)
            dst.copy_(sender.source.parts[0])
            for part, output in zip(receiver.target.parts, consumed.parts, strict=True):
                torch.add(part, 1, out=output)

            guards = {id(guard): 0 for guard in receiver._guards}
            blocks = buffer_module._blocks

            def count_guards(view, *args, **kwargs):
                if id(view) in guards:
                    guards[id(view)] += 1
                return blocks(view, *args, **kwargs)

            with patch.object(buffer_module, "_blocks", count_guards), patch.object(
                buffer_module, "pattern_offset_term", wraps=buffer_module.pattern_offset_term,
            ) as shared_term:
                receiver.validate(4, consumed=consumed.parts, producer_delta=1, result_delta=1)
            self.assertEqual(list(guards.values()), [1, 1])
            self.assertEqual(shared_term.call_count, 7)  # Four strided and three contiguous blocks.

            consumed.parts[1][-1, -1] = 0
            with self.assertRaisesRegex(ValueError, "consumer output shard 1 at offset 24"):
                receiver.validate(4, consumed=consumed.parts, producer_delta=1, result_delta=1)

    def test_scalar_preserves_rank_zero_tensor_and_alias(self):
        case = Case("scalar", "all_reduce", self.ranks[:1], dtype="i32", ownership="inplace")
        buffers = Buffers(case, 0)
        self.assertEqual(buffers.source.joined.dim(), 0)
        self.assertIs(buffers.source.joined, buffers.target.joined)
        buffers.reset(87)
        buffers.validate(87)

    def test_mpi_explicit_layout_holds_each_slot_until_one_unpack(self):
        class Request:
            def __init__(self, send, recv):
                self.send, self.recv = send, recv
                self.polled = False
                self.finishes = 0

            def complete(self):
                self.finishes += 1
                self.recv[0][:] = self.send[0]

            @staticmethod
            def Testall(requests):
                request, = requests
                if not request.polled:
                    request.polled = True
                    return False
                request.complete()
                return True

            @staticmethod
            def Waitall(requests):
                for request in requests:
                    request.complete()

        adapter = MpiAdapter(SimpleNamespace(comm_workers=0))
        adapter.torch, adapter.rank, adapter.size = torch, 0, 1
        adapter.MPI = SimpleNamespace(BYTE=object(), Request=Request)
        posted = []

        def ialltoall(send, recv):
            self.assertEqual(send[1:], recv[1:])
            posted.append(Request(send, recv))
            return posted[-1]

        adapter.comm = SimpleNamespace(Ialltoall=ialltoall)
        case = Case("mpi-strided", "all_to_all", self.ranks[:1], (3, 5), dtype="i32", mode="eager_progress",
                    queue_depth=2, input_layout="list", input_contiguity="strided",
                    output_contiguity="strided", output_view="offset")
        self.assertIsNone(adapter.unsupported(case))
        self.assertIn("eager", adapter.unsupported(replace(case, mode="graph")))
        prepared = adapter.prepare(case)
        self.assertEqual(prepared.description["buffer_transport"], "explicit_layout")
        prepared.reset(4)
        with adapter.observe_round("trace") as observation:
            first, second = (prepared.submit(slot) for slot in range(2))
            self.assertFalse(first.progress())
            self.assertFalse(prepared.buffers[0].target.joined.any().item())
            with self.assertRaisesRegex(RuntimeError, "still owns a request"):
                prepared.submit(0)
            with self.assertRaisesRegex(RuntimeError, "before reset"):
                prepared.reset(5)
            second.wait()
            self.assertTrue(second.progress())
            self.assertTrue(first.progress())
            first.wait()
        prepared.validate(4)
        self.assertEqual([request.finishes for request in posted], [1, 1])
        trace = observation.record(0, 0)
        self.assertEqual([interval["phase"] for interval in trace["intervals"] if interval["kind"] == "cpu"],
                         ["layout_pack", "layout_pack", "layout_unpack", "layout_unpack"])
        for phase in ("layout_pack", "layout_unpack"):
            self.assertEqual(trace["counters"][f"{phase}_bytes"], 2 * case.shard_bytes)
        prepared.reset(5)
        new = prepared.submit(0)
        first.wait()
        self.assertFalse(new.progress())
        new.wait()
        prepared.submit(1, blocking=True)
        prepared.validate(5)
        self.assertEqual([request.finishes for request in posted], [1, 1, 1, 1])

        packed = adapter.prepare(replace(case, input_layout="joined", input_contiguity="contiguous",
                                         output_contiguity="contiguous"))
        self.assertEqual(packed.description["buffer_transport"], "packed")
        packed.reset(6)
        with adapter.observe_round("trace") as observation:
            self.assertIsInstance(packed.submit(0, blocking=True), MpiTasks)
            packed.submit(1, blocking=True)
        packed.validate(6)
        self.assertFalse(any(key.startswith("layout_") for key in observation.record(0, 0)["counters"]))

        broken = adapter.prepare(case)
        broken.reset(9)
        request = broken.submit(0)
        failure = RuntimeError("injected MPI failure")
        with patch.object(Request, "Waitall", side_effect=failure) as wait:
            for attempt in (request.wait, request.progress):
                with self.assertRaises(RuntimeError) as caught:
                    attempt()
                self.assertIs(caught.exception, failure)
            wait.assert_called_once()
        self.assertFalse(broken.buffers[0].target.joined.any().item())
        with self.assertRaisesRegex(RuntimeError, "still owns a request"):
            broken.submit(0)

    def test_mpi_private_allreduce_uses_typed_sum_and_materializes_each_side(self):
        adapter = MpiAdapter(SimpleNamespace(comm_workers=0))
        adapter.torch, adapter.rank, adapter.size = torch, 0, len(self.ranks)
        adapter.MPI = SimpleNamespace(
            IN_PLACE=object(), UINT8_T=object(), INT32_T=object(), INT64_T=object(), FLOAT=object(), SUM=object(),
            Request=SimpleNamespace(Waitall=lambda requests: [request() for request in requests]),
        )
        for input_contiguity, output_contiguity in product(("contiguous", "strided"), repeat=2):
            with self.subTest(input=input_contiguity, output=output_contiguity):
                case = Case("mpi-allreduce", "all_reduce", self.ranks, (3, 5), dtype="i32",
                            input_contiguity=input_contiguity, output_contiguity=output_contiguity,
                            input_view="offset", output_view="offset")
                peer = Buffers(case, 1)
                peer.reset(2)

                def allreduce(send, recv, *, op):
                    self.assertIs(op, adapter.MPI.SUM)
                    self.assertIs(send[1], adapter.MPI.INT32_T)
                    self.assertIs(recv[1], adapter.MPI.INT32_T)
                    self.assertNotEqual(send[0].ctypes.data, recv[0].ctypes.data)

                    def complete():
                        recv[0][:] = send[0] + peer.source.joined.reshape(-1).numpy()

                    return complete

                adapter.comm = SimpleNamespace(Iallreduce=allreduce)
                self.assertIsNone(adapter.unsupported(case))
                prepared = adapter.prepare(case)
                prepared.reset(2)
                with adapter.observe_round("trace") as observation:
                    request = prepared.submit(0)
                    self.assertFalse(prepared.buffers[0].target.joined.any().item())
                    request.wait()
                prepared.validate(2)
                counters = observation.record(0, 0)["counters"]
                for side, phase in ((input_contiguity, "pack"), (output_contiguity, "unpack")):
                    self.assertEqual(counters.get(f"layout_{phase}_bytes", 0),
                                     case.shard_bytes if side == "strided" else 0)
                for dtype in ("bf16", "fp16"):
                    self.assertIn("no portable", adapter.unsupported(replace(case, dtype=dtype)))

    def test_mpi_gather_receives_rank_major_then_exports_inner_axis(self):
        adapter = MpiAdapter(SimpleNamespace(comm_workers=0))
        adapter.torch, adapter.rank, adapter.size = torch, 0, len(self.ranks)
        mpi_byte = object()
        adapter.MPI = SimpleNamespace(BYTE=mpi_byte, Request=SimpleNamespace(
            Waitall=lambda requests: [request() for request in requests],
        ))

        for shape, axis, expected_transport in (
            ((3, 5), 0, "packed"),
            ((1, 5), 1, "packed"),
            ((3, 5), 1, "explicit_layout"),
        ):
            with self.subTest(shape=shape, axis=axis):
                case = Case("mpi-gather", "all_gather", self.ranks, shape, dtype="i32", axis=axis,
                            output_view="offset")
                peer = Buffers(case, 1)
                peer.reset(3)

                def gather(send, recv):
                    self.assertIs(send[1], mpi_byte)
                    self.assertEqual(recv[1:], [case.shard_bytes, mpi_byte])

                    def complete():
                        packet = peer.source.joined.view(-1).view(torch.uint8).numpy()
                        recv[0][:case.shard_bytes] = send[0]
                        recv[0][case.shard_bytes:] = packet

                    return complete

                adapter.comm = SimpleNamespace(Iallgather=gather)
                self.assertIsNone(adapter.unsupported(case))
                prepared = adapter.prepare(case)
                prepared.reset(3)
                self.assertEqual(prepared.description["buffer_transport"], expected_transport)
                with adapter.observe_round("trace") as observation:
                    request = prepared.submit(0)
                    self.assertFalse(prepared.buffers[0].target.joined.any().item())
                    request.wait()
                prepared.validate(3)
                counters = observation.record(0, 0)["counters"]
                self.assertNotIn("layout_pack_bytes", counters)
                if expected_transport == "explicit_layout":
                    self.assertEqual(counters["layout_unpack_bytes"], len(self.ranks) * case.shard_bytes)
                else:
                    self.assertNotIn("layout_unpack_bytes", counters)

    def test_mpi_byte_view_normalizes_stride_for_zero_and_one_element(self):
        prepared = MpiCase.__new__(MpiCase)
        prepared.adapter = SimpleNamespace(torch=torch)
        tensor = torch.tensor([4, 11, 42], dtype=torch.bfloat16)
        zero, one = tensor[1:1:2], tensor[1:2:2]
        self.assertEqual((zero.stride(0), one.stride(0)), (2, 2))
        self.assertEqual(prepared._raw(zero).nbytes, 0)
        wire = prepared._raw(one)
        self.assertEqual(wire.nbytes, one.element_size())
        self.assertEqual(wire.ctypes.data, one.data_ptr())
        wire[:] = 0
        self.assertEqual(tensor.tolist(), [4, 0, 42])

    def test_mpi_and_vecops_use_the_same_mapped_library_and_transport_receipts(self):
        with TemporaryDirectory() as directory:
            runtime = Path(directory, "mpi package", "libmpi.so.1")
            runtime.parent.mkdir()
            runtime.write_bytes(b"mpi runtime fixture")
            missing = runtime.parent / "libmpi.so.2 (deleted)"
            mappings = "\n".join(f"a-b r-xp 0 01:0 1 {path}"
                                 for path in (runtime, runtime, missing, runtime.parent / "unrelated.so"))
            config = SimpleNamespace(launcher="mpi", comm_workers=0)
            mpi, vecops = MpiAdapter(config), TorchAdapter("vecops", config)
            for adapter in (mpi, vecops):
                adapter.torch = torch
                adapter.openmp_places = ((3,),)
            mpi.MPI = SimpleNamespace(Get_library_version=lambda: "Test MPI\n", Query_thread=lambda: 2)
            vecops.vecops = SimpleNamespace(statistics=lambda: {})
            transport = {"UCX_TLS": "self,sm", "UCX_NET_DEVICES": "test:1", "UCX_MAX_RNDV_RAILS": "2"}
            with patch.object(Path, "read_text", return_value=mappings), patch.dict(os.environ, transport), patch.dict(
                "sys.modules", {"vecops": SimpleNamespace(__file__=str(runtime.parent / "__init__.py"))},
            ):
                mpi_receipt, vecops_receipt = mpi.describe(), vecops.describe()
            expected = [{"path": str(runtime), "sha256": sha256(b"mpi runtime fixture").hexdigest()},
                        {"path": str(missing), "sha256": None}]
            self.assertEqual(mpi_receipt["runtime_images"], expected)
            self.assertEqual(vecops_receipt["runtime_images"], expected)
            self.assertEqual(mpi_receipt["mpi_transport_environment"], transport)
            self.assertEqual({key: vecops_receipt["environment"][key] for key in transport}, transport)
            self.assertEqual(mpi_receipt["launcher"], vecops_receipt["launcher"])

    def test_mpi_round_trip_uses_the_completed_intermediate_and_transposes_counts(self):
        case = Case("mpi-exchange-round-trip", "all_to_allv", self.ranks, dtype="i32", pipeline="round_trip",
                    transfers=((0, 0, 2), (0, 1, 3), (1, 0, 7)), input_layout="ragged", output_layout="ragged",
                    input_contiguity="strided", output_contiguity="strided", input_view="offset", output_view="offset")
        adapter = MpiAdapter(SimpleNamespace(comm_workers=0))
        adapter.torch, adapter.rank, adapter.size = torch, 0, 2
        mpi_byte = object()
        adapter.MPI = SimpleNamespace(BYTE=mpi_byte, Request=SimpleNamespace(
            Waitall=lambda requests: [request() for request in requests],
        ))
        peer = Buffers(case, 1)
        peer.reset(6)
        order = []

        def as_bytes(tensor):
            return tensor.contiguous().view(torch.uint8).numpy()

        def exchange(send, recv):
            reverse = bool(order)
            self.assertEqual(order, ["post-forward", "complete-forward"] if reverse else [])
            forward, backward = ([8, 12], [0, 8], mpi_byte), ([8, 28], [0, 8], mpi_byte)
            self.assertEqual(tuple(send[1:]), backward if reverse else forward)
            self.assertEqual(tuple(recv[1:]), forward if reverse else backward)
            suffix = "reverse" if reverse else "forward"
            local = prepared.buffers[0]
            if reverse:
                self.assertTrue(torch.equal(local.target.parts[1], peer.source.parts[0]))
            order.append(f"post-{suffix}")

            def complete():
                recv[0][:8] = send[0][:8]
                recv[0][8:] = as_bytes(local.source.parts[1] if reverse else peer.source.parts[0])
                order.append(f"complete-{suffix}")

            return complete

        adapter.comm = SimpleNamespace(Ialltoallv=exchange)
        self.assertIsNone(adapter.unsupported(case))
        prepared = adapter.prepare(case)
        endpoints = list(prepared.endpoint_bundles())
        self.assertEqual([(slot, role) for slot, role, _ in endpoints],
                         [(0, "input"), (0, "intermediate_output"), (0, "output")])
        self.assertEqual(len({bundle.joined.untyped_storage().data_ptr() for _, _, bundle in endpoints}), 3)
        prepared.reset(6)
        with self.assertRaisesRegex(ValueError, "blocking eager slot"):
            prepared.submit(0)
        with adapter.observe_round("trace") as observation:
            prepared.submit(0, blocking=True)
        self.assertEqual(order, ["post-forward", "complete-forward", "post-reverse", "complete-reverse"])
        trace = observation.record(0, 0)
        self.assertEqual([event["kind"] for event in trace["intervals"]].count("mpi"), 2)
        self.assertEqual(trace["counters"]["layout_pack_bytes"], 56)
        self.assertEqual(trace["counters"]["layout_unpack_bytes"], 56)
        self.assertEqual(prepared.description["workload_pipeline"], "round_trip")
        self.assertEqual(prepared.validate(6), ROUND_TRIP_OUTPUTS)
        for part, message in ((prepared.buffers[0].target.parts[1], "output shard 1"),
                              (prepared._pipeline_output.parts[1], "round-trip output shard 1")):
            original = part[0].item()
            part[0] = 0
            with self.assertRaisesRegex(ValueError, message):
                prepared.validate(6)
            part[0] = original

    def test_mpi_pointwise_gather_observes_both_transforms_in_typed_order(self):
        case = Case("mpi-dependent-gather", "all_gather", self.ranks, (2, 3), axis=1, dtype="bf16",
                    pipeline="pointwise", input_contiguity="strided", output_contiguity="strided",
                    input_view="offset", output_view="transposed")
        adapter = MpiAdapter(SimpleNamespace(comm_workers=0))
        adapter.torch, adapter.rank, adapter.size = torch, 0, 2
        mpi_byte = object()
        adapter.MPI = SimpleNamespace(BYTE=mpi_byte, Request=SimpleNamespace(
            Waitall=lambda requests: [request() for request in requests],
        ))
        peer = Buffers(case, 1)
        peer.reset(5, producer_delta=1)

        def as_bytes(tensor):
            return tensor.contiguous().view(-1).view(torch.uint8).numpy()

        def gather(send, recv):
            self.assertEqual(send[1], mpi_byte)
            self.assertEqual(recv[1:], [case.shard_bytes, mpi_byte])
            local = prepared.buffers[0]
            self.assertTrue((send[0] == as_bytes(local.source.joined + 1)).all())
            self.assertFalse(local.target.joined.any().item())

            def complete():
                recv[0][:case.shard_bytes] = send[0]
                recv[0][case.shard_bytes:] = as_bytes(peer.source.joined + 1)

            return complete

        adapter.comm = SimpleNamespace(Iallgather=gather)
        self.assertIsNone(adapter.unsupported(case))
        self.assertIn("requires joined buffers", adapter.unsupported(replace(case, output_layout="list")))
        prepared = adapter.prepare(case)
        self.assertEqual(prepared.description["workload_pipeline"], "pointwise")
        endpoints = list(prepared.endpoint_bundles())
        self.assertEqual([(slot, role) for slot, role, _ in endpoints],
                         [(0, "input"), (0, "intermediate_output"), (0, "output")])
        addresses = {bundle.joined.untyped_storage().data_ptr() for _, _, bundle in endpoints}
        self.assertEqual(len(addresses), 3)
        self.assertNotIn(prepared._pointwise_input[1].untyped_storage().data_ptr(), addresses)
        prepared.reset(5)
        with self.assertRaisesRegex(ValueError, "blocking eager slot"):
            prepared.submit(0)
        with adapter.observe_round("trace") as observation:
            prepared.submit(0, blocking=True)
        trace = observation.record(0, 0)
        intervals = sorted(trace["intervals"], key=lambda event: event["start_ns"])
        self.assertEqual([event["phase"] for event in intervals if event["kind"] == "cpu"],
                         ["pointwise_producer", "layout_pack", "layout_unpack", "pointwise_consumer"])
        mpi_interval, = [event for event in intervals if event["kind"] == "mpi"]
        self.assertLessEqual(intervals[0]["end_ns"], mpi_interval["start_ns"])
        self.assertLessEqual(mpi_interval["end_ns"], intervals[-1]["start_ns"])
        self.assertEqual(trace["counters"]["layout_pack_bytes"], case.shard_bytes)
        self.assertEqual(trace["counters"]["layout_unpack_bytes"], 2 * case.shard_bytes)
        prepared.validate(5)
        final = endpoints[-1][2].parts[1]
        final[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "consumer output shard 1"):
            prepared.validate(5)

    def test_vecops_eager_pointwise_wall_submission_does_not_probe(self):
        case = Case("vecops-eager-pointwise-wall", "all_gather", self.ranks, (5,), dtype="bf16", pipeline="pointwise")
        peer = Buffers(case, 1)
        peer.reset(5, producer_delta=1)

        def gather(out, value, *, async_op):
            self.assertFalse(async_op)
            out[:case.elements].copy_(value)
            torch.add(peer.source.joined, 1, out=out[case.elements:])

        adapter = SimpleNamespace(name="vecops", torch=torch, rank=0, allocator=lambda _: (None, "default"),
                                  dist=SimpleNamespace(all_gather_into_tensor=gather))
        prepared = TorchCase(adapter, case)
        prepared.reset(5)
        with patch("commbench.adapters.torch_adapter.perf_counter_ns", side_effect=AssertionError("unexpected probe")):
            prepared.submit(0, blocking=True)
        prepared.validate(5)

    def test_graph_p2p_posts_each_tag_before_writing_any_send_slots(self):
        case = Case("field-batch", "p2p", self.ranks, dtype="i32", mode="graph", queue_depth=2,
                    input_contiguity="strided", output_contiguity="strided",
                    transfers=((0, 1, 5), (0, 1, 7), (1, 0, 9)))
        events, contracts = [], []

        def event(stage, tag):
            return lambda *unused: events.append((stage, tag))

        def prepare(edges, *, graph_payloads):
            self.assertTrue(graph_payloads)
            contracts.extend(edges)

        vd = SimpleNamespace(
            prepare_point_to_point_edges=prepare,
            compile_send=lambda peer, tag, *a: (event("submit", tag), event("wait", tag)),
            compile_recv=lambda peer, tag, *a: (event("post", tag), event("consume", tag)),
        )
        prepared = TorchCase.__new__(TorchCase)
        prepared.case, prepared.torch = case, torch
        prepared.adapter = SimpleNamespace(vecops=vd)
        prepared.buffers = [Buffers(case, 0) for _ in range(case.queue_depth)]
        prepared._prepare_point_to_point()
        byte_transfer = SimpleNamespace(prepare_affine_byte_copy=lambda _: self.fail)
        with patch.dict("sys.modules", {"vecops._byte_transfer": byte_transfer}):
            prepared._prepare_p2p_graph()
        prepared.replay()
        self.assertEqual([entry[2] for entry in contracts], list(range(6)))
        self.assertEqual(events, [
            ("post", 2), ("post", 5),
            ("submit", 0), ("submit", 1), ("submit", 3), ("submit", 4),
            ("consume", 2), ("consume", 5),
            ("wait", 0), ("wait", 1), ("wait", 3), ("wait", 4),
        ])


if __name__ == "__main__":
    unittest.main()
