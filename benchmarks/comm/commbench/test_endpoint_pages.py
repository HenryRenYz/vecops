# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Page observation uses realized endpoints and proves only available residency."""

from types import SimpleNamespace

import pytest

from . import endpoint_pages as pages
from .adapters.buffers import Buffers, external_endpoint_bundles
from .cases import Case, RankPlacement


def test_query_samples_nonmigrating_aligned_actual_storage_pages(monkeypatch, tmp_path):
    def move_pages(pid, count, addresses, nodes, statuses, flags):
        assert (pid, count, nodes, flags) == (0, 17, None, 0)
        assert list(addresses) == [(index * 2 + 1) * 4096 for index in range(17)]
        for index in range(count):
            statuses[index] = -2 if index == 5 else 3 if index == 6 else 0
        return 0

    monkeypatch.setattr(pages, "_move_pages_query", lambda: move_pages)
    observed = pages.PageQuery(page_bytes=4096, proc=tmp_path).inspect(4097, 33 * 4096 - 1)
    assert observed["span_pages"] == 33
    assert observed["sampled_page_indices"] == list(range(0, 33, 2))
    assert observed["sample_nodes"][5:7] == [None, 3]
    assert observed["node_pages"] == {0: 15, 3: 1}
    assert observed["unknown_pages"] == 17
    assert observed["coverage"] == "sampled"


def test_numamaps_rejects_counts_from_a_partly_resident_larger_vma(monkeypatch, tmp_path):
    monkeypatch.setattr(pages, "_move_pages_query", lambda: None)
    (tmp_path / "maps").write_text("1000-5000 rw-p 00000000 00:00 0\n")
    numa = tmp_path / "numa_maps"
    numa.write_text("1000 default anon=3 N2=3 kernelpagesize_kB=4\n")
    subset = (0x2001, 4095)
    rejected = pages.PageQuery(page_bytes=4096, proc=tmp_path).inspect(*subset)
    assert (rejected["method"], rejected["observed_pages"], rejected["unknown_pages"]) == ("unavailable", 0, 1)

    numa.write_text("1000 default anon=4 N2=4 kernelpagesize_kB=4\n")
    confirmed = pages.PageQuery(page_bytes=4096, proc=tmp_path).inspect(*subset)
    assert (confirmed["method"], confirmed["coverage"], confirmed["node_pages"]) == ("numa_maps", "complete", {2: 1})

    numa.write_text("1000 default anon=4 N2=2 N3=2 kernelpagesize_kB=4\n")
    mixed = pages.PageQuery(page_bytes=4096, proc=tmp_path).inspect(*subset)
    assert mixed["method"] == "unavailable"


def test_benchmark_endpoints_preserve_slots_layout_aliases_and_empty_parts(monkeypatch):
    torch = pytest.importorskip("torch")
    ranks = tuple(RankPlacement(rank, 0, 0, 0, rank) for rank in range(2))
    all_reduce = Case("strided-inplace", "all_reduce", ranks, (2, 5), mode="eager_async", queue_depth=2,
                      ownership="inplace", input_contiguity="strided", output_contiguity="strided",
                      input_view="offset", output_view="offset")
    slots = [Buffers(all_reduce, 0) for _ in range(2)]
    for slot in slots:
        slot.source.joined.fill_(7)
    gather = Case("varying-list", "all_gatherv", ranks, counts=(0, 13), output_layout="list",
                  output_contiguity="strided", output_view="offset")
    varying = Buffers(gather, 0)
    calls = []

    def fake_inspect(_query, address, width):
        calls.append((address, width))
        return dict(bytes=width, span_pages=1, method="numa_maps", coverage="complete",
                    observed_pages=1, node_pages={0: 1}, unknown_pages=0)

    monkeypatch.setattr(pages.PageQuery, "inspect", fake_inspect)
    inplace = pages.observe_endpoint_pages(lambda: external_endpoint_bundles(slots))
    assert [(row["slot"], row["role"], row["storage_ids"]) for row in inplace["endpoints"]] == [
        (0, "input", [0]), (0, "output", [0]), (1, "input", [1]), (1, "output", [1]),
    ]
    for slot, (address, width) in zip(slots, calls, strict=True):
        tensor = slot.source.joined
        assert tensor.storage_offset() == 1 and not tensor.is_contiguous()
        assert address == tensor.untyped_storage().data_ptr() != tensor.data_ptr()
        assert width == tensor.untyped_storage().nbytes() > tensor.nbytes
        assert torch.all(tensor == 7)

    listed = pages.observe_endpoint_pages(lambda: external_endpoint_bundles([varying]))
    input_role, output_role = listed["endpoints"]
    assert input_role["logical_parts"] == input_role["empty_parts"] == 1 and not input_role["storage_ids"]
    assert output_role["logical_parts"] == 2 and output_role["empty_parts"] == 1
    assert output_role["storage_ids"] == [0]
    assert len(calls) == 3


def test_pipeline_final_output_and_transport_intermediate_remain_distinct(monkeypatch):
    pytest.importorskip("torch")
    ranks = (RankPlacement(0, 0, 0, 0, 0),)
    case = Case("pipeline", "all_gather", ranks, (256,))
    buf = Buffers(case, 0)
    output = buf.auxiliary("output", None)
    monkeypatch.setattr(pages, "PageQuery", lambda: SimpleNamespace(inspect=lambda *_: dict(
        method="unavailable", coverage="unknown", observed_pages=0,
    )))
    result = pages.observe_endpoint_pages(lambda: external_endpoint_bundles([buf], pipeline_output=output))
    assert result["status"] == "unavailable"
    assert [(role["role"], role["storage_ids"]) for role in result["endpoints"]] == [
        ("input", [0]), ("intermediate_output", [1]), ("output", [2]),
    ]
