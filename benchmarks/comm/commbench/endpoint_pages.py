# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Read-only NUMA evidence for externally visible benchmark tensor storage."""

from bisect import bisect_right
from collections import Counter
from ctypes import CDLL, POINTER, c_int, c_ulong, c_void_p, get_errno
from mmap import PAGESIZE
from pathlib import Path
import re
import sys


SCHEMA = "commbench.endpoint-pages/1"
SNAPSHOT = "after_verified_steady"
_SAMPLE_PAGES = 17
_NODE_PAGES = re.compile(r"\bN(\d+)=(\d+)\b")
_KERNEL_PAGE = re.compile(r"\bkernelpagesize_kB=(\d+)\b")


def sample_indices(span_pages):
    """First and last page plus evenly spaced deterministic interior samples."""
    if span_pages <= _SAMPLE_PAGES:
        return list(range(span_pages))
    return [(span_pages - 1) * i // (_SAMPLE_PAGES - 1) for i in range(_SAMPLE_PAGES)]


def _move_pages_query():
    if sys.platform != "linux":
        return None
    try:
        query = CDLL("libnuma.so.1", use_errno=True).move_pages
    except (OSError, AttributeError):
        return None
    query.argtypes = (c_int, c_ulong, POINTER(c_void_p), POINTER(c_int), POINTER(c_int), c_int)
    query.restype = c_int
    return query


def _mapping_bounds(path):
    return {tuple(int(value, 16) for value in line.split(maxsplit=1)[0].split("-"))
            for line in path.read_text().splitlines()}


def _proven_mappings(proc, page_bytes):
    # Aggregate node counts can prove a subspan only when the entire VMA
    # is resident on a single node. Read the bounds on both sides of numa_maps
    # so that changes to neighboring VMAs cannot silently change the extent.
    try:
        first = _mapping_bounds(proc / "maps")
        numa = (proc / "numa_maps").read_text().splitlines()
        bounds = {start: end for start, end in first & _mapping_bounds(proc / "maps")}
        mappings = []
        for line in numa:
            start = int(line.split(maxsplit=1)[0], 16)
            end = bounds.get(start)
            nodes = _NODE_PAGES.findall(line)
            kernel_page = _KERNEL_PAGE.search(line)
            if (end is not None and len(nodes) == 1 and kernel_page
                    and int(kernel_page[1]) * 1024 == page_bytes
                    and int(nodes[0][1]) * page_bytes == end - start):
                mappings.append((start, end, int(nodes[0][0])))
    except (OSError, ValueError, IndexError):
        return []
    return sorted(mappings)


class PageQuery:
    def __init__(self, *, page_bytes=PAGESIZE, proc=Path("/proc/self")):
        self.page_bytes = page_bytes
        self.proc = proc
        self._move_pages = _move_pages_query()
        self._mappings = None
        self._mapping_starts = None

    def _mapped_node(self, start, end):
        if self._mappings is None:
            self._mappings = _proven_mappings(self.proc, self.page_bytes)
            self._mapping_starts = [mapping[0] for mapping in self._mappings]
        index = bisect_right(self._mapping_starts, start) - 1
        if index >= 0 and self._mappings[index][1] >= end:
            return self._mappings[index][2]
        return None

    def inspect(self, address, storage_bytes):
        if address <= 0 or storage_bytes <= 0:
            raise ValueError("a nonempty CPU endpoint has no valid storage extent")
        page = self.page_bytes
        start = address // page * page
        end = (address + storage_bytes + page - 1) // page * page
        span_pages = (end - start) // page
        indices = sample_indices(span_pages)
        nodes = Counter()
        details = {}
        if self._move_pages is not None:
            pointers = (c_void_p * len(indices))(*(start + index * page for index in indices))
            states = (c_int * len(indices))(*([-1] * len(indices)))
            # A null nodes argument requests location only. No migration flags
            # are used and no tensor bytes are touched in userspace.
            result = self._move_pages(0, len(indices), pointers, None, states, 0)
            if result == 0:
                nodes.update(node for node in states if node >= 0)
                if any(node < 0 for node in states):
                    details["move_pages_unavailable_samples"] = dict(Counter(-node for node in states if node < 0))
            elif result < 0:
                details["move_pages_errno"] = get_errno()
            else:
                details["move_pages_result"] = result

        if nodes:
            method = "move_pages"
            details["sampled_page_indices"] = indices
            details["sample_nodes"] = [node if node >= 0 else None for node in states]
        elif (node := self._mapped_node(start, end)) is not None:
            method = "numa_maps"
            nodes[node] = span_pages
        else:
            method = "unavailable"

        observed = sum(nodes.values())
        coverage = "complete" if observed == span_pages else "sampled" if observed else "unknown"
        return dict(bytes=storage_bytes, span_pages=span_pages, method=method, coverage=coverage,
                    observed_pages=observed, node_pages=dict(sorted(nodes.items())),
                    unknown_pages=span_pages - observed, **details)


def observe_endpoint_pages(endpoint_bundles):
    receipt = dict(schema=SCHEMA, snapshot=SNAPSHOT, page_bytes=PAGESIZE, endpoints=[], storages=[])
    if endpoint_bundles is None:
        return dict(receipt, status="unavailable", reason="adapter_does_not_expose_external_tensor_endpoints")

    query = PageQuery()
    cached = {}
    for slot, role, bundle in endpoint_bundles():
        storage_ids = {}
        empty_parts = 0
        for tensor in bundle.parts:
            if not tensor.numel():
                empty_parts += 1
                continue
            if tensor.device.type != "cpu":
                raise ValueError("endpoint page observation requires CPU storage")
            storage = tensor.untyped_storage()
            key = (storage.data_ptr(), storage.nbytes())
            if key not in cached:
                identity = cached[key] = len(receipt["storages"])
                receipt["storages"].append(dict(id=identity, **query.inspect(*key)))
            storage_ids.setdefault(cached[key], None)
        receipt["endpoints"].append(dict(slot=slot, role=role, logical_parts=len(bundle.parts),
                                         empty_parts=empty_parts, storage_ids=list(storage_ids)))

    storages = receipt["storages"]
    if not storages:
        status = "empty"
    elif all(storage["coverage"] == "complete" or
             storage["method"] == "move_pages" and
             storage["observed_pages"] == len(storage["sampled_page_indices"]) for storage in storages):
        status = "observed"
    else:
        status = "partial" if any(storage["observed_pages"] for storage in storages) else "unavailable"
    return dict(receipt, status=status)
