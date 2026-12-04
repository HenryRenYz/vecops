# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Public, backend-independent workload descriptions for the communication benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import prod
from pathlib import Path
import re


CASE_SCHEMA = "commbench.case/1"
DTYPE_BYTES = {"u8": 1, "i32": 4, "i64": 8, "fp32": 4, "fp16": 2, "bf16": 2}
SUM_OPERATIONS = frozenset({"reduce", "all_reduce", "reduce_scatter"})
ROOTED_OPERATIONS = frozenset({"broadcast", "gather", "scatter", "reduce"})
VARIABLE_GATHERS = frozenset({"all_gatherv", "directed_gather"})
EXPLICIT_TRANSFERS = frozenset({"all_to_allv", "p2p"})
OPERATIONS = frozenset({
    "barrier", "p2p", "broadcast", "gather", "scatter", "all_gather", "all_gatherv",
    "directed_gather", "all_to_all", "all_to_allv",
}) | SUM_OPERATIONS
MODES = frozenset({
    "eager_sync", "eager_async", "eager_compute", "eager_progress",
    "graph", "graph_pipeline", "graph_overlap",
})
LAYOUTS = frozenset({"contiguous", "strided", "transposed", "offset", "list", "ragged"})
OWNERSHIPS = frozenset({"private", "inplace", "read_only_shared"})
POOLS = frozenset({"default", "ddr", "hbm"})


def _int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _choice(value, name, options):
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"{name} must be one of {', '.join(sorted(options))}: {value!r}")


def _ints(values, name):
    if not isinstance(values, tuple):
        raise ValueError(f"{name} must be a tuple of integers")
    for value in values:
        _int(value, name)


@dataclass(frozen=True)
class RankPlacement:
    """Logical coordinates. Die IDs are socket-local and NUMA IDs node-local."""

    rank: int
    node: int
    socket: int
    die: int
    numa: int

    def __post_init__(self):
        for name, value in vars(self).items():
            _int(value, name)


@dataclass(frozen=True)
class Compute:
    """Independent benchmark work. CPU repeats arithmetic and memory repeats a copy."""

    kind: str = "cpu"
    elements: int = 4096
    repeats: int = 1

    def __post_init__(self):
        _choice(self.kind, "compute.kind", {"cpu", "memory"})
        _int(self.elements, "compute.elements", 1)
        _int(self.repeats, "compute.repeats", 1)


@dataclass(frozen=True)
class Case:
    """One operation, one buffer contract and one rank layout.

    Shape describes one logical shard. Ragged gathers instead use counts in
    scalar elements. Explicit edges (source, destination, count) use that
    same unit, including for irregular AllToAll. Gather axes apply to
    uniformly sized AllGather shards in a packed output.
    """

    id: str
    operation: str
    ranks: tuple[RankPlacement, ...]
    shape: tuple[int, ...] = ()
    dtype: str = "u8"
    mode: str = "eager_sync"
    input_layout: str = "contiguous"
    output_layout: str = "contiguous"
    ownership: str = "private"
    root: int = 0
    axis: int = 0
    counts: tuple[int, ...] = ()
    transfers: tuple[tuple[int, int, int], ...] = ()
    receivers: tuple[int, ...] = ()
    queue_depth: int = 1
    compute: Compute | None = None
    seed: int = 0
    input_pool: str = "default"
    output_pool: str = "default"
    provenance: str | None = None

    def __post_init__(self):
        if not isinstance(self.id, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.id) is None:
            raise ValueError("id must be a nonempty case identifier")
        for name, options in (
            ("operation", OPERATIONS), ("dtype", DTYPE_BYTES), ("mode", MODES),
            ("input_layout", LAYOUTS), ("output_layout", LAYOUTS), ("ownership", OWNERSHIPS),
            ("input_pool", POOLS), ("output_pool", POOLS),
        ):
            _choice(getattr(self, name), name, options)
        if not isinstance(self.ranks, tuple) or not self.ranks:
            raise ValueError("ranks must be a nonempty tuple")
        numa_locations = {}
        for rank, placement in enumerate(self.ranks):
            if not isinstance(placement, RankPlacement) or rank != placement.rank:
                raise ValueError("ranks must be listed in contiguous group-rank order starting at zero")
            numa_key = (placement.node, placement.numa)
            die_key = (placement.socket, placement.die)
            if numa_locations.setdefault(numa_key, die_key) != die_key:
                raise ValueError(f"NUMA placement {numa_key} spans multiple dies")
        _ints(self.shape, "shape")
        if self.operation in VARIABLE_GATHERS | EXPLICIT_TRANSFERS | {"barrier"}:
            if self.shape:
                raise ValueError(f"{self.operation} does not take a uniform shape")
        elif not self.shape:
            raise ValueError(f"{self.operation} needs a uniform shape; use [0] for zero-length tensors")
        for name in ("root", "axis", "seed"):
            _int(getattr(self, name), name)
        _int(self.queue_depth, "queue_depth", 1)
        if self.root >= self.world_size or (self.root != 0 and self.operation not in ROOTED_OPERATIONS):
            raise ValueError("root is outside the group or was supplied to an unrooted operation")
        if self.axis and (self.operation != "all_gather" or self.axis >= len(self.shape)):
            raise ValueError("axis is only available for uniform AllGather and must be in bounds")
        if (self.mode in {"eager_compute", "graph_overlap"}) != (self.compute is not None):
            raise ValueError("independent compute is required exactly for eager_compute and graph_overlap")
        if self.compute is not None and not isinstance(self.compute, Compute):
            raise ValueError("compute must be a Compute description")
        if self.queue_depth != 1 and self.mode == "eager_sync":
            raise ValueError("eager_sync cannot have more than one request in flight")
        if self.provenance is not None and (not isinstance(self.provenance, str) or not self.provenance):
            raise ValueError("provenance must be a nonempty string")
        self._validate_variable_shapes()
        self._validate_buffer_contract()

    def _validate_variable_shapes(self):
        _ints(self.counts, "counts")
        _ints(self.receivers, "receivers")
        if self.operation in VARIABLE_GATHERS:
            if len(self.counts) != self.world_size:
                raise ValueError("ragged gather needs an element count for every rank")
        elif self.counts:
            raise ValueError("counts are only meaningful for ragged gathers")
        if self.operation == "directed_gather":
            if (not self.receivers or len(set(self.receivers)) != len(self.receivers)
                    or max(self.receivers) >= self.world_size):
                raise ValueError("directed_gather needs distinct in-group receivers")
        elif self.receivers:
            raise ValueError("receivers are only meaningful for directed_gather")

        if not isinstance(self.transfers, tuple):
            raise ValueError("transfers must be a tuple of (source, destination, elements) triples")
        seen = set()
        for transfer in self.transfers:
            if not isinstance(transfer, tuple) or len(transfer) != 3:
                raise ValueError("transfers must be (source, destination, elements) triples")
            _ints(transfer, "transfer")
            src, dst, _ = transfer
            if src >= self.world_size or dst >= self.world_size:
                raise ValueError("transfer endpoint is outside the rank roster")
            if (src, dst) in seen:
                raise ValueError(f"transfer {src} -> {dst} is duplicated")
            if src == dst and self.operation == "p2p":
                raise ValueError("p2p cannot send to itself")
            seen.add((src, dst))
        if self.operation in EXPLICIT_TRANSFERS:
            if not self.transfers:
                raise ValueError(f"{self.operation} needs at least one explicit transfer")
        elif self.transfers:
            raise ValueError("transfers are only meaningful for AllToAllV and P2P")

    def _validate_buffer_contract(self):
        if self.operation == "barrier" and (
            self.ownership != "private" or self.input_layout != "contiguous"
            or self.output_layout != "contiguous" or not self.input_pool == self.output_pool == "default"
        ):
            raise ValueError("barrier does not describe data buffers")
        if "ragged" in (self.input_layout, self.output_layout) and self.operation not in (
            VARIABLE_GATHERS | EXPLICIT_TRANSFERS
        ):
            raise ValueError("ragged layouts require variable-sized operands")
        if "transposed" in (self.input_layout, self.output_layout) and len(self.shape) < 2:
            raise ValueError("transposed layout needs at least two uniform shard dimensions")
        if self.ownership == "inplace":
            if self.operation not in {"broadcast", "all_reduce", "reduce"}:
                raise ValueError("in-place ownership is supported for broadcast, reduce and all_reduce")
            if self.input_layout != self.output_layout or self.input_pool != self.output_pool:
                raise ValueError("an in-place output must inherit its input layout and memory pool")

    @property
    def world_size(self):
        return len(self.ranks)

    @property
    def bytes_per_element(self):
        return DTYPE_BYTES[self.dtype]

    @property
    def elements(self):
        return prod(self.shape) if self.shape else 0

    @property
    def shard_bytes(self):
        return self.elements * self.bytes_per_element

    def to_dict(self):
        """Return a serializable case. JSON encodes each tuple as an array."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("a case must be an object")
        values = dict(values)
        try:
            values["ranks"] = tuple(RankPlacement(**placement) for placement in values["ranks"])
            for key in ("shape", "counts", "receivers"):
                if key in values:
                    values[key] = tuple(values[key])
            if "transfers" in values:
                values["transfers"] = tuple(tuple(transfer) for transfer in values["transfers"])
            if values.get("compute") is not None:
                values["compute"] = Compute(**values["compute"])
            return cls(**values)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid case {values.get('id', '<missing id>')!r}: {exc}") from exc


def load_cases(path):
    """Load a versioned manifest from JSON or TOML without a backend dependency."""
    path = Path(path)
    if path.suffix == ".toml":
        import tomllib

        with path.open("rb") as stream:
            document = tomllib.load(stream)
    elif path.suffix == ".json":
        document = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"{path}: expected a .json or .toml case manifest")
    if not isinstance(document, dict) or document.get("schema") != CASE_SCHEMA:
        raise ValueError(f"{path}: expected manifest schema {CASE_SCHEMA!r}")
    if document.keys() != {"schema", "cases"} or not isinstance(document["cases"], list):
        raise ValueError(f"{path}: expected a schema and a list of cases")
    cases = tuple(Case.from_dict(value) for value in document["cases"])
    if len({case.id for case in cases}) != len(cases):
        raise ValueError(f"{path}: case IDs must be unique")
    return cases
