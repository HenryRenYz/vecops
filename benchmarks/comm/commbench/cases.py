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
FORMS = frozenset({"joined", "list", "ragged"})
CONTIGUITIES = frozenset({"contiguous", "strided"})
VIEWS = frozenset({"default", "offset", "transposed"})
PIPELINES = frozenset({"pointwise", "pack", "round_trip"})
SCALAR_OPERATIONS = frozenset({"all_reduce", "reduce", "broadcast"})
# Archived resolved cases used one key to describe form and stride.
ARCHIVED_LAYOUTS = {
    "contiguous": ("joined", "contiguous", "default"),
    "strided": ("joined", "strided", "default"),
    "offset": ("joined", "contiguous", "offset"),
    "transposed": ("joined", "strided", "transposed"),
}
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
    """Rank coordinates, with physical socket/die resolved at allocation time."""

    rank: int
    node: int
    socket: int | None
    die: int | None
    numa: int
    expected_host: str | None = None

    def __post_init__(self):
        for name in ("rank", "node", "numa"):
            _int(getattr(self, name), name)
        for name in ("socket", "die"):
            value = getattr(self, name)
            if value is not None:
                _int(value, name)
        if self.die is not None and self.socket is None:
            raise ValueError("a physical die ID requires its socket ID")
        if self.expected_host is not None and (
            not isinstance(self.expected_host, str) or not self.expected_host
        ):
            raise ValueError("expected_host must be a nonempty string")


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
    input_layout: str = "joined"
    output_layout: str = "joined"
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
    input_contiguity: str = "contiguous"
    output_contiguity: str = "contiguous"
    input_view: str = "default"
    output_view: str = "default"
    topology: str | None = None
    pipeline: str | None = None
    prepared_p2p: bool = False
    graph_submission: str = "async"

    def __post_init__(self):
        if not isinstance(self.id, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.id) is None:
            raise ValueError("id must be a nonempty case identifier")
        for side in ("input", "output"):
            form = f"{side}_layout"
            contiguity = f"{side}_contiguity"
            view = f"{side}_view"
            layout = getattr(self, form)
            if isinstance(layout, str) and layout in ARCHIVED_LAYOUTS:
                native_form, legacy_contiguity, legacy_view = ARCHIVED_LAYOUTS[layout]
                object.__setattr__(self, form, native_form)
                if legacy_contiguity != "contiguous":
                    object.__setattr__(self, contiguity, legacy_contiguity)
                if legacy_view != "default":
                    object.__setattr__(self, view, legacy_view)
        for name, options in (
            ("operation", OPERATIONS), ("dtype", DTYPE_BYTES), ("mode", MODES),
            ("input_layout", FORMS), ("output_layout", FORMS), ("ownership", OWNERSHIPS),
            ("input_contiguity", CONTIGUITIES), ("output_contiguity", CONTIGUITIES),
            ("input_view", VIEWS), ("output_view", VIEWS),
            ("input_pool", POOLS), ("output_pool", POOLS),
        ):
            _choice(getattr(self, name), name, options)
        if not isinstance(self.ranks, tuple) or not self.ranks:
            raise ValueError("ranks must be a nonempty tuple")
        numa_locations = {}
        node_hosts = {}
        for rank, placement in enumerate(self.ranks):
            if not isinstance(placement, RankPlacement) or rank != placement.rank:
                raise ValueError("ranks must be listed in contiguous group-rank order starting at zero")
            numa_key = (placement.node, placement.numa)
            die_key = (placement.socket, placement.die)
            if numa_locations.setdefault(numa_key, die_key) != die_key:
                raise ValueError(f"NUMA placement {numa_key} spans multiple dies")
            if node_hosts.setdefault(placement.node, placement.expected_host) != placement.expected_host:
                raise ValueError(f"logical node {placement.node} spans multiple hosts")
        if self.topology is not None:
            from .placement import parse_topology

            spec = parse_topology(self.topology)
            ordered = tuple((node, numa) for node in range(spec.nodes) for numa in spec.numas)
            if ordered != tuple((rank.node, rank.numa) for rank in self.ranks):
                raise ValueError(f"rank roster does not match topology {spec}")
            object.__setattr__(self, "topology", str(spec))
        _ints(self.shape, "shape")
        if self.operation in VARIABLE_GATHERS | EXPLICIT_TRANSFERS | {"barrier"}:
            if self.shape:
                raise ValueError(f"{self.operation} does not take a uniform shape")
        elif not self.shape and self.operation not in SCALAR_OPERATIONS:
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
        if self.pipeline is not None:
            _choice(self.pipeline, "pipeline", PIPELINES)
        _choice(self.graph_submission, "graph_submission", {"async", "blocking"})
        if type(self.prepared_p2p) is not bool or (self.prepared_p2p and self.operation != "p2p"):
            raise ValueError("prepared_p2p is a boolean for P2P only")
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
            if (src, dst) in seen and self.operation != "p2p":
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
        if self.pipeline == "round_trip" and self.operation not in {"all_to_all", "all_to_allv"}:
            raise ValueError("round_trip needs AllToAll or AllToAllV")
        if self.pipeline in {"pointwise", "pack"} and self.operation not in {
            "all_gather", "all_to_all", "all_to_allv"
        }:
            raise ValueError(f"{self.pipeline} pipeline needs AllGather or AllToAll")

    @property
    def not_applicable(self):
        """A valid matrix row with no meaning for this operation and buffer contract."""
        contiguity = (self.input_contiguity, self.output_contiguity)
        view = (self.input_view, self.output_view)
        forms = (self.input_layout, self.output_layout)
        if self.operation == "barrier" and (
            self.ownership != "private" or forms != ("joined", "joined")
            or view != ("default", "default") or contiguity != ("contiguous", "contiguous")
            or self.input_pool != "default" or self.output_pool != "default"
        ):
            return "barrier has no data buffers"
        if "ragged" in forms and self.operation not in VARIABLE_GATHERS | EXPLICIT_TRANSFERS:
            return "ragged form needs variable-sized operands"
        if "transposed" in view and len(self.shape) < 2:
            return "transposed view needs at least two uniform shard axes"
        if any(v == "transposed" and c != "strided" for v, c in zip(view, contiguity)):
            return "a transposed view requires the strided continuity axis"
        if "strided" in contiguity and not self.shape and self.operation in SCALAR_OPERATIONS:
            return "a scalar operand has no strided representation"
        if self.ownership == "inplace":
            if self.operation not in {"broadcast", "all_reduce", "reduce"}:
                return "this operation has no in-place contract"
            if (forms[0] != forms[1] or contiguity[0] != contiguity[1]
                    or view[0] != view[1] or self.input_pool != self.output_pool):
                return "an in-place output inherits its input form, strides, view and pool"
        if self.graph_submission == "blocking" and self.mode == "graph_overlap":
            return "graph overlap requires asynchronous submission"
        if self.pipeline is not None and self.mode not in {"eager_sync", "graph", "graph_pipeline"}:
            return "a pipeline requires eager_sync, graph or graph_pipeline"
        return None

    @property
    def world_size(self):
        return len(self.ranks)

    @property
    def bytes_per_element(self):
        return DTYPE_BYTES[self.dtype]

    @property
    def elements(self):
        return prod(self.shape) if self.shape or self.operation in SCALAR_OPERATIONS else 0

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
        # Source notes in historical receipts do not define a workload contract.
        values.pop("provenance", None)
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
