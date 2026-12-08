# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Resolve requested node-local NUMA IDs without inventing hardware coordinates."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .cases import RankPlacement

PLACEMENTS_SCHEMA = "commbench.placements/1"


@dataclass(frozen=True)
class TopologySpec:
    """Node-major roster with the same ordered, physical NUMA IDs on each node."""

    nodes: int
    numas: tuple[int, ...]

    def __post_init__(self):
        if type(self.nodes) is not int or self.nodes <= 0:
            raise ValueError("topology node count must be positive")
        if not isinstance(self.numas, tuple) or not self.numas:
            raise ValueError("topology needs a nonempty NUMA tuple")
        if any(type(numa) is not int or numa < 0 for numa in self.numas):
            raise ValueError("topology NUMA IDs must be nonnegative integers")
        if any(a >= b for a, b in zip(self.numas, self.numas[1:])):
            raise ValueError("topology NUMA IDs must be strictly increasing")

    @property
    def world_size(self):
        return self.nodes * len(self.numas)

    @property
    def id(self):
        label = str(self)
        if "{" in label:
            label = label.replace("{", "numa-").replace(",", "-").replace("}", "")
        return label

    def __str__(self):
        prefix = f"{self.nodes}x" if self.nodes != 1 else ""
        if self.numas == tuple(range(len(self.numas))):
            return f"{prefix}{len(self.numas)}r"
        return f"{prefix}{{{','.join(map(str, self.numas))}}}"


def parse_topology(value):
    """Parse Br, AxBr, {b1,...,br}, or Ax{b1,...,br}; normalize equivalent spellings."""
    if not isinstance(value, str):
        raise ValueError("topology must be a string")
    match = re.fullmatch(r"(?:(\d+)\s*x\s*)?(?:(\d+)r|\{\s*(\d+(?:\s*,\s*\d+)*)\s*\})",
                         value.strip())
    if match is None:
        raise ValueError(f"invalid topology {value!r}: expected AxBr or Ax{{NUMA,...}}")
    nodes = int(match[1]) if match[1] is not None else 1
    numas = (tuple(range(int(match[2]))) if match[2] is not None
              else tuple(map(int, match[3].split(","))))
    return TopologySpec(nodes, numas)


@dataclass(frozen=True)
class NodePlacement:
    host: str
    numas: dict[int, tuple[int, int]]


def load_placements(path):
    """Load node inventory in launcher order. No CPU-to-NUMA arithmetic is used."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(doc, dict) or doc.keys() != {"schema", "nodes"}
            or doc["schema"] != PLACEMENTS_SCHEMA
            or not isinstance(doc["nodes"], list) or not doc["nodes"]):
        raise ValueError(f"{path}: expected a {PLACEMENTS_SCHEMA} node inventory")
    nodes = []
    hosts = set()
    for row in doc["nodes"]:
        if (not isinstance(row, dict) or row.keys() != {"host", "numas"}
                or not isinstance(row["host"], str) or not row["host"]
                or row["host"] in hosts or not isinstance(row["numas"], dict)):
            raise ValueError(f"{path}: invalid or duplicate placement hostname")
        hosts.add(row["host"])
        coordinates = {}
        for key, values in row["numas"].items():
            if (re.fullmatch(r"0|[1-9][0-9]*", key) is None
                    or not isinstance(values, dict) or values.keys() != {"socket", "die"}
                    or any(type(value) is not int or value < 0 for value in values.values())):
                raise ValueError(f"{path}: invalid NUMA coordinates for {row['host']}:{key}")
            coordinates[int(key)] = (values["socket"], values["die"])
        nodes.append(NodePlacement(row["host"], coordinates))
    return tuple(nodes)


def expand_topology(spec, placements=None):
    if placements is not None and len(placements) != spec.nodes:
        raise ValueError(f"{spec} needs {spec.nodes} ordered node placements, got {len(placements)}")
    ranks = []
    for node in range(spec.nodes):
        allocation = placements[node] if placements is not None else None
        for numa in spec.numas:
            if allocation is None:
                socket, die, host = None, None, None
            else:
                if numa not in allocation.numas:
                    raise ValueError(f"{spec} requests absent NUMA {numa} on {allocation.host}")
                socket, die = allocation.numas[numa]
                host = allocation.host
            ranks.append(RankPlacement(len(ranks), node, socket, die, numa, host))
    return tuple(ranks)
