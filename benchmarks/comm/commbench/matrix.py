# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Expand TOML workload contracts across independent launch and buffer axes."""

from dataclasses import replace
from fnmatch import fnmatchcase
from itertools import product
from pathlib import Path
import tomllib

from .cases import Case, Compute, load_cases
from .placement import TopologySpec, expand_topology, load_placements, parse_topology

TIERS = ("smoke", "matrix", "sweep", "workloads")
SUITE_SCHEMA = "commbench.suite/1"
WORKLOAD_SCHEMA = "commbench.workloads/1"
DEFAULT_SUITE = Path(__file__).with_name("fixtures") / "suite.toml"
DEFAULT_WORKLOADS = Path(__file__).with_name("fixtures") / "workloads.toml"


def _document(path, schema, required, optional=()):
    with Path(path).open("rb") as stream:
        doc = tomllib.load(stream)
    keys = set(doc)
    keys.discard("schema")
    if doc.get("schema") != schema or not set(required) <= keys <= set(required) | set(optional):
        raise ValueError(f"{path}: expected a {schema} TOML document")
    return doc


def _list(value, label, *, empty=False):
    if not isinstance(value, list) or (not value and not empty):
        raise ValueError(f"{label} must be {'a' if empty else 'a nonempty'} list")
    return value


def _suite_profile(suite, name):
    profiles = suite["profiles"]
    if name not in profiles:
        raise ValueError(f"unknown benchmark profile {name!r}: choose from {', '.join(sorted(profiles))}")
    profile = profiles[name]
    if not isinstance(profile, dict) or not profile.keys() <= {
        "topologies", "groups", "tiers", "openmp_affinity", "openmp_wait_policy",
    }:
        raise ValueError("invalid benchmark suite profile")
    if profile.get("openmp_affinity", "inherit") not in ("inherit", "compute"):
        raise ValueError("openmp_affinity must be 'inherit' or 'compute'")
    if profile.get("openmp_wait_policy", "inherit") not in ("inherit", "passive", "active"):
        raise ValueError("openmp_wait_policy must be 'inherit', 'passive' or 'active'")
    return profile


def _topologies(profile, sources):
    selections = [parse_topology(value) for value in _list(profile.get("topologies", []),
                                                          "topologies", empty=True)]
    for group in _list(profile.get("groups", []), "topology groups", empty=True):
        if not isinstance(group, dict) or set(group) not in (
            {"nodes", "dense"}, {"nodes", "numa_sets"}, {"nodes", "sparse"}
        ):
            raise ValueError("each topology group needs nodes and one of dense, sparse or numa_sets")
        nodes = _list(group["nodes"], "node counts")
        if "dense" in group:
            counts = _list(group["dense"], "dense rank counts")
            if any(type(count) is not int or count < 1 for count in counts):
                raise ValueError("dense rank counts must be positive integers")
            numas = [tuple(range(count)) for count in counts]
        else:
            if "numa_sets" in group:
                name = group["numa_sets"]
                if not isinstance(name, str) or name not in sources:
                    raise ValueError(f"unknown NUMA set table {name!r}")
                raw = sources[name]
            else:
                raw = group["sparse"]
            numas = [tuple(_list(n, "NUMA set")) for n in _list(raw, "sparse NUMA sets")]
        selections.extend(TopologySpec(count, ids) for count in nodes for ids in numas)
    if not selections:
        raise ValueError("topology profile has no topology")
    return tuple(dict.fromkeys(selections))


def suite_topologies(path=DEFAULT_SUITE, profile="local"):
    """Return the deduplicated exact topology order of one data-only suite profile."""
    suite = _document(path, SUITE_SCHEMA, {"profiles"}, {"numa_sets", "workloads"})
    return _topologies(_suite_profile(suite, profile), suite.get("numa_sets", {}))


def suite_openmp(path=None, profile="local"):
    """Return the affinity and wait policies for a profile or exact cases."""
    if profile is None:
        return "inherit", "inherit"
    suite = _document(path or DEFAULT_SUITE, SUITE_SCHEMA, {"profiles"}, {"numa_sets", "workloads"})
    selected = _suite_profile(suite, profile)
    return selected.get("openmp_affinity", "inherit"), selected.get("openmp_wait_policy", "inherit")


def _edge_recipe(recipe, world):
    if not isinstance(recipe, dict) or not {"pattern", "elements"} <= recipe.keys() <= {
        "pattern", "elements", "reverse", "fields"
    }:
        raise ValueError("edge recipe requires pattern and elements")
    pattern, count = recipe["pattern"], recipe["elements"]
    reverse = recipe.get("reverse", False)
    fields = tuple(_list(recipe.get("fields", [count]), "edge field sizes"))
    if (type(count) is not int or count < 0 or type(reverse) is not bool
            or any(type(width) is not int or width < 0 for width in fields)):
        raise ValueError("invalid edge recipe size or reverse flag")
    if pattern == "ring":
        edges = ((rank, (rank + 1) % world, width) for rank in range(world) for width in fields)
    elif pattern == "fan_in":
        edges = ((rank, 0, width) for rank in range(1, world) for width in fields)
    elif pattern == "fan_out":
        edges = ((0, rank, width) for rank in range(1, world) for width in fields)
    elif pattern == "duplex":
        edges = [(0, world - 1, width) for width in fields] + [(world - 1, 0, width) for width in fields]
    elif pattern == "skewed":
        if "fields" in recipe:
            raise ValueError("skewed all-to-all has one contribution per source and destination")
        # Deterministic expert load with hot destinations, idle senders and nonuniform edges.
        edges = ((src, dst, count * (11 if dst == 0 else 1 + (src + dst) % 3))
                 for src in range(world) if src == 0 or src % 5
                 for dst in range(world) if dst == 0 or (2 * src + dst) % 4 == 0)
    else:
        raise ValueError(f"unknown transfer recipe pattern {pattern!r}")
    return tuple((dst, src, size) if reverse else (src, dst, size) for src, dst, size in edges)


def _workload_cases(item, spec, ranks):
    item = dict(item)
    label = item.pop("id")
    item.pop("tiers")
    fixed = item.pop("topologies", None)
    world_sizes = item.pop("world_sizes", None)
    minimum = item.pop("min_ranks", 1)
    if type(minimum) is not int or minimum <= 0:
        raise ValueError("min_ranks must be positive")
    if fixed is not None and spec not in map(parse_topology, _list(fixed, "workload topologies")):
        return
    if spec.world_size < minimum or (world_sizes is not None and spec.world_size not in world_sizes):
        return
    size_table = item.pop("shape_by_world", None)
    if size_table is not None:
        if "shape" in item:
            raise ValueError(f"{label}: choose shape or shape_by_world")
        if str(spec.world_size) not in size_table:
            return
        item["shape"] = size_table[str(spec.world_size)]
    pattern = item.pop("rank_counts_pattern", None)
    if pattern is not None:
        if "counts" in item:
            raise ValueError(f"{label}: choose counts or rank_counts_pattern")
        pattern = _list(pattern, "rank counts pattern")
        item["counts"] = tuple(pattern[rank % len(pattern)] for rank in range(spec.world_size))
    group = item.pop("receiver_rule", None)
    if group is not None:
        if "receivers" in item or group not in ("leader", "ends"):
            raise ValueError(f"{label}: invalid receiver_rule")
        item["receivers"] = (0,) if group == "leader" or spec.world_size == 1 else (0, spec.world_size - 1)
    edges = item.pop("edge_recipe", None)
    if edges is not None:
        if "transfers" in item:
            raise ValueError(f"{label}: choose transfers or edge_recipe")
        item["transfers"] = _edge_recipe(edges, spec.world_size)
    modes = item.pop("modes", None)
    variants = item.pop("continuity_matrix", False)
    if type(variants) is not bool:
        raise ValueError(f"{label}: continuity_matrix must be boolean")
    if modes is not None and "mode" in item:
        raise ValueError(f"{label}: choose a mode or modes")
    if variants and {"input_contiguity", "output_contiguity"} & item.keys():
        raise ValueError(f"{label}: continuity_matrix cannot override a fixed layout")
    modes = _list(modes, "workload modes") if modes is not None else [item.pop("mode", "eager_sync")]
    sides = ("contiguous", "strided")
    contiguities = tuple(product(sides, repeat=2)) if variants else (
        (item.pop("input_contiguity", "contiguous"), item.pop("output_contiguity", "contiguous")),
    )
    if len(set(modes)) != len(modes):
        raise ValueError(f"{label}: duplicate mode")
    for key in ("shape", "counts", "receivers"):
        if key in item:
            item[key] = tuple(item[key])
    if "transfers" in item:
        item["transfers"] = tuple(tuple(row) for row in item["transfers"])
    if "compute" in item:
        item["compute"] = Compute(**item["compute"])
    for mode, (source, output) in product(modes, contiguities):
        suffix = f"{source[0]}{output[0]}"
        yield Case(f"{label}.{spec.id}.{mode}.{suffix}", ranks=ranks, mode=mode, topology=str(spec),
                   input_contiguity=source, output_contiguity=output, **item)


def catalog(tier=None, *, suite=None, profile=None, topology=None, placement=None):
    """Render workload/placement combinations without importing any execution engine."""
    path = Path(suite) if suite is not None else DEFAULT_SUITE
    doc = _document(path, SUITE_SCHEMA, {"profiles"}, {"numa_sets", "workloads"})
    if tier is not None and tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}: choose from {', '.join(TIERS)}")
    if isinstance(topology, str):
        topology = [topology]
    exact = tuple(dict.fromkeys(map(parse_topology, topology))) if topology else None
    selected_profile = None
    if profile is not None or exact is None:
        name = profile or "local"
        selected_profile = _suite_profile(doc, name)
        profile_topologies = _topologies(selected_profile, doc.get("numa_sets", {}))
        if exact is None:
            exact = profile_topologies
        elif not set(exact) <= set(profile_topologies):
            raise ValueError(f"requested topology is outside profile {name!r}")
    source = doc.get("workloads")
    if isinstance(source, list):
        workloads = source
    else:
        if source is not None and not isinstance(source, str):
            raise ValueError("suite workloads must be a path or an inline list")
        workload_path = path.parent / source if source is not None else DEFAULT_WORKLOADS
        workloads = _document(workload_path, WORKLOAD_SCHEMA, {"workloads"})["workloads"]
    wanted = {tier} if tier is not None else set(
        selected_profile.get("tiers", TIERS) if selected_profile is not None else TIERS
    )
    if not wanted <= set(TIERS):
        raise ValueError("profile contains an unknown workload tier")
    rows = []
    ids = set()
    selected_workloads = []
    for item in _list(workloads, "workloads"):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or "operation" not in item:
            raise ValueError("each workload needs an ID and operation")
        name, tiers = item["id"], set(_list(item.get("tiers"), "workload tiers"))
        if not tiers <= set(TIERS) or name in ids:
            raise ValueError(f"unknown tier or duplicate workload {name!r}")
        ids.add(name)
        if wanted & tiers:
            selected_workloads.append(item)
    for spec in exact:
        ranks = expand_topology(spec, placement)
        for item in selected_workloads:
            try:
                rows.extend(_workload_cases(item, spec, ranks))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid workload {item['id']!r}: {exc}") from exc
    return tuple(rows)


def select_cases(*, names=None, tier=None, manifest=None, suite=None, profile=None, topology=None, placements=None):
    """Select resolved manifest rows or expand a suite and filter case IDs."""
    placement = load_placements(placements) if placements is not None else None
    if manifest is not None:
        if any(item is not None for item in (tier, suite, profile)):
            raise ValueError("select an explicit manifest or a workload suite")
        cases = load_cases(manifest)
        if topology is not None:
            if isinstance(topology, str):
                topology = [topology]
            selected = {str(parse_topology(value)) for value in topology}
            cases = tuple(case for case in cases if case.topology in selected)
        if placement is not None:
            bound = []
            for case in cases:
                if case.topology is None:
                    raise ValueError("only exact topology manifest rows accept a placement inventory")
                resolved = expand_topology(parse_topology(case.topology), placement)
                for prior, actual in zip(case.ranks, resolved, strict=True):
                    for field in ("socket", "die", "expected_host"):
                        value = getattr(prior, field)
                        if value is not None and value != getattr(actual, field):
                            raise ValueError(f"placement inventory contradicts manifest case {case.id!r}")
                bound.append(replace(case, ranks=resolved))
            cases = tuple(bound)
    else:
        implicit = tier or (None if names or profile or suite else "smoke")
        cases = catalog(implicit, suite=suite, profile=profile, topology=topology, placement=placement)
    if not names:
        return cases
    if isinstance(names, str):
        names = (names,)
    selected = {}
    for pattern in names:
        matches = [case for case in cases if fnmatchcase(case.id, pattern)]
        if not matches:
            raise ValueError(f"no benchmark case matches {pattern!r}")
        for case in matches:
            selected.setdefault(case.id, case)
    return tuple(selected.values())


def configure_selection(parser):
    parser.add_argument("--case", dest="names", action="append", metavar="ID",
                        help="case ID or pattern, repeatable")
    parser.add_argument("--tier", choices=TIERS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="resolved JSON or TOML case manifest")
    source.add_argument("--suite", type=Path, help="TOML workload and topology selection")
    parser.add_argument("--profile", help="profile defined by the suite")
    parser.add_argument("--topology", action="append", metavar="LAYOUT",
                        help="exact NUMA topology, repeatable; e.g. 2x4r or '2x{0,4,8,12}'")
    parser.add_argument("--placements", type=Path, help="observed physical NUMA inventory in node order")


def selected_from_args(args):
    return select_cases(**{name: getattr(args, name, None) for name in (
        "names", "tier", "manifest", "suite", "profile", "topology", "placements"
    )})
