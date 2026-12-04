# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Curated smoke, interaction, size-sweep and workload case catalogs."""

from dataclasses import replace
from fnmatch import fnmatchcase

from .cases import Case, Compute, RankPlacement, load_cases


TIERS = ("smoke", "matrix", "sweep", "af3")


def placements(*domains_by_node):
    """Construct logical LX2-style rank coordinates from ordered node-local NUMA IDs."""
    rows = []
    for node, domains in enumerate(domains_by_node):
        for numa in domains:
            rows.append(RankPlacement(len(rows), node, numa // 8, (numa % 8) // 4, numa))
    return tuple(rows)


SPREAD4 = (0, 8, 4, 12)
SPREAD8 = (0, 8, 2, 10, 4, 12, 6, 14)
PLACEMENTS = {
    "1r": placements((0,)),
    "2r-same-numa": placements((0, 0)),
    "2r-same-die": placements((0, 2)),
    "2r-cross-die": placements((0, 4)),
    "2r-cross-socket": placements((0, 8)),
    "2r-cross-node": placements((0,), (0,)),
    "4r": placements(SPREAD4),
    "8r": placements(SPREAD8),
    "16r": placements(tuple(range(16))),
    "2x2r": placements((0, 8), (0, 8)),
    "2x4r": placements(SPREAD4, SPREAD4),
    "2x8r": placements(SPREAD8, SPREAD8),
    "3x2r": placements((0, 8), (0, 8), (0, 8)),
    "3plus1r": placements((0, 8, 4), (12,)),
    "2x2r-interleaved": (
        RankPlacement(0, 0, 0, 0, 0),
        RankPlacement(1, 1, 0, 0, 0),
        RankPlacement(2, 0, 1, 0, 8),
        RankPlacement(3, 1, 1, 0, 8),
    ),
}


def _case(id, op, topology="2r-same-die", shape=(256,), **options):
    return Case(id, op, PLACEMENTS[topology], shape, **options)


def _smoke():
    return (
        _case("barrier-1r", "barrier", "1r", ()),
        _case("barrier-2r", "barrier", shape=()),
        _case("p2p-one-way-2r", "p2p", shape=(), transfers=((0, 1, 256),), mode="eager_async"),
        _case("broadcast-2r", "broadcast", root=1, ownership="inplace"),
        _case("gather-2r", "gather", root=1, output_layout="list"),
        _case("scatter-2r", "scatter", input_layout="list"),
        _case("allgather-2r-eager", "all_gather"),
        _case("allgather-2r-graph", "all_gather", mode="graph"),
        _case("allgather-2r-pipeline", "all_gather", shape=(16, 1, 64), dtype="bf16",
              axis=1, mode="graph_pipeline"),
        _case("allgatherv-empty-rank", "all_gatherv", "4r", (), counts=(19, 0, 1024, 27),
              input_layout="ragged", output_layout="list"),
        _case("directed-gather-4r", "directed_gather", "4r", (), counts=(19, 0, 1024, 27),
              receivers=(1, 3), output_layout="ragged"),
        _case("alltoall-2r-graph", "all_to_all", mode="graph"),
        _case("alltoallv-asymmetric", "all_to_allv", "4r", (),
              transfers=((0, 0, 7), (0, 1, 257), (0, 2, 1), (2, 0, 5), (2, 3, 16)),
              input_layout="ragged", output_layout="ragged"),
        _case("reduce-2r", "reduce", dtype="i32", root=1),
        _case("allreduce-2r", "all_reduce", dtype="fp32"),
        _case("allreduce-2r-inplace", "all_reduce", dtype="i32", ownership="inplace", mode="eager_async"),
        _case("reducescatter-2r", "reduce_scatter", dtype="bf16"),
    )


def _matrix():
    # Communication operation families are covered by smoke. Cross the
    # sensitive AllGather dimensions and vary topology and payload on both
    # dominant data-movement operations without a full Cartesian product.
    layout_cases = (
        ("contiguous", "contiguous"), ("list", "list"), ("contiguous", "list"),
        ("strided", "contiguous"), ("contiguous", "strided"),
        ("transposed", "transposed"), ("offset", "offset"),
    )
    for layout_in, layout_out in layout_cases:
        for topology in ("2r-same-die", "2x2r"):
            for mode in ("eager_sync", "graph"):
                yield _case(f"allgather-{layout_in}-{layout_out}-{topology}-{mode}", "all_gather",
                            topology, (16, 9), dtype="i32", input_layout=layout_in,
                            output_layout=layout_out, mode=mode)
    for topo in PLACEMENTS:
        for op in ("all_gather", "all_to_all"):
            for mode in ("eager_async", "graph"):
                yield _case(f"{op}-{topo}-{mode}", op, topo, (33,), mode=mode)
    for topology in ("2r-same-die", "2x2r"):
        for dtype in ("fp16", "bf16"):
            for mode in ("eager_async", "graph"):
                yield _case(f"allreduce-{dtype}-{topology}-{mode}", "all_reduce", topology,
                            (65537,), dtype=dtype, mode=mode)
    for pool in ("ddr", "hbm"):
        for topology in ("2r-cross-die", "2x2r"):
            for mode in ("eager_sync", "graph_pipeline"):
                yield _case(f"gather-pool-{pool}-{topology}-{mode}", "all_gather", topology,
                            (8192,), input_pool=pool, output_pool=pool, mode=mode)
    for kind in ("cpu", "memory"):
        for op in ("all_gather", "all_to_all"):
            for mode in ("eager_compute", "graph_overlap"):
                yield _case(f"{op}-{mode}-{kind}", op, "2r-cross-socket", (131072,),
                            mode=mode, compute=Compute(kind, 65536, 4))
    for depth in (2, 4, 8):
        for mode in ("eager_async", "eager_progress", "graph_pipeline"):
            yield _case(f"allgather-{mode}-depth{depth}", "all_gather", "2x2r", (4096,),
                        mode=mode, queue_depth=depth)
    yield _case("allgather-shared-output", "all_gather", "4r", (4096,),
                ownership="read_only_shared", mode="graph_pipeline")
    yield _case("p2p-duplex", "p2p", "2r-cross-node", (),
                transfers=((0, 1, 131072), (1, 0, 131072)), mode="eager_async", queue_depth=4)
    yield _case("p2p-ring", "p2p", "2x2r-interleaved", (),
                transfers=tuple((src, (src + 1) % 4, 4103) for src in range(4)), mode="graph")
    yield _case("p2p-fan-out", "p2p", "3plus1r", (),
                transfers=((0, 1, 64), (0, 2, 65), (0, 3, 66)), mode="eager_progress")
    yield _case("p2p-fan-in", "p2p", "2x4r", (),
                transfers=tuple((src, 0, 8192) for src in range(1, 8)), mode="eager_async")


def _sweep():
    sizes = (0, 1, 31, 128, 1024, 4095, 4096, 4097, 16 << 10,
             64 << 10, 256 << 10, (256 << 10) + 1, 1 << 20, 4 << 20, 16 << 20, 32 << 20)
    for topo in ("2r-same-numa", "2r-cross-die", "2r-cross-socket", "2r-cross-node", "2x8r"):
        for size in sizes:
            for mode in ("eager_sync", "graph"):
                yield _case(f"allgather-{topo}-{size}B-{mode}", "all_gather", topo, (size,), mode=mode)
    for topo in ("2r-cross-die", "2x8r"):
        for size in (0, 64, 4097, 64 << 10, 1 << 20, 4 << 20):
            yield _case(f"alltoall-{topo}-{size}B-graph", "all_to_all", topo, (size,), mode="graph")
            yield _case(f"p2p-{topo}-{size}B", "p2p", topo, (), mode="eager_progress",
                        transfers=((0, len(PLACEMENTS[topo]) - 1, size),))


def _af3():
    grid = _case("af3-740-grid", "all_gather", "2x8r", (48, 1, 4, 768), dtype="bf16",
                 axis=0, mode="graph_pipeline",
                 provenance="AF3 740aa bucket-768 Grid projection→AllGather shard geometry; "
                            "generic benchmark producer and consumer. Native-stage job 2370527.")
    yield grid
    for mode, suffix in (("graph", "graph"), ("eager_sync", "eager")):
        yield replace(grid, id=f"{grid.id}-{suffix}", mode=mode,
                      provenance="AF3 740aa bucket-768 Grid shard geometry, external input replay.")
    for model, bucket, topo, channels, rows in (
        ("t1044", 2560, "2x8r", 8, 160),
        ("dmd", 4096, "2x4r", 16, 512),
    ):
        stage = _case(f"af3-{model}-triangle-front", "all_to_all", topo, (2, channels, rows, bucket),
                      dtype="bf16", mode="graph",
                      provenance=f"AF3 bucket-{bucket} triangle-front AllToAll shard geometry; "
                                 "only the communication operation is replayed.")
        yield stage
        yield replace(stage, id=f"{stage.id}-eager", mode="eager_sync")
    yield _case("af3-t1044-grid-graph", "all_gather", "2x8r", (160, 1, 4, 2560),
                dtype="bf16", axis=0, mode="graph",
                provenance="AF3 T1044 bucket-2560 Grid shard geometry, external input replay.")


def catalog(tier=None):
    """Return one tier, or the whole stable catalog for explicit selection."""
    tiers = {"smoke": _smoke, "matrix": _matrix, "sweep": _sweep, "af3": _af3}
    if tier is not None:
        if tier not in tiers:
            raise ValueError(f"unknown tier {tier!r}: choose from {', '.join(tiers)}")
        return tuple(tiers[tier]())
    return tuple(case for produce in tiers.values() for case in produce())


def select_cases(*, names=None, tier=None, manifest=None):
    """Select a tier or manifest and narrow it by case ID or shell-style pattern."""
    if manifest is not None and tier is not None:
        raise ValueError("select either a tier or a custom manifest")
    cases = load_cases(manifest) if manifest is not None else catalog(tier or (None if names else "smoke"))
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
