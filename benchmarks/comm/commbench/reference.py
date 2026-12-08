# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Logical test operands and reference values independent of tensor libraries."""

from dataclasses import dataclass
from math import prod

from .cases import SUM_OPERATIONS, VARIABLE_GATHERS


@dataclass(frozen=True)
class Shard:
    """Logical shape and the (source rank, destination rank) terms at each index.

    Destination -1 identifies one source shard that is reused by all readers.
    Multiple contributors mean an elementwise sum, with the same logical
    element offset in each contributor.
    """

    shape: tuple[int, ...]
    contributors: tuple[tuple[int, int], ...]
    edge_index: int | None = None

    @property
    def elements(self):
        return prod(self.shape)


def _check_rank(case, rank):
    if not 0 <= rank < case.world_size:
        raise ValueError(f"rank {rank} is outside {case.id}")


def _uniform(case, src, dst=-1):
    return Shard(case.shape, ((src, dst),))


def _ragged(case, src):
    return Shard((case.counts[src],), ((src, -1),))


def _edge_shards(case, rank, outgoing):
    side = 0 if outgoing else 1
    if case.operation == "p2p":
        return tuple(Shard((count,), ((src, dst),), index)
                     for index, (src, dst, count) in enumerate(case.transfers)
                     if (src, dst)[side] == rank)
    counts = {(src, dst): count for src, dst, count in case.transfers}
    pairs = ((rank, peer) if outgoing else (peer, rank) for peer in range(case.world_size))
    return tuple(Shard((counts.get((src, dst), 0),), ((src, dst),)) for src, dst in pairs)


def input_shards(case, rank):
    """Return ordered logical source shards owned by the rank."""
    _check_rank(case, rank)
    op = case.operation
    if op == "barrier":
        return ()
    if op in {"p2p", "all_to_allv"}:
        return _edge_shards(case, rank, outgoing=True)
    if op in VARIABLE_GATHERS:
        return (_ragged(case, rank),)
    if op == "broadcast" and rank != case.root:
        return ()
    if op == "scatter" and rank != case.root:
        return ()
    if op in {"scatter", "all_to_all", "reduce_scatter"}:
        return tuple(_uniform(case, rank, peer) for peer in range(case.world_size))
    return (_uniform(case, rank),)


def output_shards(case, rank):
    """Return ordered logical result shards.

    Adapters may pack a result into one tensor, expose a list of independent
    tensors, or provide read-only views if the ownership contract permits it.
    The source order is independent of that representation.
    """
    _check_rank(case, rank)
    op = case.operation
    peers = range(case.world_size)
    if op == "barrier":
        return ()
    if op in {"p2p", "all_to_allv"}:
        return _edge_shards(case, rank, outgoing=False)
    if op in VARIABLE_GATHERS:
        if op == "directed_gather" and rank not in case.receivers:
            return ()
        return tuple(_ragged(case, peer) for peer in peers)
    if op == "broadcast":
        return (_uniform(case, case.root),)
    if op == "scatter":
        return (_uniform(case, case.root, rank),)
    if op == "all_to_all":
        return tuple(_uniform(case, peer, rank) for peer in peers)
    if op in {"all_gather", "gather"}:
        return tuple(_uniform(case, peer) for peer in peers) if op == "all_gather" or rank == case.root else ()
    if op == "reduce" and rank != case.root:
        return ()
    dst = rank if op == "reduce_scatter" else -1
    return (Shard(case.shape, tuple((peer, dst) for peer in peers)),)


def pattern_offset_term(offset):
    """Return the part of the marker shared by every shard at a logical offset."""
    return (offset // 101) * 53 + (offset // 997) * 7


def pattern(case, src, dst, offset, iteration, *, offset_term=None):
    """Generate an exact deterministic integer marker at one or many logical offsets.

    The arithmetic also works on integer tensor/array offsets. Varying by
    logical offset, iteration and both endpoints detects stale data, wrong
    pieces and rank-order errors. Reduction terms are kept small to exercise
    exact accumulation for the usual BF16/u8 rank counts.
    """
    tag = 13 * src + 19 * (dst + 1) + 31 * iteration + 37 * case.seed
    if offset_term is None:
        offset_term = pattern_offset_term(offset)
    value = tag + (29 + src % 11) * offset + offset_term
    amplitude = max(1, min(7, 128 // case.world_size)) if case.operation in SUM_OPERATIONS else 101
    return value % amplitude + 1


def normalize_sum(case, value):
    """Normalize an integer accumulator to the declared output integer domain."""
    return value % 256 if case.dtype == "u8" else value


def expected_values(case, shard, offset, iteration, *, offset_term=None):
    """Evaluate a logical result without reading the measured implementation."""
    if shard.edge_index is not None:
        iteration += 3 * shard.edge_index
    if offset_term is None:
        offset_term = pattern_offset_term(offset)
    terms = (pattern(case, src, dst, offset, iteration, offset_term=offset_term)
             for src, dst in shard.contributors)
    first = next(terms, 0)
    value = sum(terms, first)
    return normalize_sum(case, value) if case.operation in SUM_OPERATIONS else value
