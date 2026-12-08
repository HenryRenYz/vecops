# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

"""Exclusive-resource calendar scheduling and witness replay."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import heapq
import math
from time import monotonic


@dataclass(frozen=True)
class _Reservation:
    name: str
    offset: int
    duration: int
    category: str = "transport"


@dataclass(frozen=True)
class _Route:
    method: str
    elapsed: int
    uses: tuple[_Reservation, ...] = ()


@dataclass(frozen=True)
class _Task:
    kind: str
    name: str
    dependencies: tuple[int, ...]
    routes: tuple[_Route, ...]
    source: int | None = None
    target: int | None = None
    size: int = 0


@dataclass(frozen=True)
class _Placement:
    task: int
    route: _Route
    start: int

    @property
    def end(self) -> int:
        return self.start + self.route.elapsed


def _earliest(route: _Route, earliest: int, calendars: dict[str, list[tuple[int, int]]]) -> int:
    """Find the first offset whose every reserved interval fits its calendar."""
    while True:
        shifted = earliest
        for use in route.uses:
            begin = earliest + use.offset
            end = begin + use.duration
            blocks = calendars.get(use.name, ())
            index = bisect_right(blocks, (begin, math.inf))
            if index and blocks[index - 1][1] > begin:
                shifted = max(shifted, blocks[index - 1][1] - use.offset)
            elif index < len(blocks) and blocks[index][0] < end:
                shifted = max(shifted, blocks[index][1] - use.offset)
        if shifted == earliest:
            return earliest
        earliest = shifted


def _reserve(placement: _Placement, calendars: dict[str, list[tuple[int, int]]]) -> None:
    for use in placement.route.uses:
        start = placement.start + use.offset
        end = start + use.duration
        blocks = calendars.setdefault(use.name, [])
        index = bisect_left(blocks, (start, end))
        if index and blocks[index - 1][1] == start:
            index -= 1
            start = blocks.pop(index)[0]
        if index < len(blocks) and blocks[index][0] == end:
            end = blocks.pop(index)[1]
        blocks.insert(index, (start, end))


def _tail_lengths(tasks: list[_Task]) -> list[int]:
    """Optimistic service critical chain; conflicts and route selection are relaxed."""
    remaining = [0] * len(tasks)
    for index in reversed(range(len(tasks))):
        elapsed = min(route.elapsed for route in tasks[index].routes)
        remaining[index] += elapsed
        for predecessor in tasks[index].dependencies:
            remaining[predecessor] = max(remaining[predecessor], remaining[index])
    return remaining


def _ready_order(tasks: list[_Task], priority: tuple[int, ...]) -> tuple[int, ...]:
    successors = [[] for _ in tasks]
    waiting = [len(task.dependencies) for task in tasks]
    for index, task in enumerate(tasks):
        for predecessor in task.dependencies:
            successors[predecessor].append(index)
    ready = [(priority[index], index) for index, count in enumerate(waiting) if not count]
    heapq.heapify(ready)
    order = []
    while ready:
        _, index = heapq.heappop(ready)
        order.append(index)
        for successor in successors[index]:
            waiting[successor] -= 1
            if not waiting[successor]:
                heapq.heappush(ready, (priority[successor], successor))
    if len(order) != len(tasks):
        raise AssertionError("oracle created cyclic base tasks")
    return tuple(order)


def _seed(tasks: list[_Task], deadline: float) -> tuple[_Placement, ...] | None:
    """Build a feasible seed with the tails of exclusive resource calendars."""
    placement = []
    tails: dict[str, int] = {}
    for index, task in enumerate(tasks):
        if monotonic() >= deadline:
            return None
        release = max((placement[dep].end for dep in task.dependencies), default=0)
        winner = None
        for route in task.routes:
            earliest = max((tails.get(use.name, 0) - use.offset for use in route.uses), default=0)
            current = _Placement(index, route, max(release, earliest))
            if winner is None or (current.end, current.start) < (winner.end, winner.start):
                winner = current
        if winner is None:
            raise AssertionError("a task has no modeled path")
        placement.append(winner)
        for use in winner.route.uses:
            tails[use.name] = max(tails.get(use.name, 0), winner.start + use.offset + use.duration)
    return tuple(placement)


def _greedy(tasks: list[_Task], order: tuple[int, ...],
            deadline: float) -> tuple[_Placement, ...] | None:
    placed: dict[int, _Placement] = {}
    calendars: dict[str, list[tuple[int, int]]] = {}
    for index in order:
        if monotonic() >= deadline:
            return None
        task = tasks[index]
        release = max((placed[dep].end for dep in task.dependencies), default=0)
        winner = None
        for route in task.routes:
            start = _earliest(route, release, calendars)
            placement = _Placement(index, route, start)
            if winner is None or (placement.end, placement.start) < (winner.end, winner.start):
                winner = placement
        if winner is None:
            raise AssertionError("a task has no modeled path")
        placed[index] = winner
        _reserve(winner, calendars)
    return tuple(placed[index] for index in order)


def _wall(schedule: tuple[_Placement, ...]) -> int:
    return max((placement.end for placement in schedule), default=0)


def _refine(tasks: list[_Task], incumbent: tuple[_Placement, ...],
            budget: int, deadline: float) -> tuple[tuple[_Placement, ...], int, str | None]:
    """Budgeted branch and bound over launch order and admissible routes.

    Calendar insertion enables deliberate waiting: a task prioritized first
    can reserve a future interval for a newly released dependency, while
    tasks explored subsequently can still occupy earlier available slots.
    Branch coverage is only claimed for the explicit recipe and route set.
    """
    visited = 0
    limit = None
    best = incumbent
    best_wall = _wall(best)
    tail = _tail_lengths(tasks)
    all_tasks = frozenset(range(len(tasks)))

    def visit(done, calendars, pending, upper):
        nonlocal visited, limit, best, best_wall
        if monotonic() >= deadline:
            limit = "time-budget"
            return
        if visited >= budget:
            limit = "state-budget"
            return
        visited += 1
        if not pending:
            best = tuple(done.values())
            best_wall = upper
            return
        ready = sorted((index for index in pending
                        if all(pred in done for pred in tasks[index].dependencies)),
                       key=lambda index: (-tail[index], index))
        for index in ready:
            task = tasks[index]
            release = max((done[pred].end for pred in task.dependencies), default=0)
            if max(upper, release + tail[index]) >= best_wall:
                continue
            options = []
            for route in task.routes:
                current = _Placement(index, route, _earliest(route, release, calendars))
                # The fastest successor chain used in tail does not include
                # other scheduled work and is safe as a branch-local bound.
                if max(upper, current.end) < best_wall:
                    options.append(current)
            for placement in sorted(options, key=lambda option: option.end):
                # Inserting another task may improve idle utilization but
                # cannot shift an existing reservation to an earlier time.
                copied = {name: intervals[:] for name, intervals in calendars.items()}
                _reserve(placement, copied)
                done[index] = placement
                visit(done, copied, pending - {index}, max(upper, placement.end))
                del done[index]
                if limit:
                    return

    visit({}, {}, all_tasks, 0)
    return best, visited, limit


def _as_schedule(tasks: list[_Task], schedule: tuple[_Placement, ...]) -> list[dict]:
    result = []
    for item in sorted(schedule, key=lambda placement: placement.task):
        task = tasks[item.task]
        result.append(dict(
            id=item.task, kind=task.kind, name=task.name, method=item.route.method,
            source=task.source, target=task.target, bytes=task.size,
            dependencies=list(task.dependencies), start_ns=item.start, end_ns=item.end,
            reservations=[
                dict(resource=part.name, start_ns=item.start + part.offset,
                     end_ns=item.start + part.offset + part.duration, category=part.category)
                for part in item.route.uses
            ],
        ))
    return result


def verify_schedule(schedule: list[dict]) -> None:
    """Replay the receipt and reject overlaps, cycles and broken release dependencies."""
    lookup = {step["id"]: step for step in schedule}
    if sorted(lookup) != list(range(len(schedule))):
        raise ValueError("schedule must contain contiguous task IDs exactly once")
    floor: dict[str, list[tuple[int, int, int]]] = {}
    for step in schedule:
        start, end = step["start_ns"], step["end_ns"]
        if start < 0 or end < start:
            raise ValueError(f"invalid task window {step['id']}")
        for predecessor in step["dependencies"]:
            if predecessor < 0 or predecessor >= step["id"] or predecessor not in lookup:
                raise ValueError(f"invalid or cyclic dependency in task {step['id']}")
            if lookup[predecessor]["end_ns"] > start:
                raise ValueError(f"task {step['id']} starts before dependency {predecessor} completes")
        for part in step["reservations"]:
            low, high = part["start_ns"], part["end_ns"]
            if not start <= low < high <= end:
                raise ValueError(f"reservation outside task {step['id']}")
            floor.setdefault(part["resource"], []).append((low, high, step["id"]))
    for name, reservations in floor.items():
        ordered = sorted(reservations)
        for earlier, later in zip(ordered, ordered[1:]):
            if earlier[1] > later[0]:
                raise ValueError(f"shared resource {name!r} double booked by {earlier[2]} and {later[2]}")
