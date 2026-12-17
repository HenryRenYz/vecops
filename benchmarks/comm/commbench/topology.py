# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

"""Normalize published machine facts and independent calibration for the oracle.

All rates in the normalized model are bytes/s, all times are integer ns.
Hardware port caps are distinct from the service estimates used by the
scheduler. An unavailable service estimate does not remove a physical route
from the lower-bound relaxation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import tomllib
from typing import Mapping


_BANDWIDTH_UNITS = {"B/s": 1, "GB/s": 10**9, "GiB/s": 2**30, "Gb/s": 10**9 / 8}


def _rate(raw: int | float, unit: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"expected numeric bandwidth, got {raw!r}")
    if unit not in _BANDWIDTH_UNITS:
        raise ValueError(f"unsupported bandwidth unit {unit!r}")
    if not math.isfinite(raw) or raw <= 0:
        raise ValueError(f"bandwidth must be finite and positive, got {raw!r}")
    result = raw * _BANDWIDTH_UNITS[unit]
    if not math.isfinite(result):
        raise ValueError(f"normalized bandwidth is out of range: {raw!r}")
    return result


def _integer(raw: int, field: str, *, nonzero: bool = False) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < int(nonzero):
        raise ValueError(f"invalid nonnegative integer for {field}: {raw!r}")
    return raw


def _pair(raw: int | float | list, unit: str) -> tuple[float, float]:
    values = raw if isinstance(raw, list) else [raw, raw]
    if len(values) != 2:
        raise ValueError("directional rate must contain exactly two entries")
    return (_rate(values[0], unit), _rate(values[1], unit))


@dataclass(frozen=True)
class Service:
    rate: float
    startup_ns: int = 0
    issue_ns: int = 0

    def __post_init__(self) -> None:
        _rate(self.rate, "B/s")
        _integer(self.startup_ns, "startup_ns")
        _integer(self.issue_ns, "issue_ns")


@dataclass(frozen=True)
class Topology:
    name: str
    sockets: int
    dies_per_socket: int
    ports_per_die: int
    tx_bps: float | None
    rx_bps: float | None
    # All fields below constrain the scheduling model only, unless explicitly
    # marked as a hardware cap.
    network: Service | None
    cpu_copy: Mapping[tuple[str, str], Service]
    sdma: tuple[Mapping[tuple[str, str], Service], ...]
    reduction: Mapping[str, Service]
    memory_bps: Mapping[str, tuple[float, float]]
    die_link_bps: tuple[float, float] | None = None
    socket_link_bps: tuple[float, float] | None = None
    fabric_cap_bps: float | None = None
    die_link_cap_bps: tuple[float, float] | None = None
    socket_link_cap_bps: tuple[float, float] | None = None
    provenance: tuple[tuple[str, str], ...] = ()
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _integer(self.sockets, "sockets", nonzero=True)
        _integer(self.dies_per_socket, "dies_per_socket", nonzero=True)
        _integer(self.ports_per_die, "ports_per_die")
        for rate in (self.tx_bps, self.rx_bps, self.fabric_cap_bps):
            if rate is not None:
                _rate(rate, "B/s")
        for pair in (self.die_link_bps, self.socket_link_bps,
                     self.die_link_cap_bps, self.socket_link_cap_bps):
            if pair is not None:
                if len(pair) != 2:
                    raise ValueError("directional link needs two rates")
                for rate in pair:
                    _rate(rate, "B/s")
        if not self.ports_per_die and (self.tx_bps is not None or self.rx_bps is not None):
            raise ValueError("line rates require at least one port per die")
        if self.network is not None and (
                not self.ports_per_die or self.tx_bps is None or self.rx_bps is None):
            raise ValueError("a modeled network service requires both physical port directions")

    def validate_ranks(self, ranks: tuple) -> None:
        for placement in ranks:
            socket = _integer(placement.socket, "rank.socket")
            die = _integer(placement.die, "rank.die")
            if socket >= self.sockets or die >= self.dies_per_socket:
                raise ValueError(
                    f"rank {placement.rank} placed at socket {socket} die {die}, "
                    f"outside machine shape {self.sockets}x{self.dies_per_socket}"
                )

    def port_dies(self, placement, policy: str) -> tuple[tuple[int, int], ...]:
        if policy == "rank-die":
            return ((placement.socket, placement.die),)
        if policy == "all":
            return tuple((socket, die) for socket in range(self.sockets)
                         for die in range(self.dies_per_socket))
        raise ValueError(f"unknown rail policy {policy!r}")

    def host_ports(self, placements: tuple, node: int, policy: str) -> int:
        active = {die for r in placements if r.node == node
                  for die in self.port_dies(r, policy)}
        return len(active) * self.ports_per_die

    def local_links(self, node: int, src: tuple[int, int],
                    dst: tuple[int, int]) -> tuple[tuple[str, float], ...]:
        source_socket, source_die = src
        target_socket, target_die = dst
        if source_socket != target_socket and self.socket_link_bps is not None:
            direction = int(source_socket > target_socket)
            return ((f"node{node}:socket:{source_socket}>{target_socket}",
                     self.socket_link_bps[direction]),)
        if (source_socket == target_socket and source_die != target_die
                and self.die_link_bps is not None):
            direction = int(source_die > target_die)
            return ((f"node{node}:socket{source_socket}:die:{source_die}>{target_die}",
                     self.die_link_bps[direction]),)
        return ()


def _modeled_link(physical: Mapping, service: Mapping, name: str,
                  unit: str) -> tuple[float, float] | None:
    limits = [_pair(config[name], unit) for config in (physical, service) if name in config]
    return tuple(map(min, zip(*limits))) if limits else None


def _file(path: str | Path) -> tuple[dict, tuple[str, str]]:
    location = Path(path)
    raw = location.read_bytes()
    return tomllib.loads(raw.decode()), (str(location), hashlib.sha256(raw).hexdigest())


def _service(values: Mapping, unit: str) -> Service:
    return Service(_rate(values["bandwidth"], unit),
                   _integer(values.get("startup_ns", 0), "startup_ns"),
                   _integer(values.get("issue_ns", 0), "issue_ns"))


def _pool_services(values: Mapping, unit: str) -> dict[tuple[str, str], Service]:
    services = {}
    for key, value in values.items():
        direction = tuple(key.split(">", maxsplit=1))
        if len(direction) != 2 or not all(direction):
            raise ValueError(f"copy service key must be 'source>destination': {key!r}")
        services[direction] = _service(value, unit)
    return services


def _read_normalized(data: dict, sources: tuple[tuple[str, str], ...]) -> Topology:
    unit = data.get("units", {}).get("bandwidth", "B/s")
    physical = data.get("physical", {})
    service = data.get("service", {})
    rates = _pair(physical["port_bandwidth"], unit) if "port_bandwidth" in physical else (None, None)
    network = _service(service["network"], unit) if "network" in service else None
    return Topology(
        name=data["name"],
        sockets=physical["sockets"],
        dies_per_socket=physical["dies_per_socket"],
        ports_per_die=physical.get("ports_per_die", 0),
        tx_bps=rates[0],
        rx_bps=rates[1],
        network=network,
        cpu_copy=_pool_services(service.get("cpu_copy", {}), unit),
        sdma=tuple(_pool_services(method, unit) for method in service.get("sdma", [])),
        reduction={name: _service(method, unit) for name, method in service.get("reduction", {}).items()},
        memory_bps={name: _pair(values, unit) for name, values in service.get("memory_bps", {}).items()},
        die_link_bps=_modeled_link(physical, service, "die_link", unit),
        socket_link_bps=_modeled_link(physical, service, "socket_link", unit),
        fabric_cap_bps=_rate(physical["fabric_bandwidth"], unit) if "fabric_bandwidth" in physical else None,
        die_link_cap_bps=_pair(physical["die_link"], unit) if "die_link" in physical else None,
        socket_link_cap_bps=_pair(physical["socket_link"], unit) if "socket_link" in physical else None,
        provenance=sources,
        assumptions=(
            "Feasible schedules assume the explicitly supplied modeled service rates and startup costs.",
            "A fabric cap models a single shared bidirectional service; unspecified fabric capacity is relaxed.",
        ),
    )


def _resource_rate(values: dict, unit: str) -> tuple[float, float]:
    return (_rate(values["read"], unit), _rate(values["write"], unit))


def _sample_pairs(samples: list, unit: str) -> dict[str, dict[tuple[str, str], Service]]:
    rates: dict[str, dict[tuple[str, str], float]] = {}
    for sample in samples:
        if sample["operation"] != "copy":
            continue
        source = sample["source"].split(":", maxsplit=1)[0].split("[", maxsplit=1)[0]
        target = sample["target"].split(":", maxsplit=1)[0].split("[", maxsplit=1)[0]
        method = rates.setdefault(sample["method"], {})
        pair = (source, target)
        rate = _rate(sample["bandwidth"], unit)
        method[pair] = min(method.get(pair, rate), rate)
    return {key: {pair: Service(rate) for pair, rate in vals.items()} for key, vals in rates.items()}


def _read_memory_model(data: dict, calibration: dict,
                       sources: tuple[tuple[str, str], ...]) -> Topology:
    groups = data["groups"]
    resources = data["resources"]
    unit = data["units"]["bandwidth"]
    unit_cal = calibration.get("units", {}).get("bandwidth", unit)
    profiles = calibration.get("profiles", {})
    if groups["socket"].get("per") != "node" or groups["die"].get("per") != "socket":
        raise ValueError("memory-model oracle loader requires node > socket > die")
    ports = groups.get("roce_port", {}).get("count", 0)
    if ports and groups["roce_port"].get("per") != "die":
        raise ValueError("memory-model oracle loader requires ports attached to dies")
    if ports and any(resources[name].get("per") != "roce_port" for name in ("roce_tx", "roce_rx")):
        raise ValueError("RoCE TX/RX resources must be specified per port")
    tx = _rate(resources["roce_tx"]["bandwidth"], unit) if ports else None
    rx = _rate(resources["roce_rx"]["bandwidth"], unit) if ports else None
    cpu = _sample_pairs(profiles.get("cpu_pairs", {}).get("samples", []), unit_cal).get("cpu_copy", {})
    for pool in ("hbm", "ddr"):
        copies = [value for name, profile in profiles.items()
                  if name.startswith(pool + "_") for value in profile.get("copy", {}).get("bandwidth", [])]
        if copies:
            existing = cpu.get((pool, pool), Service(_rate(min(copies), unit_cal)))
            cpu[pool, pool] = Service(min(existing.rate, _rate(min(copies), unit_cal)))
    sdma = _sample_pairs(profiles.get("sdma", {}).get("samples", []), unit_cal)
    # In the legacy format the endpoint line rate is specified, but MPI
    # registration, startup and service costs are not. Only the idealized
    # scheduling model uses the line-rate fallback.
    network = Service(min(tx, rx)) if tx is not None and rx is not None else None
    return Topology(
        name=data["name"],
        sockets=groups["socket"]["count"],
        dies_per_socket=groups["die"]["count"],
        ports_per_die=ports,
        tx_bps=tx,
        rx_bps=rx,
        network=network,
        cpu_copy=cpu,
        sdma=tuple(sdma[key] for key in sorted(sdma)),
        reduction={},
        memory_bps={key: _resource_rate(resources[key], unit) for key in ("hbm", "ddr") if key in resources},
        die_link_bps=_pair(resources["die_link"]["bandwidth"], unit) if "die_link" in resources else None,
        socket_link_bps=_pair(resources["socket_link"]["bandwidth"], unit) if "socket_link" in resources else None,
        provenance=sources,
        assumptions=(
            "Only NIC line rates in this legacy topology are treated as physical upper capacities.",
            "Routing uses a full fabric between nodes; inter-socket traffic uses one directed socket link.",
            "Modeled MPI service uses perfect line rate and zero unknown startup and software overhead.",
            "Modeled CPU/SDMA copy uses the minimum independent measured rate per pool pair, extrapolated to placements.",
            "Memory rates and modeled local fabric rates are representative, not certified hardware maxima.",
            "Unsupplied methods, including reduction throughput, are unavailable to the schedule search.",
        ),
    )


def _load_topology(path: str | Path, calibration: str | Path | None) -> Topology:
    """Read an oracle-machine/1 profile or the published memory-model hierarchy."""
    data, source = _file(path)
    schema = data.get("schema", "")
    if schema == "oracle-machine/1":
        if calibration is not None:
            raise ValueError("oracle-machine/1 contains its own independent service profile")
        return _read_normalized(data, (source,))
    if not isinstance(schema, str) or not schema.startswith("memory-model/"):
        raise ValueError(f"unsupported machine schema {schema!r}")
    from vecops.memory import read_hardware_template

    text = read_hardware_template(path)
    data = tomllib.loads(text)
    source = (str(path), hashlib.sha256(text.encode()).hexdigest())
    if calibration is None:
        adjacent = Path(path).parent.parent / "calibration" / Path(path).name
        calibration = adjacent if adjacent.is_file() else None
    profile, provenance = _file(calibration) if calibration is not None else ({}, None)
    if profile and not str(profile.get("schema", "")).startswith("memory-calibration/"):
        raise ValueError(f"unsupported calibration schema {profile.get('schema')!r}")
    return _read_memory_model(data, profile, (source, provenance) if provenance else (source,))


def load_topology(path: str | Path, *, calibration: str | Path | None = None) -> Topology:
    """Read an oracle-machine/1 profile or the published memory-model hierarchy."""
    try:
        return _load_topology(path, calibration)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid machine or calibration in {path}: {exc}") from exc
