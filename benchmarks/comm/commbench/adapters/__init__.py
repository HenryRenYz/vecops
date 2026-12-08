# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Benchmark transport adapters.

An adapter context supplies rank, size, barrier(), describe(),
unsupported(case) and prepare(case). A prepared case supplies reset(generation),
validate(generation), close(), description, effective compute work, and either
submit(slot, blocking=...) or replay(). Optional progress()/completed() methods
belong to requests, whose wait() establishes visibility and buffer reuse.
The prepared case can provide a prearm() context outside the replay timer.
An adapter or prepared case can provide observe_round(level) to prepare
observation before the timed-entry barrier, including any counter baselines.
The runner clips trace intervals to execution. Receipts identify the scope of
aggregate counters that include the entry barrier and distinguish partial
observations from fully covered phases.
Built-in round-trip adapters return the two validated output roles after
checking both legs. Other validations return no window evidence.
The runner never calls VecOps-specific APIs.
"""

from importlib import import_module


ROUND_TRIP_OUTPUTS = ("intermediate_output", "output")


def adapter_context(name, config):
    if name in {"vecops", "gloo"}:
        from .torch_adapter import TorchAdapter

        return TorchAdapter(name, config)
    if name == "mpi":
        from .mpi_adapter import MpiAdapter

        return MpiAdapter(config)
    module, separator, factory = name.partition(":")
    if not separator or not module or not factory:
        raise ValueError(f"unknown adapter {name!r}; expected vecops, gloo, mpi or module:factory")
    return getattr(import_module(module), factory)(config)
