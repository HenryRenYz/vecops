# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Rank-local OpenMP initialization for the communication benchmark."""

from ctypes import CDLL, c_int
import os


WAIT_ENVIRONMENT = ("OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME", "KMP_LIBRARY")


def wait_environment():
    """Return the wait settings supplied to the runtime, including unset values."""
    return {key: os.environ.get(key) for key in WAIT_ENVIRONMENT}


def configure_openmp(affinity, cpus, *, wait_policy="inherit"):
    """Apply rank settings before importing a CPU runtime and return prior settings."""
    values = {}
    if affinity == "compute":
        values.update(OMP_PLACES=",".join(f"{{{cpu}}}" for cpu in cpus), OMP_PROC_BIND="close",
                      OMP_DYNAMIC="FALSE", KMP_AFFINITY=None, GOMP_CPU_AFFINITY=None)
    if wait_policy != "inherit":
        # KMP_LIBRARY is an alias for the wait policy. Clear it and make the
        # GNU and LLVM/Intel spin intervals agree with an explicit passive hint.
        spin = "0" if wait_policy == "passive" else None
        values.update(OMP_WAIT_POLICY=wait_policy.upper(), GOMP_SPINCOUNT=spin, KMP_BLOCKTIME=spin,
                      KMP_LIBRARY=None)
    previous = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    return previous


def _torch_openmp_places(torch):
    try:
        runtime = CDLL(torch._C.__file__)
        count = runtime.omp_get_num_places
        width = runtime.omp_get_place_num_procs
        read = runtime.omp_get_place_proc_ids
    except (AttributeError, OSError) as error:
        raise ValueError("Torch does not expose OpenMP places for the requested compute affinity") from error
    read.restype = None
    places = []
    for index in range(count()):
        cpus = (c_int * width(index))()
        read(index, cpus)
        places.append(tuple(cpus))
    return tuple(places)


def initialize_torch(config):
    """Initialize the ATen team once, outside timing, and restore the rank caller mask."""
    if config.openmp_affinity == "inherit":
        import torch

        torch.set_num_threads(config.torch_threads)
        return torch, None

    compute = os.sched_getaffinity(0)
    try:
        import torch

        torch.set_num_threads(config.torch_threads)
        if config.torch_threads > 1:
            # First-touch a private buffer large enough to form the ATen team.
            torch.empty(2_097_152, dtype=torch.float32, device="cpu").fill_(1)
        places = _torch_openmp_places(torch)
        if set(places) != {(cpu,) for cpu in compute} or len(places) != len(compute):
            raise ValueError(f"Torch OpenMP places {places} differ from the compute grant {sorted(compute)}")
        return torch, places
    finally:
        os.sched_setaffinity(0, compute)
