# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT

"""Cold provenance for mapped benchmark runtimes and transport settings."""

from hashlib import file_digest
import os
from pathlib import Path


def loaded_runtime_images(*names):
    """Identify process mappings by library name and hash the readable files."""
    try:
        mappings = Path("/proc/self/maps").read_text()
    except OSError:
        return []

    paths = set()
    for line in mappings.splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) != 6 or not columns[-1].startswith("/"):
            continue
        path = Path(columns[-1])
        if any(name in path.name for name in names):
            paths.add(path)
    images = []
    for path in sorted(paths):
        try:
            with path.open("rb") as stream:
                images.append(dict(path=str(path), sha256=file_digest(stream, "sha256").hexdigest()))
        except OSError:
            images.append(dict(path=str(path), sha256=None))
    return images


def mpi_transport_environment():
    return {name: os.environ.get(name) for name in ("UCX_TLS", "UCX_NET_DEVICES", "UCX_MAX_RNDV_RAILS")}
