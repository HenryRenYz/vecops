# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Cost declared publication readers without widening allocation grants."""
from collections import Counter


def shared_read_cost(compiler, ranks):
    ranks = tuple(ranks)

    def estimate(requirement, placement):
        pool_bytes = Counter()
        for segment in placement.segments:
            length = min(segment.size_bytes, requirement.bytes - segment.offset_bytes)
            if length > 0:
                pool_bytes[segment.pool] += length
        elapsed, missing = compiler.estimate_shared_reads(ranks, pool_bytes)
        return bool(missing), elapsed * (requirement.read_bytes / requirement.bytes)

    return estimate
