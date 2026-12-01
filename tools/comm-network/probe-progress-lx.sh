#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
set -euo pipefail

rank=${LX_WORLD_RANK:?Run with lx-run --mode mpi}
job=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ ${LX_WORLD_SIZE:?} == 2 && ${LX_LOCAL_RANK:?} == 0 ]]

host=$(hostname -s)
for id in {16..31}; do
    path="/sys/devices/system/node/node${id}/meminfo"
    kb=0
    if [[ -r "$path" ]]; then
        kb=$(awk '$3=="MemTotal:" {print $4}' "$path")
    fi
    if [[ ! "$kb" =~ ^[0-9]+$ ]] || (( kb == 0 )); then
        printf '%s: NUMA %d has no HBM; refusing the performance run\n' "$host" "$id" >&2
        exit 78
    fi
    printf 'hbm host=%s numa=%s memtotal_kib=%s\n' "$host" "$id" "$kb"
done
printf '%s\n' "$host" > "$job/hbm-probe-${rank}.ready"
for (( attempt=0; attempt<60; ++attempt )); do
    [[ -s "$job/hbm-probe-0.ready" && -s "$job/hbm-probe-1.ready" ]] && break
    sleep 1
done
other=$(cat "$job/hbm-probe-$((1-rank)).ready")
[[ "$host" != "$other" ]]

taskset -pc "$$"
numactl --hardware
clang++ --version
mpicc --showme:version
ucx_info -v
files=(src/CacheInfo.cpp src/comm/MpiProgress.cpp src/comm/MpiSharedPlan.cpp src/comm/MpiSharedSlot.cpp src/comm/HostTransfers.cpp
       tools/comm-network/mpi_progress_probe.cpp)
sha256sum "${files[@]}" include/vecops/comm/{MpiProgress,MpiSharedPlan,HostTransfers}.h
read -r -a mpi_compile <<< "$(mpicc --showme:compile)"
read -r -a mpi_link <<< "$(mpicc --showme:link)"
binary="$job/vecops-mpi-progress-probe-${rank}"
clang++ -std=c++20 -O3 -pthread -Iinclude -DOMPI_SKIP_MPICXX=1 \
    "${mpi_compile[@]}" "${files[@]}" "${mpi_link[@]}" -o "$binary"
ldd "$binary"

snapshot_ports() {
    local path
    shopt -s nullglob
    for path in /sys/class/infiniband/*/ports/*; do
        printf 'nic=%s numa=%s rate=%s\n' "$path" \
            "$(cat "$path/../../device/numa_node")" "$(cat "$path/rate")"
        for name in port_xmit_data port_rcv_data; do
            if [[ -r "$path/counters/$name" ]]; then
                printf '%s %s=%s\n' "$path" "$name" "$(cat "$path/counters/$name")"
            fi
        done
    done
}

snapshot_ports > "$job/nic-${rank}.before"
"$binary"
snapshot_ports > "$job/nic-${rank}.after"
