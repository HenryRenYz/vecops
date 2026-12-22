#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
# Run on Linux with a fixed affinity. The traced sample measures opens only.
set -euo pipefail
root=${1:?project}
out=${2:?private build directory}
here=$(dirname "$0")
mkdir -p "$out"
read -r -a flags <<<"${CXXFLAGS:-}"
compile=("${CXX:-g++}" "${flags[@]}" -std=c++20 -O2 -fvisibility=hidden -I"$root/include" "$root/src/CacheInfo.cpp")
"${compile[@]}" "$here/GeometryFixture.cpp" -shared -fPIC -o "$out/module.so"
"${compile[@]}" "$here/GeometryLoad.cpp" -ldl -o "$out/measure"
modules=()
for n in 1 8 128; do
  while (( ${#modules[@]} < n ));do
    path="$out/lib${#modules[@]}.so"
    cp "$out/module.so" "$path"
    modules+=("$path")
  done
  for mode in local share;do
    sample="$out/$mode-$n.trace"
    strace -e openat -o "$sample" "$out/measure" "$mode" "${modules[@]}" >/dev/null
    reads=$(grep -c '/sys/devices/system/cpu/.*cache/' "$sample" || true)
    printf 'cache_opens=%s ' "$reads"
    "$out/measure" "$mode" "${modules[@]}"
  done
done
