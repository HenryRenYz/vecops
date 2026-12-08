<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Resident barriers and coherent CPU shared memory

For a shared case catalog, eager and graph replay, reference adapters, and
offline latency bounds, see the [general communication benchmark](commbench/README.md).

Configure vecops with `-DVECOPS_BUILD_BENCHMARKS=ON`, then build
`VecopsResidentBarrierBench` and `VecopsPackedAllToAllBench`.
The first benchmark runs a prepared Native resident team, or a Torch
resident provider supplied as a fourth argument. It reports both steady
state throughput and per-round latency after an alignment barrier, using
the maximum observed time among team members. Per-round rows also report
the spread of arrival times and the interval from the last arrival to the
last departure. This separates arrival imbalance from the time still needed
to release the team.

```sh
cmake --build "$build" --target VecopsResidentBarrierBench VecopsPackedAllToAllBench
VECOPS_THREAD_POOL_CPU_LIST=0-27 taskset -c 0-27 \
  "$build/benchmarks/VecopsResidentBarrierBench" 28 1000 7
python3 benchmarks/comm/ReplaySharedMemory.py \
  "$reference" "$build/benchmarks/VecopsPackedAllToAllBench" "$results" \
  --trace "$timeline" --ranks 2 --workers 28 --mode full --blocks 5
```

The reference binary uses the same argument protocol and timing source
as the candidate. For a before/after migration, compile the reference
copy schedule against the frozen transport and resident provider. Replay
alternates execution order on the same CPU and NUMA assignment. The
timeline JSON comes from the AF3 extraction experiment in
`vecops-parallel-test/communication/workloads/observed/a2a-library-timeline.json`.
The runner records input hashes, placement, policy, byte counts, per-rank
entry and exit timestamps, and per-round overlap and latency.

`--mode smoke` covers a control-only barrier and 64 KiB transfers.
`--mode full` covers packed push, packed pull, and materialized AllToAll with
740aa and T1044 bytes and entry windows. `--mode diffusion` replays the
two prepared T1044 pipeline messages and uses only the endpoints to measure
communication completion. The remaining ranks can execute the recorded
compute windows. These windows run a memory and arithmetic proxy. Report
last-participant latency and first-participant wall time separately.

For topology-qualified runs, provide `--hardware` and `--calibration`.
`--topology-tool` and `--topology-profile` let the placement driver use
the configured hierarchy in addition to Linux affinity. An optional
`--linux-backend` selects a discovery profile where the template requires it.
The driver checks copied bytes and endpoint payloads. The route receipt
records the copy-lane limit and wave count of the prepared plan.
Use `--attempts` to retry failed launches on the same node. The runner saves
each failed launch separately and reports its error in `failed-launches.log`.

## Graph-planned collective workspaces

`ReplayGraphWorkspace.py` runs the Torch capture and resident replay path.
The cases use the 740aa Grid bias gather (BF16, 96 × 768 × 4 per source)
and triangle AllToAll (1.125, 2.25 and 4.5 MiB per peer). Use the same script
with each installed vecops snapshot and alternate launch order on the same
CPU sets. Pass one physical CPU set per rank.

```sh
PYTHONPATH="$package" python benchmarks/comm/ReplayGraphWorkspace.py "$output" \
  --cpus 1-27 --cpus 28-54 --rounds 200 --warmup 30
```

The JSON records preparation time, every rank's entry and exit times, copy
bytes and capacity growths. Every launch validates the output payloads.
Report separately the latencies from the first and last rank entry to the
last exit. This replay measures the communication graph with no model kernels.
Use `--tcp` to use TCPStore and `--profile-prepare` to sample graph preparation.

`--case shared-gather-planned` wraps the shard payload in a native producer and
consumer and exercises automatic PageExchange lowering. With
`--case shared-gather-planned-fence`, a rank barrier follows the final reader.
These cases select the source-owned route explicitly for comparison,
verify zero transport copies, and record the lowering decision. They do
not produce a route calibration database. Use `--profile-shared-rounds 24`
to record resident phase timings after the timed rounds.
Use `--torch-threads 1` to control ATen worker concurrency while keeping the
native team on the same CPU set.

## Protocol paths

### Communication workloads

[commbench](commbench/README.md) runs the TOML workload and topology matrix
with eager and Graph execution, independent reference results, and optional
phase timing. Use the LX2 launcher there for explicit Donau nodes.

### Individual SHM protocols

`ProtocolPaths.py` checks the eager and resident collective, tagged eager,
bound P2P, graph-bound P2P, and packed PageExchange paths independently.
For each reference and candidate launch, use identical CPU sets and message
sizes. Repeat with reversed launch order.

```sh
PYTHONPATH="$package" python benchmarks/comm/ProtocolPaths.py "$output" \
  --cpus 1-27 --cpus 28-54 --protocol graph-edge \
  --peer-bytes 1179648 --rounds 300 --warmup 55
```

The alternative `--protocol` values are `collective`, `eager`,
`bound-edge`, `packed-source`, and `packed-destination`. The eager arm
measures the default staging policy and an explicit pre-mapped arena. The runner checks
the payload after timing and records each rank's timestamps and copy counters.
Repeat `--protocol` to run several paths in one launch. Each path uses a new
process group.
