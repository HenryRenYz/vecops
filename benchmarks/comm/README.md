<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Resident barriers and coherent CPU shared memory

Configure vecops with `-DVECOPS_BUILD_BENCHMARKS=ON`, then build
`VecopsResidentBarrierBench` and `VecopsPackedAllToAllBench`.
The first benchmark runs a prepared Native resident team, or a Torch
resident provider supplied as a fourth argument. It reports both steady
state throughput and per-round latency after an alignment barrier, using
the maximum observed time among team members.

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

`--case grid-planned` wraps the same Grid payload in a native producer and
consumer and exercises automatic PageExchange lowering. With
`--case grid-planned-fence`, a rank barrier follows the final reader.
These cases select the source-owned route explicitly for comparison,
verify zero transport copies, and record the lowering decision. They do
not produce a route calibration database. Use `--profile-shared-rounds 24`
to record resident phase timings after the timed rounds.
Use `--torch-threads 1` to control ATen worker concurrency while keeping the
native team on the same CPU set.

## Protocol paths

### AF3 transport catalog

`Af3TransportReplay.py` reads the frozen
`vecops-parallel-test/communication/workloads/af3.json` catalog. Its SHM
operations reuse the specified dtype, per-peer size, joined shape and Grid
output strides. Use `--graph` for AllGather and AllToAll replay.
For cases with a `gather_dim`, SHM writes into views along the logical
axis. MPI packs that axis first and exposes the received bytes as a view.
Under an MPI launcher, `--backend af3` selects the installed AF3 graph and
transport adapter. `--backend vecops-mpi` exercises the Vecops MPI adapter
directly.
For materialized MPI broadcasts, compare runs with and without
`communication.mpi_broadcast_relay` in the policy. The table selects calibrated
per-host rank counts through `layouts`, with `bands` specifying the inclusive
`min_bytes` and segment `chunk_bytes` for each range. The relay rotates the
forwarding rank according to the discovered group membership. It uses up to
`window` in-flight segments on a private MPI matching context and the existing
rank progress executor. Messages below all calibrated bands use `MPI_Ibcast`.
Configure each run's private capacity directory and record the exact
package, workload manifest and affinity. `--compute` and `--comm-workers`
must match the allocation. Use `--comm-cpu` to preserve a launcher-selected
communication core and `--thread-pool` to select the compute team provider.
Multi-node launchers supply `--rank-hosts` with one short hostname per world
rank so the point-to-point test selects a peer on a different node.

Use `--graph-p2p` on one node to exercise graph-bound SHM edges for catalog
cases marked `graph`. It writes an add producer directly into the shared slot
and exports the received payload into an output tensor, matching the layout
of the AF3 migration export. The ordinary run measures the prepared eager
edge. Graph-edge counters are recorded by `--copy-counters`.

The replay records issue, overlap, wait, local materialization, full wall
time and the whole rank's CPU time. Graph replay records the complete graph
call in the issue field. `--graph-matmul N` adds an independent FP32 matmul
between the graph's communication launch and wait. It measures a synthetic
compute window. `--copy-counters` records SHM and SDMA copy counts around the
measured rounds. A single rank runs local operations and has no point-to-point
edge.

### Individual SHM protocols

`ProtocolPaths.py` checks the eager and resident collective, mailbox,
bound P2P, graph-bound P2P, and packed PageExchange paths independently.
For each reference and candidate launch, use identical CPU sets and message
sizes. Repeat with reversed launch order.

```sh
PYTHONPATH="$package" python benchmarks/comm/ProtocolPaths.py "$output" \
  --cpus 1-27 --cpus 28-54 --protocol graph-edge \
  --peer-bytes 1179648 --rounds 300 --warmup 55
```

The alternative `--protocol` values are `collective`, `mailbox`,
`bound-edge`, `packed-source`, and `packed-destination`. The runner checks
the payload after timing and records each rank's timestamps and copy counters.
Repeat `--protocol` to run several paths in one launch. Each path uses a new
process group.
