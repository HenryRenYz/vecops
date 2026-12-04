<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Communication benchmark

From the VecOps checkout root, add the benchmark package to your path.
Catalog and bound commands need Python 3.11 or newer. Run commands use the
installed VecOps/Torch environment or the selected reference adapter.

```sh
export PYTHONPATH="$PWD/benchmarks/comm${PYTHONPATH:+:$PYTHONPATH}"
python -m commbench list --tier smoke
python -m commbench list --tier af3 --json > af3-cases.json

torchrun --standalone --nproc-per-node=2 --module commbench run \
  --case allgather-2r-eager --adapter vecops --torch-threads 1 --output run-vecops
torchrun --standalone --nproc-per-node=2 --module commbench run \
  --case allgather-2r-eager --adapter gloo --torch-threads 1 --output run-gloo
python -m commbench compare run-vecops run-gloo --output comparison.json
```

Use a new shared output directory per run. Replace the case with
`allgather-2r-graph` or `allgather-2r-pipeline` for the VecOps capture/replay
paths. The pipeline includes measured producer and consumer work. For explicit
case selection, every selected case must match the launched rank count. A
tier or versioned JSON/TOML manifest may contain cases for several rank
counts. The catalog includes smoke tests, cross-dimension interactions,
payload sweeps, and AF3 transport shapes.

For multi-node VecOps use the site's MPI launcher to start one runner per
rank, select `--launcher mpi`, and configure the usual VecOps rank-host and
job-identity inputs. The direct `mpi` adapter uses mpi4py built for the
launcher MPI implementation. An external adapter may be supplied as
`--adapter module:factory` using [the adapter contract](adapters/__init__.py).
The offline [latency bound and schedule search](ORACLE.md) only shares the
case schema and machine inputs.

For comparable timings, bind disjoint CPUs before Python starts, preserve
rank layout and effective communication mode across runs, and use
`--verify-placement`. Pass the same machine TOML to `run --machine` and
`bound --machine` when computing a qualified efficiency. Raw per-rank
receipts keep preparation, first execution, and verified steady rounds.
The steady result uses each round's maximum rank-local duration. The
leader-aligned window also includes exit synchronization and is reported
separately. A reported submit API duration alone does not establish progress
before wait.

When Linux omits die IDs, supply a `commbench.locality/1` JSON receipt with
`hosts[hostname].boot_id` and `hosts[hostname].numa[NUMA_ID]` entries holding
integer `socket` and `die` values. The runner checks the current boot,
NUMA node and socket, and records the receipt hash. Explicit DDR/HBM
cases require an unambiguous granted pool declared by the VecOps runtime
hardware profile. These allocations disable domain fallback.

The overlap cases report the combined phase and separate communication-only
and compute-only controls. Subtracting combined p50 from the sum of control
p50s estimates time hidden by overlap and may give a negative result. Captured
publication actions and optional eager
completion probes provide separate evidence about progress. Rank process CPU
time adds work across all threads. Calling-thread CPU time excludes other
workers, and dedicated-owner CPU time is unobserved unless separately profiled.

Reported logical GB/s counts completed output bytes across all ranks.
AllGather counts each reader's result, so this throughput does not describe
NIC or interconnect traffic.

An adapter can report a case as `unsupported` with its reason. Use
`--allow-unsupported` to finish a capability sweep with these rows recorded.
Placement mismatches and failures remain visible. `compare` groups measurements
with the same case, measurement scope, and run settings. Ratios require
verified placement. For example, the local commands above demonstrate usage,
while qualified comparisons also require launcher binding. Add
`compare --bound bounds.json` to associate independent bounds with the
matching case and machine. A conditional rail scenario does not certify
which ports the benchmark used.
`compare --match-contracts` groups plain eager and graph durations when their
transport contracts and run settings match. A graph with a producer, consumer,
or independent compute retains its own measurement scope.

## Optional AF3 stage

The built-in AF3 catalog runs generic communication at the source-derived
shapes. The separate native Triangle channel-front replay imports AF3 and
runs its BF16 packing kernel followed by one AllToAll. It uses generated
operands and checks received payloads. It does not run the Triangle
contraction, the rest of Evoformer, or full model inference.

From an initialized launcher environment with AF3 on `PYTHONPATH`, run the
following per rank. T1044 uses 16 ranks and bucket 2560. DMD uses 8 ranks
and bucket 4096.

```sh
python -m commbench.af3_triangle --model t1044 --mode graph \
  --warmup 2 --trials 3 --output run-t1044-stage
```

Select `--mode eager` for the same pack and collective through the eager
frontend. The stage writes per-rank receipts with its own timing scope,
including captured collectives, native graph actions when present, and
validation counts. Transport-only efficiency from the catalog must use the
catalog timing window.
