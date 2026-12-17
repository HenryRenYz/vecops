<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Communication benchmark

The workload TOML specifies tensors, ownership, operations and dependencies.
The suite TOML selects workload families and expands topologies. Supply a
machine description independently for runtime memory placement and for the
[offline bound solver](ORACLE.md). The runner uses the allocated rank facts
to verify placement. A benchmark result records the applied selection,
buffer contracts and loaded runtime images.

Run these commands from the repository root in a Python environment with
VecOps and Torch. Choose a fresh result directory for each invocation.

```sh
export PYTHONPATH="$PWD/benchmarks/comm${PYTHONPATH:+:$PYTHONPATH}"
python -m commbench list --profile local
python -m commbench list --profile pair --topology '2x{0,4,8,12}' --case 'gather-4m.*'
VECOPS_THREAD_POOL=native python -m commbench run --profile local --topology 1r --case 'gather-small.*' \
    --adapter vecops --output local-results --rounds 30 --timing phases
python -m commbench compare old-results new-results --output comparison.json
```

Workload profiles, sizes and source comments are in
[workloads.toml](fixtures/workloads.toml). The [suite](fixtures/suite.toml)
declares local, matched-pair and full LX2 selections. Passing an explicit
case glob selects expanded case IDs. `AxBr` uses NUMA IDs `0..B-1` on each
node. `Ax{b1,...,br}` uses the listed physical NUMA IDs in ascending order.
The prefix can be omitted for one node. Quoting sparse topologies avoids
shell brace expansion. The LX2 suite resolves to 61 distinct placements.

Set `openmp_affinity = "compute"` in a suite profile to assign one OpenMP
place to each admitted rank compute CPU. The `lx2` and `pair` profiles enable
this policy. `"inherit"` leaves the launcher environment in charge and is
the default for other profiles and manifest-only runs. Start each measured
rank in a fresh process so its OpenMP runtime sees the policy before loading
Torch. The built-in adapters verify the resulting OpenMP places and save
them in the rank receipt. Team initialization and caller affinity restoration
occur before communication timing. `--torch-threads` can select a smaller
ATen team within the compute places.

Set `openmp_wait_policy = "passive"` to reduce idle spinning when an ATen
OpenMP team shares rank CPUs with VecOps workers. The `lx2` and `pair`
profiles use this policy. It sets `OMP_WAIT_POLICY=PASSIVE`,
`GOMP_SPINCOUNT=0` for GNU and `KMP_BLOCKTIME=0` for LLVM/Intel OpenMP. The
`"active"` policy sets `OMP_WAIT_POLICY=ACTIVE` and clears the GNU and
LLVM/Intel spin overrides so each runtime chooses its active defaults. Both
explicit policies clear the LLVM/Intel alias `KMP_LIBRARY`. The default
`"inherit"` preserves these environment values. Waiting policy and CPU
placement are independent.

Rank receipts record the requested policy and the wait environment passed
to the runtime. Summaries include every rank's wait environment, and
`commbench compare` groups results by these settings. The environment does
not measure how long workers actually wait or spin.

Buffer form, input and output continuity, striding recipe, placement and
ownership are separate. The case ID suffixes `cc`, `cs`, `sc`, and `ss`
represent contiguous and strided inputs and outputs respectively. A scalar
side cannot be made observably strided. In-place operations share the
same input and output view. The runner reports semantic inapplicability
separately from unavailable adapter support. Pass `--allow-unsupported` to
collect the full set of capability receipts in a sweep.

## Running on LX2

On the Donau login host, run the site launcher from the synced repository.
It submits an exclusive allocation on the explicitly selected nodes and runs
one PMIx rank per chosen physical NUMA ID. It records observed affinity and
HBM Flat qualification including available HBM per domain. Each VecOps role
shares a private host-local capacity directory. The default toolchain
environment is adjustable with `--conda-env`.

```sh
source ~/.bashrc
python3 benchmarks/comm/launch/lx2.py submit \
    --nodes cn11225,cn11229 --topology '2x{0,4,8,12}' \
    --suite benchmarks/comm/commbench/fixtures/suite.toml --profile pair \
    --machine configs/memory/hardware/920f-lx-flat.toml \
    --payload-memory ddr --output "$PWD/lx2-results" \
    -- --case 'gather-4m.*' --rounds 30 --timing phases
```

Use repeated `--sdk role=/path/to/installed-sdk` for sequential roles in
the same allocation. Without an SDK override the runner uses the job
environment. Optional `--node-inventory` points to a JSON map from short
hostname to blade/frame metadata. Cluster comparisons should use nodes on
the same compute blade when possible. A 16-node run spans multiple
eight-node blades. Record the actual allocation and network scope for A/B
comparisons. The launcher accepts a valid selected allocation regardless
of its blade grouping.

Other sites and launchers can use `commbench run` directly. For multi-node
VecOps, supply the usual MPI rank-host and job-identity inputs, as well as
`--placements` with the ordered allocated hosts and socket/die coordinates of
each NUMA domain. Use `--locality-map` with boot-bound evidence where Linux
omits die IDs. VecOps and direct MPI adapters retain separate capabilities.
The direct MPI reference uses mpi4py loaded against the launcher MPI.
On LX2, select it with `--adapter mpi --comm-workers 0`.
The eager MPI adapter passes contiguous joined operands directly to MPI when
their byte order matches the MPI signature. AllGather, AllGatherv, AllToAll and
AllToAllV stage list or strided operands in private CPU buffers. An inner-axis
AllGather also stages its receive buffer when the output interleaves the
rank-major MPI blocks, then copies each block into its logical output slice.
The same staging applies to private and in-place AllReduce and to supported
in-place Broadcast and Reduce layouts. Direct MPI numeric reductions support
`u8`, `i32`, `i64` and `fp32`.
Each required side is packed before submission or unpacked after completion.
Scratch is first-touched during preparation and reused per queue slot. Results
report `preparation.buffer_transport` as `packed` or `explicit_layout`. The
materialized wall time includes the layout copies.
Phase samples report `layout_pack_ns`, `layout_unpack_ns` and the corresponding
byte counts when copies occur. MPI in-flight timing ends at the observed
completion, and MPI-internal CPU work remains unobserved. The adapter supports
eager requests.

## Measurement and comparison

The steady summary uses the maximum rank-local wall duration per round.
All ranks complete reset, Graph prewake and observer setup before the entry
rendezvous. The replay timer starts after that rendezvous. The result keeps
Graph prewake in `prearm_ns` and records the entry alignment in
`measurement_protocol`. The native observer takes its counter baseline before
the entry rendezvous. Its aggregate deltas carry
`phases.counter_window=entry_barrier_and_execution`. Phase intervals are clipped
to the execution window. Run `--timing wall` for the low-overhead path,
`--timing phases` for interval aggregates and `--timing trace` for the
available raw intervals. Use wall runs for latency comparisons because the
phase probes add work inside the observed window. Use `--progress` to follow
per-rank preparation, entry rendezvous and validation outside the measured windows.
Long-tail runs should use their own round count and report the threshold count
alongside the highest measured durations.

Warmup rounds retain their rank-local wall and CPU measurements in
`warmup_samples`. The summary reports the maximum-wall rank per warmup in
`critical_warmup_samples`. Warmups use wall timing in all run modes and are
excluded from steady latency, tail counts and phase summaries. Round zero
remains the separate first execution.

The completed VecOps rank and summary receipts include the runtime images
mapped after the last case, including executor libraries loaded during Graph
preparation. This scan runs outside all measured windows.

Pass `--observe-endpoint-pages` to record Linux NUMA locations of external
CPU storage in each rank's case receipt after steady verification. The Donau
launcher accepts it after `--`. Input/output roles and per-slot aliases are
retained for joined, list and strided views. A pipeline has a separate transport
intermediate and final output. For `move_pages`, the receipt gives sampled
page indices, NUMA nodes and the number of unobserved pages. A fallback
`numa_maps` receipt requires one fully resident, single-node VMA covering the
whole storage span. The summary lists each rank's observation status. Page
observation is off by default and runs outside the timed windows. It measures a
late snapshot and does not establish residence for unobserved pages, per-round
migrations or runtime-private scratch.

Native interval probes distinguish synchronous compute-team work, MPI and
SDMA in flight, and dependency wait. Overlap uses the intersection of
rank-local interval unions from the same round. For example 1 ms of
synchronous work and 4 ms in flight cover 5 ms in sequence and 4 ms when
fully overlapped. Post/poll and worker CPU counters remain separate from
wall durations. A missing or partial probe is identified in the result,
and counters alone do not supply interval timing. The asynchronous span
ends at observed completion, including time before progress notices it.
The communication-only and independent-compute controls remain available
for workloads with additional work.

For `eager_compute`, phases and trace report
`observed_compute_async_overlap_ns` as the intersection of the independent
compute call and the union of observed MPI/SDMA intervals. A missing common
clock or unavailable async observation produces `null`. Trace also includes
the compute window relative to execution entry. The intersection measures
overlap with outstanding requests through observed completion. In particular,
an MPI reference that observes completion in `Waitall` after compute can
report overlap without establishing when the transport actually progressed.
Graph runs continue to report the independent control estimate and native
transport phases.

`phases.sdma_device` gives the rank-local device number when both statistics
snapshots report the same valid device. Native aggregate counters such as
`sdma_batches` and `profile_mpi_post_calls` can include work in the entry
barrier. Use clipped intervals to inspect the timed work.

Logical output GB/s counts completed outputs over all ranks. AllGather
therefore counts each reader's output without claiming physical line rate.
Only compare measurements with matching contracts and timing scope. Attach
an optional independent bound with `compare --bound`. Reported placement,
resource and model assumptions are part of the comparison.
