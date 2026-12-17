<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Independent latency estimates

`bound` is offline. It uses the benchmark Case and a machine TOML. It runs
with Python 3.11 or newer and the standard library, without importing an
adapter, a tensor framework, MPI, or VecOps. It is independent of actual route
selection and benchmark measurements.

```sh
export PYTHONPATH=benchmarks/comm
machine=configs/memory/hardware/920f-lx-flat.toml
layout='2x{0,1,4,5,8,9,12,13}'
case='row-gather-768.*.graph.cc'
python -m commbench bound --machine "$machine" --topology "$layout" \
  --placements allocation.placements.json --case "$case" --output gather-eight.json
python -m commbench bound --machine "$machine" --topology "$layout" \
  --placements allocation.placements.json --case "$case" --ports-per-die 1 --output gather-four.json
```

An exact NUMA topology requires a physical placement inventory. The
ordered nodes in `commbench.placements/1` supply each host and its
NUMA-to-socket/die coordinates, verified by the launcher or supplied
offline for a modeled allocation. An explicit resolved `--manifest`
can also carry those coordinates. Topology shorthand alone supplies
only node and NUMA IDs.

The receipt includes the Case SHA-256, machine and calibration SHA-256,
assumptions, active port attachments, scope, and strongest cut. Each active
port has separate shared TX and RX service. `--rails rank-die` restricts a
sender and receiver to ports attached to their own dies. Its host cut includes
the union of participating dies. In this example `--ports-per-die 1`
selects port ordinal zero on each die for the four-port hypothesis.
This option places no limits on the actual
backend. Use matching hardware constraints when interpreting a measurement.

## Physical bound and modeled witness

- `lower_ns` charges the bytes that must cross a directional cut once. Every
  logical unicast shard has its own destination. Broadcast and gather
  fragments reused by multiple readers require only one crossing. Reductions
  may combine contributions on each side and send a single partial per
  output shard. The bound assumes arbitrary, uncompressed full-width data
  and uses the maximum of the necessary constraints. An explicitly shared
  fabric also constrains the sum of the two directions across any one cut.
  When present, certified same-node link caps provide an additional bound
  for single-node private materializations.
  The local cuts partition whole sockets or physical dies, including dies
  without ranks. Within each split socket, every directed die link across
  the partition contributes its own capacity. Between distinct sockets,
  one directed socket link contributes once whenever the source socket has
  a die on the sending side and the destination socket has a die on the
  receiving side. This includes possible detours through other sockets. A
  cut requires a hardware cap for every crossing link class. Whole-socket
  cuts can therefore remain useful with an unknown die-link cap. The search
  enumerates all oriented partitions for up to eight groups at each tier,
  and only singleton partitions and their complements above that size.
  A split-die cut on a multi-socket node reports `from_dies` and `to_dies`
  as lists of `[socket, die]` coordinates.
- `scheduled_ns` is the makespan of one concrete witness in the stated
  scheduling model. The search builds direct and hierarchical replication
  recipes with a shared-publication option for view outputs, fragments at
  one, two, and four chunks, and chooses CPU, SDMA, or network options with
  dependency-aware exclusive resource calendars.
  A first pass constructs an unsplit feasible schedule using resource tails
  and one legal NIC port pair per transfer. Later passes use full calendars
  and every legal pair. The search budget applies to optional scheduling
  after computing the physical bound.
  A bounded search for small DAGs tries other priority orders and legal
  routes. Larger cases explore the deterministic recipe/priority family.
  Neither restricted family certifies the optimum across all implementations.
- The witness records task fragments, edges, elapsed intervals, and exclusive
  resource reservations. `verify_schedule(schedule)` checks structural
  feasibility. `verify_witness(case, topology, result)` reconstructs the
  logical tasks and modeled route alternatives and checks the saved choices
  without rerunning the search. Time or state budget exhaustion leaves any
  complete witness available. A required reduction without a service rate
  is reported before schedule search. `scheduled_ns = null` means the model has no
  witness within the supplied methods and search budget. Set
  `--time-budget 0` to request only the physical bound.

The legacy LX machine file gives physical NIC line rates. Other rates in
that file and its parallel calibration directory are measured service rates,
used only in the schedule. In particular the legacy file does not certify
a positive physical bound for single-node copies. The nominal LX network
service omits unmeasured issue/registration/progress overhead. CPU and SDMA
rates are extrapolated from independent copy samples. A calibrated witness
is neither a physical optimum nor a measured prediction for a backend.
Unknown method rates are unavailable to the witness search and relax the
physical bound. The model uses dense byte costs, explicit pool names, helper
scratch, and full-shard release/completion. Layout packing, dynamic cache
residency, pressure on scratch memory, and provider qualification are not
modeled by those rates. A barrier uses an idealized zero-cost model
rendezvous. The output records these assumptions.

The default scope is one transport-only request. When explicit per-rank
`--producer-ns`, `--compute-ns`, or `--consumer-ns` windows are supplied,
the scope includes those operations. Producer DAG edges precede payload
movement. Independent compute is eligible to overlap but contends with CPU
copies and caller progress on the modeled rank team. The receipt separates
team-time occupancy, modeled communication-owner time, and per-rank exposed
consumer wait. Team-time sums exclude team multiplicity and differ from
wall-clock time. A 1 ms independent calculation can overlap a 4 ms offload
using different resources. A 1 ms producer on which the offload depends makes
the minimum at least 5 ms. Use the matching measurement window and matching
configuration for `lower_ns / measured_ns`. Multi-request batches and
application stages with unknown compute costs have different scopes.

## AllToAll(V) round trip

The `round_trip` workload checks both the forward intermediate and the final
result. Each forward `source → peer` shard becomes a return `peer → source`
shard of the same size. The witness reads the original input pool, writes the
declared case output pool as the intermediate, and reads from that pool on the
return. The adapter allocates the separate final result in the original input
pool. Same-rank shards are materialized too. The model uses the usual CPU,
SDMA, and network route choices, byte fragmentation and shared resource
calendars.

Each rank may submit the return when its first request has completed its
local sends and receives. The modeled transport for a return shard waits until
both endpoints can post it. Unrelated ranks can still be in the forward
exchange. The per-rank release depends on the caller's completion contract.
Providers may use different internal progress orders.

`lower_ns` and the top-level network and local cut terms charge the mandatory
forward intermediate. The value contract permits using the original input
to supply the final values locally. The declared producer-to-consumer chain
can overlap the forward cut. `bound_terms.round_trip.conditional_cut_lower_ns`
instead charges the combined directional loads when both exchanges must
move payload from their declared buffers. It takes the maximum of those
resource constraints and allows interference between the exchanges. The
two-exchange witness uses that explicit materialization assumption.

The scope is `window="round_trip"` with `logical_requests=2` and separate
input, intermediate and final pool identities. Those receipts can be replayed
with `verify_witness`. The benchmark keeps `measurement_scope="with_explicit_work"`
for this workload. A separate `round_trip_window` receipt attests that the
prepared two-request path completed and that every rank checked the
intermediate and final outputs after the first timed round and every steady
round. The comparison accepts this receipt for a matching one-slot Case and
two-request model with zero producer, independent compute, and consumer
assumptions. The existing placement, machine and unrestricted rail checks
also apply. The efficiency divides unconditional `lower_ns` by the measured
p50 of the full round trip. The conditional cut and the schedule are
separate diagnostics. Archived runs without the new receipt and other
explicit-work pipelines remain outside this comparison.

## Specifying a separate machine model

The loader also accepts an explicit `oracle-machine/1` profile with uniform
hardware of the selected node shape. Rates use the declared unit. A scalar
physical link applies in both directions. A pair assigns the low-index to
high-index direction first. An optional physical `fabric_bandwidth` is
shared in both network directions. Physical caps must be hardware upper
capacities, while the service model should use independently calibrated
estimates. Unknown fields should remain absent.

```toml
schema = "oracle-machine/1"
name = "example topology"

[units]
bandwidth = "GB/s"

[physical]
sockets = 2
dies_per_socket = 2
ports_per_die = 2
port_bandwidth = 25
socket_link = [60, 60]
die_link = [180, 180]

[service.network]
bandwidth = 22
startup_ns = 1800
issue_ns = 120

[service.cpu_copy."ddr>ddr"]
bandwidth = 85

[service.reduction.fp32]
bandwidth = 40

[service.memory_bps]
ddr = [160, 150]

[[service.sdma]]
"ddr>ddr" = { bandwidth = 16, startup_ns = 400, issue_ns = 80 }
```
