<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Independent latency estimates

`bound` is offline. It uses the benchmark Case and a machine TOML. It runs
with Python 3.11 or newer and the standard library, without importing an
adapter, a tensor framework, MPI, or VecOps. It is independent of actual route
selection and benchmark measurements.

```sh
export PYTHONPATH=benchmarks/comm
machine=docs/memory-resource-model/configs/920f-lx.toml
python -m commbench bound --machine "$machine" --case af3-740-grid --output grid-eight.json
python -m commbench bound --machine "$machine" --case af3-740-grid --ports-per-die 1 --output grid-four.json
```

The receipt includes the Case SHA-256, machine and calibration SHA-256,
assumptions, active port attachments, scope, and strongest cut. Each active
port has separate shared TX and RX service. `--rails rank-die` restricts a
sender and receiver to ports attached to their own dies. Its host cut includes
the union of participating dies. The Grid catalog visits all four dies, so
`--ports-per-die 1` explicitly selects port ordinal zero on each die and
provides a four-port hypothesis. This option places no limits on the actual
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
- `scheduled_ns` is the makespan of one concrete witness in the stated
  scheduling model. The search builds direct and hierarchical replication
  recipes with a shared-publication option for view outputs, fragments at
  one, two, and four chunks, and chooses CPU, SDMA, or network options with
  dependency-aware exclusive resource calendars.
  A bounded search for small DAGs tries other priority orders and legal
  routes. Larger cases explore the deterministic recipe/priority family.
  Neither restricted family certifies the optimum across all implementations.
- The witness records task fragments, edges, elapsed intervals, and exclusive
  resource reservations. `verify_schedule(schedule)` checks structural
  feasibility. `verify_witness(case, topology, result)` reconstructs the
  logical tasks and modeled route alternatives and checks the saved choices
  without rerunning the search. Time or state budget exhaustion leaves any
  complete witness available. `scheduled_ns = null` means the model has no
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
