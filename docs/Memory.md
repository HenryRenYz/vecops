<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# Memory resources

The `vecops::memory::model` C++ API describes agents, memory pools, allocation
and capacity domains, access connections, transfer methods and shared service
resources. The planner has no built-in Socket, Die, NUMA or memory-tier enum.
Hardware names and topology belong to TOML templates and backend discovery.
The complete architecture and contracts are in
[the memory resource design](memory-resource-model/index.html).

`vecops::memory` is the CMake component. Public contracts live in
`vecops/memory/Model.h`; `ResourceModel.h` provides topology/placement/cost
queries. `LinuxRuntime.h` opens the Linux CPU allocation and mapping runtime.
Python exposes these same value objects through `vecops.memory.native`.
The Linux runtime provides CPU allocation/mapping and optional SDMA copies.
A800/H800 templates describe topology and costs; they do not install a GPU
allocation or execution backend.

`MemoryRuntime::import_mapping()` imports a complete backend-owned mapping
using its recorded access rights and backing placement. Its owner keeps the
virtual range and backing alive and pins the mapping generation against rebind.
Independent addresses enter through `import_memory()` and retain validation
against the live process mappings.

## Resource views and budgets

`physical_graph()` retains the complete discovered machine. `current_scope()`
and `view()` identify executable agents, pools the process may allocate, pools
it can access, and execution-slot grants. Allocation permission is independent
of CPU execution permission. A shared DDR controller is one service resource;
OS NUMA partitions can remain distinct capacity pools within one allocation
domain. An eager arena can spill among explicitly permitted domain members.

`snapshot()` reports system availability, fixed limits, live/cache/retired roots,
and pending grants. Capacity groups and cross-group constraints prevent counting
aliases or shared physical capacity more than once. The runtime policy can
reserve physical headroom in each group of the selected domain with
`group_min_free_fraction`. This is deducted from sampled free capacity before
pending grants; the domain's `hard_limit_fraction` separately limits its
managed capacity. `[arena].allow_domain_fallback` defaults to true. An
allocation request may restrict the allowed pools or disable fallback.
`MemoryArena::allocation_pools()` uses the same rule as allocation to put the
preferred pool first within its locality tier. The arena searches existing
aligned ranges and tries growth within that tier before advancing on a capacity
rejection. An active arena budget can reuse or redeem already-admitted storage
through the furthest tier represented in its recipe. A request requiring one
pool can disable fallback.

`Pool.empty(..., allow_split=True)` can assemble page-aligned ranges from
eligible pools at consecutive virtual offsets. A single cached range uses its
existing address. A combination of cached ranges can be remapped into one
contiguous virtual range without further capacity admission. When new backing
is needed, the runtime admits the new ranges together and charges the owning
arena until the last backing reference retires. `Allocation::export_range()`
returns each backing, its byte offset and its length in virtual address order. Torch storage and its aliases
keep the allocation alive.
Communication publishes the same ordered backing slices. Peers map all
slices into one consecutive virtual range and keep the owner charged until the
last reader stops. A single slice uses the current direct descriptor. A
multi-slice workspace uses a bounded cold manifest. Copies for split
publications use CPU when there is no single-range SDMA contract.
For a graph producer shared with local readers, the planner uses working
pools that the producer may allocate from, every reader may access, and
the backend can map with the required page geometry.

An optional Linux NUMA region narrows the allocation grant independently of
the mapping/access grant. It retains the rank's home HBM and authorized DDR
in its home service group, then other granted DDR on the same socket.
Linux discovery uses the template's qualified socket ancestry. Without that
evidence only the service group is eligible within the region. Explicit DDR
outside the job region follows these tiers. Use ResourceView.borrow_pools for
external placement accounting. allocation_tiers describes priority only. Graph preparation tries the shared mapping
layout and completes local planning and admission before considering a wider
allocation scope. The physical resource graph, per-NUMA capacity accounts,
and permissions to access existing mappings remain intact.

Same-host participants pass one private job-local `capacity_directory` and consistent physical limits; the
C++ authority admits their physical roots atomically. `capacity_authority()`
returns its opaque launch identity, or no identity for independent accounting.
Same-host sharing participants must agree on this identity before exchanging
roots; it is excluded from persistent cache keys. Reusing an arena's cached
block does not reserve its capacity a second time.

Automatic root growth samples Linux free capacity and records its pending grant
inside one shared-authority transaction. Concurrent participants cannot invalidate
that admission by committing another root between sampling and reservation.
Pending grants continue to cover materializations until their physical roots are
committed. Explicit graph reservations retain the supplied budget epoch and
reject stale plans; automatic growth does not refresh an explicit plan's epoch.
Callers that only need a feasible exact recipe can pass an absent epoch to
`reserve()` (`None` in Python). The authority checks current capacity and all
overlapping limits within the same transaction that publishes the reservation.
The graph planner uses this mode for an already chosen placement and replans
when its exact recipe cannot be admitted.
If admission needs to use a participant's unused automatic credit, it withdraws
only the relevant credit when publishing the plan. A failure before publication
restores that credit.

Prepared graph sessions first admit the native layout, then try to reserve the
whole-invocation framework bound. If that bound exceeds capacity and all ranks
have bounded execution windows, they release the provisional grants and admit
each window as it begins. Permission and uncertain-commit errors still fail the
invocation. A managed framework arena consumes the reserved credit as needed.

`refresh_available()` takes a new Linux free-memory sample between physical
materialization transactions and advances the local budget epoch. Call it before
a new planning session when other allocations may have changed system capacity.
The independent-process ledger otherwise retains its last sample, minus its own
new commitments and pending grants. A shared authority also checks a fresh Linux
sample when admitting each new root. Neither a query nor an unbacked VA reservation
holds physical memory; use a capacity lease or arena preallocation for that.

Static cache identity uses `group_hard_limits()` and the authorized resource
view. It does not acquire a live shared capacity sample. For a backing-only
framework lease, `reserve_arena_budget` pins usable cached ranges and admits
the remaining demand through the same shared placement transaction as
split growth. Releasing a provisional lease returns both kinds of capacity.

Linux free-capacity samples exclude zone high watermarks, protected low-memory
reserves and the reported per-CPU counter uncertainty. They use the lower of
this zone headroom and node `MemFree`, without estimating reclaimable pages.
These are live capacity samples; physical commitments still require admission.
Rejected physical-free admissions report the group, requested bytes, sampled
free bytes and pending bytes from the same locked transaction.

`observe_external(view, range)` samples actual resident page placement without
touching or migrating pages and without a capacity charge. Its offsets are
relative to the supplied range. It ignores a caller's `known_pool` hint:
unfaulted pages, unavailable queries and ambiguous backend bindings leave gaps
and `complete=false`. Use this cold-stage observation when costing external
buffers; it is not a lasting placement or ownership guarantee.

Hardware TOML describes the machine; application-policy TOML describes limits,
initial reservation, growth and idle retention. Participant identity, process
CPU grants and the job-local authority directory are launch parameters.

## Allocation and mapping

Direct allocations and `MemoryArena` use the same native ledger as graph plans.
An allocation returns a page-aligned pointer, placement and export/remap
capabilities. Derived slices, mappings and in-flight operations retain their
physical root independently. `trim()` returns wholly idle arena growth chunks.
Logical page alignment and actual physical page sizes are reported separately.
`BackingMode` selects the mapping contract. `private_memory` uses private FD
backing with local aliases; `shareable_remappable` also supports same-host
export/import. `private_movable` owns anonymous pages with one active mapping
per whole root. It supports ordinary Tensor views at that mapping, quiescent
whole-root moves and transparent huge pages when the kernel provides them.
If a source range spans multiple VMAs and the kernel rejects a whole move
with `EFAULT`, the backend retries on page-aligned subdivisions while both
ranges remain locked and quiescent. Failure of a later subdivision rolls
back the earlier moves. A single-page failure propagates, and uncertain
reservation ownership or failed rollback still triggers fail-stop.
It excludes export, partial mappings, simultaneous VA aliases and fork
inheritance. Acquiring any mode materializes its pages before returning;
requesting a larger logical quantum does not promise physical huge pages.
Transparent coalescing does not increase the pool's declared mapping quantum;
when explicit small and large mapping formats coexist, that quantum remains
the largest declared format.

A planned allocation separates address reservation from physical commitment:

1. Validate a `MemoryRecipe` containing integer offsets, roots and mappings.
2. `prepare_addresses()` reserves inaccessible virtual ranges without backing.
3. `reserve()` admits the physical demand, with an optional snapshot epoch check.
4. `acquire_backing()` commits the admitted roots, then `bind()` maps them.
5. Fence all users before `unbind()` or quiescent remapping.

Imported shared ranges are checked by backend-certified physical identity and
file offsets. Their virtual addresses alone are insufficient to establish
aliasing. Anonymous operands instead use the current process-private VA byte
identity, so an external Tensor at the same VA is recognized as overlapping.
The stable root identity used for capacity accounting remains separate.
Linux shared publication names use a PID and kernel UUID, so independent local
SDK consumers in one process do not compete for a DSO-local counter namespace.
Event failure or cancellation authorizes reuse only after accesses
have stopped. Serialized plans contain offsets and symbols, never live pointers.

An aborted communication operation can still complete the collective shutdown
handshake once all local work and page-exchange leases have stopped. Each peer
removes imported aliases before publishing its stopped acknowledgement; only
all acknowledgements authorize root refunds. Missing peers or active leases
keep their roots charged. Abort alone neither proves shutdown nor forbids it.
If participants exit without that proof, named shared backings can outlive their
processes. Recovery requires the job owner to establish that all participants
have exited and match each file's host boot, inode and creator receipt before
unlinking it. Dead-owner metadata alone never authorizes automatic refund.

`mapping_capabilities(view, pools, mode)` reports the selected contract.
`partial_backing_map` and `multiple_mappings` distinguish a single whole-root
move from arbitrary FD mappings. Unsupported movable-page kernels return an
unavailable capability, allowing planning to choose another mode. Replacement
errors preserve the previous usable mapping; an unrecoverable rollback stops
the process, including when restoring the reservation would overwrite an
unrelated mapping. No ordinary error returns a damaged address reservation.

## Python ownership

The Linux host adapters return CPU tensors, including empty views, regardless
of PyTorch's default device. Prototype construction and state relocation use
the same explicit CPU storage contract.

```python
from vecops.memory import Runtime, Pool, use_runtime

runtime = Runtime.open("hardware.toml", policy_file="application.toml")
with use_runtime(runtime):
    view = runtime.view()
    budgets = runtime.snapshot(view)
    # An opaque allocation-domain ID or a singleton pool ID.
    pool = Pool.create(runtime, "working-domain", hard_limit=0.75)
    tensor = pool.empty((1024, 1024))
    # Tensor Storage and its aliases retain the underlying C++ allocation.
    del tensor
    pool.trim()
```

`use_runtime` selects the same C++ allocation authority for ordinary native
workspaces, graph programs and eager pools. It is a synchronous, thread-affine
scope; nested scopes close in reverse order. Fallback native workspace caches
retire when entering or leaving a scope. Explicit graph bindings and live Tensor
owners retain their own allocations. `default_runtime()` returns the same native
default authority used by calls outside an application scope.

`Runtime.contract()` records stable topology, process grants and configured
limits for frontend caches. It excludes live usage, addresses and ledger epochs.
Every physical instantiation still performs fresh admission.

## Graph compiler boundary

`vecops.planner.GraphMemoryCompiler` is Python graph policy over public runtime
queries. Its `BufferRequirement` unifies tensor storage and operator workspace.
Native packing indexes merge address intervals and find aligned gaps using
the same half-open lifetime and first-fit rules as the Python fallback.
`CompiledMemoryProgram` contains a native recipe and buffer offsets;
`PreparedProgram` reserves addresses, materializes the recipe and creates Tensor
views that pin their actual binding, including escaped outputs.

`VirtualRegion.base_alignment_bytes` is an independent minimum absolute VA-base
alignment. Zero uses `page_bytes`; otherwise it must be a power of two and the
effective minimum is at least `page_bytes`. This changes only VA reservation,
not the logical mapping quantum, region byte size or physical backing charge.
The graph compiler propagates its strongest buffer-address alignment per slab,
so aligned offsets also produce aligned actual pointers for small regions.
The Linux page store's `reserve(bytes, page_bytes, base_alignment=0)`
implements this contract; its large-region THP preference is unchanged.
Serialized recipes require this field, including an explicit zero for the
default. An already prepared weaker region
cannot bind a recipe requiring a stronger base guarantee.

`GraphCapture.prepare_torch()` performs graph rewrites and describes native
workspace without allocation. Compile its final `memory_requirements()` before
binding that same prepared graph. `compile_model()` links explicitly named
storage across calls and reuses transient space only under a declared serialized
schedule. Provider state that survives calls is retained until its owner closes.
For unspecified backing, a single-pool slab without export, a sharing contract
or independent page mappings uses `private_movable` when its public capabilities
permit it. Explicit modes remain authoritative; shared, independently remapped
and interleaved slabs retain the shared FD mapping contract. Each movable slab
gets its own whole root; capacity is charged once, including while it is parked.
See [the Python guide](Python.md) for complete preparation and replay examples.

## Device copies

`LinuxRuntimeOptions.transfer_queues` explicitly binds device methods and graph
agents/controllers to an optional `LinuxSdma.h` executor. Copy registrations and
operand owners survive until SDK completion is proven. Failed submissions with
unknown quiescence remain unavailable for reuse and are visible through
`poll_linux_transfer_quarantine()`; no CPU fallback occurs. See
[the implementation guide](MemoryResourceMigration.md#optional-linux-sdma-execution)
for installation, progress and permanent-device-error lifetime rules.

## Measurement

The separate `vecops-memory-bench` tool measures NUMA routes, directional and
shared bandwidth, latency, contention, interleave and SDMA paths. Its
[tool guide](../tools/memory/README.md) defines placement, timing and byte counts.
Measured calibration and hardware specifications retain distinct provenance;
unknown model costs remain unknown.
Access estimates reference the immutable projected topology and add synthetic
path caps only to the current cost schedule. Calibrated access estimates with
concurrent activities still apply their shared-resource calibration to that schedule.
The graph compiler caches exact access-query costs as primitive values and freezes
resource-view membership within each compile attempt. Whole successful scores
also reuse the original ordered-consumer sum for identical endpoints, extents,
traffic and cost contexts. Every new compilation
refreshes these cold caches; admission still uses fresh ledger snapshots.
Within one packing pass, buffers that leave the accepted physical placement
and charges unchanged reuse its capacity check.


## Inspection

`vecops-memory-info` prints the current public agents, pools and capacity groups,
plus backend descriptors for diagnostics. Select allocations by an opaque pool
ID, for example `--pool 'host-memory[0]' --allocate '64 MiB'`. With a hardware
file, add `--hardware FILE`; policy and calibration file arguments have the same
meaning as the C++ runtime opener. Capacity displays use GiB, not raw rates.


## Reserving a compiled graph before mapping pages

`PreparedProgram.admit()` holds a pending capacity lease without acquiring
backing pages. `materialize()` uses that lease; `close()` releases an unused
lease. `GraphMemoryCompiler.prepare_model(..., serialized=...)` combines model
planning, address reservation and admission. A restored layout is a candidate.
Admission checks the current native budget, and a capacity rejection of a cached
candidate releases all provisional grants in its preparation cohort before a
fresh placement. Verified capacity changes can also trigger replanning.
Invalid recipes, permissions and actual backing failures propagate to callers.
Pure `compile_model()` remains available when the caller manages admission.

Linked views of a single storage charge its physical backing once. Copies and
concurrent buffers have distinct ranges and each contributes to capacity.
Virtual address reservation is accounted separately. Pool candidates must lie
in the caller's allocation grant. Linux regional scopes include outside NUMA
pools only when `borrow_numa` explicitly grants them.

`PreparedProgram.export_backing_range(buffer, byte_offset=..., size_bytes=...)`
returns page-aligned slices of a materialized, independently mapped buffer in
logical address order. Each tuple contains the backing owner, byte offset
within that backing, and byte count. The same validation checks single and
multiple backing slices. It requires complete logical coverage and rejects
overlaps, holes, misalignment, and repeated physical pages. The returned
owners keep those physical pages charged and available after the program closes.
Keep them until each recipient finishes importing or the transfer is abandoned.

## Runtime ownership across Python extensions

`MemoryRuntime.export_bridge()` returns a process-local capsule named
`vecops.memory.MemoryRuntimeBridge.v1`. The communication extension imports this
capsule rather than asking its own pybind registry to cast a runtime registered
by another extension. The descriptor in `memory/RuntimeBridge.h` checks its type,
descriptor version, C++ runtime interface revision, pointer width and standard
library ABI before acquiring an owner reference. Exporter callbacks retain and
release the native runtime; deleting the Python runtime or capsule cannot
invalidate an importing backend. No runtime address integer is accepted.

This bridge does not serialize runtime handles and is not an ABI-stable C memory
API. Its interface revision must change when the runtime vtable or argument and
result ABI changes. All participants use matching SDK interfaces and a compatible
C++ standard library; their Python binding registries may differ.


## Placement requests and redeemable capacity

Use `memory.empty(..., placement=memory.prefer("hbm", locality="local"))`
for a soft preference or `memory.require(pool)` for an allowed pool constraint.
A hardware key expands to the target's pool IDs. Local and die selectors are
relative to the execution grant. `Pool.empty` further restricts candidates to
that arena, and `memory.empty` can fall back to another authorized arena.
`allow_split=True` can assemble a continuous range from multiple pools in
one arena. Exact weighted layouts still use `PlacementPlan`.

`set_placement_hint(tensor, hint)` applies to graph-owned storage during
capture. Aliased tensor views share the hint. For a live tensor use
`relocate(tensor, hint)`, which copies into a new contiguous storage and
returns that tensor. Existing aliases and graph bindings keep the source.

An arena-backed framework budget uses the graph's bound on overlapping phase
lifetimes. When a whole-invocation reservation exceeds local capacity,
sessions with common phase checkpoints first probe incremental allocations
against the admitted roots. Each participant takes its maximum request between
checkpoints, including independently scheduled tails. The vote holds all
provisional leases concurrently and refunds them before the next probe.
A failure rejects preparation. These probes do not reserve future physical
pages or model every still-live eager allocation. During execution a shared
window can reserve its bound locally when its participants enter together. If a participant cannot fund that bound, all participants
refund the provisional credit and admit actual allocations as needed.
Independently advancing phases also admit actual requests as needed.
An on-demand window activates an empty arena budget. It holds no capacity
credit and keeps the usual allocation tiers. Backing freed within the window
can be reused by the next operation without new admission or physical page
commit. Idle backing stays subject to pressure-driven reclaim. When the window
ends, the arena applies its ordinary idle limit to whole unused chunks.
A successfully reserved budget transfers to the active arena before execution.
Arena growth converts that reservation to backing with the same
capacity charge. End the scope with `finish_budget` to release unused credit.
Materialized ranges retain their allocation and ordinary arena lifetimes.

## Forecasting demand during a variant switch

The residency forecast starts with physical backing bytes per pool. For a
changed single-pool private slab it considers aligned view ends and the peak
live payload over half-open intervals. Equal or smaller views can still raise
that peak. New requests confined to one pool contribute only the excess peak
after existing reservations. A removal alone cannot increase demand. Pool
groups and shared capacity constraints apply after aggregation.

A missing growth signal gives no authority to reuse a placement. Segmented,
shared and ambiguous placements require the real proposal and admission
checks. An owned program enters the rollback stack before materialization.
Borrowed prepared programs retain their original owner. Each successful
binding must identify a call in its linked program.
