# Runtime, declarative kernels, and artifact ABI

The runtime is framework-neutral.  It sees only non-owning tensor metadata,
scalars, a declarative `KernelDef`, and a caller-selected artifact provider;
it never depends on Torch, NumPy, or an owning tensor class.

## Main objects

| Object | Owns | Does not own |
| --- | --- | --- |
| `TensorView` / `ArgumentMetadata` | shape, stride, dtype, and positional metadata | Tensor allocation |
| `KernelDef` | declarative parameter rules and named value vocabulary | Invocation metadata or storage |
| `KernelCall` | supplied metadata and explicitly supplied values | inferred values or a compiled module |
| `BoundKernel` | normalized arguments and complete specialization identity | Tensor allocation |
| `Operator` | schema, recipes, dispatch policy, and provider | Executables returned to a caller |
| `Executable` | a shared `LoadedModule` DSO handle | Tensor allocation or workspace |

`TensorView::sizes` and `strides` use elements.  `byte_offset` and workspace
sizes use bytes.  A `TensorView` must grant `VECOPS_TENSOR_READ` for `Input`,
`VECOPS_TENSOR_WRITE` for `Output`, and both for `InOut`; the flags are access
declarations, not synchronization.  A caller must synchronize overlapping
writable storage.

Explicit DSL resident teams use the existing size-versioned team executor
capability, not barriers on logical task callbacks. A worker failure cancels
the native team's barriers. Team count respects current capacity/budgets;
collective scalar slots belong to one invocation and cannot be reused until
all readers finish. `execution/Atomic.h` exposes checked-alignment scalar
atomic_ref operations for 32/64-bit integers and float/double, with old-value
returns and documented NaN comparison semantics. These are thread-level
primitives, not a cross-process coordination API.

## Same-node shared-page collectives

`vecops.distributed.PageExchange` prepares fixed shared-page aliases for a
same-node process group. In AllToAll, the producer writes one block per
destination. Source placement keeps writes local and allows peer reads.
Destination placement moves the peer access to the producer's stores.
In AllGather, each rank writes one source-owned block. Every consumer sees
the same physical blocks through a read-only rank-major view whose leading
stride includes page padding.

Each slot follows `begin → direct producer writes → publish → consumer reads → retire`.
Compile graphs with the shared tensors as fixed external bindings. The
compiler checks phase order, read-only consumer access and that the aliases
stay within the invocation. It can include all three synchronization operations in the same native
execution island as the producer and consumer. It fences the team before
publishing writes or retiring reads, and before workers use acquired pages.
Keep alias use inside its lease and finish asynchronous access before
retirement. Copy to separate storage when the result needs to outlive the
lease or be independently writable. Preparing the aliases maps pages once.
Replay neither remaps them nor copies a collective payload.

Ordinary compiled AllGather and AllToAll can use these aliases when the
compiler proves that one native producer defines the entire private send
storage and that all readers of the receive storage finish in the same
resident team. It accepts equal page-aligned rank blocks, including a dense
storage where peers are interleaved by uniform page-aligned stripes. External
outputs, writable consumers, ragged splits, and incompatible strides retain
their ordinary copy semantics.

For performance calibration, set `VECOPS_SHARED_PAGE_AUDIT` to a writable
prefix and run the same representative graph with
`VECOPS_SHARED_PAGE_CALIBRATE` set to `copy`, `source`, or `destination`.
Use a separate output directory for each route and verify numerical results.
Timing starts on the resident team before the producer and ends after the
consumer and the graph's last-reader fence. The shared path also includes
publication. The traces record per-rank elapsed microseconds and exclude
compilation and host argument binding. Set
`VECOPS_SHARED_PAGE_CALIBRATE_CASES` to a comma-separated list of case keys
to limit the comparison.

Build a profile with `python -m vecops.distributed.shared_calibration --copy
DIR --source DIR --destination DIR --output PROFILE`. Set
`communication.shared_page_profile` to that file and remove the calibration mode for
production. Relative paths resolve against the communication policy file.
Group construction checks the profile digest across ranks. Regenerate old
profiles using the current `vecops-shared-page/3` schema. The compiler matches
the rank geometry, memory placement, team, copy route and executed binaries.
For DSL kernels the key includes the declared entry, the module retained by
the prepared lease, the adapter and the resident callback provider. Relocating
identical binaries can change dispatcher tokens without invalidating a match. It selects a shared route when
every measured batch clears the configured minimum gain. It uses the copy
plan when evidence is missing. The same resource program places the
exchange's physical owner and ordinary tensors. It may reuse compatible
ranges across disjoint lifetimes after the last-reader fence. Its imported
logical alias needs no local allocation.

## Communication progress

`ProgressExecutor` owns nonblocking advancement for one rank. Its typed
transport sources hold their descriptors and completion state. A source
agrees to return after a bounded submission wave and an available completion
probe. The executor rotates starting order so concurrently active sources can
advance without splitting every driver's preferred wave into single messages.

With one dedicated CPU the same worker submits SDMA requests and advances
nonblocking MPI requests on the selected provider. The worker spins throughout
replay when a lowered graph can launch asynchronous communication or contains
an operator with unknown effects. Eager execution and graphs with only compute
and known synchronous SHM operations use a short spin followed by a park when
idle. A synchronous operation that submits a device copy wakes the worker and
waits for its completion. The owning progress thread publishes the terminal
SDMA batch status with release ordering and wakes the submitting thread,
which observes completion with acquire ordering before retiring the batch.
This process-local wait uses standard atomic waiting when available and the
32-bit parking primitive on older standard libraries.

When the MPI ingress queue fills, only its producer waits for the queue head
to advance. Separate threads can wait on batches from the same engine, so
batch completion advances a shared 64-bit generation and wakes all waiters.
Both counters keep their original width on older standard libraries, where
the blocking operations park through a process-local condition variable.

The `vecops` process group applies the same cold range planner to eager
collectives and graph bindings. A shard names an input extent and its final
readers. Across host, socket, die, and NUMA boundaries the planner can choose
one ingress per subdomain and relay from its written output slice, or deliver
directly to the readers. Each relay depends on the action that made its input
slice available. Source and destination host identity determines whether an
edge uses the local communicator or remote MPI. Same-host edges never enter
the MPI request stream.

The rank progress owner admits newly ready MPI edges, publishes shared-backed
receives and retires completed DMA without waiting for collective completion.
It uses bounded, nonblocking transport admission. Packing, placement queries
and compute-team copies run on the caller's compute team. A direct shared
ingress keeps its backing until both the ingress output and the local readers
have finished with it.

The planner estimates dependency-aware makespan using the MemoryRuntime
resource model. NICs are scoped by discovered PCI and NUMA attachment. Every
MPI flow consumes endpoint TX and RX budgets, including common host and
eligible-device-set envelopes. Unknown port assignment cannot imply exact
striping. A costed route references the group's bound payload pools and is a
reference when final buffer placement is unknown.

Local actions also carry the binding's allowed mechanisms. A direct view is
available only to a final consumer with a read-only lease and a known access
count. Explicit materialization and device copy require the matching operand
placements and provider capability. The planner compares only complete
costs and keeps the native execution choice when those facts are missing.

Mixed allreduce forms host-local partials in bounded chunks. Each chunk
selects its owner using actual host membership and exchanges partials through
the range planner. Host-only broadcasts disseminate results. The next local
chunk can start before waiting for the prior chunk's remote partials. The
cross-host floating-point reduction combines host partials in fixed host
order, which may produce different roundoff from a rank-sequential sum.

An idle spin checks the notification epoch. Queue publication signals that
epoch after publishing the request. The worker visits the sources again when
the epoch changes, or while a source reports pending work that needs further
visits. This avoids polling empty transport queues between requests.
With zero dedicated CPUs the initializing thread submits a first wave and
advances work between captured kernels and while waiting for the required
completion. If an embedding runs a resident team entirely on other threads,
the caller advances work when the team returns. Logical team IDs do not
determine communication ownership. Pure compute and SHM launches without an
asynchronous provider carry no transport owner.

Graph launches and waits keep operand lifetimes visible to the memory
planner. Successful wait releases the provider's retained operand leases.
Before a different MPI runtime can own the CPU, close communication
admission and drain all issued requests at a common boundary. Establish
exclusive ownership of the MPI library when the provider only supports
`MPI_THREAD_SERIALIZED`.

## KernelDef binding

A `TensorDef` coordinate is one of: fixed integer, named `ConstInt`, anonymous
`ConstInt`, anonymous `Dynamic`, or named `Dynamic`. Tensor dtype is fixed, a
named `DType`, or anonymous specialized dtype. Named specialization values
must be declared in `KernelDef::values`, even when they are referenced only by
kernel C++ through `vecops::spec`.

A named Dynamic enforces equality between all occurrences in one call while
retaining its alignment and inclusive bounds. Its observed value is kept in a
separate per-bind environment: it is never accepted through
`KernelCall::values` and never enters the specialization key. Declarations of
the same runtime symbol must have identical constraints.

`bind_kernel_call` works in two phases:

1. It starts with `KernelCall::values`, fills omitted optional/default
   positional arguments, and observes specialization values and named Dynamic
   values from every present tensor. Repeated observations must agree.
2. It verifies all values are now known, evaluates Dynamic alignment/bounds,
   validates metadata and access, and emits deterministic named/anonymous
   specialization identity.

This deliberately does not need `TensorView::data`.  It can therefore select
or compile an executable from `TensorMeta` before an output allocation exists.
Actual `Executable::invoke` checks storage before entering the artifact.

`Dynamic<alignment, lower, upper>` has inclusive bounds. Its expressions may
be fixed integers or named `ConstInt` values; alignment must resolve to a
positive power of two.

## Dispatch and cache policy

`KernelRecipe::match` and `bind` are cheap metadata-only operations. `bind`
accepts a call that has already passed `match`. Dispatch uses
`bind_if_applicable`, which calls both operations by default. Source recipes
use the successfully bound metadata from applicability checking to construct
the artifact key. The binder formats tensor and axis diagnostics when a check
fails. `OrderedDispatchPolicy` tries recipes in declaration order. Only an
`ExecutableProvider` may perform DSO loading, cache I/O, or compilation.
Graph preparation can reuse a resolved executable for identical metadata and
execution settings on its calling thread. Each instruction creates its own
grid and workspace lease, and communication providers keep their own rules.

`ArtifactExecutableProvider` has three persistent-cache policies:

| Mode | Cache read | Build callback | Persistent writes |
| --- | --- | --- | --- |
| `CacheOnly` | Yes | Never | Never |
| `ReadWrite` | Yes | On a miss | Atomic staging-and-rename publication |
| `CompileOnly` | No | Every resolution | Never |

All modes may keep a successfully loaded executable in the provider's in-memory
memoization.  The persistent key includes the bound recipe identity and the
application namespace; applications must use distinct namespaces for
incompatible target, compiler, or SDK populations. Resolution is coordinated
per persistent key: identical concurrent misses share one in-flight result,
while different specializations may load or compile concurrently through the
same provider. ReadWrite publication atomically claims a randomized staging
name and retries existing names, including abandoned staging entries. Eager
and batch writes hold the same filesystem lease per cache key and recheck the
cache after acquisition. The lease stays valid across job-local aliases of
the same shared filesystem entry, and the operating system releases it when
a writer exits. Publication makes the validated output visible by atomic rename.
When the exact input manifest is present and the kernel library was removed,
publication hard-links the staged library into that entry without replacing
another writer's file.

Batch preparation separates this boundary into `lookup()` and `adopt()`.
`lookup()` performs only memory/persistent-cache resolution and never invokes
the build callback. Cache misses are bound and compiled together; `adopt()`
then validates, atomically publishes in ReadWrite mode, and memoizes the
result. Ordinary `resolve()` retains its synchronous behavior for calls made
outside a batch.

## Execution parallelism and the Torch bridge

The Torch adapter registers the mutation and alias schema from the same
`KernelDef` that binds the native call. Writable tensor arguments are
caller-owned and the dispatcher operation is void. CPU and metadata dispatch
use the same argument order. Bridge materialization establishes schema,
metadata and CPU implementations together and removes partial registrations
if any member of the preparation batch fails.

The dispatcher runtime also creates eager binding guards for ordinary CPU
strided Torch tensors. A guard copies shape, strides, dtype, device, gradient
and inference metadata and retains the exact Tensor type. The dispatcher
continues to validate and run the chosen operation. Fake, sparse and subclass
arguments use the ordinary specialization path. Installed and on-demand
adapters use the same matcher in the shared Torch runtime library. The runtime
receipt identifies its private tensor metadata ABI independently of the C
operator registration ABI.

`VecopsThreadPoolV1` is a synchronous executor for dense logical task IDs. An
embedding supplies it through `VecopsExecutionContext::thread_pool`, together
with an optional `requested_threads`. The effective execution parallelism is
the requested value capped by the pool's reported capacity. Logical tasks are
not physical-thread identities: a pool may run several task IDs sequentially
on one physical worker.

V1 minor 1 appends an optional, size-checked `team_executor` pointer. A
`VecopsTeamExecutorV1` supplies concurrently resident workers with dense stable
ids and a cancellable, reusable happens-before barrier. Logical tasks alone
do **not** provide this capability: putting a barrier inside several tasks
that share one physical worker can deadlock. Old V1 providers stay valid.
The native provider implements teams; current Torch/OpenMP providers keep
their logical-task API and generated grids fall back to individual regions.

Linux AArch64 vector lengths are per-thread and SVE VL need not equal SME SVL.
Logical-task and resident-team dispatch capture the caller's pair. Worker entry
checks it using architectural reads; only a mismatch invokes `prctl` to select
the exact lengths. Worker exit restores its original lengths and inheritance
flags, including exceptions. Unsupported lengths or OS rounding are errors.
`execution/VectorLength.h` exposes `current_thread_vector_lengths()` and
`ScopedArmVectorLengths` for embedding code; the latter must run outside
streaming mode and with no live vector, predicate, or ZA state spanning it.
Generated source-kernel adapters cheaply validate their compile-time VL/SVL
pair on every entry. If the caller changes it, obtain the corresponding kernel
again through `T.jit` or `T.compile`; a stale fixed-geometry kernel never runs.

Direct Python/NumPy calls receive the lazy `vecops_cpu_thread_pool_v1()` facade.
Its capacity follows the calling thread's affinity, physical cores, cgroup v2
CPU quota (cached for at most one second), and `VECOPS_NUM_THREADS`. An explicit
budget may use SMT but cannot exceed the allowed CPU count/quota. A malformed
environment budget conservatively reports one worker. Pools are created only
for selected parallel work and cached by geometric capacity plus CPU set,
so varying task counts under a fixed budget do not create a separate pool for
every worker count. Only the requested prefix participates; default
pinning uses distinct physical cores before SMT siblings. The caller is
worker zero and may be temporarily pinned during a submission, with its
original affinity restored on return, including exceptions. Worker mailboxes
wake only selected participants. Inactive workers do not acknowledge each
submission. Resident barriers acquire each lane's publication through the
team's prepared barrier plan.

`vecops_cpu_thread_limit(n)` returns the previous calling-thread budget;
zero selects automatic capacity. Python exposes a nested, exception-safe
`with vecops.cpu_thread_limit(n):` scope and the read-only
`vecops.cpu_thread_pool_capacity()`. These do not mutate global environment,
Torch's team, the legacy fixed native pool, or the caller's persistent affinity.
Separate processes should use spawn/forkserver with disjoint CPU affinities
or explicit per-process budgets. There is no cross-process work queue,
automatic NUMA placement, or support for inheriting live workers across fork.

The shared Torch adapter registers each namespace, name and schema using an
immutable descriptor with the operator's runtime handle, argument and
specialization order, output indices and thread-pool context. The CPU
implementation reads Torch's boxed stack and borrows tensor data and metadata
for the VecOps call ABI. The Meta implementation returns the existing output
arguments without accessing storage. Multiple registrations share one DSO
and keep independent operator state. Re-registering an operator with a different
handle is rejected.

The cache identity covers the adapter source, ABI headers, Torch installation,
C++ toolchain and OpenMP runtime. Cache-only lookup uses an attested artifact
without building or writing one.

The adapter uses Torch's intra-op runtime by default. It reports
`at::get_num_threads()`, detects an existing `at::in_parallel_region()`, and
submits work using `at::parallel_for`. When Torch identifies its packaged GNU OpenMP runtime and
the selected C++ compiler is Clang, the adapter calls `GOMP_parallel` from that exact packaged runtime; it does not enable
compiler OpenMP or link a second runtime. This adapter matches ATen's
grain-size-one chunking, lazy thread initialization, thread-ID and parallel
guards, nested serialization, and post-join exception propagation. Before
using it, vecops verifies the packaged library is already loaded, checks with
`dladdr` that each required GOMP/standard `omp_*` symbol resolves to that exact
file, and confirms its maximum team size matches Torch's reported setting.
Those function addresses are installed directly into the bridge, so loader
symbol interposition cannot redirect worker IDs or nested-region checks to a
different OpenMP runtime. The library's content identity participates in the
bridge cache key and publication guard.
Unknown or ambiguous runtimes fail with an actionable error instead of
silently switching compilers or running serially. The direct GOMP entry point
is a GNU runtime ABI boundary, so it is intentionally limited to the
validated packaged runtime path. Select the adapter compiler with `CXX`.

Set `VECOPS_THREAD_POOL=native` before importing vecops to inject the optional
process-local persistent pool into the shared Torch adapter. The pool is
created once in the `_C` module, uses `VECOPS_NUM_THREADS` when set (otherwise
`torch.get_num_threads()`), and parks its worker threads after a short bounded
spin so idle vecops workers do not compete with Torch OpenMP work. On Linux,
workers 1..P-1 are pinned across the process's allowed CPU set; the submitting
thread's affinity is restored after each submission so later compiler
subprocesses do not inherit a single-CPU mask. `VECOPS_THREAD_POOL_CPU_LIST` overrides the detected set with
an explicit comma/range CPU list when the submitting thread was already pinned
before the legacy pool was created; the adaptive direct-call facade instead
requires that override to lie inside the caller's affinity. `VECOPS_THREAD_POOL_SPIN_COUNT` controls the bounded spin
before parking and defaults to 256. This mode is opt-in because a workload
with substantial interleaved ATen work can still prefer Torch's shared team.
Kernel ABI 4 requires a module geometry binding before configuration.
Set process affinity and isolation policy before the first hardware query.
The host supplies its cache geometry and control-block isolation through the
descriptor. A module rejects conflicting geometry on a later load. Changes to
team membership still require a fresh placement decision.

Torch replay ABI 3 consumes logical plan and collective handle slots. The
binding step supplies the matching live leases and predecessor IDs. Each slot
must be consumed exactly once. Executor recipe v4 contains no live addresses
or placement-specific wait lists. Rebuild older runtimes and their artifacts
before using cache-only execution.

Native and Torch resident teams use the same monotonic barrier implementation.
Preparation keys the plan by the actual team placement and membership. A
single known NUMA uses the intra-NUMA isolation size. Multiple or unknown
domains use the inter-NUMA isolation size. Workers first-touch their own
signals when a team binding is created and publish initialization through a
one-shot countdown before entering their callbacks. Hot waits use acquire/release signal
publication and polling. Teams whose lanes may share a CPU periodically yield.
If a callback throws, polling lanes observe cancellation and the entire
binding is retired after all callbacks leave.
Leaving a team joins its callbacks; the persistent worker threads are retained
and revert to their separate bounded idle spin/parking policy. Thus the default
does not keep workers actively spinning across intervening ATen/communication.
Select the process-local provider with `VECOPS_THREAD_POOL`. `native` uses
the private pool, `torch-resident` uses Torch's resident OpenMP provider,
and `torch` uses ordinary Torch intra-op tasks for source operators.
With one requested worker, `torch-resident` enters the callback on the caller
with the Torch parallel guards and an immediate barrier. It skips OpenMP team
creation and placement lookup for that invocation.

For a bounded model region containing many short native submissions,
`vecops_native_thread_pool_begin_active(threads)` and
`vecops_native_thread_pool_end_active()` keep that same worker team spinning
between phases. Calls may be nested. This avoids repeated park/wakeup latency,
but the region must not cover parallel Torch/OpenMP work on the same CPUs.
Python callers should use `vecops.native_thread_pool_region(threads)`, whose
`finally` path always balances the region.

A non-Torch embedding may provide another `VecopsThreadPoolV1`; the optional
standalone OpenMP provider is one such implementation, not an implicit
dependency of generated kernels.

For source kernels, effective parallelism is part of compilation.
Batch preparation and `Operator::resolve_artifact(call, width)` use the declared
target width even on a preparation thread with a smaller CPU grant. This also
applies to explicit Python artifact lookups for exported lanes and Torch
transfers. The lookup grants no execution resources. Ordinary `resolve` and
`invoke` still cap the requested width at the executing provider's capacity.

This remains the default for existing C++ recipes. `KernelDef.runtime_parallelism`
opts a runtime scheduler out of this specialization: its generated
`spec::Parallelism` is one and artifact/hot-call identities do not vary with
the execution budget. CPU DSL definitions opt in automatically. The actual
size-versioned call context still reaches each invocation, so changing thread
budgets or affinity does not trigger JIT compilation. Such a kernel must not
use `spec::Parallelism` for compile-time workspace sharding.

```cpp
constexpr nint_t P = static_cast<nint_t>(vecops::spec::Parallelism);

workspace.parallel_lanes<P>(
    [&](execution::TaskContext<P> task) {
      // Exactly P stable logical lanes; task.lane_id() is a scratch identity.
    });

workspace.parallel_for<P>(nint_t{0}, end, cint<32>,
    [&](execution::TaskContext<P> task, const auto& item) {
      // item is [begin,end), clipped only for the final program.
    });
```

`parallel_lanes<P>` submits exactly `P` logical lanes. `parallel_for<P>` first
turns `[begin,end)` into fixed-size range programs, balances contiguous program
ID intervals over those same lanes, and lets each lane execute zero or more
programs sequentially. `RangeWorkItem` exposes `program_id/count`,
`begin/end/extent`, the Meta-preserving `chunk()`, and `is_full()`. Full and
tail items intentionally share one callback instantiation; this API does not
silently duplicate a tile kernel for a specialized tail.

The compile-time `P` is also the replica count expected by
`worker_tensor<T,P>` and prepared operators. `TaskContext<P>::local()` selects
that lane's stable replica. Do not substitute an OpenMP thread number: the ABI
does not promise a one-to-one mapping between logical lanes and physical
workers.

Runtime operator resolution specializes a source recipe with effective `P`
before artifact lookup/build. The suffix `$Parallelism=i:P` enters the binding,
specialization, and artifact keys, and generated `vecops_spec.h` exposes the
same value as `spec::Parallelism`. Changing Torch's intra-op thread count thus
selects a distinct compiled artifact rather than reusing code whose task split
and scratch replicas were compiled for another `P`.

Batch precompile distinguishes build concurrency from execution parallelism:
`parallelism` controls concurrent compiler jobs, while
`execution_parallelism` chooses `P` (defaulting to `torch.get_num_threads()`
when Torch is loaded). They are not interchangeable tuning knobs.

Graph byte transfers carry lane and grain choices at binding and replay.
Layouts and those plan choices share one copy artifact per effective team,
backend and vector-state contract. Raw copy callbacks resolve that same ABI.

`MemoryRuntime::describe_external_batch` describes live owned address ranges
against one observation of the current Linux mappings. Each range is
validated independently. The observations belong to the current binding and
may not be used as authority after remapping.

`SourceKernelRecipe` owns a cold-build input validator shared by its bound
specializations. A compiler batch checks each independent validator owner once
before building and freshly again before publication; separate recipes retain
their own checks even if their artifacts are deduplicated. These source and
toolchain checks never replace per-call metadata/relationship binding. Their
results are local to one boundary, not cached across boundaries or batches.

## C ABI split

`CallAbi.h` owns the shared data records (`VecopsCall`, tensor/scalar values,
errors, dtype, and status codes). Every caller sets each record's `struct_size`
and keeps pointers valid until its synchronous ABI call returns.

It also defines `VecopsWorkspaceArenaProvider`, a process-local retained
callback table stored in the dedicated
`VecopsExecutionContext::workspace_provider` field. A generated DSO copies the
table, retains its context, pairs every successful arena token with `release`,
and keys plan metadata by `identity`. Embedding `user_data` remains independent.

`KernelAbi.h` is the artifact-DSO protocol. A DSO exports exactly
`vecops_kernel_query_v1`, which returns a static `VecopsKernelDescriptorV1`.
The descriptor's major version, record sizes, parameter requirements,
dimension relation expressions, and callback pointers are validated at load.
The descriptor stores exact derived sizes/strides and repeated runtime-axis
equalities. The checked Executable entry validates them before invocation or
plan preparation, using the same checked signed arithmetic as definition
binding. Validated framework bridge and prepared replay frames reuse their
binding proof. Artifact ABI 3 includes the relation table and has its own
artifact cache identity. The workspace callback reports an external byte
count; generated source kernels use WorkspaceContext internally.

`OperatorBridgeAbi.h` is the process-local framework protocol. The Torch
adapter uses an opaque handle to enter a Python-owned `Operator`. That
handle must not be stored after the owner goes away. It is not part of an
independently distributed kernel artifact's ABI.

The Python extension keeps up to 128 exact call signatures per thread for
this process-local bridge. After a slow invocation has resolved and validated
an `Executable`, a matching context-free or arena-provider,
zero-external-workspace call may reuse that executable directly. The signature
excludes tensor data addresses and runtime scalar payloads, but includes tensor
kind, dtype, device, access, shape, stride, optional presence, explicit
specialization values, and effective execution parallelism. A shape,
specialization, or Torch thread-count change therefore returns to normal
operator resolution; operator destruction invalidates the cached weak owner.
Recordable instances also guard the thread-pool pointer, workspace-provider
identity and raw requested-thread budget. Changing that context retires the
old instance and prepares a new one even when tensor metadata is identical.

`VECOPS_TORCH_HOT_CAPACITY=1..128` selects a smaller cache for A/B checks.
`VECOPS_TORCH_HOT_STATS=1` enables calling-thread counters, available through
`vecops._C.bridge_hot_cache_stats()` (hits, misses, preparations, evictions and
context misses). `reset_bridge_hot_cache_stats()` resets counters while keeping
entries warm. These source-bridge counters exclude dedicated graph plan leases.

Generated artifacts with `VECOPS_KERNEL_WORKSPACE_REPLAY_V1` can bind an
optional `VecopsWorkspaceReplaySlotV1` through `VecopsExecutionContext`. Eager
`Executable` callers can set `enable_workspace_replay` to use its bounded
per-thread cache. The cache retains the artifact and matches its workspace
provider and executor. Replay validates observed dynamic axes and effective
parallelism. A resource scope that enables retention must clear the cache before
changing allocation authority. External ABI callers may supply their own slot
with the lifetime contract in `CallAbi.h`.

Materialized DSL `T.alloc` sites contribute to scratch planning. Allocations
declared outside a Grid can be shared across stages. Allocations retained
inside a Grid may be replicated per worker. Scratch capacity is derived
from tensor metadata, compile-time values or effective worker capacity.
Replay retains capacity, and each invocation initializes the live values.
The public `WorkspaceContext::thread_pool()` accessor borrows the executor for
grid/team scheduling; it does not grant workers concurrent allocation authority.
Dense manually replicated worker buffers need explicit cache-line padding when
desired, and do not imply prepared-operator phase-lifetime storage reuse.

There is no `runtime/Abi.h` umbrella. Include the protocol header that a
component actually implements, avoiding unintended bridge dependencies in an
artifact DSO.

## Optional memory and timeline observation

`VecopsAllocationObserverV1` retains its legacy workspace-allocation callback
prefix and appends optional `on_memory_event`. Consumers must check `struct_size`
before reading the tail; old callers providing only the prefix remain valid.
`VecopsMemoryEventV1` carries action (`0` allocate, `1` release, `2` region begin,
`3` region end), allocation identity, byte count and site. Pointers are transient
identities only, never permission to dereference or export tensor contents.
Callbacks may run on worker threads, must not acquire the Python GIL and must
not throw through the C ABI. `WorkspaceContext::allocation_observer()` borrows
the observer for generated scratch and execution-region instrumentation.

Python collectors anonymize allocation IDs and bound event storage; dropped
events are reported. `vecops.workspace_observer.tracking()`, `drain()` and
`drain_memory()` feed profiling/Chrome traces. DSL scratch lifetimes and
workspace allocation sites are observed, not all allocator or process memory.
Tracing is opt-in and does not imply output ordering or extra synchronization.

## Persistent grid plans

`KernelPlanAbi.h` is an optional artifact extension alongside the ordinary
run ABI. `LoadedModule::plan_descriptor()` reports availability. A
`PreparedKernel` owns its opaque instance and retains the artifact DSO;
destroying the original `Executable` cannot invalidate its code or resources.
Its external tensors remain caller-owned and must outlive synchronous execution.

`bind` checks exact captured metadata/context and patches storage addresses and
scalar payloads. `replay` executes the internal grids without decoding the
source entry again. The process-local VecOps runtime retains a prepared object
in its eager metadata hot cache for recordable artifacts. Native graph replay
owns its plan and binds the actual storage and scalars on every invocation.

Resident plans also expose `enter`, `run_lane` and `leave`. An embedding must enter
once, invoke run_lane on every real resident worker, wait for all workers to
finish (including cancellation), and leave exactly once. This protocol allows
several prepared kernels to share a resident submission. Do not implement a
barrier with callbacks that a provider may virtualize sequentially. The ABI's
`thread_pool` identifies the actual provider; check its resident-team extension.
The prepared object and all callbacks stay alive until every lane has finished.

Generated DSL plans expose synchronous replay and describe scratch using the
same ABI. The graph supplies the physical bindings before replay. A DSL plan
submits its own Grid or Team and stays outside resident islands until it
exports a resident lane entry. Eager preparation uses the same scratch
description. Metadata preparation does not execute tensor computations.

`execution::KernelSequence` provides this composition for C++ instances, with
one team sized for the largest member. Smaller grids skip extra lanes while
all lanes participate in dependencies. Logical-task-only providers retain an
explicit synchronous fallback. Instances and sequences reject overlapping use.
When a plan declares synchronous-only execution, a C++ sequence runs its
members in order outside the common team. Native graph replay uses the
ordinary synchronous plan ABI for that operator. The plan keeps the same
bindings and buffer ownership, and rejects nested replay within its provider.


Torch graph lowering recognizes recordable source operators and prepares them
from captured tensor metadata without retaining capture-time intermediate
addresses. Its native `PlanBinding` patches only current data pointers and
scalar payloads, then invokes the prepared C ABI. Exact metadata and optional
presence must already be proven by the static graph guards. The ABI's retained
lease owns the artifact and prepared state independently of Python owners.

Consecutive void/out-style prepared operators using the same resident provider
are grouped into one native island (pure Constant nodes may intervene).
One team runs their grids in order, with barriers between stages. An ATen node,
a return-producing operator, or a provider change ends the island. Metadata
views that cannot be lowered and ATen work remain native interpreter operations;
static alias geometry may be lowered before island formation. This is not
whole-model fusion. Logical-only Torch providers execute the synchronous
grid fallback and are never placed inside a resident barrier sequence.

Prepared effect adapters can also use this ABI. The CPU communication adapter
retains its communicator/plan and per-node pointer arrays, with the exact same
physical provider identity as source kernels. Its copies are lane tasks and its
protocol actions are leader-only tasks followed by local barriers. Borrowed
source consumers execute their recorded grids in that team, not a nested team.
The embedding must cancel barriers after any lane throws and call `leave(false)`
only after all lanes have exited. Communication failure also poisons the group
so remote ranks leave their polling loops. The C++ `comm::Plan::execute_on_team`
entry point has the same all-lanes and cancellation contract; it does not own or
launch a thread team itself.

On a pure shared-memory team, a prepared publication and its consumer can
lower to resident `comm.submit` and `comm.await` actions without an MPI
progress agent. Ranks agree on admission before entering replay. Direct CPU
edges can write a strided final slice using the live team and acknowledge the
producer after the lanes complete. For packing, unpacking, and direct copies,
graph preparation merges the largest suffix that is contiguous in both
layouts and assigns whole runs to lanes. A layout with a single dense run
can split that run among lanes. Replay binds buffer addresses to the prepared
intervals. Relay and device edges keep a staging range when their execution
contract requires one.

A data abort wakes outstanding operations, including pending resident
reductions. It never proves that a peer has dropped its aliases. A backend
that cannot finish shutdown reports terminal close failure separately.
Peers can then leave the stopped handshake with an error. Unproven roots
remain retained. SDMA permits a CPU rewrite only with no outstanding writes.
An incomplete receipt, failed query or pending transfer past its deadline
does not authorize a rewrite. A complete receipt is authoritative even if
the polling thread was descheduled past the deadline.

Once every peer has acknowledged importing a host-local transfer root, the
backing owner withdraws its import name. The call dispatches through the
exporting backing, including when communication and memory are loaded from
separate SDK modules. Existing peer mappings keep their ownership and remain
usable through retirement.

The transfer plan prices eligible read-only views against local replicas when
the source and target pools and consumer read count are known. Copy execution
selects the materialization per edge. It uses calibrated CPU and SDMA costs
for the actual endpoints and byte size, with a native fallback where the
required proof is unavailable. The topology fan-out score does not currently
include these late SDMA decisions.

The graph adapter may describe static tensor argument paths for an effect whose
schema contains TensorLists. Lowering resolves those paths once, binds individual
tensor addresses through the ordinary plan ABI and discards only unused pure
list constructors. It must preserve mutable effects and their order; this is
not permission to eliminate communication or other void native calls.

### Native pool wake policies

`VECOPS_THREAD_POOL_WAKE_POLICY=generation` selects one shared atomic generation
and a batch notification after publishing only the participating workers'
mailboxes. The default `mailbox` policy keeps individual sleeping-worker
notifications. Both policies preserve the same lifetime rule: nonparticipants
never read the stack-owned Submission; completion requires acknowledgements
only from the selected prefix. A generation wake can wake idle workers, but
those workers only inspect their own empty mailbox.

Within an explicitly bounded active region, publication avoids per-worker
sleep locks and notifications. Ending the final region is serialized with
submission publication, preventing a worker from sleeping during an
unnotified active submission. Never extend an active region across ATen or
independently scheduled copy work on the same cores. Communication lanes already
inside the same resident team do not introduce a competing pool. Compare both policies with realistic
payloads and full inference before selecting a platform default; empty dispatch
latency alone does not establish model throughput.


`benchmarks/execution/CopyPoolLatency.cpp` and its Python driver benchmark real
contiguous and peer-interleaved vec payloads through the **loaded** native
provider ABI. Build the probe with the communication copy variants/dispatcher;
pass the resulting shared library with `--library`. Pin the process and set
`VECOPS_THREAD_POOL_CPU_LIST` plus its NUMA policy before startup. Each payload
uses parked/active/active/parked blocks with a 100 us requested producer gap;
allocation, full-output/canary verification and producer gaps are outside the
copy clocks. Compare wake policies in separate processes. The active blocks
contain no ATen/OpenMP work. This is a local scheduling/transport diagnostic,
not a measurement of cross-domain bandwidth or a substitute for model timing.

## Byte-preserving CPU transfers

CPU transfer kernels use `vecops/ops/ByteTransfer.h` for contiguous byte
ranges, including tails and unaligned addresses. The caller proves physical
disjointness even across separate virtual mappings. Same-mapping moves choose
a safe direction for overlap. Linux memory command submission binds validated
ranges to the selected CPU copy or byte-fill kernel before execution. Device
queues use their original asynchronous completion path.

Prepared graph cache transfers use a recorded byte grid with dynamic row count,
row width and per-operand row stride. A contiguous buffer is one row. The
destination rows must be disjoint, and the existing memory binding proves
physical independence from every live source. The grid reuses its compiled
artifact across compatible extents and worker/vector contracts. A recorded
communication action can also resolve the raw range callback from the same JIT
artifact. Its prepared lease retains the DSO and supplies each participating
worker with prevalidated disjoint spans and the live team context.

Prepared P2P export consumes the received mapping through a recorded byte
grid between the ready and retire controls. Its dtype-changing static aliases
retain the input backing and use checked offsets in bytes, so transport can
preserve complex and other opaque byte payloads without a numerical cast.
Like other prepared graph inputs, the export binds an exact shape, stride,
dtype and storage offset and can replay on new storage with that layout.

## Pointwise artifact reuse during graph preparation

Floating point replay kernels use runtime extents and outer strides. Artifact
identity retains operation, rank, dtype, last-stride, contiguous-output policy,
worker and vector contracts. Boolean feature broadcasts retain their singleton
inner dimension. The bound graph still guards exact shapes/strides and owner
capacities; artifact reuse does not weaken those guards or share graph buffers.
Runtime indexing uses the same per-operation code and BF16 rounding boundary;
copy keeps raw NaN payload bits and arithmetic retains signed-zero/NaN rules.
Reduction and integer-scalar contracts are unchanged.


## Prepared native buffer identity

Metadata-only preparation describes each native workspace with a deterministic
`slot<frame-index>/<label>` symbol, byte extent, replica stride and lifetimes.
The frame index is local to the immutable kernel plan. Operator labels such as
`normalized` may repeat; consumers preserve the complete symbol when planning
and activating storage. Binding accepts each symbol once and validates size,
alignment, ownership and overlapping live ranges before constructing state.
Descriptions and plans contain no allocated addresses.

Native source kernels declare buffer effects with `execution::read`, `write`,
`read_write`, and `overwrite`. `overwrite` covers the declared root and promises
that every subsequently read byte is initialized on every invocation, including
active tails. `execution::call_temporary` describes scratch initialized before
its first read inside each grid invocation; its contents cannot escape that grid.
Such scratch can reuse storage between nonadjacent grids. Opaque bindings and
state factories remain retained unless their operation supplies an audited
`transient_workspace` contract. LayerNorm and Softmax materialization, matmul packing, matmul scratch, and
attention sampling/accumulators use that contract; input tensors, caller-owned
IBS maps, and cached packed weights do not.

`MemoryRuntime::group_hard_limits()` exposes the hard limits recorded at
runtime creation. Reading the immutable contract does not enter shared
admission or sample physical memory. Dynamic planning and execution still
consult the live budget independently.

`MemoryRuntime::reserve_arena_budget` returns one lease and backing recipe
for an ordered subset of a local arena's authorized pools. The lease can
cover multiple idle ranges and additional unbacked capacity. The runtime
pins reusable ranges before sampling fresh capacity. It holds them until
activation or rollback. A split request redeems available credit before
requesting its residual. Single-bank growth uses its ordinary credit path.
For multi-bank growth under the shared authority, the ordered allocation
and the grant use the same protected sample, pending balances, and group
limits. Contiguous-only requests retain their single-bank requirement.

Ordinary native workspace allocation also uses resource admission. The default
provider allocates page-backed roots through `MemoryRuntime`; it cannot bypass
a hard limit by falling back to the heap. `resource_workspace_arena_provider`
accepts an explicit application runtime and opaque pool IDs. Its `Fast`/`Slow`
slots only adapt native buffer metadata to the provider ABI, and do not identify
HBM/DDR hardware classes. Explicit `KernelBufferBinding` instances already own
their storage and never open a second default runtime.

Native workspace placement uses a local capacity hint. It may be stale when
another rank allocates or physical memory changes. The subsequent allocation
enforces the current hard limits. Full budget snapshots and new physical
reservations sample the configured NUMA bindings. Snapshots retain unused
automatic credit. An exact plan can return its own unused credit if needed
for a requested capacity group or an overlapping shared limit. The decision
and reservation take place under the same shared transaction. Committed
pages are reflected in the kernel sample, and pending grants are deducted.
Arena cache hits reuse existing roots. Memory policy can reserve free-page
headroom for activity outside the application.

Recorded grid actions use declared buffers and borrowed workspace views. Owning
`Workspace`/`ParallelWorkspace` or a dynamic scratch spill inside an action is
rejected on every worker, so replay cannot silently allocate outside its plan.
Source kernels using a dynamic `WorkspaceContext` perform scoped allocations
through the supplied resource provider and release them after the invocation.
Workspace replay uses the same effective executor budget for its cache key,
scratch description, and execution. A grid applies its own worker limit and
the provider's nesting state to that budget.

Managed eager registrations can retain the same signature in several programs.
`PreparedEagerKernel.select()` selects that owner's existing instance;
`unselect()` removes its routing selection without releasing its buffers.
Activation selects and suspension unselects automatically. Selection is local
to the preparation thread; an AF3 invocation scope selects its own registrations
and clears them on exit. Switching owners preserves each program's distinct
buffer offsets and capacity charge.


## Alignment in workspace and synchronization

Typed scratch storage enforces `alignof(T)`. Kernels that choose aligned SIMD
instructions or rely on a packed format pass their explicit address alignment.
A scratch byte budget includes the padding needed at each suballocation.
External workspace requirements carry both the byte count and the base-address
alignment, checked before an artifact is invoked. Page mapping granularity
and arena base alignment stay independent.

`platform::isolation()` supplies the data-cache line size and the local and
cross-NUMA isolation quantities. The cache line is a hardware property.
The local isolation quantity includes the toolchain's destructive-interference
hint where available. Cross-NUMA isolation defaults to the local quantum.
An explicit `VECOPS_INTER_NUMA_BYTES` sets a power of two at least as large
as that local quantum. Worker regions with an unproven page home and
shared synchronization controls use the cross-NUMA quantity. This covers both
the aligned slot start and the padding owned up to the next slot. Same-writer
epochs may share a hardware line.

## Guarded shapes and stopped graph generations

`vecops/graph/Shape.h` defines the native extent guard and dense permutation
check. The alignment is in elements. It constrains logical sizes independently
of storage address alignment and page size. The executor derives the
permutation once from the binding, including tie order, and checks each
invocation with checked stride multiplication. A DSL dispatcher rebinds
tensor descriptors at the actual sizes. A concrete plan address or captured
asynchronous action cannot be submitted with symbolic operands.

A worker can park a synchronous session only after callers stop. Reclaimable
private scratch retains its virtual addresses. Exported roots and mappings
that cannot be separated stay together. At a variant change the ranks agree
on selection and parking, reserve missing scratch and replica capacity, then
vote before mapping or copying. A refused reservation can release parked
scratch, reconstructible replicas and finally the least recently used stopped
session. Each retry consumes a release candidate. A successful reservation
remains pending until the cohort can resume. A failed resume closes the
selected instance and requires readmission. Normal active hits skip all
parking, reservation and mapping votes.

Manifest verification deduplicates resolved paths and validates the complete
selected file set before loading new objects. Reader threads use the session
CPU budget. The owner publishes the verified batch, loads executable objects
and registers bridges. Mutable build inputs remain subject to checkpoint
verification. A reusable runtime resource fingerprint requires a fixed native
scope. Mutable providers must expose their live resource contract.
