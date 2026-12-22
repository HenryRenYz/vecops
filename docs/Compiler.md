<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Native source-kernel compiler

Installed CMake SDKs keep the project license, third-party notices, and full
upstream texts under `share/licenses/vecops`; preserve this directory when
redistributing the installed headers or archives. Python SDK copies carry the
same materials within their `_sdk` tree.

`vecops::compiler::Compiler` turns one bound C++ file defining `__kernel__`
into an artifact DSO. It is optional: runtime-only deployments build without
`vecops_compiler` and can use only cache/AOT providers.

When an SDK uses a Conda-provided compiler with its own sysroot, set
`OPENSSL_ROOT_DIR` to the matching Conda prefix if OpenSSL is installed
outside that sysroot. CMake uses that installation's headers and libcrypto
for the optional native content-hash extension.

The installed Python build API is version 20. It includes the Linux template
binding and placement inspection interfaces and the native worker alignment
query. The loader checks this version independently of Torch operator bridge
version 5. Reinstall the native extension and Python package together after an
editable or SDK upgrade.

## Inputs and boundaries

`KernelCompilerConfig` is reusable compiler policy: SDK location, CMake and
native tools, a disposable work root, target architecture, and user compile/
link additions. `KernelBuildRequest` describes one independently-addressable
target. A `KernelBuildBatchRequest` schedules all translation units in one
Ninja graph and gives each target its own binary and artifact directories.
The compiler does not mutate the parent's environment. Build output is
captured in command logs and the ordered per-task `BuildResult` values.

When `VECOPS_BUILD_CPU_LIST` is set to a Linux CPU-list expression, configure
and build subprocess trees run through `taskset --cpu-list`. This restores the
full intended build mask when an OpenMP-bound caller's master thread is pinned
to one CPU; it does not alter the caller or model-worker affinity. During an
active `BuildSession`, the launcher additionally distributes compiler/linker
slots over that explicit list as described below.

`compile_batch()` validates the common SDK/toolchain contract. On a
configuration miss, it runs CMake and records the configured compiler and
linker invocations, including the SDK's target properties and transitive
libraries. A process-shared lock protects preparation and the ready record
is published only after both commands are available. Subsequent batches
bind their source and output paths to those rules and invoke Ninja directly.
Compiler launchers and affinity come from the active build process. Kernel
artifacts are linked to temporary files and renamed after successful links.
`compile()` delegates to a one-task batch. Executable artifact lookup belongs
to the runtime provider.

### Target capabilities and common headers

`Compiler::target_features()` returns the sorted `HAS_*` macro names from
`vecops/platform/Features.h` for the configured kernel. It prepares missing
rules, then runs the recorded frontend with the effective target options
and definitions. The same argument projection serves streaming detection
and shared headers. FA64 is excluded when a fixed ordinary SVE width is
incompatible with the streaming width. No kernel or PCH is needed for the
query. Callers persisting results must validate SDK, compiler, option,
header search and vector-length inputs at publication and lookup.

For eligible generated DSL adapters, GCC, Clang and AppleClang use the
same `ToolchainSpec::pch` policy. `PchPolicy::Auto` is the default and
reuses prepared prefixes. `Always` additionally builds a missing prefix
on demand. `Never` disables both loading and creation. `prepare(true)`
populates eligible entries for Auto and Always and inspects the configured
compiler's target macros with the actual options. Only targets defining
`__ARM_FEATURE_SME` also prepare the streaming prefix. `prepare(false)`
only prepares rules. The policy separates pending compiler batches while
keeping the configured rules and final executable identities reusable.

The adapter and any separate DSL compute unit share a generator-provided
stable prefix. This covers tensor and execution types, workspace state,
grid/resources, and the vector and matrix interfaces. Generated programs
include the SDK headers `execution/KernelSupport.h` and
`execution/KernelPacking.h` directly. Both also belong to the shared prefix,
so disabling PCH uses the same definitions. A translation unit with legacy
inline definitions cannot consume that prefix. Streaming preparation
applies the streaming policy before the matrix headers. Macro-dependent
`SourceWorkspacePlan.h` stays in each program. Extra user translation
units do not inherit the prefix.
Its content and effective options identify an entry within the configured
toolchain. The preparation lock covers dependency checks and atomic
publication. Ninja tracks transitive headers. The module still compiles
specialization declarations and kernel bodies. Hand-written source kernels
do not automatically opt in. Other compilers or ineligible requests use
textual headers, including under Always.

Clang loads a validated `prefix.pch`. GCC loads `prefix.h.gch` through
`-include` and treats invalid PCH diagnostics as errors. GCC requires a
content-attested toolchain and declines custom compiler options, extra
include search paths, toolchain files and other untracked inputs.
Keep macro-dependent workspace policy and declarations referencing
kernel-specific functions after the shared prefix.

`compile_kernel(kernel_file, definition, call)` is the source-kernel adapter:

1. it binds the `KernelDef` and call metadata;
2. it generates `vecops_spec.h`, giving every named value a declaration in
   `vecops::spec`;
3. it generates an adapter that converts `VecopsCall` into typed Tensor views
   and scalar arguments, invokes `__kernel__`, and exports `KernelAbi.h` v1;
4. it builds and loads the resulting artifact as an `Executable`.

`compile_kernels()` performs the same operation for a span of already-bound
source recipes. It generates one task per specialization and submits the whole
set through the same internal build graph as `compile_batch()`.

With spare build slots, the source compiler can split a validated, generated
non-streaming DSL kernel into an adapter and a compute unit. Versioned
function boundaries let the adapter retain the original declarations and
planning code. For a resident grid the compute unit instantiates just the
lane. The adapter owns the serial entry, capacity, and preflight checks.
Other kernels instantiate their ordinary entry. One axis contract emits
both the concrete tensor signature and the adapter construction. A static
assertion verifies type equality, including dynamic dimensions and strides.
The compute unit never needs a dummy call frame to deduce types. A missing
or ambiguous boundary falls back to the combined entry. Both units use
the same optimization policy. The adapter
includes the specialization header. A generator may declare an independent
compute unit with the versioned marker immediately after the compiler
environment line. That unit receives only the invariant headers. Including
`vecops_spec.h` from it causes a compile error. Unmarked units and source
that explicitly references the specialization namespace keep the header.
The linker produces one library with the original query ABI.
Single-slot builds, saturated batches, missing tensor bindings, extra
translation units, unsupported source layouts and custom compile policies
retain the combined adapter.

For eligible GNU and Clang builds, `objects-v1` under the writable toolchain
root holds independent records for these two units. The full framed key
includes the attested compiler/SDK configuration, configured project,
effective frontend arguments, prefix selection, unit name and contents,
and the specialization header for units that consume it. Independent units
use a distinct key version. The full generated computation and explicit
instantiations still encode relevant shapes, pitches, dtypes and constants.
Matching tile counts or remainder classes alone never authorize reuse.

On x86 the emitter can project a tensor onto a typed base pointer. It
checks the complete generated computation and scratch plan for uses of the
descriptor and each metadata snapshot. Unknown references keep the full
descriptor. The adapter retains the original tensor, validates its full
type, and forwards a `DataArgument<T>` only for a projected position. This
type exposes only `data()`. An overlooked metadata access fails compilation.
The versioned projection mask selects matching explicit instantiations.
ABI checks, argument order, element type and constness still apply. A new
outer extent can therefore share a compute object when the *whole* compute
translation unit and its build dependencies agree. Accesses to root extents,
alias guards and strides can prevent sharing. The combined build can execute
the same forwarder without the object cache.

A large x86 resident grid with one closed program can instead move just
the program into a concrete function. The adapter retains the descriptor
checks, scratch plan, cursor, dispatch and serial fallback. The function
takes worker and coordinate values, typed data pointers, referenced
metadata and alias snapshots, and the slot table when required. Both
paths call the same function. The native splitter requires both the
concrete signature and the `vecops-grid-program-v1` boundary. There is no
explicit specialization in this case. This uses the same two object
records and the same complete input checks as ordinary generated units.
Unknown captures, multiple grids, optional or non-tensor arguments,
additional buffer scopes and small programs keep their original bodies.

Inside a static x86 grid, emission can remove a literal min/max clamp
when the other signed 64-bit operand provably wins for every coordinate.
Facts apply only to stable coordinates and single-definition temporaries
with the built-in arithmetic contracts. Nested scopes restore the outer
facts. Scratch sizing keeps checked arithmetic. Thresholds on program
count and generated size only decide whether to try these transformations.
They never certify a bound or a cache hit.

The directory digest only locates candidates.
Each independent lookup observes current contents, including the compiler
driver and auxiliary tools. For executables of at least 16 MiB the tool
inventory uses `sha256-blocks-v1`, an ordered hash of the length and 8 MiB
block digests. Worker count does not affect the format. Native directory
enumeration is optional. File links are read through their targets and
directory links are not traversed. Overlapping roots may share file reads
within one observation, never across independent observations.
Compiler system directories use the `inventory-v1` digest of sorted raw
paths, each followed by NUL, the lowercase SHA-256 of the file, and NUL.
Both readers use this encoding. A failed native scan falls back to the
portable per-path diagnostics. Build sessions retain individual directory
leaves for revalidation. Changing the encoding invalidates older identities.
Outside a build session, lookups with at least six granted CPUs can
overlap driver discovery and system inventories with SDK and tool
validation. A standalone implementation lookup can overlap the Python
tree walk with SDK validation. The smaller walk gets two reader slots.
The other walk uses the remaining grant. Nested reads share their lane.
The worker owns a separate observation and publishes only completed
results in the caller's original order. The native queue sorts each
root's indices concurrently with file reads, then hashes the ordered
records after joining all readers. The editable receipt batches the
extension, archives and source files in one bounded reader queue. Each
tree still uses its own sorted relative paths and full file digests.
Serial installation and parallel validation produce identical receipts.
No file observation survives a lookup. Cache-only execution reads the
existing attestation without starting a driver probe.

A hit requires a matching key and object checksum. The link uses private
copies in the build attempt. After successful linking and source input
revalidation, writers replace whole records under a per-key lock. This is
a trusted build cache. It does not authorize execution on its own. A
read-only lookup still requires the complete attested module.

Python's native operator batch planner first matches/binds every request, then
shares exact source-artifact identities within one compiler configuration. The
representative recipe retains every independent cold-build validator owner.
Bindings of the same source recipe share that owner, checked once per batch
before building and freshly again before publication. Different source recipes
retain independent checks, even when their artifacts share a build. No check
result is reused across the two boundaries or between batches. The loaded
result is adopted separately by every requesting provider. This does not replace call metadata or Dynamic
relationship validation, and the cache-independent C++ compiler entry points
continue to preserve their caller-supplied task list.

The compiler gets no persistent cache policy. `ArtifactExecutableProvider`
owns cache lookup/publication and invokes a compiler callback only when its
configured mode allows a build.

When a JIT build sets `VECOPS_CACHE_DIR` on Unix and a Python interpreter is
available, the SME matmul leaf target shares its ordinary SVE objects across
generated CMake projects. The compiler launcher keys objects by the toolchain,
compile arguments and preprocessed translation unit. Per-key locking and
atomic publication allow independent leaves to compile concurrently. The
launcher still produces each project's compiler depfile. It runs under an
existing compiler launcher, preserving the JIT CPU budget and placement.
Debug builds and unsupported command formats pass through to the compiler.
DSL floating-point contraction flags apply to kernel translation units.
They stay in the artifact identity and are applied after project flags,
so source kernels and DSL kernels can share a configured CMake project.
DSL source bundles can be recovered with the original built-in pass registry
and the default pipeline. The persisted key records normalized `loop_fusion`
and `max_fused_reductions` values. Explicit defaults share the default
bundle. Custom pass registries, other options and debug configurations lower
in the calling process and cannot be recovered using cache-only mode.
Explicit DSL fused multiply-add is a typed operation in the lowering cache.
FP32 and FP64 scalar expressions use `std::fma`. Vector lowering selects the
matching Vec operation with hardware FMA and evaluates active lanes with
`std::fma` on other targets. Source kernels can use the existing C++ Vec
arithmetic contract and its target-specific fallbacks.

DSL floating-point facts and operation options are typed lowering inputs.
`T.exp_options` resolves lexical defaults before optimization and stores
the effective subnormal choice with each supported exponential. An explicit
option wins over the enclosing default. Ordinary division retains its own
operation identity and is kept distinct from an approximate reciprocal.
Reduction `keepdim` adds singleton shape axes around the original reduction
result. It preserves its reduction order and gives broadcasting an explicit
axis mapping.

An explicit `T.as_value` of a view creates a read at its lexical position.
`T.pack_into` contributes a write to named backing storage. Packing first
checks capacity and density, then chooses a direct path using alias proofs
or stages the producer values to preserve the read version. Attention block
packs are local to a kernel invocation and carry the original K/V views,
block size and storage format. The frontend checks the parallel owner of
lazy state, and panel span uses the same format resolution as packed extents.

## Kernel source contract

Source kernels can define `VECOPS_KERNEL_EXECUTION_CONTEXT` and take
`const VecopsExecutionContext*` as the leading `__kernel__` argument. The source
adapter forwards the size-versioned call context directly; it does not create
a workspace replay session solely to obtain an executor. This is an explicit
opt-in so unconstrained legacy workspace templates cannot accidentally bind
an execution-context pointer. Sources without this macro retain the existing
workspace-aware/ordinary invocation selection.
DSL workspace sites and worker-capacity queries use
`execution::WorkspaceContext&`. The CPU storage plan collects explicit
workspace sites, private allocations, and compiler-generated temporary
storage. A planned DSL source defines `VECOPS_DSL_SCRATCH_PLAN` and emits
`__vecops_dsl_scratch__`, a declaration entry point that uses tensor metadata
and the execution budget. The source adapter uses that entry for eager
preparation and the graph's metadata-only kernel-plan ABI. The kernel requests
the same sites from a bound context. Replayed requests cannot spill to a
different provider. Grid and Team share the captured budget and the context's
borrowed executor. Each worker indexes its own planned replica.
Scratch capacity uses the lexical iteration bounds for the allocation site.
Directional integer proofs retain the relationship between a clipped slice and
its origin. Capacity can use both the requested span and the backing extent,
including when the logical length is rounded up for packing. Cache-driven tile
bounds use the immutable cache geometry of the loaded native image. A tighter
lexical projection that requires checked arithmetic is evaluated under its
own validity guard when the descriptor has a total structural fallback.
Runtime checks still apply at the allocation's original execution point.
The descriptor folds a literal signed 64-bit shape only after checking each
extent and every prefix product in order. A zero later in the shape cannot
erase an earlier overflow. Dynamic and potentially trapping products stay
under their original activation guards.

Hardware planning, memory planning and value propagation each own a bounded
affine query region. A region numbers equivalent pure integer and predicate
syntax with ordered operands, exact scalar type, literal kind and symbol
namespace. Interval and order keys include the ordered inclusive endpoints
and query options. Recursive canonicalization still owns a traversal-local
memo. Unknown operations and storage reads retain identity. Each register
store group occurrence checks root density and individual containment once
before testing pairwise separation. Shared blocks still require every
lexical occurrence to pass.

A miss on a pure numeric query can delegate to a smaller ordered domain.
For each coordinate, a bit mask covers the coordinate and all predecessors
used by either inclusive endpoint. Only the transitive closure of the
queried names is needed. Both the caller and the delegated problem retain
their complete ordered keys. Opaque endpoints, forward or cyclic references,
more than 64 coordinates and exhausted dependency tables use the original
solver. Clamp simplification preserves the distinction between an empty
environment and an unrelated nonempty one. Emptiness, path activation and
access legality always belong to the original lexical domain.

Within one region, a sparse int64 sum keeps a constant and at most 64
ordered symbol coefficients. Canonicalization combines these before emitting
expressions. An endpoint projection can use the sign of each coefficient
when each required coordinate resolves to a weak literal. Dependent bounds,
typed constants, nonlinear terms and unrepresentable coefficients take the
general path. A clamp-free DAG needs no ordering rewrite. This is separate
from proving the original arithmetic and each access safe. A register store
can use disjoint enclosing half-open intervals after containment succeeds.
Overlapping intervals still require the correlated separation proof.

Each pass run owns a bounded index of block summaries. A summary contains
only local events and child edges. A rewrite replays surviving summaries in
lexical order, deduplicating shared sites, and rescans the changed shells.
Kernel passes reuse the complete declaration index only while the root, ordered
statement identities in every block and the contents of all independently
owned lists match. A frozen owner may still carry a mutable list in an
expression descriptor. Replacing a block's statement list by a copy is
safe because the witness reads through the block and separately tracks
any aliases to the old list. Extension nodes and sequence subclasses
disable index reuse. Use occurrence-aware traversal for execution
multiplicities. The same index records unique writer sites and possible
adjacent private stores. The latter is only a necessary condition for
forwarding. Value propagation caches nested write sets for one pass while
preserving separate lexical facts and definition counts.

Hardware and memory analyses in the same run can share a scalar numbering
pool under the identical operation catalog. Cross-pass interval, ordering
and canonical queries require a structurally numbered expression and all
ordered bound endpoints, including query options and direction. Opaque
identities and dependency projections remain local. Each access still
checks its domain and obligations. The pool also stores normalized integer
reductions and zero comparisons. The reduction key includes distribution policy,
and clamp distribution retains its local memo. Sufficient conditions
are scoped by iteration domain, numbering owner and polarity.

After testing emptiness on the complete domain, a sufficient-condition
query can restrict its numeric bounds to the ordered dependency closure.
Bound and free locals receive slots. The key preserves repeated uses,
frozen versus local reads, and the spelling of raw and symbolic inputs.
On a hit all residual guard slots bind to the current names. The result
is a sufficient condition only. Failure still takes the original exact
check when required, under the current activation and declarations.

Value propagation and hardware preflight use the same read-set projection
for pure scalar DAGs. Keys include missing bindings, range and congruence
facts, and both the frozen and local views of a frozen name. Cache hits
register reads for subsequent write invalidation. Only numerical safety
can be reused by structural number in value propagation. Rewrite results
also require the original subject and live aliases. Hardware folds are
private to one plan with fixed catalog, ABI constants and streaming width.
Each region expands its own definitions and checks availability, control
flow, accesses and fallback placement independently.

Pair it with `KernelDef.runtime_parallelism=true` for a runtime grid scheduler;
otherwise execution parallelism retains legacy compile-time specialization.

Primitive lowering is prepared before C++ emission. Value-transform folding,
indexed/mask vector regions and guarded CPU software-pipeline planning use
the same frozen operation/cost/pass environment as existing kernels. The
emitter runs no compiler passes. Ordered custom reducers/scans expand to
structured IR; arbitrary scans do not currently imply SIMD prefix lowering.
Fused scalar reductions share a traversal and publish individual scalar
results from the same finalization scope. Source emission avoids tuple storage
and accessors between the vector loop and its consumers.
CPU pipelining means prefetch, explicit double-buffer storage and opt-in
two-bank scheduling under an invariant-extent/no-alias proof, not arbitrary
alias-dependent code motion or an asynchronous event model.

Lexical range queries share results within a scope until its facts change.
Within a fixed-point cleanup group, simplification and private dead-store
elimination reuse unchanged blocks after checking nested blocks and their
analysis assumptions. Analyses that depend on cross-block uses retain their
whole-kernel view.

The automatic pipeline can reuse a converged cleanup group during the same
run. The witness checks the root, the identity and order of statements and
other owned sequences, parameter ranks, ABI facts and bindings. A changed
group recomputes its lexical inputs. The value propagation worklist can
survive across builtin cleanup groups under matching assumptions. It marks
edited blocks and their ancestors dirty and checks incoming integer facts,
aliases and write versions before skipping siblings. Parent write kills
still run. Shared lexical blocks, untracked programs and opaque dependencies
disable that block optimization. A round that exhausts its budget while
still changing the IR provides no convergence witness.

Within an automatic kernel run the pass manager also maintains an ordered
expression-use index. Only argument edges participate in substitution.
A changed value schedules its users, then the statements owning changed
roots. After structural edits it validates the ordered prefix of expression
identities and lexical sites. It rolls back user edges, sites and opcode
counts in reverse order to the first difference, then indexes the remaining
suffix. CSE selects representatives anew. State-reference summaries for
closed DAGs survive only under an equal mutable-name set. The structural
walk can also prune closed fragments without declaration or write events. Every
consumer rechecks block contents even after an unreported in-place edit.
Shared blocks and unsupported nodes use the generic visitor. Analyses
that observe owned metadata still inspect nested descriptors and lists.
Only closed immutable DAGs retain simplification fixed points and opacity
results across passes. No such result survives a compiler run.

Statement shells also expose lexical children to cleanup when all control
edges are known. Structural analysis and dead-code elimination use the same
block witness, with separate payloads for their different ownership rules.
Each witness holds the ordered statements and snapshots of mutable lists,
including lists in expression metadata. Liveness merges local reads over
currently reachable blocks and checks the current operation effects on
every invocation. A deleted edge therefore retracts the child's contribution.
The fact worklist invalidates subtree write sets together with dirty ancestors.
An unchanged lexical layout certifies the ownership scan only after proving
that the unique block lists account for all mutable owners and that there
are no shared blocks or unresolved guard dependencies. Incoming facts,
alias versions and effects are still checked. Independent verification
does not consume these cleanup summaries.

Matrix recipe expansion shares frozen helper source and dependencies for the
life of the pass. It still binds each call with fresh lexical names and its
own operands, epilogue and IR. For recipes with proven static dimensions
that already specialize against a guarded streaming vector length, the
frontend can use that length while selecting compile-time branches.

Builtin library recipes cache parsed grammar by source contents and first
line. Bindings, captured helper dependencies and overrides are observed
separately. Each compiler thread keeps up to 24 typed constructor programs
for the current operation catalog. The key covers body identity, lexical
prefix, hardware and streaming context, ordered argument and override
structure, scalar bits, and the sharing pattern of immutable inputs.
Replay resolves formal slots against current inputs and builds fresh IR,
including blocks and statement lists. A changed prefix or input shape
requires restaging. Unsupported descriptors, mutable formals, cycles and
oversized recipes use ordinary frontend expansion. This cache stores no
analysis verdicts or compiled objects.

Logical iteration contracts are shared by explicit local loops, folds, axis
folds, grids and backend ScheduleLoops. Contracts retain domain, carried state,
reducer ordering and scheduling separately from ISA representation. Builtins
and recognized independent associative custom reducers lower through FoldLoop
to the existing vector accumulation/finalization regions; ordered or coupled
custom folds do not silently change association. Generic fusion requires
memory/state proofs and treats collective/barrier/helper exits as boundaries.
CPU memory planning now emits a MatmulSchedule before source printing, with
cache/native domains, explicit pack/load/MAC actions and pipeline prime/drain
phases. Target bindings supply VL, native widths and runtime cache budgets;
optimization IR contains no C++ identifier strings. `LoweredArtifact.backend_ir`
exposes the prepared target IR, also available as `CompiledKernel.backend_ir`.
The printer consumes these domains and does not run a scheduling pass.

The source file contains a function named `__kernel__`. It can use values
declared by the generated header:

```cpp
using namespace vecops;
constexpr auto B = spec::B;
using ComputeType = spec::ComputeType;

void __kernel__(TensorLike auto input, TensorLike auto output, float64_t epsilon) {
  Workspace workspace;
  // output is caller-allocated; workspace allocation belongs to this kernel.
}
```

Named specialization values become either `inline constexpr meta::cint<N>`
(`ConstInt`) or a type alias (`DType`). A named Dynamic is emitted as its
constrained Meta type, for example
`using B = meta::Dynamic<1, 0, meta::kHiInf>`; construct it from tensor
metadata inside `__kernel__`. Its runtime value does not specialize the
artifact. Anonymous Const/dtype choices still participate in the artifact
specialization key but intentionally have no `spec` name. The C++ signature
must match the `KernelDef` positional order and mutability. All outputs are
out-style caller allocations; no external workspace is requested for
generated kernels.

Parsed DSL element types remain immutable `T.DType` objects across capture,
Kernel IR, Vector IR, cost queries, and CPU plans. The CPU C++ emitter selects
a C++ spelling from the object. The source adapter converts concrete tensor
types and explicitly named dtype captures to the runtime ABI enum. Dtype
specialization keys encode the ABI value and retain separately exported
symbol names.

Generated Tensor views construct every Dynamic coordinate from the current
`VecopsCall` sizes/strides, never from the metadata that happened to trigger
compilation. The adapter also checks equality relations for repeated named
Dynamic coordinates before entering `__kernel__`.

## SDK layouts

`SdkLayout::SourceTree` uses `add_subdirectory()` on a checkout.
`SdkLayout::Package` uses the installed `VecopsConfig.cmake`; `Auto` detects
which form the path provides. The Python wheel ships a relocatable SDK under
`vecops/_sdk` (headers, library, and CMake package). An editable install
uses the same package after comparing the checkout native inputs, extension
and SDK inventories with the install receipt. If verification fails, kernel
builds use the checkout. Source-tree rule reuse also checks the private
archives against their recorded bytes. A missing or modified archive forces
configuration under the rule lock. Reinstall after a native ABI change.

Package SDK configuration preserves the native ARM feature contract detected
when vecops was built. In particular, `Native` JIT targets reuse the expanded
`-march` mapping and feature facts such as SME FA64 rather than relying on a
consumer compiler's interpretation of bare `-march=native`. This matters for
compiler drivers that support SME but do not enable every optional extension
from `native`. The exported static-library target also carries OpenMP as a
transitive dependency when the SDK was built with OpenMP support.

## Build observability and publication

`ToolchainSpec::output_mode` selects `quiet`, `progress` (default), or `verbose`.
Commands always retain complete configure/build logs in their attempt directory.
Progress output brackets each named stage, reports duration and points failures
to their logs. Quiet suppresses successful chatter; failures retain labelled
diagnostics and bounded log tails. Verbose adds raw tool output between stage
messages. `ToolchainSpec::observer` receives `BuildEvent` phase/state/log-path,
duration and exit status; Python exposes these via `Compiler.build_events` and
kernel `get_build_report()`.

The CMake configuration and reusable actions are stored under
`kernel-toolchains-v1` in the VecOps cache. `Compiler::prepare()` and the
Python `prepare_torch_runtime(cmake=True)` entry can populate the cache
before any specialization is known. Incompatible target options, SDK and
toolchain identities use separate configurations. Torch registrations and
graph replay share `libvecops_torch_rt.so` per compatible environment. Its
compile, link, load and registration timings appear in the build session
report.

Python can also publish a compiler-only SDK generation with
`Compiler.prepare(shared=True, common_headers=True)`. The writer builds
at the final physical path under a lock and switches the current pointer
only after rechecking the toolchain and target. Rules and prefix consumers
validate the recorded file inventory and retain their generation through
compilation. Native rule and prefix compatibility checks still apply.
A target-only lookup checks the generation digest and the separate target
key without loading a prefix. Installed generations can be shared across
user artifact directories. Never edit a published generation in place.

The configured rules and their child processes use the same `PATH`, with
exact duplicates removed and search order preserved. Keep the installation
and launch environments aligned. A different search order, compiler, sysroot,
or include and library flags can select different build inputs and needs a
separate configuration.

Python source recipes attest source/header inventories, implementation and
toolchain contents, plus compile/link policy. Before and after a cold build,
`SourceKernelRecipe::validate_inputs` rejects concurrent edits. Artifact cache
publication uses staging and atomic rename, with a full identity manifest
checked by the provider. The shared Torch adapter uses the same staged/validated
publication discipline. Prepared executables remain immutable snapshots; their
execution path does not re-hash source. Cache-only readers consume existing
attestations without running native tools or creating a build tree.

A native source recipe can supply additional translation units. They are
compiled as separate jobs under the existing build budget, with the generated
`vecops_spec.h` on the same include path as the adapter. The compiler links all
objects into one executable with one kernel entry and one dispatch registration.
The compiler defines `VECOPS_SOURCE_HAS_TRANSLATION_UNITS` for such builds.

For a Python batch of source kernels, the compiler releases a work-directory
library after every consumer has opened its persistent cache entry. Generated
sources, object files and build logs remain available. Compile-only consumers
keep their work library. A failed publication keeps its work output for
diagnosis.

Callback lookup reuses digests of immutable Python code objects through an
identity-keyed weak cache. Source location remains part of the digest, even
when Python considers two code objects equal. Callable defaults, captured state,
referenced functions and source file identities are still read on each lookup;
replacing `__code__` changes identity immediately. Nonstandard mutable constants
or metadata in a code object disable digest reuse. No registry or complete callable identity
is persistently cached by this optimization.

Within one synchronous observation outside a build session, an exact
absolute source path already in the Python inventory can supply its content
digest to callback inspection. External files still require their own reads.
Publication and subsequent lookups take fresh observations. A build session
keeps its per-file source resolution and revalidation checks.

`compile_commands.json` is retained for read-only adapter, specialization and
object inspection. Source/IR getters never invoke a build to synthesize missing
evidence, and optional disassembly tools report explicit unavailability.

### ARM thread-local geometry and toolchains

Python compilation captures the calling thread's independent SVE VL and SME
SVL. Both lengths participate in factory, lowering, artifact and batch identities;
hardware detection or a cost-profile override is not a vector-length snapshot.
Generated C++ uses the captured lengths for constant geometry while retaining
sizeless SVE representations. It does not require compiler support for a fixed
streaming-vector-bits flag. Actual code-generation architecture is recorded
separately from the optimization cost profile.

CPU matrix lowering reads the compilation target's feature attestation before
expanding a recipe. It uses lexical geometry bounds and packed operand
provenance to select one native or vector implementation. That recipe handles
its own tails. A shape-specialized factory can compile another artifact for
different ABI metadata.

Lexical geometry reuses facts from earlier statements in each block. A
dominating assertion or control edge may refine those facts at later sites.
Native matrix recipes can borrow a packed window at a dynamic origin when
these facts establish aligned spatial panels and complete reduction groups.
The window retains the pitch of the original packed operand.
The compiler can use them to bound a row-major temporary for the final value
of a pointwise matrix epilogue with a column-contiguous destination. The
ordinary transpose lowering copies that value in the destination dtype, and
the existing workspace planner accounts for the temporary.

On ARM, the emitter outlines large resident worker callbacks so serial and
pool dispatch can call the same body. Nested architectural owners and hot
loop bodies retain their existing inline and ABI rules.

Grid programs have unordered execution. Their owners must provide independence
between programs. Lowering summarizes memory effects between grids and uses
root alias facts to decide whether a resident team needs a phase barrier.
Inside each program, the same facts can eliminate redundant historical-read
snapshots. The compiler can select a bounded disjoint memory body once per
worker while retaining the same worker count and program dispatch.
An entry assertion covering two whole ABI tensors supplies the corresponding
physical proof to both grid planning and memory lowering. The proof recognizes
strides derived from a fully static contiguous shape and repeated named ABI
extents shared by shape and stride fields.

A resident grid sequence may have a prefix of invocation-metadata and
whole-tensor disjointness checks. The prepared entry runs those checks on the
leader after the preceding operator has joined and before any program starts.
The eager entry runs the same checks once before dispatch. Metadata values are
local to each lane. A deferred tile capture needs a physical disjointness proof
against external writes so that its eager path cannot require a shared snapshot.
Conditional regions also borrow the team when their predicates use entry
metadata or scalar loads proved disjoint from every external write. Lanes
evaluate the predicate at its original point. Worker capacity bounds both
arms without evaluating inactive launch geometry.

The generated CPU grid selects the smaller of the logical program count and
the effective execution budget. A resident region uses the largest phase's
worker count.

Straight-line scalar assignments in a statically expanded loop retain a
distinct definition at each use. Grid planning can prove the resulting
affine accesses independently, while structured loop-carried values retain
their shared state. A static grid of independent, vector-sized row
reductions may group four complete programs per scheduling unit when each
active worker can still receive work. Grouping preserves reduction order
inside a row and the entry ownership guards.
An ordinary rank-one region that matches exactly one known native vector
word uses one complete iteration. Reductions preserve their identity
initialization and skip constructing additional inactive banks and tails.

A Grid can borrow an earlier packed capture when the same storage proof
establishes that every write in its body preserves the captured bytes. A
root-level disjointness assertion can establish this across parameter
storages. Missing disjointness or an intervening write retains capture
materialization.

Outlined callbacks, Grid and Team share the capture plan for immutable ABI
pointers and dimensions. Scratch owners and mutable locals keep their
original lifetime and reference semantics.

CPU dot and pack planning use the same lexical read proof for the point of
capture, intervening writes, and root disjointness. Recognized architecture
calls distinguish memory accesses from register state changes. An
unclassified call still invalidates the proof.

SME matrix recipes can convert FP32 accumulators to BF16 directly on a
contiguous output column. They read a vertical ZA slice and use a masked
converting store. Fused arithmetic epilogues on a column-major output
continue to use the buffered path.

For unit-stride row output, compiler-planned SME writeback can fuse native
FP32 pointwise arithmetic and fast negative exponential. It may read the
old value of the exact destination lanes it will overwrite. Current
column broadcasts and matching row views of FP32, BF16 or FP16 can be
loaded at writeback when their read interval is disjoint from the output.
Potential overlap and historical reads take the buffered path. Wide
row-major FP32-to-BF16 output can use native converting stores directly.
Explicit `sme.apply` retains its selection/conversion contract.

Buffered AMX writeback uses that exact-destination proof to load the
prior row at the writeback point. A historical or differently indexed
producer keeps its ordinary captured read.

The CPU planner can select streaming B loads per AMX dot for a sufficiently
large current native BF16 B panel, as defined by the processor profile. An
explicit schedule retains precedence. SME FP32 dots with a complete narrow
axis can pair tiles along the other axis and handle its partial tiles with
the existing predicated leaves. A dot with a native packed operand and FP32
accumulators keeps complete 2 × 2 groups in the interior even when either
output axis ends in a partial group. One SME accumulation region computes
the interior and fringes.

Guarded scalar fills through addresses loaded in the loop retain their
original order. Automatic unrolling keeps one copy of this guarded loop
body. An explicit unroll hint still permits duplicating complete iterations
while preserving their order.

An SME dot may convert directly from a proven K-contiguous read while
producing a native panel. FP32 conversions to and from BF16 or FP16 keep
their original precision boundary and zero-pad partial storage groups.
Chained conversions, masked loads and unresolved captures retain value
staging. The instruction leaf receives the same physical descriptor used
for privately prepared panels.

For a widening FP32 dot with a borrowed native peer, the compiler can
transpose the BF16 or FP16 operand in its original storage type. The
policy bounds opposite spatial reuse to four FP32 streaming words. The
MOPA operand is still FP32, widened by a contiguous converting load. The
private panel retains its physical pitch and zeros padded spatial rows.

For FP32 dot operands whose source is proven contiguous along K, the SME
matrix packer transposes complete spatial and reduction blocks directly
from the source view. Separate predicated loops handle the spatial and K
remainders. The private packed layout keeps its whole-chunk pitch, and
the consumer reads only the logical K groups. K-contiguous grouped operands
also pack directly from the source when their last spatial panel is partial.
Public and private packing share this fringe traversal.

For a single FP32 output word with a borrowed native B panel, bounded
logical K and a proven disjoint output, the SME planner can place A's
row-to-column transpose in the two ZA tiles beside the two accumulators.
This path uses one owner and no memory-backed A panel. Wider output or
unproven read geometry uses normal packing.

Fixed x86 register programs preserve the captured vector basis across
reinterpretations. Fixed pieces can then be reused by register slices
without extracting individual lanes.

A batch may contain kernels captured under different VL/SVL pairs: the build
thread need not use those lengths. Entry adapters reject execution with a
different current pair; callers obtain the appropriate specialization through
`T.jit` or `T.compile` again. Worker regions propagate the caller's lengths and
restore the persistent workers' original settings before returning.

Compiler attestation includes effective `CXXFLAGS` when resolving implicit
headers and runtime libraries. A complete matching attestation can be read
without taking the publication lock. An absent or incomplete record is rechecked
under the lock before publication. A project-private GCC standard library selected
by clang is therefore a distinct content-addressed toolchain. On the ARM
cluster, `benchmarks/arm_toolchain_setup.sh` prepares this library under the
project's `build-toolchain-gcc14` directory, without changing af3 or global
configuration; source its generated `job-env.sh` inside scheduled jobs before
running Python/CMake. Both online and offline package caches remain inside the
selected private storage. Only C++ headers/development files and runtimes are
installed: clang remains the compiler and the host's C library is reused.
The generated task-local envfile selects that same Clang pair for both kernel
compilation and the shared Torch adapter through `CC` and `CXX`. The envfile
applies to the compute job and leaves the activation hooks and global settings
outside that job.
An offline, checksummed package bundle can be passed with
`--offline-package-dir` if compute nodes cannot access the login-node proxy.
When explicitly permitted for a cluster run, `--scratch-root` instead selects
an existing task-private, non-symlink `/tmp/vecops-*` or `/dev/shm/vecops-*`
directory owned by the current UID with mode `0700`. Headers and runtimes stay
inside that directory, not the shared temporary root; its `job-env.sh` applies
only to that compute-node job. Preserve logs/results separately before node-local
scratch is reclaimed. Changing the selected toolchain path/content changes its
attestation rather than reusing an artifact linked to an unavailable old runtime.

For quota-constrained validation, the verified deployment can instead retain
only the selected C++ headers, GCC development/start files and a checksummed
compressed bundle in the project. Each scheduled job unpacks those files into
its private scratch directory; shared runtime libraries remain in a durable
project-private directory selected by explicit link flags and RPATH. The
job-local envfile must locate the unpacked header tree relative to itself,
verify its payload and the durable runtime contents, and select clang before
any Python import. Runtime ELF dependencies must not point to reclaimed
scratch directories. This deployment does not install a second GCC compiler,
change af3, or require a global shell modification; retain probe and actual
JIT evidence separately from merely successful extraction.

`benchmarks/arm_job_env.sh` is the sourceable, self-contained entry point for
this deployment. Activate af3 in a scheduled ARM compute job, then set the
job-local `VECOPS_GCC14_BUNDLE`/`VECOPS_GCC14_BUNDLE_SHA256`,
`VECOPS_DURABLE_LIBGCC`/`VECOPS_DURABLE_LIBGCC_SHA256` and
`VECOPS_DURABLE_LIBSTDCXX`/`VECOPS_DURABLE_LIBSTDCXX_SHA256` pairs before sourcing
it. Its adjacent standard-library-only Python helper verifies the archive,
runtime libraries, active interpreter and project print header; extracts the
headers into a fresh UID-owned mode-0700 directory; and performs Clang syntax,
link and execution probes for format, floating `to_chars`, atomic wait/notify
and the actual print facility. It records the exact commands, compiler and
probe identities in `VECOPS_ARM_JOB_ENV_MANIFEST`.

Bundle extraction rejects hard links, special files, path escapes and arbitrary
symbolic links. The deployment's four `installation/lib/libgcc_s.so{,.1}` and
`installation/lib/libstdc++.so{,.6}` links are the sole exception: all four
must exist and name exactly the explicitly selected, hash-verified durable
runtime files. Link chains and archive members beneath those links are
rejected; extraction never follows a link to write runtime contents.

Source this shell before importing NumPy, Torch or vecops: it preloads both
durable runtimes for future Python processes and selects the same explicit
Clang drivers for CMake and the Torch bridge. On-demand Torch runtime builds
use the selected interpreter's Python development headers and record their
content and SOABI in the cache identity. The C++ driver invocation keeps
its `clang++` spelling even if it is a symlink to `clang-19`; resolved binary
contents are attested separately. A successful probe alone does not establish
JIT correctness, numerical accuracy, performance or editable installation.

BiSheng Clang 19.1.7 on the ARM validation cluster may omit its AArch64 UBSan
runtime archives even though `-fsanitize=undefined` is enabled. The
task-private `benchmarks/arm_sanitizer_setup.sh` installs only the matching
`libclang_rt.ubsan_standalone-aarch64.a` and
`libclang_rt.ubsan_standalone_cxx-aarch64.a` from the checksummed conda-forge
`compiler-rt_linux-aarch64-19.1.7` package into the project-local
`build-toolchain-compiler-rt19/clang19-resource` resource directory. It symlinks
the existing Clang builtin headers and verifies both ordinary execution and a
deliberate signed-overflow diagnostic using explicit Clang 19.1.7. This is a
task-local resource-dir selection, not a global compiler/runtime installation:
it does not modify af3, shell startup files, BiSheng's installation, or the
UBSan flags, and it never falls back to GCC. Keep the package SHA, private
archive hashes, and probe evidence with the validation run.

Inaccessible unrelated system-header paths are represented by explicit error
identities rather than crashing discovery or being silently omitted. Error
identities are never memoized, so restoring access causes contents to be
re-attested.

Relative include paths are anchored when a Python `Compiler` is created. Empty
components and `.` in `CPATH`, `CPLUS_INCLUDE_PATH`, and `C_INCLUDE_PATH` mean
that captured directory and are preserved as absolute entries; relative `-I`,
`-iquote`, `-isystem`, and `-idirafter` options in `CXXFLAGS` or compiler flags
are anchored there as well. The normalized environment is shared by the
compiler identity probe and native CMake build. An implicit working-directory
root from an empty path-list component is validated through each source's
resolved include closure instead of recursively inventorying unrelated
workspace outputs. Explicit include directories and non-empty include roots
retain directory inventory checks for shadowing headers.

For diagnosing an unexpected cache invalidation, set
`VECOPS_BUILD_INPUT_TRACE` to an absolute JSONL file path whose parent directory
already exists. Read/write identity checks append component digests (tool paths
and content digests, system-header roots, linked runtimes, hardware digest,
generator, and configuration key); failed publication validation appends the
source-input comparison and a bounded path-level diff. Environment values are
not included. This trace is observational: it does not affect identity hashes
or relax validation. Cache-only mode neither discovers tools nor writes trace
records, including when the variable is set.

Python compiler identities read complete file contents and rebuild sorted
directory inventories on every check. They do not memoize content from
filesystem notifications: writes through an open shared mapping or an external
hard link can escape those notifications. Metadata probes retain explicit
permission and missing-input diagnostics, and never replace content reads.
Cold compilation validates input identities before and after building;
individual reads and scans are not an atomic filesystem snapshot.

### Scalable-vector compiler compatibility

ARM builds using SVE probe the selected C++ compiler for a reproducible
SimplifyCFG common-store sinking crash (a scalable `TypeSize` is requested as
a fixed integer). Only when that exact diagnostic occurs and a second probe
succeeds does configuration add `-mllvm=-simplifycfg-sink-common=false`.
Other optimization passes and `-O3` remain enabled. The probe covers both
source C++ and generated DSL kernels; its bounded execution, compiler identity,
result and selected flag are retained for build/cache attribution. CMake
applies the same test for its ARM target configuration.
Its Clang probe suppresses automatic crash-reproducer files while retaining
the diagnostic in the attestation; this avoids accumulating preprocessed
sources across isolated builds. Suppression applies only to the probe, not
to kernel compilation.

## Recordable C++ source kernels

A source-parsed DSL template can declare one audited tensor pair through
`T.template(kernel, inplace=(("source", "destination"),))`. The source is
read-only, the destination is write-only and both are required tensor
arguments with the same dtype, shape and strides. Shared dynamic symbols
may describe their geometry. The implementation must read each former
element before its first overwrite, including across concurrent grid tiles.
The generated source artifact carries the call argument indices. Native plan
preparation verifies their bound geometry and exports its existing inplace
ABI contract. The graph separately verifies storage ownership and the last
read of every alias before binding the result to the source allocation.

Define `VECOPS_RECORDABLE_KERNEL` and accept `execution::KernelBuilder&` as
the leading `__kernel__` parameter. Tensor arguments are symbolic typed
`TensorArgument`s; runtime scalar arguments are `ScalarArgument`s. The DSL
`T.template(source=...)` annotations and positional ABI stay unchanged.
`__kernel__` executes only while building a plan. It may inspect metadata and
declare grids, buffers and prepared operations; data work must be registered
with `grid`, `worker_grid` or `single`.

A one-lane source plan whose body uses its own thread team can call
`require_synchronous_replay()` on the builder. The same prepared plan binds
current inputs and declared scratch, but only exposes synchronous replay to
the embedding. A graph ends the active VecOps team before this call so the
external executor can use the caller's granted CPUs. A plan with any
multilane stage rejects that declaration.

```cpp
#define VECOPS_RECORDABLE_KERNEL 1
#include "vecops/execution/KernelPlan.h"
void __kernel__(vecops::execution::KernelBuilder& k, auto x, auto out, auto alpha) {
  using namespace vecops;
  k.grid<static_cast<nint_t>(spec::Parallelism)>(
      "scale", meta::cint<0>, x.template size<0>(), meta::cint<1>,
      execution::kernel_bind(x, out, alpha),
      [](auto, const auto& item, auto x, auto out, float alpha) {
        for (auto i = item.begin(); i < item.end(); ++i) out(i) = x(i) * alpha;
      });
}
```

Registered bodies are stateless; all state enters through explicit bindings.
Bindings retain typed layouts, not first-invocation addresses. Use `.pattern()`
or `tensor::unbind(arg)` for address-free planning. Transformed patterns can
use `TypeOnlyPatternMetadata<Transform>` without constructing a bound closure.
Do not hide pointers/references in `kernel_constant` or arbitrary metadata.
C++ effect declarations remain an author contract, not compiler-proven purity.

The adapter exports the optional `vecops_kernel_plan_query_v1` C ABI.
`Executable::prepare` builds a dedicated instance without executing tensor
computation. Eager calls retain a bounded TLS instance cache. Exact tensor
metadata, optional presence and execution services identify an instance;
addresses and runtime scalar values can change. Grids do not call the builder,
source entry, allocator or operator preparation on replay. A logical-task-only
provider executes synchronous individual grids; a resident provider executes
all grids in one submission.


For data-dependent compact work, record the scan as `single` (or a grid),
write a one-element `nint_t` count buffer, and use
`indirect_grid<P>(name, maximum, count, bindings, body)`. The recorded maximum
fixes storage and worker capacity; the current count determines executable
programs on each replay. A count outside `[0, maximum]` cancels execution.
When the plan contains only this grid, its count is available at entry and
synchronous execution dispatches only the workers with nonempty shards.
Several stages running in one resident team use the recorded worker capacity.
All workspace allocation and preparation occur before grid execution.

`kernel_bind` accepts symbolic tensors, runtime scalars, prepared state and
plain owned metadata. Plain metadata is copied into a `KernelConstant`;
borrowed addresses and bound tensors must instead be represented by symbolic
slots. Receive prepared state as `const auto&` in callbacks to avoid copying
its scratch owners on each worker. A local `constexpr` used as a template
argument must remain a constant in the callback, rather than becoming a
runtime parameter with the same name.

`tensor::layout_view(source, layout, element_offset)` and symbolic
`tensor::transpose<I, J>` construct address-free views. They preserve the input
slot, existing view offset, and the layout's Const/Dynamic types; neither
materializes a tensor nor converts its dtype. The caller must ensure that the
new layout fits the underlying storage. View offsets derived from runtime
scalars belong inside a recorded callback, after resolving those scalars.

## Preparation sessions

`vecops.BuildSession(parallelism=16)` shares an explicit compilation budget
across source-kernel, graph pointwise, bridge and output-transfer preparation.
The budget is independent of execution threads. Outside a session the default
uses `VECOPS_BUILD_CPU_LIST` before the calling thread's affinity; close-pinned
OpenMP workers must not reduce the compiler to one job. Explicit compiler job
counts may be smaller than the session budget, but cannot exceed it. On Linux,
ready kernel and Torch runtime work may overlap. The CMake launcher and the
Torch runtime build share an interprocess compiler and linker slot pool. This
bounds concurrent tool invocations across build frontiers.
The executor can be submitted while the model trace is collected. Real capture,
initialization and binding retain their dependencies. `concurrent=False` selects
serial frontiers. At most one independent session is active per process; worker
contexts explicitly inherit that session, with synchronized content snapshots.
Cached compiler objects use a durable per-process launcher route so they can be
reused across sessions and outside sessions. The launcher queues commands only;
it does not participate in artifact identity or alter compiler flags.

`BuildSession.current()` exposes the active preparation owner. Applications
can submit its graph executor, record timing, and obtain a runtime fingerprint
with the selected installation generation or attested build dependencies.
`BuildSession.application_fingerprint()` records source inventories and current
bytes within that preparation snapshot. JIT bindings owned by a session are
released on exit. Executable handles already returned to callers retain their
own specialization and lifetime.

The factory binding observes Python code, defaults, closures, reachable
function bindings and named globals. Warm calls check the saved references
without traversing the source dependency graph again. The optional Torch
tensor specialization path keeps one recent metadata match per binding table
and checks the same compilation policy and SVE/SME lengths before reuse.

Installation preparation writes every output into a new generation directory.
The receipt covers the native libraries, source and toolchain artifacts, worker
coverage, and configured Torch runtime. A validated generation is selected by
atomically replacing its publication pointer. Readers inside the same session
continue to use their selected directory during a later publication. A new
reader checks the receipt and content before choosing an installed artifact.

On Linux, an active session with `VECOPS_BUILD_CPU_LIST` explicitly set binds
each compiler/linker child to one CPU from that list: CPUs are sorted and slot
`s` selects `cpus[s % len(cpus)]`. The list accepts comma-separated CPU numbers
and inclusive ranges. Every listed CPU must already belong to the launcher's
current OS affinity grant; invalid, empty or ungranted lists fail before the
compiler starts. The launcher never expands that grant. Without an explicit
list, or outside an active session, the child retains the inherited mask.
The lowering subprocess pool shares the same slots and verifies its inherited
affinity before binding. Each process has a private random route directory
and each session owns a fresh slot directory. Reports collect launch records
before the session removes the slot directory.

Domain-isolated CPUs may be excluded from scheduler load balancing. A wide
`taskset` mask alone then permits CPUs without distributing forked compilers
among them; use this explicit slot binding for a reserved isolated CPU pool.
One shared budget and identical lists assign simultaneous distinct slots to
distinct CPUs while the budget does not exceed the list length. Larger budgets
intentionally reuse CPUs modulo the list length. Separate sessions, including
different model ranks, have separate slot pools: identical lists may collide
across those pools. Use disjoint per-rank lists or a genuinely shared budget to
obtain job-wide exclusive assignment. Slot binding controls compiler process
placement, not the number of threads an individual compiler creates.

Each command receipt keeps the original `cpus`/`allowed_cpus`, the validated
`requested_cpus`, `assigned_cpu`, the launcher's `bound_cpus`, and a child
affinity observation immediately after spawn. `child_affinity_verified` records
whether that observation matches; a child which already exited can leave it
unknown. This is a launch-time observation, not a guarantee that a custom
compiler wrapper will never change its own affinity.

Workers claim ready work in their shared artifact filesystem. Ready native
requests are ordered before claims using per-source Ninja compile timings
(`build-costs-v1.json`), with source and local include size as the fallback.
An explicit `VECOPS_BUILD_COST_PROFILE` selects a read-only history. The
batch publication check re-reads its source and compiler dependency leaves.
The final session seal still validates the complete input inventory. Session reports retain observed source costs,
per-command queue/start/end timestamps, per-leaf validation times and graph
capture versus lowering/binding stages. `BuildSession(profile_directory=directory)`
additionally records cProfile data for metadata discovery and lowering/binding,
never inside executable capture's data-escape guard. Keep those diagnostic runs
separate from unprofiled latency samples. Failed sibling frontiers are joined
before their session is released.

A build session resolves ordered include paths once per effective environment
and base directory. Empty entries keep their implicit search semantics.
Validation at publication and seal resolves links again. A discovery collector
belongs to its current context. Background builds inherit the session but have
no writable request collector. Restored declarations share a pool only inside
the discovery transaction. A stored compiler policy must still match the live
toolchain before its declarations may be used.

The `scalable-sink` toolchain event reports the compiler version subprocess,
wrapper and installed-driver content identities, opening the lock file,
waiting in `flock`, reading the policy record, probe compiler subprocesses,
and publishing a new record as separate elapsed times.

Native CMake targets and Python compilation use the same installed
`VecopsScalableSinkProbe` source and runner. An ARM target requiring scalable
SVE first compiles the ordinary probe. The runner applies the sinking option
only when the compiler emits the matching diagnostic and the retry succeeds.
An unrelated failure stops configuration. The shared probe files enter the
toolchain identity, and a cache-only Python process consumes the previously
verified decision without launching the compiler or CMake.

The session reuses content identities and include-closure structure while
planning. Include search candidates and resolved paths are checkpoint leaves:
new local quoted headers, earlier include-root shadows and symlink retargeting
invalidate a cached closure without inventorying unrelated generated outputs in
the source directory. It re-reads bytes and
directory inventories before/after actual cold builds and at the preparation seal.
Changing source, SDK, toolchain, Torch headers/libraries or adding shadowing
headers rejects the preparation session. The underlying `_watch` primitives
remain uncached and existing provider locks/validators remain in force. Inputs
must remain stable during preparation; this is not an atomic filesystem view
or an mtime-based persistent cache. Library and header inventories can use native readers on the build CPU mask.
Ordinary lookups use at most eight readers within the process affinity and configured build CPU mask.
The block hash format for large Torch libraries is independent of reader count. Every checkpoint still reads fresh bytes and returns
the same identity as a serial scan. `report_path` writes frontier timings,
request counts, budget and snapshot hit/validation costs.

A read-write Python operator requests its native compiler only after a
persistent artifact miss. Explicit preparation still constructs a compiler.
When a session needs a source-tree SDK it builds a content-addressed package under
`sdk-packages-v1`, locked across processes and atomically published only after
installation and file hashing. Generated kernel projects consume exported
CMake targets and do not rebuild the runtime. Kernel-specific flags are kept
out of the SDK key; inherited CMake environment flags and the SDK/toolchain
identity remain in it. Installed file inventories and hashes are verified.
`BuildSession(reuse_sdk=False)` retains source-tree consumption. Package SDK
installations and cache-only kernel providers retain their existing behavior.

### Shared compilation work and graph preparation diagnostics

Graph discovery records DSL declarations and native requests. Missing work can
be shared by ranks with matching template, target and ABI identities, verified
visibility of the relevant cache and independent CPU grants. Each participant
publishes a random witness, tests exclusion and verifies mutual visibility.
Aliases of the same directory can cooperate across machines. Source claims
live under the source root and native claims under the artifact root. A
session token and exclusive file creation separate concurrent jobs and claims.
These ranks claim work as capacity becomes available. The lowering queue uses
the build session's subprocess pool. The native queue consumes published source
receipts as they become ready and groups compatible requests for Ninja.
Durable source and native provider locks guard concurrent jobs using the same
cache. Each rank verifies its required artifacts after the build exchange.
Multiple translation units from one DSL lowering share the kernel's
specialization. Process-local compiler callbacks use the same lowering
interface in the parent process.

Built-in lowering publishes a versioned manifest of ordered logical translation
unit names and their content hashes. The compiler maps those input file paths
to logical names in path macros and debug locations. Resolved external
dependencies and toolchain/ABI inputs remain part of the artifact identity.
Copy the generated source store and artifact store together to move a prepared
cache. Discovery resolves the source manifest in the current job's cache root.
Handwritten source files and custom lowering retain their path-sensitive identity.

The build session reports `lowering-cache-lookup`, `dsl-lowering`,
`dsl-lowering-kernel`, and `native` separately. The lowering frontier includes
dispatch, subprocess startup when needed, and source publication. Per-kernel
worker times overlap. The native frontier covers native batch preparation,
including provider planning and loading. Compiler command receipts provide
the separate C++ compilation and link intervals. Retrying a failed batch
validates the generated-source receipt and the native artifact independently.

Executable graph capture records immutable filename/line/function provenance by
walking at most 47 caller frames, matching the former bounded stack extraction.
It does not format source lines or retain live frames. Registering an already
known Tensor preserves the existing metadata contract and updates annotations
and ownership flags without recomputing metadata that `GraphCapture.tensor`
would discard. Storage alias checks, operator restrictions, data-escape guards,
RNG preservation and initializer/steady-state bindings remain active. Reports
separate `graph-capture` and `graph-lower-bind`; captures are not C++ rebuilds.

### Planning graph source kernels before real capture

`@vecops.region` collects pointwise requests for its body
during the existing FakeTensor request trace. Discovery and real replay share
`_pointwise_plan.select_kernel`, including dtype/layout/broadcast guards and
short reductions. The requests enter the same collector as model native
kernels, so compatible kernels share one Ninja batch. Successful bulk
preparation marks only artifact readiness; real capture still creates fresh
buffers, ownership proofs, initializer cache bindings and steady programs.
AF3 names the complete Evoformer and denoiser boundaries and predeclares the
one-element grid-seed offset kernel. Unsupported operations retain ATen.

This path is disabled for real-tensor discovery and semantic memory-graph
capture: retaining real intermediates would inflate memory and inserting
shadow artifact requests must not alter the memory graph. A selector miss at
real capture retains the ordinary preparation path and shared build budget.
The build-session report records discovered kernel families and request count;
Ninja logs remain the authority for actual object builds and deduplication.


### Vector option migration validation

The x86 mask-prefix helper now uses the same forced-inline clamp as the
previous AMX metadata path. CPU source lowering emits no AMX metadata
preamble. The SVE placement preamble remains tied to actual SME ownership.
Outlined exp/log/reciprocal tails in ordinary SVE code and inline tails in
manual SME owners are separate code-placement requirements.

For a before/after comparison, use the same CPU, compiler revision, vector
length, compiler flags, and DSL workload. Regenerate the C++ and native
artifact with each checkout. Compare branch targets and machine code
excluding file paths, symbols, and assembly labels.

| Target | Cases | Acceptance |
| --- | --- | --- |
| Local x86 AVX-512/AMX | Full tiles and masked M/N/K tails, supported native and vector targets, normal and exceptional grouped bf16 inputs | Compare tile bodies, tail masks, loads, stores and spills using the lowered recipe for each compiler target. Retest the affected shapes with paired runs. |
| 920f-4 SVE/SME | SVE-only kernels and actual SME owners, normal inputs plus exp/log/rcp/rsqrt exceptional lanes, equal and unequal VL/SVL when supported | Verify the existing disassembly gate for each SME owner and private compute body. Compare outlined SVE tails, inline SME tails, and streaming/ZA lifetime. |
| Vec option codegen | AVX/AVX2/AVX-512 and 920f-4 SVE, enclosing loop compiled with `NDEBUG`, each assumption compared with the unrestricted route | Check disappearance of the applicable NaN, large-angle, or saturation work. Include trig near roots and poles, signed negative reciprocal inputs, subword and multiword shuffle patterns, and inactive lanes containing invalid inputs. |

For the opt-in bf16 grouped-dot configuration on the DSL side, compile
with `pass_options={"cpu_preserve_bf16_dot_subnormals": True}`. This emits
`vec::opt::fp::preserve_subnormals` on bf16-to-f32 grouped dots. The default backend selection and
native dot path remain in use for ordinary calls. Start with
`test_dsl_outline_vector_fallback.py`, `test_dsl_math_placement.py`, and
`test_dsl_private_widening_bf16_specials.py`. Measure throughput and latency
on the relevant target before declaring performance parity.

One local source-to-object comparison covered auto `dot` with both fallback
placements, auto tiled `matmul`, and explicit vector `dot`. GCC with
`-O3 -DNDEBUG -march=native` emitted identical instructions and relocations
before and after removing the AMX metadata preamble. This comparison used the
same source and headers except for the AMX placement change. For a
fixed-width SVE build, set the test process to the matching vector length
before entering fixed-width code and verify the vector length on that
process. The default shell vector length can differ from the core's
maximum.

### Registered pointwise lowering

`OpDef.pointwise` describes the lane domain, result kind and available
options of a same-shape call. The frontend infers broadcast geometry and
constructs an ordinary expression, preserving a compatible explicit
`VectorTag`. Runtime masks and inactive results remain DAG operands.
A prefix mask has an explicit positional node, so a layout pass cannot
commute it across an unordered lane permutation. Static accuracy, facts,
and subnormal options are immutable payloads.

`CPUImplementation` controls the public vec CPO and scalar spelling.
The same scalar mapping is used for built-ins and registered CPOs.
An ordinary vector expression shares the existing operation scheduler and
emitter. Accuracy-sensitive unary operations retain the physical-word
helper when all options are independent of the enclosing tag. Explicit
predicates and tail-constrained assumed inputs use the typed CPO directly.
The compiler captures semantics and implementations together in an
immutable environment, including their versions and code-generation choices.


### DSL matrix target capability receipts

Python DSL lowering snapshots the generated-kernel target before expanding
matrix recipes. The CMake probe uses the SDK architecture policy, the selected
C/C++ compiler, the effective flags and the captured vector lengths. It reads
the same feature macros used by native kernel headers. Each probe command
has a 30-minute limit. If interrupted, it stops its command group before the
temporary configure directory is removed.

The capability receipt is keyed by build-input identity and stored under
`cache_dir/target-capabilities`. Cache-only execution reads the receipt
without running compiler tools. Explicit native matrix requests must match
the recorded instruction family and operand subfeatures.

## Iteration facts and proof lifetimes

The kernel cleanup pass reads an ordered snapshot of the IR. It commits
only changed statement lists after completing the traversal. A shared
control block and its descendants cannot be specialized along one incoming
edge. Writes still kill dependent facts. The lexical index distinguishes
control edges from other ownership, including hidden metadata. Incremental
worklists and geometry caches live for one pipeline invocation. A hit
requires current ordered contents, and geometry additionally checks the
operation catalog and projected ABI inputs. The final memory proof witness
independently walks the final program.

Within the built-in pipeline the use index certifies closed immutable
subgraphs by walking ownership edges. Cleanup can skip those subgraphs,
while retaining witnesses for lists and blocks. CSE may reuse structural
keys of closed expressions in one shape-number namespace. It reconstructs
representatives in lexical order on every run and rechecks state reads
against the current mutable names. Both key tables are retired together
at the size limit. The automatic pipeline releases its indexes on success
and failure. Recursive visitors detach their working sets after use without
changing the process garbage collector.

A scoped result can prove a fact without changing the executable expression.
For example, simplifying a clipped loop bound independently of a captured
view can break their correspondence. Preserve the symbolic header unless
it becomes constant. Apply signed induction bounds only with stable inputs
and a representable exit increment. A clipped length can have a tighter
range than either endpoint suggests. Restrict both possible operands of
min/max before taking their interval and congruence hull. Round the two
reachable endpoints before joining when only two values are feasible.

The emitter may replace a normalized `min(B, E - i * B)` by a last-tile
choice inside the exact static grid. It requires a unique coordinate,
positive native constants, a nonempty remainder and exact coverage. This
does not split the loop or duplicate the body. Physical padding never
authorizes a logical read. Unknown or unsafe layouts retain the original
whole-output check, and unproved hardware accesses retain an exact check.
