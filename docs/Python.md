<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Python JIT API

The public Python API is implemented above the low-level `vecops._C` pybind11
module. Applications use `vecops.language` for kernel templates and the
classes and functions exported by `vecops` for runtime services; `_C` is an
expert/debugging escape hatch and mirrors C++ types
without Python convenience behavior.

Importing `vecops` does not import NumPy or Torch. Dtype conversion recognizes
those frameworks only when the application has already loaded them. Canonical
string names (e.g. `"float32"`, `"bfloat16"`, `"bool"`/`"bool_"`) are recognized
without either framework and use the same normalization in compilation, JIT
arguments and automatic output allocation. In particular, a BF16 string
annotation does not require a NumPy BF16 dtype registration. Torch allocation is
supported directly; NumPy automatic BF16 output allocation requires an extension
dtype already registered by the application (e.g. `import ml_dtypes`). No optional
extension is imported implicitly. `None` remains an unspecified schema dtype and
is rejected as a concrete dtype, rather than being interpreted as NumPy's FP64
default. Non-native-endian NumPy dtypes are rejected consistently by metadata
normalization and native tensor views.

Python dtype names, byte widths and allocation adapters are maintained centrally
in `vecops._dtype`; DSL dtype wrappers use `__vecops_dtype__` to expose their native
enum without a dependency from runtime normalization to the DSL frontend.
Compilation, JIT argument keys, automatic outputs and debug metadata all use this
normalization. Torch unsigned 16/32/64-bit tensors are supported when provided by
the installed Torch version, including through the shared Torch adapter.
C++ type spelling and ABI mappings remain backend/boundary-specific.
The memory NumPy allocator and memory-plan Torch adapter use the same allocation
adapter, explicitly allowing framework-only storage dtypes such as complex.
Allocating that storage does not extend the supported kernel ABI dtype set.

## Stateless random tensors

`vecops.ops.random` provides Torch-style `rand`, `randn`, `rand_like`,
`randn_like` and `random_bits` for strided CPU tensors. Each call requires an
explicit, immutable key. The `*_like` functions inherit the input's dtype,
device and memory format by default. The other functions accept `dtype`,
`device` and `out`. Float sampling supports float16, bfloat16, float32 and
float64. Bit sampling supports the unsigned 8-, 16-, 32- and 64-bit dtypes
available in the installed Torch. It defaults to uint64 and uses the low bits
of each generated word for narrower types.

```python
import torch
from vecops.ops import random as R

root = R.key(12345)
stream = R.fold_in(root, "diffusion", "noise", request_id, step)
local = R.slice_key(stream, global_shape=(samples, atoms, 3),
                    index=(slice(first_sample, last_sample), slice(first_atom, last_atom)))
noise = R.randn(key=local, dtype=torch.float32)
```

The names `"diffusion"` and `"noise"` distinguish use sites. Integer labels
such as the request or step ID distinguish logical draws within a use site.
Applications can also use a distinct stream per sample by folding in a
stable sample ID and using the per-sample global shape.
`fold_in` appends labels to the derivation path. `split(key, count)` derives
independent indexed child streams when no application labels are needed.
`Key.to_bytes()` and `Key.from_bytes()` preserve the versioned stream
identity across processes.

Use the same stream and global shape on each process. The caller supplies its
own rank-preserving slices with Python start, stop, step and ellipsis semantics.
The slice binds the stream to those global row-major element positions and
supplies the local output shape. With the same dtype, sampling backend and
floating-point mode, `R.randn(key=local)` produces the same values as
generating the full tensor and indexing it with the same slice. Replicated
slices produce identical values. Changing process count, rank assignment,
worker count or tile boundaries preserves the mapping. Fold a new logical label
into the stream before binding a slice for a fresh draw.

In version 1, global index `i` selects word `i % 2` of the Threefry2x64
counter block `i // 2`. The high counter word selects the distribution.
Uniform sampling returns values in `[0, 1)`. Normal sampling uses Box–Muller
and binds its two results to the same pair of global positions. Float64 uses
the full words for the transform. The other floating dtypes use the high
32 bits of each word, with half and bfloat16 results rounded from float32.
Floating-point rounding in the normal transform can differ across instruction
sets. The key API has no mutable generator state and sampling leaves the
Torch random state untouched.

The DSL kernels consume runtime extents, origins and projection metadata.
`SliceKey.descriptor` exposes the immutable `StreamDescriptor`, with the key,
global origin, innermost width and stride, and outer axes ordered from inner
to outer. Adjacent affine axes merge when the outer stride equals the inner
extent times its stride. Singleton axes do not change the logical positions.
A globally contiguous slice
uses the flat kernel. The row kernels consume a runtime number of projection
axes. Groups of short rows share one SIMD traversal after decoding their
positions into bounded worker-local scratch. Dense row-major output is filled
directly. For a non-contiguous `out`, each active stride in ascending order
must cover the span of the preceding axes. Transposed and regularly padded
views that meet this check use a contiguous buffer followed by a copy.

When a separate prepared graph consumes eager random values, use
`rand(..., graph_input=True)` or `randn(..., graph_input=True)` at the producer.
Metadata discovery compiles the scratch-free producer and observes the output
shape without requesting a managed workspace for it. Replay receives the
result as an ordinary tensor input. This option requires contiguous output
storage and a contiguous interval of the global stream.

To fill a tensor inside a prepared CPU graph, pass the three words returned by
`key_words(key)` as a contiguous int64 tensor. `randn_from_key_words(words,
out=destination)` reads the descriptor at replay time and fills the caller's
contiguous floating-point output with the corresponding normal stream. The
descriptor can change between invocations without changing the graph. The
kernel checks for a nonnegative origin, verifies that the interval fits in
signed int64, and rejects overlap with the key words before writing.

## Floating-point subnormal mode

`vecops.set_flush_subnormals(True)` enables hardware flush-to-zero for the
calling thread and publishes `VECOPS_FLUSH_SUBNORMALS=1` for vecops worker
tasks. On AArch64 this sets FPCR.FZ and FPCR.FZ16; on x86 it sets MXCSR.FTZ
and MXCSR.DAZ. `False` clears those bits. Other FP control bits are preserved.
Use `vecops.current_thread_flush_subnormals()` to inspect the calling thread.

Call this before importing a framework that creates its own CPU worker pool:
new threads inherit the caller's mode, while an already-running framework
pool must be configured on its own threads. Existing vecops workers apply the
process setting when entering a logical task. The mode changes treatment of
tiny floating-point values and can change results near zero; applications
should opt in after checking their numerical tolerance.

## Native thread-pool regions

`vecops.native_thread_pool_region(threads)` keeps the process-local native
worker team active across a bounded series of vecops submissions:

```python
with vecops.native_thread_pool_region(torch.get_num_threads()):
  state = native_attention(state)
  state = native_transition(state)
```

The context manager is nestable and always releases the active region on an
exception. Use it only when every parallel operation inside the region uses
the native pool; an interleaved Torch/OpenMP operation would otherwise compete
with the active workers for the same CPU set. Pass `enabled=False` to make the
region a no-op when selecting the executor at runtime.

## Compiler and directories

`vecops.Compiler()` discovers CMake and matching C/C++ compilers lazily. The
priority is an explicit argument, the corresponding environment variable, and
finally a supported executable on `PATH`. Resolved absolute executable paths
are passed to CMake. The generator defaults to `CMAKE_GENERATOR`, then Ninja
when its executable is available, otherwise CMake's platform default. Kernel batches require Ninja to execute the cached rules.

Persistent artifacts default to the platform user cache:

- `$VECOPS_CACHE_DIR`, when set;
- `$XDG_CACHE_HOME/vecops` or `~/.cache/vecops` on Linux;
- `~/Library/Caches/vecops` on macOS;
- `%LOCALAPPDATA%/vecops/Cache` on Windows.

The default build root is `$VECOPS_BUILD_DIR` or the `builds` directory below
the same user cache. Use a local scratch/NVMe path explicitly when appropriate.
`cache-only` does not discover build tools and creates neither cache nor build
directories.

The default cache namespace contains an explicit Python SDK generation. It is
bumped whenever generated-adapter semantics or the packaged SDK ABI changes,
so a new compiler cannot silently reuse an artifact emitted by an older
adapter generator. An application-supplied `cache_namespace` takes ownership
of that compatibility boundary.

The native module also exports a build-API version. Batch compilation checks
that version and its required symbols before touching CMake. This catches an
editable installation whose Python files come from a newer checkout while
`vecops._C` still comes from an older build, and reports the exact editable
reinstall command instead of failing later with a missing pybind attribute.

```python
compiler = vecops.Compiler(
  target="native",
  cache_mode="read-write",  # cache-only | read-write | compile-only
  cache_dir=None,
  build_dir=None,
  cc=None,
  cxx=None,
  cmake=None,
  generator=None,
  jobs=None,
)
```

When `target="native"`, `VECOPS_TARGET_ARCH` may select a more specific
process-wide default without changing every recipe declaration. For example,
`VECOPS_TARGET_ARCH=NativeFixedSVE` keeps the native ISA feature set while
compiling ordinary SVE code for the width detected by the source SDK (or the
explicit `VECOPS_FIXED_SVE_BITS` CMake setting). An explicitly non-native
`target=` argument is never overridden. Fixed-width artifacts require the
runtime threads to use the matching SVE vector length; use `Native` when that
contract is not controlled by the embedding.

A wheel contains a relocatable compiler SDK below `vecops/_sdk`, including
headers, `libvecops`, and the CMake package. An editable installation loads
Python modules from the checkout. It keeps native files beside the installed
`_C`. The JIT checks `_sdk/editable.json` against the current extension, SDK
headers and libraries, and native inputs under `include`, `src`, `cmake`,
`third_party`, `python/bindings` and the top-level CMake file. A mismatch
selects the source tree for kernel compilation. Reinstall after changing
native interfaces or installed extensions. Already loaded operators retain
their original bindings. Restart the interpreter to load a new extension.

Receipt version 2 records separate directory digests for each source
component and each installed SDK tree. A legacy receipt selects the source
tree until reinstallation. SDK and system inventories use up to eight readers
for a standalone lookup and up to four within a build session, subject
to the available CPU grant. Overlapping system roots can share
file reads by absolute path inside one synchronous observation. Each root
is still enumerated. Subsequent observations and publication checkpoints
read fresh bytes, including changes with a restored timestamp.

Read-write artifact hits skip native builder initialization in eager and
batch execution. Normal build input checks still apply. Changes in DSL
library helpers invalidate lowering. If the generated units, native schema
and build inputs still match, the compiled module can be reused. Built-in
DSL pipelines materialize full IR snapshots on inspection and check the
recreated source against the compiled declaration.

On a matrix capability cache miss, the packaged SDK (including a verified
editable SDK) queries the configured native kernel rules. A raw source
checkout can use a small standalone probe without building libvecops.
Read-only lookup requires an existing attestation. User include contents
participate in the target key, including potential header shadowing.
Separate validation at publication rejects inputs changed during a query.

SDK and system inventories can be shared inside a single lookup. They
are rechecked at independent publication boundaries. Standalone native
GCC and Clang driver queries can overlap within the compiler job limit.
Independent tool binaries can be hashed in parallel. Session validation
continues to register and check each input. A build
session retains its own checkpoint and scheduling policy.

For CPU lowering, each analysis region can number immutable scalar
subexpressions and share referenced names and integer term keys. Bounds,
lexical definitions, branch assumptions and proof results remain scoped.
Opaque metadata and graphs exceeding the indexing budget use full traversal.

With spare build slots, eligible generated DSL kernels can compile their
ABI adapter and compute body concurrently. GNU and Clang builds can also
reuse either validated object independently. See [Compiler.md](Compiler.md)
for eligibility and cache inputs. A restored unit appears as
`# Restored` in the build graph. It does not imply a final artifact hit
and cannot satisfy cache-only execution.

GCC, Clang and AppleClang use the same policy for eligible DSL kernels.
Set `Compiler(pch=...)` or use `VECOPS_PCH` before constructing compilers.
An explicit argument overrides the environment. Existing compiler snapshots
retain the selected policy.

| Policy | Cold build without a prefix | Prepared prefix | `prepare(common_headers=True)` |
|---|---|---|---|
| `auto` (default) | Compile directly | Reuse | Prepare |
| `always` | Build and use | Reuse | Prepare |
| `never` | Compile directly | Ignore | Rules only |

For multiple kernels, prepare headers once with the intended compiler,
target, environment and cache directory.

```python
import vecops

compiler = vecops.Compiler(pch="auto")
compiler.prepare(common_headers=True)
```

A call to `prepare()` alone prepares only the rules. A compiled module hit
skips PCH work even under `always`. Unsupported configurations still use
textual headers. See `docs/Compiler.md` for target and toolchain checks.

To share setup across empty user caches, run the following once after
installing a current, writable SDK, using the deployment compiler and CPU.

```python
import vecops

generation = vecops.Compiler().prepare(shared=True, common_headers=True)
```

This publishes compiler rules, native target features and supported common
prefixes in the SDK. It does not import Torch or specialize a kernel. The
default local preparation above still works without a writable SDK. Shared
preparation rejects cache-only mode and custom header search paths. Set
`CC`, `CXX` and the search path consistently during preparation and use.
Repeat preparation after reinstalling or changing the toolchain. A new
kernel still needs compilation. Existing model preparation takes precedence
for installed rules.

The packaged CMake target also
exports vecops' transitive runtime dependencies, including OpenMP when enabled;
JIT modules that link the static archive therefore do not need to rediscover
or spell those dependencies themselves.

For a deployment with a fixed PyTorch installation, configure VecOps with
`-DVECOPS_BUILD_PYTHON=ON -DVECOPS_BUILD_TORCH_RUNTIME=ON` and set
`Python_EXECUTABLE` to that environment's interpreter. The Python install
component contains `libvecops_torch_rt.so` with the operator adapter, graph
executor, and allocator binding when memory support is enabled. The optional
communication extension is `libvecops_torch_comm.so`. The optional resident
pool provider is `libvecops_torch_pool.so`. Installed
extensions are loaded on first use and checked against the active Torch
version, git revision, C++ string ABI, and Python extension ABI. VecOps
validates the communication adapter before registering its process-group
backend. Enable `VECOPS_BUILD_COMMUNICATION` to include the communication
adapter in the installation. The installed MPI variant uses the MPI toolchain
selected for the SDK by CMake. Runtime topology and CPU ISA
dispatch still use the existing communication policy.

This option is off by default. The operator adapter and executor share one JIT
library when a matching installed runtime is absent. Communication can also
build on demand. The Torch CPU allocator requires the installed binding.
Set compiler flags on the SDK build when using installed extensions. The
extension-specific JIT compiler settings apply to on-demand builds.

Finalize a Torch-enabled developer installation after placing it at its final
prefix, using that environment's Python, compilers and target CPU. The install
step emits the Torch libraries. The following step prepares the resident pool
for Torch's OpenMP runtime, the reusable CMake rules and supported Clang or GCC PCH,
the DSL target capability receipt, and the shared byte-row transfer and
weight-pack kernels. Use the intended compiler and header search paths when
finalizing the installation.

```sh
CC=/path/to/clang CXX=/path/to/clang++ python -m vecops._installation --parallelism 8
```

This command is the target-environment part of installation. Generic wheels
are unpacked by pip. Editable installations can use prepared products while
their implementation and installation receipts match. After installation, VecOps resolves compatible prepared
products below `vecops/_sdk/prepared`. A preparation is published under a
filesystem lock with a receipt. The receipt records normalized build inputs
and identifies its SDK, Torch ABI, final path, CPU features, and vector state.
Common kernel entries carry the runtime argument schema, native specialization,
artifact path and content digest. Runtime loading validates the installed
artifact and binds it through the shared Torch dispatcher. It does not
resolve build tools or elaborate a DSL template. Compiler search paths such
as `CPATH` affect JIT and the finalization build, independently of runtime
loading of installed kernels. Relative entries and empty path elements in
those inputs are resolved in the compiler's definition directory.

Model JIT still uses `VECOPS_CACHE_DIR` and can be cleared independently.
It reuses installed CMake rules and PCH only for matching toolchain inputs.
Re-run finalization to prepare a new prefix or target, or to rebuild with
different installation inputs.

`vecops.prepare_torch_runtime()` is also available as an explicit startup
call. It checks the installation first and can prepare missing components in
the JIT cache. Common packs use dynamic extents and outer strides with a
unit-stride inner axis. Native packing formats and element types select the
artifact. Byte-row transfer covers dynamic rows, widths and strides, with
separate artifacts for the selected Torch and adaptive CPU pool grants when
they differ.

```python
import vecops

vecops.prepare_torch_runtime()
# Also prepare the optional communication extension and resident pool.
vecops.prepare_torch_runtime({"communication": True, "resident_pool": True})
```

Options can be provided as a mapping or keyword arguments. Unknown keys emit
a warning. Set `runtime=False`, `cmake=False`, or `kernels=False` to
disable the corresponding preparation step. Kernel preparation may configure
the required build rules on a cache miss. Use `parallelism` to bound its
compilation workers. When `resident_pool` is omitted, the call prepares it if
`VECOPS_THREAD_POOL=torch-resident`. The communication extension follows the
normal MPI configuration, including `VECOPS_COMM_MPI_CXX` when set. The
resident provider requires a compiler compatible with Torch's OpenMP runtime.
This API prepares artifacts without initializing a process group, changing the
CPU allocator, or preparing any model kernels. Call it outside
`vecops.cached_artifact_execution()` so cache misses may be built.

## Expression-based language frontend

`vecops.language` (`import vecops.language as T`) is the Python
metaprogramming frontend. Source kernels use `T.jit`, `T.template`, and Python
dimension expressions. The old signature-derived decorator and string tensor
annotation modules have been removed. `T.template(source=...)` forwards to the
source file's `__kernel__`; omitting `source` parses the function body as a
typed Python kernel DSL and emits CPU C++ using public vector APIs.

```python
import vecops
import vecops.language as T

@T.jit(out_idx=[1])
def scale(B, D, stride_D, ComputeType: T.DType):
  @T.template(source="kernels/scale.cpp")
  def kernel(
    input: T.Tensor((B, D), (stride_D, 1), T.float32),
    output: T.Tensor((B, D), dtype=T.float32),
    factor: float = 2.0,
  ):
    ComputeType  # capture a value used only by C++

  return kernel
```

`T.jit` binds each call to the factory signature, applies defaults, and keeps
`**kwargs` in the order supplied by the caller. Integers and booleans become
named `T.Const` values and retain their distinct types. Floats retain all 64 bits,
including the sign of zero and NaN payloads. Tuples are normalized recursively.
Concrete dtype objects become canonical `T.DType` values. A factory parameter
annotated with `T.DType` also accepts dtype names, including per-value conversion
for annotated `*args` and `**kwargs`. Other string inputs retain their text,
and other factory annotations are ordinary type hints.

Factory inputs and their cache keys come from the same normalization step.
Passing a named integer to another `T.jit` factory binds it to the callee's
parameter name without modifying the caller's value. Dynamic symbol bounds and
alignment participate in specialization. Runtime observations are omitted from
factory inputs, including those inside derived expressions and tuples. Pass
values that determine elaboration as arguments and treat captured dependencies
as immutable, including state reached through helper functions. JIT validates
nonlocal captures and global reads in the factory and its nested code. The live
binding guard follows Python helper and DSL function references and checks the
captured code, defaults, and value bindings. Content identities are acquired at
preparation and compilation boundaries.
An object with `__vecops_cache_token__` must supply an immutable token covering
its observable contribution to elaboration. Observation state may keep a
stable token when it has no effect on the returned specialization.
`cache_clear()` starts a new
generation. An earlier elaboration can finish for its original caller while the
new generation resolves independently. Build sessions own separate bindings for
work in their context. Eager workers outside that context use the process's
default bindings.

`T.jit(..., pipeline=..., pass_options=...)` forwards the compilation pipeline
and pass policy to `T.compile` for returned templates, including scheduling
cost-profile overrides. Plain Python return values/forwarders remain uncompiled.
The decorator snapshots the option mapping and output indices. Option values
and pipeline objects must remain immutable for the decorator's lifetime.
Built-in `loop_fusion` (bool) and `max_fused_reductions` (positive int)
participate in the persisted lowering identity. Custom pass registries,
custom pipelines, debugging options, and other pass options require local lowering.

`T.Const` arithmetic builds exact integer expressions. `T.dynamic()` creates
a bounded, aligned runtime value which does not specialize the artifact;
expressions combining named dynamic and Const leaves validate shape/stride
relations at runtime. A comparison involving an unresolved dynamic value is
not proven and is false in Python control flow, while `T.is_value(x)` reports
whether `x` is compile-time known. `T.any` is the unconstrained dynamic value.
Anonymous dynamic leaves passed through a `TensorType`-only helper factory
receive deterministic internal names before IR/schema capture. Distinct
dynamic objects remain independent; repeated references to one object enforce
the same runtime dimension, including derived dense-stride expressions. These
internal names are not a public API and do not depend on allocation addresses.
Whole-tensor disjointness checks use the admitted shape and strides, including
derived dimensions. A checked slice or reindexed view only proves properties
of the storage span it covers.

`T.Tensor(shape, strides, dtype)` accepts tuples or lists in the annotation.
Use `T.bfloat16`, `T.float32`, and the other built-in dtype objects in annotations
and operation arguments. Canonical names such as `"bfloat16"` and supported
framework dtypes are accepted as input and normalized immediately. Explicit
`T.DType(value)` normalizes a dtype in a Python factory or a compile-time DSL
expression. Inside parsed DSL, `x.dtype == T.bfloat16`,
`x.dtype.itemsize`, and `x.dtype.is_floating` are compile-time expressions.
`itemsize` and `bits` describe storage, including one byte for `T.bool_`.
A vector predicate has separate lane geometry.
Omitted strides mean dense row-major for the current source backend; the IR
retains the omission so a future backend may select a padded non-overlapping
layout. Explicit strides may describe padding, overlap, zero strides, or
negative NumPy strides. Automatic output allocation computes the complete
reachable storage interval rather than multiplying shape extents, so aliases
inside such layouts remain in bounds. Torch does not expose negative-stride
tensors and rejects that automatic-allocation case.

`out_idx` uses Python indices (including negative indices) over the template's
positional parameters; keyword-only runtime scalars are excluded. It controls
output order. A caller may provide those tensors explicitly or omit them. Omitted
outputs are allocated in the framework/device of the first tensor argument;
one output is returned directly, multiple outputs as a tuple, and no outputs
as `None`. Dtype is taken from the annotation or inferred from the first tensor
when the annotation omits it.

A source template's tensor annotation supplies its concrete ABI dtype.
A bare reference in its body explicitly exports a C++ specialization symbol,
for example `ComputeType` becomes `vecops::spec::ComputeType`. The body is never
executed for a source template.

`T.compile`
exports every referenced name when multiple `T.Const`/`T.DType` variables alias
the same value (for example, `NativeA = NativeB = T.float16`). Dtype bindings
retain each lexical name, and integer aliases retain the original captured value
for delayed batch compilation. Source-less DSL templates keep their Python
capture environment. `T.jit` caches factory elaboration and returns an
operator declaration for source-less templates. The declaration records the
specialized template, argument contract, and target policy. A normal call
outside discovery materializes it on demand. Explicit `T.compile` outside a
collector also materializes its source for compiler inspection. Ordinary
Python callables and forwarding wrappers are cached and returned unchanged.

`Optional[T.Tensor(...)]` and `T.Tensor(...) | None` both mark an optional
input. Tensor descriptors have a stable hash for Python's typing caches,
including older supported Python versions; binding symbolic names does not
invalidate that hash. The hash is not artifact identity: template/compilation
cache keys still use canonical dimensions, dtype, access and capture values.

Calls made inside `vecops.collect_compile_requests()` allocate output metadata
or framework tensors, record declarations and bound specializations, and skip
execution. `vecops.compile_batch()` lowers outstanding DSL declarations and
feeds their generated translation units and handwritten sources to the same
native batch planner. During distributed preparation, ranks with compatible
declarations and independent CPU grants can claim batches from the same cache
filesystem. Every rank loads its required artifacts from the cache. DSL source and native
build claims are independent, so published source can be compiled while other
workers lower remaining declarations. Captured configurations with
different ABI contracts remain distinct native targets. The distributed planner
compares granted CPU numbers within each Linux host and permits independent
host grants to compile in parallel.

Pass `translation_units=(...)` to a C++ source template to compile companion
source files with the same specialization and link them into one executable.
Relative paths are resolved beside the entry source. Each companion and its
include closure contributes to cache identity, and saved preparation recipes
retain the list. Use `dependencies` for inputs that should only be tracked.

### Source-less vector kernels

```python
@T.jit(out_idx=[1])
def softmax(M, N, dtype):
  @T.template
  def kernel(A: T.Tensor((M, N), dtype=dtype),
             C: T.Tensor((M, N), dtype=dtype)):
    for row in T.serial(M):
      x = T.load(A[row, :], dtype=T.float32)
      T.store(C[row, :], T.library.softmax(x))
  return kernel
```

The outer factory runs ordinary Python. The inner body is **parsed, not
executed**: dynamic `if`/`while` become runtime control flow; constants are
partially evaluated. `range`/`T.serial`, `T.grid`, constant `T.unroll`,
typed scalar/tile/vector loop-carried variables, `break`/`continue`, assertions
and source-located errors are supported. New scalar/tile values (including
nested tuples) defined on both dynamic branches are joined automatically;
names defined on only one branch cannot be used afterward. Tile/vector state
keeps its dtype, predicate kind, logical shape and explicit vector tag.
Dynamic shape equality is checked at runtime. Views cannot be rebound across
loops; use explicit `T.alloc` storage instead. An unrolled region cannot use
`break`/`continue`. Kernels return through output tensors.

Literal scalar locals and pure constant `T.func` results retain compile-time
identity, so they can feed `T.static_assert` and specialization branches.
Immutable captured Python `bool`/`int`/`float` values, tuple elements and
helper defaults use the same scalar IR literals when consumed as expressions;
ordinary constants such as a captured `BM = 32` do not require `T.Const(32)`.
If a runtime loop or branch updates such a local, it is promoted to mutable
scalar state before that region. Immutable tuples support compile-time
slicing and starred tuple expansion; runtime tuple slice bounds and mutable
iterable unpacking are not supported.

Weak-literal metadata controls promotion; it is not a distinct storage dtype.
Boolean literal `flush` values (including the omitted default) remain valid
for printing. Loop-returning helpers use strong scalar result slots and allow
weak literals and explicitly typed values of the same dtype on different
return paths; different dtypes still require an explicit cast.

Python numeric literals in DSL expressions are **weak**: they do not widen an
existing floating tile/vector. Thus `float32_tile * 0.5` computes in FP32,
including intermediate rounding, rather than implicitly computing in FP64.
An integer or boolean value combined with a weak Python float computes in FP32
when the float is zero, NaN, infinity, or its finite nonzero magnitude lies in
`[2**-149, (2-2**-23)*2**127]`; otherwise it computes in FP64. This is a
magnitude-range rule, not an exact-representation guarantee for every Python
float. In particular, `int32_tile * 0.5 + 0.125` no longer truncates the
constants to integers before arithmetic. Output stores still convert to the
destination dtype after the floating computation.

Explicit `T.cast`, typed runtime scalar parameters and compiler-created typed
literals are **strong** operands. Their floating dtype participates in the
common computation type: FP64 dominates, FP32 dominates small-floats, and
mixed FP16/BF16 computes in FP32. Same-type half tile/vector arithmetic retains
that dtype; scalar FP16/BF16 arithmetic retains the existing FP32 computation
policy, with explicit casts/stores providing the rounding boundaries. A
literal promoted to mutable control-flow state becomes strong. Scalar-only
expressions containing only untyped Python literals keep Python's existing
double-precision constant-folding behavior. Constant folding preserves strong
types and rounds typed literals; small-float literals follow the public scalar
constructors' FP64-to-FP32-to-FP16/BF16 chain.

The shared rules also apply to `T.where`, elementwise `min`/`max`, and
comparisons. A predicate retains its numeric lane basis. Explicit fused
multiply-add promotes FP32 and FP64 as described below.

CPU vector scheduling emits a single-use load/cast pair as one converting
load. Its mask, inactive values, and original read capture remain dependencies;
the unused pre-conversion memory read is omitted, including in masked tails.

Tile values retain snapshot semantics: `old = x; x = x + 1` leaves `old`
unchanged, and `x, y = y, x` reads both old values before updating either.
The CPU state-placement pass keeps small fixed tiles and bounded scalable
vectors in independent Vec/Mask locals (also in sizeless SVE); large/dynamic
tiles use private scalar scratch with staged simultaneous updates. No arrays
of Vec/Mask objects are generated. This is a conservative placement policy,
not a global register allocator or a universal no-spill guarantee.

`T.func` helpers are source-parsed and inline by default, including their immutable
captures and inline policy in cache identity. `@T.func(inline=False)` retains
a private non-inlined call for each kernel specialization and call site. No
public symbol or cross-kernel helper cache is created. Scalar/tile/tuple results
use caller-owned slots; tile states crossing the call use scalar storage, so
sizeless SVE values never become closure members. Locally declared states can
still use registers. Calls may contain hardware regions, but cannot cross an
already-active AMX/SME instruction region. Views and compile-time descriptors
are not return values of private calls: use output arguments, or retain the
default inline helper for descriptor construction.
The CPU backend plans private-call captures after storage and hardware planning.
Entry tensor data-pointer snapshots are materialized only when these plans
need them for value capture; ordinary inline accesses retain `.data()`.
Eligible invocation-invariant tensor pointer/metadata snapshots and lexically
available, singly defined scalar bindings are copied by value. Pointer copies
retain the original pointee access and alias semantics. Mutable return slots,
loop induction variables, tile states, resizable storage owners and unknown
bindings remain by reference. The plan does not change private-call boundaries,
evaluate expressions earlier, or copy scratch pointers before a resize.
For each referenced ABI tensor root, the plan includes its existing size/stride
snapshots as well as logical-view metadata: alias guards may inspect the whole
physical root. Historical-read identities also select any already-established
snapshot condition for value capture after region protection. These conditions
are immutable booleans; snapshot Buffer owners and their live data pointers
retain their existing reference and lifetime semantics.
The tested BiSheng Clang 19 toolchain crashes while optimizing the large
outlined SME cache schedule, so that library schedule remains inline. Private
calls are currently used by the smaller ordinary-SVE PackedDot leaf; moving an
entire hardware schedule behind a call requires separate target validation.
Conditional scalar/tile/tuple returns and early
returns from nested loops are supported. A helper return exits only the
helper, not its caller kernel. Inline loop returns lower to lexical exit regions;
private calls keep the exit continuation inside their own closure. A value helper that reaches its end without returning
raises a runtime error. Result shapes must be available before the result
slot is declared. Arbitrary host calls, mutable captures, exception
handling, generators and optional DSL tensor operands are rejected. A source
template's body remains ignored as before. Source-less definitions require
inspectable, file-backed Python source; they are not bytecode interpreters.
DSL tensor annotations require an explicit dtype. Assertions remain checked in
release builds; scalar indexing still requires valid caller-provided bounds.

The CPU compiler reasons about integer metadata at the point where it is used.
Nested loop bounds retain their dependence on earlier induction variables.
The compiler can project affine expressions, positive integer quotients and
ordered `min`/`max` expressions onto the metadata available at an enclosing
boundary. A proof of an empty domain discharges all obligations in the body.
The compiler also uses these proofs to remove checks on logically indexed
vector values and to certify capacities, packed windows and Grid launch
geometry. Each proof uses the declarations and conditions that dominate its
program point.

Binding checks cover the tensor ABI, including declared shapes and strides.
Hardware instruction coordinates, hardware operand geometry, writable
layouts where required, checked scratch sizes and packed physical layouts
have separate contracts at their use or admission boundaries. An explicit
assertion or a checked contract requires a runtime check when static analysis
cannot prove it. Ordinary scalar tensor coordinates, register primitives
with a documented caller-supplied index, and the backing storage lifetime
remain caller obligations. Gather and scatter validate active payload indices
where those indices are read.

`T.tile(A)` and positive-step slices describe memory regions; negative physical
strides are allowed. `T.transpose(A)`/`A.T` change address mappings without
copying. A store of a last-two-axis permutation automatically selects dense
loads, an explicit named register butterfly and dense stores when legal,
including leading batch planes and fused elementwise expressions. Masks,
broadcasts and unusual layouts retain the general memory path. For independent
dynamic extents, an equality guard selects the blocked conversion when the
source and destination agree. `T.library.transpose_copy(A, C,
compute_dtype=...)` is the rank-2 visible `T.func` algorithm, with a linear-copy
specialization for dense single-row/column shapes. Conversions fuse into
load/store boundaries; a sole widening conversion may move after the
permutation on x86 without changing lane values or rounding.
`T.reshape` preserves the strides of unchanged leading memory axes and
requires a dense suffix for the axes it reindexes. It preserves the element
count. For computation values it performs a logical reshape. Dense read/elementwise DAGs fold
back to dense views; general value reshapes have a register-only lane fallback.
`T.transpose(value, axes=...)` and `value.T` transform computation values too.
`T.expand_dims(view_or_value, axis=-1)` inserts a singleton axis;
`T.squeeze(view_or_value, axis=-1)` removes one, checking its extent at runtime
when necessary. Memory transforms remain zero-copy and value transforms retain
their logical coordinates when broadcast into higher-rank consumers.
Compile-time tuple parameters such as transpose axes and reshape extents may be
immutable tuples captured from the surrounding Python factory or written as
literals in the kernel. Their scalar leaves are normalized at the DSL call
boundary; mutable lists remain unsupported.
Shapes broadcast
statically where possible; unknown relations are checked at runtime. A source
extent must equal the destination extent or be one; incompatible extents error.

### Register primitives and explicit indexing

`T.shuf(value, indices)` follows the public vec API's **native-word-local**
shuffle contract, not a global permutation of an arbitrarily large virtual
vector. Indices must address lanes in their native word. `T.local_shuf(value,
(...))` applies a compile-time lane order independently in each 16-byte block.
The order contains one in-range entry per block lane; repetitions are legal.
Neither primitive generates Vec/Mask arrays. `T.element_at(value, (i,...))`
extracts a scalar using valid caller-provided logical coordinates; the current
word-local shuffle DAGs are evaluated in their original layout before a scalar
or differently laid-out consumer accesses them.

`T.gather(view, indices, dtype=None, mask=None, other=0)` loads a rank-one
memory view using an int32/int64 index tile (which may have multiple axes).
For a higher-rank memory view, pass a tuple containing one logical coordinate
per memory axis. Coordinates can be scalar or broadcastable index tiles;
at least one must be a tile. `T.indices(shape, axis=-1)` produces an int64
coordinate grid along one compile-time axis, without storing a dense grid:

```python
rows = T.expand_dims(T.load(Idx), 1)
columns = T.indices((Idx.shape[0], A.shape[1]), axis=1)
selected = T.gather(A, (rows, columns), dtype="float32", mask=rows >= 0)
```

Indices are in **logical elements**, including for negative/padded strides.
Active indices are bounds checked; inactive indices may be invalid and never
form load addresses. Conversion is fused into `load_convert`. Gather values
retain the usual alias/snapshot protection.

`T.scatter(view, indices, value, mask=None, unique=False)` writes through the
same indexing convention. Supply one coordinate per memory axis, or an index
tile directly for a rank-one view. Coordinate tiles broadcast to a common
shape. Duplicate destinations are written in lexicographic index-tile order
by default, so the last active lane wins. `unique=True` promises that active
coordinates address distinct destinations and permits native indexed
`store_convert`. Both paths use the same default saturating
conversion as `T.store`: float-to-integer truncates toward zero, clamps at
both endpoints, and maps NaN to zero. A failed bounds check may leave earlier
chunks written; neither operation promises transactional error handling.
Across `T.grid` programs, scatter destinations must remain independent of
other programs' accesses. The indexed-store bounds check confines active
coordinates to the declared destination view.

`T.mask_all/any/none/count/first/last(predicate, unroll=2)` query all logical
lanes, excluding physical tail padding. First/last are flattened logical
indices, or -1 if absent; empty all/none are true, any is false, count is zero.
These use native mask operations; numeric reductions keep separate semantics.

### Local loops, general folds and resident collectives

`T.parallel(*extents, layout=T.ExecutionLayout(...), unroll=2)` describes
tile-local iteration, **not** a thread-pool grid. `order` is an outer-to-inner
axis permutation. An optional `vector_axis` must be innermost and yields a
tagged index vector. The current CPU fallback orders scalar axes and emits
explicit SIMD for the vector axis. `T.simd(stop, vector=T.Vector(...))` or
`T.simd(start, stop, ...)` yields clipped index vectors, including the tail:

```python
for index in T.simd(N, vector=T.Vector("float32", N=16)):
  value = T.gather(A, index, dtype="float32")
  T.scatter(C, index, value * scale + bias, unique=True)
```

Local parallel/SIMD loops do not support break/continue. `ExecutionLayout`
does not alter memory strides, cache blocking or worker/warp placement.

`T.reduce(value, reducer="add"/"min"/"max", axis=None, unroll=2)` retains
the builtin vector reduction paths. A custom `@T.reducer(identity=...,
associative=False)` is a pure binary scalar/tuple combiner, accepting two
matching values and returning a matching scalar/tuple. Inputs may be tuples
of equally shaped tiles, for example `(value, logical_index)` for argmax.
Identities are cast to the corresponding input dtype. Ordered custom folds
preserve left-fold order. With `associative=True`, a pure combiner consisting
of independent add/min/max components and their exact neutral identities
uses the same logical FoldLoop and SIMD lowering as builtin reductions.
Coupled tuple state (e.g. argmax), non-neutral initial values and unrecognized
combiners retain ordered scalar loops. `T.scan(value,
reducer="add", axis=-1, exclusive=False, reverse=False)` supports builtin or
custom scalar/tuple combiners and uses ordered CPU loops plus private scalar
output storage. It is not yet a specialized SIMD prefix-scan kernel.

Builtin reductions, including reductions nested in scalar arithmetic, are
normalized to explicit logical fold regions **without scalarizing SIMD**.
Independent equal-domain folds and axis folds share source computation and
iteration (`max_fused_reductions=2` by default). Dependent normalization phases
remain separate; scalar epilogues can be safely deferred but not recomputed
across writes. Adjacent local loops use a shared domain/state/effects analysis:
only pointwise or independent accesses may fuse. Runtime root-span disjointness
and physical non-overlap guards preserve the original program for aliases.
Unknown effects, mutable bound dependencies, helper exits and synchronization
remain barriers. Prefix consumers may fuse at the scan's actual write site,
including exclusive scans, eliminating private intermediate storage on the
non-alias path. `pass_options={"loop_fusion": False}` disables these generic
loop/consumer transforms.

`T.simd(..., unroll=2)` supports fixed and scalable extents. Proven clipped
arange accesses become normal converting memory operations; arbitrary indices
keep gather/scatter and their bounds checks. Full operation-major SIMD groups
use unmasked constant-width chunks and a separately clipped tail. Lowering
does not create another strip-mining loop around a proven single scalable
chunk. Live vectors remain individually named, never C++ arrays.

```python
shared = T.shared((workers,), dtype="float32")
with T.team(workers=workers) as worker:
  shared[worker] = local_value
  T.barrier()
  total = T.team_reduce(T.load(shared[worker]), op="add")
  C[worker] = total
```

`T.team` invokes one callback per **resident** worker, respecting executor
capacity and execution budgets. The requested count is a maximum: size shared
storage for it, and partition work using `T.worker_count()`/`T.worker_id()`.
`workers=0` selects the execution budget. Missing resident-team support errors
for multiple workers; a single worker is synchronous. Teams cannot nest inside
loops/grids/other teams. Barrier and team_reduce currently require team-top-level
control (including inline helpers at that level); unproven branch/loop
uniformity is rejected. Team bodies cannot return/break/continue or mutate an
enclosing scalar/tile state. Ordinary owned allocations inside a team are
worker-private; declare shared storage before entry. Overlapping non-atomic
writes remain the caller's responsibility. Provider cancellation releases
barrier waiters when a worker fails.

`T.team_reduce(value, op="add"/"min"/"max")` returns the same scalar to every
worker, in worker-id fold order. Shared scalar slots are protected by two
barriers, not arrays of vector objects. `T.atomic_add/min/max/exchange` and
`T.atomic_compare_exchange(view, expected, desired)` operate on writable scalar
views of 32/64-bit integers or float32/float64 and return the observed old
value. `order` is relaxed (default), acq_rel or seq_cst. Required alignment is
checked; min/max use ordinary comparisons, preserving a stored NaN and
ignoring a NaN candidate. Concurrent accesses to an atomic location must all
be atomic or separated by a team barrier.

### Replayable workspace and composable attention/math

`T.alloc(shape, dtype=T.float32)` declares owned, dense scratch. Declare it
before a Grid to share one buffer across stages, or inside a Grid to obtain
task-private storage. The compiler may forward the allocation into a value
and eliminate its storage when the consumers permit it. It binds retained
storage to the same scratch plan in eager invocation and graph replay.
Initialize each element before reading it. Scratch contents have no
cross-call semantics.

Materialized allocations need a capacity bound derived from constants,
tensor metadata or `T.worker_capacity()` (the executor budget at invocation
entry). A runtime value can determine a logical extent if analysis proves a
metadata-only bound on the capacity and the compiler checks it when needed.
Immutable shape tuples support compile-time slicing and starred tuple
expansion (not arbitrary runtime iterable unpacking).
Shape, stride and effective parallelism changes select a different plan.
The default eager Python runtime retains a bounded set of scratch bindings per
calling thread and releases them when it changes the active memory resource
scope. The runtime places and binds scratch before the first computation.
Statically serial kernels can share a resident team submission with adjacent
prepared kernels. Only the leader executes their body. Team synchronization
orders the step with its predecessor and publishes its writes to successors.

Use `T.alloc(tile_shape, dtype=...)` inside a team or grid for private scratch.
CPU lowering describes padded worker replicas before launch and each active
lane accesses its own replica. Disjoint scratch lifetimes may share a binding.
Capacity may be an upper bound inferred from the lexical iteration domain or a
clipped extent. Allocation planning and workspace requests use the same bound.
The logical size is checked at allocation only when its validity depends on
runtime values that the capacity proof does not cover.
A payload-dependent extent like `T.min(length, 128)` can reserve capacity 128
when `length` has the same signed integer type.
Clipped slices can use the requested width as a capacity bound even when
the starting index comes from data. The same bound remains valid through
broadcasting and rounding up to a packed panel size.
In a team, the entry budget also bounds extents derived from `T.worker_id()`
and `T.worker_count()`. If a branch is guarded by comparisons of tensor
metadata and constants, its inactive arm does not evaluate scratch shapes.
The logical tile keeps its actual extent. Compiler-created snapshots,
materialization caches, pack buffers and collective partials use the same
plan. The compiler rejects scratch with no metadata-only capacity bound.

Visible `T.library` helpers include:

- `sigmoid(x, exp_accuracy="fast")` uses one native `T.exp(-T.abs(x))`
  and one ordinary division. It propagates NaN, maps infinities to 0 and 1, and maps both
  signed zeros to 1/2. The exponential retains the selected accuracy tier's
  subnormal behavior. `silu` multiplies by that sigmoid using IEEE arithmetic,
  preserving the sign of zero and returning NaN at negative infinity.
  Both helpers promote small-float inputs to float32.
- `rmsnorm(x, eps=1e-5, axis=-1, unroll=2)`: float32 accumulation for fp16/bf16.
- `softmax(x, mask=None, axis=-1, accuracy="strict", inverse_accuracy=None,
  all_masked=None, unroll=2)` accepts finite active logits and optional masks.
  Boolean masks are directly usable and numeric masks use `T.as_predicate`.
  A supplied mask defaults fully masked rows to zero. Scores marked with
  negative infinity before the call can select the same behavior with
  `all_masked="zero"`. The inverse tier defaults to the exponential tier
  and can be selected independently. Strict normalization uses a dtype-typed
  division. Rank-two last-axis RMSNorm and softmax hoist row statistics and
  retain elementwise tails for dot, packing and store fusion.
- `scaled_dot_product_attention(Q, K, V, output, block_k=64, ...)`: rank-two
  memory views with K `[keys,head_dim]`, V `[keys,value_dim]`, optional scalar
  `scale`, matrix `bias`, query/key masks and causal offsets. It stores output
  and returns the normalized accumulator. The caller chooses query tiles and heads/batch
  grids. An optional `epilogue(result, epilogue_operands)` DSL helper transforms
  the value at the output store before conversion to the output dtype. The
  return value retains the untransformed accumulator.
  When supplied, `block_indices` is a rank-one signed int32 or int64 view.
  Indices select K/V blocks of `block_k` rows in the supplied order. Repeated
  indices contribute repeatedly. A negative index ends the stream. An index
  before the terminator that exceeds the available blocks raises an error.
  Native bounded schedules keep the original reduction extent when every
  slot is used and restrict softmax and PV to the live prefix otherwise.
  `pack_attention_blocks(K, V, block_k=..., format=...)` returns a descriptor
  bound to the original K/V views, block size and packing format. Pass it as
  `packed_blocks` to reuse packing over query tiles. Keep the source views
  unchanged while reusing the descriptor. With `lazy=True`, the creating task
  fills each visited panel once and retains readiness in private storage.
  The compiler rejects using lazy storage from a different parallel scope.
  To share completed packing across tasks, pass `packed_kv=(packed_kt, packed_v)`
  as two read-only B-packed views with logical shapes `[head_dim, keys]`
  and `[keys, value_dim]`. Keep their backing buffers unchanged until the
  consumers finish. The reduction schedule can use the whole panels or take
  block slices. Supply either `packed_kv` or `packed_blocks`.
  Dense automatic attention counts a K or V input in its cache budget when
  the kernel shares a separate packed panel across workers. Passing a view
  of the packed input as K or V charges that operand once. Changing the
  worker schedule for ordinary dense inputs keeps the selected reduction
  algorithm, including its probability rounding order.
  `plan_shared_attention_kv` accounts for padded backing capacity and the
  number of query tiles per head. A single tile per head or a set of tasks
  fitting in one worker wave uses direct K/V consumption.
  `prepare_attention_key_mask(mask)` returns a read-only key-mask view for
  repeated query tiles sharing unchanged keys. Call it once outside that tile
  loop. The CPU target can materialize a Boolean mask in its native predicate
  load width. The returned view preserves the mask truth values, including
  when no mask is supplied.

Attention uses finite valid logits and returns zero for fully masked or
zero-key rows. Optional tensors are selected as `None` in the outer factory,
not nullable runtime DSL parameters. `acc_dtype` defaults to float32;
Q/K/V/output storage must be floating-point; the accumulator must be float32
or float64. Default scaling requires a positive head dimension.
`probability_dtype` defaults to V.dtype, allowing BF16/FP16 dot backends but
rounding probabilities. Explicit float32 avoids that rounding (and can force
a vector rather than matrix-instruction family). `accuracy` and
`implementation` are forwarded to visible math/dot operations. Each streamed
QK block is materialized in row-major scratch. SVE targets apply scale, bias
and the mask while reducing each row maximum, then evaluate the online
rescale across the query block. Other targets apply scale and bias in the
same row traversal that computes the maximum and probabilities, and use an
exact correction of one when the previous and safe maxima have zero difference. The
denominator uses unrounded probabilities. The PV product reads the converted
probability block and updates the running accumulator. Eligible native
matrix recurrences write to the carried accumulator directly when their
inputs are independent of that state and the initializer reads only the
corresponding coordinates.
For indexed BF16 attention with non-strict accuracy, an AMX or SME target
can normalize a group of selected blocks together and evaluate it with one
PV product when the group fits the private L2 scratch budget. Selected
blocks occupy equal-width slots. A shortened block masks its unused score
columns and zero-fills the corresponding value rows. SME copies each cached
value panel using its source K pitch and uses the selected prefix to set
the assembled pitch. The schedule keeps the input order, stops at the
first negative index and counts repeated blocks independently. It sums
unrounded probabilities for the normalization denominator and rounds the
probabilities for PV. Larger groups, strict accuracy and SME blocks with
unaligned packed K boundaries use online normalization.
The compiler can fuse a reduction and its independent side store when they
traverse the same domain. Lexical geometry can establish equal extents even
when the reduction and store use different expressions for the same width.
For a fully covered block, these proofs also specialize the matrix dimensions
and remove clipped addressing from instruction loops with known coordinates.

### CPU software pipeline and architecture operands

`T.prefetch(view, level="L1"/"L2", intent="read"/"write", temporal=True)`
is a synchronous CPU hint for the first address of a nonempty view, not an
asynchronous copy. `T.pipelined(..., stages=2, distance=1, unroll=2)` uses
serial range syntax and a registered planning pass: eligible straight-line
reads generate guarded lookahead prefetches. Control-dependent reads are not
speculated; with buffering disabled, runtime data is not moved across stores.
The hint does not change numerical iteration order. The current pipeline
keeps an ordered loop instead of operation-major unrolling.

Software-pipeline lookahead guards and double-buffer bank ordinals use
unsigned distances between signed loop endpoints. They do not introduce
signed overflow near int64 limits; an unrepresentable lookahead is omitted.

Opt-in `buffering=True` (with distance=1) automatically primes and rotates two
banks for eligible straight-line, invariant-extent tile loads. A root-level
runtime no-alias guard selects this schedule; aliased inputs/outputs retain
the original ordered loop. Control/state/reduction-dependent loops and
varying-width tails fall back to prefetch-only scheduling, with diagnostics.
Buffering is off by default because extra scalar-storage traffic can cost
more than it saves on inexpensive kernels.

`T.double_buffer(shape, dtype=...)` allocates two scalar-storage banks, selected
as `banks[i % 2, ...]`. Shape accepts a scalar extent or a tuple, including
captured tuples and parsed helper results, just like `T.alloc`/`T.shared`;
shape expressions are evaluated once during frontend expansion. Prime the
first bank and explicitly load the next bank
before consuming the current bank. The compiler does not yet infer arbitrary
double-buffer schedules or asynchronous events; GPU/NPU async semantics are
not advertised by these CPU operations.

Inside `T.amx.region`, zero/load/stream_load return typed, region-local tile
handles. `T.amx.tdp(acc, A, B)` validates dtype, distinct registers and tile
configuration, then emits the public AMX dot instruction primitive. AMX
memory inputs must already have the required packed instruction layout.
Inside `T.sme.region`, `T.sme.load(view)` creates a clipped single streaming
word, `T.sme.mopa(tile, A, B)` selects the instruction by operand dtype, and
`T.sme.store_tile(tile, C)` stores one clipped accumulator tile. All checks
occur before streaming entry; handles cannot escape the region. Inputs need
unit stride and must fit SVL; low-dtype grouped-K packing is caller-managed.
Architecture feature/state ownership remains in the architecture packages,
not in portable T.dot or the top-level execution layout.

Matmul uses a backend schedule IR before C++ emission: NC/KC/MC, native spatial
loops, K recurrence, pack-A/pack-B and accumulator init/finalization are visible
in `compiled.backend_ir.matmuls[id].schedule`. This inspection interface is
internal and may evolve. It retains GEMV unrolling, traversal selection,
packing provenance and first/last-KC fusion semantics.
`pass_options={"cpu_matmul_pipeline": "off"/"prefetch"/"staged"/"auto"}`
selects the CPU schedule. Prefetch guards future addresses before forming them;
distance and hints per AMX operand are controlled by
`cpu_matmul_prefetch_distance` (1..16) and `cpu_matmul_prefetch_lines` (1..16).
Staged vector/SME kernels prime, rotate and drain two **register** operand banks
without changing MAC order. AMX's common 2x2 kernel occupies all eight tile
registers, so its staged path uses panel/cursor prefetch instead of a ninth
tile or a new scratch copy. CPU staging is not asynchronous packing. `auto`
currently selects `off` via the centralized target cost policy; small measured
gains do not justify enabling it on every shape/processor.
The option also adds bounded hints to the existing GEMV K-bank traversal;
it does not change GEMV's numerical order or allocate additional AMX tiles.
Logical custom fold/scan loops retain their reducer descriptors and carried
state; an associative promise alone never removes scan's sequential ordering.

### CPU grids and execution budgets

`for i, j in T.grid(M, N, workers=0, schedule="static", chunk=1)` launches an unordered
multidimensional domain. Each program's body runs once. Adjacent programs may
execute in any order or overlap. Kernel authors are responsible for independent
accesses between programs. Use `T.serial` for ordered iterations.

A grid starts the smallest of its program count, execution budget, executor
capacity, and the optional positive `workers` limit. The limit is an integer
available from invocation metadata. Zero leaves it automatic. An empty grid
launches no workers. With one effective worker the grid uses ordinary serial
loops in lexicographic order, or executes its only program directly. A serial
phase in an already running team uses lane zero and keeps its dependency edges.
A statically unit grid axis binds its coordinate to zero. The CPU backend
decodes program indices using only the remaining axes.
`"static"` uses contiguous, balanced assignment and is the default.
`"dynamic"` claims positive `chunk`-sized program batches using an atomic
cursor. Worker count is independent of scheduling policy and cost estimates.
Static row grouping is skipped if it would reduce worker coverage.
Temporary allocations and materializations belong to each worker and are
reused across the worker's programs. Grid launches must be outside another
grid, an explicit worker team, and a hardware region. Use a multidimensional
grid or an ordinary loop for the corresponding nested computation.
Rebinding a scalar worker limit can change the active worker count. In that
case a reusable workspace plan reserves enough replicas for the call budget.

A shared team for consecutive grids is sized for the largest phase. Grid
metadata must be available at region entry. Read/write effects and overlapping
storage determine phase barriers. Unknown effects end the shared-team region.
An assertion inside a Grid must succeed before a subsequent Grid can begin.
Executors that offer logical tasks without resident teams submit each grid
synchronously. Root alias checks can select a disjoint memory body for
multi-store grids, including tiled native epilogues that reuse broadcast
values. The launch and worker count are the same for each body.

A source kernel with an ordered sequence of grids and workspace bindings can
run inside a prepared graph's resident team. Conditional stages can also
share that team when every lane makes the same choice from metadata or a
scalar input proved disjoint from the kernel's writes. Replay bounds worker
capacity without evaluating the launch geometry of an unselected stage.
It shares the same program bodies,
worker workspace bindings and static or dynamic schedules as eager execution.
The enclosing team supplies the lane IDs. All physical lanes reach required joins,
including lanes that have no programs in a narrower grid. Each dynamic grid has
its own cursor reset before the invocation.
A prefix of whole-tensor `assert T.view_disjoint(...)` checks remains eligible
for resident execution. The leader validates the current arguments once at
that operator's position in replay, before its programs start.
The phase advertises its maximum worker requirement from shape and constant
limits. An ordinary scalar worker limit is applied at execution so rebinds can
use any worker count within the advertised budget.

```python
with vecops.cpu_thread_limit(8):  # direct CPU/NumPy calls; does not change Torch
  kernel(a, out)
```

Use process affinity or explicit budgets for multiple independent processes,
with multiprocessing spawn/forkserver. `T.grid` schedules programs on CPU
threads; it does not spawn processes or coordinate their CPU ownership.

### Matrix products and packing

Generated Python DSL kernels disable implicit floating-point contraction at
native compilation: distinct `mul` and `add` operations retain their separate
rounding, including when fused into packing or a Matmul input producer.
Use the fused multiply-add family for explicitly fused rounding. This target-only policy is
part of artifact identity; it does not mutate the user's `Compiler`, global
`CXXFLAGS`, or the compilation policy of `T.template(source=...)` C++ kernels.

`T.dot(A, B, *, acc=None, acc_dtype=None, implementation="auto")`
returns the rank-two tile product. A is `[M,K]` and B is `[K,N]`.
Inputs may be views, elementwise tile DAGs or explicitly packed values.
Use `T.store` to write the result, with or without an epilogue. Each explicit
store has its own observable effect and storage conversion.
Raw AMX and SME inputs may require instruction-format staging. Native
floating products follow the selected instruction's fused accumulation and
rounding semantics; bitwise equality with the vector widening path is not
promised. Use an explicit implementation when that distinction matters.

```python
a = T.cast(T.library.layernorm(T.load(A)) * scale + bias, "bfloat16")
b = T.load(B, dtype="bfloat16")
value = T.matmul(a, b, acc=T.load(D), BK=256)
T.store(C, T.max(value * 0.5, 0))
```

`T.matmul` adds cache traversal and automatic packing, with optional
positive `BM`, `BN`, `BK` and `packing="auto"/"none"/"A"/"B"/"AB"`.
Unspecified blocks use target-side L1/L2 budgets and the discovered last-level
cache, never the Python build host's cache. Known small working sets and GEMV
may bypass the cache traversal. Raw FP32 GEMV can reduce contiguous K and
write each completed scalar directly. With short K and a narrow output axis,
the compiler can instead unroll K and keep the long output axis in vector
lanes. These choices apply in either operand orientation. Block sizes are
aligned to the instruction family. The compiler can transpose the entire product and epilogue for
column-contiguous output. Packing preferences refer to the logical operands
and follow the operands when their physical roles change. Existing packed
operands retain their physical layouts.

`T.widening_dot(a, b, dtype="float32", acc=None)` groups rank-one computation values
with equal logical lengths. Statically incompatible lengths are rejected;
otherwise an unresolved equality is checked before evaluating the result.
Widening accepts two equal-width numeric inputs and a wider output in the
same arithmetic category. The result length is the ceiling of the input
length divided by the output/input element width ratio. Missing elements
of the last group contribute zero, including after a fused input transform.
Integer products and accumulation wrap at the output width and respect
each input's signedness. An accumulator is an output-typed scalar or a
rank-one value whose length matches the output. Floating grouping follows
the selected native operation's rounding semantics. Equal-type inputs and
output specialize to elementwise multiplication or FMA with an accumulator. The CPU
compiler emits the public typed `vec::widening_dot` primitive, allowing the
C++ ISA backend to select BF16 dot/VNNI instructions or its portable fallback.
`preserve_subnormals=True` on BF16 × BF16 → FP32 selects gradual input
handling for that dot, subject to the process floating-point mode.
For a complete output vector with a constant input length divisible by the
group size, input evaluation retains the full-vector proof and omits redundant
load masks and zero blends. The same proof applies to an incomplete final
source group when the exact output domain and a guaranteed SIMD lane-count
multiple establish that this group can only occur in the masked remainder.
Partial groups still sanitize the final transformed producer value before
the dot instruction; scalar projections retain their own bounds.

K-contiguous BF16 and byte inner-product leaves use `T.widening_dot` followed
by the ordinary DSL reduction. Automatic x86 AMX owners with unresolved
spatial sizes retain their original cast/multiply/reduce vector fallback:
expanding a different fallback changed GCC optimization of the entire owner
and regressed measured native tail paths. Static small GEMV, explicit vector
implementations and ordinary ARM inputs retain grouped widening. Dynamic
SME owners whose byte operands include wider tile producers use the compact
cast/multiply/reduce fallback too: expanding the converted groups caused
severe LLVM inlining time growth. This does not change explicit
`T.widening_dot` or pure BF16/byte GEMV. Row/column GEMV otherwise use vector FMA or
conversion/reduction leaves; matrix leaves use public
AMX or SME instructions when their dtype/target contract permits, otherwise
vector FMA. Accumulation defaults to int32 for 8-bit integer inputs, int64 for
16-bit integer inputs, float64
if either input is float64, otherwise float32. Native accumulator loads can
initialize hardware accumulators directly. K-block continuation uses native
accumulator storage; the original acc/bias is applied only on the first block
and the user epilogue only on the last. Intermediate output conversions are
not inserted between blocks.

`T.pack(source, side="A", format="auto", dtype=None)` creates a padded
physical buffer and returns a packed logical tile. `T.pack_into(source,
destination, ...)` writes the same representation to caller-owned storage.
Formats
are `dense`, `amx`, `sme`, or target-selected `auto`. The compiler selects the
concrete storage ABI independently of the matrix computation implementation.
`T.packed_size(logical_shape, dtype=..., side=..., format=...)` returns the
physical element count in that same ABI, including padding. Use it to size
an allocation before writing one or more packed blocks.
`T.packed_view(buffer, logical_shape, side=..., format=..., streaming_bytes=...)`
borrows external packed storage. Pass the producer's streaming vector length
in bytes for SME storage retained outside the current compilation context.
Omitting the streaming length or passing `None` uses the compilation target.
Producers and readers check that physical storage is dense and large enough.
For an unused tile state initialized from private packed storage, lowering
can omit decoding the bytes while retaining the original storage check.
Direct panel reuse requires a
proof that intervening writes preserve the captured bytes, including writes
by other team members. Logical decoding can use the preserved read version.
An aligned native slice can reuse the original panel stride. Runtime origins
can use this path when the compiler proves spatial panel and reduction group
alignment at the consuming instruction. The reduction length must cover
complete native K groups.
`T.pack` creates zero physical padding, matching public C++ MatmulPack output.
Native DSL matrix recipes ignore external slots beyond logical K by masking
or privately repairing the final instruction group; wrapping storage itself
does not repair padding. This is a stronger input guarantee than a C++ leaf
that requires packer-generated zero padding. Shape/capacity/alias validation precedes hardware-state
entry. A/B formats
are distinct: AMX A is row/K-blocked, B is dword-group/VNNI interleaved; SME
uses spatial panels and K groups parameterized by SVL. Dense B stores `[N,K]`.
With full AMX row tiles and a disjoint unit-stride A reduction axis, complete
K blocks load directly from A. A short final block uses a zero-padded tile.
Packing/layout algorithms are source-parsed `T.func` recipes. Dense B stores
`[N,K]` and uses ordinary transpose/vector memory planning. Interleaved formats
zero their physical padding before writing logical elements; padded positions
never evaluate an input DAG. Capacity and layout checks precede every access.
The physical packing ABI decoder remains a compiler primitive, not a hidden
packing loop. External packed buffers remain tied to their target ISA and
process SVL; changing a logical shape is not a format conversion.
Fresh packed operands created after online packing retain their native physical
panel binding. Borrowing raw storage is permitted only when no potentially
aliasing write follows its lexical capture; cross-region and historical
ordinary loads retain their logical value path.

`T.library.pack_b_compensated(source, destination, correction,
zero_point=..., format="amx"/"sme")` packs an already converted `[K,N]`
int8/uint8 value and writes an `[N]` int32 sidecar. The correction is
`-zero_point * sum(source, axis=0)` modulo 2**32. It preserves the exact
public packed ABI and zero padding, leaves excess destination capacity
untouched, and requires disjoint packed/sidecar outputs. Disjoint source
storage streams through 256-by-one-panel byte scratch; overlapping sources
are captured before either output is written. Consumers broadcast the
N-element sidecar as required; no full K-by-N int32 buffer is needed.


`T.dot` and `T.matmul` expand into ordinary DSL loops, mutable
accumulator state, conversions and stores before vector optimization.
Default `T.func` helpers inline before fusion analysis, including nested library
calls; `inline=False` retains a call region whose body is optimized separately
from its caller's adjacent statements.
CPU recipe staging can specialize captured helper call boundaries within one
expansion, preserving the original shared helper and its capture identity.
After native AMX owners are exposed, online B-packing uses private helper
calls to bound compute-frame scratch lifetimes; independent packing kernels
retain their inline register transforms. Hardware regions stay in their
original caller, and private calls cannot cross an active hardware region.
For a plain disjoint AMX B source whose captured contents still match the
current view, packing projects each physical panel before applying the input
conversion. Historical or computed tile values retain their logical producer.
When coordinate and captured-read analysis establishes that an epilogue
reads the current destination, native and buffered writeback can load the
matching lanes immediately before writing them. A shifted or historical
read retains its original capture semantics.
Rank-two layernorm/softmax compute row statistics once; their final affine/exp
tail can remain in the operand DAG. Fusion estimates the complete DAG's cost,
not membership in an expensive-op list.
`pass_options={"cpu_matmul_fusion": "auto"/"always"/"never"}` overrides this
heuristic. Expensive producers materialize before cache traversal; conditional
caches are allocated and read only on their selected branch.

The library recipe owns BM/BN/BK cache loops, optional dense packing, one
initial accumulator seed per panel and one final epilogue. Explicit blocks
and optional dense-cache packing choices remain authoritative; required native
grouping/padding is independent of that choice. Automatic blocks query actual
L1/L2 capacity and may bypass packing/blocking when A, B and C fit conservative
private-L2 shares. Empty M/N is checked before cache queries and traversal.
L3 and LLC queries do not invent absent cache levels. Dot alone does not add
cache blocking; matrix-instruction leaves do perform their required physical
grouping and zero-padding. Column-contiguous library outputs may
transpose the complete fused DAG by swapping A/B.
For eligible raw FP32 SME products, the cache traversal can keep one full-K
packed panel resident and bound the opposite panel using the execution host's
L2 budget. This applies to a narrow M or narrow N and respects explicit
blocking and packing requests.

`cpu_gemv_k_unroll` accepts 1, 2 or 4 (default 2) and controls source K-loop
unrolling. `cpu_matmul_pipeline` accepts auto/off/prefetch/staged; vector source
recipes use the generic `T.pipelined` planner. Matrix-instruction recipes use
their fixed register reuse and K-loop unroll schedules. A staged request that cannot
legally double-buffer a recurrence uses its diagnosed prefetch fallback.
There is no private matrix pipeline printer.

Matrix instruction recipes live in `_library/amx_matmul.py` and
`_library/sme_matmul.py`. AMX covers BF16/F16-to-F32 and all four I8-to-I32
signedness pairs. SME additionally covers F32/F64 and I16-to-I64/I32.
I16-to-I64 supports all sign pairs and requires SME_I16I64; I16-to-I32
requires matching signedness and SME2, and AMX F16 requires
AMX_FP16. The compilation snapshot attests the selected toolchain's ISA
features. Automatic selection considers dtype, logical tile extents and
physical operand layout before expanding a single recipe. An explicit
`implementation="amx"` or `"sme"` request requires the matching target and
subfeatures. `"vector"` selects a portable vector recipe. Clipped tiles use
the recipe selected for their enclosing lexical domain. Shape-specialized
`T.jit` factories can use ABI metadata to select separately compiled artifacts
before execution. The artifact and capability attestation share build identity.
For an unconfigured vector matmul (`packing="auto"`, no BM/BN/BK), positive
constant dimensions with at most 256 output elements, K at most 256 and at
most 32 KiB of logical inputs go directly to the vector leaf. This avoids
expanding a cache traversal and issuing cache-size queries for that small
working set. Explicit blocks and packing choices retain their cache recipe;
explicit native requests retain native fringe support.

The compiler memoizes metadata membership queries within each shared DAG
traversal, including the definition-cycle context. Queries do not share facts
across changing definitions or loop scopes. Automatic recipe-level affine
simplification retains its constant-shape admission: extending it to Dynamic
native recipes reduced clipped expressions but regressed measured ARM raw-dot
paths. Runtime extents and residual checks therefore retain the existing
policy. Captured reads and checked reshape ownership keep their identity.

Prologue expressions are evaluated over logical inputs before physical padding;
accumulator/broadcast initialization precedes hardware compute, and output
conversion/epilogues follow it. Aligned tiles reuse operands in 2x2 register
families. AMX B packing uses the historical 16x16 dword register-transpose
schedule, preserving grouped-K payload bits. Legal AMX raw A and complete-K external packed B can be read directly;
same-type row-contiguous output can be written directly. Raw first-sink F32/F64
SME sources also retain signed-stride direct reads, including with an accumulator
and epilogue. Historical reads, aliasing, capacity and layout checks precede
the lexical instruction owner. Whole-catalog performance parity remains a
separate measured property, rather than an instruction-selection guarantee.

The old matrix/cache/packing C++ loop generators, specialized schedule IR,
SME automatic-packing policy objects and their experiment switches are gone.
`cpu_sme_packed_ab_cache_bypass`, `cpu_sme_narrow_singleton_slices`,
`cpu_sve_runtime_quant` and `cpu_gemv_columns` no longer select an algorithm.
Use the general source catalog and cache-block benchmarks for current
comparisons. Public C++ operators remain supported and provide unchanged
reference implementations; no generated DSL kernel calls `vecops::ops::Matmul`.

Alias snapshots preserve historical load identity, including writes crossing
helper boundaries, and retain a proven contiguous axis without retaining
padding/overlap. Shared, nested, masked and non-pointwise dot consumers receive
ordinary private intermediate values. Scalar tails and physical packing
conversions use the public saturating scalar conversion contract; same-dtype
copies preserve storage bits instead of routing FP16/BF16 through FP32.

`T.Vector(dtype, N=...)` or `T.Vector(dtype, pow=...)` describes a tagged virtual
vector. It is not limited by the C++ Vec maximum power. `T.load(A,
vector=descriptor)` clips its logical extent to the region; `T.lanes(descriptor)`
reports the target-relative extent. Large extents strip-mine into native
legalized ScalableTag groups. Negative powers must yield an integral, positive lane count.
Conversions retain the logical lane extent and its original scalable dtype
basis, rather than recomputing the extent from the destination dtype.

Loads and stores independently choose computation/storage dtype and fuse to
`vec::load_convert`/`vec::store_convert`; fp16, bf16, fp32 and fp64 storage are
supported. Use fp32/fp64 loads when wider accumulation is needed. `T.load(view,
mask=predicate, other=0)` never reads masked-off lanes; `T.store(view, value,
mask=predicate)` preserves masked-off output locations. Tail masks always
filter memory accesses. Transpose/noncontiguous views do not force full buffers.
Intermediate conversion rounding is preserved, even when the final dtype
matches the input dtype.

Arithmetic, comparison, predicate logic, `T.where`, fused multiply-add, vector math and
`T.reduce_add`, `T.reduce_min`, `T.reduce_max` reductions (all-region or one
constant axis) pass through explicit Vector IR before lowering to public vec
operations. Exponential, logarithm, reciprocal and reciprocal-square-root math
accept `accuracy='strict'|'fast'|'estimate'`. Use
`T.exp(x, assume=T.fp.nonpositive_or_nan)` or
`T.exp2(T.assume(x, T.fp.nonpositive_or_nan))` for nonpositive inputs that may
contain NaNs. Both forms lower to the native operation with the same
`opt::assume`. Use `T.fp.interval(lo, hi, lower_open=True)` for an explicitly
open endpoint, `T.fp.or_nan(interval)` to allow NaNs, and `T.fp.finite` or
`T.fp.no_nan` for the corresponding independent facts. Bounds are binary
values and `T.fp.dyadic(significand, exponent)` specifies them explicitly.

A plain `assert` checks a scalar runtime predicate and contributes facts to the
dominated scope. For example, after `assert x <= 0 or T.isnan(x)`, a math call
on the same scalar value can inherit the nonpositive-or-NaN contract. A
mutation kills facts that depend on the old value. `T.assume(x, fact, ...)`
attaches a contract to the value and works for tensors and explicit vectors.
Use it when the contract is supplied by the caller or already follows from the
algorithm. A native operation that consumes the fact may validate it in debug
builds. `T.static_assert` checks a boolean during specialization. Use it for
dtype, rank, static options and other compile-time invariants. Scalar `and`,
`or`, conditional expressions and chained comparisons short-circuit. The
compiler can derive common bounds across recognized disjunctions. Arbitrary
predicates still execute, even when they yield no facts for optimization. For
lane-wise predicates use `&` and `|`, or reduce to a scalar before asserting.

Pointwise operations that support a population take `mask=` or `first=`.
Specify inactive outputs with `other=` or `zero=True`. The compiler combines
the population with the logical tail before invoking vec. Use `overflow="saturate"`
on integer `T.add` and `T.sub` for saturating arithmetic. Both explicit
vectors and tile expressions use the same options. Reductions associate by
native vector chunks and horizontal reductions. Results can differ across targets.
Use `T.as_predicate(value)` to explicitly interpret numeric values as masks.
Both zero signs are false, and NaN and every nonzero value are true. The
population parameters of pointwise and memory operations require predicates.
`T.min(a, b)` and `T.max(a, b)` are strictly elementwise; unary forms and the old
`T.sum` spelling are not supported. Reductions and `T.serial` accept a positive,
compile-time `unroll=` keyword (default 2, 1 disables expansion). Reductions
accept `keepdim=True` to retain the specified axis as a singleton, or all axes
as singletons when `axis=None`. Negative axes count from the end. Broadcasting
aligns trailing axes, so one statistic per row in `[M,N]` uses `[M,1]`.
`T.shape_product(shape)` checks nonnegative signed integer extents and their
product in int64 arithmetic. An empty shape returns one.
`T.library.layernorm` and `T.library.softmax` forward `unroll=` to their reductions.
The strict softmax inverse uses typed `1 / sum` with ordinary IEEE division.
Fast and Estimate inverses use their corresponding native reciprocal tiers.
`T.rcp(accuracy="strict")` has its own accuracy and subnormal policy. The vec
backend owns the approximation and underflow behavior of `T.exp`.
Scalar exponential, logarithm and reciprocal primitives use the same native
vec math dispatcher and requested accuracy as vector values. Scalar row
statistics broadcast into one native word and extract lane zero; no libm
fallback silently discards their accuracy option.

Unrolling copies each operation across iterations, not the complete body per
iteration. Seven adjacent vector chunks group as 4+2+1, with powers P+2/P+1/P.
Target `VEC_MAX_POW` and lane-preserving dtype rebind requirements limit merging;
the C++ preprocessing alternatives keep generated sources portable to SVE.
Oversized virtual vectors remain streamable, not forced into one native value.
Nonadjacent reduction-axis copies retain distinct lane domains. Loop-carried
scalar dependencies and break/continue retain ordered loops; alias-dependent
serial iterations have a runtime ordered fallback. Tails are always guarded.
Ordinary SVE/SME traversals split only their masked remainder into native-word
register fragments, accounting for wider load/store dtypes. AVX traversals retain
grouped masked remainders unless a constant remainder contains a complete physical
word, whose full predicate can then fold away. Large AVX-512 private-helper owners
(more than 64 control/storage IR nodes) and owners with hardware regions also split dynamic
tails to reduce register pressure across fallback paths. Large register-layout
owners with narrow floating arithmetic also split; their arithmetic widens inside
a physical word. Small maps and copy/conversion-only packers retain grouped
dynamic tails, avoiding duplicated fragment setup.
The internal `cpu_native_word_tails` option can
explicitly enable or disable fragment planning for target experiments. The default
uses the code generation target, independently of cost-model overrides. Full-loop grouping
and the requested unroll remain unchanged. Reduction banks are reconstructed
before their original horizontal reduction, preserving their lane/order
contract; explicit SIMD and loop-carried vector extents retain their existing
lowering. Empty physical words then avoid grouped zero-mask operations.
This internal policy does not relax masks or conversion rounding.

Adjacent compatible, independent reductions with the same unroll count can
share a traversal (currently up to two reductions). An independent elementwise
side output can fuse into a reduction. A consumer needing the completed global
reduction remains a later phase. Adjacent elementwise stores can share a vector
traversal with runtime alias guards and a sequential fallback.

`T.library.layernorm(x, axis=-1, scale=None, bias=None, compute_dtype=None, eps=1e-5,
variance="centered", unroll=2, fused_moments=False, affine="separate")` normalizes one axis and
then applies scale and bias in the compute dtype. Rank-one affine parameters
align to the normalized axis. Scalars and higher-rank affine parameters use
NumPy-style broadcasting. The default compute dtype is float32, except that
float64 inputs retain float64. Use `affine="fused"` with both scale and bias
to perform one rounding of the affine expression. `T.library.softmax` uses
maximum-subtracted exponentials in `compute_dtype=` and applies the same
inverse rule across ranks and axes. The default
`strategy="stable"` reduces against the row maximum. Select `strategy="online"`
to cache per-block exponentials and rebase them against the final maximum.
Online normalization falls back to the stable algorithm for exceptional rows.
`fused_moments=True` selects `T.reduce_sum_squares` for the moments variant.
That reduction uses a fused multiply-add for each float32 or float64 lane,
including when it shares a traversal with the sum. It supports the same axis,
mask, keepdim and unroll controls as `T.reduce_add`.

`with T.exp_options(preserve_subnormals=True)` sets the default for `exp`,
`exp2` and `exp10` inside the lexical region, including expanded helpers.
An operation's explicit `preserve_subnormals=` overrides the scope. Nested
scopes restore the enclosing choice. The resolved option is recorded on
each operation and requires the strict tier when true. The scope leaves
hardware floating-point state unchanged.

Floating `DType` objects expose `epsilon`, `min_finite`, `max_finite` and `inf`.
Use `T.canonical_nan(dtype)` for a typed quiet NaN with the canonical storage
bits. Integer limits are available as `integer_min` and `integer_max`.

`T.as_value(view)` captures the value read at that point. An existing
computation value passes through unchanged. `T.pack(source, ...)` builds an
owned packed operand. `T.pack_into(source, destination, ...)` writes an
explicit backing buffer, and `T.packed_view(destination, logical_shape, ...)`
describes those bytes to later consumers. `T.packed_panel_width(dtype,
format=...)` returns the spatial width of the resolved storage format.

A sole row-separable `T.store` consumer of last-axis rank-two normalization can fuse its
row statistics and elementwise tail into one row loop, keeping mean/rstd
in scalar locals. Dominating integer facts can prove matching active extents
and a non-overlapping layout for clipped output tiles. Immutable pure scalar
declarations stay at their original sites while the row loop streams the tile.
This compiler transformation requires full-region read/write non-alias
proofs and a non-overlapping full output layout. Overlapping/in-place
calls retain the complete original schedule and its conditional snapshots;
only checking aliases within the current row is not sufficient for shifted
matrix views. The `row_map_streaming=False` pass option disables
this fast path independently. Affine/post-ops can
be expressed directly before `T.store`. `T.library.layernorm(x, variance='moments')`
explicitly selects the existing C++ operator's sum/sum-of-squares algorithm,
allowing a fused reduction pass; it can suffer cancellation for large means and
small variance. The default `variance='centered'` retains the more stable extra
pass. Cheap expressions and nonescaping
full-buffer scratch are forwarded; expensive expressions reused after a
reduction may be cached based on native size. Inputs are not implicitly noalias:
overlapping remaps and tile values retained across writes use conditional
snapshots, while ordinary disjoint calls do not allocate snapshots. Writable
region strides must pass a conservative non-overlap proof; repeated scatter
locations are rejected, unlike source kernels which may define their own policy.
The two-axis proof uses one compare/swap rather than a general-purpose sort;
negative strides, empty/singleton axes and span-overflow diagnostics retain
the same sorted-axis semantics.

The algorithms above are ordinary `T.func` row programs: rank one calls the
program directly, and rank two uses `T.map_rows(program, x, **options)`.
`map_rows` accepts a source-parsed, pure straight-line helper returning one
same-width numeric or predicate tile. Scalar options are specialized or
captured before the region. The generic compiler may stream a sole consumer
or save only row-varying scalar intermediates; it does not dispatch on helper
names or reconstruct LayerNorm/Softmax formulae. Stateful callbacks,
allocation and runtime control inside a row callback are currently rejected.

CPU lowering captures each ABI tensor parameter's dimensions and strides into
invocation-local const scalars at kernel entry. Data pointers are materialized
only when an existing private-call capture plan needs them by value; ordinary
inline accesses continue to use the tensor descriptor's `.data()`. Those
descriptors are invariant, but the pointed-to tensor contents are not:
serial iterations, aliases and atomics still observe the original memory
effects. This does not hoist dynamic loop state, view offsets, or addresses
of scratch buffers that can resize. The independent diagnostic pass option
`cpu_parameter_metadata_snapshot=False` retains direct descriptor access.
Dynamic axes use compile-time indexed size/stride access and convert the existing
`meta::Value` to an integer. This preserves its validated range/alignment contract
for the native compiler after IR constant propagation removes redundant guards.
Const axes keep their original access, which already folds at C++ compilation.
Only existing validated contracts are propagated; input validation is unchanged.

Independent elementwise stores can version their vector traversal once on the
current store's alias guards. On the disjoint fast branch, only conditional
snapshots freshly created for that exact store are released; a load captured
before an earlier write still reads its historical snapshot. The cold branch
retains the original traversal and every snapshot. Branch-local materialization
and vector caches cannot escape into subsequent stores. Reduction, state,
register-transform and opaque-effect boundaries retain their existing lowering.
`store_snapshot_regions=False` disables this internal versioning policy for
diagnostics without changing capture or alias semantics.

On x86, repeated serial protection of the same retained read can reuse its
existing private snapshot owner when dtype, shape, strides and offset match.
An already captured value is kept; a previously uncaptured value is copied
only when the next original alias guard requires it. Alias checks keep their
original control flow and exception behavior. Parallel workers retain separate
owners. Other CPU backends retain their existing snapshot construction policy.

The CPU memory stage's `cpu-plan-entry-geometry` analysis identifies geometry
derived solely from immutable tensor arguments. On x86, serial loops may reuse
such overlap predicates within one invocation. The first check remains at its
original execution site: empty loops and untaken branches perform no new span
evaluation, including checks that can throw. Snapshot contents are refreshed
normally; only the predicate is reused. Mutable coordinates, scratch storage,
parallel workers, hardware owners and conditional geometry substitutions stay
outside this policy. At most sixteen predicates receive invocation-local state.

Allocation liveness is collected once in the CPU storage plan over the final
executable value DAG, including view metadata and historical read provenance.
Unused declarations alone do not keep a scratch allocation alive. Source emission consumes
this verified set instead of rewalking the entire kernel at every allocation.

The CPU memory stage's `cpu-plan-value-projections` analysis recognizes reshape
suffixes that preserve immutable entry-derived dimensions, including dimensions
whose spelling changes through scalar captures. On x86, a vector wholly inside
such a suffix keeps its original producer and historical snapshots, and maps
only the changed prefix coordinates. Empty or inactive traversals perform no
new prefix division; inactive lanes remain zero. Changed suffixes, opaque or
mutable shape metadata and explicit physical vectors retain ordinary lowering.
The verifier recomputes positive projection certificates against the final IR.

Ordinary SVE can give a closed, complete F32 pointwise output region a private
native lane permutation when all vector inputs and its output use compatible
F16/BF16 memory conversions. The compiler applies the same permutation to
both loads and stores; logical tensor order, individual-element rounding and
strict arithmetic remain unchanged. Uniform row statistics stay in their
original loop scope. Reduction banks, masked/tail accesses, indexed or
register-transform operations, historical/materialized values and explicit
SME hardware scopes retain their ordered paths. This is a CPU memory-planning
optimization, not permission to change public ordered conversion semantics.
The proof accepts only VectorRegion plans; hardware matmul plans in the shared
debug inventory stay outside it, including when that inventory is re-prepared.
`T.compile(..., pass_options={"cpu_pointwise_register_layout": True})` enables
the broad experimental policy. Actual same-node testing
found FP16 affine improvements but regressions for simpler FP16 and BF16
regions, so the legality proof alone does not authorize default selection.
`cpu_pointwise_register_layout_policy="auto"` is the narrow default
profitability policy. It uses centrally profiled ordered/packed conversion
costs and a conservative compute/register-pressure budget, and currently only
considers FP16 regions with at least three independent full-width paired loads.
Shared producers and scalar broadcasts do not count as independent pairs;
BF16, mixed storage and one/two-load regions retain their ordered paths.
`cpu_pointwise_register_layout_policy="off"` restores ordered lowering. An
explicit boolean `cpu_pointwise_register_layout` takes priority over the policy:
`False` disables it, while `True` forces the broad legal experiment. Costs are
heuristic relative cycles with provenance, not measured instruction latencies.
Selection follows the real code-generation ISA, not a
cost-profile override; see the [register-layout design](internal/arm-pointwise-register-layout.md).

Casting a captured load preserves that exact read's identity, including
through helper returns, branches and loop-carried values. A later cast must
not reread storage changed by an intervening aliased write; a distinct
`T.load` after that write still observes the new contents. Ordered intermediate
rounding is retained. The CPU emitter may fuse a single current-region
consumer into `load_convert` while retaining its snapshot selection; shared
or materialized reads instead reuse their already computed value. This is a
local fusion rule, not a promise of register residency across separate loops.

LayerNorm explicitly shares one reciprocal of the normalized-axis length
between its statistics. Last-axis rank-two normalization computes it before
its row loop. Other rank and axis combinations share the same reduction DAG.
Strict arithmetic preserves the reduction and division contracts. Direct
`T.library.softmax` uses a row-specialized schedule for rank-two last-axis reductions.
`benchmarks/dsl_norm_library.py` measures the
actual rank-two library call against both a row-wise DSL wrapper and C++, with
separate `library_over_cpp` and `library_over_row` ratios; the row catalog
alone is not evidence for the direct library path's performance.

Multiple consumers, layout/index transforms, dot/packing consumers, and
effects between a tile capture and its store keep materialized statistics
as a fusion boundary. In particular, the row-store optimization does not
replace normalization-to-dot/packing schedules or recompute their reductions
inside a matrix microkernel. Statistics construction and the streaming
schedule share the same reduction/accuracy IR, not an opaque native operator.

The initial backend uses standard-library AST/IR and the existing compiler SDK,
with no MLIR/TVM dependency. Generated sources are content-addressed below
`cache_dir.parent / 'dsl-sources'`. `compiled.generated_source`,
`compiled.kernel_ir`, and `compiled.source` expose diagnostics/artifacts.
`cache-only` requires those pre-generated sources alongside the binary cache
and never creates missing directories or discovers build tools.

The architecture and explicitly deferred features are described in
[new-dsl-design.md](internal/new-dsl-design.md). Reproducible single-thread norm
comparisons are in `benchmarks/dsl_norm.py`. Use `--serial-unroll`,
`--reduction-unroll`, and `--math-chunk-pow` to vary one setting at a time.
The row and direct rank-two catalogs in `benchmarks/dsl_norm_catalog.py`
and `benchmarks/dsl_norm_library.py` also support dtype and shape selection.

### Compiler passes

`T.passes` exposes a named pass registry and `PassManager`. Kernel, vector and
CPU memory-planning stages have separate pipelines, ordered by `before`/`after`.
The reusable `kernel-cleanup` and `kernel-loop` stages accept extension passes
with the same ordering rules. One registry snapshot is shared by all stages of
a CPU compilation, including the nested cleanup/loop groups.
These constraints order the default registry snapshot. Explicit pipelines are
ordered programs: they preserve the supplied order, permit repeated names and
do not implicitly restore omitted passes. `PassInvocation(name, options=...,
label=..., stage=...)` gives a call independent options and a diagnostic label;
`PassGroup(name, pipeline, stage=None, max_iterations=1)` nests a sequence and
can repeat it to a bounded fixed point. Every callback must report
`PassResult(..., changed=False)` for a round to converge; legacy callbacks are
conservatively treated as changed. Registry implementations remain uniquely
named and every nested callback is snapshotted before compilation begins.
Analyses declared preserved remain cached across callbacks and nested groups
within the same stage. Entering or leaving a different stage clears the cache;
per-invocation option overrides also isolate their analyses.
The built-in declaration index additionally validates the identities and
order of statements and owned list elements on reuse, including nested
expression metadata. Custom passes must still report changes and preserve
only analyses whose assumptions remain valid. Numeric proof caches are
local to one analysis region and never certify a different access or path.

Only the automatic pipeline with the original built-in pass registry can
reuse a converged cleanup sequence within a compilation. The debug pass
record marks such entries with `reused_fixed_point=True`. Explicit pipelines
and replaced callbacks preserve their ordinary invocation behavior. This
analysis state is discarded after the run and has no disk representation.

The default CPU pipeline runs reusable cleanup after normalization, source
recipe expansion, loop optimization, serial unrolling and software-pipeline
materialization. Cleanup combines typed scalar/branch simplification, logical
view folding, memory normalization, CSE, private dead-store elimination and conservative DCE. It preserves
observable checks, historical load identities, explicit rounding and floating
reduction order. `cleanup_iterations` controls the maximum rounds (default 4,
range 1..16). Pure integer metadata can be hoisted from loops; a bounded
single-branch loop can be unswitched when its condition and bounds are safe to
speculate. `loop_unswitch_budget` bounds that transformation's owned-node count
(default 32; zero disables it).
Signed arithmetic moves onto previously empty paths only when its full typed
interval proves that it cannot overflow.
Index generators retain their coordinate maps through slicing, transpose and
reshape; row epilogues explicitly map their axes and origins. They cannot be
retagged like coordinate-independent elementwise arithmetic.
Reshapes that only insert or remove unit axes normalize to squeeze/expand-dims
projections. This preserves the original read identity, including historical
captures and noncontiguous inputs, while allowing ordinary vector memory access.
Private dead-store elimination requires an exact adjacent overwrite, harmless
initial evaluation/address metadata and no observation of the old private
contents. Public stores, masks, captures, fences and unknown effects retain
their ordering. `forward-private-stores` additionally removes an adjacent,
single-consumer private store/load round trip when its complete dense tile,
element type and pointwise evaluation are identical. The replacement retains
the original input read objects and therefore their normal output-alias
protection. Conversion, masks, earlier historical captures, metadata uses,
other consumers and intervening control/effects prevent forwarding.
`private_store_forwarding=False` disables this cleanup.
CSE treats mutable scalar versions and induction variables as
identity-sensitive dependencies, in addition to historical loads/tile state.

Representation verifiers run at kernel, vector and prepared-CPU boundaries.
Generic kernel/vector verifiers live with the IR vocabulary; CPU storage and
capture-plan verification lives in the CPU backend. The IR layer does not import
backend capabilities or execute lowering passes.
Terminal checks reject executable opaque dot/packing operations. Lazy
`BindTile` descriptors retain historical load identities and can describe an
original product after its oriented consumer has been lowered; they do not
evaluate that product. Their structural/type invariants are still checked.
`verify_ir=False` disables these diagnostic checks, not frontend semantics or
hardware preflight. Unknown operations conservatively may trap and cannot be
speculated. An operation contract must explicitly declare `may_trap=False`
and `speculatable=True` before motion can rely on that promise; effects='none'
alone is insufficient. Pass reports record each invocation, nested group round
and reported change separately, including repeated callbacks.

Shared integer facts combine validated extent bounds/alignment with typed DAG
intervals and congruences. Arithmetic facts are discarded when the complete
interval can overflow its result dtype. Proven predicates or remainders are
folded only when their evaluation is independently safe to discard; an actual
load or shape check cannot disappear merely because its numerical result is
known. Positive constant integer division/remainder has a separately checked
nontrapping contract. No floating reassociation is introduced.
Operation definitions can supply a pure `fold_guard` over typed literal IR
operands. The constructor invokes the host folding callback only when that
guard approves, and frozen catalogs include the guard in their identity.
Constant signed-int64 `ceildiv` uses this contract to expose exact grouped-dot
extents without an overflowing numerator-plus-divisor calculation. Unsigned,
narrow, floating-point, zero-divisor and signed-overflow cases retain their
original operation; no integer promotion or trapping behavior is inferred
from host Python arithmetic.
In a host factory, `T.ceildiv(a, b)` accepts Python integer-like values or
symbolic dimensions. Plain Python integers use arbitrary precision. A
symbolic result can be used as a tensor size or stride; its ABI evaluation
uses checked signed int64 arithmetic and rejects invalid divisions.
Sequential scalar assignments, successful assertions, branch edges and
proven native-loop induction ranges refine these facts in their lexical scope.
Branches retain both integer intervals and compatible residue classes.
Loop-carried writes, mutable bounds, unknown effects and control transfers
invalidate affected facts. Loop and branch facts remain scoped to their region. Rewrites retain historical read and
state identities. Single-definition lexical `int64`/boolean locals can also
retain a bounded symbolic equality when every operation is total and effect
free at both definition and use. Versioned transitive dependencies invalidate
recomputation after a write; a captured value's independent interval remains
valid. Missing equality lookups participate in memo invalidation. Expansion
shares expression DAGs and stops at 64 unique nodes or 64 version dependencies;
over-budget definitions retain their original bindings. Branch-local definitions
do not escape, and mutable values, hardware queries, reads, owned metadata,
unmodeled integer promotions and floating values are excluded.
Unknown `auto` locals do not inherit their nominal IR dtype's range: existing
C++ integer promotions can make their executable type wider. Unsigned scalar
rewrites and unmodeled signed/unsigned conversions are retained intact,
including their original operand bindings. This preserves the existing C++
behavior rather than introducing a new integer promotion policy. Shared effect
proofs include expression-owned type/data dependencies; loads, traps and cycles
in those dependencies cannot become discardable through a pure wrapper.
Opacity checks stop the structural walk at expression roots and delegate their
arguments and owned metadata to the memoized semantic query. Shared DAG tails
are not expanded again for each enclosing statement. Mutable control bodies
are still inspected after rewriting, so unknown effects continue to invalidate
facts at the correct program point.
Conditional operand-cache selections follow the same lexical facts as their
allocation guards. A safely proven false selector reuses the original producer,
including its historical read/state identities. Named allocation predicates stay
protected until a subsequent cleanup round confirms that every selector use
has disappeared. A single cleanup round remains correct and can retain unused
private declarations. True or unknown selectors keep
their conditional storage read. When an opaque consumer or owned metadata prevents
that rewrite, dependent allocation predicates remain intact; unrelated boolean
facts can still fold. Unknown metadata ownership conservatively preserves the
control structure instead of inspecting extension objects or adding allocations.
At emission, an exact effect-free boolean literal selects only its executable
cache-read or original-producer arm. An unreachable cache arm is not printed
after cleanup removes its owner. Nonliteral, malformed and extension-owned
selectors retain the lazy conditional path.
Fusion dependency checks include the selected cache-storage read as well as
ordinary producer reads. An unresolved cache choice preserves separate stores
instead of evaluating an inactive cache address for an alias predicate;
historical load identity queries retain their existing contract.
Shape compatibility compares representable integer literal dimensions by value,
including equal weak and explicitly typed literals. Scalar expression identity
and arithmetic promotion continue to distinguish their types.
Positive constant ceiling division participates in the shared signed integer
range analysis, including negative numerators and integer-limit endpoints.
Scheduling uses these facts for constant-shaped grouped vectors even when
their original type metadata retains a `ceildiv` expression. Zero, negative,
unknown, unsigned and narrowing-sensitive division stays conservative.

The late `cpu-plan-storage` pass computes branch declaration scopes, scratch
capacities and conservative lexical live intervals before emission. Each
allocation's capacity comes from the constraints at its declaration. Bounds
on inner coordinates may depend on outer coordinates, and only dominating
definitions can take part in the proof. Storage coloring and the workspace
descriptor use the same capacity.

A capacity may depend on invocation metadata and worker limits. A data-derived
extent needs a metadata-only upper bound, for example a clamp to a fixed
limit. A provably empty domain requires zero capacity. Metadata-only branch
and loop conditions can defer capacity arithmetic on inactive paths. The
logical shape is still computed where the allocation is used. The descriptor
validates the reserved span and byte count once. A use-site shape check remains
when the compiler cannot prove total, nonnegative shape arithmetic, including
when a payload-derived dimension is bounded above but may be negative.
Multidimensional reservations use the product of the proven per-axis maxima.

`cpu_scratch_reuse`
(bool, default True) permits compatible private buffers with nonoverlapping
lifetimes to share a capacity slot; logical storage/read identities remain
distinct. Historical reads and metadata references extend intervals. Worker,
hardware, implicit snapshot, state and workspace owners are not merged by this
planner. Intervals currently cover entire top-level regions, conservatively
overlapping lifetimes inside a shared nested loop; this is not hierarchical
loop/branch liveness. C++ printing consumes the frozen placement/slot map and does not
rediscover branch ownership. Runtime allocation traces describe physical slots.
Resource inspection lists each logical buffer's `physical_slot` and the
`memory_lowering.scratch_slots` count. Source dot recipes have already become
ordinary executable IR, so there is no separate empty matmul-plan catalog.
Managers snapshot the registry; analyses and traces are local to a run.

The late `cpu-plan-memory-proofs` pass records disjoint destination regions
for fused register programs after scalar facts and loop motion have finished.
It combines bounded signed integer aliases with lexical induction domains,
checks actual offsets/strides against a dense private allocation, and proves
separation on at least one root axis. Clipping on another axis does not erase
a valid separation proof. Every lexical occurrence of a shared group must
satisfy the certificate. Writes to allocation metadata, optional unvalidated
operands, unknown effects, unsupported geometry and possible arithmetic overflow
retain the existing alias guards and independent-store fallback. The prepared
CPU verifier checks certificates against the final IR; C++ printing only looks
up their group/view identities and does not run affine or induction analysis.
For two destinations based on the same required tensor argument, a separate
certificate can instead compare their actual offset/shape/stride address
intervals. It checks dtype identity and bounded nonnegative signed arithmetic;
holes remain inside a conservative bounding span. This proves only nonoverlap,
not buffer capacity or view bounds, including when a logical reshape has a
different rank from the ABI buffer. Original bounds/preflight checks remain.
Optional operands, storage shadowing, unknown geometry and overlapping spans
retain runtime versioning. Distinct tensor arguments receive no nonalias
promise from this analysis.

The same pass and lexical traversal also use bounded domains
to prove store source and destination extents equal, or the source extent one.
Captured scalar extents can simplify while historical tile and view descriptors
retain their original expressions. Compatibility certificates remove a redundant
broadcast check without rewriting those descriptors or reader identities.
The scalar geometry interface also recognizes checked shape merges that can
reuse one operand at every lexical occurrence. Both input expressions must
be total in that scope. A merge of extents zero and one preserves zero, and
unknown or incompatible shapes still execute the original check.
Equality certificates additionally identify equivalent extents within exactly
one store or elementwise group, so vector coordinates, load broadcasting and
register-state consumers can reuse matching geometry. A source proved to have
extent one is compatible but does not identify it with a wider destination.
Nested store emission replaces the surrounding geometry scope and isolates
its vector cache; both are restored on exit, including exceptions.
Prepared equality classes also select an original scalar representative for
shape printing. A dominating scalar with one declaring assignment and no
other definition takes precedence over expanding its historical clamp;
remaining candidates use DAG cost and stable IR order. The planner intersects
availability across shared occurrences and rejects cycles between selected
representatives. Printing substitutes only exact certified expression objects
in the current store/group, preserving all historical load/View identities.
Hardware-owner scalar bindings retain their existing spelling.
The `ScalarGeometry` certificate also covers proved equal view offsets and
strides, using the same total, bounded signed-integer analysis. Alias snapshot
preparation consumes the exact store's certificate before printing its guards;
it still compares actual pointers and runtime address spans. Equality never
establishes nonaliasing or moves a metadata read, and unknown, effectful,
trapping or potentially overflowing expressions retain their original form.
Nested synthetic snapshot stores and sequential fusion fallbacks install their
own certificate scope and restore the outer aliases and vector cache on exit.
Group certificates additionally compare each store's historical source and
destination extents with the actual prepared vector traversal shape. They
intersect equality across every lexical occurrence; singleton compatibility
never supplies a cross-store equality. These extra relations apply only to the
exact group and do not pass into its sequential-store fallback.
Every occurrence of a shared store must satisfy the proof; unknown bindings,
scope effects, unsupported integer arithmetic and possible intermediate overflow
preserve the runtime check. The verifier recomputes certificates against the
final IR and its captured operation catalog. C++ printing consumes only the
exact store/extent identities and performs no range analysis.

```python
@T.passes.register_pass("my-analysis", before="fuse-reductions")
def my_analysis(ir, context):
  # context.analysis(name, compute, ir) caches a run-local analysis.
  return T.passes.PassResult(ir, changed=False)

compiled = T.compile(template, pass_options={"max_fused_reductions": 4})
# Optional explicit selection: T.compile(template, pipeline=[...pass names...]).
print(compiled.kernel_ir.pass_trace)
print(compiled.vector_ir.regions)  # typed operations, copies, groupings, traces
```

The built-in kernel passes canonicalize converting memory, perform expression
CSE, plan computation reuse, fuse reductions/reduction-side-outputs/elementwise
stores, and expand independent serial operations. Vector passes create
operation-major copies, coalesce groups and legalize dtype lane domains.
On x86, complete-vector loops compute their invariant endpoint once using
widened arithmetic, keeping overflow checks out of the induction test. VLA
backends retain the comparison form to avoid runtime division.
Separate CPU passes split full chunks from masked tails, select wider automatic
tile chunks from accumulated region cost and a conservative live-vector budget, and legalize multiword math into native-word
calculations while preserving coalesced memory requests. Explicit Vector tags
and logical unroll counts do not change. `pass_options` can override
`cpu_full_chunks`/`cpu_wordwise_math` (bool), `cpu_math_chunk_pow` and
`cpu_reduction_chunk_pow` (0/1/2, default 1; 0 disables the corresponding
wider automatic chunk). `cpu_state_register_budget` (integer 0–64, default
12) limits standalone register pieces **per tile state**; 0 forces private
scratch for comparison/debugging. It is not a whole-kernel liveness budget.
State placement uses the actual code-generation ISA, independently of cost
profile overrides. On SVE, a captured runtime VL permits single-word scalable
register pieces; it does **not** enlarge the VLA `FixedTag` limit. Without a
captured VL, fixed pieces remain within the architectural 128-bit minimum.
Finite multi-row pieces preserve row coordinates and mask the final word.
Widening intermediates reserve lane headroom, and connected snapshots use the
same geometry, avoiding multiword register arrays and repeated scalar repacking.
Single-reduction regions can use a wider base to
expose more accumulator chains; fused reductions already supply independent
chains. These are tuning policies, not performance guarantees.
Registry updates advance the decorator binding generation. Use a new immutable
pipeline object or explicitly clear a factory to replace its elaboration.
These passes do not reinterpret source-backed C++ kernels.

Operation semantics are registered centrally under `_compiler/operations`,
separately from CPU implementation capabilities. Recompute decisions count the
whole fused DAG after helper inlining/CSE, not membership in an expensive-op
list. Shared producers count once; reductions, matrix products and materialized
values are boundaries. `compiled.vector_ir.regions[*].cost` reports estimated
compute throughput, memory throughput, critical path and live-vector hints.
The hint is not a physical register allocator or an exact spill prediction.

Cost profiles are immutable and layered: default, CPU, ISA, processor, explicit
overrides. Cycles are estimates per native word (scalar queries per scalar
operation); latency is separate from reciprocal throughput. Current profiles
retain low-confidence heuristic values, not measured processor calibrations.
Unknown operations receive a nonzero conservative fallback and are not implicitly
CSE/transpose eligible. `Native` may inspect the local CPU; explicit SVE/SME or
AVX targets never inherit the build host's ISA. `cpu_cost_target` and
`cpu_cost_processor` override cost selection only, never compiler ISA legality.
For custom compiler flags/cross toolchains, specify the cost target explicitly
if it differs from `Compiler.target`.

```python
profile = T.cost.CostProfile(
    "my-calibration", version="1",
    rules=(T.cost.CostRule(
        T.cost.OperationCost(throughput_cycles=4, latency_cycles=8,
                             provenance="local microbenchmark"),
        match=(("operation", "exp"), ("dtype", "float32")),
    ),),
    policies=(("reuse_compute_budget", 6),),
)
compiled = T.compile(template, pass_options={"cost_profiles": (profile,)})
# Alternatively T.cost.register_profile(profile), then use its name.
```

Later profiles override earlier matching rules; within a profile priority and
selector count determine precedence, with ambiguous ties rejected. Policy
budgets for recomputation, temporary traffic and vector registers live alongside
profiles, separately from operation costs. Matmul uses a continuous DAG-work
versus temporary-traffic budget, retaining dynamic packing/GEMV predicates;
this is a coarse model, not an exact cache/port simulator. All compiler stages
share one frozen semantic/implementation/cost environment, whose fingerprint
participates in generated-source identity. Registry changes also invalidate
decorator caches, including profiles selected by a returned template's target.
The environment separately records the code-generation target and attested
matrix features. Each product selects a native or vector recipe before
expansion. Generic lowering selects a portable recipe. Overriding
`cpu_cost_target` changes planning costs while preserving instruction availability.

SME conversion packing may version an eligible pure FP32 pointwise DAG at
the packing boundary when producer-cache and historical READ-snapshot guards
are all false. The guard is outside the packing loops: K-contiguous input
then uses ZA staging and vertical vector drains before narrowing/interleaving.
Active caches or snapshots, unknown/unconditional materializations, masks,
reductions/state, nonunit K strides and intermediate narrowing retain the
original snapshot-aware vector fallback. This changes only code-generation
eligibility, not cache ownership, numerical precision or packing lifetime.
Emitter maps, expression caches and hardware scope are restored before the
fallback is emitted, including on an emission exception. Geometry comes from
the captured target vector state; it is not an assumed64-byte SME length.

Development formatting is pinned in the `dev` extra. Run
`python -m ruff format python/vecops/language` or append `--check` in CI;
the project uses two-space indentation and a 120-column target.

The `cpu-memory` stage plans transpose, state, grids, register layouts/programs,
hardware preflight and scratch storage on the prepared emission catalog. All
stage managers are frozen before user passes execute. Matrix algorithms have
already expanded into ordinary source recipes; there is no separate opaque
matmul schedule catalog. Transpose planning recognizes layout conversions,
proves dense destinations, selects dtype/ISA networks, and prepares SME
state-owning alternatives. C++ printing runs no passes.

`cpu-plan-memory-proofs` also intersects total, stable store geometry over
lexical occurrences. `cpu-plan-store-alignment` uses those certificates for
pointwise stores on AVX-512: sufficiently wide, unit-stride rows may
start with a masked prefix, continue at native-word-aligned addresses, and end
with the existing masked remainder. Pointer arithmetic stays inside the
original nonempty row and all coordinates retain their logical offsets.
Historical reads and alias snapshots retain their original evaluation owners.
Explicit vector contracts, reductions, register transforms, masks, converting
stores, worker/hardware scopes and unproved geometry keep their schedules.
The final verifier rechecks both the lexical proof and its exact vector-region
owners; printing consumes the prepared schedule. Fused outputs share the prefix
only when their runtime row addresses have the same native-word alignment
remainder; incompatible addresses use the existing unaligned traversal.
Grouped native words retain their original register geometry.
`cpu_align_stores=False`
disables this policy. The prime-width cases in `dsl_loop_facts.py` and
`dsl_compiler_optimizations.py` exercise split rows with fixed buffer layouts.
The same `cpu-plan-memory-proofs` lexical traversal prepares root-alias checks for bounded, ordinary
serial loops with short constant pointwise tiles on AVX-512 and SVE/SME. At least two
iterations are required before checking roots. A successful
input/output root check supplies scoped disjoint facts to the original loop;
its fallback preserves the original snapshots, checks and iteration order.
Output/output aliases are not assumed independent. Root-span predicates are
nonthrowing: invalid or overflowing descriptor arithmetic selects fallback,
so a zero-trip loop does not acquire an earlier metadata exception. The
planner admits ordinary serial loop nests with bounded headers and excludes
worker/hardware, software-pipeline and operation-major unroll scopes,
allocations, state, explicit vectors and unproved body geometry. An enclosing
version supplies facts to its entire nest; nested versions are suppressed to
bound code size. Captured integer-to-float metadata stays in its original
loop body. Guards and facts use the same logical view-root
shape, strides and offset; shared loops with different normalized origins
retain the original schedule. The final verifier rechecks the
exact loop, stores, required external root origins and every lexical occurrence.
SVE/SME profitability uses the architectural minimum of 16 bytes, independently
of captured ordinary or streaming vector lengths. Hardware and private early-exit
owners retain their original schedules on these targets. Other targets and
wide streaming tiles retain their existing schedules; `cpu_loop_versioning=False`
disables this policy. The short reverse-range and invariant-branch cases in
`dsl_loop_facts.py` and `dsl_compiler_optimizations.py` exercise these checks.

`cpu_transpose_cache_block` (multiple of 16, default 128) and
`cpu_transpose_loop_order` (`"input"`/`"output"`, default `"input"`) are CPU
tuning overrides. Generic streaming multi-output fusion currently yields to
layout-aware transpose plans rather than bypassing their permutation DAGs.
`cpu_transpose_defer_conversion` (bool) overrides boundary-conversion motion;
the default cost policy keeps byte→FP64 in the compute domain for unknown
strides/extents and permutes narrow storage bits for constant layouts.
With a captured ordinary SVE VL wider than its guaranteed 128-bit prefix,
simple constant rank-2 conversions rejected by the shared automatic SME
selection may instead use a single-word native gather. This includes
conversions of at most 256 elements and eight-byte inputs of at most 8192
elements; it does not expand the automatic SME rejection thresholds.
For these automatic native gathers with both constant axes at most 16,
the independent row loops remain rolled, including their alias-snapshot
alternatives. This bounds native address-register pressure without changing
the inner Vector IR unroll factor, conversion rounding or mask/tail handling.
Medium gathers and user-selected implementations retain their row schedules.
Explicit `vector`/`sme`/`gather` choices remain unchanged. SME transposes copy
their current origins, dimensions and signed row pitches inside the streaming
owner, including fresh scratch pointers after resizing; ZA slice instructions
do not repeatedly reload reference-captured tensor metadata.
`cpu_transpose_sme_dynamic_unroll` (bool, default `False`) is an experimental
A/B tuning option: it requests two-way native loop unrolling only for SME
slice transfers with a dynamic row pitch. Constant pitches retain the native
compiler strategy. It can reduce address-multiple spills but is not a
performance guarantee; measure both settings on the same target and VL/SVL.
Matrix planning records input fusion/materialization decisions and prepares
packing permutations and dense-pack layout conversions. Empty matrix outputs
skip hardware resource/configuration entry; zero K still applies acc/epilogue.

### Architecture-specific state

`T.store`/`T.copy`/`T.transpose_copy` accept `implementation="auto"`, `"vector"`,
`"gather"`, or `"sme"`. Automatic SME selection requires SME-FA64, a simple
unmasked load (possibly converted), legal strides, and nonoverlapping operands.
Otherwise vector/gather paths preserve semantics, including alias snapshots.
Explicit SME is a compile-time target requirement, not a CPU runtime probe.

```python
with T.sme.region():
    T.sme.zero_za()
    T.library.transpose_copy(A, C, compute_dtype="float32", implementation="sme")

with T.amx.region(((16, 64),)):  # (rows, column bytes) per tile, immutable tuple
    T.amx.load(0, A)
    T.amx.store(0, C)
```

These are compiled lexical regions, not Python host context managers. SME
bodies admit simple whole-view rank-2 transposes, `zero_za`, typed load/mopa and
direct ZA slice moves; AMX admits typed tile zero/load/stream_load/store/tdp.
`T.sme.load(view, strided=True)` explicitly enables signed-stride numeric
vector loads (including gathers) under the same pre-owner root/word bounds.
The word limit counts logical elements after slicing. For a 64-byte streaming
word of `float32`, a half-open slice from zero with step 2 selects 16 elements
when its stop is 31 or 32, and 17 elements when its stop is 33.
The default, raw ZA memory moves and `load_bits` still require unit stride.
Bounded `T.serial` loops and branches on pure integer or boolean metadata
preserve one owner. The frontend rejects allocation, potentially throwing body
operations, nested explicit regions and values escaping a region. Explicit SME
validates operand disjointness where required. AMX obtains per-thread Linux
XTILEDATA permission and owns configuration and release through
`ExecutionSession`. Generated state-owner callbacks use
`VECOPS_INLINE_LAMBDA_NOEXCEPT`.
Floor division, ceil division, and remainder are valid owner-local integer
metadata when the compiler proves the divisor is positive.
The CPU preflight pass first proves loop-wide view bounds before ownership.
A projected runtime condition may certify the whole domain. When that
condition is inconclusive, validation evaluates the original obligation in
the reachable metadata-only loop domain outside the hardware owner. Data-dependent
control, mutable scalar/tile state and general SIMD computation remain outside
the structured instruction contract. `T.sme.apply` admits the bounded pure
selection/conversion subset described below. Region assertions are checked
before entry on their reachable control paths. A scalar index on a slice uses
the slice's clipped logical extent. The caller supplies admitted tensor metadata
and representable loop and address arithmetic. Loop-varying addresses require
root-coordinate provenance.
Adjacent SME instruction regions can share an owner when the following
region has no pending geometry checks, layout validation or memory snapshots.
Each program keeps its own local vector values and starts with fresh ZA.
`T.sme.load_hor/ver(tile, slice_index, rank_one_view)` and `store_hor/ver`
transfer storage bits without conversion; the view and index must fit the
actual streaming word and memory element stride must be one. Tile indices are
constant and legal for the selected word width. An optional `word_dtype`
reinterprets memory elements as complete unsigned ZA words; a fractional
terminal word is untouched rather than overread. For zero-padded partial
words, `T.sme.load_bits(view, dtype="uint32")` masks in storage-element units,
then bitcasts to a region-local unsigned word vector. `T.sme.store_bits(v,
view)` stores the requested storage prefix without numerical conversion,
including zero inactive lanes from a masked ZA read. Its destination may be
larger than the active prefix, but cannot exceed one physical streaming word.
Numeric conversion remains `T.sme.load` / `store`, not the bit-memory path.
`T.sme.transpose_tile(A, C)` is an
inspectable DSL helper used inside an active region: all input rows load
before any output column is written. It supports same-dtype word-sized
matrices (including partial tiles and overlapping operands), not arbitrary
large matrices. `T.transpose_copy` retains its existing selection.
An optional `compute_dtype` enables numeric boundary conversion via
`T.sme.load(view, dtype=...)`, `read_hor/ver(tile, index, active, dtype=...)`,
`write_hor/ver(tile, index, vector)` and `T.sme.store(vector, view)`.
To store two full streaming vectors of the same dtype in order, use
`T.sme.store((first, second), view)`. The contiguous destination must have
exactly the combined element count. Narrowing can use a single memory word
for the pair.
Region-local vectors carry dtype/active extent independently of memory views;
their shape and every ZA slice index are checked before ownership. Conversions
fuse into the memory load/store; there are no temporary tensor allocations.
`T.sme.apply(pure_helper, vector, ...)` applies a source-parsed pointwise
selection/conversion expression to region-local vectors with identical active
prefixes. Scalar arguments and immutable string options (for example a dtype)
may accompany the vectors. The result is one numeric streaming vector.
Supported expressions are casts, min/max, comparisons, bitwise logic and
`where`; intermediates must fit the input compute word. Memory/state reads,
arithmetic, allocation and shape changes are rejected. Scalar numeric casts
retain the public conversion contract. This bounded vocabulary lets matrix
recipes consume ZA rows and directly write ReLU/converted results while keeping
floating arithmetic and exceptional math on their existing ordinary path.
Immutable scalar metadata declarations are legal within an instruction region;
preflight expands those definitions before hoisting checks. They are not
loop-carried mutable state.
`T.prefetch` is legal in bounded instruction loops. Its address receives the
same pre-owner bounds validation even though the hint consumes no ZA capacity.
Loop steps and integer divisors may use proven positive native extents or
products. An unknown runtime divisor is rejected.
`T.sme.transpose_matrix(A, C, compute_dtype=...)` composes native-length serial
loops, clipped views and `transpose_tile` in one owner for larger matrices.
Its operands must be disjoint. `T.view_disjoint(A, B)` is a conservative
bounding-address-span predicate. If the roots differ and one is a private
allocation, the frontend can prove disjointness before selecting a schedule.
Two caller-provided arguments may overlap, as may views sharing a private root.
Those cases retain their ordinary span checks. An assertion may precede
ownership. Throwing work is forbidden within SM.
Nested clipped views retain exact root coordinates separately from requested
affine partitions. Losing an affine ownership proof can prevent loop
fusion, while exact bounds can remain usable for safe instruction traversal.
Automatic SME transposes always stage the source-parsed driver during CPU
memory planning, including paired/static-conversion cases. K-contiguous raw
SME packing likewise uses its single DSL recipe (panel traversal, ping-pong
ZA pairs, zero-padded K/spatial fringes). Terminal printing only binds checked
memory boundaries; it never invokes the frontend. The former
`cpu_transpose_sme_dsl` / `cpu_sme_packing_dsl` migration switches and their
duplicate native loop generators have been removed. Performance tuning now
applies to these recipes rather than selecting an obsolete implementation.

Logical tile expressions can be indexed with unit-step slices, including a
scalar axis when at least one sliced axis remains: `value[mi:mi+BM, ki:ki+BK]`
or `value[row, :]`. Windows retain the original producer/read identity and
capture mutable starts when assigned; they do not silently reload an input
after a later write. Slice bounds clip as for views. Scalar axes are checked;
use `T.element_at` for entirely scalar extraction and `T.gather` for explicit
stepped indices. An arbitrary window is a logical tile, not a new physical
register geometry; use `lower_half`/`upper_half` for register splits. This is
a foundation for source-level operator schedules, not a replacement of the
current matmul driver.
Owned forwarded scratch is materialized before raw hardware memory operations;
pre-existing loads used after an AMX write receive the ordinary alias snapshot.
Multiple transposes in an explicit SME region must have independent input/output
storage; cross-operation alias dependencies are rejected before state entry.

SVE vectors/predicates do not cross SM boundaries: VL and SVL may differ. Sized
SVE Vec types can enter the SME path only with matching fixed VL/SVL guarantees;
automatic selection otherwise retains the vector path. VLA uses named sizeless
locals, never Vec/Mask arrays. Wide virtual vectors likewise emit individual
legalized variables. The public C++ surfaces are `vecops/vec/{SME,AMX}.h` and
`vecops/execution/Resources.h`; DSL sources include no backend `details` headers.

NumPy `ml_dtypes.bfloat16` storage is accepted by the native ABI using ndarray
metadata (it has no PEP-3118 buffer format). Endianness and writable output checks
are unchanged. Empty C-contiguous NumPy arrays with an all-zero stride tuple
retain the legacy canonical dense ABI strides. Explicit nonzero signed strides
are preserved on empty/singleton axes: NumPy's C/F contiguity flags alone do
not specify the layout of an empty tensor.
See `benchmarks/dsl_transpose.py` for the exact 399-case TransposeBench catalog
comparison and `benchmarks/dsl_transpose_cross.py` for ARM object/disassembly
checks. Cross compilation does not establish ARM correctness or performance.

### Internal organization

Public imports remain under `vecops.language`: `compile.py` and `passes.py`
are thin façades, while `jit.py`, `template.py`, `expr.py`, `types.py`,
`dsl.py` and the small `library.py` retain their public roles.

Compiler implementation lives in `language/_compiler/`: `frontend/` owns
immutable AST/helper capture and parsing; `ir/` owns types, kernel/vector IR
and traversal; `passes/` owns the registry and generic transforms;
`lowering/` converts tile consumers to vector regions. `pipeline.py` is the
single builtin-registration entry point and assembles registry snapshots.
`driver.py` orchestrates compilation, with core-cache identity in `cache.py`.

`backends/cpu/` owns CPU policy, schema adaptation, emission planning and
`cpp/` source printing. Alias fallback, snapshot and axis-tail vector regions
are prepared before emission: printing C++ never runs lowering or compiler
passes. Unused alternatives are not included in the emitted-region diagnostics.
Other backends may choose different IR/codegen/build adapters; they are not
required to use the CPU vector-to-C++ pipeline. Only CPU is implemented today.
`language/_runtime/` owns runtime binding, strided output allocation and lazy
Torch bridge calls. These private package paths are not stable public APIs.

The CPU emitter lowers reductions to result locals and ordinary lexical blocks,
not capturing lambdas. This keeps invariant metadata/scalars visible to the C++
optimizer. Scalar conditionals and short-circuit predicates keep reductions
inside the selected branch; a reducing `while` condition is recomputed at the
loop head, including after `continue`. Vector tails and conditional cache reads
use explicitly typed Vec/Mask locals and `if`, including on sizeless SVE; common
normalization kernels need no closures. An expression-only context such as a
statement-producing `for` condition may still require a closure; every generated
closure uses `VECOPS_INLINE_LAMBDA` from `CoreDefs.h`.


## Calls and precompilation

Calling a compiled template binds metadata, resolves its specialization,
loads or compiles a cache miss, and invokes the source kernel:

```python
kernel = scale(32, 1024, 1024, T.float32)
kernel(input, output, 3.0)
```

Use `TensorMeta` to compile without allocating tensor storage:

```python
kernel.compile_for(
  vecops.TensorMeta((32, 1024), dtype=vecops.float32),
  vecops.TensorMeta(
    (32, 1024),
    dtype=vecops.float32,
    access=vecops.TensorAccess.output,
  ),
)
```

Storage is deliberately not required during binding or `compile_for`; it is
required and checked when an executable is actually invoked.

Source operators declare tensor access with `TensorAccess.input`, `output`
or `inout`. The Torch dispatcher schema uses these modes for mutation aliases.
It has a void return because callers supply the destination tensors. The
Python wrapper returns those same Tensor objects. Its metadata implementation
checks dtype, rank and the statically decidable parts of shape and strides.
Concrete calls bind the complete kernel geometry and declared constraints.
Repeating a dispatcher name requires equivalent kernel declarations and
implementation identities, including on recovery from a compatible cache.

`vecops.packing.PackedBWeight` pairs a tensor with an immutable
`PackedBLayout` for one logical N × K matrix. Tensor leading dimensions
identify groups of matrices. `checked_packed_b` verifies the layout, group
shape, active target format, capacity, strides, dtype and device before a
caller passes the backing tensor to the operator.

For a Torch model containing several registered vecops operators, use the
model-level collector instead of warming each operator serially:

```python
result = vecops.precompile(
  model,
  inputs,
  parallelism=8,
  use_real_tensors=False,
)
print(result.collected, result.elapsed_seconds)
result.verify_artifacts()
with vecops.cached_artifact_execution():
  output = model(inputs)
```

Verification reports missing artifacts for observed kernel calls with their phase,
operator and tensor layout. The execution scope also denies native builds for
eager calls that discovery did not observe. Preparation verifies the stated
workload and guards. Additional shapes need their own preparation.
Ordinary calls outside the scope retain the configured compiler policy.

The default trace runs inside `FakeTensorMode` and temporarily forces nested
`torch.compile` callables to eager mode. Model parameters, inputs, and tensors
created by Torch factory operations therefore carry metadata without backing
storage. Every registered vecops wrapper records its tensor shape, element
stride, dtype, optional presence, and explicit specialization values, then
returns the caller-allocated output arguments without invoking native code.
Exact duplicate requests are removed; runtime scalar payloads are deliberately
not part of the deduplication key because they do not specialize artifacts.
After tracing, `compile_batch()` matches, binds, and looks up every call first,
including the relationships between named Dynamic dimensions. Cold misses
sharing a toolchain are then deduplicated by their bound source-artifact
identity: different runtime Dynamic observations can share one compiled target,
while Const/dtype specializations, source/interface identities, and logical
parallelism remain distinct. Explicit artifact lookups use the same target
width as batch preparation. The calling thread's CPU limit still governs its
direct execution, independently of that lookup. Every alias retains its build-input validation
before compilation and before publication, and the resulting executable is
adopted by every requesting provider/cache namespace. `PrecompileResult.prepared`
counts prepared requests, not unique compiler targets.

All unique misses sharing a toolchain enter one Ninja build graph. Each
specialization owns an independent link target and its own translation units.
CMake configures the toolchain on the first use and publishes reusable rules. A concurrent `BuildSession` starts ready
native batches during lowering when their compile options already require
separate projects. Lowering workers and native commands share the session's
CPU budget, and preparation joins both before it returns. Independently
validated artifacts from a successful project can be reused after another
project fails. `parallelism` limits build jobs, with a conservative default
based on CPU affinity. Distinct `Compiler` objects with identical SDK,
toolchain, work-root, target, and compile/link policy share a batch.

Distributed preparation assigns shared-cache requests across hosts after
participants verify fresh witnesses in their artifact and lowering directories.
Each witness is flushed and closed before peers read it so this check also
works with close-to-open consistency on network filesystems.
Node-local caches keep host-local ownership even when nodes use the same
path spelling. Compile requests still require matching source, toolchain,
specialization, and execution contracts.

Set `use_real_tensors=True` when fake execution is unsupported. Ordinary Torch
operations then consume the supplied values, but vecops outputs remain
uninitialized because native kernels are still skipped. Data-dependent model
logic may consequently observe meaningless values. Models may query
`vecops.is_precompiling()` to bypass such validation or stateful paths.

`collect_compile_requests()` exposes the lower-level process-global collection
context, and its collector's `requests` may be passed directly to
`compile_batch()`. Nested or concurrent model collection is intentionally
rejected; compilation itself is concurrent and starts only after collection
has ended. A model that stores intermediate tensors in application-level
caches should clear or restore those caches after the tracing pass.

### CPU inference functions and dynamic axes

Use `vecops.compile` for a pure CPU inference function or a Torch module
with immutable configuration. The returned callable owns one loaded program by default.
Calling it prepares on demand. `prepare` returns a guarded executable for
callers who need a hard boundary between loading and execution. Set
`max_variants` to retain several input signatures in least-recently-used
order. Each retained program owns its leases. Eviction retires the handle,
and calling a retired handle raises. Model or runtime changes invalidate
the whole set.
`explain` observes guards and counters without preparing or invoking the function.

```python
import torch
import vecops

def project(x, y):
    return (x + y).relu() * y

M = vecops.Dim("M", alignment=8, min=0, max=37)
with vecops.compile(project, dynamic_shapes={"x": {0: M}, "y": {0: M}}) as model:
    execute = model.prepare(torch.ones(8, 32), torch.zeros(8, 32))
    for n in (8, 0, 32, 16):
        x, y = torch.rand(n, 32), torch.rand(n, 32)
        torch.testing.assert_close(execute(x, y), project(x, y))
    assert model.explain(x, y)["loads"] == 1
```

Min and max are inclusive signed 64-bit bounds. An extent is nonnegative and
divisible by its positive power-of-two alignment. The legal extents above are
0, 8, 16, 24 and 32. Empty domains fail at declaration. A singleton domain
uses a static guard. A repeated name ties axes together across arguments.
The equivalent DSL declaration is `M = vecops.language.dynamic(8, 0, 37)`
after importing `vecops.language`. Reuse the same DSL object for tied axes.
`T.any` introduces an independent dimension at each occurrence. A missing
upper bound retains the framework allocator for intermediates of unknown size.

Optional `buckets` divide a named dimension into separately admitted capacity
intervals. For example, `vecops.Dim("M", alignment=8, min=8, max=96,
buckets=(32, 64))` selects upper bounds of 32, 64 and 96. The worker checks
the original input before selecting a bucket. Each program keeps the real
extent for computation, views and outputs. The planner uses the selected
upper bound for eligible scratch requests. Bucket endpoints must be legal,
strictly increasing extents. For an unbounded tail after explicit buckets,
the capacity grows geometrically. A prepared handle only accepts its own
interval. To reuse the previous two intervals, pass `max_variants=2` to
`vecops.compile`. A worker retains the full-domain export independently of
physical buckets. A bucket miss can reuse that export after a binding was
evicted. State or runtime generation changes invalidate both levels.

Use `vecops.graph.ShapeDomain` to constrain coupled lengths. A relation
maps an axis name to its required value. Derived quantities can also be
evaluated independently for memory sizing or partitioning.

```python
domain = vecops.graph.ShapeDomain(
    {"tokens": {0: M}, "pairs": {0: vecops.Dim("P", max=320)}},
    relations=lambda d: {"P": d["M"] * 10},
)
plan = domain.compile(lambda d: {"rows": d["M"] // 8, "tiles": d["P"].ceildiv(32)})
sizes = domain.bind({"tokens": torch.empty(16), "pairs": torch.empty(160)})
assert plan(sizes) == {"rows": 2, "tiles": 5}
assert plan.dependencies("rows") == ("M",)
```

Use `dynamic_shapes=domain` when the function parameters are named
`tokens` and `pairs`. The shape evaluator rejects overflow and nonpositive
divisors. Both operands of a `select` must be defined. The binding and
compiled entry points validate relations before specialization.

Dynamic inputs are positional CPU tensor parameters with zero offset, dense
strides in a fixed axis order, and a storage size equal to their byte count.
A transpose may have its own axis order. Empty and size-one axes retain
observable strides. Input storage must be disjoint from other inputs and
module state. Python checks the worker contract. The native executor also
checks bounds, divisibility, equality, exact strides and byte overlap at
invocation. For example, a view of shape `(16, 1)` with stride `(1, 53)`
cannot enter an executable prepared with stride `(1, 1)`.

FX folds shape decisions when integer bounds or congruences prove them over
the whole domain. In the example above, `if x.shape[0] % 8 == 0` is always
true. If a supported shape predicate varies over the domain, the worker
records its outcome and checks the expression before reusing a branch.
Comparisons on tensor payloads cannot select a Python branch. Torch export supplies schemas and additional
guards. For a single symbolic root, a zero or unit quotient rejected by
export requires equivalent data flow in an independent boundary export.

The native executor handles shape arithmetic, ATen calls and registered DSL
kernels with fresh explicit or automatically allocated outputs. Fixed-geometry
scan bodies and factories specializing on tensor metadata select exact
variants. Supported calls remain in the FX template. A new length can
instantiate the scan or the explicit kernel without re-entering the Python
model. A scan that closes over a symbolic tensor needs exact tracing.
Passing it through `invariants` makes that dependency explicit. The public
bounds still apply before specialization. Collective
schedules, external writes and arbitrary actions require a separately
validated physical program. Unsupported operations fail during preparation.

The planner follows views to their last use and uses aligned upper bounds
for eligible pointwise, reduction, concatenation and matrix operations.
Every invocation constructs views of the actual lengths. Escaped results,
unknown capacities and operations lacking an exact out schema retain
framework allocation. The framework counts and allocates `nonzero` and
`masked_select` results. Subsequent planned operations can use their actual
lengths with an independent capacity proof. `explain(*args)` reports
`exports` for semantic exports, `loads` for prepared variants,
`specialization` for a concrete target, `workspace_bytes` for managed
storage and `framework_outputs` for remaining tensor producers. This last
list includes returned results and gives no estimate of peak bytes.

Close the worker before dropping its resource runtime. An executable cannot
be invoked concurrently. Keep captured Python configuration and any weights
without version counters immutable. The guard observes direct public scalar
module fields, tensor bindings and training mode. It cannot observe arbitrary
closure mutation or changes inside a mutable container.

### Declaring regions and scans

A model can use a method as an explicit boundary during discovery and
prepared execution. In ordinary eager execution it calls the same method.

```python
class Block(torch.nn.Module):
    @vecops.region(name="step", invariants=("bias",))
    def step(self, state, bias):
        return (state + bias).relu()

    def forward(self, x, bias):
        return vecops.scan(self.step, x, length=3, invariants=(bias,))
```

For a dynamically selected bound method use `vecops.Region(name, method,
invariants=...)`. An integration can bind varying arguments by name with
`region.bind(*args, varying=...)` inside a loaded invocation. For a local
tensor-only eager loop, `@vecops.region(local=True)` records the first call
in `vecops.graph.local.local_regions()` and shares compatible calls until
scope exit. `RecurrentRegion` handles an initial conditioning call followed
by repeated steps and scans. These are adapter facilities for integrations
that need invocation-local state.

Use `vecops.region_stats()` for a scalar diagnostic snapshot in a model
hook. It reports per-region calls and seed counts for the loaded invocation,
and capture, replay, module counts and setup time for local regions.
Keeping this snapshot alive does not keep executables or memory leases alive.

### Framework-neutral execution graph capture

Pass `capture_graph=True` to reuse the same FakeTensor or real-tensor model
trace for memory analysis:

```python
result = vecops.precompile(
  model,
  inputs,
  capture_graph=True,
  graph_name="encoder-bucket-512",
)
execution_graph = result.graph
execution_graph.write("encoder-bucket-512.json")
```

Qualified application discovery providers may return a separate immutable
`result.planning_graph` and defer decoding the full IR until `result.graph` is
first accessed. The latter still denotes the complete trace. Frozen decoding
and `ExecutionGraph.planning_packet()` / `from_planning_packet()` preserve a
canonical digest while validating each newly decoded graph. Successful
validation is reused only for recursively immutable snapshots, never mutable
graphs or serialized validation flags.

`ExecutionGraph` contains only plain Python dataclasses and JSON-compatible
values; it has no Torch dependency. Its ordered events record operator names,
stable logical scopes, formal argument access (`read`, `write`, or
`read_write`), and storage versions. A `TensorValue` represents one logical
view while `StorageValue` groups every alias of the same allocation. Finalized
logical lifetimes end at the last semantic access; storage lifetimes are the
union of all alias lifetimes and extend to graph exit for persistent or escaped
values.

The optional Torch adapter observes dispatcher operations, so allocations
implied by result-producing operations such as `add`, `mm`, `contiguous`, and
custom operators are visible even when there is no explicit `aten::empty`.
Real and FakeTensor storage identities provide the primary alias relation;
operator schemas provide a fallback for declared view returns. Consequently,
conditional cases such as `contiguous()` and `to()` are resolved against the
concrete precompile shape, stride, dtype, and device: a no-op result retains the
input identity, while an actual conversion records a new allocation. Graph input
and output lists preserve pytree leaf order and repeated slots, even when several
formal arguments or results refer to the same logical tensor. Named module
parameters and buffers are registered as persistent state before execution; tied
state retains every qualified name without duplicating its tensor or storage.
Vecops calls short-circuited by precompilation are emitted directly with their
KernelDef `In`/`Out`/`InOut` contracts.

Frameworks and model libraries may add stable hierarchy and information that
an operator dispatcher cannot infer:

```python
from vecops import graph

@graph.wrap_region(name="transformer.block")
def block(...):
  ...

loop = graph.declare_loop("transformer.layers", 48)
with loop.iteration(0, role="prologue"):
  ...
loop.close()

graph.mark_alias(view, base, kind="model-declared")
graph.mark_tensor(weight, persistent=True, read_only=True)
graph.mark_retained(cached_value, reason="decoder KV cache")
```

All annotations are no-ops outside an active capture. Loop declarations retain
the full trip count separately from observed iterations, allowing a model's
precompile path to sample cold and steady-state iterations without pretending
that the shortened trace is the complete execution. The capture layer does not
choose memory tiers or allocate physical arenas; those are consumers of the
serialized IR.

`graph.event_execution_weights(capture_or_graph)` reads closed loop summaries
and returns exact `fractions.Fraction` weights keyed by stable event ID. The
first observed sample and explicitly marked prologue/epilogue samples each
count once; other samples share the remaining declared iterations, with a
minimum weight of one. Nested sample weights multiply. For example, a declared
seven-iteration loop with a prologue and one steady sample gives their events
weights `1` and `6`; nesting a five-iteration loop gives steady-body weights
`4` and `24` in those two outer samples. Symbolic/nonpositive trip counts are
left unexpanded. This read-only helper accepts `GraphCapture` after its loops
close, ordinary graphs and immutable snapshots; it does not execute a loop or
establish that two samples have interchangeable effects. Memory traffic queries
use the same helper, so adapters can carry logical call counts from the shared
graph facts without repeating the planning algorithm.

`mark_retained` is intended for Python-side caches that outlive a tensor's last
observed operator access. It extends the tensor and its complete alias storage
group to graph exit without classifying the value as a model output.

### Invocation-scoped value caching

```python
@graph.cache_scope("forward")
def forward(x, n):
  @graph.cacheable(scope="forward")
  def conditioning():
    return x.square()

  out = x
  for _ in range(n):
    out = out + conditioning()
  return out
```

`with graph.cache_scope("forward"):` opens the same kind of scope. A producer
with no `scope=` uses the innermost active scope, including anonymous scopes,
and calls through when there is no scope. An explicit name selects the nearest
active scope of that name. A missing named scope raises. Scopes release
their values on normal or exceptional exit. A scope can span a loop or
be opened explicitly inside its body.

Each decorated producer has one last-result slot per scope. Nested Python
functions recreated at the same declaration share the slot. The default
dependencies are bound arguments, closure cells and direct globals known at
decoration. Use `key=("x", "weight")` to name the complete varying dependency
set explicitly. Unsupported keys call the producer directly. Supported keys
include immutable scalar values, tuples, frozen dataclasses with supported
fields, and strided Torch tensors with concrete metadata. A matching inferred
`self` is covered by an explicit `namespace=self`.

Keep producers pure and cached results read-only. Hidden dependencies, module
attributes, execution modes, and writes that bypass the graph and Torch version
counters belong to the caller's scope contract. For example, start a new scope
after an unrecorded write to a tensor created in inference mode. The graph
compares recorded writes to the same logical storage, including recognized
aliases. A capture starts its own empty slots even if it runs inside an
existing eager scope.

An empty slot goes directly to the producer. A linear trace retains each
result through the scope or its replacement and records the producer only
on misses. Native replay executes that recorded tensor program directly.
Each separately prepared graph specializes its own observed capture path.

`CacheBindings.bind(producer, value, *args, **kwargs)` supplies an already
prepared read-only result. The arguments are the same ones the decorated
producer will receive, so cache hits still check the current dependencies
and captured writes. Enter the consuming scope with those bindings. This
lets a separate initializer produce a tensor that the body looks up through
the ordinary `cacheable` API.

`graph.ResidentStateFacts.from_graph(graph)` summarizes the observed
read-only resident buffers, model-state storage aliases, bytes, and weighted
accesses. Its versioned packet contains no process-local binding or placement
decision.

### Prepared Torch models

`vecops.graph.prepared.PreparedSession` owns regional recording, native
workspace observation, joint capacity admission, current-process bindings,
executor construction, and teardown. Declare recurrent regions with
`@vecops.region(name=..., invariants=...)` inside the model
and enter `session.scope(prepare=True)` to call
`session.prepare_metadata_model(model, example)`. Enter `session.scope()`
for each inference. The scope owns initializer values for that invocation.
Named `memory_phase` contexts can bound native workspace leases when both
recording and inference observe the same order.

`SessionPolicy` supplies application-specific runtime identity, pool
selection, execution contexts and RNG state. Applications with distributed
metadata continuation can use `MetadataRegions` and `RegionCapturePolicy`
from `vecops.graph.metadata_regions` to describe and restore their context
and communicator symbols. A `TemplateStore` accepts a validated identity
chosen by the application, so it can save templates and sidecar lowering
recipes without embedding current addresses. With that identity supplied,
the same preparation entry point selects cold recording or warm restore.
When a Vecops world restores a discovery continuation, every rank attempts
symbolic regional restore before collective planning. If any rank misses,
all ranks discard that attempt and record their regions together.
For distributed `vecops.precompile`, pass the local `prepare_rank` and its
ordered `prepare_exchange` together. Each rank validates and loads its native
kernels and pending Torch bridges locally first. When every rank hits, only
readiness is exchanged. Kernel misses are assigned to eligible builders and
reloaded on affected ranks after publication. Shared bridge misses coalesce
under their artifact writer lock.

### Structured CPU loops

`graph.scan(body, carry, xs=None, *, length=None, dim=0, reverse=False, indexed=False)`
returns the final carry. Supply `length` for a recurrence without inputs. With
`xs`, each Tensor leaf is sliced along `dim` as a view. The body receives the
carry and one input row. Set `indexed=True` to prepend the current row index.
`graph.ScanRows((row0, row1, ...))` supplies existing per-layer Tensor pytrees
without stacking their storage.

Layer metadata reuse in an active FakeTensor recording binds the tensors used
by the layer and checks their geometry and storage aliases. Historical
predecessors referenced only through the alias chain are recorded as metadata
on the storage bound by a live operand. Their original Tensor objects can expire
before the layer boundary is recorded. Declared read-only layer state and
explicit scan input rows can move within packed storage with matching
geometry. All bound views of that storage must agree on the displacement,
and the layer may only read relocated storage. Views created by the layer
must use relative operators such as `select` with an integer index or
`reshape`. The layer contract must account for Python decisions that depend
on the physical offset.

The eager adapter runs the body in Python and records loop boundaries in an
active semantic capture. Use `compile_structured_loop` to stage the body once
as a native loop. This can also reuse a single captured layer for different
weights when the layer takes them as explicit operands:

```python
def build(builder, initial, *weights):
  def step(carry, weight):
    result, = builder.call(layer_replay, carry, weight)
    return result

  return (graph.scan(step, initial, graph.ScanRows(weights)),)

replay = graph.compile_structured_loop(build, inputs=(initial, *weights))
result, = replay(initial, *weights)
```

`compile_structured_loop` also accepts a `ScanRows` example as one runtime
argument. Pass another `ScanRows` at invocation with the same row count,
pytree and Tensor geometry. The loop takes a single table of Tensor
references and selects a row inside the body. This keeps the program size
independent of the number of rows. The invocation reuses the supplied Tensor
storages without stacking or copying them.

During executable metadata capture, `scan` records its body once. Pass any
per-step indices as a Tensor input axis. The carry must preserve its Tensor pytree, geometry and storage-alias
pattern. Tensor input banks are selected inside the loop and can be shared
between iterations. `ScanRows(rows, packed=bank)` delivers a pair of the
selected independent row and the selected bank slice. Neither selection
requires stacking the independent Tensor storage.
A body may write to its iteration-local allocations
and through explicit `ScanRows` arguments with independent writable
storage. The graph records writes to every affected row.
Managed carry slots that the body writes use two planned backing buffers,
with the final carry returned from the original output slot.
Paired resident actions may run inside the body when submission and waiting
finish within the same iteration and the action operands satisfy the physical
binding checks. Replay releases the iteration's action leases before another
iteration can reuse them.

`replay.allocator_policy["structured_scans"]` reports the loops in the executable
and their iteration counts. An incompatible row, carry or action binding
raises during capture or lowering.

Rows bound to the same linear replay need a common pytree and Tensor metadata,
including storage offsets and extent. Stacked Tensor inputs may have different
row offsets. In a region without structured cache slots, a TorchScript body
with individual Tensor operands can consume those views directly.

`graph.compile_structured_loop(build, inputs=N)` stages a single native
program from linear `TorchReplay` fragments. `build` receives a builder and
`N` symbolic Tensor arguments and returns a tuple of Tensor values.
`repeat(count, carry, body)` stages the body once with an integer induction
variable and a tuple of Tensor carries. `when` stages two alternative
regions with matching Tensor results. Each invoked fragment retains its
native input-layout and alias checks.

Fragments may use planned scratch internally and return views of
caller-owned inputs. Callers can pass two disjoint destination buffers
to alternate the carry across iterations. A returned value in the
fragment's own scratch or output arena raises an error.

`builder.cache(producer, *keys)` declares a slot and returns a lookup
callable. The producer takes Tensor bindings fixed at declaration, returns
one Tensor, and must be pure. The slot is initially empty and fills at the
first actual lookup. A slot declared inside a loop body starts empty on
each entry to that body. Fragment writes to input or captured storage
invalidate active slots, including writes through aliases. A lookup
dominated by a fresh declaration or invalidation emits only the producer.
Slots and their Tensor values belong to one replay invocation.

For example, with one precompiled producer and one precompiled consumer:

```python
def build(builder, invariant, initial):
  lookup = builder.cache(producer, invariant)

  def body(i, carry):
    return builder.when(builder.equal(i, 0),
                        lambda: carry,
                        lambda: builder.call(consumer, *carry, lookup()))

  return builder.repeat(4, (initial,), body)

replay = graph.compile_structured_loop(build, inputs=2)
result, = replay(invariant, initial)
```

The structured program currently accepts all-Tensor, independently owned
linear replay fragments. Integrations assemble these regions explicitly
and keep their effects visible to the fragment captures.

### Native CPU replay from the same GraphCapture

`GraphCapture` also records a real eager invocation into an executable tensor
program. This extends the existing capture mechanism; precompile/manual graph
captures retain their metadata-only behavior.

```python
capture = vecops.graph.GraphCapture("denoiser-step")
captured_output = capture.capture_torch(model, positions, noise)
replay = capture.compile_torch()
next_output = replay(next_positions, next_noise)
```

Capture executes the function once, including its input/state mutations. CPU
RNG state is restored after capture by default, including capture failure;
`preserve_rng_state=False` opts into consuming capture's random draws. Replay
executes recorded standard ATen CPU random kernels against the current default
CPU Generator, advancing its state normally. `torch.manual_seed` therefore
reproduces the same replay sequence. Explicit Generator arguments are rejected
before capture executes their operator.

The executable uses Torch's C++ `Code`/`InterpreterState`, with direct,
token-checked CPU `SafeKernelFunction` bindings. There is no Python node loop,
model callback, profiling executor, fusion pass or dead-code elimination.
Each process loads an already published executor directly. If its cache entry
is missing, the builder rechecks under the publication lock and atomically
publishes the compiled library.
Void native calls and writes to externally supplied output buffers remain in
recorded order. ATen kernels must have native packaged registration evidence;
materialized vecops registrations and their modules remain strongly owned.
Other native custom operators require `native_operators={qualified_name: owner}`.
Python CPU registrations, tensor subclasses, active Python dispatch/function
modes, hidden functional/pre-dispatch transformation contexts and outer CPU
autocast contexts are rejected explicitly. Dispatcher registrations, including
operators called internally by an accepted native kernel, must remain stable
for the executable's lifetime. Dynamic registration replacement is unsupported.
For each recorded node, an additional saved native binding either remains valid
or throws its invalidation error if its own CPU registration is replaced; it
cannot redirect that node's binding into Python. This does not claim to detect
arbitrary changes to an unrecorded nested dispatcher call.

Pytree structure and non-Tensor arguments are static. Native guards validate
CPU strided layout, shape, strides, dtype, storage offset/capacity, supported
dispatch keys, StorageImpl alias groups and byte-overlap geometry (including
separate `frombuffer` storages). Guards deliberately reject some otherwise
compatible standalone copies of views if their storage capacities differ.
Data-dependent output shapes, Python scalar extraction, NumPy/list data escapes, resizing/rebinding
storage, asynchronous operations and indirect Python calls are unsupported.
An unsupported capture raises, clears its capture context and cannot compile;
replay never silently runs an eager fallback. A kernel error clears replay's
execution locks, but earlier in-place writes/random draws are not rolled back.
Failed compilation restores the capture's ownership state and releases temporary
arena allocations. To avoid retaining those allocations through a saved exception,
inactive compiler-frame locals are cleared; error text and traceback locations
remain available. The same successful capture may be compiled again.

With `native_pointwise=True`, floating results of multiplication can also
consume a boolean scalar or a mask whose final dimension is statically one.
The boolean is converted to 0/1 and broadcast over SIMD feature lanes. This
preserves multiplication semantics (including `0 * NaN` and signed zero),
rather than replacing it with a mask-select operation. Plain bool-to-floating
copies/conversions with that layout are supported too. General boolean inner
vectors and boolean output operations keep their native ATen implementations.
The restriction is checked before kernel compilation; no vector load of the
SDK's bool element type is required.

An enabled `native_thread_pool_region` is captured as native begin/end events in
the same tape. Compilation retains the actual provider DSO and validates its V1
factory and activation C ABI; a provider without that evidence raises explicitly.
Replay invokes the C ABI directly and unwinds outstanding regions on a kernel
error, without calling Python region wrappers. This preserves an explicitly
enabled region's scheduling hint; it does not enable regions disabled by a model.

Per-node float32 matmul precision is captured, including temporary precision
changes inside a Python module. Native execution restores the caller's precision
on success and error, and does not set it when already correct. Graph execution
rejects reentry/concurrent calls, including capture versus capture/replay and
calls through a different graph in the same process, to protect Torch's
process-global math policy and capture's default-RNG fork. Concurrent
external mutation of Torch global configuration, dispatcher registrations, the
default Generator during capture, or live tensor contents is unsupported.
A factory's omitted dtype is normalized
to its observed result dtype so a later default-dtype change cannot change its
output type.

Only graph inputs and first-used external bindings retain tensor owners during
capture. Produced temporaries follow eager lifetimes; capture retains their IR
metadata rather than all intermediate payloads. Capture/recorder ownership avoids
reference cycles, so releasing an executable does not require cyclic GC to
return its owned physical roots. External inputs and module state retain their
explicit storage owners. In-place updates remain visible; rebinding a module
attribute or `.data` requires binding a new graph.

`capture.prepare_torch(...)` performs pointwise lowering, donation and native
workspace description before allocating storage. It returns one `TorchGraphPlan`
whose `memory_requirements()` describes the final optimized storage identities.
`plan.compile(memory_program=prepared, memory_call=...)` binds that exact plan;
it cannot repeat graph rewrites or silently add a second tensor/workspace arena.
A plan binds once; prepare another plan for another executable. Ordinary
`capture.compile_torch(...)` runs the same preparation/binding sequence.

Physical alias validation batches external address ranges against their live
mapping observation. Communication dependencies are indexed by logical
storage and verified backing ranges. Missing proof remains a conservative
conflict when either operand can write.

Graph-owned factory and supported pointwise outputs use the common resource
program. Small tensors share page slabs with aligned byte offsets. Absolute
storage offsets on relocated graph buffers are rejected; a relative
`as_strided(..., storage_offset=None)` must remain inside its proven source span.
Borrowed outputs can be overwritten by the next call; clone values that need
independent contents. Escaped Tensor storages retain the actual native mapping
and backing owner after explicit program closure.

Functional ATen results without explicit output buffers remain framework-owned.
They appear in `plan.framework_requirements`, separate from managed requirements.
`plan.framework_budget_recipe(pool, participant=...)` creates a backing-only
pending-budget recipe for a caller-selected concrete pool. Reserve it without
acquiring backing; it reserves capacity and does not claim to place Torch malloc
pages. Actual framework allocations already reflected in OS free samples can
therefore be conservatively counted again while this lease remains live.
During prepared-model admission, synchronous serial replays contribute the
single-invocation peak of call-local framework temporaries across the replay
interval. Linked, retained and escaping allocations keep their model-wide
lifetimes. Transport and deferred actions keep the conservative envelopes.

When an installed CPU arena and a complete metadata phase timeline are both
available, a prepared invocation reserves framework capacity on entry to each
phase and to the intervening unscoped windows. Each reservation covers
allocations that can be created in that window. Storage carried from earlier
windows keeps its physical charge until its last owner dies. On exit, unused
pending credit is returned and idle arena ranges can be reclaimed under
pressure. Different ranks can follow different phase sequences. The runtime
charges all currently active windows against the same capacity ledger, with
the application's synchronization governing their overlap. An application may
declare common phase checkpoints that the whole cohort enters in the same
order. At each checkpoint, ranks rendezvous after returning earlier pending
credit and agree on admission before starting communication for the new phase.
Without a complete timeline or a redeeming allocator, preparation reserves
the conservative whole-invocation budget.

Cold distributed preparation must also close transport capacity before graph
admission. `PreparedProgram.planned_placement(...)` inspects the offset-only
proposal without claiming resident pages; `placement(...)` describes materialized
backing. `TorchGraphPlan.configure_communication_placements(...)` selects routes
from the proposal, and `vecops.graph.provision_communication_capacity(plans)`
provisions each distinct stopped transport provider collectively. A no-growth
fixed point is retained with `finalize_communication_contract()` before final
compilation. `GraphMemoryCompiler.prepare_model` coordinates this ordering with
`configure_resources`, `probe_resources`, `finalize_resources` and
`preparation_consensus` callbacks. A no-growth probe closes the transport
contract while successful graph grants stay held. A growing finalizer requires
withdrawal at a barrier and admission against a fresh budget. The compiler can
reuse the previous offsets when the linked model is unchanged and the native
estimate confirms feasibility under that budget. A finalizer without a probe
must be treated as potentially allocating. Fatal failure refunds the local grant;
see `docs/WorkspacePlanning.md` for the complete sequence.

`vecops.graph.GraphMemoryPreparation` coordinates this sequence for a caller
that already owns a `GraphMemoryCompiler`, lowered plans and program calls.
Pass the permitted working pools, consumer IDs and live cohort when applicable.
`admit()` returns the shared `PreparedProgram`. `materialize(program)` binds its
storage and collective workspaces before callers compile or replay their plans.
After closing the executables, close the `PreparedProgram` to release its roots.

Pass `vecops.distributed.native_operators(group)` directly to a standalone
graph compile when every member of `group` compiles together. The returned
mapping declares the cold preparation cohort in addition to keeping native
operator owners alive. A prepared model verifies the sequence of graphs
declared world-wide with its existing model cohort. Per-graph votes use the
declared group. Ranks may have different local-only graphs.

Resident publications within the declared cohort agree their ordered readiness
decisions as a batch. Providers outside that cohort retain their own rendezvous.
Physical operand proofs are checked locally before the cohort votes on executable
binding. An unsuccessful vote prevents the executable from being returned.
Discovery records the byte-transfer artifact as a build dependency for captured
publication plans, so a model can prepare it with its other source kernels.
Cold votes identify the binding phase within the communicator's ordered
generations. All participants reject when a local lease/effect validation or
final executable binding fails. The compiler checks concrete alias ranges
before entering any provider's final alias vote. Replay does not vote. The
caller remains responsible for matching collective preparation order and for
having all members reach the declared stages.

Each compilation freezes its budget scalars and reuses only exact placement and
cost-query results within that attempt. A fresh admission snapshot rebuilds
those caches. Final runtime estimates report capacity shortfalls by group, pool
or shared constraint, including exact requested and available byte counts; the
planner retains these scalar facts in a capacity error for auditing.
Group and constraint shortfalls compare newly required backing after cache reuse;
pool shortfalls compare total requested bytes. The available count is the one
used by that estimate, rather than a later snapshot.

During `prepare_model`, a typed group shortfall can also teach a temporary
fresh-allocation margin equal to the observed physical sample loss. Learning
requires the identical complete accounting fingerprint, including epoch, and
untruncated pool allowances. Already proved margins are retained per connected
capacity-group/pool/overlapping-constraint component. An unrelated resource
change or global epoch advance does not clear that margin; a changed balance,
cache, pool quota or membership within its component does. An incomplete closure
with an unavailable group or constraint also requires an unchanged epoch.
Endpoint equality across an epoch change never teaches a new typed loss, since
it cannot exclude a temporary peer grant. Idle cache remains available, public
snapshots and runtime limits stay unchanged, and all temporary
policy state is restored on success or failure. Once a typed physical rejection
establishes that observation, every untruncated group's measured decline across
the same-accounting snapshots can contribute its own maximum margin. No margin
is summed across samples or copied between groups. One compiler instance
prepares one model at a time. Compact fallback releases the preferred failure's
traceback and layout metadata before compiling its replacement.

After a terminal native or framework capacity rejection, an explicit graph
preparation cohort reports the stage, the original error and its global
rank. When several participants rejected, it selects the lowest communicator
rank with a concrete error. The participants exchange this diagnostic after
the terminal vote. Local callers and custom boolean-only consensus retain
their existing exception behavior.

A known unaccepted shared physical-free reserve failure carries primitive
evidence from its last actual snapshot. `prepare_model` can learn its sample
loss after a local-grant rollback advances epoch, provided compilation, reserve
and current snapshots have identical complete nonphysical accounting. This
exception does not waive changed peer balances, alias-pool quotas or overlapping
constraints. The helper preserves its `RuntimeError` category and message,
retains no native snapshot or original exception context, and does not itself
retry a capacity rejection.

The thin Torch-only executor is compiled at the first executable capture against the installed Torch
version and C++ ABI. It does not link a second OpenMP runtime or an SDK library.
The shared Torch runtime uses `CXX` and the usual `VECOPS_CACHE_DIR`. C++ source,
compiler/version, Torch/ABI and include/library paths form the cache identity;
interprocess locking protects cache construction. First-use native module build,
graph capture, graph lowering and steady replay costs should be measured
separately.

### Resource-graph memory planning

`vecops.planner` consumes framework-neutral storage requirements and the public
C++ memory query interface. Agents, pools, capacity groups and transfer methods
have opaque identities. The same algorithm supports any number of memory pools;
no CPU hierarchy or fixed tier count appears in its policy data structures.

```python
from vecops import memory, planner

runtime = memory.default_runtime()
view = runtime.view()
consumers = tuple(agent.id for agent in view.graph.agents
                  if agent.id in view.executable_agents
                  and 'host_load_store' in agent.capabilities)
plan = capture.prepare_torch(native_pointwise=True, borrow_outputs=True)
requirements = plan.memory_requirements(consumers=consumers)
compiler = planner.GraphMemoryCompiler(runtime, view, runtime.snapshot(view))
program = compiler.compile(requirements)
prepared = program.prepare(runtime, view)        # virtual addresses only
prepared.materialize(external=external_tensors)  # admit roots and map pages
replay = plan.compile(runtime=runtime, memory_program=prepared)
```

Materialization uses `planner.reserve_recipe_latest(runtime, view, recipe)`:
each admission attempt takes a fresh capacity snapshot. Only an explicitly
rejected stale epoch is retried, up to 64 attempts; capacity, permission and
validation errors propagate immediately. Callers reserving framework-only
budget recipes can use the same helper without acquiring physical backing.

The runtime contract reads the static group limits directly. Creating a
cache identity does not require a shared capacity transaction. A cache hit
still requires fresh placement admission.

For a framework allocator whose actual policy permits several pools, use
`lease, recipe = planner.reserve_budget_latest(runtime, view, byte_count,
pool_order, native_module=None, attempts=3, arena=None)`. With an arena,
`runtime.reserve_arena_budget` pins eligible cached ranges in pool order
before requesting new capacity. The returned lease owns both the ranges
and the additional page credit through activation or cancellation. Shared
admission places the fresh demand and commits it against the same sample,
without a Python retry loop. Activation returns the held ranges to their
arena and allows its subsequent growth to redeem the credit once.

Without an arena, the exact uint64 byte count is reserved without physical
backing or virtual mappings. Each attempt (one to three) rebuilds
the recipe from a fresh snapshot, greedily using the caller's ordered opaque
pool IDs and rounding each share up to its pool page quantum. The returned
recipe records the full charge, which may exceed `byte_count`. Alias pools
share one capacity-group balance; physical free, hard/shared headroom and every
overlapping constraint remain binding. Managed idle cache is not malloc capacity.
Only explicit unaccepted stale/capacity rejections allow bounded replanning;
permission, invalid-recipe and uncertain-commit errors propagate. Insufficient
ordered packing fails without a reservation and does not establish global
infeasibility under other pool orders. This helper neither selects a hardware
domain nor forces framework malloc placement: callers must prove that all
listed pools belong to the allocator's actual permitted domain and retain the
lease for the budget's lifetime. The static `reserve_recipe_latest` contract is
unchanged.

Requirements collapse tensor aliases into storage identities. Placement uses
runtime-authorized mapping capabilities and measured/reference cost facts;
unknown costs retain an explicit conservative flag. Pool capacity, unique
physical capacity groups and overlapping domain caps all constrain admission.
Integer-offset packing reuses only compatible placements with nonoverlapping
lifetimes. Weighted page patterns retain their stripe phase; exported and
independently mapped buffers receive exclusive page envelopes.

For an explicitly exported, read-only buffer, `BufferRequirement.shared_stripe_bytes`
opts into automatic striping alongside whole-buffer single-pool candidates. Declare
the eligible `allowed_pools`, executable `consumers`, full-buffer read traffic,
`sharing_contract`, and `export_to`. The named participant must be the producer.
The planner compares the modeled access cost of even and capacity-weighted stripes
with the whole-buffer choices. It uses distinct physical capacity groups in one
address space and accounts for each group's limits and overlapping caps. The stripe
size is a minimum and can grow to meet the backend page quantum or bound mapping
metadata. Use an explicit `PlacementPlan` to require a fixed stripe cycle. The
recipe represents one shared allocation; publishing it and retiring peer mappings
follow the declared sharing protocol. A publication planner can supply
`shared_read_cost(requirement, placement)` using joint reader facts. A cost model
can inspect remote readers without adding those readers to the runtime grant.
The estimate describes the declared access traffic and requires workload calibration.

`compile_model(programs, calls, serialized=True)` jointly compiles multiple graph
calls. `ProgramCall.bindings` links local storage identities to model identities,
including producer outputs, consumer inputs and retained state. Transient peaks
share roots across proven serialized calls. Retained native workspace remains
live throughout the model program. The caller specifies consumers and output
retention; these are scheduling facts rather than memory-model hierarchy rules.

`planner.audit_plan(program)` reports offset-only bindings, roots, initialization
copies and group charges. `program.dumps()` emits canonical TOML without process
addresses or handles. The command-line entry point accepts a captured graph,
resource hardware/policy files and optional opaque pool/agent selections:

```sh
python -m vecops.planner model.graph.json --hardware machine.toml \
  --policy memory-policy.toml --output model.memory.toml
```

Use ordinary `torch.empty`, `torch.empty_like` and `tensor.contiguous()` in
captured code. Their ATen dispatcher operations and storage lifetimes remain
visible to the graph and are bound by the prepared resource program. Eager
resource-backed allocation uses `memory.Pool`.

## Framework registration

Compiled templates select NumPy execution or Torch dispatcher registration
from their tensor arguments. The first Torch registration builds the shared
C++ adapter against the active Torch installation. `T.compile_pending()`
registers the pending operators and can warm this adapter before execution.
It returns one when it builds the adapter and zero when it reuses an existing
adapter or has no pending work.
Kernel specialization requests use `vecops.compile_batch` or `vecops.precompile`.

Each operator has its own schema and registration record. The schema marks
output/inout tensors mutable, and the Python callable returns the original
output objects. CPU and Meta implementations consume dispatcher arguments
according to the registered schema. The CPU adapter borrows tensor metadata
and storage and builds a VecOps ABI call frame. Meta dispatch preserves
the output contract without inspecting storage.

`CompiledKernel.explicit_torch_function()` accepts positional explicit outputs
and bound specialization values. After eager execution or precompile has
registered the operator, `explicit_torch_binding()` returns its raw Torch
overload and positional specialization tuple. Native graph replay takes the
execution provider and parameter descriptor from this registration during
preparation, then invokes its prepared VecOps plan at runtime.

Use `T.invoke_torch(factory, specializations, arguments)` when the invocation
must select the current specialization. An eager hit reuses the bound callable.
`T.torch_tensor_specializations(arguments)` supplies concrete shape, element
strides and dtype for factories that specialize on native tensor layouts.
Pass `tensor_specializations=True` to `T.invoke_torch` to prepend those fields
to the factory arguments automatically. The eager JIT reuses its most recent
binding for ordinary strided CPU tensors when their shape, strides, dtype,
device, gradient and inference metadata still match. It retains neither input
tensors nor their storage. Tensor subclasses, other layouts and traced calls
use the regular specialization flow. Torch dispatch sees the original tensor
arguments in every case.
For TorchDynamo capture, the factory must already have a prepared Torch
registration. The capture adapter installs a guard for the calling session,
vector state and watched factory bindings. This path is exercised with PyTorch
2.9.0 and the 920f-lx PyTorch 2.14 build. If the installed Dynamo lacks the
required guard support, tracing raises
an error. A cleared factory or changed binding must prepare the replacement
registration before its trace can run.

The adapter is an ordinary shared library compiled with `CXX` and cached
under `VECOPS_CACHE_DIR` by Torch installation, C++ toolchain, OpenMP runtime
and bridge sources. Independent processes share the artifact via a file lock
and atomic publication. A new Torch installation selects a new compatible
artifact. Cache-only mode loads an existing artifact without building.

For workloads dominated by many short vecops parallel regions, set
`VECOPS_THREAD_POOL=native` to route Torch adapter calls through vecops' single
process-local persistent pool instead of `at::parallel_for`. Its size defaults
to `torch.get_num_threads()` and may be fixed with `VECOPS_NUM_THREADS`.
On Linux, `VECOPS_THREAD_POOL_CPU_LIST` may provide an explicit comma/range CPU
list for worker pinning; this is useful when the submitting OpenMP thread is
already pinned to one CPU but the native pool should span the rank's full mask.
`VECOPS_THREAD_POOL_SPIN_COUNT` sets the bounded worker spin before parking.
It does not configure barriers inside a joined native team. Those actively
spin by default; `VECOPS_THREAD_POOL_TEAM_SPIN_COUNT=2048` restores short
spinning followed by parking (`0` parks immediately, `4294967295` is the
active default). Set it before pool creation. Leaving the joined team returns
workers to the bounded idle-wait policy; their OS threads remain persistent.
`VECOPS_THREAD_POOL` selects `torch`, `torch-resident`, or `native` for
registered Torch operators. The default is `torch`.

The shared adapter builds its `VecopsValue` and specialization arrays in
small buffers with inline storage. Tensor size and stride pointers refer directly to
the synchronous ATen arguments instead of being copied into temporary vectors.
The native extension also caches exact, successfully resolved invocations per
thread, so steady-state calls bypass handle-registry locking, schema binding,
provider lookup, and workspace revalidation. Calls with different metadata or
explicit specializations automatically take the slow path and populate a new
entry.

NumPy arrays use the compiled template directly, with caller-owned or
automatically allocated outputs according to `out_idx`.

## Memory resources and eager pools

When `VECOPS_BUILD_MEMORY` is enabled, `vecops.memory.Runtime` owns the C++
resource graph, capacity authority, arenas, mappings and completion service.
`Runtime.open(hardware_file, policy_file=...)` binds a machine-independent TOML
template to current backend inventory and process grants. `Runtime.discover()`
provides a generic Linux CPU topology when no template is selected.
Paths and `sdk:<filename>.toml` select the same installed hardware parser.
`read_hardware_template()` resolves the declared same-directory fragments.
`configuration_identity()` hashes the effective hardware, policy and calibration
separately. Moving unchanged configuration to another directory preserves its
identity. `inspect_linux_placement()` binds physical roles and validates the
process grant before opening a ledger or allocating arenas.

An application can set `LinuxRuntimeOptions.allowed_numa` to narrow the Linux
allocation grant further. `home_numa` and `region_numa` select ordinary targets
independently of the CPU execution grant. A pool outside that region enters the
borrow candidates only when the caller includes its NUMA ID in `borrow_numa`
and the machine configuration declares the pool borrowable. Authorized imports
retain their distinct access grant. Ordinary framework budgets also respect the
active Linux memory policy and exclude borrowed and non-ordinary pools.

`worker_buffer_alignment(access_alignment)` returns the native planner's alignment
for independently written worker slots. Round each worker's slot size to this
value when calculating capacity for simultaneous slots. The input must be a
positive power of two. The platform's isolation quantum can increase the result.

`Runtime.policy_configured` reports whether the runtime was opened with an
application policy file. A policy can set `[arena].group_min_free_fraction`
to exclude free physical headroom independently in each capacity group of its
configured domains. For example, `0.10` keeps 10% of each group's capacity
outside new backing admission. The shared authority subtracts outstanding
reservations from the remaining physical headroom. When a finite memory
controller limit is observable, the existing local or shared transaction also
bounds new ordinary pages by the kernel's current usage and the hierarchy's
unbacked reservations. Kernel usage already includes committed pages. Unlimited
or unreadable limits supply no bound, and HugeTLB uses its own kernel accounting.
An arena exposes its
authorized pools in fallback order through `allowed_pools`; a request can
prefer one of them and restrict its candidates. `[arena].allow_domain_fallback`
defaults to true. `Pool.allocation_pools()` exposes the effective candidate
order, and a request may disable fallback. An existing eligible range takes
precedence over growing backing in any candidate pool.
`Pool.empty(..., allow_split=True)` can also assemble cached ranges into one
contiguous virtual range before admitting additional pages.
`Runtime.pool_for()` resolves the arena for a preferred pool.
Runtime-managed backing caches participate in the same capacity accounting.
Only application-registered arenas participate in configured pool selection.

`vecops.memory.torch.install_cpu_allocator(runtime, preferred_pool=...)` installs
the process-wide Torch CPU Storage allocator built with
`VECOPS_BUILD_TORCH_RUNTIME`. Call it once in the inference worker after
forking and before constructing tensors. The allocator shares runtime capacity
with prepared programs and native workspaces. Small tensors occupy aligned
slices in the same mapped pages as other arena allocations. Existing Storage,
borrowed memory and pinned or device allocation retain their owner contracts.
With automatic placement, the installed arena explicitly binds its backing
within the Runtime's authorized host pools. Prepared programs reserve capacity
from the installed arena's exact pool set. The kernel task policy still governs
unmanaged allocations, and explicit single-pool scopes also constrain the arena.

`Pool.trim()` drops idle mappings and punches eligible backing pages. A live
Tensor, exported backing or pending completion pins its range. Compatible
private allocations grow one sparse file and reuse its holes while other
ranges remain live. The kernel page size is tracked separately from the
logical allocation quantum.

Linux shared ranges publish an opaque same-host handle. An importer takes a
kernel lease before opening the data descriptor and retains the lease through
its final mapping. Withdrawal closes the publication to new importers. Peers
that already imported the range can finish using it. Their leases also retain
the range's share of the runtime capacity grant. A runtime can reclaim credit
from a dead publisher once the kernel confirms that no holder remains.

The capacity authority grants credits per resource group. Local backing
allocations consume those credits and update the group's live and pending
bytes without a capacity-file transaction per backing. Explicit graph plans
reserve all declared groups together against their plan epoch. Linux HugeTLB
and ordinary memory have independent physical admission. A transport can
declare the alignment of its mapping boundaries to admit a shared range on
HugeTLB pages while preserving the logical mapping quantum. Imports validate
the committed physical page size before mapping the range.

```python
from vecops import memory
runtime = memory.Runtime.open('machine.toml', policy_file='memory-policy.toml')
pool = memory.Pool.create(runtime, 'working-domain', allowed_pools=['chosen-pool'],
    hard_limit=0.8, grow_by_bytes=16 << 20)
with memory.use_runtime(runtime):
    tensor = pool.empty((1024, 1024), dtype=torch.float32)
```

Domain and pool names come from the configured resource graph. Arena caches
retain already charged roots, and suballocations do not reenter global capacity
admission. Tensor storage and aliases keep their native allocation alive.
`Runtime.contract()` returns immutable resource/grant/policy facts for prepared
artifact guards, excluding addresses, current free capacity and epochs.
During a model preparation, storage IDs and call lifetimes are linked once.
Resource-growth and admission retries use the same linked model with freshly
validated placement and capacity budgets.
Configuring a graph plan's communication placement returns the storage IDs
consulted by its transport providers, so applications can keep those
placements valid until the plan is bound and executed.
See [Memory](Memory.md) for C++ ownership, sharing and mapping contracts.

## Kernel inspection, diagnostics and profiling

`T.template`, `T.compile` and `T.jit` objects expose `get_kernel_source()`,
`get_host_source()`, `get_ir(stage)`, `get_pass_report()`, `explain(topic)`,
`get_cache_info()`, `get_build_report()`, `get_assembly(specialization)` and
`export_debug(directory)`. `T.lower(template, target="AVX512")` elaborates and
optimizes without native compilation. Template getters describe the latest
lowering/compilation; factory getters describe its latest returned callable.
Python forwarding functions retain their identity and expose child reports
when they allow attributes. IR text and diagnostic schemas are visualization
interfaces, **not cross-version-stable serialization**. Missing IR/artifacts
return `T.debug.Unavailable(reason)` rather than silently substituting another
kernel. Source-backed C++ templates do not acquire fictitious DSL IR.

```python
lowered = T.lower(kernel, debug=T.DebugOptions(trace="changed"))
print(lowered.get_ir("vector"))
compiled = T.compile(kernel, out_idx=-1, compiler=compiler,
                     debug=T.DebugOptions(memory=True, timeline=True))
compiled.compile_for(A)              # prepare; no execution
print(compiled.get_kernel_source())
print(compiled.analyze(A))           # metadata only; no output allocation
print(compiled.get_layout(A))
timings = compiled.profile(A, mode="native", warmup=10, repeat=100,
                           trace=True, memory=True)
timings.export_trace("trace.json")   # Chrome/Perfetto JSON
compiled.export_debug("empty-debug-directory")
```

`DebugOptions(trace="off"|"changed"|"all", passes=(...))` controls immutable
before/after pass snapshots and textual diffs. Pass durations exclude snapshot
formatting. Source positions refer to captured Python expressions/statements;
rewritten nodes may not retain an exact original location. Failed lowering or
compilation attaches available evidence as `exception.debug_info`.

`analyze()` reports affinity/quota/executor capacity, grid worker coverage and
equal-cost wave efficiency, scratch/layout plans and IR vector/mask liveness.
These are **CPU estimates, not GPU-style hardware occupancy**. Runtime guards,
external/nested executors, data-dependent bounds, address registers and native
compiler temporaries can change the answer. `analyze_assembly()` counts whole
object call/stack sites, not exact hot-loop spills; optional `T.debug.llvm_mca`
accepts caller-selected assembly and reports unavailability without that tool.

Profiling explicitly executes and mutates outputs. Compilation/preparation is
outside timed samples; `mode="python"` includes binding/output allocation and
`mode="native"` prebinds NumPy ABI arguments (Torch uses its native bridge).
Both retain provider dispatch, and neither claims pure instruction timing.

Native compiler regression benchmarks warm their compared callbacks in round-robin
order for at least 100 ms after establishing CPU affinity, first-touch buffers and
the grid thread budget. Results record the warmup duration and invocation rounds.
This lets an idle powersave CPU reach its working performance state without
changing the system governor. Calibration and timed samples follow the warmup;
source, numerical and allocation checks remain outside those samples.
`benchmarks/dsl_compiler_lowering.py` measures dot and matmul source lowering
from fresh template IR. It records elapsed time and generated-source hashes.
Use the same target capability snapshot and CPU affinity when comparing results.
Reports include frequency/governor/affinity without changing them. Memory
instrumentation records DSL scratch allocation/release plus existing workspace
sites; timeline instrumentation records kernel/grid-program regions. IDs are
anonymous, contents and raw allocation addresses are not exported. This does
not instrument all process allocations, packing phases or barrier waits.
Instrumentation is opt-in at compilation, with no observer calls inside normal
un-instrumented vector loops. Traces must not be interpreted as uninstrumented
performance measurements.

`compiled.interpret(...)` provides a checked sequential NumPy reference for
the supported frontend subset. NumPy BF16 arrays work when a dtype extension
such as `ml_dtypes` has registered the type. Pass those arrays directly when
checking BF16 code. Unsupported hardware/atomic/collective
operations raise `UnsupportedInterpretation`; this is not an ISA emulator or
a promise of bitwise identity. `T.debug.compare(actual, expected)` reports
absolute/relative errors, same-dtype floating ULPs, NaN/Inf counts and the first
mismatch. `T.debug.minimize(candidates, fails, max_attempts=...)` performs bounded
subsequence delta debugging using an explicit deterministic failure oracle;
budget exhaustion never claims a proven minimal result. Neither helper rewrites
source or runs arbitrary kernels without the caller requesting execution.
Debug export requires an empty directory, omits full command arguments unless
`include_commands=True`, and never dumps tensors or the complete environment.

### Compile-time and runtime print

`T.static_print` executes during elaboration. `T.print` emits a runtime effect;
an unshadowed Python builtin `print` inside a template is its alias. Both accept
`sep=" "`, `end="\n"`, `file=None`, `flush=False`, `buffer_size=1024` and
`truncation=" ... (trunc)"`. `sep/end=None` select Python defaults, and `file`
must be `None`, `T.stdout` or `T.stderr`, not a captured Python file object.
Text/format specifications, buffer size and truncation marker are compile-time
values; runtime `flush` may be a boolean scalar. F-strings accept scalar fields
with constant C++20 format specifications and default/`!s` conversion; `!r` and
`!a` are rejected. To keep the path allocation-free, precision is capped at 64,
locale/debug-escape formats are rejected, and numeric fill characters must be
ASCII. Float formatting uses a bounded `to_chars`-based custom formatter within
the same `format_to` pipeline, avoiding libstdc++'s large-fixed-value temporary
string fallback. Immutable tuples, scalars, masks, tiles and vectors can be
printed. Tile/vector displays are bounded by `DebugOptions(max_print_elements=16)`.

```python
T.print(f"sum={total:.3f}", file=T.stderr, flush=True,
        buffer_size=1024, truncation="[cut]")
```

Capacity is measured in **UTF-8 bytes**. Marker bytes are always reserved:
`buffer_size=1024, truncation="[cut]"` permits 1019 body bytes, including
separators and `end`. No terminating zero is required. If the body exceeds that
capacity, a complete UTF-8 prefix followed by the marker is emitted; the final
newline may therefore be truncated too. An empty marker reserves zero bytes;
a marker equal to buffer capacity leaves no body room. `buffer_size` must be
an integer in `[1, 1048576]`, and the marker must fit it.

Runtime lowering always uses `std::format_to` directly into a fixed stack byte
buffer, followed by one synchronized C-stream sink write. It never constructs
an intermediate `std::string` and does not select a separate `<print>` path.
The stream lock is shared across threads and generated DSOs. Each invocation
is atomic relative to other users of that C stream, not across processes or
separate file descriptors. Separate `end=""` invocations are separate records;
there is no deterministic worker ordering or computation-memory barrier.
`DebugOptions(prints=False)` strips runtime prints before optimization, but does
not suppress explicitly requested compile-time `static_print` effects.

#### ARM toolchains with an older C++ standard library

The CPU print implementation requires C++20 `std::format_to`; selecting a
recent Clang alone does not provide a recent C++ standard library. For example,
the target cluster's BiSheng Clang can otherwise select GCC 10 headers without
`<format>`. Do not replace the bounded-buffer print path with an allocating or
`printf` fallback to work around that toolchain mismatch.

For scheduled ARM validation, `benchmarks/arm_job_env.sh` verifies a pinned,
project-private GCC 14 header bundle and durable runtime libraries, runs actual
Clang syntax/link/execution probes, and exports a job-scoped environment. Source
it after activating `af3`, **before starting Python**: NumPy or Torch can select
an older `libgcc_s`/`libstdc++` before vecops is imported, and changing library
search paths after that load does not replace those mapped libraries. The
helper does not modify the conda environment, shell startup files or global
compiler configuration. Its inputs and resulting runtime identities are
recorded in the job manifest and participate in compiler/cache identity.

LLVM 19 can also reject a scalar-conditioned scalable BF16 selection with
`Cannot select ... nxv8bf16 ... select_cc`. Upstream
[LLVM #128881](https://github.com/llvm/llvm-project/pull/128881) adds the missing
selection legalization. For the affected ARM transpose validation, both frozen
DSL versions and the C++ reference use the same LLVM 19 `-O3` configuration
with `-mllvm=-two-entry-phi-node-folding-threshold=0` and
`-mllvm=-phi-node-folding-threshold=0`; these are recorded compiler-workaround
options, not a global optimization default or a general cure for BF16 errors.
Keep the actual compiler, wrapper contents and options in the native identity.
LLVM 21 is not a drop-in replacement for the current base-SVE predicate-tuple
bridge: [LLVM #108008](https://github.com/llvm/llvm-project/pull/108008) changed
tuple IR representation, while that bridge binds the LLVM 19 vector intrinsics
directly. Its compatibility must be established separately before upgrading.

The helper requires the explicit bundle/runtime paths and SHA-256 values listed
in its usage error. Temporary headers are extracted under an owner-only `0700`
job directory; runtime DSOs use durable project paths so compiled artifacts do
not depend on a deleted temporary runtime. This is a validation/deployment
environment helper, not an automatic Python-import-time toolchain upgrade.

`benchmarks/dsl_arm_validate.py` scopes implicit compiler, build and Torch
bridge caches to a fresh `*-cache` sibling of its pytest basetemp. It overrides
inherited `VECOPS_CACHE_DIR` and `VECOPS_BUILD_DIR`
for that invocation and restores them on exit, including failure. This keeps
an application's home cache out of a private `/tmp`/`/dev/shm` validation run.
Cache contents are retained for debugging; an existing sibling is rejected
rather than reused or overwritten. Explicit per-test `Compiler` paths are
unchanged. The selected paths are recorded in validation provenance.

### Content-addressed cache invalidation

Artifact keys now include source/include/dependency content, generated C++,
Python/DSL/SDK/native-extension implementation, registered pass/fold callbacks,
target/cost environment, compiler tools, standard-library headers/runtime
libraries and compile/link policy. Source-backed kernels use the same mechanism;
manually incrementing `-v2/-v6` recipe labels is unnecessary. Explicit
`T.template(..., dependencies=(...))` / `Operator(..., dependencies=(...))`
cover external macro-generated includes outside declared include directories.
Custom opaque native/plugin state must provide `__vecops_cache_token__` or its
identity is deliberately non-cacheable. Directory inventories also detect new
shadowing headers. Python identities read file contents and sorted directory
inventories on every check. Filesystem notifications and size/mtime do not
authorize content reuse: shared mappings, external hard links and ancestor
rebinding can escape directory notifications. A tree scan validates each
directory before scanning its entries, without repeating the same ancestor
resolution for every header; each leaf is still checked and read afresh.
Cold compilation validates its
inputs before and after the build. These reads do not provide an atomic
snapshot of a concurrently changing filesystem. Complete matching toolchain
attestations are read directly. A writer rechecks the record under the lock
before an atomic publication. The shared Torch adapter and each native artifact have their own publication lock.

Default DSL compilations can reuse the generated-source receipt across
processes for the same canonical template, output indices, target, vector
state, and compiler implementation. Explicit debug, pipeline, pass options
and external pass callbacks use a fresh lowering. The `lowering_hit` field
from `get_cache_info()` reports source reuse. The `core_hit` field records
reuse of the live compiled core.

Relative include paths and the include environment are anchored at the
`Compiler` creation directory, including nonempty path lists' empty components
such as a trailing `CPATH` separator. Incidental outputs under this implicit
cwd root do not become toolchain dependencies: resolved include contents and
shadow selection remain tracked. Explicit include-directory inventories retain
their conservative behavior. Quoted includes search the including file's
directory first; angle includes do not. Macro-generated includes should use
declared dependencies or explicit include-directory inventories.

On Linux AArch64, the **current calling thread's** SVE VL and SME SVL are
independent compilation inputs, queried through the OS rather than assumed
from a CPU model or maximum supported width. Factory, lowering, artifact and
batch keys include both lengths. Generated kernels use captured constant lane
counts while retaining sizeless vector representations, including when VL and
SVL differ. Changing either length requires obtaining a kernel again through
`T.jit`/`T.compile`; invoking an older compiled object reports a length mismatch
instead of executing with incompatible geometry. `T.grid`/resident-team workers
temporarily match the caller's lengths and restore their original state afterward.
`Compiler.snapshot()` freezes this state and compiler policy for pending
source/DSL compilations on every platform; its environment dictionary is copied.
The original `Compiler` remains reusable by threads with different settings.
Factory lookup separately checks that original compiler's current policy, so
changing flags or build policy produces a new specialization without changing
an already returned kernel. Snapshot calls are idempotent; build-event storage
is shared for inspection. This prepared-kernel contract does not make an
already obtained raw native compiler/backend follow later policy mutations.
Standalone dry/cross lowering with an explicit non-Native target does not probe
the build host for vector geometry. Pass an explicit `_vector_state` snapshot
for geometry-specific inspection; the normal compile driver supplies one.

Source-parsed hardware library recipes can specialize integer loop metadata
using that captured streaming length. Full-tile branch facts refine only their
own induction domains; tails and sibling/successor blocks retain their bounds.
Integer interval and clamp proofs memoize shared expression DAGs only within one
query. Cache keys retain expression and endpoint identities, lexical bound order,
ordered-simplification mode, and operation-catalog identity; nested catalog
changes use separate caches. Exceptions release the query state and parallel
lowerings have isolated contexts. Facts do not survive into another query.
Constant-shape packing binds shape metadata before instruction printing, while
signed runtime pitches, alias snapshots, capacity checks and storage-bit
semantics remain intact. Unknown SVL retains native length queries. These
optimizations do not change the current experimental status of the complete
SME packing driver or promise universal performance parity.

SME's centralized `sme_const_half_transpose` policy selects a bounded paired
input/output schedule for simple FP32-memory/FP32-compute to FP16 transposes
with known nonzero signed pitches. It derives the row/column count from the
captured SVL; at most sixteen compute lanes bound code size and liveness,
not the hardware's vector width. Actual complete-tile guards precede unmasked
loads. Tails, overlap snapshots, unsupported strides, converting inputs and
other dtype families retain their existing paths. A cost profile cannot supply
missing SVL or enable SME on another code-generation target.

The policy can be disabled with a cost-profile override of integer `0` (only
exact integers `0`/`1` are accepted). Diagnostic pass options
`cpu_transpose_sme_const_half_output` and
`cpu_transpose_sme_const_half_full_input` are strict booleans and override the
policy independently. Setting only the output option to `False` also disables
the implicit full-input schedule; explicit input `True` can still isolate that
schedule for inspection. These compiler-tuning interfaces are not portable
DSL semantics or a guarantee of performance parity for all transposes.

Decorator lookup invalidates stale dependencies; **already returned/prepared
kernel objects are immutable snapshots**, so hot execution does not read files
or unexpectedly rebuild. Cold builds validate inputs before and after building
and refuse publication if inputs changed concurrently. Disk artifacts validate
the complete identity manifest, not merely a short directory hash. Torch runtime
keys also attest Torch headers and libraries and, when building on demand, the
interpreter's Python development headers and SOABI. Installed and on-demand
Torch runtimes provide the same CPU tensor metadata guard. Reinstall an older
optional Torch SDK runtime whose receipt lacks tensor metadata ABI v1. A
regular VecOps package builds the Torch runtime on the first applicable Torch
call. Native and NumPy execution use the standalone VecOps runtime. Builds
publish staged artifacts atomically after validation. Cache-only bridge loading
uses an existing unambiguous attestation and creates no build directory or
compiler processes.

### Source-parsed register algorithms

Native register transforms accept numeric tiles or explicit vectors.
`T.mul_lohi(a, b)` returns the low and high halves of one exact integer
product per lane. `T.sincos(x, accuracy="strict")` and
`T.sincospi(x, accuracy="strict")` return sine and cosine of an angle in
radians and units of π, respectively. Both accept the same static input
`assume=` facts as the unary trigonometric functions, and
`preserve_subnormals=True` for BF16. Tuple results share a native invocation
whenever their consumers share a vector traversal. Independent traversals can
recompute pure results, including when aliased destinations require separate
memory passes.

CPU vector lowering also pairs separate sine and cosine expressions over the
same FP32 or FP64 operand when a single traversal shares their accuracy,
principal-interval assumption, mask, and inactive value. General-range and
tangent expressions retain their own range-reduction and repair rules.

`T.threefry2(x0, x1, k0, k1)`, `T.threefry4(x0, x1, x2, x3, k0, k1, k2, k3)`,
`T.philox2(x0, x1, k)` and `T.philox4(x0, x1, x2, x3, k0, k1)` return
immutable tuples of UInt32 or UInt64 values. They are deterministic and never
mutate their arguments. `T.uniform_closed_open(bits, dtype=...)`,
`T.uniform_open(bits, dtype=...)`, `T.gaussian_inverse_cdf(bits, dtype=...)`
and `T.box_muller(radial_bits, angular_bits, dtype=...)` keep the input lane
count while producing the requested floating element type, which defaults to
FP32. The Gaussian transforms accept `accuracy="strict" | "fast" | "estimate"`.

`T.random.uniform_pair(block, stream, key0, key1, dtype=T.float32)` produces
the two uniforms from one Threefry2x64 block. `T.random.uniform_at(index,
stream, key0, key1, dtype=T.float32)` uses `index // 2` as the block and
selects its output by `index % 2`. Both accept `open_interval=True` for
strictly interior samples. Encode the logical invocation in the key words
and the logical position in the counter words. Use global coordinates so a
change in worker count, vector width or sharding leaves the stream intact.

`T.aes.enc_round`, `enc_last`, `dec_round`, `dec_last`, `mix_columns` and
`inv_mix_columns` operate on independent 16-byte groups along the last axis
of UInt8 computation values in ordinary SIMD execution. The last extent
must be a multiple of 16.
Round keys have the same logical shape as the state. Round calls accept
`before_key=True` and, with that ordering, `shared_key=True` as a promise
that all blocks have the same round key. `T.aes.expand_key(raw_key)` expands
a rank-one 16-, 24-, or 32-byte key into a tuple of 16-byte encryption round
keys. `T.aes_counter(counter, round_keys)` takes 11, 13, or 15 such round
keys, including the initial XOR key. For counters with multiple blocks, each
round key operand must describe all corresponding blocks. These operations
use the native Vec interface and its numerical or bitwise contracts.

`T.bitcast(value, dtype)` reinterprets equal logical bytes, unlike numeric
`T.cast`. Equal element widths use an elementwise bit reinterpretation,
retaining scalar/tile shape and any clipped Vector prefix; this does not
require a complete register geometry. Different widths change logical lane
geometry and retain the complete-register constraints below. Numeric casts
may saturate and are not a substitute for signed/unsigned bit reinterpretation.
`T.lower_half`/`T.upper_half` select halves of a logical vector and
`T.concat` joins two equal-width vectors. Their names do not replace the
existing debugging function `T.lower`. `T.local_interleave_lower` and
`T.local_interleave_upper` interleave within complete 16-byte blocks;
`T.block_shuffle(a, b, order)` selects whole 16-byte blocks from concatenated
inputs. Fixed geometry requires a positive compile-time rank-one extent
(even for half selection), not necessarily a power of two. Complete scalable
register programs also preserve their original byte domain and power through
bitcast, half/concat and `T.interleave(a, b)`. Interleave returns alternating
elements from two complete same-dtype/same-extent registers, doubling length.
Arbitrary clipped/dynamic geometry remains diagnosed, not silently retagged;
block-shuffle orders still require fixed geometry.

`dtype.itemsize` and `T.static_log2(power_of_two)` provide compile-time
geometry. The logarithm requires a positive compile-time power of two.
`T.library.transpose_registers(tuple_of_vectors)` is an inspectable `T.func`
butterfly, returning one vector per output column. It accepts power-of-two
square or double-width geometry and numeric storage types, with no floating
point arithmetic or conversion hidden in its bit-level permutation.
`T.library.pack_interleave(tuple_of_vectors)` forms grouped-K dwords from
two 16-bit or four 8-bit streams using ordinary interleave/bitcast primitives.
Both fixed and scalable inputs are supported; no native length is guessed.

Automatic transpose and matrix-packing plans stage the same library helpers.
The backend shares one typed instruction printer; small closed register DAGs
use native instructions, while unsupported/large virtual geometries retain
an exact scalar-lane fallback. Fixed SVE placement uses its guaranteed prefix,
not a hardcoded 64-byte vector length. Every physical vector is individually
named. Register-transform stores preserve aliased inputs before permuting;
this also covers historical reads and in-place logical-vector fallbacks.

Structured control can carry a fixed-arity immutable tuple of scalar,
tile or vector values, including nested tuples. Assignment captures all
source values before updating any destination slot, so bank rotation and
swapping retain simultaneous semantics. Runtime arity/dtype/tag changes
are errors; view rebinding still requires explicit storage. This is a DSL
grouping only: native Vec/Mask values remain individually named variables,
never C++ arrays or tuple aggregates.

`T.sme.apply(helper, vector, ...)` evaluates a pure `T.func` selection or
conversion on region-local streaming vectors with identical active prefixes.
Casts, min/max, comparisons, bitwise logic and `where` are supported when
all vector intermediates fit the input compute word. Arithmetic, captured
memory/state reads, allocation, shape changes and widening remain outside
the owner. Scalar casts retain the ordinary public conversion contract;
chained selections retain the narrowed streaming tag geometry. The resulting
vector cannot escape its owner.

Raw SME memory/ZA slice moves accept `word_dtype=...` to select the ZA word
width independently of memory element type. For example, a contiguous byte
view can be transferred as packed `uint32` words without numeric conversion.
Only the complete-word prefix is transferred; a fractional last word is
untouched. Slice-index/capacity checks use the selected word geometry, and
never round a tail up into an out-of-bounds access. This supports library
grouped-K packing without embedding its algorithm in the instruction emitter.

`T.sme.mask(count, dtype="uint32")` constructs a region-local streaming
prefix predicate. `T.sme.read_hor/ver(tile, index, predicate, dtype=...)`
accepts it in place of the scalar active count; the optional result dtype
must have the same lane width. A `T.func` may return this immutable handle
inside its owner. The predicate cannot escape or be reused by another owner,
and its `[0, streaming_lanes(dtype)]` capacity is checked before entry.
This lets a source-level schedule construct spatial predicates once before
its K-group loop, without relying on native loop-invariant code motion.
Known complete prefixes lower to `mtrue` only using the captured **SVL** or
an explicit streaming-length expression, never the ordinary VL or CPU model.

Experimental CPU recipe tuning: `cpu_vector_dot_dsl=True` expands eligible
explicit unblocked vector dots into the source-parsed FMA/state library leaf.
The current scope is known small output geometry without packed operands;
all other dots retain their existing path. This is not a portable DSL promise
or completion of matmul/cache-driver migration. It defaults to false and
sets defaults for `cpu_state_vector_reuse` and `cpu_ordered_loop_unroll` to
true unless explicitly overridden. All three options require exact booleans.
Projection reuse is local to proven complete register pieces; ordered native
unrolling preserves each iteration's full state update when operation-major
unrolling cannot legally duplicate it. These diagnostics will be removed or
consolidated after the complete migration is validated.

Scalar extraction through a logical window/cast may use a direct memory read
instead of a one-lane vector fill/get. It retains the original capture's
snapshot and every explicit conversion boundary. Masked or nonlocal values
keep normal vector legalization; geometry folding never authorizes a later
read of a previously captured and overwritten input.

`T.cast(value, dtype, overflow="wrap")` retains the low output bits for
integer narrowing. `fits_destination=True` on floating-to-integer casts
promises that truncation is representable for each active input. Debug C++
builds check the promise. `preserve_subnormals=True` selects gradual
FP32-to-BF16 conversion subject to the process floating-point mode.
`T.cast(value, dtype, lane=phase)` changes lane count while retaining the
logical byte count of a rank-one value. Widening reads the selected lane of
each complete group. Narrowing inserts into the selected phase and fills
remaining lanes with zero. Phase 0 works at any widening/narrowing ratio.
Phase 1 requires a ratio of two.

`T.load`, `T.store` and `T.copy` accept `overflow="wrap"` for integer
narrowing and `alignment="aligned"` to prefer the aligned form for complete
contiguous accesses whose pointers satisfy the target's alignment. Tails,
masked accesses, and unaligned or strided accesses keep the ordinary path.
`temporality="non_temporal"` requests the corresponding hardware load or
store when available. An issued streaming store is ordered before later
kernel work. `T.store` and `T.copy` also accept
`packing="split"` for narrowing stores and `preserve_subnormals=True`
for FP32-to-BF16 storage. These options retain logical lane order.
`T.gather` and `T.scatter` also accept `overflow="wrap"`.

`T.zeros(T.Vector(dtype, N=... or pow=...))` and
`T.full(T.Vector(...), scalar)` create explicit register values without a
dummy memory load. Their dtype comes from the descriptor; a conflicting
explicit dtype is diagnosed. Numeric fixed/scalable geometry is supported.
`active=integer` optionally restricts the logical value to a checked prefix
without changing its physical descriptor, allowing zero-size/tail values and
loop-carried scalable accumulators. The prefix must lie in `[0, lanes]` and
remain shape-compatible across state updates. Ordinary tuple-shaped fills
keep their tile semantics and do not accept `active`. Virtual powers exceeding
the register budget retain normal strip-mining/private-scalar placement, not
C++ arrays of Vec/Mask. No memory access is implied by vector initialization.

`T.as_vector(rank_one_value_or_view, T.Vector(...))` clips to the descriptor's
logical extent, converts to its numeric dtype and retains explicit vector
geometry. It is a value conversion, not a packing/allocation operation or an
invocation of a native operator; memory masks and historical captures remain
attached to the producer. Mixed Tile/Vector arithmetic preserves a compatible
explicit vector tag irrespective of which operand appears first. Broadcasting
a short vector to a larger unrelated tile does not make that tile a vector.
`T.as_mask(predicate, T.Vector(...))` applies the same clipping and
logical lane geometry to a rank-one predicate. The descriptor dtype is the
lane basis. The result remains a predicate for masked operations.
CPU state placement splits at the widest vector intermediate/consumer, and
canonicalizes equivalent physical rebinds, avoiding multiword state objects
and scalar get/set repacking across a widening/narrowing boundary.
Closed fixed-register programs are planned before state placement. On x86
with a known native register width, an explicitly typed rank-one fixed state
may retain that fixed representation when every declaration and update has
a complete, matching register program whose intermediates fit the native
register and whose bit reinterpretations preserve byte counts. Shape alone
does not establish this proof. Masks, partial or unknown descriptors, matrix
state, private-call crossings, other targets and exhausted register budgets
retain the existing placement rules. Prepared verification rechecks the
original writes and program subjects before code emission.

`T.view_disjoint(a, b)` also accepts captured scalar/tile/vector producer
values. It expands to pairwise runtime disjointness checks for their memory
read views, without evaluating arithmetic or creating another tensor. Values
with no external reads need no checks; opaque/effectful producers that cannot
expose their memory views are diagnosed. An enclosing true branch contributes
the same bounded-view proof as the existing two-view form. This is a runtime
guard, not an unchecked noalias annotation, and historical captures are kept.

## Distribution license material

Python wheels retain the root MIT license, `THIRD_PARTY_NOTICES.md`, and all
referenced upstream texts from `LICENSES/` in wheel metadata and under
`vecops/_sdk/share/licenses/vecops`. The latter stays with the bundled headers
and native SDK when it is copied independently. Project SPDX fields cover only
project-owned support code; user kernel logic and third-party portions retain
their original terms. Generated DSL C++ identifies this distinction explicitly.

### Register-prefix and SIMD store legalization

Generic vector traversal and carried registers share canonical physical tag
geometry, including dtype rebinds and generated C++ tag aliases. A bounded
one-word prefix is reused directly at its zero origin. On x86, a fully active
fixed vector can read the low bytes of one native scalable state word through
the public fixed-to-fixed bitcast; emitted type assertions verify the physical
representation bridge. A wider scalable consumer can similarly resize one
native state word when its runtime source origin is zero and its logical
extent is not one. A predicate clears every inactive destination lane, and
the public resize zeros bytes beyond the physical source word. This path
requires a known x86 native width, equal element types, rank one, and no
hardware-owned register region. Empty, shifted, singleton, masked and ARM
sizeless reads retain their existing projection paths. Singleton broadcasting
replicates source lane zero rather than advancing through inactive lanes.

A state whose complete typed register programs prove a physical `FixedTag<T,N>`
keeps that exact representation when consumed. Generated register aliases
record the descriptor's physical geometry; logical shape alone never supplies
it. Equal fixed consumers reuse the register directly. A wider rank-one x86
consumer may zero-extend a single closed fixed piece at zero origin, using
public `concat` operations for exact power-of-two widths and public resize
otherwise. Its predicate is clipped to both active lanes and the logical
source length: small fixed vectors can have nonzero physical padding bytes.
Unknown, shifted, singleton, masked and hardware-owned cases retain the
projection fallback. The scalable-word and closed-fixed proofs stay separate
while sharing the checked bridge and isolated lazy-fallback printer.

An exact unit-step `T.simd` scatter into a known nonzero-stride rank-one view
can become a bounded vector store without requiring a `unique=True` hint.
Arbitrary/permuted indices and unknown or zero strides retain their indexed
semantics and checks. Unblocked numeric vector dots, including packed inputs, use
source-parsed register or streaming helpers by default, including K-vectorized
inner products for column GEMV/K-contiguous B. Cache-blocked products now use
the same source leaves inside ordinary DSL panel/K loops. Their epilogues are projected
from the captured caller DAG into the current vector, not implemented as host
callbacks or native closures. Cost-based operand caches use lazy reads: an
inactive cache branch never loads uninitialized private memory or evaluates
both arithmetic alternatives.
Integer vector recipes perform modulo-32/64-bit multiply/accumulate using unsigned
arithmetic plus bit reinterpretation, not numeric saturating conversion.
Packed ABI capacity, density and output-disjointness checks precede decoding.
AMX and SME instruction families now stage source matrix recipes, including
accumulators and pointwise producer/epilogue DAGs. Packing and fringes remain
source algorithms; the terminal instruction printer owns no matrix/cache loop.
Raw first-sink FP32/FP64 SME products use masked direct ZA stores. Complete
FP32 blocks reuse four tiles in a 2x2 schedule; eligible FP64 blocks use all
eight ZA tiles in a 2x4 schedule to reuse each A load across more columns.
Other complete/fringe shapes retain their bounded four-/one-tile schedules.
Optional reuse-driven online packing belongs to `matmul`, not `dot`.
Raw FP32/FP64 SME dots retain strided reads, including repeated and fused
calls; they do not query cache capacity to choose a private input pack.
For automatic matmul, moderate inputs spanning several register tiles and
at least 64 K elements can be privately packed within a two-L2 input budget;
smaller/nonresident inputs retain strided reads. Const and Dynamic FP64 use
the same cache-budgeted choice. Explicit `packing="none"` disables that
optional choice; A/B/AB select their explicit dense-cache policy.
Instruction-required layouts, bounded tail padding and producer/alias
snapshots remain valid for both APIs. In particular, accepting raw B for AMX
still requires its architectural grouped layout. Online packing is included
in operation timing, and aliased producers are captured before writes.
SME native operands use the public panel-major packed layout, constructed by
ZA storage-word transposes from logical producers. Complete spatial panels with K-contiguous raw views skip the intermediate
dense copy; transformed, spatial-fringe or other-stride producers first
materialize their logical domain. Private storage rounds K to complete
streaming chunks for bounded access proofs; MOPA consumes only the logical
K groups, and no producer is evaluated at a padded index. Checked external
SME packed A/B and AMX packed A/B are read directly when K contains complete instruction groups.
For fractional K, SME borrows the complete-group prefix and privately copies
only one terminal group per spatial panel. That repaired group is consumed
once after the prefix, inside the same ZA owner and in the original K order.
The one-sided packed path uses the other operand's corresponding terminal
group. AMX retains its physical-panel copy and terminal-tile repair.
Neither path decodes or retransposes the whole logical operand. Capacity and
packed-input/output nonaliasing checks remain in force. External K padding is
not a numerical promise; discarded NaN/Inf payloads never participate in the
matrix arithmetic. SME selects zero with byte group offsets, without a wide
int64 index mask or per-dword scalar loop. This repair is required for external
padding correctness even when a benchmark packer happens to supply zeros.
SME I16/I64 retains its separate four-halfword layout:
the public I16 packed ABI uses two halfwords per dword and is not compatible.
The default resident library Matmul leaf preserves these direct-input paths;
explicit cache phases use logical slices and preserve the initializer/epilogue
once across all K phases. Closed SME selection/conversion epilogues fitting
one accumulator word are evaluated from ZA rows and stored directly. Raw
gather operands, wider intermediates, extra memory reads, arithmetic and
unsupported output strides retain buffered output. Initializers are completely
snapshotted before direct stores, including full matrices and row broadcasts
that alias C. Buffered epilogues project over a whole logical row, letting
ordinary vector legalization share layout checks and batch vector words
instead of rebuilding a one-word scatter traversal for every word.
SME row/scalar broadcast initializers stage one private row and initialize ZA
with bit-preserving row writes rather than a full matrix memory round trip.
This preserves a bias alias of the output and negative zero/NaN payloads;
arithmetic initialization with an outer product of ones is not equivalent.
Owned-buffer forwarding may replace an initializer only for the same view.
A zero-offset partial store first materializes a different previously
forwarded view, preserving its surrounding elements and matrix padding.
Alias snapshots follow the original read-capture order, with stable storage
ordering at multi-output boundaries. Object addresses identify retained reads
but never select their emission order: otherwise equivalent JIT lowerings can
change the native compiler's spills and layout without an algorithm change.
AMX and SME callbacks snapshot invariant pointers and integer metadata into local SSA
values after preflight, so instruction memory clobbers do not reload captured
descriptors inside K loops. Buffers may resize before ownership; their addresses
are never cached across region invocations. Default cache panels reuse multiple
register tiles within an L2 budget; explicit BM/BN/BK values remain exact.
Single-definition immutable streaming-length aliases and bounded literal
multiplication/division chains are reconstructed inside
the owner, preserving the adapter-validated SVL facts across the outlined
trampoline. Ordinary VL, mutable aliases and runtime tensor metadata are not
substituted. Static SME recipes also specialize their integer interval proofs
with captured SVL; Dynamic recipes retain scoped runtime bounds. Private packed
SME views of instruction-private panels expose each panel's two complete words
as separate axes, avoiding repeated clipped slices without changing the public
packing ABI or K repair. BF16 private panels and externally packed inputs keep
their existing slices: additional reshape/preflight work regressed their tiny
resident leaves. Fully borrowed physical panels also retain their original
scalar snapshots, while pointers keep region-local SSA values; poisoned K
padding still receives private repair. These measured scope limits affect
lowering alone, not input validation or numerical semantics.
For coordinate-preserving AMX B inputs, full panels use direct source
registers with either K-contiguous transpose or spatial-word interleave.
Direct dots share the downstream A/accumulator/output consumer across layout
branches. Cache Matmul uses this choice for exact full-panel metadata.
Unconfigured automatic raw BF16 matmul with a native FP32 result, no
initializer and no epilogue also retains B layout evidence in its resident
leaf. This avoids the dense intermediate for small and medium raw products.
Other unbounded Dynamic cases retain the materialized fallback: broader
layout branches regressed small x86 BiasRelu kernels, including under a
1.8 GHz cap. The original producer and all cast boundaries remain intact. Proven-layout fringes stage one physical B tile; unknown layouts
retain their full logical-domain staging. Only padding is zero filled and
producers never see padding coordinates. K-contiguous fringe rows use an
explicit one-word vector descriptor, avoiding unused wide tail aggregates.
Multi-output register permutations share one typed DAG, including input loads
and conversions, and drain each output when ready to limit live vectors.
Bare permutations of unbounded, already materialized private reads keep
independent output banks. Exact tile caches, original producers and numeric
conversions remain eligible for shared evaluation.
Automatic grouped SME matmul additionally reuses one full-K private A pack
across bounded full-K B panels when padded A fits 4 MiB and a B panel fits
1 MiB. B panels cover at most 256 columns and align to two accumulator
streaming words. Native raw BF16 inputs with at least 128 rows and contiguous
K strides may instead prepare the complete B when its physical, padded size
fits 32 MiB, avoiding repeated panel-owner entry. Other layouts retain the
bounded panel schedule. Each leaf initializes its accumulator once and consumes all
K, avoiding cache-K partial reloads and a separate full-result zero fill.
The complete private result remains live until all input panels have been
consumed, preserving input/output overlap and captured epilogue reads.
Private A/B views retain their actual K-chunk strides; they are never treated
as flattened external packed descriptors. Oversized A/K, explicit block sizes,
explicit packing policies and external native packed descriptors retain their previous
paths. This scheduling is implemented in the DSL recipe; dot does not acquire
automatic optional online packing.
CPU emission places an explicitly allocated scratch Buffer descriptor inside
its common conditional branch when all storage references remain in that
branch. Unselected matrix/cache paths therefore do not construct or destroy
those descriptors. Serial-loop capacity reuse and worker isolation retain
their existing lifetimes. The compiler
option `cpu_branch_local_buffers` defaults to `True`; setting it to `False`
restores entry-level declarations for controlled code-generation comparisons.
This is a compiler lifetime optimization, not a change to T.func inlining or
the private function-call ABI.
The existing CPU storage plan also scopes an implicit snapshot owner to its
single pointwise Store or ElementwiseGroup when every use of its exact
historical read belongs to that consumer. BindTile remains a read definition;
shared reads, metadata uses, outlined captures, hardware/worker regions and
opaque ownership retain the previous scope. The verifier recomputes this
proof from final IR. Emission additionally refuses a local scope when it must
protect an active read for a future consumer. Alias checks and snapshot copies
are unchanged, and outer historical bindings are restored after local emission.
For a single ordinary read with no existing snapshot/materialization, emission
computes its original alias predicate once at the original point. Only the
alias branch constructs the Buffer and executes the original guarded copy;
the nonalias branch has no implicit owner or destructor. Multiple reads and
existing historical owners keep their previous protection order, including
potentially throwing span/layout checks.
`cpu_snapshot_lifetime_scopes=False` retains the previous implicit-owner scopes
for controlled comparisons. This optional proof tracks direct ownership edges
and each node’s first consumer or escaped status, rather than transitive read
sets. It has no global limit on independent reads. Cyclic or opaque ownership
graphs use the existing path.
Private disjoint storage skips runtime alias checks; unknown overlap retains
sequential stores. An empty output prefix skips all input computation. Checked
rank-one reshapes retain element counts, rounding and historical captures.
Integer metadata min/max and vector-tail clamps evaluate each operand once through an inline
value helper. On ARM, scalar floating-point min/max also use this form, retaining the ordered
comparison and first-operand tie rule of the standard function. Scratch pointer getters are
always inline so a SIMD loop can retain live vectors across accesses. The Grid task body
keeps its own call boundary. On ARM, signed scalar
floor division, remainder and ceil division by a positive constant use small
nonthrowing specializations. They evaluate the numerator once and preserve
negative-numerator semantics, including `INT64_MIN`; unknown or nonpositive
divisors retain the checked general helpers, with cold error branches outside
the inline SVE path. ARM known-rank shape checks pass
dimensions by value and preserve ordered negative-size/product-overflow checks,
including checks after a zero axis. This avoids outlined initializer-list
iteration in large generated kernels. x86 keeps its measured original emission:
applying both rewrites to large GCC AMX functions regressed small fused dots.
These choices follow the actual codegen architecture, not a cost-profile
override. Divisors derived from SVL or other SSA aliases retain their runtime
form: broader specialization regressed the measured smallest packed dot.
Store and matrix preflight planning share the bounded writable-span proof.
They emit runtime layout checks when the lexical extent, stride, or totality
facts cannot establish the contract. Shape, capacity and alias checks retain
their own proof and validation boundaries.
Same-dtype SME
loads use public masked `load`, whose inactive lanes are zero, and known unit
strides use contiguous addressing. Converting, unknown-stride and fringe
loads retain their checked conversion/mask paths.
JIT streaming geometry uses the adapter-validated captured SVL, independently
of ordinary VL. This makes panel widths and their division/remainder constant;
standalone sources without that contract retain the public runtime query.
Unsigned casts of unit-step index sequences generate modulo-width indices
directly, preserving wraparound while avoiding unnecessarily wide vectors.
Moderate raw FP64 problems whose outputs fit half of L2 and whose inputs fit
twice L2 use one resident leaf instead of repeated cache-panel packing. The
leaf may pack its inputs once according to the same raw-input reuse policy.
Pointwise epilogue loads retain their capture at the original whole-matrix
store, including inline broadcast reads that alias an output row; row-wise
stores cannot substitute values already overwritten by an earlier row.
Automatic selection for a target without the relevant matrix feature expands
the vector recipe. Explicit matrix requests require the matching target
features. Low-level `T.amx` and `T.sme` APIs remain available.

In the native recipe, an automatic matmul with both operands carrying matching
physical packed descriptors and no explicit BM/BN/BK uses a whole-problem
leaf. This is a compile-time choice even when M/N/K are runtime values.
The compiler expands the selected whole-problem leaf directly.
Explicit block sizes and packing policies retain cache traversal. Arbitrary
logical slices of a packed operand do not inherit a physical-panel shortcut.
For native cache traversal with explicit B/AB dense packing, each N/K B panel is
built once outside the M loop and reused by all its M blocks. Instruction
packing uses a separate private interface: automatic AMX and grouped SME
cache traversal prepares a native B panel once per N/K phase and passes its
actual physical View to every M leaf. Private SME K-chunk padding and strides
are retained; these panels are not reinterpreted as flat external packed
storage or repaired as untrusted external padding. I16/I64 and SME group-one
FP32/FP64 retain their existing preparation policy. Explicit B/AB still uses
the dense cache policy above.

The automatic AMX raw BF16 path also selects bounded full-K B panels for large
K-contiguous B working sets, following the C++ WholeProblem reuse thresholds.
It requires raw A/B, aligned K, no explicit cache blocks, and a physical B
panel no larger than 1 MiB. Each panel spans 64--256 columns and is consumed
across all M rows before advancing N. Cache packers retain original layout
evidence without widening the resident AMX leaf's raw-layout dispatch. Both
schedules accumulate into private output and finish once, preserving captured
inputs, broadcast initializers, output aliases and whole-matrix epilogues.

Cache traversal, private accumulator initialization, K-phase accumulation,
optional dense packing and final epilogue application live in
`_library/matmul.py` and `_library/matrix_recipe.py`. `T.cache_bytes("L1"/"L2"/"L3"/"LLC")` queries the execution
CPU; an absent L3/LLC returns zero. Block sizes use positive bounded DSL
arithmetic rather than a target-side native scheduler. Generic packed-ABI
construction is in `_library/packing.py`, including zero padding and source
transforms; this conservative implementation can be slower than the retired
specialized packers. Packed offset/size decoding remains a physical ABI
primitive, not an opaque packing algorithm. Automatic register-transpose
traversal is also source DSL (`_library/layout.py`); hardware-unavailable,
unsupported-stride and alias cases use ordinary gather/scatter lowering.
The historical descriptions of native-family tuning and raw-packing selection
earlier in this guide are superseded by this section.

`broadcast_to` also accepts scalar expressions, filling the requested logical
shape with the scalar's dtype. This covers scalar initial accumulators without
inventing a synthetic rank-one tensor. Given a tensor view, it creates a
read-only view over the same storage. Added axes and expanded singleton axes
have zero stride. Loads observe the backing storage at the time of the read.
Vector hints/prefix geometry are
retained when a staged value helper binds its caller's captured DAG.
Transposing a captured value preserves that exact read across later writes,
including transposes expanded inside a `T.func` or staged matrix recipe.
Memory-layout folding waits until full-kernel capture provenance is available.

### Matrix library: native panels, batch and reusable storage

Use `vecops.packing.native_b_format(dtype)` to select the host's native
B-panel format. `packed_b_layout(n, k, format)` binds exact logical N and K
to the selected format, including panel and K-tile widths, required streaming
vector length, layout version, and physical element and byte counts. Both
records are immutable. Size calculations reject negative extents and signed
64-bit overflow. A zero extent needs zero backing bytes. Retain this layout
with the payload through calls and graph bindings. The layout of a panel
cannot be inferred from its flat capacity. `pack_b_kernel` returns the
shape-polymorphic pack producer selected by the format.
On SME, format selection reads the calling thread's vector lengths through
the native execution runtime. `native_b_vector_lengths(format)` checks that
an existing format is executable on this thread and returns its current SVE
and SME lengths for the dispatch identity. A changed streaming length requires
repacking with the geometry of that length.

For CPU attention, `pack_shared_attention_kv` publishes one set of K/V
panels per batch and head before the queries consume them through
`shared_attention_kv_views`. The storage lives in the kernel's workspace.
A projection that already produces disjoint, aligned tiles can write them
with `pack_attention_kv_tile` into the same layout. The planning helper
considers query reuse, padded storage, configured workers, and an explicit
workspace limit when available. Graph planning charges these allocations
before execution. Selection does not change the key or query masks.

`T.pack` retains the public packed ABI and exact required capacity. Native
AMX/SME targets now use source-level panel schedules, including transformed
producer values and fringe padding. Extra destination capacity is untouched.
A raw SME packing shortcut requires unit stride along the logical K dimension
(`A.strides[1] == 1` or `B.strides[0] == 1`); other layouts use the existing
producer staging path.
It also requires a disjointness proof against all relevant
kernel writes; otherwise it stages the captured producer before packing. This
preserves `old = T.load(X); T.store(X, ...); T.pack_into(old, P)` semantics.
SME public packing traverses complete K instruction chunks with constant
group counts and handles the terminal remainder separately. This preserves
exact public group capacity for K tails without combining unrelated loop
extrema in hardware bounds checks, including converted producer staging.

Native packed AMX K tails keep complete external tiles in place and privately
repair only the terminal tile. SME keeps its equivalent terminal-group repair.
External padding has no numerical promise: masked lanes are selected to zero
before arithmetic, and caller-owned padding is never modified.

Logical rank-two slices of packed inputs may borrow native physical panels
when their spatial origin is panel-aligned and their K origin and length cover
complete instruction groups. The compiler must prove these facts; dynamic or
unaligned windows retain the general logical decoder. Borrowed views preserve
the original allocation's physical K pitch, even when the slice has a much
smaller K. Root density, capacity and output nonalias checks still precede all
native access. An aligned operand can be combined with a raw operand. Explicit
cache block or packing policies retain their requested traversal.

Automatic native matrix selection additionally admits fresh AMX/SME packed
small operands with K >= 32 and M*N*K >= 512. Every consumer must retain a
valid current physical-read proof; historical or cross-region captures use the
vector path. Raw byte inputs use native kernels only for M >= 4, N >= 16,
K >= 32 and M*N*K >= 16384 on x86. Raw SME products retain the existing
M >= 16 and N >= 16 native gate: small raw products can lose substantially
to vector execution once online packing is included with the source SDK.
Raw BF16/FP16 skinny shapes keep the existing
vector policy. The compiler selects a recipe for the elaborated target and shapes.

`T.library.batched_matmul(A, B, ...)` accepts rank-two shared inputs or
rank-three inputs with an ordinary batch axis (an extent of one broadcasts).
The returned value has rank three. Use `batch_size=` to supply the extent
explicitly, for example when both operands are shared.
`strategy="serial"` executes independent products.
`"rows"` flattens batch×M for shared B; `"columns"` flattens batch×N for shared A.
`"auto"` uses optional `raw_inputs=(A_view, B_view)` layout evidence to choose
these folds. Layout hints do not replace the original producer expressions;
a logical reshape is not a promise of zero-copy execution. Complete private
result storage protects input/output aliases across different batches.

`strategy="grid"` launches independent batches. Each worker owns its scratch
and hardware register state. The result is available after the grid joins.
`shared_packing=False` is the default. Setting it to `True` prepares
rank-two shared operands once per invocation before traversal.
On ARM SVE targets, compiler snapshots probe the selected compiler for the
scalable-vector common-store sinking crash. Only a reproduced failure followed
by a successful probe with the compatibility flag enables
`-mllvm=-simplifycfg-sink-common=false`. The same policy applies to C++ and DSL
builds, including serial kernels, and participates in artifact/cache identity.
Cache-only execution replays the attested choice without discovering or
executing compiler tools; missing or ambiguous policy records require an
online build with an unambiguous cache namespace.

The CPU storage planner automatically replays live, invocation-level
`T.alloc` sites whose extents depend only on immutable tensor metadata and
replay-keyed properties. It also plans worker-local replicas for eligible
parallel regions. The workspace runtime controls capacity, invalidation and
concurrent invocation ownership.

`cpu_matmul_orientation="output"` retains the column-output transpose policy.
`"target"` uses proven AMX A/B layouts and shape costs, and lets eligible SME
products use direct vertical output. `"none"` fixes the logical operand
orientation for compiler tests and diagnosis.

Explicit associative tuple `T.reduce` can retain four independent accumulators
in one ordered traversal. The matrix GEMV recipe uses this to share a common
K vector across four output dots; unrelated automatic reduction fusion keeps
its existing register-pressure limit. AMX and eligible SME schedules retain multi-tile interiors
with fringe work inside the same instruction-owner interval.

`T.library.quantize_per_row_u8(value, multipliers, zero_point)` maps FP32 values
through separate FP32 multiply/add operations, replaces NaN with zero,
clamps to `[0, 255]`, and truncates into U8. Supply row multipliers with shape
`(M, 1)` and a shared scalar zero point; ordinary DSL broadcasting applies.
Positive and negative infinities clamp to 255 and zero respectively.
`T.library.dequantize_per_row_column(value, row_scale, column_scale)` requires
I32 input and performs I32-to-FP32 conversion, FP32 row-scale multiplication,
then FP32 column-scale multiplication, in that order. Row and column scales
can use shapes `(M, 1)` and `(1, N)`. These composable producer helpers do not
change generic cast semantics or automatically subtract integer zero-point
corrections; callers supply any correction in their integer accumulation.

Generated translation units that emit an AMX hardware owner request inline
scalar prefix-mask normalization from the x86 backend. This avoids outlined
metadata calls and their vector spills in large packing/matmul owners. The
emitter selects this policy from emitted hardware regions; ordinary SIMD
recipes and SME kernels retain their existing normalization. Empty, negative,
full-width and oversized counts preserve the same saturation semantics.
Within a serial worker loop, the compiler may retain AMX tile ownership and
reuse an identical configuration when it proves every tile read is preceded
by initialization in the current region. It still runs the region's memory
preflight before issuing instructions. For SME ZA loads and stores, the same
lexical geometry can prove that a clipped slice is a complete streaming
word, allowing an all-lanes predicate while preserving masked tails.
An SME data-movement region that produces private scratch may share its
consumer's owner across independent ordinary stores. Its preflight still
runs before the intervening work. Shared physical scratch slots, escaping
control, and visible side effects stop this scheduling.

`T.sve.iota`, `join_k_groups`, `broadcast_segment`, `row_pair`, and `mmla` expose pure
ordinary-SVE register operations. They require complete scalable `pow=0`
registers and run outside SME owners. `iota(dtype)` returns the zero-based lane
indices in one native unsigned-integer register (`uint8/16/32/64`). Segment geometry is fixed at 128 bits;
MMLA supports BF16→FP32 and same-sign byte→I32 combinations. These are typed
instruction building blocks for source-parsed DSL recipes.

### ARM scalable-store compiler compatibility

A compiler snapshot on an SVE host runs a bounded compiler probe once per
compiler identity and flag configuration. A reproduced scalable-size failure
selects only `-mllvm=-simplifycfg-sink-common=false`, after verifying that it
fixes the probe. Source C++ and generated DSL use the same selected flag,
which participates in artifact identity. Cache-only snapshots replay the
matching policy attestation from `cache_dir/identities`; they do not invoke
a toolchain. Missing or ambiguous attestations are explicit cache errors.
For Clang, the deliberately failing probe disables crash reproducer files while
retaining stderr in its attestation. This diagnostic option is confined to the
probe; selected kernel flags and existing cache policy attestations are unchanged.


### Checked reshape span provenance

A dense, dtype-preserving `T.reshape` retains its checked source span as well
as a new logical coordinate system. Bounded slices and transposes preserve
that enclosing physical span. A dominating `T.view_disjoint` can therefore
remove redundant conditional snapshots inside a reshaped view. This does not
establish affine grid independence or change load capture timing.

The proof checks both guarded windows, their element byte widths and physical
root origins. A guard for a short prefix does not cover an entire parameter;
two windows of one storage must match the two distinct guard roles. Only
immutable ABI metadata and scalar definitions with immutable dependencies can
be equated through captures. Mutable or unknown coordinates, different origins
and unproved spans retain conservative overlap checks and snapshot ownership.

Validated, nonoptional tensor parameters share their exact `T.Const` int64
shape and stride facts with integer analysis and guarded span proofs. Thus an
ABI descriptor's `size(axis)` or `stride(axis)` can match the same static
logical root, avoiding redundant snapshots in fused SIMD loops. Dynamic
observations and optional descriptor metadata do not establish these facts;
the dominating guard still has to cover both actual physical windows.

### Metadata analysis cost

Integer definition expansion preserves untouched expression identities and
shares rewritten argument DAGs within one query. Its cache includes the set
of excluded definitions, retains its expression inputs, and expires before
returning; definitions and branch facts never carry across queries. Shape and
provenance payloads keep their existing substitution rules. Affine membership
walks owned metadata only when a payload can contain IR nodes.
Canonical integer term keys intern child numbers within that same traversal,
so shared nonlinear metadata is neither expanded into recursive tuple keys nor
repeatedly hashed as a tree. Named affine symbols retain their namespaces;
opaque and effectful terms retain identity, and each traversal owns its catalog
and strong expression references.

`benchmarks/dsl_compile_latency.py` measures fixed matrix-catalog groups through
public `T.compile` and `generated_source`, without requesting native kernel
builds or execution. It reports wall and process CPU time, source hashes,
compiler input hashes, and CPU frequency policy. Imports, template construction
and compiler policy initialization are outside each sample. Repeats must emit
identical C++; compare snapshots using the same plan, CPU and frequency epoch.

Dead scalar cleanup removes an unused pure reassignment together with its
scalar declaration, including updates inside structured control flow. A
trapping or effectful reassignment retains the declaration it requires even
when its resulting value is unread; cleanup preserves its original execution
path and exception timing.

#### Resource-program tensor ownership

Captured external inputs and module state retain their explicit storage owners.
Graph-owned storage is compiled to integer byte offsets in a resource program;
relative tensor aliases preserve their canonical storage identity and strides.
Returned tensor storage pins both its virtual reservation and actual physical
binding, including aliases made after replay. Closing a prepared program cannot
free physical pages still owned by an escaped tensor.

Readonly state relocation is explicit: mark its `BufferRequirement` with
`may_redirect=True` and a selected `PlacementPlan`, then pass the canonical
source tensor to `PreparedProgram.materialize(external=...)`. Initialization
copies happen once during materialization. Mutable state needs an explicit
commit policy and cannot use this readonly relocation path.

Storage identity and data escapes remain rejected during capture. Replay has
no Python profiling callback or hidden allocator session.


### Prepared C++ source nodes in Torch replay

Sources defining `VECOPS_RECORDABLE_KERNEL` are lowered to persistent grid
plans during `GraphCapture.compile_torch()`. Check
`replay.allocator_policy['recorded_cpp_plan_nodes']` for the number selected.
`replay._executor.native_islands()` is a diagnostic count of multi-operator
resident islands. Set `VECOPS_THREAD_POOL=native` before source registration
to select a resident provider; the ordinary Torch provider may expose logical
tasks only and therefore use synchronous individual grids. Replay keeps native
plan leases, not Python source callbacks. Unconverted sources continue using
the existing native boxed path.
Metadata-only lowering records the ordered external bindings and factory slots.
Executor construction reuses those logical IDs and binds each graph's live
storage views. Graph-owned native leases bypass the managed eager registry,
which continues to validate the operator of origin for eager registrations.
Persistent metadata templates can use versioned compact graph rows. Tensor
geometry and lexical scopes are interned on disk, and decoding reconstructs
and validates the same graph. Templates validate each registered custom
operator against its schema and implementation receipt before binding.
Relocatable collective templates use a rank-relative topology for certified
Linux scopes. Equivalent placements can share these templates. Restore
resolves operators on the live group, and actual memory layout and admission
use current resources and capacities. Discovery records and optional native
manifests have separate readiness checks. A mixed native-manifest result can
use restored source requests for the whole group.
Pointwise recipe keys use logical tensor IDs in canonical order. If a recipe
needs rebuilding, identical kernel specializations share the factory result
within that graph while each instruction keeps its own tensor references.

`vecops.graph.torch_extension.prepare_tensor_transfer` builds or loads a
verified CPU/Meta Torch extension and registers a launch and wait pair.
Compile inputs, the complete dispatcher schemas and a checksum protect the
cached extension. An application supplies a `TransferBinding` to describe and
resolve a process-local launch argument such as a communicator handle. A
relocatable template stores the logical group recipe and requires a matching
live group during restore. Cache-only use requires an existing valid artifact.

Graph replay validates the current Torch FP32 matmul precision for tapes which
include affected ATen contractions. A policy mismatch fails before writes.
Explicitly typed native kernels and ATen graphs without such contractions
do not change or depend on this process setting.

For source-parsed DSL, `T.template(kernel, inplace=(("x", "y"),))` supplies an
audited permission to reuse an exactly matching input for a write-only output.
The graph must independently prove the old value and all its views are dead.
See [the source contract](Compiler.md#recordable-c-source-kernels) for the
author's read-before-write obligations.

`capture.compile_torch(native_pointwise=True)` optionally lowers supported
floating `to.dtype`/`_to_copy`/clone, add/sub/mul/div, negation and ReLU intermediates into
recordable SIMD C++ grids. Broadcasting has fixed captured metadata; input
addresses and Tensor scalar values remain dynamic. Unsupported dtype/layout or
overload combinations keep their native ATen implementation. Each original
operation still stores its result in the captured dtype, including BF16 rounding
boundaries. Escaping functional results continue using ATen allocation.
Supported in-place arithmetic and `copy_` retain their target storage and alias
semantics. Same-dtype copies, including singleton-feature broadcasting, preserve
raw element bits; readonly `const` inputs do not introduce an FP32 conversion
that would quiet signaling NaNs or alter their payloads. Kernel artifacts are prepared once for each metadata/VL/SVL/worker
specialization; each executable still owns independent scratch and plan frames.

With this option, internal nonpersistent, nonescaping factories and lowered
results share a private static scratch arena. Slot reuse uses the complete
storage lifetime, including aliases, and never reuses an input's last-use slot
at the event producing a new result. Immutable bound views are constructed at
compile time. Views of dynamic inputs are evaluated before computation and
follow rebound addresses. Planner input/binding overlap checks use actual live
byte spans; disjoint views of one arena owner require no staging copy.
Integer-argument `narrow` views follow the same guarded geometry rule.
An empty view without an addressed anchor retains its runtime operation.
An internal storage declared as zero bytes uses one metadata-only empty
Storage per storage identity. Its empty aliases preserve their strides and
original storage offsets without requesting backing pages or planner capacity.
A nonempty view of a zero-byte storage is rejected. Empty slices of a nonempty
storage continue to use that storage's planned binding.
Tensor-valued `narrow` starts remain runtime operations because their offsets
depend on data rather than input metadata.
Recorded `to`/`contiguous` calls that returned the exact input tensor are
eliminated under these static metadata guards, so they do not split an island.
The C++ executor also moves `as_strided`/relative static views whose tensor
roots are graph inputs and whose metadata is literal into the submission
prologue. They still follow rebound input addresses on every call; their list
construction and view binding occur before all compute, allowing the native
team to advance across the original view locations. Data operations and mutable
calls retain their original order. `executable._executor.prologue_views()`
reports this additional preparation count. Scalar views retain typed empty
shape/stride lists during capture, including after input address rebinding.

Allocator diagnostics include `native_pointwise_nodes`, `hoisted_static_views`,
`eliminated_static_noops`, `static_factory_count`, `static_scratch_arena_bytes`
and `native_island_sizes`.
The latter lists all resident submissions, including singleton plans. The older
`native_islands()` count includes multi-plan islands only. Torch CPU profiling
also exposes `vecops::kernel_plan`, `vecops::plan_bind`,
`vecops::native_island` and `vecops::resident_team` scopes; their nested times
must not be summed as independent wall contributions. Compilation, source
attestation and scratch allocation are setup work, outside steady replay.


### Optional NUMA-group dynamic-library loader

On Linux/glibc the Python SDK builds and installs the `vecops_numa_loader`
target by default. Standalone builds enable it with `VECOPS_BUILD_NUMA_LOADER=ON`.
Set `LD_AUDIT` to its installed DSO
and configure `VECOPS_NUMA_RULES` before exec. Each library matches a rule by
basename or path and receives a content-verified copy per configured NUMA
group. Members share one inode. The module runs at load time and uses the
existing page policy. See [the loader guide](NumaLoader.md) for configuration,
path compatibility, diagnostics, and deployment.

The former `prepare_code_locality` COW/page-migration API has been removed.
File isolation replaces that deployment path, but does not guarantee physical
page placement: verify matched model timings before adopting a sharing group.
Torch GOMP provenance checks retain a NOLOAD handle to the actual mapped DSO;
a loader copy must prove both its source association and exact content, and all
required symbol addresses must belong to that same object.


## Independent CPU communication

`vecops.distributed` provides an optional Linux coherent-shared-memory c10d
backend. Its C++ transport (`vecops::comm`) has no Torch, Kutacc or KUPL
link dependency. The Torch adapter is built lazily against the installed Torch
headers and ABI; an available C++20 compiler is required. Importing configuration
types alone does not import Torch. Install the `communication` extra for Torch
and, on Python <3.11, TOML parsing.
On a cache miss, independent adapter sources compile within the build-session
budget and the caller's CPU grant. The adapter is published only after the
final link succeeds. Each source command and the link command are retained
under the communication cache entry.

Initialization passes the active runtime through `runtime.native.export_bridge()`.
Its named capsule retains a native owner and validates the runtime interface and
C++ standard-library ABI, independently of each extension's pybind registry.
The backend retains that owner after initialization; no raw runtime integer or
Python type-registry cast is used. Capsules are process-local and cannot be
saved as graph or configuration data.

```python
import torch.distributed as dist
from vecops import distributed as vd

vd.register_backend()
dist.init_process_group("vecops", pg_options=vd.Options.from_file("communication.toml"))
group = vd.group()
full = group.all_gather(local, dim=0, hints=vd.Hints(reuse="once"))
other_shard = group.reshard(pair, source_axis=0, target_axis=1)
```

Run this under `torchrun` or another launcher that sets the usual rendezvous and
rank environment. Bind each process and install its `memory.Runtime` before
initialization. All ranks on one host must use the same private job capacity
directory; independent or different capacity authorities are rejected.
`VECOPS_MEMORY_CAPACITY_DIRECTORY` configures the default runtime. Source
snapshots, required relay replicas and PageExchange storage all allocate real
roots through that runtime. Their imported aliases create no second charge.

Set `Options(payload_placement=vecops.memory.require(pool))` to restrict
payload placement for a process group. The default uses host-agent access
costs and requires compatible shared page mapping. The runtime verifies backing
and page geometry before using an alternative. The portable communication
policy (`VECOPS_COMM_CONFIG`) still controls thresholds and search.

By default the communicator tries Linux SDMA when the bound hardware model
declares an executable SDMA engine. The SDK must be present at build and
runtime. The rank's CPU grant and the SDK locality query select its local
engine. Automatic mode uses the byte threshold and endpoint eligibility
advertised by the backend binding. The LX2 Flat binding advertises 8 MiB
and its bound HBM nodes. Set
`sdma_min_bytes = 0` to disable SDMA or supply a positive threshold calibrated
for the intended memory placements and worker count. With
`sdma_cross_engine_only = true` (the default), only copies with a peer on a
different engine are candidates. An optional `sdma_numa_nodes` list requires
both endpoints' sampled Linux NUMA locations to match the calibrated set.
In automatic mode, omitting the list uses the backend binding’s endpoint set.
Use `sdma_min_strided_run_bytes` for a separately calibrated minimum contiguous
run in a strided copy. Zero disables strided SDMA. The copied rows must be
disjoint and cache-line aligned, and a caller-driven transfer must fit its
initial launch window. Shared page borrowing bypasses materialization.

Pass `Options(comm_cpu=cpu)` or let the launcher set `VECOPS_COMM_CPU` to
run submissions and completion polling on the rank's communication owner.
The CPU must be local to the selected SDMA engine. Without a reserved CPU the
caller advances at submission, between replay kernels, and at completion.
The rank owner visits MPI and SDMA with bounded submission quotas. The owner
spins during replay and parks after a short idle spin in eager execution.
`statistics()` exposes the selected device, completed SDMA batches and bytes,
and recoverable fallback count.

Build the MPI adapter with an MPI C++ wrapper available, or set
`VECOPS_COMM_MPI_CXX` to the provider's installed MPI C++ wrapper before
loading the communication bridge. Under the MPI launcher, call
`vecops.distributed.initialize_mpi()` on every rank. It initializes
`vecops` for single-host and multi-host jobs. The launcher supplies a
job identifier and, for multi-host jobs, `VECOPS_COMM_RANK_HOSTS` pointing to
one Linux boot identity per world rank. Host-local facts rendezvous through
FileStore. Representatives exchange facts with other hosts using MPI.
A dedicated worker requires `MPI_THREAD_SERIALIZED`. A caller-driven owner
uses `MPI_THREAD_FUNNELED`. Destroy all groups before finalizing the session on
its initialization thread.

Plans carry logical rank, bounds, ownership, and dependencies. Same-host
edges lower to native shared copies and optional SDMA, or to borrowed views
when the consumer accepts their lifetime. Cross-host edges lower to
nonblocking MPI point-to-point. Each rank uses the same owner for both MPI
and SDMA. `backend().route_receipt(handle)` describes a prepared route's rank
edges, estimated cost, and selected receiver depth without running communication.

The distributed eager bridge can retain one idle bundle of private dense
scratch per process group for packed inputs and strided outputs. Each
overlapping request owns its scratch until local and MPI transfers finish and
the output has been unpacked. Packing reads the current input on each request.
The bridge reuses slots with the same shape, dtype, and current CPU allocator.
The idle bundle retains only the slots used by the invocation that returned it
and is released when the process group closes.

The optional adapter links `libvecops_memory.a`. By default it first checks the
selected SDK's `lib`, then `_sdk/lib` beside the active `vecops._C` extension.
Thus an editable installation can use checkout headers and the installed runtime
archive without an environment override. A source extension in CMake's
`build/python/bindings` layout can also use that same build's `src` archive; no
other ancestor directories are searched. Installed wheels carry the archive in
`vecops/_sdk/lib`.

For a separately copied source/frozen extension, `VECOPS_MEMORY_LIBRARY` explicitly
selects its matching archive. An invalid or empty override raises an error instead
of falling back to another build. The selected archive's content hash remains
part of the communication artifact identity.

Potential relay windows reserve address space but allocate only segments required
by registered plans. Growth retains old root receipts until all ranks acknowledge
the replacement generation. Stable replay uses the existing shared control
protocol without capacity-file transactions. Normal process-group shutdown
drains local work, unmaps imported aliases and waits for all-rank stopped
acknowledgements before refunding roots. An abort without that proof retains its
receipts conservatively; dead owners remain visible to the authority.

The `communication-policy/0.1` TOML is independent of the machine template:

```toml
schema = "communication-policy/0.1"
[communication]
algorithm = "auto"
relay_threshold_bytes = 1048576
minimum_gain = 0.05
sync_warmup = 3
sync_rounds = 7
# calibration = "routes.json"
```

Group initialization exchanges public rank-agent grants, payload pool IDs,
actual launch worker counts and resource connections. `CommunicationCompiler`
derives local partitions for explicit tuning from shared directed fabric cuts. Arbitrary pool,
agent and resource names work; no hierarchy labels or memory kinds are parsed.
Unequal group sizes and unequal directed rates are supported. A resource local
to one branch can be nontransitive across the initial full group: defer that
resource while another proven cut establishes its enclosing branch, then
recheck it within the refined groups. If no proven refinement can advance and
an unresolved resource remains, discard the hierarchy conservatively. Crossing
valid cuts and unprovable routes retain the flat candidate and report
`missing_facts`; local deferral does not manufacture their intersections.

An optional `communication.all_to_all` table calibrates shared-memory copy
concurrency. `fabric_rule` names an opaque rule in the active memory resource
graph. The policy compares directed remote peer and lane pressure against its
measured floors. An eligible packed push restricts destination peers per wave.
An eligible packed pull restricts the copy lanes within the existing team.
The optional `payload_service_rule` qualifies both services of every payload
pool. The supplied CPU calibration applies to the measured DDR service.
Size windows match bytes per peer. A missing route, an unmatched size or a
group below the measured pressure uses full copy concurrency. Existing
materialized AllToAll uses the same planner when the policy explicitly sets
`staged = true`. The supplied LX2 calibration covers the one-copy lease paths.

Packed `PageExchange` can copy from a private contiguous tensor into a
destination lease with `push_from`, or publish a filled source lease and copy
into a private contiguous tensor with `pull_into`. The push consumer must
retire the lease after its last reader. Both helpers are eager resident-team
calls. Graph replay can adopt stable page aliases when its preparation proves
the interval and ownership required by the shared-page protocol.

The native range planner selects AllGather fanout using the group topology
and modeled resource contention. A cold native-barrier sample or configured
`stage_us` supplies local relay stage overhead. Alternatives need comparable
cost evidence to displace the direct candidate. For a prepared operation,
`backend(group).route_receipt(handle)` reports the selected edges, transfer
dependencies and available cost estimate. Explicit tuning and shared
publication can use the observed placement of a `PreparedProgram` or fixed
external CPU pages. Capture prepares the plan once, and hot replay runs the
native commands.

`algorithm="flat"` keeps the direct route whenever it is reachable.
`Hints(copy_levels=(0,1))` provides an explicit route for the generated
coarse-to-fine partitions. The automatic planner compares fanout when the
direct route's incoming or outgoing bytes at any one topology-domain boundary
reach `relay_threshold_bytes`. Independent shards can contribute to the same
boundary. Set `relay_threshold_bytes=0` in tuning and deployment policy to
compare small transfers as well.

Empirical calibration may replace the reference cost comparison.

The same matched communication profile can select a sharded FP32 SUM for an
exact packed payload size. A case such as
`{"key":"sum/7864320","selected":8}` selects owner shards and caps the input
publication at eight local copy tasks. This count applies only to the SUM
input. Each rank reduces its own contiguous shard in rank order and publishes
it in a separate MemoryRuntime-managed result segment. The result sizes and
lifetimes are part of the graph workspace when a graph binds the plan. With
no matching SUM case, the replicated reduction remains the default. Author
SUM cases from measurements on the profile's participating ranks, CPU grants
and transport build.

The memory runtime's optional TOML overlay is separate from communication's
consumer-specific calibration. `native.open_runtime(hardware_file,
calibration_file=..., options=...)` loads the supported
`memory-calibration/0.4` subset: access read/write curves, copy transfer
curves/cases, and copy write coefficients. Unsupported compute/triad/fallback
models are errors rather than ignored fields. The complete historical design
examples contain additional models; they are not interchangeable with this
executable subset. See `docs/MemoryResourceMigration.md` for the schema and
provenance rules.

For a known workload, create `native.CalibrationControl()`, assign its actual
`cpu_cores` and opaque `implementation`, then assign
`options.calibration_controls = {agent_id: control}` on a
`native.LinuxRuntimeOptions` instance before opening the runtime. Bound STL
mappings are Python copies; editing a dictionary returned by a property does
not update its C++ owner. This is a construction-time workload contract, not an
inference from CPU grants or execution slots. Missing or mismatched controls retain hardware
reference estimates. `runtime.performance()` returns a detached dictionary with
concrete target bindings, profiles and resolved route cases; editing it cannot
change the runtime. A measured curve does not promote a mixed estimate involving
reference physical resources to calibrated quality.
`tuning.tune_all_gather` measures AllGather materialization. A scoped AllGather
consumer uses the common transfer planner. It can read a stable snapshot
directly when its backing and execution domain are known. An eligible
cross-socket view additionally requires a single remote reader and comparable
costs for the declared read count and a local copy. The planner materializes
other inputs before invoking the consumer.

The AllGather tuner uses the first candidate as baseline, rotates candidate order
and retains all max-rank round timings. The initial median-time winner is fixed
before confirmation.
With at least five rounds, unanimous paired gains above `minimum_gain` may select
it only when both median(paired gain)-2*MAD and the all-sample mean-time gain
also exceed that minimum. This margin is a heuristic, not a confidence interval.
An otherwise plausible uncertain winner receives at most one additional batch
of five baseline/winner rounds, alternating order. All five new rounds must beat
the minimum; at least 90% of all paired rounds must win, and combined robust and
mean-time margins must pass. No other candidate is retried or substituted after
confirmation; inconclusive cases retain the baseline. Three-round tuning therefore
requires confirmation before selecting a non-flat route. A case whose maximum
possible confirmed win ratio cannot reach 90% remains flat without extra work.
`noise_fraction` keeps its historical full-range/median diagnostic definition;
it no longer vetoes a route by itself. `selection` records the reason, fixed
winner, initial/confirmation/combined statistics and actual per-candidate round
counts. All raw samples, including adverse tails, remain in the profile. `write_profile` writes rank-zero
JSON evidence atomically and installs the same table on all ranks. Profiles
use schema 2 and match stable CPU/architecture identity (including available
microcode and firmware facts), kernel, frequency policy, ordered rank CPU grants,
worker counts/binding configuration, resource graph, policy and transport binary.
Job-local capacity lock identity and boot UUID are excluded only from this
performance projection. The complete `backend.tuning_context`, live same-host
and shared-capacity checks, and captured group/alias authority remain unchanged;
the profile also records its original full context as `runtime_context` for audit.
`tuning.profile_context(backend)` returns a detached performance match context
for `load_profile`; it is not a mapping permission. Explicit thread-pool CPU
lists or runtime-discovered grants take precedence over a caller mask narrowed
by OpenMP. An authoritative nonempty CPU grant may have fewer CPUs than workers
because native workers may share granted CPUs; only an undersized caller-only
fallback mask is rejected as incomplete. Missing stable CPU evidence or a complete team CPU grant prevents
profile creation/application. Old schema-1 profiles are rejected and need fresh
calibration. Stale profiles fall back collectively; unreadable or inconsistent files
fail collectively. `VECOPS_COMM_TUNING_TAG` invalidates manual clock changes not
reflected in sysfs. These measurements cover the measured operations; complete
inference still needs its own performance check.

An upper compiler can call `tuning.consumer_requests(captures)` after native
compilation and before executable binding. It returns deduplicated opaque
operator/specification and source/output geometry requests in observed order,
with their existing control groups. The query creates no plans, payloads,
workspaces or mappings. It does not execute the opaque consumers.

`configs/communication/default.toml` is the portable default. For example:

```sh
torchrun --nproc-per-node=8 benchmarks/comm/TorchCollectives.py \
  --backend vecops --config configs/communication/default.toml \
  --cpus rank-cpus.json --tokens 768 --batch-dim \
  --iterations 20 --tune-profile routes-768.json --output timing-768.json
```

`benchmarks/comm/ResidentGranularity.py` compares materialized AllGather and
AllToAll graph replay across chunk sizes, using the configured memory pool,
rotated order and maximum-rank medians. It retains the same physical native
pool for every policy; allocation, capture and warmup are outside the clocks.
Bind each child **before Python/library startup** when studying code/data NUMA
placement. This probe measures collective replay, not complete inference or
pure copy instructions, and its winning chunk still needs model validation.

The profile only covers measured layouts. `SharedExchange.py` separately
compares the joint producer + AllToAll + consumer cost for private, source-placed
and destination-placed outputs under native graph replay, including reuse=1/4.
A synchronization-only microbenchmark cannot establish the benefit of aliases.

Additional policy keys are `initial_capacity_bytes`, `chunk_bytes`, `timeout_ms`,
`copy_schedule` and `early_snapshot`. A calibrated `[communication.small_copy]`
table takes positive integer `max_bytes` and `chunk_bytes`. Prepared collectives
use that chunk size for generic CPU copy jobs whose logical byte count is at
or below the limit. Larger jobs use `communication.chunk_bytes`. The limit
applies to each copy job, including ragged peer copies and relay segments.
Row-owned copies, dedicated reduction work and SDMA retain their own scheduling.
Unknown keys, including old hardware
hierarchy sections, are rejected. Actual page placement and permissions belong
to `MemoryRuntime` and its Linux backend. `Options.threads` selects participating
lanes in the existing vecops native pool, not a second communication pool.

At group startup the rendezvous Store shares host topology and frequency policy
among ranks with the same OS view and topology template. Rank-local CPU grants,
payload pools and transport selectors are still evaluated independently.
Groups proven host-local by the MPI roster omit network discovery. They include
per-rank performance placement in the initial member exchange.

Tagged `torch.distributed.isend` and `irecv` move one contiguous CPU tensor to
an explicit peer on the same host. Shared-memory payloads use the group's
payload pool and Torch Store carries their descriptors and completion flags.
Messages to a given peer with the same tag match in submission order.
Call `prepare_point_to_point(max_payload_bytes, slots, group=...)` collectively
during preparation to reserve rank-local send slots, before graph memory
admission. Each send holds one slot until the receiver drops its mapping and
acknowledges. A sealed group requires prepared staging, and a prepared group
rejects over-bound messages or too many outstanding sends. Dynamic send-root
growth remains available on unsealed groups without a staging contract.
Post sends before waiting on receives in a bidirectional exchange, and wait
for both requests before shutting down a group. Receive progress occurs in
`Work.wait()`. Abandoning a request aborts the communicator. The backing stays
owned until all peers acknowledge stopped access. Payload snapshots use the
CPU copy backend.

For a known schedule, `prepare_point_to_point_edges(edges, group=...)`
agrees on the ordered `(src, dst, tag, nbytes, dtype)` descriptors and maps
the snapshots on both endpoints before execution. Its ranks are relative to
the selected communicator. Prepared tags use shared sequence counters and
reuse their backing once both requests finish. Every concurrently live
transfer needs its own edge. The `send` and `recv` wrappers accept
`async_op=True` and return a request whose `wait()` returns the input or
receive tensor. Send submission snapshots the input and receive wait
materializes the output. Graph replay and borrowed receive views require
additional lifetime support.

A prepared P2P producer runs as a graph compute operation between slot acquire
and send publication. The consumer runs after receive readiness and retires the
slot after its last read. Contiguous export uses the same recorded byte grid
as other prepared graph transfers.

Host-local asynchronous graph collectives use the same `comm.submit` and
`comm.await` actions as mixed-host transfers. Their shared publications and
receipts are prepared for the actual process group, including groups without an
MPI provider. When a transfer can separate its producer from its first reader,
the existing resident team executes the copy grids and waits in the graph
action; replay does not submit a second team for the communication. A host-local
request with an immediate wait, or an intervening operation that may wait on a
peer, uses the ordinary synchronous collective. A split graph request can leave
work pending during independent compute; progress still depends on the selected
CPU/device path and available agents.

Standard c10d operations include CPU strided AllGather/AllToAll, contiguous
single-tensor variants, broadcast, barrier, ragged gather through
`all_gatherv_into_tensor`, and FP32 SUM all-reduce. Local strided outputs cannot
overlap internally, and distinct output regions must be disjoint. Wire dtype,
counts and sequence are validated across ranks. Inputs may alias outputs because
publication completes before materialization. A single-rank CPU AllToAll
copies contiguous disjoint spans directly. An identical input and output needs
no copy. Partially overlapping and strided views continue to use a staging
buffer. All outputs remain private, materialized tensors: hints never authorize
shared aliases.
`all_gatherv_to` selects which ranks materialize the joined tensor. All ranks
publish their shard and ranks outside the receiver list pass an empty output.
`broadcast_metadata` parks readers in the rendezvous store until small JSON
metadata is available. It is an eager control operation for inputs such as
output schemas.
`Hints(copy_levels=(0,1,0))` explicitly overrides a value AllGather's per-level
route; other backends ignore it. The number/order matches the generated resource partitions. Other c10d backends ignore these
performance hints; the value facade uses native functional collectives during
vecops graph capture, including its Gloo fallback.

`vecops.distributed.host_groups(group=None)` partitions the current communicator
into ordered tuples of world ranks by physical host. MPI bootstrap uses the
same verified membership for representative exchange. The query creates
no communicators and grants no additional memory access.

For a cold, immutable broadcast inside a vecops process group, use
`publish_readonly(tensor, src=0, group=None)` or batch multiple tensors with
`publish_readonly_tensors(tensors, ...)`. Only the group-relative source passes
contiguous CPU values. Recipients pass `None`. Allocation-domain members share
one physically backed slab, with even stripes across their authorized preferred
pools. Each returned tensor keeps its own storage extent and a read-only mapping
of the common slab. Packing source tensors and materializing replica slabs or
private outputs use the runtime-compiled byte transfer grid. Tensor sizes and
strides are supplied at execution, so the same artifact is reused across layouts.
A prepared producer can instead write directly into a
shareable runtime allocation and call `publish_readonly_allocation`; peers can
omit shape and dtype. That operation opens source pages without copying payload.
It requires every reader to have a grant for the source pools.
When all ranks produce disjoint rows, `publish_readonly_chunks(allocation,
shape, dtype, group=...)` concatenates their finished shareable allocations
along dimension 0 in group-rank order, without payload copies. Non-final
nonempty chunks must fill whole common mapping pages. Empty chunks use
`None` for the allocation, and the last nonempty chunk may end partway
through a page.

By default, publication tries even stripes and falls back to an adaptive layout
within the same authorized pools if the fixed layout exceeds the planning budget.
`optimize_placement=True` compares single-pool and striped layouts against
the declared readers' modeled access costs upfront. With the additional option
`across_domains=True`, one slab may use authorized preferred pools across the
group. Use a measured end-to-end consumer workload to qualify that placement.
Both variants are synchronous preparation APIs. Use a private copy when consumer
code needs writes. After dropping all local tensors and aliases, applications may
synchronize the group and call `reap_readonly_publications` before closing the
group to release retired publisher charges. The next publication also performs
this reaping. All handles are exchanged as allocation identities and offsets.

Eager `async_op=True` retains tensors and queues work. A dedicated communication
worker can progress admitted MPI and SDMA requests in the background. `wait()`
also drives any remaining compute stages on the caller's team. Overlap depends
on when each plan's requests become ready.
A graph communication node drains any older queued work before execution.
Use the facade, or `vd.launch(...)` from a graph adapter, to record the mutable
native `vecops_comm::run` operation. Capture builds immutable layouts, copy offsets
and an owned plan handle. Replay rebinds addresses and executes that plan without
Python/c10d Work construction or layout planning. Preserve the owner mapping
returned by `vd.native_operators()` when compiling an explicit graph. A plain
unadapted c10d call is not a graph-capture interface.

For a native execution provider, graph lowering prepares `run` and eligible
`consume` effects as `VecopsPreparedKernelV1` plans. Their static TensorLists
are flattened cold; each graph node retains its own pointer bindings even when
several nodes reuse the same communication descriptor. Stable graph scope and
communication occurrence also identify each resident collective invocation and
are compared on both the cold route exchange and the hot protocol. Consecutive compute,
communication and compute plans with the **same physical pool** share one
resident team. Copy tasks execute directly on its lanes; one lane publishes and
polls cross-process epochs while the remaining lanes wait at a local cancellable
barrier. No nested pool submission or Python/c10d dispatch is needed inside the
island. This removes launch/join overhead, not collective dependencies or reader
lifetime constraints. All participating readers finish before publishing `done`.

Mixed-host resident collectives lower their route into paired submit and await
actions. Physical byte-range proofs and graph-owned staging fix each action's
buffer contract at preparation. Compute lanes run the explicit pack, copy and
unpack grids. The rank's progress owner advances the active MPI request
descriptors and releases source and receive receipts to the graph caller. If
configured without a dedicated worker, the caller advances the same transport
state between graph stages. The same planned requests run with either progress
owner. Lowering places explicit tensor packing, copying and reduction on compute
lanes and emits point-to-point byte transfers for cross-host communication.
MPI may perform internal CPU work while submitting or progressing those
transfers. This is a transport cost and does not change request admission.

An MPI relay can write to a planned domain ingress when its backing pool
and the local reader domain are known. The route records its writer, backing
owner, pool and byte extent separately from the caller's output. The shared
allocation is charged to that pool. Eager and Graph bind the same route, and
the submit action acquires the destination lease before posting MPI. If the
previous generation still owns the slot, MPI receives into the packed output
and the compute team publishes the bytes through a Vec copy. After a direct
shared receive, its publication becomes visible to peers and a Vec copy
materializes the local output. Transfer receipts record these dependencies
and the conditions under which each grid is needed.

A borrowed consumer joins this team only when it exposes a compatible recorded
prepared kernel. Its internal grids execute on the existing lanes, with an
owned pointer table that is valid only until all readers join. Opaque consumers,
complex-wire collectives and nonresident providers retain the ordinary native
operation. ATen work still ends a resident island.
Profilers expose `vecops_comm::resident_run`, `resident_consume` and
`resident_consumer_kernel` scopes on the protocol lane. These overlap the parent
native island and must not be added to it as independent wall time.

After all plans have been exercised to provision windows, `vd.seal()` freezes
both window growth and new plan registration. Do this only when no further model
shapes or collectives need preparation. `vd.statistics()` reports calls, plans,
capacity growths and copied bytes. The initial implementation limits each group
to 256 ranks and 1024 distinct cached plans. Groups are serialized; concurrent
execution of one prepared instance is rejected. Errors poison the communicator
and wake waiting peers; process loss is detected by the group timeout. Per-Work
finite timeout overrides and multi-host transport are unsupported by SHM.
Its collective progresses at wait and enlists the rank communication owner
for eligible SDMA copies. Cold initialization uses a Torch Store. The hot payload and control
protocol use shared mappings and acquire/release atomics, without Store traffic.

For eligible graph collectives, the compiler can start publication before
independent local work and leave the device copy in flight. Publication may
need peer arrivals, so the compiler keeps it at the caller's wait when the
earlier position crosses a peer wait. The planned workspace enables the split
only when every participant permits it. Process-group members capture the
same collective launches in order. During graph preparation they agree on
the split for each launch before opening its transfer schedule. An
ineligible member sends the entire site through the synchronous collective.

Prepared SHM graph collectives bind graph-planned publication and relay
storage for each site. A prepared session or standalone replay closes those
mappings collectively with its graph resources. The arrival edge orders
reuse within one participant group, including repeated replay. Early source
snapshots preserve their separate completion edge.

The native graph runs eligible CPU transfers straight into an affine strided
output when one edge defines the complete view and no relay needs its packed
form. The resident lanes finish writing that output before acknowledging the
shared publication. Planned device transfers and relays can still materialize
a packed intermediate. The graph's edge receipt identifies a direct layout
copy as `graph-strided-grid`.

### Explicit borrowing and page aliases

`consume_all_gather(source, output, operator_name, specs, owners=..., read_passes=0)` is one
native effect: publish, acquire source snapshots/domain replicas, invoke a
registered CPU consumer and retire its lease. The consumer signature is
`(Tensor addresses, Tensor(a!) output, int...) -> ()`; DSL optional `int?`
specialization parameters are also accepted when every concrete value is supplied.
The int64 address table exists only inside C++. All readers must join before it returns. Addresses
cannot escape into Python, caches, a later collective or another graph effect.
The output is independently owned; this can consume directly into a packed
matrix layout without a complete gathered intermediate. The graph keeps every
consumer compiler/DSO owner alive. This is an explicit contract, not something
`reuse="once"` authorizes automatically.

Borrowed resident consumers preserve the registered kernel's destination access
when preparing graph plans: an `inout` destination remains read-modify-write,
while an output-only destination remains write-only. A synchronous consumer may
pack an initialized owned destination before overwriting it, provided all reads
finish before returning and it retains no peer address. This does not change the
snapshot lease, publish/acquire/retire ordering, or read-only peer storage.

Set `read_passes` when the kernel contract specifies a known number of full
reads of each shard. In host-local plans this lets the planner compare
borrowing a peer's snapshot with materializing a local copy. The default
leaves read volume unknown. Algorithmic layouts and device admission still
constrain each transfer. Copy-method calibration uses proven source and
destination pools. Unavailable device samples retain the native path.

The graph compiler can bind a borrowed AllGather's private source directly to
owner-local shared pages. It requires a native write-only producer that defines
the entire dense page-aligned storage, a synchronous native consumer, and a
common resident team. The producer writes the shared backing before publish.
The consumer's address table refers to the read-only mappings of those same
pages. Retire follows completion of the consumer's last lane.

For eligible AllToAll, the compiler can bind a producer and its read-only
consumers to two layouts of the same pages. A peer block may be contiguous or
consist of regularly interleaved page-aligned stripes. With destination-owned
pages the producer writes each destination's block directly, and the consumer
reads local backing. With source-owned pages the producer writes local backing
and the consumer reads through peer mappings. Preparation reports the failing rank and phase.
Geometry, permission and capacity errors during admission of the chosen plan
propagate to every participant.

`communication.shared_page_profile` supplies measured producer-to-consumer samples for
an exact case. The case binds native binaries, layouts, routing and placements.
Use `with vd.calibration_scope("attention-reshard"):` at capture time to
distinguish regions that run identical kernels and collective layouts but have
different readiness or contention. Stable scope names also distinguish logical
collective sites during preparation and replay. They grant no alias permissions.
The graph selects a route before backing admission. It keeps one owned range
and binds the other logical storage to peer aliases. If private copies exceed
capacity, planning can evaluate a shared route using individually eligible
buffer placements. The resulting layout still has to fit the current budget
before admission. Standalone and model graph preparation close transport
requirements before admitting and mapping graph storage. Every member of the
declared preparation group participates, including ranks with zero local storage
requirements. Each transport provider binds on its prepared process group in
the agreed order. The cohort checks each stage before binding another provider.
A same-group barrier
after every last reader can cover the last-reader edge. Otherwise the graph
emits a last-reader rendezvous. That edge orders the next use of the physical
range, including the next replay's first write. Automatic lowering therefore
needs no begin phase. A standalone replay's `close()` and model session close
unbind derived mappings before releasing their backing. Explicit eager
PageExchange still uses its slot lifetime contract.
Set `VECOPS_SHARED_PAGE_AUDIT` to an output prefix to inspect candidate
and admission decisions. With auditing enabled, `VECOPS_SHARED_PAGE_CALIBRATE`
selects `copy`, `source`, or `destination` for a controlled measurement.
`VECOPS_SHARED_PAGE_CALIBRATE_KINDS` limits measurement to a comma-separated list
of `borrowed_all_gather`, `all_gather`, and `all_to_all`.
Calibration matches the native start and end of every measured interval,
including each loop iteration. A successful replay writes the execution count
for each configured site and a completion marker. Profile generation compares
routes only when site counts match in every replay and on every participating
rank. Regenerate older `vecops-shared-page/1` profiles from new recordings.

`PageExchange(block_shape, dtype, slots=1, placement="destination")` collectively
prepares fixed, shared AllToAll storage before capture. Each rank sees a
peer-major producer and a source-major consumer. Aliases are mapped once;
page tables are prefaulted cold. The first stride is page padded, including for
empty/small blocks, so kernels must honor strides rather than assume a dense
Tensor. `placement="source"` charges remote reads to consumers;
`"destination"` charges remote writes to producers. Physical pages follow the
owning rank's configured memory target. Consumer mappings are OS read-only;
writing them is a contract violation. The normal protocol is:

```python
exchange = vd.PageExchange((rows, channels), torch.bfloat16, slots=2)
# Construct before capture; capture/replay the following tensor program.
exchange.begin(slot)                         # waits for previous readers
producer_kernel(..., out=exchange.producer(slot))
exchange.publish(slot)                       # acquire every producer
consumer_kernel(exchange.consumer(slot), out=owned_result)
exchange.retire(slot)                        # after ALL readers have joined
```

These calls capture mutable `vecops_comm::exchange` effects with both aliased
storages as arguments. They cannot be DCE'd as pure view operations. Both slots
may be live together; reuse waits for each previous reader. Phase locks are per
slot, so a wait on one slot cannot prevent another slot from retiring. The 1–64 slots must
cover maximum simultaneous versions. There is no hot mmap, layout allocation,
payload copy or page placement. Copying an existing private Tensor into the
producer is allowed, but then that copy remains part of the workload; only a
producer writing this layout directly removes it. Page alias storage is not
substituted for writable or escaping c10d outputs. A consumer clone
is needed if its value must remain writable/live after retirement. Call
`exchange.abort()` if a producer/consumer fails outside a transport effect;
`vd.backend().abort()` cancels the whole communicator and its exchange regions.
Prepared exchange storage is group-owned until the process group is destroyed;
include all live regions/slots in the model's preparation memory budget.

For C++-only use, configure `VECOPS_BUILD_COMMUNICATION=ON` and consume
`find_package(Vecops REQUIRED COMPONENTS comm)` / `vecops::comm`. Pass a cold
bootstrap exchange callback and optionally an existing `VecopsThreadPoolV1` to
`Communicator::create`. Its `Options` must also hold a strong `memory_runtime`
and an opaque `payload_pool`. Same-host ranks share the capacity authority.
Host-local transfer setup can admit backing in ordered
`local_transfer_fallback_pools` when the preferred pool reaches capacity.
Peers import from the pool named by the actual backing. The Torch backend
derives these candidates from shared accessibility and mapping capabilities.
Prepare `Specification` instances and execute their pointer arrays, then call
collective `close()` after all readers stop to release shared roots. PyTorch is
not required for this C++ interface.

Regular peer-interleaved AllGather outputs use destination-row ownership:
one worker writes all peer fragments of a row, avoiding source-dependent work
imbalance and split cache-line ownership. Recognition (equal run/row geometry)
is cold-plan work; pointer rebinding is checked at execution. Ragged, irregular,
large-run and independent-output layouts retain generic peer scheduling.
The portable communication policy accepts the `[communication]` scheduling policy:

```toml
copy_schedule = "auto"      # default; "peer" selects peer scheduling
```

The CPU backend uses the public vec module for contiguous snapshots,
strided pack/unpack, hierarchical replicas and destination-row transport. Long
runs use four independent vector loads before their stores; predication handles
unaligned short fragments and tails without reading beyond the source. No libc
copy backend or instruction-selection setting exists. ISA selection occurs once
in baseline code, before worker callbacks: SVE, AVX512, AVX2 or the portable vec
implementation. The same source implements all variants; older CPUs never enter
unsupported instructions. Python wheels include both copy and cold-dispatch
sources and freeze the complete header set in the communication build identity.
`VECOPS_COMM_PROFILE_PHASES=1` enables diagnostic stderr records for completed
materialized and borrowed collectives. Set it before the first collective.
Each record identifies the rank, group size, epoch, logical site, operation,
and explicit copy payload. Its monotonic timestamps delimit arrival, descriptor
validation, send, readiness, relaying, and receive or borrowed consumption.
Copy and consumption intervals include their existing team joins. Use same-host
timestamps to compare rank arrival skew and separate uninstrumented runs for
latency measurements.

`backend.statistics()` exposes `row_copy_calls` and `row_copy_bytes`. Byte counters
count explicit payload, never actual interconnect traffic or consumer-kernel
reads. Layout/ISA selection does not alter peer synchronization, snapshot
lifetime, graph ordering or numerical data.

For protocol audits, `benchmarks/comm/instrument_protocol.py --source-checkout
<checkout> --output <new-private-directory>` creates an independent communication
source tree with opt-in C diagnostic hooks. `comm_diag_start()` reserves records
before inference; `comm_diag_stop(path)` disables capture and writes JSON after
inference. Use a single calling thread per process and match identical
communicator epochs across ranks. The records distinguish caller-only and
pool copy submissions, blocked waits by publication phase, descriptor cache
misses, capacity growth, capacity-equal mapping checks, and actual payload mmap
calls. Consumer execution remains a separate nested interval. These hooks are
absent from production builds. Copy submission wall includes worker dispatch
and completion; it is not a measurement of pure vector instruction time.

`benchmarks/comm/ScatterCopyLatency.cpp` and its Python driver isolate the
18 MiB / 72-task / 36-worker contiguous AllToAll payload on 920f-4. Link the
probe to the same communication copy dispatcher/ISA objects as the backend.
The default mode uses private destination slices explicitly allocated on each
peer's HBM, with no communicator or shared mapping. `--shared-buffer` instead
requires an isolated `instrument_protocol.py --snapshot-addresses` build and
an explicit local-HBM payload placement and `--pool-map`
JSON mapping from OS NUMA numbers to runtime pool IDs: it borrows the exact prepared
AllToAll source/destination addresses and runs the same payload without the
transport protocol. Additional blocks precede each copy with an untimed full
collective. All group/plan/input owners must remain alive through these probes;
the raw-address diagnostic is not a production API.

Select `--socket 0|1`; this benchmark intentionally uses 920f-4 OS numbering.
`--exec-workers` binds before exec, making `LD_AUDIT` group selection effective;
ordinary multiprocessing import/binding order cannot establish that guarantee.
`--placement` queries every source/destination page before/after each block,
records actual copy-code pages and `/proc/self/numa_maps`, without migrating
pages. `--pmu` adds per-thread user cycles/instructions; check nonzero PMU
running/enabled deltas before interpreting them. It also records per-thread
user/system CPU and voluntary/involuntary switch deltas. CPU accounting is not
an instruction-retirement clock: neither it nor user-only PMU counters alone
can distinguish every kernel/firmware/platform pause. PMU/accounting reads, page queries,
admission, allocation and full-output checks are outside the callback clocks.
Thread CPU clocks and per-lane record stores remain diagnostic overhead.
Executions may receive different physical pages: a reduction in rare tails
between fresh runs alone does not prove that a loader/placement change caused
it. The independently exec'd workers' file-backed atomic admission is solely
benchmark control, not the production collective barrier algorithm.

### Torch OpenMP resident teams (opt in)

Set `VECOPS_THREAD_POOL=torch-resident` before
registering kernels or creating a communicator to use one canonical provider
for source kernels, graph islands, and collectives. Its workers are Torch's
OpenMP team; it does not activate the native pool. A matched direct OpenMP
compiler adapter is required (Clang/libomp or GNU/libgomp). The packaged-GOMP
function-table fallback does not provide this extension. Prepare a new graph
when changing providers, thread budgets or worker affinity.
Compiler wrappers with nonstandard executable names are identified through
`--version`; a BiSheng `bisheng-cxx` wrapper is recognized as Clang. Runtime
and compiler binary identities participate in the provider cache key. The
provider honors the selected toolchain environment, `CXXFLAGS` and `LDFLAGS`;
these flags and include/library search variables are also keyed. Loading a
second OpenMP runtime is rejected. An explicit GNU compiler remains incompatible with
Torch/libomp. Select a matching Clang wrapper with `CXX`.

Resident execution requests exactly its prepared worker count. If OpenMP
dynamic teams or thread limits reduce that count, it rejects the call before
entering any worker callback rather than deadlocking a barrier. Worker errors
cancel all local barriers and are rethrown after every OpenMP worker joins.
The provider can be reused after failure; a failed communicator remains poisoned.
Single-worker teams also count as nested callbacks, through the C10 guard;
logical tasks submitted inside them execute serially on the calling worker.
`OMP_WAIT_POLICY`, `KMP_BLOCKTIME`, `OMP_PROC_BIND` and `OMP_PLACES` must be
selected before runtime initialization and benchmarked with the full model;
active waiting may compete with native/ATen work when providers are mixed.

The communication policy `communication.early_snapshot=true` opts AllGather into
early local publication: after previous readers retire, a rank copies its
source while other ranks may still compute. The ready acquire precedes
descriptor validation and every output/borrowed read. No collective uses
background copy workers; AllToAll retains validation before remote writes.
This can hide publication under peer arrival skew; it does not remove that
skew or promise less waiting in every individual phase counter. Evaluate
whole-model and last-arrival-to-completion latency, not just arrival wait.

Replica ingress targets are planned once from the actual partition membership
and per-source payload bytes. Each remote source is assigned to the least-loaded
local member, with global-rank order breaking ties. Interleaved rank numbering
and unequal group sizes do not concentrate traffic through `source % members`.
Every member independently derives the same immutable routing table; replay
only reads it. This balances modeled payload bytes, not measured fabric load.

Resident collectives join the local team at copy-preparation and actual copy
completion boundaries. Leader-only ready/relay publication flows directly into
the following preparation join. Barrier-only and borrowed-output phases omit
copies using immutable operation properties. A dynamic zero-task check cannot
skip a join: a fast leader could overwrite the next phase's task metadata while
a delayed worker still reads it.
Relay branch decisions are immutable prepared-plan properties, so workers never
read an unpublished leader decision. Cross-process publication and reader
retirement ordering are unchanged.

Prepared pointwise lowering also supports guarded scalar square/sqrt and
scalar fills without reading uninitialized output. Functional scalar outputs
retain their captured zero-dimensional Tensor metadata; only the native ABI
uses a one-element logical view. Short `sum(dim=-2)` reductions of up to 32
floating values and contiguous feature panels divisible by 64 use one
row/panel grid with float accumulation and the original output dtype. Other
axes, integer masks, long reductions and unsupported layouts retain ATen.
Reduction order is explicit and must be numerically validated; no bitwise
equivalence across all Torch implementations or ISA widths is promised.


Graph control values with a captured one-element `int64` Tensor and a Python
integer offset can lower `add` to one native grid. The grid preserves full-width
integer wrap and executes in tape order before consumers read the value; it
does not convert random seeds through floating point. Other integer operations
retain ATen.

### Flattened Tensor replay

`replay.run_tensors(tensors)` accepts an already flattened sequence in capture
leaf order when every captured input leaf is a Tensor. Static non-Tensor leaves
require the ordinary `replay(*args, **kwargs)` entry. Outputs retain their
captured container structure and ownership/alias policy.

This entry avoids Python pytree construction and duplicate Python Tensor
metadata queries. It still rejects Tensor subclasses, checks inference/context
and reentrancy, and runs the same C++ input/state guards for dispatch keys,
names, metadata, storage sizes, storage aliases and overlapping byte ranges
before any graph operation. Dynamic input addresses are rebound on each call;
this is not an unchecked pointer-only entry or an invariant-content promise.

For a diagnostic replay, pass `profile_native_island=<index>` to select a
zero-based resident island in execution order. `replay.native_island_operators()`
lists the ordered operator names at those same indices so a profiler can select
an island before running it. Its kernel count is available
in `allocator_policy['resident_island_sizes'][index]`. This list contains merged
resident islands of at least two kernels. The existing `native_island_sizes`
statistic also includes singleton native plans. The call returns the usual
output and one row per kernel and lane. Rows contain the kernel index,
operator, lane, monotonic start time, elapsed time, time inside the existing
team barrier, and barrier count. Time fields use nanoseconds. This mode
adds clock reads to the selected island and leaves its barriers in place.

### Resource-backed graph memory compilation

`vecops.planner.BufferRequirement` represents both tensor storage and native
operator workspace. `GraphMemoryCompiler` consumes the runtime's immutable
resource view, current budget snapshot, placement/mapping capabilities and cost
queries. Pool and agent names are opaque; the compiler has no tier or CPU
hierarchy types. Missing consumer/cost information remains unknown.

Within a packing attempt, requirements with the same extent, ordered pools
and consumers, traffic, and backing constraints reuse their ranked single-pool
candidates. Explicit placements and automatic shared striping are evaluated
individually. Every placement still checks current slab capacity. Repeated
first-fit queries reuse a lower bound on the offset while their slab only
gains ranges. Repacking after range removal starts with a fresh bound.
The native memory binding stores transient interval nodes and first-fit
scratch in slab-owned arrays. Installations without this binding use the same
half-open interval and placement rules through the Python fallback.
When page alignment forces a compact retry in the native runtime, both passes
can reuse exact queries tied to the same resource view and cost context.
The native runtime prepares contiguous geometry once per automatic pool,
backing mode and access set. Every size is rounded with the resource model's
checked page charge. A striped policy always uses its full cycle, even when
a particular small allocation would occupy only one segment.

`GraphMemoryCompiler.prepare_model(..., layout_cache=cache)` can publish and
restore address-free layouts for ordinary native buffers. The caller's cache
identity must attest the model and immutable runtime cost contract. Restoring
requires the same linked buffer contract, compatible bounds for both accepted
and rejected packing decisions, and matching estimates for competing recipes.
Each entry can retain up to three observed capacity variants. Only a
successful materialization publishes a newly solved entry. This includes
initialization and binding external workspaces. Closing an unmaterialized
proposal drops the pending write. A physical rejection can narrow the
preferred search interval for a group. The resulting layout may be restored
within that observed range but must pass current minimum capacity, quota,
shared constraint, estimate and reservation checks. Additional headroom
outside the range reopens the choice. Attempt numbers are diagnostic.

Distributed graph preparation publishes immutable, content-addressed local
shards followed by an ordered index. Peers compare their shard vector and
index before using it. Lost shards, concurrent torn publications and member
changes force a miss. A cached rejection releases dependent grants before
resampling. Only the first rejection can retain a disjoint allocation domain
without communication, workspace changes, rewrites or borrowing.
`memory_program.layout_events` in session statistics distinguishes proposal
outcome from admission, including per-attempt planning CPU, reservation time,
physical rejection details and native timing deltas. Shared wait and physical
sampling are included in capacity time. All native counters use nanoseconds
on the submitting thread and must not be added to their parent intervals.
An optional cache attribute `headroom_slack_bytes` defaults to zero. A positive
value lets a feasible cached layout survive an increase past an observed
group or pool rejection bound by less than that many bytes. Exact variants
take precedence. Lower bounds, shared constraint bounds, and all live
estimates still apply. This can retain the previous placement when a small
increase in capacity would change the fresh packing decision.
The current runtime validates the recipe, closes communication capacity and
reserves the live grant. A cache miss or rejected restored proposal returns to
ordinary packing.

When graph packing exhausts a buffer's candidates, the compiler can retry
with explicitly placed and single-pool buffers first. For a graph with up to
64 allocated buffers and no automatic shared striping, a spill to a lower-ranked
modeled pool can trigger one additional packing order based on estimated
savings per byte. It keeps that alternative only when moved buffers have
comparable costs, the total modeled cost falls and the complete recipe passes
capacity and mapping validation.

Larger graphs can try up to four high-cost spills. Each trial considers only
the spill's selected and preferred slabs and at most eight movable neighbors
with overlapping lifetimes per slab. The trial preserves the pools and offsets
of fixed, externally visible, shared and cost-unknown buffers. It reuses the
first strictly cheaper recipe that passes full validation. Both kinds of trial
run during preparation.

```python
from vecops import memory, planner

runtime = memory.default_runtime()
view = runtime.view()
consumers = tuple(agent.id for agent in view.graph.agents
    if agent.id in view.executable_agents and "host_load_store" in agent.capabilities)
lowered = capture.prepare_torch(borrow_outputs=True)
requirements = lowered.memory_requirements(consumers=consumers)

# framework_pool_id is an allocatable pool ID chosen by the application.
# The recipe helper takes its concrete MemoryPool description.
# This reserves capacity, not physical placement of ordinary ATen allocations.
framework_lease = None
if lowered.framework_requirements:
    framework_pool = next(pool for pool in view.graph.pools
        if pool.id == framework_pool_id and pool.id in view.allocatable_pools)
    recipe = lowered.framework_budget_recipe(framework_pool,
        participant=runtime.participant)
    framework_lease = planner.reserve_recipe_latest(runtime.native, view, recipe)

compiler = planner.GraphMemoryCompiler(runtime, view, runtime.snapshot(view))
program = compiler.compile(requirements)
prepared = program.prepare(runtime, view)       # virtual addresses only
prepared.admit()                               # pending physical capacity
prepared.materialize(external=external_tensors) # roots + mappings + state copies
replay = lowered.compile(runtime=runtime, view=view, memory_program=prepared)
```

Describe and bind the same lowered plan: lowering again with different
`borrow_outputs`, pointwise or donation options can change its storage contract.
Keep `framework_lease` until all framework users stop; it is independent of the
managed Program backing. For a joint model, budget framework peaks over the
combined schedule rather than summing independent graph reservations.

The caller supplies actual executable consumers for meaningful bandwidth costs.
The external map uses storage IDs for borrowed inputs/state; these buffers are
not charged again as owned roots. Native workspace descriptions use IDs
`kernel:<instruction ordinal>/<workspace name>` and are prepared without physical
allocation. Native workspace symbols include a stable slot ordinal as well as
the optional debug label, so two equally named buffers remain distinct.
Metadata-only kernel plans activate with addresses selected by this same
program. Replay reuses the requirements of fixed source-kernel leases and
checks the live address and capacity when activating buffers. Providers with
placement-dependent workspaces are described again after placement.
By default a provider's retained workspace remains live for the whole
model program; only proven transient workspace can reuse storage across calls.

For multiple serialized graphs, call `compile_model(programs, calls,
serialized=True)` with a requirement tuple per graph and `ProgramCall` objects.
`ProgramCall.bindings` links local storage IDs to shared model identities, for
example an initializer output and a steady-graph input. Unlinked transient
storage can reuse offsets across calls; linked producer/consumer storage stays
live through the intervening gap. Pass `memory_call=call.id` when compiling each
capture against the shared prepared program. Without the serialized contract,
all calls conservatively overlap, even if their local event numbers differ.
Repeated calls use explicit repeat counts and weight access traffic by that
count. For serialized calls with identical bindings and no interleaved calls,
strictly internal lifetimes fold onto one iteration. External input/output/state
ranges cover the entire repeated call domain, preserving tail-write/next-head-read
backedges. An internal buffer cannot be used after its call returns; escaping or
loop-carried state must be external or retained.

`call_time_domains(programs, calls, serialized=True)` exposes those integer time
domains. `compile_model(..., scoped_requirements=...)` also accepts requirements
with explicit model-global time offsets. `ScopedNativeLease` is the lifecycle
adapter for native state with a bounded activation span:

```python
scope = planner.ScopedNativeLease(lease, prefix="phase-workspace",
    lifetime=(phase_begin, phase_end), allowed_pools=working_pools,
    consumers=actual_consumers, execution_count=logical_calls)
# Include scope.requirements() as scoped_requirements of the joint Program.
# After the Program is materialized, at the real phase boundaries:
scope.activate(prepared)  # constructs/initializes this native instance now
# Execute every user of the instance, including its synchronous consumers.
scope.suspend()          # stops/destroys the state before its pages are reused
```

Here native `retained` still protects state throughout the instance's active
span. Delaying initialization and enforcing the stop boundary make physical
reuse safe; changing the retained flag without these lifecycle operations does
not. A signature used in separated phases stays live through the intervening
phases. Unscoped instances keep whole-program retention. The AF3 adapter applies
this protocol to uncaptured eager native workspaces; captured graph-native
retained workspaces currently keep whole-program retention.

Both `native_workspace_requirements` and `ScopedNativeLease` accept an exact
positive integer `execution_count` (default 1). It multiplies the per-call
workspace traffic estimate, including the one-pass fallback when native traffic
is unspecified. It leaves bytes, replicas, alignment and liveness unchanged.
The AF3 adapter passes the metadata discovery's full logical eager call count,
including enclosing recurrence weights, exactly once. This gives eager and
captured calls the same traffic accounting without treating repetitions as
additional physical allocations.

Use `Runtime.contract_fingerprint()` for a compact cache key of the public
resource contract. It covers the resource graph, process grants, configuration
and hard limits. Use a current snapshot for capacity admission.

Planning caches only exact placement/access queries within one compilation:
size, mode, page pattern, complete endpoint segments, consumer, payload, view
epoch and execution-slot context remain part of query identity. It does not
extrapolate another payload's cost. Capacity admission uses a fresh ledger
snapshot. Retained spatial ranges are indexed separately from transient event
intervals without changing traffic-based placement priority.

`tools/memory/migration/ReplayPlanner.py` replans a trusted local
`programs/calls/serialized` pickle without numerical inference or physical
allocation. It writes a JSON timing/capacity report and the canonical TOML recipe;
the migration source/native overlay can be used to select the implementation.

`program.dumps()` emits canonical TOML with integer offsets and no addresses or
handles. `planner.audit_plan(program)` prints logical bindings, offsets, backing
charges and explicit state initialization copies. Small same-placement buffers
share page slabs; independent mappings and exports get exclusive page envelopes.

`GraphMemoryCompiler(..., preferred_alignment_bytes=None)` keeps the R33 default:
for allocated buffers of at least 1 MiB, packing prefers an offset aligned to
the placement's logical page quantum as well as the requested alignment. An
explicit hint must be a positive uint64 power of two; it replaces that soft
quantum preference with `max(page_bytes, preferred_alignment_bytes)` only for
those large allocated buffers. Stronger requested alignment and interleaved
placement periods still apply. The hint is not a hard buffer requirement. This is a
soft preparation heuristic: if its padded demand does not fit, the same
placement is tried with compact packing before considering another pool. A
planning-capacity failure of the complete preferred layout, including its final
physical estimate, retries once from empty slabs with compact packing throughout.
This retry uses the same planning inputs and allocates no backing; provider,
permission and validation errors are not retried. Requested alignment remains a
minimum. Concrete offsets, automatic pool choices and root extents may change;
no unchanged capacity total or performance improvement is promised. Small
subpage buffers keep compact packing. No work is added to numerical replay.

`BufferRequirement.alignment` is a hard minimum on the absolute allocated buffer
address. Each slab's `VirtualRegion.base_alignment_bytes` carries the maximum
requested alignment (and at least its page quantum) to VA reservation. Zero on a
manually constructed region means the existing page-aligned default. The base
minimum is independent of `page_bytes`, mapping lengths and physical-capacity
charges: a 64-byte buffer may have a 4 MiB aligned VA in one ordinary logical
page. A nonzero base minimum must be a power of two. Existing large Linux
reservations retain their THP alignment preference even with the default.
Preparing a stronger recipe against an older, weaker base guarantee is rejected;
a stronger prepared base may satisfy a weaker request. No live-address-dependent
offset patch changes the compiled recipe.

Output-cache copies accept explicit `target_program` and `target_bindings` from
the model placement policy. Source input aliases must be redirected together;
consumer writes, physical aliases with other operands and opaque asynchronous
uses prevent relocation. No destination capacity is allocated implicitly.
Preparation requires writable destination receipts and proves that distinct
cache sources have disjoint physical destinations. It also checks all supplied
source outputs, producer state and other live consumer operands. Different
virtual addresses do not prove independence: remapped aliases are compared by
their backend-certified backing identity and offset. Incomplete physical
receipts are rejected. These checks add no query to replay.

Graph templates persist address-free IR, schemas and symbolic model/input
bindings. Restoring them reacquires current owners, then runs ordinary guards.
Compact graph rows can be materialized as a batch by the Python extension.
The resulting graph uses the same record types and structural validation as
the portable loader. The persistent cache requires the current checksummed
envelope and treats older formats as misses.
The extension also decodes the compact instruction operand table in batches.
The decoder restores logical tensor references and constants. Operator schema,
current registration ownership, aliases and transport resources are checked
and bound by the ordinary restoration path in the current process.
Related metadata tapes can share one state inventory during restoration.
The model's attribute and registration bindings stay fixed for the batch.
Each tape validates its own arguments, live tensor geometry and storage aliases.
Opaque ATen allocation interiors remain owned by the framework.

## Shared preparation policy

A metadata trace registers resident storage independently of FakeTensor
conversion. Supplemental regions materialize an entire alias group on demand.
An input view of a parameter and a directly returned buffer count as uses.
The conversion index belongs to one metadata mode.

`GraphCapture.prepare_torch()` validates and lowers once. The resulting plan
describes resource requirements and its `compile()` binds one executable.
Static and dynamic programs bind through the same CPU image interface.
Capacity retries release cold variants in LRU order, reusing the plan after
a physical failure. Symbolic shape checks continue to run before invocation.

Set `graph_directory` on `BuildSession` to write per-rank graph IR and placement
reports. Set `profile_directory` independently for diagnostic Python profiles.
A deployment with multiple target widths can run
`python -m vecops._installation --workers 1 8 36` at installation. The widths
refer to execution teams. Build parallelism is independent.


```python
with vecops.BuildSession(parallelism=16, report_path="build-session.json"):
    # Bootstrap/parameter packing, native request discovery, then real graphs.
    result = vecops.precompile(model, example, parallelism=16)
    # GraphCapture.compile_torch and output-transfer preparation inherit jobs.
```

BuildSession is separate from `collect_compile_requests`: real eager capture
executes bootstrap kernels, whereas the request collector short-circuits them.
The session stores content identities, not tensor addresses or bound owners.
Do not mutate build inputs during the context; start a new session after edits.
One independent context may be active per process; its worker contexts share
one actual compiler/linker budget. Ready kernel/bridge builds may overlap, and
an integration can prewarm the graph executor during request discovery. Compiler
objects remain reusable across sessions through a process-local launcher route.
Content and include-resolution guards are checked before publication. The
session report separates capture, lowering/binding, source costs, and individual
validation leaves. Graph preparation still honors initializer-to-steady
cache binding dependencies. Compilation may prepare a shared SDK package when
a native compiler is first resolved within a session.

Within a DSL lowering batch, ready worker results can publish after their
content checkpoint while independent lowerings are still running. Failure
still drains submitted work and invalidates the preparation. A published
source alone does not establish that a model is ready to replay.

An application can call `session.seal()` after joining preparation and
publishing its graphs, before running the bound executables. This performs
the full content checkpoint at the preparation boundary. An unchanged sealed
session skips the final checkpoint when it closes. A new build frontier,
publication or new input file reopens the preparation checkpoint. A new
read-only callable lookup into an already sealed source is checked individually
at the next seal, including its resolved filename and source bytes. Normal
session exit validates any preparation still open and joins and closes its workers.

Repeated callback lookups reuse only immutable code-object digests. Defaults,
closure/global state and source contents retain their ordinary fresh identity
checks. Code replacement and source-location changes are observed; weak cache
entries disappear when their code objects are unloaded. Mutable code constants or metadata
use the uncached path.

A region declared with `@vecops.region` automatically collects pointwise
requests during artifact discovery. Its `borrow_outputs` policy applies to
both discovery and graph lowering. Native
builds and Torch registrations have independent preparation frontiers.
Pointwise jobs can be scheduled before real capture.

### Metadata executable capture

After discovery records both variants of a repeated region, the projection
can describe recorder-only inference inputs by shape, stride, storage offset
and identity. Real model aliases still hold the allocation live. Adoption
reconstructs the input views against the same storage receipt. Invariant
arguments, constants and state keep their own binding contracts.

A repeated graph can budget private synchronous intermediates by peak.
Linked storage, retained outputs and operands of asynchronous transport
retain their lifetimes. Phase-local cache reuse also requires an explicit
model policy and excludes every storage used outside the initializer and
steady pair. All participants agree on common checkpoints, including
refunds, activation and exit. Branch-local phases do not introduce a new
collective. A failed body poisons its data transports before leaving the
phase and preserves the original exception if cleanup fails.

`GraphCapture.capture_torch_metadata(function, *fake_args)` requires the strict
`vecops.graph._metadata.metadata_mode()` context (a FakeTensorMode with CPU
fallback and tensor constant folding disabled). It records the same static dispatcher tape and semantic IR without
CPU numerical execution. Data-dependent escapes are rejected. The metadata
capture retains FakeTensor source owners until binding, so weak conversion-cache
collection cannot recycle a storage token and associate it with another weight.
Produced storage identities use one weak receipt per graph storage; historical
addresses alone never prove a cross-graph alias. Traffic normalization visits
each event once and counts aliased reads/writes by their maximum logical span.
The metadata
binding helper `vecops.graph._metadata.bind_metadata(capture, real_args)` binds
current real input/module storage before `compile_torch`; it never executes the
program to infer values. Unknown external tensors fail explicitly. The resulting
executable exposes `metadata_outputs`, uninitialized geometry/alias prototypes
for linking an initializer to a steady executable. These prototypes must never
be interpreted as computed results. Only actual replay initializes numeric
outputs. Runtime replay continues to reject FakeTensors and active tensor modes.

Binding and compilation may run after the inference scope that created the
source tensors has ended. Projected state and static bound views retain their
source storage, strides and offsets. Read-only state redirection preserves the
source Tensor object, its inference status and its version-counter contract,
including when the destination storage was prepared in another mode. Ordinary
Parameter autograd metadata remains intact.

Dense CPU `empty`, `empty_like`, `empty_strided`, `new_empty` and
`new_empty_strided` record allocation together with their resolved metadata.
The resource compiler binds eligible storage once and removes its allocation
call. Deterministic empty filling and pinned allocation retain ATen execution.
Supported floating constant factories bind through the same memory plan and
write their initialization on each invocation. The Torch adapter supplies
payload effects, alias relationships and mutable argument positions to the
planner. Fixed-geometry `out=` and in-place writes preserve the destination
and its PyTorch version counter.

### Immutable planning snapshots

`planning_graph = graph.freeze()` returns a detached, recursively read-only
`ExecutionGraph`: nested dataclasses reject assignment, mappings reject writes
and sequences become tuples. Edit the original graph, then freeze a new
snapshot after any metadata/storage binding. Capture/replay graphs are not
frozen implicitly. `planning_graph.content_digest()` (also used by
`planner.graph_digest`) encodes format-v1 canonical JSON once and reuses the
digest for subsequent plan checks. Mutable graphs always recompute their
digest. `to_dict()`/`dumps()` retain their existing JSON representation and
return detached ordinary values; serializers no longer deep-copy dataclasses
before walking them again. Existing plan digests remain compatible.

Within a BuildSession, SVE compatibility checks reuse each complete compiler
policy and hashed effective environment. The first lookup still invokes the
selected explicit driver; checkpoints re-read wrapper and reported installed
Clang bytes, including a previously missing installed binary. New sessions
probe again, and offline cache-only operation continues to replay attestations
without finding or executing tools. Reports include `toolchain-probe` events
with wall time and version query counts. User loader/instrumentation variables
are retained in the effective environment, not silently stripped.

AF3's qualified frontend continuation uses the private precompile
`_torch_call_observer(registration, arguments)` hook to copy storage-free Torch
call descriptors while the request collector short-circuits the dispatcher.
The hook also runs before a cold bridge is materialized. It does not submit
operators, change request deduplication, or alter semantic graph recording.
Runtime scalar arguments are observable even when they do not specialize the
artifact; integrations must not infer workspace requirements from the deduped
artifact set alone. Observer exceptions propagate and unwind collection.

### Shared preparation and validated discovery reuse

Qualified application discovery caches can record the native binaries used by
each Torch bridge. On a matching prepared installation, discovery validates
those binaries and restores cache-only providers and Torch registrations
directly. Ranks agree on the restore mode before publishing registrations.
A live registration can serve the same verified specialization set or a
subset for the same installation, worker contract, definition and bridge
implementation. An expanded or conflicting set takes the source path.
Discovery of explicit DSL calls can reuse per-specialization generated
declarations across graph signatures. It rechecks the factory and its
helpers, normalized arguments, vector state, pass registry, generated files
and compiler contract. Custom pipelines and unverified calls elaborate
normally. Discovery events report factory calls, factory seconds and binding
hits. Strict metadata recording shares weak state proxies within one mode.
Supplemental traces register state alias groups on demand. A native liveness
pass extends scan invariants, retained values and persistent aliases.
Executor recipes bind a checked byte-offset table to the address-free IR.
The runtime relocates this table against current handles before first replay.
Local tensor addresses, workspace placement and communication bindings are
reestablished for each execution. A missing or rejected entry uses the full
discovery and preparation path.

The installation receipt identifies a published SDK generation. Re-run
installation preparation after changing any installed build inputs. Editable
application source is still validated through its application cache contract.

Torch compatibility identities store content digests of the common Torch input
inventories. The original file/tree bytes remain BuildSession validation leaves;
compact manifests do not replace publication/seal checkpoints with timestamps.
On Linux builds with OpenSSL, large inventories of small files use two native
readers when the BuildSession grants at least two CPUs. Each reader stays on a
CPU from the build grant. The same directory traversal, file content digests
and error records are used with the portable reader when the native reader
is unavailable.
Torch library inventories use a versioned digest of ordered fixed 8 MiB
SHA-256 blocks and the file length. Large libraries can use up to two CPUs
from the build grant. Serial and parallel readers compute the same fingerprint
and read every byte at each checkpoint. Ordinary source and header inventories
use whole-file SHA-256. Operator registrations share a single Torch adapter
artifact in each compatible environment. Cache hits load without taking the
writer lock. A cache miss rechecks under that lock before compiling the
adapter's packaged C++ source and publishing it.

Collective replay templates resolve each distinct validated group contract once
per tape binding. Each rebinding checks the current group membership and
platform context and prepares individual collective sites in instruction order.
Sites in one tape can share Meta tensors with identical shape, stride and
dtype. Native preparation still resolves the live plan at every site.

The optional `prepare_rank` and `prepare_exchange` arguments to `precompile`
and `prepare_torch_runtime` enable collective preparation. The exchange returns
records from every rank in rank order. Compatible processes negotiate writable
directories with temporary witnesses. Warm readers validate their own files.
Verity-protected entries can share matching proofs without writing witnesses.

Declared schemas, source and tool identities, execution parallelism and storage
visibility control work sharing. Each rank resolves its native handles and
Torch registrations locally. The lowering and native queues use exclusive file
creation per task under their respective roots. Unknown declarations stay
local. The native provider owns the final writer lease across jobs.

The queue checks a generated source manifest once per readiness pass for its
remaining unclaimed specializations. A report records the compiler grant,
shared and local request counts, ready and polling durations, build batches,
and the time each rank spends in cohort exchanges. After the build cohort has
joined, workers remove their own claim directories even if a peer reported a
failure. An exchange timeout can leave temporary claims while a remote worker
still has access to that queue generation.

`VECOPS_BUILD_CPU_LIST` selects CPUs inside the launch grant. Overlap is checked
within a Linux boot ID. Ranks with conflicting grants do not join the shared
queue. Other compatible workers retain their slots. `BuildSession.parallelism`
limits local build concurrency independently of kernel execution threads.

`ExecutionGraph.state_access_summary()` is a projection for state-only planning.
It retains external/persistent aliases, all loop-carried storage, original event
indexes/scopes and exact payload/metadata classification. It omits events that
have no retained tensor effects and are unused by loop ranges, tensor producers,
storage allocations or the final event index. The summary supports external
state planning. The full graph remains available for diagnostics and factory replay.
Discovery caches with a state-only planner summary store the full graph in a
separate compact-row entry with an explicit format version. The full graph is
loaded on demand. The planner summary keeps its canonical digest.

The private discovery recipe adapter serializes JSON schemas, source/compiler
attestations and storage-free arguments. Its application must separately attest
model code/structure, inputs and control configuration and agree on hits across
all participating ranks. Restoring a recipe revalidates compiler, vector state
and source dependencies. The execution fingerprint attests the Torch ABI and
compiled libraries. Torch extension build identities separately attest compiler
inputs. The JIT Torch resident provider uses the compiler's preprocessed input,
including conditional includes and headers selected through the active search
order. A miss compiles a byte-matched preprocessed translation unit. Build
sessions recheck the preprocessor proof before execution. Explicit frontend
options for modules or PCH retain the SDK inventory check. A prepared resident
provider is selected through the installed preparation receipt. On a complete
CPU template hit, a prepared session may
opt in with `SessionPolicy.address_only_template_restore` when the application
has disabled Torch compilation. The restore creates temporary address-only
views for checking shape, strides, offsets and aliases, then binds the actual
runtime resources. If any VecOps rank cannot restore its template, all ranks
discard their tentative state and return to strict FakeTensorMode capture.
Input-dependent initializer values execute during real replay. Templates
contain post-lowering output slot geometry and exclude output payloads.
Identical complete compiler policies share one frozen snapshot only within a
single declaration restoration. A build session also shares normalized header
search paths for equivalent include policies and resolves them again at each
checkpoint to detect a changed search path. Overlapping search paths share each
candidate's existence and resolved target within one checkpoint. File leaves,
callable source checks and directory inventories share successful SHA-256
observations within that checkpoint. File content validation and earlier-header
shadowing checks still run at each checkpoint.
Native manifest loads and recipe exports reuse the version they verified while
the preparation session owns the evidence. An ordinary mutable file receives
local verification. Across ranks, shared verification requires proven cache
visibility and a filesystem verity digest for the opened file. Each process
loads its own executable and checks the kernel descriptor and specialization.
An executor recipe can relocate the plan operands of split publication while
replaying its existing ticket and wait dependencies.
When replay folds a publication pair into a synchronous run, its recipe
guards the selected pair and relocates the plan operand at the run site.
Native owner verification checks each
distinct schema once per verification call. Pointwise tapes can carry address-free
lowering recipes, guarded by tape/schema/logical geometry, implementation and
registry identity, execution threads, vector state and borrowing/donation
policy. Restored recipes require current published native owners; missing or
changed contracts fall back to normal selection. Workspace, tensors and native
addresses are always rebound in the current process.


### Reuse across input geometries

In multi-region preparation, exact stage selection runs before slot discovery,
including stages without pointwise lowering. A stage link must match a verified
parent. A second lookup can reuse just the def-use order and ownership proof.
View compatibility, traffic, native implementation selection, executable
literals and placement remain separate checks. In `graph-recipe-restore`,
`stage_lookup` distinguishes parent restores, disabled lookups, hits and misses.
A nullable `slot_hit` or `ownership_hit` is absent from the denominator when
the corresponding analysis was bypassed.

The planner treats previous placements as hints. It rechecks live intervals,
alignment and capacity, then packs the remaining requests. Any forced spill
expands to ordinary placement. Independent private grants can survive a
single admission retry while shared grants are withdrawn. No pages become
accessible through a pending grant. The `physical-binding` event separates
backing acquisition from address mapping and reports the roots in that call.

### Logical communication in metadata templates

The private template adapter can relocate layout-only `vecops_comm::run` and
`vecops_comm::consume` plans. It writes logical group membership/platform,
operation/splits/root/copy hints and tracked consumer symbols, never a live
handle. Binding prepares new local plans from metadata on an existing group,
retains the native registration and communicator, and submits no collective.
Ambiguous/missing groups, platform changes, unknown owners and PageExchange
external mappings remain unsupported. Pointwise recipe contracts normalize
communication through these logical descriptions as well.
The backend reuses the normalized platform digest until its tuning context
changes. Membership and default-group selection are read from the live group.

Metadata restoration binds current explicit owners. Final storage/lifetime
requirements come from the optimized graph plan, not a capture-time allocator
session or a state-only graph summary.

`implementation_identity()` still attests the complete Python frontend for
model/tape caches and in-process elaboration guards. Native build attestation
uses a separate identity excluding a small audited list of runtime-only modules;
all Python paths remain in its inventory and unknown modules remain binary
dependencies. Generators, schema bridges, headers, native libraries, tools and
compile/link policy still invalidate native artifacts. This is dependency
separation, not an option to ignore arbitrary SDK edits.

Donation lowering detaches only the tensor/storage records it mutates and the
storage-membership lists; execution events, metadata and annotations remain
read-only. This avoids recursively copying the complete IR. Binding retains
explicit physical owners and validates storage aliases and byte overlaps before
execution.

Collective template restoration validates relocation ordinals before preparing
plans and follows numerical instruction order. Canonical JSON sorts object keys
lexicographically, which must not reorder native descriptor creation or allocation
requests at digit boundaries (for example instruction 10 before instruction 2).
Duplicate/noncanonical indices and changed instruction placeholders reject the
restoration; executable communication order remains the captured tape order.

Metadata region projections can attach an executable tape to the existing
semantic capture. They install no nested `GraphCapture`: a recorder above an
application router suppresses lower recorders for the same operation, while
source requests emitted by that router still enter the compilation union.
A regional snapshot detaches its event/tensor/storage records before lowering;
parent planning events and liveness remain independent. Logical owner bindings
are resolved again after parameter relocation, including nonzero view offsets.
Unmaterialized source schemas are resolved only after publication. A borrowed
consumer discovered in this mode records a logical relocation and its source
kernel request, not a transport submission or an executable pointer table.
Missing steady variants are recorded outside the model planning event stream.

Graph lowering builds the input-position index once before binding pointwise
scratch outputs. It must not enumerate and search the complete pybind input
list for every output: that introduces a product of input count and pointwise
node count into preparation. Alias inputs are appended after this lookup phase;
the existing input order and tensor bindings are preserved.

Structured scan lowering moves the existing body instructions into a counted
SSA loop. Carry and scratch uses are rebound within the body, and escaping
carry uses follow the loop outputs. Nested loops and their native effect
attributes move with the body.

### Register lane geometry and sequences

`T.even(value)` and `T.odd(value)` take every second lane from a complete,
even-length rank-one numeric value. `T.concat_even(a, b)` and
`T.concat_odd(a, b)` join the respective selections end-to-end.
`T.interleave_even(a, b)` and `T.interleave_odd(a, b)` alternate their selected
lanes. Both operands have matching geometry and dtype. A complete physical
register can use the corresponding vec primitive. Larger virtual values
are projected in contiguous vector chunks, with an indexed fallback at a
partial join. `T.lower_half`, `T.upper_half`, and `T.concat` accept
predicates as well as numeric values. Width-changing `T.bitcast(value, dtype)`
preserves the logical byte count. Slice the result or concatenate zero lanes
explicitly when a smaller or larger logical value is needed.

`T.set(value, index, replacement)` returns a rank-one value with just the
selected lane replaced. The scalar index is relative to the logical value and
checked against its active extent. This applies to both numeric values and
predicates.

`T.local_shuf(value, order)` permutes lanes independently in each 16-byte
block. With a tuple, the tuple has one scalar index per lane in a block and
the pattern repeats. Constant tuples lower to compile-time lane order.
A rank-one integer value of matching shape provides one index per output
lane. Indices are relative to the output lane's block. The indexed form
checks active indices and supplies zero when a valid index selects a missing
lane in the final incomplete block.

`T.iota(T.Vector(dtype, ...), start=0, step=1)` creates a complete logical
sequence. Scalar start and step first convert to the requested dtype.
Integer arithmetic wraps at that width. Floating-point output uses the
logical ordinal converted to the compute dtype and a multiply-add. FP16
and BF16 sequences compute in FP32 before converting to the result dtype.
Physical register boundaries do not reset the ordinal.

`T.mfill(T.Vector(dtype, ...), flag)` fills every logical lane with the scalar
boolean `flag`. `T.mtrue` and `T.mfalse` fill the descriptor with constant
predicates. The numeric descriptor sets the lane geometry.

`T.mwhilelt/le/ge/gt(T.Vector(dtype, ...), start, limit)` produce a predicate
by comparing the mathematical integers `start + i` and `limit` for each
logical lane `i`. The descriptor supplies the geometry. Bounds are scalar
integers representable as signed 64-bit values, and the comparison
remains defined when `start + i` exceeds that range.

### Registered pointwise vector operations

The same operation can consume a scalar, a tile or an explicit `T.Vector`.
The CPU backend uses the corresponding public C++ `vec` CPO. Integer-only
operations include saturating add/sub, `mul_hi`, `popcount`, `countl_zero`,
`countl_one`, `countr_zero`, `countr_one`, `rotl`, `rotr`, and `bit_andnot`.
Rotations accept an immediate or runtime integer scalar, or per-lane counts
in the input dtype. Arithmetic also includes `clamp`, `copysign`, and the
fused multiply-add family. The floating-point classification predicates and
the seven rounding operations use the contracts of their matching CPOs.

| Fused operation | Exact expression before rounding |
|---|---|
| `T.fmadd(a, b, c)` | `a * b + c` |
| `T.fmsub(a, b, c)` | `a * b - c` |
| `T.fnmadd(a, b, c)` | `-a * b + c` |
| `T.fnmsub(a, b, c)` | `-a * b - c` |

These operations compute in the widest FP32 or FP64 typed operand dtype.
FP16 and BF16 operands can participate when at least one operand is explicitly
FP32 or FP64. They widen exactly into the computation dtype. Untyped numeric
literals use that dtype. All-literal calls containing a floating literal
compute in FP64. Cast typed integer operands and provide an explicit FP32
or FP64 operand when working with only narrow values.
Each active result is rounded once in its computation dtype. A subsequent
cast or store to a different dtype applies its ordinary conversion contract.
The native backend emits hardware FMA when the target supports it and uses
a correctly rounded scalar FMA for each active lane on other targets.

For CPOs supporting inactive lanes, `mask=` selects a broadcast predicate.
`first=` selects a signed count of logical lanes along the last axis of
each row. It is evaluated over the original logical row, including when
the row is split across registers. Either option can be combined with
`other=` or `zero=True`. With neither population option, arithmetic keeps
the first operand on inactive lanes and classification returns false.
`T.mul_lohi`, `T.sincos`, and `T.sincospi` apply the same population
option to both results.
`T.reduce_add/min/max` and the built-in `T.reduce` combiners accept a
broadcast `mask=` and use their neutral identity when no lane is selected.

Unary floating math includes `exp10`, `log10`, sine/cosine/tangent in radians
and pi-scaled forms, `log1p`, `expm1`, the error functions and the normal CDF
and inverse CDF. Functions that accept `accuracy=` use the C++ strict,
fast and estimate contracts. Exponential and trigonometric forms accepting
`assume=` take a constant fact such as `"finite"`, `"no_nan"`,
`"nonpositive_or_nan"`, a closed numeric interval such as `(-0.5, 0.5)`,
or a tuple of these facts. Facts apply to active inputs. An incorrect fact
violates the CPO's input contract. `preserve_subnormals=True` is available
where declared by the operation and does not override the hardware FP mode.

Host Python can register another operation using an existing public vec
entry point and capture the returned token inside a template.

```python
count_bits = T.register_elementwise(
    "count_bits", cpo="popcount", arity=1, domain="integer", cse=True
)

@T.template
def kernel(A: T.Tensor((257,), dtype="uint32"),
           Y: T.Tensor((257,), dtype="uint32", access="output")):
    T.store(Y, count_bits(T.load(A)))
```

The CPO must be declared by the vec headers on the target, be pure and
lane-wise, and accept padding lanes. `domain` describes the common operand
dtype or predicate kind. `predicate=True` declares a mask result.
`mask=True` enables mask/population options and requires corresponding CPO
overloads. Declare `cse=True` only when eliminating repeated evaluations
has no observable effects. Registry and implementation changes are included
in the compiler environment fingerprint. The NumPy debugger has its own
reference implementations and reports unsupported operations explicitly.

Within an SME region, `T.sme.addha(tile, rows, columns, value)` accumulates
a 32-bit integer streaming vector horizontally into ZA. Both predicates
come from `T.sme.mask` in the same region. The column predicate is also
restricted by the vector's active prefix.

## Staging a metadata program

VecOps 0.2 requires Python 3.11 or newer. Build the native extensions and
the SDK from the same sources. The native graph extension exports its shape
operation table and lifetime analysis. Importing an older extension fails
before discovery can publish entries using an incompatible instruction set.
When building against Torch, the configuration probe writes a dedicated JSON
file so runtime diagnostics on standard output cannot corrupt the result.

Use `vecops.graph.is_recording(executable=True)` to ask whether an executable
capture is active. Use `is_staging()` when either capture or precompilation
requires recordable effects. `is_collecting_requests()` applies to sampling
that can skip complete projected bodies. Tensor storage checks and numerical
policies remain separate decisions.

`ShapeDomain.family_key(inputs, dynamic=names, partition=policy)` first
validates bounds, alignment, repeated names and relations. Unsupported
storage layouts return `None`. The returned signature carries the current
extents for specialization. Its equality and portable key describe the
structure, static dimensions, dynamic constraints and partition. Pass the
signature through the session. Use the invocation's `attach_cache` to associate
an implementation identity and any application operation exports. Applications
do not need to encode the signature or import the image implementation.

Use the following decorators from `vecops.graph.metadata_regions` in a model
that already has staged entry points.

* `descriptor` declares a frozen dataclass for reconstruction. Keep every
  input dependency in the constructor fields. A descriptor constructed inside
  a region is rebuilt from the current operands. Repeated references to the
  same frozen value share its slot. A staged result can supply a slot directly.
* `mapped` preserves a counted mapping as one call. Its first positional
  argument is the body. Pass the current inputs and options explicitly.
  Calculate the count, remainder and output slices inside the mapping. It runs
  the required iterations for each new geometry. Functional module row
  bindings are restored for the duration of the call, including an empty
  or partial tail. The mapping owns the output layout and zero-length policy.

Unknown operands and unsupported results disable recording for the affected
entry and are reported under `rejected`. A valid in-process program can still
lack a portable symbol. Only live catalogue symbols can be restored. The
image status records a bypass, a rejected image, a hit or a successful write.
After a guard failure workers agree which entries must be recorded again,
discard speculative observations, and replay unaffected entries. Overrides
are bounded by the session's variant capacity. An internal failure propagates
after the vote. No new instructions become visible before a successful vote.
A hit still evaluates operations, guards and layout requirements. It makes
no claim about an executor hit or an available physical grant.
