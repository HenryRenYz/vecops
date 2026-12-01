<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# Vec Test Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the confirmed vec implementation/test defects, close the highest-value coverage holes, and make the vec test/shard structure consistent without disturbing unrelated work.

**Architecture:** Apply small, independently reviewable fixes in dependency order: implementation UB, test infrastructure, math oracles, platform portability, targeted coverage, then low-risk organization. Preserve the existing compile-shard model (registry TU plus explicit-instantiation stubs); do not turn it into runtime sharding.

**Tech Stack:** C++20, GoogleTest, CMake/CTest, pytest for existing Python-driven native probes, UBSan/ASan and guard-page repros.

**Spec:** The user-approved vec audit in this conversation and the per-file evidence under `docs/internal/261201-test-vec-coverage-files/`; this plan's constraints and acceptance steps are the executable spec.

## Global Constraints

- Work in the current `feat/new-dsl` checkout to preserve its uncommitted state. Do not create a worktree and do not run `git commit`, `git push`, `git reset`, `git rebase`, `git stash`, `git mv`, or any other git mutation.
- Every implementation subagent uses `openrouter/deepseek/deepseek-v4.1-flash`; the controller performs acceptance only.
- Preserve all unrelated and pre-existing modifications. Read the current file before every edit; do not overwrite a file wholesale merely to apply a small change.
- Follow C++20, existing project formatting, and the `AGENTS.md` documentation/SPDX rules. New files need both SPDX fields. No new third-party dependency.
- Use TDD for bug fixes: add or run a focused regression first, record the expected failure, then make the minimal implementation change and rerun it. Existing repro evidence may be cited only after it is reproduced by the implementer.
- Keep changes minimal. Do not expand tests into a full Cartesian product; use representative types and min/native/max word counts unless an exhaustive family already exists.
- Builds and throwaway repros go in the existing build tree or `/tmp/opencode`; do not install packages or modify files outside the checkout except under `/tmp/opencode`.
- Do not change production semantics except the confirmed scalar 8/16-bit arithmetic UB fix and documentation corrections supported by the public doxygen/implementation.
- A task report must list files changed, RED/GREEN commands and outcomes, remaining concerns, and any pre-existing failure. No implementer may dispatch another subagent.

## Review Focus

- i16/u16 extrema must wrap modulo 2^16 without signed-int promotion overflow (Task 1 regression).
- SIMD memory regressions must use guard pages, not rely only on ASan (Task 2).
- Accuracy probes must return failure on violations and reject unspecified inputs (Task 3).
- Runtime SVE/SVL values, including >64-byte words and non-power-of-two lane counts, must not be baked into test storage or FixedTag extents (Task 4).
- Test helpers and compile shards must preserve the same registered semantic cases and must not duplicate registration (Tasks 5-7).

---

### Task 1: Scalar 16-bit multiplication UB and independent regression oracles

**Files:**
- Modify: `include/vecops/vec/details/scalar/Arithmetic.h`
- Modify: `tests/vec/ArithmeticTest.cpp`
- Modify: `tests/vec/WideningDotTest.cpp`

**Interfaces:**
- Consumes: existing `scalar_arithmetic_binary<T>` and public `vec::mul`/FMA/widening-dot APIs.
- Produces: modular 8/16-bit multiplication with no signed-int promotion UB; no later task may depend on a changed public signature.

- [ ] Add focused i16/u16 extrema coverage for `mul`, representative FMA, and the existing widening-dot i8→i16 case. Use independent modular expected values.
- [ ] Build a Scalar repro before changing production code; run UBSan and confirm the signed-overflow failure at the arithmetic path. Record the command and diagnostic.
- [ ] Change only the narrow arithmetic path so 8/16-bit multiplication is evaluated in `uint32_t` before truncation. Keep 32/64-bit and floating paths unchanged.
- [ ] Make the test-side arithmetic/widening-dot modular multiplication promotion-safe as well.
- [ ] Rebuild and run the focused regressions under UBSan, then run `VecArithmeticTest-Scalar`, `VecWideningDotTest-Scalar`, and `VecArithmeticTest-AVX512` (or explain a host limitation).

### Task 2: Request buffer safety, Log shard duplication, and a configure-time guard

**Files:**
- Modify: `tests/vec/RequestTest.cpp`
- Modify: `tests/vec/LogTest.cpp`
- Modify: `cmake/VecopsMultiarchTargets.cmake`

**Interfaces:**
- Consumes: existing source-shard expansion and request load APIs.
- Produces: legacy `@vecops-test-shards` is rejected at configure time when the source has no `VECOPS_TEST_SHARD_ACTIVE` use; Log has no shard marker and exactly its original test count.

- [ ] Add a strided-request regression whose backing allocation is sized from the actual maximum addressed element and whose expected values are independently checked. First reproduce the old undersized-buffer failure with a guard-page repro.
- [ ] Fix the `RequestTest` allocation without changing request semantics; run the AVX-512 request test and the guard-page repro.
- [ ] Confirm `VecLogTest-Scalar` currently registers 216 tests, remove only its unused shard marker, then rebuild and verify exactly 24 tests pass.
- [ ] Add a CMake configure-time validation for legacy test markers lacking shard logic; validate valid sharded files still configure and a temporary invalid fixture is rejected without modifying the repository sources.
- [ ] Run `VecRequestTest-AVX512`, `VecLogTest-Scalar`, and representative `VecArithmeticTest-Scalar` after the CMake change.

### Task 3: MathAccuracyProbe and MathTest correctness

**Files:**
- Modify: `tests/vec/MathAccuracyProbe.cpp`
- Modify: `tests/vec/MathTest.cpp`

**Interfaces:**
- Consumes: existing math family contracts and `Stats::violations`.
- Produces: probe returns nonzero on violations/unknown families, all tiers run independently, only contract-defined inputs are checked; MathTest uses valid negative-domain inputs and explicit skip reporting.

- [ ] Create a temporary fault-injection/self-test harness for `check_one` and the CLI aggregation. Show the current probe accepts selected NaN/Inf/subnormal violations and returns zero on violations/unknown family.
- [ ] Accumulate violations from quick, masked, and exhaustive drivers; reject unknown families; remove tier short-circuiting; handle NaN/Inf/flush-zero before finite-only checks; enforce Estimate relative contracts; filter `exp_neg` exhaustive inputs to the defined domain.
- [ ] Change the MathTest prefix check to use all-lane-valid input, make IEEE specials independent of absolute lane numbers, and mark non-floating extrema-edge instances skipped rather than vacuously passed.
- [ ] Build and run `VecMathTest-Scalar`; verify focused probe self-tests and quick CLI status. Do not run the full 2^32 exhaustive sweep as a required gate.

### Task 4: Runtime-VL/VLS-safe test infrastructure

**Files:**
- Modify: `tests/vec/SMETest.cpp`
- Modify: `tests/vec/MemoryTest.cpp`
- Modify: `tests/vec/BaseTest.cpp`
- Modify: `tests/vec/BasicTest.cpp`
- Modify: `tests/vec/ConversionMemoryTest.cpp`
- Modify: `tests/vec/TestHelpers.h`
- Create: `tests/vec/TestPlatform.h`

**Interfaces:**
- Consumes: runtime `vec::size`, `vec::native_word_bytes`, and FixedTag power-of-two constraints.
- Produces: small RAII helpers for guard pages and runtime-aligned buffers; later tasks reuse these instead of adding new mmap/alignment copies.

- [ ] Add focused tests or compile-time fixtures for dynamic storage/alignment and visitor invocation counts; show the existing fixed 64B/16-element assumptions fail under simulated geometry where feasible.
- [ ] Replace SME fixed storage with runtime-sized buffers and canaries; make partial predicates/expectations use actual lanes.
- [ ] Replace fixed initializer-list and `alignas(64)` promises with valid runtime storage/alignment. Keep unaligned cases explicitly unaligned.
- [ ] Make FixedTag tests use power-of-two extents via `bit_ceil` only where the assertion remains valid; skip/guard exact-one-word assertions for non-power-of-two native lane counts.
- [ ] Make scalable shape visitors account for actual VLA widths where possible and assert nonzero visitation instead of silently passing. Preserve supported-shape legality.
- [ ] Run affected x86 targets and any available cross-compile checks; clearly label ARM runtime results as not executed if no ARM host exists.

### Task 5: High-value math and core oracle corrections

**Files:**
- Modify: `tests/vec/ReciprocalTest.cpp`
- Modify: `tests/vec/LogTest.cpp`
- Modify: `tests/vec/SequenceTest.cpp`
- Modify: `tests/vec/ComparisonTest.cpp`
- Modify: `tests/vec/CopySignTest.cpp`
- Modify: `tests/vec/FloatingUnaryTest.cpp`
- Modify: `tests/vec/ReductionTest.cpp`
- Modify: `tests/vec/MemoryTest.cpp`

**Interfaces:**
- Consumes: existing public accuracy and lane semantics plus Task 4 platform helpers where useful.
- Produces: narrow Fast uses actual ULP bounds, Inf/zero signs are checked, and targeted wrap/special-value/merge regressions exist.

- [ ] Add focused failing cases for reciprocal Inf/zero signs, narrow Fast legal 2-ULP results, partial Log prefixes, integer iota wrap/negative/zero step, signed comparisons, CopySign nonzero payload, sqrt signed zero/Inf sign, and reduction specials. Keep oracle values independent.
- [ ] Implement only test/oracle corrections needed by those contracts; report any product failure separately instead of weakening the test.
- [ ] Strengthen filtered indexed memory checks to assert active values and untouched inactive addresses; remove the undocumented universal last-lane-wins duplicate-scatter assumption.
- [ ] Run each changed Scalar target and representative Native targets; include counts and skipped cases.

### Task 6: Conversion and trig coverage without combinatorial explosion

**Files:**
- Modify: `tests/vec/ConversionTest.cpp`
- Modify: `tests/vec/ConversionExhaustiveTest.cpp`
- Modify: `tests/vec/ConversionMemoryTest.cpp`
- Modify: `tests/vec/ConversionMemoryExhaustiveTest.cpp`
- Modify: `tests/vec/OrderedF16PairLoadTest.cpp`
- Modify: `tests/vec/OrderedF16PairStoreTest.cpp`
- Modify: `tests/vec/TrigTest.cpp`

**Interfaces:**
- Consumes: existing conversion/trig contracts and Task 4 guard-page helpers where practical.
- Produces: special-value and masked/noncontiguous regression coverage; narrower compiler-workaround skips; large-argument and fused-trig representatives.

- [ ] Add focused NaN/±Inf/saturation/subnormal conversion cases and `first/masked × split/strided/indexed` guard-page cases. Do not duplicate already covered combinations.
- [ ] Limit the Clang unordered-roundtrip skip to the demonstrated affected configuration and retain at least one non-skipped reference case; if version-specific evidence is insufficient, replace the blanket skip with precise per-case expectations rather than claiming a compiler bug.
- [ ] Add fused sincos/sincospi special values and multiword/partial-word representatives, plus f32/f64 large-argument reduction samples.
- [ ] Strengthen ordered F16 indexed scale/i64 and masked split/store checks without adding a second full conversion matrix.
- [ ] Run changed conversion/trig Scalar targets and their Python-driven native fixtures where available; report cross-only coverage separately.

### Task 7: Low-risk naming, shard clarity, shared math helpers, and one entry point

**Files:**
- Rename without git commands: `tests/vec/MathTest.cpp` → `tests/vec/ExpTest.cpp`
- Rename without git commands: `tests/vec/BaseTest.cpp` → `tests/vec/TagRepresentationTest.cpp`
- Rename standalone `*Test.cpp` main probes to `*Probe.cpp` where appropriate and update Python/CMake references
- Modify: `CMakeLists.txt`
- Modify: `tests/CMakeLists.txt`
- Modify: `tests/cmake/VecopsTestTargets.cmake`
- Modify: `tests/vec/TrigTest.cpp` and remove its ten four-line wrapper sources after equivalent migration
- Modify: `tests/vec/LogTest.cpp` into a correct four-type compile-shard layout, then build `VecLogTest-AVX512`
- Create: `tests/vec/FloatingPointTest.h`
- Create: `tests/vec/README.md`
- Create: `scripts/test_vec.sh`
- Modify affected test files and `docs/Vec.md` only for renamed references or confirmed documentation mismatches

**Interfaces:**
- Consumes: all preceding fixes.
- Produces: one Trig implementation with ten compile shards and equivalent semantic registrations; LogTest split by its four floating types with 24 registrations and no duplication; shared floating-point comparison helpers; documented build/test entry with no behavior changes.

- [ ] Establish the current Trig test inventory and duplicate-registration count. Migrate Trig to a single case-catalog/shard implementation, remove the ten wrappers only after equivalent tests link and pass, and preserve f16 exhaustive coverage.
- [ ] Split LogTest into a correct four-type compile-shard layout (forward declarations, per-type definitions/instantiations, one registry, no duplicate registration). Build and run both `VecLogTest-Scalar` and the previously deferred `VecLogTest-AVX512`, each with exactly 24 passing tests.
- [ ] Rename the misleading test/probe files with filesystem `mv` (not `git mv`) and update every reference. Do not reorganize unrelated directories.
- [ ] Extract only proven duplicated floating-point bit/ULP/tier helpers into `FloatingPointTest.h`; migrate affected math tests/probe without changing tolerances or semantics.
- [ ] Add `scripts/test_vec.sh` with configurable build directory and explicit CTest vec plus Python-driven vec fixture selection; do not make the expensive manual accuracy exhaustive probe a default gate.
- [ ] Add default-OFF `VECOPS_TEST_COVERAGE` and `VECOPS_TEST_UBSAN` options for test targets, using GCC/Clang `--coverage` and `-fsanitize=undefined -fno-sanitize-recover=undefined` respectively. Verify a small temporary configured target; do not change default build flags.
- [ ] Document the registry/stub compile-shard lifecycle, naming conventions, guard-page requirement, and both test runners in `tests/vec/README.md`. Correct `docs/Vec.md` only where doxygen/implementation/tests already agree (including `mwhilele/mwhilegt` overflow wording); flag the scalable lower-bound discrepancy rather than inventing a new rule.
- [ ] Run the renamed Trig/Exp/Tag targets, configure from a clean temporary build directory if practical, and verify script argument errors are nonzero.
