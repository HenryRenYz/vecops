<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Vec tests

GoogleTest cases are grouped by the contract under test. The top-level
`CMakeLists.txt` preserves test executable names and ISA variants.

| Directory | Coverage |
|---|---|
| `core/` | Tags, overloads, basic lane and mask operations, comparison, shuffles, reduction |
| `arithmetic/` | Binary operations, FMA, negation and absolute value, sqrt, rounding, widening dot |
| `memory/` | Loads, stores, requests, guard pages and standalone wide-address regressions |
| `conversion/` | Register conversion, conversion on access and type/shape matrices |
| `math/` | Accuracy tiers, special values, transcendental families and floating-point environment |
| `crypto/` | AES known answers and key schedule behavior |
| `sme/` | Native behavior, tests of the saved-register ABI and vector lengths |
| `codegen/` | Compiler fixtures and instruction checks |
| `support/` | Element types, shape iteration, floating-point comparisons and memory fixtures |

## Adding a case

Keep small cases directly in their semantic .cpp file. Put the inputs,
scalar reference, call under test and assertions close together. Prefer
plain functions for shared computations. Use a fixture for resource or
state lifetime, such as placing the end of an accessible buffer next to a
protected page. When asserting that a memory operation respects its
addressed extent, use that boundary and check the lane values separately.

A test with a large compile-time matrix keeps its registration in a
normal .cpp file. Its case templates live in the family's private
`*Cases.h`. `CompileCases.cmake` gives each explicit instantiation a
descriptive CMake source name. The generated files include the template
header and compile only their listed specializations. Keep one
instantiation per signature and one GoogleTest registration per case.
Split expensive sources along independent operation, type, shape or
policy dimensions while preserving the case inventory and assertions.
For wide Debug cases that exercise several always-inlined operations,
`support/VectorCalls.h` lets each operation use a reusable stack frame.

The conversion type/shape matrices run with the regular suite. Their
fixed-tag subset uses representative width pairs. Wide-address
regressions use sparse mappings and run as separate Linux 64-bit
processes. Native SME ABI tests assemble their own caller canary to
observe the saved registers across the streaming call.

## Running the suites

```sh
scripts/test_vec.sh --build -B build --jobs 12
scripts/test_vec.sh -B build --ctest-regex 'VecLogTest-AVX512'
ctest --test-dir build -L '^vec_conversion$' --no-tests=error
scripts/test_vec.sh --sme
scripts/test_vec.sh --python
scripts/test_vec.sh --all -B build
```

Configure the build with `VECOPS_BUILD_TESTING=ON`. `--build` builds
`VecTests`. A full CTest run checks that the configured binaries exist.
CTest uses independent `vec`, operation group (where applicable), and
`vec_arch_<profile>` labels. Its names include the executable variant
while the GoogleTest suite and case names remain stable.
On native Linux/AArch64, CTest sets the configured SVE or SME vector
length before starting each fixed-width executable, including discovery.
When invoking a fixed-width executable directly, use the launcher with
the required length in bytes and pass 0 for the other mode.

The DSL pytest suite needs a built `vecops._C` in the source package.
SME pytest runs independently with NumPy, ml_dtypes and pytest.
`VECOPS_TEST_PYTHON` selects the interpreter. The SME cross fixtures
use the explicit compiler, sysroot and C++ include overrides described
in the fixture drivers. Native tests report unsupported hosts as skips.
The runner returns 1 for test or build failure, 2 for usage/setup errors
and 77 for unavailable dependencies. A failure takes precedence over a
skipped runner.

The full-domain math accuracy diagnostic is available separately.

```sh
cmake --build build --target VecMathAccuracyProbe-Native
build/tests/VecMathAccuracyProbe-Native --mode=quick
```

The opt-in `--mode=exhaustive` adds the full 2³² f32 bit-pattern sweep.

The `random` CTest label covers counter known answers and random
transforms. The transform tests exhaust the u8 Box–Muller grid and u8/u16
inverse-CDF grids, check all output formats and tiers, and use independent
MPFR references for selected u64 midpoints. Regenerate those reference
rows with `tools/vec-math/GenerateRandomAccuracyReference.cpp`, linked
with MPFR and GMP. The normal test build has no MPFR dependency.
