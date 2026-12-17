<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Third-party notices

The root [LICENSE](LICENSE) covers project-owned contributions. It does not
replace the terms, copyrights, or disclaimers of third-party material below.
Retain this document and the relevant `LICENSES/` files when redistributing
source or binaries containing that material, including installed headers.
The SPDX header above covers the original prose in this document; quoted
upstream notices retain their original terms.

These are source references, not claims that the complete upstream libraries
are vendored. A **comparison reference** is a fixed version used to verify
the cited implementation and notices. Where the original import revision was
not recorded, the reference does not establish that revision or a complete
historical chain of ownership. A missing original import SHA alone does not
make matched, licensed material unusable. The content comparisons below
support applying the retained upstream grants to the identified portions;
they do not invent an original import revision.

## Barrier algorithms from vecops-parallel-test

The adjacent `vecops-parallel-test` project provides
`barrier/library/include/team_barrier.hpp` and
`barrier/library/include/team_barrier/**/*.hpp`. The copy used for this import
is identified by that project's `barrier/library/CHECKSUMS.sha256`, beginning
with SHA-256 `246a3a3d147df2600b24365639012e152f09fdc071534a704ce9601ee547297b`
for the umbrella header. The source tree has no Git revision metadata.

The imported algorithms live under `include/vecops/runtime/detail/barrier/`,
with `include/vecops/runtime/detail/Barrier.h` as the umbrella. Local changes
include the namespace, the vecops isolation allocator, mapping separate
coherent rank owners, and cancellable epoch waits. The original file
copyright and MIT notices are retained. The original license is in
[`LICENSES/VecOpsParallelTest-MIT.txt`](LICENSES/VecOpsParallelTest-MIT.txt).

## Prepared graph tests from AF3-TorchNeo

These tests retain the original `2026 HenryRenYz and af3-torchneo contributors`
notice. The AF3 working-tree source was frozen on top of commit
`021fe775f1ff298c77597dc1eeb9ce0f2383e26b` from the repository listed below.
The fingerprints identify the frozen source file bytes, including changes
outside that commit.

| AF3 source under `tests/` | VecOps test scope under `python/tests/` | License | Frozen SHA-256 |
|---|---|---|---|
| `test_distributed_prepared_cache.py` | `test_graph_distributed_templates.py` | CC-BY-NC-SA-4.0 | `08b70155219c3a4b2db5de8a8f2f93b926dcdc0331843d89e95b24aa03df54c9` |
| `test_prepared_template_cache.py` | Capture serialization, input aliases and pointwise recipes in `test_graph_af3_template_contract.py` | CC-BY-NC-SA-4.0 | `d94152db56f357bdf6df4950e8b7159a63d4d3d66860a602868a0e10aee34117` |
| `test_metadata_preparation.py` | Cold workspace schemas and communication placement after rebind in `test_graph_af3_template_contract.py` | CC-BY-NC-SA-4.0 | `0b05bcda54200eb6418a433a2ea154fe5da2bce048bada10b19c585cde1935ab` |
| `test_framework_native_admission_order.py` | Framework admission cases in `test_graph_framework_budget.py` | MIT | `a66ff53908cc87ce58c8fdc368653d18b5a10649b48c3ac977b2b324d0a3fc28` |
| `test_eager_memory_preparation.py` | Hidden C++ storage alias receipt in `test_graph_framework_budget.py` | MIT | `f5059eda97d83e4643919b9051e9946dfab24da91a80b8f4d135ae323e344e97` |
| `test_memory_phase_contract.py` | Workspace phase spans in `test_graph_metadata.py` | MIT | `8d2ebd12e7598306471f56b869563586e2b57e40052be5bd41199bbbebc7d950` |
| `test_memory_state_resources.py` | Replica prefix capacity in `test_graph_resource_program.py` | MIT | `9bf18db59cc18f233d89d7d02cffa0ad8e070bd8903cf450204e67d4b635342c` |

The group identity and cohort restore tests in the first row also appear
in AF3 commit `170b32b424a3959b06643c4b882793a565a81041` under the same
CC-BY-NC-SA-4.0 license. The adaptations replace AF3 graph sessions and
caches with VecOps sessions and template stores, bind new rank-local handles
and runtime authority on restore, and retain the original failure and
lifetime checks. The distributed tests use the existing VecOps MIT fixture
`python/tests/ResidentPeerPack.cpp`, introduced in VecOps commit
`b1fba4d7b2f921db4671d071a8439831bd28cd2b`.

The applicable full texts are
[AF3-torchneo-CC-BY-NC-SA-4.0.txt](LICENSES/AF3-torchneo-CC-BY-NC-SA-4.0.txt)
and [AF3-torchneo-Project-MIT.txt](LICENSES/AF3-torchneo-Project-MIT.txt).

## Half-precision conversion: PyTorch and FP16

- Local material: `include/vecops/util/Float16.h`, the fallback
  `fp16_to_fp32` and `fp16_from_fp32` implementations and their comments;
  `include/vecops/vec/details/x86/Arithmetic.h`, their vector adaptations.
- The scalar file explicitly attributes its copied code to PyTorch.
  Comparison reference: PyTorch `v2.9.0`, commit
  `0fabc3ba44823f257e70ce397d989c8de5e362c1`,
  [torch/headeronly/util/Half.h](https://github.com/pytorch/pytorch/blob/0fabc3ba44823f257e70ce397d989c8de5e362c1/torch/headeronly/util/Half.h).
  The original copied revision is not recorded. Local changes include type
  and bit-cast integration, platform conditionals, and vector adaptation.
- The implementations also share substantial conversion comments and
  expressions with FP16. Comparison reference: commit
  `782eea126dc5c755827be751a099eb01826175cf`,
  [include/fp16/fp16.h](https://github.com/Maratyszcza/FP16/blob/782eea126dc5c755827be751a099eb01826175cf/include/fp16/fp16.h).
  Similarity alone does not prove the original import chain. Both sets of
  upstream notices are retained for the identified overlapping material;
  they are not presented
  as alternative permissions to discard either set.
- The 24 selected core assignment expressions match both the fixed v2.9.0
  source and PyTorch v2.0.0, commit
  `c263bd43e8e8502d4726643bc6fd046f0130ac0e`,
  [c10/util/Half.h](https://github.com/pytorch/pytorch/blob/c263bd43e8e8502d4726643bc6fd046f0130ac0e/c10/util/Half.h),
  after input-variable, qualifier and bit-cast-helper normalization. This
  is a source-expression comparison, not a runtime equivalence test. The
  BSD redistribution conditions and disclaimer are identical in those
  two root licenses; the retained v2.9.0 license also preserves the older
  copyright lines. This supports the identified adaptations under those
  upstream terms despite the unrecorded original import SHA.
- FP16 LICENSE history contains three changes: initial MIT with Georgia
  Institute of Technology copyright at
  `7ae046d3c2f9baa9ef716bf1dc3518ff05929afb`; Facebook added at
  `383cac22d1f65522f48907c4e5c67f3ec492f812`; Google added at
  `ba1d31f5eed2eb4a69e4dea3870a68c7c95f998f`. The MIT grant and disclaimer
  remain present in each. The last version is byte-identical to the
  retained fixed-reference license. FP16 uses literal powers of two where
  the PyTorch/local adaptation constructs the same float bit patterns.
- PyTorch's original BSD-style terms and full contributor copyright list are
  reproduced unchanged in [LICENSES/PyTorch-BSD.txt](LICENSES/PyTorch-BSD.txt),
  from that fixed commit's `LICENSE`. This includes its source/binary notice
  conditions and non-endorsement condition.
- FP16's original MIT terms and these original notices are reproduced
  unchanged in [LICENSES/FP16-MIT.txt](LICENSES/FP16-MIT.txt):

  ```text
  Copyright (c) 2017 Facebook Inc.
  Copyright (c) 2017 Georgia Institute of Technology
  Copyright 2019 Google LLC
  ```

## Random123

The Threefry/Philox algorithm constants in
`include/vecops/vec/details/random/threefry/Constants.h` and
`include/vecops/vec/details/random/philox/Constants.h` are adapted from
`include/Random123/threefry.h` and `include/Random123/philox.h`. The
known-answer values in `tests/vec/random/CounterVectors.h` come from
`tests/kat_vectors`. The upstream revision is
[`9545ff6413f258be2f04c1d319d99aaef7521150`](https://github.com/DEShawResearch/random123/tree/9545ff6413f258be2f04c1d319d99aaef7521150).
Copyright notices are 2010-2011 and 2010-2012, respectively, D. E. Shaw
Research. The original BSD-3-Clause text is retained in
[LICENSES/Random123-BSD-3-Clause.txt](LICENSES/Random123-BSD-3-Clause.txt).
Locally, constants and test vectors are typed C++ arrays, with independent
vector round implementations.

## Special function coefficients

`include/vecops/vec/details/SpecialMathCoefficients.h` groups coefficients
from the following sources for register-wise evaluation in vecops. The
local code packs the coefficients into ordered arrays and uses vector
arithmetic, masks and range handling.

| Source | Original notice and retained terms | Local material |
|---|---|---|
| [Boost.Math `include/boost/math/special_functions/detail/erf_inv.hpp`](https://github.com/boostorg/math/blob/5e088ffe2ed0e237b9069e3a7352865283d8f196/include/boost/math/special_functions/detail/erf_inv.hpp), commit `5e088ffe2ed0e237b9069e3a7352865283d8f196` | (C) Copyright John Maddock 2006. (C) Copyright Matt Borland 2024. Boost Software License, Version 1.0, text in [LICENSES/SLEEF-BSL-1.0.txt](LICENSES/SLEEF-BSL-1.0.txt), byte-identical to Boost's license file. | Inverse error rational coefficients for the binary64 center, shoulder and four tails. |
| [OpenLibm `src/s_erf.c`](https://github.com/JuliaMath/openlibm/blob/9fbeafcd4f1b6ef6aa3946c1c8faead50f38a94d/src/s_erf.c), commit `9fbeafcd4f1b6ef6aa3946c1c8faead50f38a94d` | Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at SunPro, a Sun Microsystems, Inc. business. The SunPro grant is preserved in the coefficient header and [LICENSES/FDLIBM-SunPro.txt](LICENSES/FDLIBM-SunPro.txt). | Forward error and complementary error rational coefficients. |
| [Arm optimized-routines `math/aarch64/sve/pa/erfinvf.c`](https://github.com/ARM-software/optimized-routines/blob/b7699ace53d8a525802036282d989f13f762911c/math/aarch64/sve/pa/erfinvf.c), commit `b7699ace53d8a525802036282d989f13f762911c` | Copyright (c) 2024-2026, Arm Limited. MIT OR Apache-2.0 WITH LLVM-exception. See [LICENSES/Arm-optimized-routines.txt](LICENSES/Arm-optimized-routines.txt). | Binary32 inverse error function coefficients. |

## Arm optimized-routines

Local material:

| Path under `include/vecops/vec/details/` | Material and local adaptation |
|---|---|
| `Math.h` | Shared f64 logarithm tables and Strict polynomial sets; tables reorganized into vecops constants |
| `sve/math/Exp.h` | Exponential coefficients and kernel structure; templated bases, accuracy tiers, and local special-case handling |
| `sve/math/Log.h` | Logarithm coefficients, tables and reduction structure; vecops integration |
| `sve/math/Trig.h` | Trigonometric reduction, SVE instruction choices and pi-scaled coefficients; templated families and local special cases |
| `sve/math/Reciprocal.h` | Reciprocal-square-root refinement design reference; source comments describe vecops accuracy tiers, not a verbatim upstream file |
| `x86/math/Log.h` | Arm-derived coefficients/tables adapted to x86 evaluation |
| `x86/math/Exp.h` | f16 constant bit-pattern comparison with Arm; its source attributes the f32 fits to vecops, separate from SLEEF f64 sets |

Project-owned numerical-policy changes in October 2026 centralize the
Strict-only gradual-output policy and scalar/SVE-fp16 IEEE bit-based flushing. The
SVE exponential tails retain the upstream-style scale-and-select structure;
x86 reconstruction applies the documented output cutoff even with hardware
FTZ disabled. These changes introduce no upstream coefficients or tables.

Fixed reference: commit `67126040cf80f956676fbf473c2d9bebdb475283` of
[ARM-software/optimized-routines](https://github.com/ARM-software/optimized-routines/tree/67126040cf80f956676fbf473c2d9bebdb475283).
`sve/math/Trig.h` already records this source commit. For the other families
it is a comparison reference; their original import revision is not recorded.

All three 128-entry f64 log tables (768 values) match that fixed source in
order, as do the three complete f64 Strict polynomial sets (15 values).
Selected f32/f64 exponential reduction and polynomial constants match at
their declared widths; all 39 distinct pi-sine/pi-tangent coefficients
also match the corresponding fixed Arm sources. Local evaluation and
accuracy-tier structure remain adapted.

An older comparison is optimized-routines v23.01, commit
`56e3bf05c19c4e28e1f5edd9093c712f16c5c32a`: its
[math/v_log_data.c](https://github.com/ARM-software/optimized-routines/blob/56e3bf05c19c4e28e1f5edd9093c712f16c5c32a/math/v_log_data.c)
contains the same 256 natural-log table values and carries
`Copyright (c) 2019, Arm Limited.` with the same dual-license identifier.
Its root license is byte-identical to the retained fixed-reference text.
These are demonstrated licensed content references, not guessed import
commits. Ordinary Taylor sets and the native f32 Strict log fits documented
with `scripts/log-native-design/` are local material; matching mathematical
constants alone is not evidence that all such sets were copied from Arm.

The referenced sources carry `MIT OR Apache-2.0 WITH LLVM-exception`.
Their complete original dual-license text, including the Arm root copyright,
is retained unchanged in
[LICENSES/Arm-optimized-routines.txt](LICENSES/Arm-optimized-routines.txt).
Arm-derived material remains available under those upstream terms; the
project-owned MIT notice does not substitute its owner or years.

Original per-file notices from the fixed reference are retained below.
Paths are relative to its `math/aarch64/` directory.

| Original notice | Referenced source files |
|---|---|
| Copyright (c) 2019-2026, Arm Limited. | `sve/cos.c`, `sve/cosf.c`, `sve/expf.c`, `sve/logf.c`, `sve/sin.c`, `sve/sinf.c` |
| Copyright (c) 2023-2025, Arm Limited. | `sve/cospi.c`, `sve/cospif.c`, `sve/sinpi.c`, `sve/sinpif.c`, `sve/tan.c` |
| Copyright (c) 2023-2026, Arm Limited. | `sve/exp.c`, `sve/exp10.c`, `sve/exp10f.c`, `sve/exp2.c`, `sve/exp2f.c`, `sve/sincos.c`, `sve/sincosf.c` |
| Copyright (c) 2020-2026, Arm Limited. | `sve/log.c`, `sve/tanf.c` |
| Copyright (c) 2022-2026, Arm Limited. | `sve/log10.c`, `sve/log10f.c`, `sve/log2.c`, `sve/log2f.c` |
| Copyright (c) 2025, Arm Limited. | `sve/rsqrt.c`, `sve/rsqrtf.c` |
| Copyright (c) 2024-2025, Arm Limited. | `sve/sincospi.c`, `sve/sincospif.c`, `sve/tanpi.c`, `sve/tanpif.c` |
| Copyright (c) 2022-2024, Arm Limited. | `v_log10_data.c`, `v_log2_data.c` |
| Copyright (c) 2019-2024, Arm Limited. | `v_log_data.c` |

## SLEEF

- Local material: `include/vecops/vec/details/x86/math/Exp.h`, the
  SLEEF-derived `xexp2`/`xexp10` minimax sets; and `x86/math/Trig.h`, the
  Strict f32/f64 unary u35 sets and cited reduction design.
  Other Taylor coefficients in the latter file are separately identified
  by its existing comments; they are not all attributed to SLEEF.
- Comparison reference: commit `7623d6cfa2712462880fa63a4d0f0b5f775d1a83`,
  [src/libm/sleefsimddp.c](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimddp.c)
  and [src/libm/sleefsimdsp.c](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c).
  The original import revision is not recorded. Local changes include
  extracting coefficient sets and expressing them in vecops templates.
- The complete f64 exp2/exp10 sets (11 values each) and Strict unary
  sine sets (4 f32 and 9 f64 values) also match SLEEF 3.6, commit
  `a99491afee2bae0b11e9ffbf3211349f43a5fd10`, at their declared widths.
  Its Boost license is byte-identical to the retained version. The older
  compared source files carry
  `Copyright Naoki Shibata and contributors 2010 - 2024.`; the newer
  reference carries the 2010 - 2025 notice below. The content and grant
  comparison supports the identified coefficient adaptations under
  BSL-1.0 without claiming which release was originally used.
- Original source copyright:

  ```text
  Copyright Naoki Shibata and contributors 2010 - 2025.
  ```

- Original Boost Software License 1.0 (`BSL-1.0`) text is retained unchanged
  in [LICENSES/SLEEF-BSL-1.0.txt](LICENSES/SLEEF-BSL-1.0.txt).

## LLVM libc design reference

`include/vecops/vec/details/x86/math/Trig.h` cites LLVM libc's table-free
small-range design, alongside SLEEF. This does not assert that complete LLVM
functions or all local coefficients were copied. Comparison reference:
commit `5215171a44273c2b24e6d6266f39ee8f5b04c30e`,
[libc/src/__support/math](https://github.com/llvm/llvm-project/tree/5215171a44273c2b24e6d6266f39ee8f5b04c30e/libc/src/__support/math),
including `sin.h`, `sinf.h`, `cos.h`, `cosf.h`, `tan.h`, and `tanf.h`.
The original design-reference revision is not recorded. No verbatim LLVM
function was identified in the reviewed local kernels: the local comments
distinguish a design reference, ordinary Taylor coefficients, and the
separately matched SLEEF unary sets. The missing historical reference SHA
therefore does not by itself establish an unresolved LLVM authorization
issue; the full LLVM license is retained conservatively.

The referenced files carry this original notice and identifier:

```text
Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
```

The original `libc/LICENSE.TXT` is retained unchanged in
[LICENSES/LLVM-libc.txt](LICENSES/LLVM-libc.txt), including the LLVM exception
and historical license appendix. This is a conservative reference notice,
not a relicensing of unrelated project code.

## KUPL

Fixed dependency revision, recorded in
`benchmarks/ops/matmul-otherlibs/dependencies.json`:
`bd7059eae348f1d77f73a9fbb1cadfe7a6405fb8` of
`https://atomgit.com/kunpengcompute/kupl.git`.
The same revision is accessible from the
[GitHub upstream mirror](https://github.com/kunpengcompute/kupl/tree/bd7059eae348f1d77f73a9fbb1cadfe7a6405fb8),
including `src/kupl_mma.h`.

This branch uses KUPL as an external optional benchmark dependency via
`benchmarks/ops/matmul-otherlibs/KUPLBench.cpp`; it does not contain
the `matmul/details/kernel/sme/KuplMma.h` feature provider. Linking or
redistributing the external KUPL library still requires its original notices.

KUPL is licensed under `MulanPSL-2.0`. Its complete original bilingual
license is reproduced unchanged in
[LICENSES/KUPL-MulanPSL-2.0.txt](LICENSES/KUPL-MulanPSL-2.0.txt).
The original source statement is:

```text
Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

KUPL is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
       http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
```

## External dependencies and benchmark inputs

These dependencies are fetched or supplied separately, rather than made
project-owned by the root MIT license. Follow each dependency's actual
version and any component-specific notices when distributing it or material
embedded from it. The table records existing configuration; it does not lock
currently unbounded Python requirements or claim a build was performed.

| Dependency or reference | Existing configured version | License material |
|---|---|---|
| GoogleTest (optional tests) | `v1.17.0` tag | [Upstream LICENSE](https://github.com/google/googletest/blob/v1.17.0/LICENSE) |
| Google Benchmark (optional benchmarks) | `v1.8.3` tag | [Upstream LICENSE](https://github.com/google/benchmark/blob/v1.8.3/LICENSE) |
| pybind11 / scikit-build-core (Python build) | `>=2.13` / `>=0.11` | Record the actual installed versions and their notices for each distribution |
| NumPy / PyTorch (optional framework adapters) | `>=1.23` / `>=2.9` | Record actual framework versions and component notices; these adapters do not relicense those frameworks |
| OpenBLAS | `e0166008be8e466242aa76b2ff75ce3f0fbf574a` | [LICENSE](https://github.com/OpenMathLib/OpenBLAS/blob/e0166008be8e466242aa76b2ff75ce3f0fbf574a/LICENSE) |
| oneDNN | `0e2a5bfeef1bfbffc3137464606540233086ce9b` | [LICENSE](https://github.com/uxlfoundation/oneDNN/blob/0e2a5bfeef1bfbffc3137464606540233086ce9b/LICENSE) |
| LIBXSMM | `3668d249637792dcc988414eb3d2a374033743df` | [LICENSE.md](https://github.com/libxsmm/libxsmm/blob/3668d249637792dcc988414eb3d2a374033743df/LICENSE.md) |
| Arm Compute Library | `2a8ca9840a3112d12d6cc68e49e6c833f9759fd6` | [LICENSES/MIT.txt](https://github.com/ARM-software/ComputeLibrary/blob/2a8ca9840a3112d12d6cc68e49e6c833f9759fd6/LICENSES/MIT.txt); inspect the actual linked components |
| KUPL (optional benchmark provider) | `bd7059eae348f1d77f73a9fbb1cadfe7a6405fb8` | See KUPL above |
| AlphaFold 3 (shape reference) | `c0f97eda2f1f482fd94d3a38bece18c7069b4a5c` | [Source LICENSE](https://github.com/google-deepmind/alphafold3/blob/c0f97eda2f1f482fd94d3a38bece18c7069b4a5c/LICENSE) |

`benchmarks/ops/matmul-otherlibs/Cases.h` records representative dimensions
from AlphaFold 3 `GridSelfAttention` defaults; the source reference is
[modules.py](https://github.com/google-deepmind/alphafold3/blob/c0f97eda2f1f482fd94d3a38bece18c7069b4a5c/src/alphafold3/model/network/modules.py),
whose original notice is `Copyright 2024 DeepMind Technologies Limited`.
This checkout contains benchmark shape descriptions, not AlphaFold model
weights or a licensed copy of its databases. Source-code permission does not
grant rights to separately supplied weights, datasets, or service outputs.
Benchmark results describe their recorded revisions and environments; they
do not establish performance for a different release revision.

Before distributing an SDK, sdist, wheel, or linked benchmark executable,
check the actual artifact contains the applicable license texts and notices.
Adding these source-tree materials alone does not change installation or
packaging rules, or prove that artifact-level requirements have been met.

## toml++ (memory plan TOML codec)

- Local material: `third_party/tomlplusplus/toml.hpp`, the unmodified upstream
  amalgamated header from toml++ v3.4.0, full upstream commit
  `30172438cee64926dc41fdd9c11fb3ba5b2ba9de`.
- Source: [marzer/tomlplusplus, toml.hpp](https://github.com/marzer/tomlplusplus/blob/30172438cee64926dc41fdd9c11fb3ba5b2ba9de/toml.hpp).
- License: MIT. The original header notices are retained. The complete,
  unmodified upstream `LICENSE` is retained in
  [LICENSES/tomlplusplus-MIT.txt](LICENSES/tomlplusplus-MIT.txt), including
  `Copyright (c) Mark Gillard <mark.gillard@outlook.com.au>`.
- Local changes to the imported header and license: none. The project-owned
  adapter is `src/memory/Serialization.cpp`; it uses the upstream parser and
  formatter and enforces the vecops recipe/layout schema separately.

## AF3-torchneo prepared-model infrastructure

The following Python modules were moved from the AF3-torchneo working tree
based on commit `35ec5bc5bab3f26e02faf8e1054ee7a3b65b468c`. The import includes
working-tree changes following that commit. All files retain their original
`Copyright 2026 HenryRenYz and af3-torchneo contributors` notice.

| AF3-torchneo source under `src/alphafold3/torch/` | Local module under `python/vecops/` | License |
|---|---|---|
| `prepared_graph.py` | `graph/prepared.py` | CC-BY-NC-SA-4.0 |
| `metadata_prepare.py` | `graph/metadata_regions.py` | CC-BY-NC-SA-4.0 |
| `prepared_cache.py` | `graph/template_cache.py`, `graph/state_contract.py` | CC-BY-NC-SA-4.0 |
| `layer_capture.py` | `graph/layer_capture.py` | CC-BY-NC-SA-4.0 |
| `discovery_cache.py` | `graph/discovery_cache.py` | CC-BY-NC-SA-4.0 |
| `framework_budget.py` | `planner/framework_budget.py` | MIT |
| `memory_state.py` | `graph/resident_state.py`, `graph/_resident_state.py` | MIT |
| `memory_policy.py` | `memory/placement.py` | MIT |

Local adaptations extract application policy into parameters and reuse the
existing VecOps graph, allocator, and communication APIs. The CC-BY-NC-SA-4.0
modules retain the upstream license reproduced in
[LICENSES/AF3-torchneo-CC-BY-NC-SA-4.0.txt](LICENSES/AF3-torchneo-CC-BY-NC-SA-4.0.txt).
The upstream source is the AF3-torchneo repository at
`ssh://git@gitlab.creatio.vip:10019/HenryRenYz/af3-torch.git`.

## AF3-torchneo attention packing

The shared K/V allocation, fill and view helpers in
`python/vecops/language/_library/attention.py` adapt
`_pack_shared_kv`, `_shared_kv_views` and `_pack_projected_kv` from
`src/alphafold3/torch/acceleration/vecops/kernels/dsl_diffusion_attention.py`
in that AF3-torchneo repository. The source tree is based on commit
`cbfc6806d69f85a7df392a97ff5a6d8005f69144` and includes working-tree
changes. The source file from the frozen B0 tree has SHA-256
`caf76e8a0b24f50c8393eb9a19821072adca2dd8ce4e208c6e90411fd7b3f6b5`.

The source declares `2026 HenryRenYz and af3-torchneo contributors` and
`MIT`, both retained in the VecOps file. The full original permission,
copyright notices and disclaimer appear in
[LICENSES/AF3-torchneo-Project-MIT.txt](LICENSES/AF3-torchneo-Project-MIT.txt).
The local adaptation accepts separate K/V shapes, preserves direct
tile output with explicit alignment and tail checks, and shares the
backing across a kernel's query tiles.
