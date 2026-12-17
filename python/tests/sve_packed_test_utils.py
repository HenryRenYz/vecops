# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Shared DSL templates for ordinary-SVE products with SME-packed operands."""

import vecops.language as T
from vecops._arm_vector_state import VectorState
from vecops.language._compiler.backends.cpu.backend import CPUBackend


def packed_mmla_template(
  dtype="bfloat16", output=None, *, shape=None, seed=True, pipeline="bias_relu", scope=False, bm=None, bn=None, bk=None
):
  output = output or ("float32" if dtype in {"bfloat16", "float16"} else "int32")
  acc = "float32" if dtype in {"bfloat16", "float16"} else "int32"
  M, N, K = tuple(T.Const(v) for v in shape) if shape else tuple(T.dynamic(lower=0) for _ in range(3))
  PSA, PSB = T.dynamic(lower=0), T.dynamic(lower=0)
  C0, C1, D0, D1 = (T.dynamic() for _ in range(4))
  blocked = any(v is not None for v in (bm, bn, bk))

  @T.func
  def compute(AP, BP, D, C, Bias):
    a = T.packed_view(AP, (M, K), side="A", format="sme")
    b = T.packed_view(BP, (K, N), side="B", format="sme")
    initial = T.load(D) if seed else None
    result = (
      T.matmul(a, b, acc=initial, BM=bm, BN=bn, BK=bk)
      if blocked
      else T.dot(a, b, acc=initial)
    )
    if pipeline == "bias_relu":
      T.store(C, T.max(result + T.load(Bias), 0))
    elif pipeline == "affine":
      T.store(C, result * 0.5 + 1)
    else:
      T.store(C, result)

  @T.template
  def kernel(
    A: T.Tensor((M, K), dtype=dtype),
    AP: T.Tensor((PSA,), dtype=dtype),
    BP: T.Tensor((PSB,), dtype=dtype),
    D: T.Tensor((M, N), (D0, D1), acc),
    C: T.Tensor((M, N), (C0, C1), output, access="output"),
    Bias: T.Tensor((1, N), dtype=acc),
  ):
    if scope:
      with T.sme.region():
        compute(AP, BP, D, C, Bias)
    else:
      compute(AP, BP, D, C, Bias)

  return kernel


def lower_packed_mmla(*, vl=None, svl=None, **kwargs):
  return (
    CPUBackend()
    .lower(
      packed_mmla_template(**kwargs).ir,
      (),
      target="SME",
      options={"cpu_matmul_pipeline": "off", "_vector_state": VectorState(vl, svl)},
    )
    .source
  )
