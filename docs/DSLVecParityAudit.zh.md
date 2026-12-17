<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# VecOps DSL 与 C++ vec 表达能力审计

2026-12-11 · VecOps `328bce4638e545c1381cf56dc3cb8cbdf09c11ee` · AF3 `021fe775f1ff298c77597dc1eeb9ce0f2383e26b`

结论基于两个工作树的当前源码，包含未提交改动。关键文件的校验和已保存。以 `include/vecops/vec` 的公共调用合同、选项合法性和实际后端路径为基准，对照 DSL 的公共入口、前端、IR、CPU 生成代码和 AF3 接入点。算法级比较另外对照了 C++ `ops`。报告中的代码片段和改动顺序用于设计讨论，交付包括本报告和独立验证探针。 [审计时文件校验和](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/audited-files.sha256)

本文记录修改前的状态。实现与复测见[修复与复审报告](DSLVecParityFix.zh.md)。

## 结论

- **`T.exp_neg`、`T.exp2_neg` 仍在公开 DSL 中。** C++ 已用普通 exp 加范围选项表达。DSL 普通 `T.exp/exp2/exp10` 也已支持这一写法。VecOps 库内有 7 处 `T.exp_neg`，AF3 源码有 1 处直接调用。函数名还参与 CPU 后端的特判和一处 FP32 寄存器投影选择，迁移需要一起处理。 [DSL 操作表](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/operations/builtin.py:206) · [投影条件](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/analysis/projection.py:77) · [AF3 直接调用](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_evoformer.py:261)
- **Attention 有一处现存范围违约，已在本机运行确认。** `_update_attention_rows` 用有效分数求最大值，却对原始分数做非正 exp，再用 `T.where` 丢掉无效结果。tile 的 `where` 会先计算两侧。被屏蔽的分数比有效最大值高时，仍有正输入进入 C++ exp。应把 `valid` 用作 exp 本身的执行掩码，或者先把无效输入替换成合法值。 [出问题的调用](/home/renyz/project/vecops-neo/python/vecops/language/_library/attention.py:144) · [where lowering](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/cpp/vectors.py:377)
- **最值得补齐的是掩码与 inactive 语义、转换选项、结构化浮点事实。** 现有 API 能表达大量 C++ vec 操作，缺口集中在相邻入口的选项不一致、能拼出结果却丢了原语的屏蔽语义、同一选项在前端和后端之间改变了含义。见下表。
- **建议同时支持值级事实和逐调用承诺。** 值级事实应在程序点对具体值版本和 lane 生效，来自证明、通过的运行时检查或显式用户承诺。后端只给支持且能消费该事实的 C++ 原语生成选项。精度、结果 subnormal 策略、舍入、转换溢出和 inactive 填充继续作为操作语义。
- **`assert` 可以直接写复合条件。** 整数 `and` 和链式比较可提供后续证明，`or` 可运行但通常无法推导其各分支共同蕴含的范围。当前 `T.static_assert` 只认前端真值常量。两者都不会把浮点值域自动送进 vec 的 lowering。

## 1. 专用旧名与候选清理项

| 项目 | 当前状态 | 建议 |
|---|---|---|
| `exp_neg`、`exp2_neg` | 公共操作注册、CPU 名称映射、参考解释器和测试仍保留。`exp_neg` 的 7 个库调用集中在 sigmoid、softmax 和 Attention。库内和 AF3 应用代码未找到 `exp2_neg` 调用，测试仍有覆盖。C++ 公共头没有这两个名字，内部仍有非正专用实现。`exp10_neg` 未在两边的公共实现或 AF3 调用中找到 | 用普通 `exp/exp2` 加 `assume="nonpositive_or_nan"`。先保住尾部和融合路径，再移除旧 IR 名、解释器分支和测试特判。无需补 `exp10_neg` |
| `T.saturating_add/sub` | 分别发射 `vec::add/sub(..., opt::saturate)`。普通 `+` / `-` 无选项语法，DSL 尚无相应的统一命名入口 | 先补能带 `mask/first/other/zero` 和整数 `overflow` 的统一显式入口，保留运算符糖。届时再决定饱和专名是否保留为薄糖 |
| `T.fma` 与 `T.fmsub/fnmadd/fnmsub` | `fma` 是旧的专用前端分支，生成 `fmadd`，标量走 `std::fma`。后三个已有 pointwise 选项 | 共享选项处理，保留 `fma` 的拼写和已有弱标量 dtype 提升。补齐检查后再收敛 scalar/vec 路径 |
| C++ `exp_fast/log_fast/log2_est/rcp_fast/ndtri_strict` 等固定精度转发 | DSL 已用 `accuracy=`，对应能力存在。C++ 这些名字仍公开 | 无需把固定精度别名带入 DSL |
| `T._packing_offset` | 仍在 DSL 的 `__all__`，搜索到的执行调用在 DSL packing 库内部。它携带 packed 布局偏移，现有库需要其 lowering | 建议从公开导出中收回，先保留内部操作及 packed 布局合同 |
| `T.softmax` / `T.library.softmax`、`layernorm`、`transpose_copy` | 顶层只是重导出。同一个函数对象和算法 | 可以统一文档推荐写法。无独立 lowering 债务 |
| `arange/iota/indices`、`as_value/as_vector/as_mask`、`lower_half/upper_half`、`dot/matmul` | 分别涉及序列起点和向量几何、坐标轴、值类别、寄存器分段、局部矩阵值和分块调度。内部 `lower/upper` 等 IR 名另有角色 | 保留有不同合同的入口。判断旧名以语义和调用路径为依据 |
| `softmax_inverse` | strict 走 dtype 对应的 `1 / denominator`，fast/estimate 用对应 `rcp`。这是 softmax 库内数值合同 | 保留。显式调用 `T.rcp(..., accuracy="strict")` 有自己的原语合同 |

[库数学源码](/home/renyz/project/vecops-neo/python/vecops/language/_library/math.py:11) · [Attention 源码](/home/renyz/project/vecops-neo/python/vecops/language/_library/attention.py:76) · [CPU 操作映射](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/implementations.py:141) · [公开重导出](/home/renyz/project/vecops-neo/python/vecops/language/__init__.py:54)

### 非正 exp 迁移需要保住的行为

`nonpositive_or_nan` 精确表示 `[-∞, 0] ∪ {NaN}`，包含 `-∞` 和两种零。闭区间本身排除 NaN。`T.exp(x, assume=(-inf, 0))` 适合已经证明无 NaN 的站点。sigmoid 的 `-abs(x)`、max-centered softmax 和 Attention 的 max/delta 传播都应保留原来的 NaN 合同。本机在 37 个 FP32 元素、Estimate、`-UNDEBUG` 下比较 `exp_neg(load + 1)` 与 `exp(load + 1, assume="nonpositive_or_nan")`，包含 `-∞`、NaN、尾部以及加一后物理 padding 为正的情况，两份逐元素十六进制输出一致。

生成代码有区别。旧操作在不完整段上把填充 lane 清零后仍可走 `math_words`。普通 exp 带显式假设时，在不完整段用 `opt::first(active)` 或把显式掩码与尾部相交，完整段仍可走 wordwise。这组数值验证覆盖该例。当前性能、ARM 代码和更广 dtype/精度组合需另外验收。`projection.py` 目前只通过 `exp_neg` 且 `data == "fast"` 识别一类 FP32 算术投影。普通 exp 的选项对象无法通过这条识别，迁移应按语义匹配精度、范围和掩码。 [C++ 浮点事实](/home/renyz/project/vecops-neo/include/vecops/vec/Options.h:165) · [尾部 lowering](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/cpp/vectors.py:450) · [投影](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/analysis/projection.py:77)

### Attention 反例

直接把库的 `_update_attention_rows` 编译为 AVX-512 C++，输入一行 37 个分数。第 0 lane 无效，其余 36 个有效分数均为 0。第 0 lane 分数为 -9 时运行输出 `masked=0 valid=1 total=36`。把第 0 lane 改为 +9 后，max 仍为 0，带假设的 exp 收到 +9，触发 C++ `validate_math_facts` 并以 134 退出。独立最小用例同样复现。把 `valid` 传进普通 exp、设 `zero=True` 后，最小用例和真实 helper 的独立候选均通过。候选在 +9 的输入下返回 `masked=0 valid=1 total=36`。release 下这项检查会移除，现有证据为输入合同被违反，不据此推断 release 产出已错。

建议在库内改用带掩码的调用。

```python
weights = T.exp(
    scores - safe_maximum,
    accuracy=accuracy,
    assume="nonpositive_or_nan",
    mask=valid,
    zero=True,
)
```

`_update_attention_rows` 是 online Attention 的逐行分支。SVE/SME 默认优先选 `_update_attention_block`，该分支把 `masked_scores` 写回后才做 exp。AF3 自有 `_single_attention_tile` 也先把无效 logit 换成 `-∞`，源码中不存在同一个前置失配。AF3 通过 `T.library.scaled_dot_product_attention` 间接调用库，是否走到逐行分支取决于目标和调度。 [调度选择](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/policies.py:14) · [库分支](/home/renyz/project/vecops-neo/python/vecops/language/_library/attention.py:558) · [AF3 Diffusion](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_diffusion_attention.py:132) · [AF3 Grid](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_grid_attention.py:41)

## 2. 从 C++ vec 到 DSL 的能力对照

这里的 tile 指逻辑多维值，可以分块、广播和流式执行。`T.Vector(dtype, N=.../pow=...)` 指逻辑向量几何，也可能被拆成几个物理寄存器。相同公共 pointwise 操作用于两种值。一个 C++ Tag 的选项是否适用于 DSL，取决于它描述整个逻辑值、单次内存访问，还是特定物理寄存器布局。

| C++ vec 能力 | DSL 当前实现 | 判断 |
|---|---|---|
| `exp/exp2/exp10`、`sin/cos/tan` 与 `*pi`、`sincos/sincospi`、log、rcp/rsqrt、`log1p/expm1/erf/erfc/erfinv/erfcinv/ndtr/ndtri` | 有相应公共操作。适用 math 操作有 strict/fast/estimate。fused sincos 返回两项，生成 C++ 输出引用 | 大体对齐。log、rcp/rsqrt 当前 C++ 自己拒绝输入范围选项，DSL 拒绝属于两端一致。多结果 DSL 限定有 tile/vector 输入，单一标量调用是前端缺口 |
| 浮点输入事实 `no_nan`、`finite`、开闭端点、精确 dyadic 与通用 `or_nan` | exp/三角支持三个字符串旗标、闭区间二元组及其交集。缺任意开闭端点、通用“区间或 NaN”和完整 bound 表示。DSL 或可用精确浮点数或捕获无穷常量表达一个特例，当前词法/类型约束限制了整数端点和常量写法 | 实际能力缺口。用结构化、不可变事实对象取代扩增字符串列表。三角例可用闭区间表达可表示的数值范围，C++ 预设常量则缺直接入口 |
| `opt::math::*` 和 `opt::fp::preserve_subnormals` | math 精度和已注册的 subnormal 组合可用。exp/rcp/rsqrt 为 strict，三角为 BF16 的受支持组合。结果策略和输入事实已经有不同参数 | 建议保留独立参数与同一套每-操作合法性 |
| 加减乘除、min/max、neg、比较、shifts、基础 bit CPO 的掩码与 inactive | 运算符、`T.min/max` 多数只接受值。`T.fma(mask=...)` 被拒。`fmsub`、`clamp`、`mul_hi/mul_lohi`、分类、舍入、旋转、位计数与所注册 math 能表达 `mask/first/other/zero` | 属于前端覆盖缺口。普通 `T.where(m, a / b, other)` 会先算除法，不能统一替代原语掩码。比较的默认 inactive 与数值原语也要分别核对 |
| `first(n)`、显式 `unmasked` 和归约过滤 | DSL 对有选项操作把 `first` 转为逻辑末轴的前缀，应用到每一行，尾部再交。`load/store` 通过视图、`mask` 和自动尾部表达，未直接暴露 `first`。内置数值归约支持 `mask`，前端把无效输入替成中性值再归约。自定义 reducer 的 `mask` 被拒 | 逻辑前缀和自动尾部合理。显式 `unmasked` 不应越过逻辑边界。需要把要求屏蔽上游求值的接口与“只过滤归约输入”区分 |
| `opt::bcst(value)`、`opt::bcst<K>(array)` | 标量和长度一的值可以广播。常规向量表达式会先生成 `fill` 或相应广播，而 C++ 的 CPO 可携带延迟广播的来源。标量 masked 路径局部已发出 `bcst` | 数值可表达。缺显式传递元素广播来源与访问形状的能力。以后端识别合法单元素读为先，不因要求广播而加宽读取，也不保证某个 ISA 指令 |
| ordered/unordered 转换、`cvt::lane<P>`、lane merge、独立 mask 重绑定 | `T.cast` 支持 ordered 的通常行为、整数窄化 wrap、`fits_destination`、f32→bf16 preserve、rank-1 lane phase。lane narrowing 固定零填。缺 unordered、lane merge、带掩码的转换原语调用 | unordered 在正常 tile 中会改变逻辑 lane 归属，默认 ordered 是设计所需。显式寄存器层缺 unordered 和 inactive 控制有实际影响。用 `where` 可做输出合并，无法把执行掩码传到转换或其假设验证 |
| memory 各选项组合 | contiguous/strided 由视图决定。`load/store/copy` 暴露部分 alignment、temporality、split。indexed 走 gather/scatter，使用逻辑坐标并检查有效 lane。显式 byte scale、直接资源选项和 unordered conversion 无统一入口。load 暴露 `other`，store/copy 部分数值 policy 用独立 cast | 字节地址和资源证明适合显式 vec/typed view 层。tile 保有逻辑索引和 OOB 合同。有选项进后端时要检查实际是合并的 memory CPO，还是 cast 后访问。源码中 `aligned` 是守卫下的偏好，会在非完整/不对齐路径回退，C++ `mem::aligned` 则携带对齐前提 |
| `opt::resources<...>`、固定/动态 stride、资源 owner | DSL 能表示调度与架构 lexical region，资源证明主要由 lowering 产生。没有每个访问直接接受任意资源集合的入口 | 有设计理由。资源由架构 region 和调用前置条件证明，可增加合法的显式 region 接口。没有必要复制 C++ resolved request 类型 |
| prefetch L1/L2、keep/stream、read/write | `T.prefetch(view, level=..., temporal=..., intent=...)` 均可表达，空视图守卫 | 对齐。实际可用 hint 由后端决定 |
| fill、get/set、mask query、shuffle/位重解释、half/interleave、iota | `full/zeros`、`element_at/set`、`mask_*`、`shuf/local_shuf`、`bitcast`、half/concat/interleave 和 `iota` 等均有对应。DSL 用逻辑范围和 `as_mask`，C++ 用 Tag 的 mask granularity | 大体对齐。C++ `get`、`fill` 与 load 的宿主指针/initializer-list 重载不要求逐项复制。需在固定与 scalable tag、跨物理 word 的 shuffle、dtype 变化和 tail 上比较语义 |
| grouped widening dot、AMX/SVE/SME 指令层 | `T.widening_dot` 用 rank-1 分组、逻辑尾部补零和可选累加。SVE 有 segment/row-pair/MMLA 等，SME/AMX 有 region、load/store、MOPA/TDP、ZA 操作。C++ 可手动管理配置、SVCR、资源和物理寄存器 | 层级不同。逐项核对算法和 ISA 组合的合法性。裸状态开关放到 DSL 普通 tile 会破坏 region 校验与寄存器生存期 |
| RNG、AES | Threefry/Philox、uniform、Box–Muller、逆 CDF 和 AES 已覆盖。DSL AES `aes_counter` 通过 11/13/15 项的展开 key tuple 推得 10/12/14 rounds，C++ 直接收 `key_at` 回调和 `rounds`。更新引用转为 DSL tuple | 固定已展开 key 的算法覆盖，任意 key provider 的接口缺口有编译和生存期理由。有需要时可用专门 DSL helper；无需给 fixed-round Threefry/Philox 增设 round option |
| 用户扩展 | `T.register_elementwise` 可挂接同形状、单结果 CPO。其注册面没有任意 option pack、load/store 副作用、多结果 ABI 的表达 | 是受限扩展点。内建 family 的选项和结果约束有依据，新增 family 需明确合同 |

[DSL 选项合同](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/operations/builtin.py:192) · [C++ 算术](/home/renyz/project/vecops-neo/include/vecops/vec/Arithmetic.h:632) · [C++ 比较](/home/renyz/project/vecops-neo/include/vecops/vec/Comparison.h:327) · [C++ 转换判定](/home/renyz/project/vecops-neo/include/vecops/vec/details/Conversion.h:67) · [C++ 内存转换判定](/home/renyz/project/vecops-neo/include/vecops/vec/details/ConversionMemory.h:67) · [C++ 广播与索引选项](/home/renyz/project/vecops-neo/include/vecops/vec/Options.h:198) · [DSL 内存几何](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/primitives.py:178) · [DSL 多结果合同](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/operations/register_intrinsics.py:26)

转换与极值还有三处具体合同差异。

- `T.cast(..., fits_destination=True)` 已经生成 `opt::assume(cvt::fits_destination)`，向量尾部另加活动掩码。这个事实描述指定转换的向零截断结果可以用目的整数表示，带源/目的类型。浮点有限并不能推出可表示。`load_convert/store_convert` 的 C++ 当前合法选项同样不接这个假设。DSL 显式“load 再 cast”可以表达转换合同，融合应等 C++ 公共入口支持或在后端保持同一语义。 [DSL conversion](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/cpp/vectors.py:340) · [C++ 转换文档](/home/renyz/project/vecops-neo/include/vecops/vec/Conversion.h:89)
- `T.load(..., preserve_subnormals=True)` 被拒，与 C++ `load_convert` 当前限制一致。f32→bf16 值计算可用 `T.cast(T.load(...), ..., preserve_subnormals=True)`；`store/copy(..., preserve_subnormals=True)` 前端目前也是把显式转换应用于 value。C++ 的单次 store-convert 原语仅对支持的 ordered contiguous 组合暴露 gradual 转换。 [C++ 内存合法性](/home/renyz/project/vecops-neo/include/vecops/vec/details/ConversionMemory.h:164) · [DSL store/copy](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/parser.py:833)
- C++ extrema 的 NaN、signed zero 合同随 backend。DSL 的 scalar `min/max` 发 `std::min/max` 或内联 scalar compare，shaped 路径发 vec CPO。当前源码可推得 x86 略有不同，例如 equal 时 scalar 保留第一个，x86 SIMD min/max 选择第二个。用两条实际 emission 对应的原语在 AVX-512 验证。输入 `(-0,+0)` 时结果分别为 `-0` 和 `+0`，输入 `(NaN,1)` 时分别为 NaN 和 1，交换参数后分别为 1 和 NaN。这是需要显式对齐或记录的数值语义。 [extrema 原语对照](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/extrema.log) [C++ 合同](/home/renyz/project/vecops-neo/include/vecops/vec/Arithmetic.h:879) · [DSL scalar](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/cpp/expressions.py:240) · [x86 SIMD](/home/renyz/project/vecops-neo/include/vecops/vec/details/x86/Arithmetic.h:1208)

- SME streaming 是具体的架构层差异。C++ 的 manual owner 在 Vec/Mask 局限于 owner 内、计算 helper 均内联等前提下，可以通过 `VECOPS_SVE_INLINE_MATH_SPECIALS` 支持 vector exp/log/rcp/rsqrt。DSL 的显式 `sme.apply` 预设主要允许无访存的转换、比较和选择。编译器规划的 FP32 writeback 放宽到部分算术，目前数学范围特化又写死在 `exp_neg/fast`。普通 exp 替换旧名时要保住这个特化入口，同时继续验证 FA64、VL/SVL 和 no-call 条件。 [C++ SME 合同](/home/renyz/project/vecops-neo/include/vecops/vec/SME.h:12) · [DSL owner 校验](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/hardware.py:113) · [writeback 限制](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/analysis/projection.py:41)

## 3. 反向能力与库函数

| DSL 能表达什么 | C++ vec 对应边界 | 应落的位置 |
|---|---|---|
| N 维广播、axis 归约、`map_rows`、`reduce_sum_squares`、自定义 reducer、tuple 状态、`scan` 的 reverse/exclusive | vec 的 `reduce_add/min/max` 是一个逻辑 Tag 的横向归约。C++ 可以手写循环，vec 公共 API 当前没有 generic scan 或专门的 sum-of-squares 累积合同 | axis、tuple 与分块留在 DSL/HOP。若 C++ 用户需要单 tag prefix scan 或带特定精度合同的 sum of squares，补 vec 原语有独立价值 |
| `//`、`%`、`ceildiv` 作用于逻辑整数值 | DSL 有按 lane scalar fallback 和适用整数/常数的规约。vec 公共 `div` 不能直接担当全部 Python floor/remainder 语义 | DSL 语义合理。若词法/后端频繁为 `//` 和 `%` 付出 scalarization，可独立考虑 C++ vec 的正整常数或整向量原语 |
| 任意合法逻辑向量长度、动态边界、跨块 tile 投影、广播和组合 | Vec 的 fixed/scalable Tag 表征有编译期和 ISA 限制 | DSL 的合法化和 strip-mining 本来就比单 Tag 更广。C++ 不必提供任意大的寄存器对象 |
| 带形状和 stride 的多维 gather/scatter、OOB 检查、重复写入顺序与 `unique=True` | vec 能做低层 indexed/strided，索引和有效内存由调用者提供。C++ 有逻辑 lane 的重复 store 合同 | DSL 的 `unique` 是索引集合的承诺，适合绑定到本次使能 lane 的 scatter，不能从无关的值域或布局声明推出 |
| `T.func` 组合、`dot/matmul`、batched/shared packing、`transpose_copy`、row-group 自动调度 | 用 C++ vec、tensor、kernel、matmul 能写，单个 vec CPO 不提供算法级控制 | 保持分层。比较 AMX/SME 选型、pack 格式、带 alias 的 epilogue 和寄存器代码时以相同高级配置为前提 |
| `T.grid/team`、原子操作、`pipelined`、double buffer、运行时 shape guard 和 alias planner | 对应 C++ 的 execution、kernel、runtime 或宿主结构 | 属于 DSL 表达和编译功能。跨这些结构携带的事实要有作用域、事件顺序和 ownership 约束 |

[Vector 几何](/home/renyz/project/vecops-neo/python/vecops/language/dsl.py:19) · [generic fold](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/reducers.py:45) · [C++ 横向归约](/home/renyz/project/vecops-neo/include/vecops/vec/Reduction.h:23) · [batched matmul](/home/renyz/project/vecops-neo/python/vecops/language/_library/batched_matmul.py:9)

库级差异同样要用实际合同看：

- **Softmax / masked softmax。** DSL 有 axis、mask、unroll、accuracy，输入累积通常为 FP32 或 FP64。C++ `ops::SoftmaxConfig` 公开 compute type、accuracy、允许 online、缓存 exp preserve subnormals。DSL 原语可以请求 strict gradual exp，现有 `T.library.softmax` 和 `masked_softmax` 没有直接透传这个开关，也没有对应的 per-call online 开关。对齐应从算法级需求出发。 [DSL softmax](/home/renyz/project/vecops-neo/python/vecops/language/_library/math.py:139) · [C++ Softmax 配置](/home/renyz/project/vecops-neo/include/vecops/ops/Softmax.h:41)
- **LayerNorm / RMSNorm。** 已有 axis、compute dtype、eps、scale/bias、centered/moments、unroll、fused moments 组合，AF3 真实使用其中多项。当前内部 `rsqrt` 用默认 strict。C++ `ops::layer_norm` 固定归约末轴、仿射参数要求匹配末轴的 rank-1 张量、方差采用 moments，配置公开 compute type 和 eps。DSL 允许显式 axis、centered 方差和更一般的仿射广播。这是 C++ 此高级入口的设计限制。比较数值时应固定 accumulation、variance 和转换边界。 [C++ LayerNorm 合同](/home/renyz/project/vecops-neo/include/vecops/ops/LayerNorm.h:44) [DSL LayerNorm](/home/renyz/project/vecops-neo/python/vecops/language/library.py:52) · [范数内部原语](/home/renyz/project/vecops-neo/python/vecops/language/_library/math.py:50) · [AF3 共享调用](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_common.py:77)
- **Attention / sigmoid / SiLU。** Attention 支持 packed K/V 或 block 索引、bias、分开的 query/key mask、causal offsets、概率 dtype、epilogue 以及控制矩阵后端。C++ `AttentionConfig` 另暴露明确的 materialized/streaming 策略、Matmul atom、QueryBlock、KeyValueBlock 和 sparse pack cache，C++ SDPA 还接收二维 keep mask。DSL 当前 library 无直接 per-score keep mask 参数，bias 不能保留一般浮点输入下相同的掩码合同。DSL 的位移可表达两种 causal 对齐，也可给出其他 offset。DSL caller 可通过 packed 参数控制复用，并可以在库调用内指定 epilogue 和独立概率 dtype。C++ 的概率 dtype 由对称 Matmul atom 决定。AF3 的 IBS 采样和 block map 是在 Grid 调用前组合的 DSL 代码，C++ IBS 则封装了可配置的 indexer、sampler 与 sparse attention。 [C++ Attention 配置](/home/renyz/project/vecops-neo/include/vecops/ops/details/attention/SDPA.h:22) · [AF3 block map](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_grid_attention.py:557)sigmoid/SiLU 组合数值原语，前者升精度、保留稳定分支及 NaN 行为。两类 AF3 调用通过公共 DSL library 已经复用，修复与迁移应先在库入口验证。 [Attention 配置](/home/renyz/project/vecops-neo/python/vecops/language/_library/attention.py:344) · [sigmoid](/home/renyz/project/vecops-neo/python/vecops/language/_library/math.py:26)
- **其他公开库入口。** `transpose_registers/pack_interleave` 组合寄存器重排。`pack_b_compensated`、`quantize_per_row_u8/dequantize_per_row_column` 组合布局和转换。`T.random.uniform_at/uniform_pair` 在公开 counter CPO 上构造确定性索引流。这些名称对应独立算法合同。AF3 另有原生资源文件调用 vecops C++，如 `GridRandom.h`，其存在本身无法证明 DSL 缺原语。 [库出口清单](/home/renyz/project/vecops-neo/python/vecops/language/library.py:19) · [随机库](/home/renyz/project/vecops-neo/python/vecops/language/random.py:9) · [AF3 C++ 随机资源](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/resources/GridRandom.h:19)

## 4. assert、static_assert 和复合条件

这里讨论的断言位于 DSL template/helper 内。宿主 Python factory 的 `assert` 按 Python 执行，`T.Predicate` 的真值表示已知为真，不能当作延迟到 kernel 的运行时条件。 [宿主符号谓词](/home/renyz/project/vecops-neo/python/vecops/language/expr.py:19)

| 问题 | 当前行为 | 合适用法 |
|---|---|---|
| 何时用 `T.static_assert` | AST 前端当场求值。代码要求 `value.op == "literal"` 且字面值为真，检查成功后没有 kernel 语句。捕获常量和前端可折叠的纯 helper 可以满足这个条件。它早于后续 scoped facts 和 affine 分析。当前可接受 truthy 常量，常量消息参数也未用于诊断 | 检查 dtype、rank、固定 tile 形状、编译期枚举或开关。条件写成明晰的布尔表达式。建议补参数校验和消息传递 |
| 何时用 `assert` | 生成 `I.Assert`，普通 CPU 路径生成 `if (!(condition)) throw std::invalid_argument(message)`。参考解释器失败抛 `AssertionError`。通用运行时检查独立于 C++ `NDEBUG`。已证为真的检查可删除。常量 false 也可以留到执行时抛 | 验证每次调用的 shape/stride、实际索引范围、alias 合同或值域。消息用字面字符串。tile 条件先按需要作 `T.mask_all` / `mask_any` 归约 |
| `and/or/not`、链式比较能不能写 | AST 支持这些语法。有些条件直接折成常量。`a <= x < b` 变成两个比较的 AND。纯 scalar 走 C++ 短路运算符或发结构化短路。参考解释器目前先取操作数再做 NumPy 逻辑运算。前端会解析每个操作数，带检查或 helper 语句的表达式不能只按 Python 源码推测其求值边界。tile 使用逐 lane 运算，同一 lane 上的两个操作数都可能计算 | 纯条件可直接组合。有潜在无效读取、除法或 helper 语句时，用显式 scalar `if` 或前置成立检查表达顺序，向量用原语的 mask |
| 运行时条件能给后续优化什么 | 在成功的边上提取安全、仍存活的 signed-int/ABI shape 整数边界、部分同余与 affine 关系。true `and`、false `or` 和 `not` 极性翻转受支持。依赖写入后会失效。部分几何分析可证明整条 OR，但当前不会通用地求成功 OR 各分支的共同事实。特定 `T.view_disjoint` 的直接或 AND 形式还能用于别名规划 | AND 通常无需拆。对 OR，如果有一个真能推出且希望后续识别的共用下界，可提到外层单独声明或检查。拆分时不能把原来的两个可选分支各自改成必需 |
| 能否靠 assert 给 exp 或 cast 加选项 | 浮点 scalar 条件、`T.mask_all` 包裹的 tile 条件和 branch 都能生成检查或控制流，当前没有把这些浮点事实送到 math/convert options 的链路。`T.static_assert` 连运行时数据的条件本身也接不了 | 当前用 `assume=`、`fits_destination=True`。需要运行时验证的场合可以再加 assert，检查和选项各自承担其合同。参考解释器普遍按参考数学实现计算，不能替代 C++ debug 的活动 lane 假设验证 |

[前端表达式](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/parser.py:292) · [static_assert 入口](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/parser.py:953) · [assert 入口](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/parser.py:1379) · [C++ emit](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/cpp/control.py:338) · [事实提取](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/analysis/facts.py:365) · [affine 分解](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/analysis/affine.py:603) · [参考解释器](/home/renyz/project/vecops-neo/python/vecops/language/_debug/interpreter.py:602)

生成代码探针以 `n = T.dynamic(lower=0, upper=128)` 的 `m = A.shape[0]` 为测试值。每对 `assert` 的第二条有独立标记，检查生成 C++ 中该标记是否还在。

| 条件 | 观察 |
|---|---|
| `assert 8 <= m and m < 64 and m % 8 == 0`，后查范围和 `m % 4 == 0` | 后查被消除 |
| `assert 8 <= m < 64`，后查 `m >= 8 and m < 64` | 后查被消除 |
| `assert not (m < 8 or m >= 64)`，后查 `8 <= m < 64` | 后查被消除 |
| `assert m == 8 or m == 16`，后查 `8 <= m <= 16` | 两条都保留。即使把 `m >= 8` 重复写进 OR 两臂，后续独立检查也保留 |
| `assert m != 0 and 64 // m >= 1` | 生成 scalar `&&`。实跑 `m=0` 获得断言消息，`m=8,16,17,64` 通过 |
| `assert m == 0 or must_be_positive(m)`，右项为含断言的 `@T.func(inline=False)` | 私有 helper 在生成的 OR 表达式之前调用。实跑 `m=0` 触发 helper 的断言。改成 `if m != 0: assert must_be_positive(m)` 后 `m=0` 通过 |
| `T.static_assert((dtype == f32 or dtype == f64) and 0 < fixed_extent <= 64)` | 前端通过 |
| `T.static_assert(0 <= m <= 128)`，以及先 `assert m <= 128` 再 `T.static_assert(m <= 128)` | 均在前端拒绝 |
| `T.static_assert(True or m == 17)`，`T.static_assert(True or A.invalid_attribute)` | 前者折叠通过，后者还会解析右侧并报属性错误 |
| `assert (x <= 0) or T.isnan(x)` 对标量，或用 `T.mask_all` 包住 tile 条件 | 生成运行时检查。后接 `T.exp(x)` 没有 `opt::assume`。直接断言未归约的 tile 条件被拒 |

私有 helper 复现记录。 [OR 反例](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/or_private_helper.native.log) · [显式 if 对照](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/if_private_helper.native.log)

SME/AMX region 内的断言另外受硬件前置检查约束。当前前端只允许纯整数或布尔元数据、已证明安全的有限运算和特定内存关系测试，guard 由前置路径检查。一般浮点断言应放在普通 DSL 区域。 [硬件前端](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/frontend/hardware.py:15)

AF3 已经实际用两种写法。例如 Diffusion Attention 检查编译期打包组数，Evoformer 用 `assert T.view_disjoint(PW, L)` 保护运行时 alias。对后一类条件，现有 emitter 从已执行的直接 guard 或 `and` 提取配对证明。这提供了“运行时检查成功之后可供后端使用”的先例。 [AF3 static_assert](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_diffusion_attention.py:141) · [AF3 alias guard](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_evoformer.py:241) · [alias 提取](/home/renyz/project/vecops-neo/python/vecops/language/_compiler/backends/cpu/cpp/control.py:170)

## 5. 假设如何设计

**DSL 宜用“在程序点有效的值事实”做主通道，为性能敏感或跨边界的情况保留逐原语显式承诺。** 同一个已经证明在区间里的 `x` 可以喂给多个操作，调用者无需重复写区间。C++ opt pack 在消费点生成，由原语的能力决定是否享有特化。高风险条件仍可在调用点用已有 `assume=` 覆盖表达。

| 来源或选项 | 语义 | 后端处理 |
|---|---|---|
| 编译器证明 | 可从定义、控制流或已验证 ABI 元数据推出。例如 `-abs(x)` 落在非正或 NaN 域 | 对支持的用户自动注入 C++ fact。证明失败使用普通路径 |
| 运行时 `assert` 和控制流 | 检查成功后的真边成立。branch 的事实由边保证，可在分支内使用。对 tile 做 `mask_all` 会增加读和归约 | 保留检查与求值顺序。fact 只支配后续有效用点。无需仅为选到特化版在 release 中默认插入整 tile 检查 |
| 显式用户承诺 | 建议加入单独的值级接口，例如 `x = T.assume(x, T.fp.or_nan(T.fp.interval(...)))`，为用户掌握但编译器无法证明的性质提供入口。名称与示例是提案 | 对可检查的承诺保留 debug 验证。消费点仍可用 `T.exp(x, assume=...)`，也可承载调用特有的 lane 范围 |
| accuracy、preserve_subnormals、rounding、overflow、`other/zero` | 定义运算结果、近似误差或 inactive 返回值 | 保留在操作上。C++ 原语未接受的组合按其合法性拒绝或走已定义的 fallback |
| `fits_destination`、alignment、disjoint、no-conflict、resources | 事实包含目的 dtype、实际地址/视图、有效 lane 集合、别名对或硬件 region | 分别表示对应对象和作用域。只有能证明 C++ 合同的情形才生成相关选项 |

实现上应处理五个条件：

1. **绑定身份和失效。** 事实挂在值定义及其有效程序点。重绑定、不同版本的读、可能写到同一内存的 store、跨 helper 边界和未知副作用都需处理。循环合并与分支汇合只能保留各到达路径共有的事实。当前整数域已有 scope/version 机制可借用。
2. **精确的浮点域。** 区间端点、开闭、NaN 与 ±∞ 各有含义。根据下游需要保留 signed zero 与 subnormal 信息，推导按 dtype、舍入、溢出和执行模式。max-subtraction 证明还需要对齐归约 axis、参与 max 的 mask、NaN 与 `∞-∞`。标量 comparison 的反边有 unordered NaN，不能套整数的关系反演。
3. **活动 lane 和几何。** 在掩码 (m) 下成立的事实，只能给活动集是 (m) 子集的操作使用。广播、切片、transpose、pack、vector strip-mining 都要传递或重映射。填充 lane 需要由 `first/masked` 排除，或者构造符合该事实的填充值。任意区间不能一律填 0。
4. **限制 OR 推理的成本。** 先做小域的 join，例如 `m==8 or m==16` 的区间上/下界，以及浮点“区间或 NaN”的常见型。保留简单常见式的 path facts，无法表达的联合关系生成原 guard，避免全量 DNF 和指数爆炸。
5. **lowering 只做有依据的映射。** normalize 与合并选项应使用同一合同。对未知、过大或后端无法表示的精确信息，降成保守可用的上界/下界或通用调用。普通和显式 Vector 的 fast-path、tile 流式融合、缓存键、解释器覆盖应共同迁移。机器层的分支、寄存器压力和性能要独立于 IR 等价验证。

`static_assert` 可先补前端诊断。若将来要允许它证明已声明的动态范围或几何关系，可新增一类待证明义务，在分析后由编译器确认，失败仍是编译错误。运行时数据的检查继续用 `assert`，输入值承诺走显式 fact。这能保持三种职责清晰。

## 6. 落地顺序与验收

1. **先修 Attention 掩码事实。** 用真实库调用覆盖 positive invalid logit、全部 masked、NaN、末段不足一 word，以及用 bias/causal 产生的无效项。分别运行 blocked 与逐行策略。对 AF3 自有实现检查 pre-mask 和归一化合同。
2. **迁移 exp 旧名。** 先让投影和 wordwise 尾部识别标准 `exp/exp2 + fact`，同时迁移 VecOps 7 处和 AF3 1 处。保留 strict/fast/estimate、NaN、±0、-∞、subnormal、mask/zero/merge、显式 Vector 和 tile 流式几何。核对 x86 AVX-512 和 ARM SVE/SME 的生成路径、相同配置的数值与性能，再删除旧入口。
3. **补齐选项覆盖。** 优先统一 arithmetic/comparison/FMA 的 predicate 和 inactive 规则、rank-1 conversion 的执行掩码和 population、结构化 FP fact。自动生成或测试公共合同矩阵，每一项至少覆盖接受与拒绝的组合、tile 和 Vector、完整段及 tail。内存资源和 unordered 只在用途明确的层暴露。
4. **最后做值事实传播。** 第一版覆盖 `-abs`、简单浮点比较、直接 `mask_all`、区间或 NaN 和目的 dtype 可表示性。第二版再覆盖热路径上有价值的 max-centered、归约、跨 helper 和更一般的方程。把数据流证明与性能验证分开记账。

## 7. 复现与证据

- 本机 Intel Xeon w9-3495X，GCC 13.3，`-std=c++20 -O2 -march=skylake-avx512 -UNDEBUG`。验证包括真实生成 C++ 的独立执行，使用两个工程静态库提供 workspace 和 error 路径。当前审计未跑完整 AF3、远端 ARM 实机或性能对比。
- 前端与代码生成探针包括 scalar、37-lane tile 和显式 vector。`probe.py` 通过公开 `T.template` 和 `CPUBackend.lower` 输出 C++。同目录 `probe.log` 记录接受或拒绝结果，并保存每项生成源码。复现时使用本目录新构建的 `package` 作为 `PYTHONPATH` 的首项，配合 Python 3.12。`package-identity.log` 记录解析到的包、扩展和 SDK。
- `run-native.sh` 编译执行旧/新 exp、整数复合断言和最小 masked exp 反例。真实 Attention helper 用 `attention-native.cpp`，传任意参数选择对照，省略参数选择正的无效 logit。两套反例均保存 abort 的 raw log。

[探针](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/probe.py) · [代码生成日志](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/probe.log) · [独立 native 验证命令](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/run-native.sh) · [native 结果](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/native.log) · [Attention 对照](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/attention-control.native.log) · [Attention 正值反例](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/attention-adversarial.native.log) · [Attention 候选结果](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/attention-candidate.native.log)

- C++ 侧对照探针以 `-fsyntax-only` 检查了 exp 的右开区间加 NaN、log/rcp 拒绝该选项、掩码 add/min/fmadd、masked fits-destination conversion、unordered conversion 及 lane merge。相应 DSL 前端和生成代码由 Python 探针及源码矩阵对照。 [C++ 选项探针](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/cpp-options.cpp) · [编译记录](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/cpp-options.log)

- 从当前源码构建隔离 Python 扩展和 SDK 后，运行 7 个现有测试模块，337 项通过，1 项失败。失败项 `test_row_statistics_are_hoisted_out_of_elementwise_consumers` 在本次审计前已经存在的工作树代码上要求生成源码含 `safe_total`。同一用例当前生成代码仍含行循环与 `denominator`，且无 `axis_acc` 和 `ops::Softmax`。失败的是具体变量名断言。独立运行的 Attention 反例及候选采用同一套当前头文件和 native 静态库。 [测试日志](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/pytest-package.log) · [测试命令](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/run-focused-tests.sh) · [masked softmax 的实际生成代码](/home/renyz/project/vecops-neo/build/dsl-vec-parity-audit.DZTpNnqp/masked_softmax_stats.cpp)
