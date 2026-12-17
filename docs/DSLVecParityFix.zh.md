<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# VecOps DSL 表达能力修复与复审

2026-12-11。基线冻结了 VecOps 与 AF3 的修改前工作树，候选包从冻结副本构建，只覆盖本次涉及的文件。两个工作树还有独立开发中的改动。验证使用独立源码、SDK、构建和缓存目录。 [修复前审计](DSLVecParityAudit.zh.md) · [变更文件清单](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/changes-vecops.txt) · [AF3 变更清单](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/changes-af3.txt)

## 原语、库和 AF3

| 方面 | 实现与复审结论 |
| --- | --- |
| 旧入口 | 删除 DSL 的 `exp_neg`、`exp2_neg`、`saturating_add`、`saturating_sub`。入口、编译器注册和解释器同步移除。非正指数用 `T.exp/exp2(..., assume=T.fp.nonpositive_or_nan)`。整数饱和加减用 `overflow="saturate"`。packing 地址计算继续由库内部使用。 |
| 执行掩码 | 公共 pointwise 操作共享 `mask`、`first`、`other`、`zero` 验证和 C++ lowering。逻辑前缀在每行独立生效，和该分片的硬件尾掩码取交集。数值及谓词各用其 inactive 语义。携带选项的操作经过独立 IR 节点，避免套用无掩码的代数规则。 |
| 转换 | `T.cast` 支持带掩码的转换、lane 窄化的 inactive 最终值、完整 fixed/scalable Vector 的 unordered 布局。无序转换保持一个完整原生调用，宽中间表达式可在转换前独立分片。固定 lane 数遵循 C++ Tag 的 2 的幂约束。嵌套转换按消费者的实际物理类型重绑定谓词。参考解释器覆盖跨目标一致的 lane 布局，原生重排由各目标执行。 |
| 归约和多结果 | 自定义 reducer 的 `mask` 控制是否执行 combiner，空集合返回 identity。标量多结果调用在源程序调用点绑定，多个投影共用一次原生操作。成对三角融合改用结构化区间判断适用域，保留与逐输出调用的位级语义。 |
| Softmax | 普通及 masked Softmax 支持显式 compute dtype、gradual exp 和 online 分块策略。默认稳定算法使用共同的归约和精度合同。Online 缓存分块指数并重定标，异常行走同一个稳定实现。 |
| Attention | 新增二维 keep mask，可与 query、key、causal mask 组合。调用点可选 streaming、materialized 或 auto。逐行 streaming 将有效性传给 exp 本身，在 debug 检查前排除活动域外的值。 |
| AF3 | 迁移 Evoformer 中的直接旧 exp 调用。Diffusion、Grid Attention、Evoformer 中经 DSL library 调用的 softmax、sigmoid 和 Attention 随库更新，保留原有调度选择和数据布局。 |
| ARM | 删除使 LLVM 生成非法多字 scalable 谓词栈装载的实现，沿用工作树父版本的 SSA extract/insert 实现。对于带 `fits_destination` 的 masked 转换，SVE 先清理 inactive 输入，避免无效的浮点异常。 |

[公共说明](Python.md) · [浮点事实类型](../python/vecops/language/fp.py) · [pointwise 合同](../python/vecops/language/_compiler/operations/pointwise.py) · [转换前端](../python/vecops/language/_compiler/frontend/conversion.py) · [Attention](../python/vecops/language/_library/attention.py) · [Softmax](../python/vecops/language/_library/math.py) · [AF3 Evoformer](/home/renyz/project/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_evoformer.py)

## 断言、值事实和操作选项

- `assert` 检查每次调用的运行时标量条件。通过的分支可将范围、NaN 属性或整数事实传入后续消费点。赋值切换到新值版本，分支和循环按支配关系使用事实。同一浮点值的可表示比较阈值以及可识别的析取区间可以生成 C++ `opt::assume`。
- `T.static_assert` 在特化时检查布尔常量，支持常量字符串诊断。用于 dtype、rank、算法选择和编译期不变量。动态 shape 与输入数据的性质用运行时断言。
- 标量 `and/or/not`、链式比较和条件表达式可直接组合。前端和解释器保持实际的求值边界。条件涉及词法范围内的检查、读取和 helper 调用时也保留短路。编译器对已识别的 OR 分支提取共同事实，其余复合条件仍作为运行时检查。lane 条件通过逐 lane 运算或 mask 归约表达。
- `T.assume(x, fact)` 在给定值上附加调用者承诺。它能作用于 scalar、tile 和 Vec，可在多处消费该值。只供某一次使用的事实也可写在原语的 `assume=`。有效范围的 debug 验证由对应 vec CPO 完成。
- 精度、舍入、溢出、结果 subnormal 策略和 inactive 值属于操作语义。转换的 `fits_destination` 还依赖目的整数 dtype，继续由 cast 显式指定。任意归约后的 lane 断言当前不自动变成全 tile 的浮点值事实。

[断言前端](../python/vecops/language/_compiler/frontend/parser.py) · [标量浮点事实](../python/vecops/language/_compiler/analysis/floating_facts.py) · [事实作用域](../python/vecops/language/_compiler/passes/kernel/facts.py) · [C++ 保持的选项](../python/vecops/language/_compiler/backends/cpu/cpp/pointwise.py)

## 层级边界

DSL 负责逻辑视图、动态几何、tile 广播、轴归约、元素索引、可复用算法以及合法的 AMX/SME region。C++ vec 负责真实 Tag 上的一次运算、硬件资源、字节索引和 lane 排列。DSL 的逻辑前缀、视图切片、标量广播、gather/scatter 和 region 已覆盖日常调用的语义。低级 C++ 字节 scale、任意资源包和固定精度名称保留在原有层。C++ 未提供通用按轴扫描、耦合 tuple 归约或任意长度虚拟寄存器，这些能力由 DSL 调度和合法化实现。

## 验证记录

740aa 使用 `740aa_4A5S`，seed 1，768 bucket，5 个样本，每个样本 200 步。x86 使用一个 rank、CPU 0–55。920f-4 使用同一 socket 的八个 NUMA 域，8 rank，各 36 个计算线程与独立通信核。x86 和 ARM 的基线与候选都使用相同模型权重和各自平台的同一工具链。模型输出比较仅忽略 CIF 的执行时间字段。 [x86 启动脚本](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/run-x86.sh) · [ARM 启动脚本](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/run-arm.sh) · [比对程序](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/compare-af3.py)

920f-4 的原始冻结对照在旧 SVE 路径报 `Cannot scalarize scalable vector loads`。独立复现从生成 C++ 定位到了 LLVM 的 `load <vscale x 32 x i1>`。恢复 SSA 路径后，使用同一实现进行基线与候选验证。x86 热缓存恢复缺失 `re` 导入；修复在各对照包对称应用。 [ARM LLVM IR](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/isel-sources/isel-optimized.ll) · [缓存恢复实现](../python/vecops/_prepare_cache.py)

### AF3 740aa 端到端

| 主机与轮次 | 基线预编译 / 纯推理 | 候选预编译 / 纯推理 | 纯推理变化 |
| --- | ---: | ---: | ---: |
| 本机 x86，1 rank，最终完整运行 | 211.38 / 182.95 s | 212.66 / 180.81 s | −1.17% |
| 本机 x86，复测参考 | 32.59 / 181.83 s，基线热缓存 | 215.05 / 179.75 s，候选重编译 | −1.14% |
| 920f-4，8 rank 单 socket，冷缓存 | 290.64 / 59.42 s | 280.67 / 60.70 s | +2.15% |
| 920f-4，同一 CPU 和 NUMA 配置，热缓存 | 76.54 / 61.53 s | 76.25 / 61.61 s | +0.13% |

两台机器各自对照的 21 项输出文件均一致。对于 CIF，只归一化模型写出时间。五个样本的坐标、置信度、排名分数一致。首轮 x86 候选纯推理耗时 185.63 秒，后续两次为 179.75 和 180.81 秒。预编译受缓存复用影响，表中按实际模式列出。 [x86 基线](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/baseline/af3-x86-r6.log) · [x86 热缓存基线](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/baseline/af3-x86-r7.log) · [x86 最终候选](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/candidate-x86/af3-x86-verified.log) · [x86 输出](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/af3-x86-verified-output.log) · [ARM 基线](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/baseline/af3-arm.log) · [ARM 候选](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/candidate/af3-arm.log) · [ARM 输出](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/arm-output-verification.log) · [ARM 热缓存基线](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/baseline/af3-arm-warm.log) · [ARM 热缓存候选](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/candidate/af3-arm-warm.log) · [ARM 热缓存输出](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/arm-warm-output-verification.log)

### 受影响的原生微基准

每个用例按随机顺序交替基线与候选，共 14 对。固定单核，先核对输出散列，再计时热原生调用。ARM 微基准固定在 socket 0，AF3 固定在 socket 1。下表是候选耗时相对于基线的中位数变化。

| 用例 | 本机 x86 | 920f-4 |
| --- | ---: | ---: |
| 非正 FP32 Estimate exp，4099 项 | −0.27% | −5.33% |
| FP32 Strict Softmax，2049 项 | +4.23% | −5.31% |
| FP32 Fast sigmoid，2049 项 | −0.65% | −6.94% |
| FP32 masked Attention，4×257，宽度 64 | −3.82% | −12.86% |

x86 Softmax 的另外两轮中位数为 +0.42% 和 +1.84%，同一基线包的 A/A 对照为 −0.76%，四分位区间 [−2.26%, +3.56%]。Softmax 生成 C++ 只差环境注释。反汇编核对的 1,737 条指令在归一化 RIP 相对位移后完全一致。后续同址复查用原调用入口测得两组 A/B 分别为 −0.03% 和 −0.04%（线程 CPU 时间）。独立进程可以复现约 4% 的差异，交叉交换后差异随进程保留。上述历史数字来自原计时方法。 [x86 Softmax 分层、同址和进程交换复查](DSLSoftmaxX86Attribution.zh.md) [x86 四项原始数据](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/paired-x86-final/paired.csv) · [ARM 指数和 Softmax](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/benchmarks/exp-softmax.csv) · [ARM sigmoid 和 Attention](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/benchmarks/sigmoid-attention.csv) · [x86 Softmax 复测](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/paired-x86-softmax-repeat/paired.csv) · [x86 A/A](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/paired-x86-softmax-aa/paired.csv) · [汇编核对](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/softmax-asm-verification.log)

### 定向回归与代码复审

- 本机 x86 转换 20 项，断言定向回归 15 项，Attention、Softmax 和标量多结果联合回归 24 项，SME 生成代码 46 项通过。行归约和复用检查 23 项生成代码及 6 项原生用例通过。断言扩展回归另有 212 项通过。同一用例可能由不同组重复覆盖。 [转换](/home/renyz/project/vecops-neo/build/dsl-conversion-audit/verified.log) · [断言](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/assertion-facts-x86.log) · [联合回归](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/validation-x86.log) · [SME 生成代码](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/sme-x86-r2.log) · [行复用](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/normalization-producers-x86-r3.log) · [原生行复用](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/normalization-producers-native.log)
- 920f-4 的普通转换、真实多字重排、往返、强制 spill、组合掩码和宽中间值均通过。另有 8 项原生 SME 写回测试通过。SVE 带范围条件的 masked 浮点转整数，inactive NaN 的 `FE_INVALID` 从 1 降为 0，活动结果保持为 3。 [原生转换](/home/renyz/project/vecops-neo/build/dsl-conversion-audit/920f-4/) · [SME 写回](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/tests/validation-sme.log) · [浮点异常探针](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/conversion-effects.log)
- 复审发现了遗留的三角融合 tuple 检查、映射行展开后仍断言只有一个归约的测试、SME 测试用字符串比较 dtype，以及旧 frozen-scalar 假设。新的测试检查真实 IR 类型、每个展开行的复用边界和活动 lane，而不是旧实现形状。AF3 实跑还发现 scheduled mask 引用和 SME owner 引用共用同一个 IR 名称，已让它们各自使用自己的类型合同。
- 批量编译的调试接口直接从 Ninja 读取当前生成的编译命令，FP 策略测试检查真实编译参数和原生结果。Backend IR 文本省略只供编译内部核验的对象地址，重复 lowering 的四个阶段文本一致。 [x86 调试回归](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/debug-final-x86.log) · [ARM 调试回归](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/920f-4/tests/validation-debug.log) · [移位参考执行](/home/renyz/project/vecops-neo/build/dsl-parity-fix.I5UFqZnu/shift-reference-x86.log)
