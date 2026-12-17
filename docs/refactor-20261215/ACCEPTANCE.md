<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# VecOps 和 AF3 重构验收记录

[审计与已知反例](../audit-20261215/REPORT.md) · [分批方案](../audit-20261215/PLAN.md) · [验收方法](../audit-20261215/VALIDATION.md) · [关键测量与指纹压缩包](../../build/refactor-1215/evidence/acceptance.zip)

## 阅读结论

本轮解决了可复现的 JIT 错命中、部分算子与打包契约错误、工作区大幅高估、跨向量宽度误用和一批测试污染问题。两仓的改动留在开发工作区。需要一并更新 VecOps、原生扩展和 AF3，不能将新 Python 层搭配旧扩展。未改已发布的 dist。B0–B7 仍有未完成项，见[逐批边界](#从审计到已落地的边界)。以下先给出同版可归因的比较，后文按时间保留退回的版本与失败证据。

**当前代码是 RC5c，六点全程对照使用 RC5b。** 两版只差一个 [SP 共享 K/V 规划条件](#rc5c-共享-kv-修正)。该条件不进入这六点的单 rank 或 migrate 路径。RC5c 已单独验证当前开发树、真实权重准备及目标机 SP 小形状。Q67 完整入口比 RC5b 快 10.51%，比起点 B0 慢 7.40%，[仍未达标](#rc5c-正式小形状结果)。

**RC5b 的六点结果**。单位为秒，正数表示更慢。x86 为相同配置预热后的新进程。ARM 每个 rank 组合从空根开始，按 740aa、8j7f 顺序运行。与同平台的 B0 配对。预编译与推理之和不含特征、输出提取等阶段。

| 输入与部署 | 预编译 B0 → RC5b | 纯推理 B0 → RC5b | 纯推理变化 | 两阶段合计变化 |
|---|---:|---:|---:|---:|
| 740aa 本机 1r | 30.35 → 11.30 | 174.26 → 172.32 | −1.11% | −20.99 s |
| 740aa ARM 4r | 429.59 → 425.14 | 84.42 → 84.20 | −0.26% | −4.67 s |
| 740aa ARM 8r | 374.01 → 370.85 | 59.90 → 58.46 | −2.40% | −4.60 s |
| 8j7f 本机 1r | 34.88 → 11.96 | 408.27 → 406.81 | −0.36% | −24.38 s |
| 8j7f ARM 4r | 354.76 → 386.38 | 214.72 → 218.31 | +1.67% | +35.21 s |
| 8j7f ARM 8r | 334.63 → 345.21 | 141.63 → 136.20 | −3.83% | +5.15 s |

* [独立复算](../../build/refactor-1215/evidence/six-points.py)与[六点数据](../../build/refactor-1215/evidence/rc5b/six-points.json)均按输入和 rank 拆开。[本机](../../build/refactor-1215/model-candidate-rc5b-x86/paired-fingerprints.json)与[目标机](../../build/refactor-1215/model-arm-validation/paired-rc5b-2579556)共 96 个输出指纹与各自 B0 全等。只忽略了 CIF 中的写盘时间。不同平台之间没有强求逐位相等。
* 740aa 主 Linear 的 36 份工作区从 10.125 GiB 降至 288 MiB。ARM 4r / 8r 的[原生图容量](../../build/refactor-1215/evidence/rc5b/capacity.json)从 66.446 / 85.047 GiB 降至 6.317 / 8.732 GiB。8j7f 从 18.898 / 25.415 GiB 降至 16.709 / 22.681 GiB。这里不包含框架预留、进程其他内存和共享页重复计数，不代表 RSS。
* 8j7f 4r 采用分阶段准入，同机补跑恢复整轮预留后纯推理为 214.73 秒。重跑仍单列。8j7f 两个 ARM 点的预编译增加，尚未解决。只有一次匹配的正式运行，不能把 3% 复测线解释为统计上的不回退。
* [测试和构建索引](../../build/refactor-1215/VECOPS-VALIDATION.md) · [AF3 验证索引](../../build/refactor-1215/model-verification.md) · [文件级变化](../../build/refactor-1215/evidence/delivery/changes.tsv) · [RC5b 版本边界](#rc5b-冻结与交付范围)。测试按风险选取，完整收集与实际运行分开记录。

## 比较对象

本轮起点为 2026-12-15 15:41 两仓带未提交改动的工作区。冻结文件按 Git 索引和非忽略的未跟踪文件枚举，排除已经不存在的路径。VecOps 328bce4 共 1,739 个文件，AF3 021fe775 共 727 个。使用本地 [VecOps 指纹](../../build/refactor-1215/vecops-neo.sha256) 和 [AF3 指纹](../../build/refactor-1215/af3-torchneo.sha256) 核验。对比早先审计，Executable、内存运行时、Python 绑定、通信配置和 Triangle 路径均有变化。因此旧报告的六点只能作为历史记录。两版都应核对导入目录、原生 SDK、模型及输入、线程分配、策略和缓存来源。

## 测试审查

首轮以 AST 统计了所有 Python 测试目录中的函数定义与调用，未展开参数化组合。该统计只用于定位复用障碍。运行覆盖按独立的输入等价类、错误条件、可观察结果和实际执行目标判断。

| 采样项 | VecOps python/tests | AF3 tests |
|---|---:|---:|
| Python 文件 | 323 | 113 |
| test_ 函数定义 | 2,465 | 722 |
| compiler fixture 定义 | 36 | 0 |
| torch.set_num_threads 调用 | 50 | 69 |
| torch.set_float32_matmul_precision 调用 | 10 | 10 |
| 通过文件路径导入的调用 | 22 | 3 |

* 用例首先证明输入与输出、别名、异常、全局状态恢复或资源生命周期。将覆盖同一契约的形状、精度、视图和尾块组合成能独立选择的参数。跨后端比较使用同一套参考计算，容差由精度契约决定。
* 需要特定能力的测试按真实能力分组。专测编译器的指令、IR、访存范围和路径选择时保留相应证据。不能把特定符号名或固定循环数当成功能正确的证据。删除旧断言前先核对已有的正控、反例、独立参考和漏写检查。
* 可复用的是工具链选择、临时目录、公共输入构造、参考实现、资源清理。不要把跨用例可变状态留在共享 fixture 中。冷启动、损坏回执、跨进程和低层能力测试保留独立的作用域。
* 清理一项测试后核对原覆盖入口、替代位置和收集结果。对依赖顺序的用例分开及组合运行，精度、线程数和环境变量在正常退出、失败退出时均须恢复。

## 性能判断

六个模型点以同平台同配置的纯推理时间配对，预编译和输出提取另报。各点单次只能报告观察值。需要控制机器噪声、核对全部五个样本，发现明显退化或差异时先定位原因。模型 3%、微基准 5% 是审计阶段提出的复测警戒值。未完成配对和复测的项目不签发性能不回退结论。

## 追加的 LX2 工作区与扩散要求

已核对[调查报告](../../../af3-torchneo/docs/20261215_lx2_workspace/REPORT.md)的本地留档 `af3-torchneo/build/re15/n4/source`。其 affine.py、scoped_geometry.py、constraints.py、两层 workspace.py 和库内 attention.py 与本次 B0 逐字节相同。报告中的原型性能不作为本轮结果。下面各项合并进 B2、B3 的退出条件，优先于扩大调度搜索。

| 变更位置 | 验收的行为 | 明确拒绝的替代方案 |
|---|---|---|
| 顺序与切片宽度证明 | 单臂可证明 max 下界、min 上界。反方向要覆盖所有分支。系数为负时翻转方向。先消共享起点，未知时保守。搜索不得把弱不等当严格不等 | 只接受某一侧的常量，删除有符号溢出 guard，用实际最大值截断 |
| 容量计算与传递 | 同一作用域下合取安全上界。仅在条件成立时合法的项不可提前求值。多个申请复用一槽取安全峰值。每个工作单元副本只计一次。真实越界仍拒绝 | 在分配器强设上限，平均分行，降低应用预算，常驻回放打点 |
| 真实 Linear | 以 36 worker、128 列、FP32、M=589824 为例，89 MiB 的最大块为 16192 行，90 和 128 MiB 为 16384 行。后者 16384 × 128 × 4 × 36 = 288 MiB。另查 589825 尾行和 6553600 大桶 | 将 288 MiB 当作整个图的容量，或把小形状结果直接外推 |
| 注意力 | DP 生产时直写。SP 交换后在本次调用内共享面板。单块、空分片、非连续、尾块、掩码与不同布局须有独立参考。重复调用改变 KV 应立即改变结果，通信语义与并行参数不变 | 按模型名或特定头数分支、跨步常驻、复用上次就绪位、增加通信层格式配置 |

原始 sweep15.py 用 C++ 局部变量名匹配循环，适合作档案复核。常规测试应独立计算需求，读取容量或实际输出。测量分别记录逻辑需求、按并发复制后的物理预留、图总量及实际落池。仅完成 lower 不能证明已在目标机器执行。

## 首轮验收取证

* [JIT 冻结版](../../build/refactor-1215/jit/native-base.log)对 +0、−0、反序关键字连续输出 1、1、1，手动清空后两项均为 2。[初版修复](../../build/refactor-1215/jit/native-candidate.log)不清缓存即输出 1、2、2。验收追加非局部标量重绑定与跨线程循环等待。
* [AF3 冻结版](../../build/refactor-1215/model-base.log)在新增的 31 项中失败 22 项，[候选](../../build/refactor-1215/model-candidate.log)全部通过。[扩大回归](../../build/refactor-1215/model-final.log)选中 39 项，包括反序字典、真实 OuterProductMean、Atom 解码器 fullgraph 和混合精度原生重放。精度上下文保证同步作用域恢复，Torch 的全局设置仍不能隔离并发写入。
* [旧版 ARM 向量配置单测](../../build/refactor-1215/jit/arm-vector-base.log)在本机已失败 6 项。核验时对比真实工具链输入和产物，不把本机模拟向量状态当成 ARM 实测。
* x86 初次 B0 在 740aa 的前向期间，另一个构建 `af3-torchneo/build/rmsd8j15` 的编译进程同时绑定计算核。该次单独标注，不能用其慢速计时放宽候选判据。
* 920f-lx 对照使用独占节点 cn11308 的 4r 作业 2575758 和 cn11307 的 8r 作业 2575760，根目录 `/eapp_test_02/youxin-vecops-refactor-b0.FWeMndXZ`。B0 由 [pin.sh](../../build/refactor-1215/model-arm/pin.sh) 在 pinned-build 显式使用 clang 和 clang++ 构建，安装至 pinned-sdk。启动脚本为 [4r](../../build/refactor-1215/model-arm/lx-model-4.sh) 和 [8r](../../build/refactor-1215/model-arm/lx-model-8.sh)。本地参见 [构建](../../build/refactor-1215/b0-x86/build.sh) 和 [1r](../../build/refactor-1215/b0-x86/run.sh)。

## 工作区与真实边界复核

第一轮用冻结的 Linear 工厂，固定 SME 和 64 字节向量长度，在本机做两版 lower。把 [B0](../../build/refactor-1215/workspace/base/sweep.jsonl) 和 [第一版候选](../../build/refactor-1215/workspace/candidate/sweep.jsonl) 的记录按 M、线程、MiB 预算配对。M 取 1、127、128 的单任务特化没有通用任务循环，主脚本记录的三条解析错误分别由 [旧单块](../../build/refactor-1215/workspace/base/tiny.jsonl) 与 [新单块](../../build/refactor-1215/workspace/candidate/tiny.jsonl) 统一口径补齐，未计为失败或重复计数。46 个键一一对应，每组的任务数、行块上限、枚举的活跃行数均相同。旧版 19 组偏大，新版 1 组偏大，两版均无低估。

| M | 线程 | MiB | 最大活跃行 | B0 容量行 | 首版容量行 |
|---:|---:|---:|---:|---:|---:|
| 2560 | 36 | 128 | 128 | 2560 | 128 |
| 589824 | 36 | 89 | 16192 | 16192 | 16192 |
| 589824 | 36 | 90 | 16384 | 589824 | 16384 |
| 589824 | 36 | 128 | 16384 | 589824 | 16384 |
| 589825 | 36 | 128 | 16385 | 16400 | 16400 |
| 6553600 | 36 | 128 | 23296 | 23296 | 23296 |

大桶仍取 23296 行。尾面板多留 15 行的记录不作硬裁剪。动态 pack 与带步长切片用 [原生扩展回归](../../build/refactor-1215/workspace/adversarial-final.log) 另查，含空域、哨兵、实际工作区与副本数。正式结论还要核对合并后的候选实现和目标机。

T1044 额外增加 [8r SP2 启动](../../build/refactor-1215/model-arm/lx-model-t1044-sp2.sh)，基线 cn11305 作业 2576030，使用与上述两点同一 B0 SDK。四组各两 rank，关闭区域外 DDR，5 个样本、200 步、10 次 recycle。按样本 DP、migrate、SP2 要分别计时，原定两点的 8r 使用 migrate。

## 候选批次与可追溯性

* RC1 的原生 grid 尾部用例从 B0 通过变为失败。局部对照只改变相关端点的分配律展开时机。此前消掉相同起点的机会被提前展开破坏，生成了额外预检和 fallback。修正后 [原用例](../../build/refactor-1215/workspace/tail-fixed.log)通过，[生成记录](../../build/refactor-1215/workspace/tail-proof-fixed.log)无 fallback。冻结 SDK 扩展回归为 [166 通过、1 失败、4 跳过](../../build/refactor-1215/workspace/regression-final.log)，该失败单独修复和复测。920f-lx cn11202 的修正后独占作业 2576396 在 [7 项定向用例](../../build/refactor-1215/workspace/lx-fixed.logs)上全部通过，实际 SVE 和 SME 向量长度均 64 B，脚本在 [validate-lx.sh](../../build/refactor-1215/workspace/lx-fixed-payload/validate-lx.sh)，位置为 `/eapp_test_02/youxin-vecops-workspace-1215.rKIVDHpJ/fixed`。
* RC1 的小模型暴露融合窄 MLP 对已删精度属性的引用。修正后 [真实 checkpoint 准备探针](../../build/refactor-1215/model-b2-prepare-model.log)覆盖 3,617 个模块和 2,148 次 pack 调用。探针拦截了内核执行。此前因开发 SDK 在运行中被改写而被编译代次检查拒绝的执行未作为有效结果。保留 [原生回归旧记录](../../build/refactor-1215/model-b2-native.log)。
* RC2 在 RC1 上只改了 `affine.py` 和 AF3 `modules.py`。[生产文件差异](../../build/refactor-1215/model-candidate-rc2/runtime-drift.tsv)共 37 个文件。[哈希](../../build/refactor-1215/model-candidate-rc2/runtime.sha256)可在冻结目录执行 `sha256sum -c runtime.sha256` 复核。两版使用相同的本地和 ARM 原生二进制。远端 RC2 位于 `/eapp_test_02/youxin-vecops-refactor-candidate.4NDVIaMR`。脚本见 [4r](../../build/refactor-1215/model-arm-rc2/lx-model-4.sh)、[8r](../../build/refactor-1215/model-arm-rc2/lx-model-8.sh)、[SP2](../../build/refactor-1215/model-arm-rc2/lx-model-t1044-sp2.sh)、[x86](../../build/refactor-1215/x86-protocol/run-model.sh)。B3 的 DSL 变更晚于 RC2，必须另计。
* T1044 B0 外层作业报错。AF3 的模型回执为 completed、exit 0、scorable。旧采集脚本只识别 740aa、8j7f，将新样本误判成 seed 30066 和 1,176 tokens。独立作业 2576529 以 [seed 42 和 2,180 tokens](../../build/refactor-1215/model-arm-validation/results-b0/b0-t1044-fields.jsonl)校验全部 5 个输出，[16 项指纹](../../build/refactor-1215/model-arm-validation/results-b0/b0-t1044-vs-prior-sp2.json)与先前 SP2 作业一致。保留原批处理失败回执。

## 测试治理复核

以相同 AST 规则统计静态 import 和 from import 对其他 test_ 文件的引用，含函数内导入。VecOps 由 63 处降到 0，AF3 由 11 处降到 0。原有测试间借用的模型、轨迹参考、图 runtime、转置、面板布局和 ISA 能力检查各自归入领域辅助文件。不会把文件拆分带来的数量增加算成覆盖提升。VecOps 中名为 compiler 的定义从 36 降到 5，保留按用例单独隔离、Scalar 与特定 ARM 能力配置。按路径加载模块从 22 处降到 3 处。AF3 线程数和默认随机数的变更放在显式作用域，独立子进程自行初始化。新增的精度测试刻意改变环境再检查恢复，因此 setter 调用次数不能直接视为泄漏次数。

已删除 dsl_norm_chunk_ab、dsl_norm_schedule_ab、dsl_softmax_inverse_ab 三个历史快照 runner 与仅服务旧实验的测试。保留通用归一化 benchmark。DSL 与 C++ 分别用独立参考核对，调用前填充 NaN 以识别漏写。删除只断言转置目录固定条数的检查。高维 Softmax 从检查历史报错改为指定轴计算。AF3 额外覆盖 [90 个模型相关用例](../../build/refactor-1215/model-body.log)，重组后子集 [220 项收集](../../build/refactor-1215/model-tests-collection.log) 和 [58 项执行](../../build/refactor-1215/model-tests-light.log)。不同批次存在重叠，不能累加当作完整覆盖率。

## 920f-lx 实际图容量

按 [内存程序及授权池](../../build/refactor-1215/evidence/memory.json)的 capacity_groups 逐 rank 累加，单位 GiB，四舍五入。每个 rank 取一个已准备的图内存程序。退出时打印的 memory roots 反映另一个时点的存量，不用来估计图峰值。各组采用 Flat，borrow_ddr_numa 为空。逐 rank 核验计入的容量池均属于对应的 eligible_pools。授权域可能包括同一限定区域中的其他 NUMA，不推出所有流量都来自本 NUMA。

| 输入和配置 | B0 DDR | B0 HBM | B0 总量 | RC2 DDR | RC2 HBM | RC2 总量 |
|---|---:|---:|---:|---:|---:|---:|
| 740aa 4r | 51.703 | 14.743 | 66.446 | 0 | 6.317 | 6.317 |
| 740aa 8r | 58.901 | 26.146 | 85.047 | 0 | 8.732 | 8.732 |
| 8j7f 4r | 4.285 | 14.614 | 18.898 | 2.054 | 14.656 | 16.710 |
| 8j7f 8r | 5.357 | 20.058 | 25.415 | 2.779 | 19.902 | 22.681 |
| T1044 SP2 8r | 42.183 | 24.384 | 66.567 | 40.043 | 24.382 | 64.425 |

上述为实际准备出的图容量，不含所有外部权重、框架保留和进程其他开销，不能直接当作 RSS、物理驻留或控制器流量。740aa 的主要收益是消除不必要的预留。与调查报告的图总量不要求相同，本轮 8r 实际走 migrate，执行 diffusion.sample_step 的 rank 为 0、1、3、4、6。T1044 用四组 SP2，所有 rank 都执行 diffusion.sample_step_streamed。没有将两个策略混作 DP 基准。

## RC2 配对记录

单位为秒，变化只计算纯推理。x86 为各自预热之后的独立进程，本机 56 核、1 rank。ARM 为 920f-lx 独占新目录，每 rank 36 计算核、1 独立通信核，顺序绑定 NUMA。均为 5 个样本、200 步和 10 次 recycle。冷编译与热缓存不可横向相减。ARM 两个常规输入的 RC2 有额外的共享页审计，准备时间的变化不能完全归于代码。SP2 两版均有审计。

| 输入 | 平台 | B0 预编译 | RC2 预编译 | B0 推理 | RC2 推理 | 推理变化 |
|---|---|---:|---:|---:|---:|---:|
| 740aa | x86 1r 热 | 30.35 | 11.32 | 174.26 | 171.90 | −1.35% |
| 8j7f | x86 1r 热 | 34.88 | 11.70 | 408.27 | 383.06 | −6.17% |
| 740aa | ARM 4r | 429.59 | 420.61 | 84.42 | 83.78 | −0.76% |
| 740aa | ARM 8r | 374.01 | 365.62 | 59.90 | 59.07 | −1.39% |
| 8j7f | ARM 4r | 354.76 | 383.59 | 214.72 | 212.14 | −1.20% |
| 8j7f | ARM 8r | 334.63 | 332.07 | 141.63 | 135.85 | −4.08% |
| T1044 | ARM 8r SP2 | 400.96 | 383.28 | 562.35 | 537.41 | −4.44% |

* x86 使用 [B0 热运行](../../build/refactor-1215/b0-x86/warm/driver.log) 和 [RC2 热运行](../../build/refactor-1215/model-candidate-rc2-x86/warm/driver.log)。核对[旧输出](../../build/refactor-1215/b0-x86/warm/outputs.jsonl)和[新输出](../../build/refactor-1215/model-candidate-rc2-x86/warm/outputs.jsonl)的全部 10 个样本，分数、坐标和 20 份 JSON 哈希相同。RC2 预热本身的纯推理为 173.29 和 404.36 秒。
* ARM RC2 在 cn11308、cn11307 和 cn11305 上分别运行 2576424、2576422 和 2576423，与 B0 逐项同节点。两版 SP2 的外层采集都误报失败。[2577013 的独立校验](../../build/refactor-1215/model-arm-validation/paired-2577013)确认五组各 16 项全相等，含排名、每个样本的 atom_site、置信度概要和明细。25 个原始 CIF 的模型组名称带生成时间，故全文件哈希不等。[旧时间](../../build/refactor-1215/evidence/b0/timing.json)、[新时间](../../build/refactor-1215/evidence/rc2/timing.json)、[差值](../../build/refactor-1215/evidence/rc2/delta.json)可用 [metrics.py](../../build/refactor-1215/evidence/metrics.py) 对两版日志及修正后的 T1044 回执复算。
* 8j7f 4r 预编译增加 28.83 秒，约 8.13%，抵消推理收益。T1044 SP2 的 Evoformer 403.19 → 406.27，扩散 117.055 → 90.412，后者减少 22.76%。

## RC3 新增项

在 [RC2 → RC3 明细](../../build/refactor-1215/model-candidate-rc3/rc2-to-rc3.tsv) 中分开看文档、许可证与执行路径。[RC3 相对 B0](../../build/refactor-1215/model-candidate-rc3/runtime.sha256) 包括 VecOps 的 34 个生产文件和 AF3 的 20 个。冻结时分别扫描两仓生产目录，逐文件与 B0 比较，清单覆盖当时的全部 Python 生产差异。使用 [920f-lx 快照](../../build/refactor-1215/model-arm-rc3-root) 独立运行。

* DSL 使用 fmadd、fmsub、fnmadd、fnmsub。负号分别作用于乘积和加数，解释器和原生代码保证融合舍入。C++ 接口未更名。[x86 回归](../../build/refactor-1215/fma/x86-tests.log)覆盖精度、符号、标量、向量、解释器和非法输入，含额外的无硬件 FMA 目标。对 [4 份原生算子](../../build/refactor-1215/fma/x86-probes.log) 逐元素核对。内联转发体规范化后的[生成代码对照](../../build/refactor-1215/fma/x86-lowering-equivalence.log)一致。这只说明选中样例的生成结果。
* 旧 [K/V 对照](../../build/refactor-1215/model-arm-validation/kv-ab-2576329) 在 cn11319 独占运行。Q1280、K2560、H16、D48 的整次调用从 12.158–12.197 ms 降到 9.947–9.962 ms。Q31、Q67 反而各慢约 0.55 ms。2576865 的分层定位显示 Q31 原生执行约 80.16 → 79.26 µs，外层约 588 → 1156 µs。静态目标查询全部命中，读一次线程向量状态约 300 µs。新实现只缓存 libc 的 prctl 函数，不能缓存调用线程返回的 VL 和 SVL。

## 审计项 17、18 和闭包复查

* 早先的 iteration 对照把两个开关合在一起，且其中一组永远不允许跨进程恢复。现在基准分为默认、只关闭循环融合、只限制融合规约数和 C++ 对照。前两种内建选项有准确类型与值域校验，显式默认值与省略参数规范到同一键，其他值参与带版本的源码身份。注册表必须仍是原来的内建实例。自定义流水线、调试或未登记选项不按可恢复请求处理。对 [size=257 冷建](../../build/refactor-1215/cache-recovery/build-result.json) 及[新进程只读恢复](../../build/refactor-1215/cache-recovery/cache-result.json)，三类计算均通过校验。前后 [66 个文件](../../build/refactor-1215/cache-recovery/cache-before.sha256)的[哈希核对](../../build/refactor-1215/cache-recovery/cache-post-verify.log)全部成功。结果中 timed=false，仅作正确性验收。每种实现先以 NaN 重置缓冲，单独查 inout 的 B、C、R 和不应被写入的区域。
* 用 [RC3 的三个新反例](../../build/refactor-1215/cache-recovery/closure-before.log) 复查过程内 JIT 键。捕获列表和字典的值改变，或内嵌代码读取的全局标量重绑定，旧结果仍为 3。单纯按对象种类编码无法描述闭包。对可变的隐式特化来源应在第一次调用时报告，对允许的标量重绑定要重新计算。回调内部未声明的副作用不属于可自动追踪的输入。
* 旧的 [jit 选项单测](../../build/refactor-1215/base/vecops-neo/python/tests/test_language_jit_options.py) 只在替身上看参数转发。迁入 [test_language_jit.py](../../python/tests/test_language_jit.py) 后改用真实 pass、编译及输出校验。原始 [B0 收集](../../build/refactor-1215/jit/collection-base.log) 6,588 项。B3 当时[收集](../../build/refactor-1215/jit/collection-final.log) 6,607 项，[复查](../../build/refactor-1215/jit/governance-final.log) 33 项。ARM 作业 2576868 有 28 个旧测试入口失败，主要为直接调用已调整的 lower 接口及过期的 dtype 表示，保留[失败记录](../../build/refactor-1215/workspace/lx-test-cleanup-b3.logs)。不把本地复测当作目标机通过。
* 8j7f 4r 冷预编译可进一步拆解。仅统计每 rank 首个 Precompiling model 区间的 build N module(s) done 记录。没有把并行 rank 的时间相加当作墙时。

| 8j7f 4r | rank 0 | rank 1 | rank 2 | rank 3 | 请求数 | 模块合计 | 最长构建累计 | rank 0 图准备 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 20 | 27 | 24 | 17 | 228 | 88 | 179.94 s | 20.47 s |
| RC2 | 29 | 22 | 24 | 13 | 228 | 88 | 208.41 s | 20.97 s |

最长构建累计的差值和整个预编译差值接近。各 rank 构建批次、分工和等待存在差异，仅靠该对照尚不能证明因果关系。

## RC4 的退出条件和交接

[冻结清单](../../build/refactor-1215/model-candidate-rc4/runtime.sha256) 的 SHA-256 为 `cb50a1edf731f3aa850e3a7cd2898d55bc48ca7147d2b1774f00414432399619`。相对起点涉及 VecOps 35 个生产文件、AF3 20 个；[相比 RC3](../../build/refactor-1215/model-candidate-rc4/rc3-to-rc4.tsv) 四个 VecOps、两个 AF3 运行时文件发生变化，文档和测试另外列出。独立检查两仓运行时目录，无清单外的生产差异。原生二进制未因后续测试和构建脚本整理而替换。

* [42 项契约](../../build/refactor-1215/cache-recovery/pure-tests-final.log) 涵盖对显式 token 的使用、带符号浮点、嵌套全局读取、可变闭包、同源函数重新绑定和 pass 选项。[工厂普查](../../build/refactor-1215/cache-recovery/factory-census-final.log)实查 50 个顶层工厂并核对 6 个嵌套工厂。直接捕获的 Python 函数身份只参与进程内匹配。不会递归追踪同一 helper 内部的任意副作用。需要此类依赖时应显式传递不可变特化值。
* [原生 24 项](../../build/refactor-1215/model-rc2-x86-tests.log) 以 RC2 运行，含相同 padding 桶中不同 K、强制不合规目标、MLP 准备、分块与掩码。再查出融合 MLP 堆叠了子层的旧权重。[旧路径 3 项全败](../../build/refactor-1215/model-mlp-fix-rc2.log)，[新路径 7 项通过](../../build/refactor-1215/model-mlp-fix-graph.log)。普通 Tensor 校验版本，推理 Tensor 的打包值是准备时的独立快照。替换、重新加载、迁设备、重新准备需更新映射。准备后的模型被改写时，旧的已捕获实例仍代表原快照，需要重新准备并绑定图。Dynamo 不能追踪 is_inference_mode_enabled，普通 Torch 整图走逐层计算，原生推理图重放保留融合。
* 920f-lx 2577059 在 cn11205 的 [22 项 FMA 测试](../../build/refactor-1215/fma/lx-retry.logs) 通过。此前 [2576927](../../build/refactor-1215/fma/lx.logs) 的原生输出比较与测试调用分开判断。解释器对无效浮点运算有告警，结果对照包含 NaN。另有 [2576871](../../build/refactor-1215/workspace/lx-remainder.logs) 将工作区超时批次余下 19 项全部跑完。
* 共享 K/V 计划按查询块复用、完整填充后两块存储的合计字节和 worker 数决定是否合并写者。DP 在投影时按面板直写，SP 在交换后按头打包。本次调用结束后不保存任何 ready 状态。应用调用处没有传独立 workspace_bytes 额度，实际总量仍由图内存计划准入。显式额度的边界测试不表示生产会在准入失败后自动换用更小的计划。

## 共享页校准与 K/V 消融

在 cn11307、RC2 根目录的 [2577102](../../build/refactor-1215/model-arm-validation/lx-calibrate-740.sh) 上，用同一上下文分别跑 copy 和 source 的 3 步短轮，随后用[新表](../../build/refactor-1215/model-arm-validation/cal-740-2577102/calibrated.json)跑自动选择的 200 步完整轮。先前 2576932 的启动脚本失败，未用于比较。新表没有写到共享配置或用于其他镜像。[两条短轮](../../build/refactor-1215/model-arm-validation/cal-740-2577102/outputs.json)及[完整轮与 RC2](../../build/refactor-1215/model-arm-validation/cal-740-2577102/pick-outputs.json)各自 16 项指纹全部一致。完整轮预编译 132.28 秒、纯推理 58.11 秒。该预编译复用了同一作业之前的缓存。

[映射记录](../../build/refactor-1215/model-arm-validation/cal-740-2577102/pick-shared.json)包含 8 个 rank，每个 rank 有 27 个位置，其中 21 个具备候选资格。实测表中的 6 种条件均匹配。按[生产选择器](../../python/vecops/distributed/_shared_lowering.py)计算 1 − max(source)/min(copy)，要求严格超过 5%。4af392、7a5c80、b4f091、e0a85b 分别为 15.81%、12.14%、11.33%、17.86%，各 rank 分别选中 1、2、2、1 个位置，共 6 处，每处都观察到共享映射。3a5588 和 4f0b53 未通过。这里的百分比属于校准分段的最保守比较。不能据此推算模型加速，也不能将 48 个 rank 侧的观察计成 48 份独立物理页。

另用 cn11319 的 [2576865](../../build/refactor-1215/model-arm-validation/kv-decomposed-2576865) 拆分单算子耗时。Q640、K2560、H16、D48 符合 SP4 的局部查询几何。原生计算从 5.941 降至 4.954 ms，含当时额外查询开销的调用从 6.699 降至 6.279 ms。完整输出哈希相同。这个测量没有跨 rank 传输。

## 从审计到已落地的边界

本轮按 [PLAN](../audit-20261215/PLAN.md) 先修会改结果或妨碍验收的路径，再把 LX2 报告涉及的约束、工作区和注意力合并到相邻批次。下面以实际调用链为界。某个入口的反例转绿不等于同批所有目标都已实现。

| 批次 | 本轮已改并有证据 | 仍需独立验收 |
|---|---|---|
| B0 | 双仓工作区及 SDK 固定，基线重测，保留旧版错命中、断图、分片、容量反例 | 缺少每个点的多次独立 A/A 分布。跨缓存、跨策略只看相同口径 |
| B1 | JIT 形参与 kwargs、位型、dtype 及捕获身份，旧代并发回填与递归等待。AF3 同步精度作用域、轴规范化、长度与分片边界 | 彻底去除进程级 Torch 精度状态、并发写入与全模型逐算子精度声明 |
| B2 | Linear 从 VecOps 的 PackedBFormat、PackedBLayout 经注册、打包、Fake、调用到 AF3 模块，修正同桶误配，覆盖空维和 K=1 后处理。处理 MLP 下游的快照失效 | 其余专用算子仍有独立的扁平包与检查，尚未迁成同一声明生成全部 schema、别名和写效果 |
| B3 | 有向顺序证明、切片与 scratch 容量、动态 pack、共享面板、四种融合舍入。两仓已无 T.fma 调用 | 其余 dtype/别名、掩码、规约轴、严格数学、随机流和读写效果的完整迁移。图准入与工作区逐槽证明来源尚未形成覆盖全栈的新 ABI |
| B4 | 两项可恢复 pass 选项、注册表变化、明确拒绝不可恢复项。AF3 准备缓存识别布局，并区分可跨进程复用的几何和本次准备状态 | 全量工件发布、注册表所有权、跨仓私有导入、会话切换和外部扩展还未统一 |
| B5–B6 | 复核了授权池、复制次数、真实共享映射和 K/V 并行执行。没有扩大 NUMA 授权或改变通信协议 | 单图与多图准备链、通信生命周期与失败注入、全局调度及 Triangle/Grid 的系统消融。DMD 和 1AON 准入、实际驻留及完整轮没有在本轮验证 |
| B7 | 清理已无使用的工具函数、临时 test_dl.py、三组实验脚本和测试、旧分片宏。两仓测试辅助解耦，源码归属和清单同步 | 其余旧图表示、旧命令行、环境和编译宏逐项迁移，新安装全链验证。当前未改已发布的 dist |

推荐后续每次选一条完整调用链，同时验收生产方、消费方、错误路径、热路径和缓存恢复。用[原始迁移表](../audit-20261215/MIGRATION.md)与[原始 TODO 清单](../audit-20261215/TODO.md)定位起点，旧行号不再指代当前源码。测试侧先把输出与行为验证独立出来，再把仅在特定 ISA 才有意义的代码生成检查集中到对应目录。保留已证明能抓住错误的狭窄反例，不以删掉测试数为目标。

### 目标机复验

[2577709](../../build/refactor-1215/workspace/lx-governance-rc4.logs) 在 cn11204 对 RC4 完整收集 6,623 项，定向执行 73 项全通过，包含上轮失败的 28 项和追加契约。[选项变化记录](../../build/refactor-1215/cache-recovery/option-variance-final.log)确认显式默认值命中，只改一个选项时仅新请求未命中。原有四个变体仍可恢复，伪装同名模块的自定义回调不共享。

[共享映射扩展统计](../../build/refactor-1215/model-arm-validation/cal-740-2577102/pick-shared-expanded.json)进一步区分匹配与选中。每 rank 有 12 个位置匹配上述 6 种条件。copy、source、pick 三次运行各 8 个 rank 的校准上下文摘要一致。

## 微基准与通信路径

[B0 / RC2 的 x86 四轮交替](../../build/refactor-1215/x86-protocol/micro/x86/summary.jsonl) 使用 [run-paired.sh](../../build/refactor-1215/x86-protocol/micro/run-paired.sh) 及 GCC 13.3，先各自预热，随后 A/B/B/A 各走一个进程。每轮每项九次测量，归一化合并每版两轮的原始样本取中位数，矩阵乘法对每进程返回的统计量再取中位数。编译与 lower 在计时区外，后者仍可能在新进程内重复。单位 µs。C++ 对照来自同一版本的同一形状，作为机器波动参照。

| 工作负载 | B0 DSL | RC2 DSL | DSL 变化 | 同期 C++ 变化 |
|---|---:|---:|---:|---:|
| LayerNorm 64×128 | 21.073 | 20.507 | −2.68% | −2.31% |
| LayerNorm 64×769 | 30.495 | 29.978 | −1.70% | −1.46% |
| Softmax 64×128 | 25.133 | 24.209 | −3.68% | +0.28% |
| Softmax 64×769 | 51.419 | 51.117 | −0.59% | +0.58% |
| 1×1152×896 静态 | 322.512 | 322.363 | −0.05% | +0.96% |
| 1×1152×896 动态 | 265.199 | 270.021 | +1.82% | −1.25% |
| 256³ 静态 | 94.265 | 90.648 | −3.84% | −0.76% |
| 256³ 动态 | 116.418 | 97.599 | −16.17% | −9.16% |
| 35×53×257 静态 | 8.224 | 8.282 | +0.71% | −0.88% |
| 35×53×257 动态 | 8.905 | 8.832 | −0.82% | −0.72% |

动态 256³ 的候选两轮为 91.890 和 103.308 µs，C++ 也有明显波动。不能把该点的观察值解释为稳定加速。以上对照不覆盖 RC4 的全部增量。

[2577356](../../build/refactor-1215/model-arm-validation/kv-vl-ab-2577356) 固定 cn11319，只替换 RC2 的 libc 入口获取代码。四个形状各轮的输出相同，线程读数由约 290 降到 34 µs。工作线程切换到 16 B，主线程保持 64 B。Q31 入口约 1127–1131 → 695–698 µs，Q67 约 1077–1084 → 658–662 µs。与早先 B0 的 588 和 565 µs 比仍有差距。裸核的变化小于外层变化，需要在输出投影权重布局不被错用的前提下继续收紧检查。

RC4 在 cn11318 另作 [SP4 短轮](../../build/refactor-1215/model-arm-validation/sp4-2577889)，[脚本](../../build/refactor-1215/model-arm-validation/lx-740-sp4-short.sh)使用 740aa、4 rank 一组、关闭近似、1 次 recycle、5 个样本每个 3 步。首次 2577747 指定 0 次 recycle 被命令行拒绝，2577889 以合法配置成功。对每个 rank 的 52 条审计记录分类，diffusion.sample_step:initialize:steady 各含 25 个 all_gather 位置。此处是图记录，不能据此声称每次都发生了 25 次物理复制。五个样本通过字段检查，不与 200 步结果比较绝对输出。

## RC3 的完整复核

[5 对输出](../../build/refactor-1215/model-arm-validation/paired-rc3-2578404)经独立作业 2578404 核验。每对均为 16 项指纹一致。25 份 CIF 的差别仅有时间字段。以下汇总来自[逐 rank 结果](../../build/refactor-1215/evidence/rc3/timing.json)及 [B0 对照](../../build/refactor-1215/evidence/rc3/delta.json)。

| 920f-lx 输入 | 节点 | 作业 | 预编译 s | 纯推理 s | 对 B0 变化 | 图容量 GiB |
|---|---|---:|---:|---:|---:|---:|
| 740aa 4r | cn11308 | 2577304 | 427.79 | 83.81 | −0.72% | 6.317 |
| 740aa 8r | cn11307 | 2577306 | 358.35 | 59.34 | −0.93% | 8.732 |
| 8j7f 4r | cn11308 | 2577304 | 364.98 | 212.21 | −1.17% | 16.707 |
| 8j7f 8r | cn11307 | 2577306 | 360.75 | 136.83 | −3.39% | 22.683 |
| T1044 8r SP2 | cn11305 | 2577305 | 400.78 | 533.72 | −5.09% | 64.422 |

[远端脚本](../../build/refactor-1215/model-arm-validation/lx-model-verify.sh)在目录 `/eapp_test_02/youxin-vecops-refactor-rc3.CLePYV` 下按 MODEL_PROFILE=4、8、t1044 分开运行。8j7f 8r 预编译相对 B0 增加 26.12 秒，其中最长 rank 的累计构建从 140.84 增到 159.71 秒，rank 0 图准备从 30.04 增到 32.57 秒。T1044 Evoformer 为 403.751 秒，扩散为 89.656 秒，全部 8 个 rank 都有分块扩散图。不可把该点视作后续新扩展的完整复验。

### 最终候选前的两项退回

1. 投影工作区。1×1152×896 的 ARM BF16 投影出现异常。用[更小的真实程序](../../build/refactor-1215/workspace/projection/minimal.py)隔离。向量通道数和 512 取最大作为 tile，对 1,152 个元素的输入作裁剪。原始[生成结果](../../build/refactor-1215/workspace/projection/minimal-base.cpp)在该机为 512，新版[错误放大](../../build/refactor-1215/workspace/projection/minimal-candidate.cpp)为 1,152。旧候选把不能移到入口计算的表达式连同它独立可知的数值上界丢掉。保留原 mode 与越界保护，使用目标支持的最大字长给出保守上界。[2578553 的修正结果](../../build/refactor-1215/workspace/projection/minimal-proof.cpp)恢复到 512，FP32 单副本 2,048 B。这个反例证明容量退化存在，尚不能说明它解释了计时波动。
2. SP 打包身份。[2578037](../../build/refactor-1215/model-arm-validation/kv-vl-cache-2578037/probe.jsonl) 在 cn11319 将同线程 VL/SVL 从 64/64 切换到 64/16。两份不同布局的包均为 9,216 元素。旧入口对变化没有显式拒绝。探针携带布局与实际长度，拒绝旧包并接受重新打包的数据，与当前宽度下独立绑定的计算一致。约 1.26 µs 的原生读取是独立小探针，不能直接当作最终 Python 调用的耗时。

## RC4 六点复核

[本机运行](../../build/refactor-1215/model-candidate-rc4-x86/warm/driver.log) 使用 1r 热缓存，两组各 [16 项](../../build/refactor-1215/model-candidate-rc4-x86/paired-fingerprints.json) 指纹相同。[ARM 时间](../../build/refactor-1215/evidence/rc4/timing.json)及[差值](../../build/refactor-1215/evidence/rc4/delta.json)来自 `/eapp_test_02/youxin-vecops-refactor-rc4.ze9615`。cn11308 作业 2577685、cn11307 作业 2577686 沿用 RC3 的验证脚本。单位为秒。

| 输入与配置 | B0 预编译 | RC4 预编译 | B0 推理 | RC4 推理 | 推理变化 |
|---|---:|---:|---:|---:|---:|
| 740aa x86 1r | 30.35 | 11.10 | 174.26 | 174.85 | +0.34% |
| 8j7f x86 1r | 34.88 | 11.65 | 408.27 | 405.05 | −0.79% |
| 740aa ARM 4r | 429.59 | 421.74 | 84.42 | 83.83 | −0.70% |
| 740aa ARM 8r | 374.01 | 405.32 | 59.90 | 58.77 | −1.89% |
| 8j7f ARM 4r | 354.76 | 392.48 | 214.72 | 213.86 | −0.40% |
| 8j7f ARM 8r | 334.63 | 382.28 | 141.63 | 136.76 | −3.44% |

8j7f 4r、8r 冷预编译分别增加 37.72 和 47.65 秒。最长 rank 的构建累计只增加 16.76 和 13.30 秒，不能将剩余差异归于同一因素。图容量分别为 16.709、22.681 GiB，740aa 两个配置仍为 6.317 和 8.732 GiB。预编译回退在 RC4 上没有解决。

## RC5 改动范围

[源文件清单](../../build/refactor-1215/model-candidate-rc5/runtime.sha256) 的 SHA-256 为 `58357f639137b933d31084599d44932cda2e1c3009eb620c2ca0ba3d30d97a89`。两仓 58 个运行时文件。核对[前后版本差异](../../build/refactor-1215/model-candidate-rc5/rc4-to-rc5.tsv)时分开看生产源码、文档、测试及工具。后续仅更正测试的记录以实际执行日志为准。

* Python 与 C++ 共享 execution::current_thread_vector_lengths。新绑定是必需依赖。升级时同时替换两仓和扩展，不在旧扩展上回退至 ctypes。API 返回 CPU 上当前线程的字节长度，扩展不可用用 0 表示，Python 转为 None。硬件提供的宽度、固定长度编译选项和矩阵包的支持集合各自判定。测试专用的 prctl 注入、未用的 compiler_flags 和 cmake_variables 已删除。
* SP 使用已有 PackedBLayout 描述 Q/K/V/Gate 权重组及输出投影。先验逻辑维度与真实 backing，再按执行长度区分绑定，禁止用相同的填充长度认定同一布局。调用中打包和共享的 K/V 激活与预先打包的只读投影权重分开管理。
* 非负缩放的 lanes 可使用有限数值范围，保留有符号溢出和负次幂可能非法的处理。常量上界有效时可以保留该候选，不强制把原表达式提前求值。[x86 7 项](../../build/refactor-1215/workspace/projection/x86-proof-tests.log) 检查真实分配观察值、尾部与动态情况。[2578456 的配对](../../build/refactor-1215/workspace/projection/projection-b0-rc2.csv)把 B0 的生成源码和 RC2 放到同一进程交错执行 27 轮，静态 622.12 → 619.82 µs，动态 519.29 → 515.94 µs。最初分进程的长尾没有稳定复现，修正容量是独立要求。
* 本机扩展 [GCC 构建命令](../../build/refactor-1215/native-vector-state/pin-vector-state-x86.sh) 和 [24 项复测](../../build/refactor-1215/native-vector-state/x86-tests-final.log)。初次测试有一项使用隐式可变列表观察缓存，被新 JIT 契约拒绝。改查同一执行域能复用、不同执行域会重新绑定的可见行为。ARM 使用 [独占构建脚本](../../build/refactor-1215/native-vector-state/pin-vector-state.sh) 和 [完整快照安装](../../build/refactor-1215/model-arm-validation/lx-pin-rc5-paired.sh)。仅有原生构建的目录不作为最终 Python 版本，最终运行目录会再覆盖冻结的两仓实现。

### 退回的构建与替换依据

[RC4 独立复核 2578647](../../build/refactor-1215/model-arm-validation/paired-rc4-2578647)的四组结果共 64 项指纹与 B0 全部一致。整份 CIF 仍有写盘时间差。后续候选需要重新对照 B0。

1. [RC5 原生冒烟](../../build/refactor-1215/model-candidate-rc5-x86/prepare-sdk.log)在校验 SP 权重时触发未导入的 T。[RC5a](../../build/refactor-1215/model-candidate-rc5a-x86/prepare-sdk.log)补导入后，AMX 的 `T.packed_view` 又暴露显式 `streaming_bytes=None` 与省略参数不等价。这两版均未通过计时入口。[撤销的两个旧根](../../build/refactor-1215/model-arm-validation/rc5-revoked-roots.log)不作为 ARM 正式结果。解析器集中处理可选参数，删除 Linear 为该问题单独分流的代码，继续校验非空长度的整数类型。[本地 8 种组合](../../build/refactor-1215/model-rc5-dev-x86/online-null-vl.log)全部通过。
2. [ARM 原生扩展](../../build/refactor-1215/native-vector-state/lx-build.logs)在 cn11206 作业 2578282 完成，目录 `/eapp_test_02/youxin-vecops-vector-state.Lc0txJRs/pinned-build`，安装到同级 pinned-sdk，`_C` 的 SHA-256 为 `42631305ced216e1cffcf125557f1907b9504f3656ee4e0232a170c4daa63b09`。C++ 与 Python 读数均为 (64, 64)。这里的 SDK 仅提供对应二进制，直接使用其中的部分旧 Python 文件不能复现完整测试。
3. [LayerNorm 分片检查](../../build/refactor-1215/sharding/scalar-enumeration.log)在 cn11207 作业 2578653 比较 Scalar 两个可执行文件的注册表，[旧](../../build/refactor-1215/sharding/Scalar-Old.list)和[新](../../build/refactor-1215/sharding/Scalar-New.list)逐字节相同，21 项无重复。首次独立工程缺失 SME 构建启动器的失败记录仍保留。另有 [x86 与 ARM CMake 源文件和 stub 对照](../../build/refactor-1215/sharding/source-equivalence.log)。不能据此推断全部 ISA 的数值测试已执行。
4. AF3 另一路工作在本轮中途改动配置、命令行和平台脚本。六点冻结起点的启动层，并只叠加本轮模型、运行时、测试和工具改动。避免让启动脚本、默认配置与性能改动同步变化。与当前开发树的集成检查另列，不能把并行工作归为本轮删改。

### 完整性检查

* 从启动层的[实际配置](../../build/refactor-1215/model-arm-validation/b0-arm-effective-diagnostics.txt)确认 B0 四个常规点没有额外共享页诊断开关，禁用 ccache/sccache，禁止区域外 DDR。RC2 至 RC4 用该诊断核实页映射，后续[正式脚本](../../build/refactor-1215/model-arm-validation/lx-model-b0-parity.sh)恢复 B0 的开关。每个 rank 数使用独立空根，组内按 740aa、8j7f 顺序运行。第二个输入会继承同作业内已有的兼容缓存，不能称为逐个输入完全独立冷启动。
* 18:41 启动的 [2578781 和 2578782](../../build/refactor-1215/model-arm-validation/sp-dev-progress.log)暴露了 x86 不会经过的实参路径。AMX 的长度为 None，SME 的长度进入工厂后是 DSL Const，直接用 Python 集合判断支持的宽度会失败。保留真实 SVL 检查，在进入 Python 几何规划时提取具体整数。另一次[收集失败](../../build/refactor-1215/model-rc5-dev-x86/correctness/pytest.log)是测试快照中缺少共享工具。后续按测试树验证，不能用开发目录补 import。
* [三项点运算的失败](../../build/refactor-1215/test-thread-isolation/x86-pointwise.log)显示即使线程数已按 3 → 4 → 3 恢复，手工冻结的 SDK 仍缺少 `graph/_Pointwise.cpp`。B0 的 `python/vecops` 下有 18 个运行时 cpp 和 7 个头文件。CMake 的 python 组件提供扩展及 SDK，项目 wheel 另打包 `python/vecops`。仅叠加 .py 文件会造成这种不完整的临时安装。验收还复核了 [MIT 原文](../../LICENSES/AF3-torchneo-Project-MIT.txt)与来源仓 LICENSES/Project-MIT.txt 逐字节相同，[迁移说明](../../THIRD_PARTY_NOTICES.md)中的文件哈希与 B0 相符，cbfc6806 是该来源文件的最后一次提交。
* [投影复测 2578583](../../build/refactor-1215/workspace/projection/lx-proof-validation.logs)在 cn11209 的 [27 轮交错结果](../../build/refactor-1215/workspace/projection/projection-rc2-fixed.csv)中，RC2 至修复版静态 627.85 → 623.42 µs，动态 472.02 → 482.56 µs。实际输出与独立参考相符。与 2578456 不同节点，不能串联两个作业的绝对用时推算 B0 到末版的百分比。

## RC5b 冻结与交付范围

[正式清单](../../build/refactor-1215/model-candidate-rc5b/runtime.sha256)的 SHA-256 为 `2d1446d6aedfe32a011d6fd142455e6ea18233fb47355939a58fe97b866aab30`。85 项包含 58 项生产源码差异、25 项原始运行时模板和头文件、2 项许可与来源。逐项对照正式快照和本地代码，哈希一致。x86 安装路径中的 .py、.cpp 和 .h 也与开发树逐份比对，零差异。[新旧工厂](../../build/refactor-1215/model-rc5-dev-sme-x86/factory-sme-regression.log)在修正后通过，保留[能复现旧错误的日志](../../build/refactor-1215/model-rc5-dev-x86/factory-sme-regression.log)。另有 [7 个 B2 真实用例](../../build/refactor-1215/model-rc5-dev-x86/correctness/b2-contract.log)，涵盖 K=1、融合、FP32 投影和权重变化。

[与 B0 的文件级复核表](../../build/refactor-1215/evidence/delivery/changes.tsv)单列生产、测试、构建与文档，排除这份验收笔记。列出实际检查时的完整文件指纹，不能用来覆盖他人并发编辑的文件。VecOps 生产 37、测试 156，AF3 生产 21、测试 43。包括文件删除。构建、辅助脚本、文档和许可另计。AF3 文档 configuration.md 含并行工作。未归入本轮的启动分支变化和测试也可能出现在[当时整棵 AF3 测试树](../../build/refactor-1215/model-candidate-rc5b/af3-tests.sha256)里，121 项哈希通过并不代表 121 个文件都执行过。

* 本机以 [x86 脚本](../../build/refactor-1215/x86-protocol/run-model.sh)传入 `model-candidate-rc5b preheat` 后再传入 `model-candidate-rc5b warm`。现场模型、数据、依赖、脚本与绝对目录是复测条件。使用新输出根重放，避免先前的缓存和输出改变结果。
* ARM 节点为 920f-lx 下的 cn11308 和 cn11307。[提交回执](../../build/refactor-1215/model-arm-rc5b-submit.log)中 4r 为 2579094，8r 为 2579095。[`lx-launch-rc5b.sh final`](../../build/refactor-1215/model-arm-validation/lx-launch-rc5b.sh)向 Donau 提交单节点独占作业，分别申请 148 核、180G 和 296 核、280G，墙时 5,400 秒。[安装与校验](../../build/refactor-1215/model-arm-validation/lx-pin-rc5-paired.sh)使用上面的 cn11206 原生构建。工作目录为 `/eapp_test_02/youxin-vecops-refactor-rc5b-final.5gQo2e`，SDK 为该目录下 pinned-sdk。[实际提交的源清单校验](../../build/refactor-1215/model-arm-validation/formal-dev-sme-stage.log)与本地哈希匹配。目录名变化不作为版本判断依据。
* [2578783 原生向量状态](../../build/refactor-1215/native-vector-state/lx-validation.stdout)在 cn11203 完成 73 项，含不同线程和宽度的 JIT。固定 CPU 的 ABBA 中，RC4 每次约 12.6–13.2 µs，原生读数约 2.51–2.57 µs。BiSheng Clang 拒绝两个固定 384 位参数，允许 scalable。不能从此结果推断所有长度均可固定编译。

### 代表微基准和安装包复核

[ARM 四轮汇总](../../build/refactor-1215/x86-protocol/micro/lx/summary.jsonl)保留 2576860 的四轮归一化和前三轮 Matmul。第四轮在同节点 cn11201、同 CPU、同快照和缓存由 2578735 补齐。下表仍是 B0 / RC2 的过程采样，µs，负值表示耗时下降。不能把这组数标成 RC5b 的全量 benchmark。逐项核对 C++ 对照及离散情况见 [VecOps 验证索引](../../build/refactor-1215/VECOPS-VALIDATION.md)。

| ARM 工作负载 | B0 | RC2 | 变化 |
|---|---:|---:|---:|
| LayerNorm 64×128 / 64×769 | 60.769 / 89.383 | 61.073 / 92.984 | +0.50% / +4.03% |
| Softmax 64×128 / 64×769 | 64.997 / 114.494 | 64.010 / 119.841 | −1.52% / +4.67% |
| 35×53×17 固定 / 动态 | 1.349 / 2.163 | 1.341 / 2.204 | −0.55% / +1.87% |
| 256³ 固定 / 动态 | 445.413 / 477.683 | 428.038 / 463.964 | −3.90% / −2.87% |
| 1×1152×896 固定 / 动态 | 843.852 / 623.802 | 785.175 / 641.559 | −6.95% / +2.85% |

投影固定形状的两版进程间变动都大。27 轮同进程对照的结果更接近零。ARM 上 769 宽度的两个归一化点均比 B0 慢，虽未超过 5% 警戒线，不能宣称每点都更快。x86 最慢变化为动态 1×1152×896 的 +1.82%。

本机使用 [RC5b 安装核验](../../build/refactor-1215/native-vector-state/rc5b-installed-verify.log)与[正式清单](../../build/refactor-1215/native-vector-state/rc5b-manifests-verify.log)后，[VecOps Python 收集](../../build/refactor-1215/native-vector-state/rc5b-collection.log)为 6,614 项。AF3 旧开发包中[两项缺模板失败](../../build/refactor-1215/model-rc5-dev-x86/correctness/pytest-helpers-complete.log)在[完整安装的对应两项](../../build/refactor-1215/model-rc5-dev-sme-x86/correctness/pair-graph.log)均已通过。冻结快照在本机使用[这个扩展](../../build/refactor-1215/model-candidate-rc5b-x86/native.sha256)，SHA-256 以 387f6c7d 开头。

### 实际回放和测试状态隔离

[SP4 作业 2578983](../../build/refactor-1215/model-arm-validation/sp4-2578983/scheduler.json)在 cn11318 使用 `/eapp_test_02/youxin-vecops-refactor-dev-sme.R6p8Yv`，与 RC5b 的运行时清单相同。[模型日志](../../build/refactor-1215/model-arm-validation/sp4-2578983/console.log)中纯推理 18.75 秒，含提取 25.81 秒。这是 1 次 recycle、每样本 3 步的短轮。四个 rank 的 [0](../../build/refactor-1215/model-arm-validation/sp4-2578983/shared-audit.0.jsonl)、[1](../../build/refactor-1215/model-arm-validation/sp4-2578983/shared-audit.1.jsonl)、[2](../../build/refactor-1215/model-arm-validation/sp4-2578983/shared-audit.2.jsonl)、[3](../../build/refactor-1215/model-arm-validation/sp4-2578983/shared-audit.3.jsonl) 各有 52 个审计位置，筛选图名和 all_gather 后每个 rank 均为 25。对照 [RC4 SP4 的 16 项指纹](../../build/refactor-1215/model-arm-validation/sp4-2578983/sp4-fingerprints.json)全相同。

复查 [Torch 线程修改点](../../build/refactor-1215/test-thread-isolation/setter-inventory.log)发现四个文件仍有同进程泄漏。bridge、pointwise、source-hot-cache、managed eager 测试已使用公共作用域恢复进程线程数。cn11203 上[独占作业 2578938 的 9 项](../../build/refactor-1215/test-thread-isolation/lx-complete.stdout)都验证了业务行为。进入前显式取 3 线程，分别切至 1、2、4，退出后均回到 3。测试包使用新二进制、RC5a Python 与 B0 运行时模板单独组合。另有[本机隔离样本](../../build/refactor-1215/test-thread-isolation/x86-pointwise-warm.log)。

### 8j7f 冷准备与准入差异

归一化输出目录、独立缓存根、作业号、进程状态和临时容量目录后，ARM 四点的生效 TOML 逐字段一致，4r 各 97 项，8r 各 98 项。复查 [B0 日志](../../build/refactor-1215/evidence/b0/arm/runs)和 [RC5b 日志](../../build/refactor-1215/evidence/rc5b/arm/runs)，[各 rank 的编译批次和时长](../../build/refactor-1215/evidence/rc5b/8j7f-precompile.json)列出预编译区间内的完成事件。单位秒。同一批的 rank 可能并发构建并等待其他 rank，不能将几个最大值做加法求总时间。

| 配置 | 唯一请求 | 每个 rank 构建模块数 | 构建耗时累计最大值 | 图准备最大值 | 预编译 |
|---|---:|---|---:|---:|---:|
| B0 4r | 228 | 20 / 27 / 24 / 17 | 179.94 | 20.47 | 354.76 |
| RC5b 4r | 228 | 32 / 15 / 21 / 20 | 203.95 | 24.53 | 386.38 |
| B0 8r | 235 | 8 / 15 / 10 / 17 / 11 / 9 / 11 / 11 | 140.84 | 31.15 | 334.63 |
| RC5b 8r | 235 | 8 / 17 / 17 / 14 / 5 / 10 / 13 / 8 | 132.99 | 36.44 | 345.21 |

4r 两版均构建 88 个模块，最长累计增加 24.01 秒。8r 均为 92 个，最长累计反而下降 7.85 秒。尚不能以模块总数或某一 rank 的构建时间解释全部额外时间。建议在下一次测量中按单个工件记录排队、前端、后端、发布和等其他 rank 的时间，先识别哪几段在关键路径上。

[独立容量复核](../../build/refactor-1215/evidence/graph-steps.py)最初假定总有 `reserved_by_pool`，读取 8j7f 4r 时失败。查到[整体预留决策](../../python/vecops/graph/prepared.py#L652)与[分阶段检查](../../python/vecops/graph/prepared.py#L1404)是两种合法的日志结构。现分别校验并保留[原字段](../../build/refactor-1215/evidence/rc5b/capacity.json)，未知结构仍报错。全程未放宽资源校验或改变准入策略。

* 该点的整体联合上界都是 9,672,143,231 B。RC5b 四个 rank 在整体预留未能达成一致后都走分阶段预留。每 rank 预检的增量依次为 41,943,040、671,897,600、152,780,800、6,348,020,094 B。准备时的历史列表为空，不能伪造执行期每个池的预留值。日志未标明哪个 rank 最先遇到容量压力。
* [推理分段](../../build/refactor-1215/evidence/rc5b/timing.json)显示 4r Evoformer 148.837 → 149.520，扩散 54.379 → 56.763，其余合计 11.504 → 12.027。比 B0 增加的 3.59 秒主要在扩散。原生图总容量仍从 18.898 降至 16.709 GiB。框架准入分支变化与耗时同时出现，两者间的因果关系未证实。
* [8j7f 4r 补跑脚本](../../build/refactor-1215/model-arm-validation/lx-model-8j7f-control.sh)在 cn11308 复用已生成的工件，使用独立状态、容量与输出目录，作业 2579613。不能用补跑的热准备覆盖 2579094 的冷准备，也不能挑较快的一轮替代首轮。

[2579556 的四组指纹](../../build/refactor-1215/model-arm-validation/paired-rc5b-2579556)均先于容量汇总写盘。独立校验作业[退出 1 的原始错误](../../build/refactor-1215/model-arm-validation/paired-rc5b-2579556/diagnostic-stderr.log)是旧脚本直接读取该窗口模式缺失的键。已用同批次的 rank 日志在本机[补算](../../build/refactor-1215/model-arm-validation/paired-rc5b-2579556/timing-and-memory-local.json)，并核对[四个 rank 的整段预算、窗口和池](../../build/refactor-1215/model-arm-validation/rc5b-8j7f-4r-budget-decision.json)。64 项指纹全部一致。20 份 CIF 的原始字节都因时间字段不同而有差异。不能将该独立作业标记为退出成功。两次模型执行分别完成了 4r 和 8r 的两个输入，未重跑或替换其中任何一份输出。

### x86 负载隔离

预热期间同一组物理核上存在外部模型运行，保留[预热日志](../../build/refactor-1215/model-candidate-rc5b-x86/preheat/driver.log)供诊断，不将其计入性能对照。预热输出的 [740aa](../../build/refactor-1215/model-candidate-rc5b-x86/preheat/740aa-fingerprints.json) 与 [8j7f](../../build/refactor-1215/model-candidate-rc5b-x86/preheat/8j7f-fingerprints.json) 各 16 项与 B0 相同。仅[暂停和恢复本次计时驱动](../../build/refactor-1215/model-candidate-rc5b-x86/warm-held.log)，没有改变其他进程的调度、运行状态或线程亲和性。最初的筛查要求在[逐线程可用 CPU 集合](../../build/refactor-1215/model-candidate-rc5b-x86/warm-thread-load.jsonl)与 0–55 有交集的外部进程中，连续 4 个 15 秒窗口的高负载进程总量不超过 0.8 个核心等量。这个数是筛查信号，不能保证完全无中断或资源争用。桌面进程能使用整个 CPU 集合，后续另外检查[实际每核使用情况](../../build/refactor-1215/model-candidate-rc5b-x86/warm-core-utilization.jsonl)并区分其他推理与后台进程。

### 两项定向复验

[2579613 热控制](../../build/refactor-1215/model-arm-validation/8j7f-4r-control-2579613/times.json)四个 rank 都恢复为整段预留。75.20 秒热准备单列。纯推理 214.73 秒，Evoformer 149.286 秒，扩散 53.450 秒。[16 项指纹](../../build/refactor-1215/model-arm-validation/8j7f-4r-control-2579613/compare-and-memory.json)直接对照 B0 一致。该版在同一节点能采用两种准入方式。两轮的工件缓存和可用内存并未固定为相同状态，不能据此判定第一次的 3.59 秒来自哪个内存池或哪次同步。

[2578982 跨宽复验](../../build/refactor-1215/model-arm-validation/kv-cross-width-2578982/cross-width.log)在 cn11319 各自执行 Q31 和 Q67。SVE 为 64 B，将当前线程 SVL 从 64 B 切换为 16 B 后再恢复。投影组和输出权重的两种格式各自仍为 36,864 和 9,216 个元素，但内容不同。用旧权重会拒绝，重新打包后的两组输出各自逐字节相同，回到旧宽度后旧权重再次有效。相关[目标机实验](../../build/refactor-1215/model-arm-validation/sp-bound-vl-test.py)保留了对原宽度恢复的检查。

### RC5b 的 SP 入口

[2579473 的四轮原始记录](../../build/refactor-1215/model-arm-validation/sp-entry-2579473/)在 cn11208 交错运行 B0、RC5b、RC5b、B0。每条路径预热 8 次后采样 48 次，先取进程内中位数，再取同版两个进程的中位数，单位 µs。四种形状各自跨四轮的完整结果哈希相同。[事后独立汇总](../../build/refactor-1215/model-arm-validation/sp-entry-2579473/summary-offline.json)使用[进程启动前的分配记录](../../build/refactor-1215/model-arm-validation/sp-entry-2579473/stdout.log)核实 0–35 号核。原汇总把初始化线程池后的主线程掩码 [0] 当作整个分配集合，最后的断言失败，[失败记录](../../build/refactor-1215/model-arm-validation/sp-entry-2579473/scheduler-stderr.log)保留。不能仅凭主线程掩码推断每个工作线程的实际驻留。

| Q / K / 头数 / 维度 | B0 入口 | RC5b 入口 | 变化 | B0 裸核 | RC5b 裸核 |
|---|---:|---:|---:|---:|---:|
| 31 / 79 / 2 / 48 | 751.42 | 718.99 | −4.32% | 163.45 | 147.67 |
| 67 / 79 / 2 / 16 | 767.06 | 880.41 | +14.78% | 240.97 | 292.21 |
| 640 / 2560 / 16 / 48 | 6922.32 | 6616.81 | −4.41% | 6236.16 | 5844.06 |
| 1280 / 2560 / 16 / 48 | 12281.42 | 12028.93 | −2.06% | 11161.91 | 10887.35 |

Q67 实际使用 token 优先的非连续头视图。两批次的两轮结果都反映了退化。裸核增加 21.27%，不能把入口变慢全部归因于额外校验。Q1280 两版的观测区间重叠。

### 本机正式窗口

外部模型和编译任务结束后，筛查也计入了有整机亲和性的编辑器和后台进程。20:07:45 开始正式热测，之前连续十个采样窗口均无竞争模型或编译。启动前 40 秒 CPU 0–55 实际总负荷为 9.83%，未满足最初设想的 0.8 核筛选条件。正式运行的 45 个采样窗口中，符合筛查条件的外部进程合计使用中位数为 2.587 核等量，最大 5.859。按进程亲和性筛选会把部分实际运行在其他逻辑核的负载也算入。保留[热测驱动记录](../../build/refactor-1215/model-candidate-rc5b-x86/warm/driver.log)和原始负载记录，未使用受并发模型影响的预热耗时。

## RC5c 共享 K/V 修正

在 [cn11208 独占作业 2579953](../../build/refactor-1215/model-arm-validation/sp-q67-ablation-2579953/summary.json) 保持 Q67 输入、线程、掩码与向量宽度相同，依次跑 A/B/C/C/B/A。A 为 B0，B 为 RC5b，C 为只在试验脚本选择直接读取的版本。入口中位数分别为 771.10、922.99、822.04 µs，裸核为 228.42、319.24、218.64 µs。六轮输出逐字节相同。直接读取解决了裸核回退，完整入口相对 A 仍多 6.61%。同一输入在四个 worker 下继续使用共享，实际结果一致。

[当前开发树的清单](../../build/refactor-1215/model-candidate-rc5c/runtime.sha256)为 `a7f5b3e21c20a4d0ecb89a5e38db9e486ae0ce6f33ad23d23a43244e2b0c8369`。逐项核对 85 项内容、开发树与实际本机安装。相对[六点计时版本](../../build/refactor-1215/evidence/delivery/rc5b.tsv)仅有一个生产源码变化。另更新对应测试和说明，见[交付清单](../../build/refactor-1215/evidence/delivery/changes.tsv)。

* [既有规划函数](../../python/vecops/language/_library/attention.py#L12)在查询网格能由现有线程一轮完成时直接读 K/V，不引入额外分配与同步。否则继续用已有的物理补齐、重复读取字节和显式容量检查。没有阈值环境变量、机型特判或新入口。AF3 的[唯一生产调用](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_diffusion_attention.py#L313)在 SP 工厂中。正式六点采用单 rank 或 migrate，不走该 SP 专用分支。正式六点全程计时止于 RC5b，未将 RC5c 的专项结果外推为缓存、编译时间和整模的复测结论。
* 规划测试参数化覆盖 AMX、32 与 64 字节 SME 逻辑格式。6 个查询任务分别交给 36、6、5、4 个 worker。按 [12 项纯几何测试](../../build/refactor-1215/model-candidate-rc5c-x86/waves-regression.log)和[4 项 AF3 端快速测试](../../build/refactor-1215/model-candidate-rc5c-x86/af3-kv-planner.log)验收。[最新测试收集](../../build/refactor-1215/model-candidate-rc5c-x86/vecops-collect.log)为 6,626 项。文件覆盖和实际运行的用例数分开记录。
* 920f-lx 上使用 [RC5c 镜像](../../build/refactor-1215/model-arm-validation/rc5c-arm-mirror.log) `/eapp_test_02/youxin-vecops-refactor-rc5c-final.eb9rsKKD`，沿用独占构建的原生库。作业 2580237 的[复测脚本](../../build/refactor-1215/model-arm-validation/lx-sp-q67-production.sh)对照 B0、RC5b 与 RC5c 的实际包。另有[两个 ARM FP32 投影检查](../../build/refactor-1215/model-arm-validation/pair-logits-2580061/pytest.log)在 cn11201 的 2580061 通过，使用 RC5b。

### 当前 AF3 开发树的连接验证

[实测入口脚本](../../build/refactor-1215/x86-protocol/check-live-af3.sh)与[来源断言](../../build/refactor-1215/x86-protocol/check-live-af3.py)对当前开发树单独验证。第一次错用了冻结版本的 import guard，禁用标准 editable 解析后找不到 `alphafold3.cpp`。最终用 af3 环境的普通 editable 解析，对本地 SDK 提供搜索路径，没有注入模块，也没有改动共享环境或 dist。[实际日志](../../build/refactor-1215/model-candidate-rc5c-x86/live-af3-integration/driver.log)显示源码在本机 AF3 工作区，扩展来自该环境的 site-packages，VecOps 从 RC5c 的 native 目录导入。[之前](../../build/refactor-1215/model-candidate-rc5c-x86/live-af3-integration/before.sha256)与[之后](../../build/refactor-1215/model-candidate-rc5c-x86/live-af3-integration/after.sha256)的文件哈希相同。

覆盖 x86 的 print-config 与覆盖项、LX2 帮助与 SP2 输入解析、真实 checkpoint 的加载和权重准备。准备时模型包含 3,617 个模块，49 个通用 Linear 使用打包路径，23 个走回退路径，362 个融合模块跳过通用处理，检查 24 套 SP 权重组。这是当前开发版入口到准备阶段的验证，完整模型计时使用了前述冻结的启动层。常规部署应重新构建并安装同一版本的 VecOps。仅在这台开发机复用已验证的安装时，可按下列方式在独立子进程中选用本次 SDK。

```bash
(
  cd /home/renyz/project/af3-torchneo
  V=/home/renyz/project/vecops-neo
  D=$V/build/refactor-1215
  export PATH=/opt/anaconda3/envs/af3/bin:$PATH
  export PYTHONPATH="$D/model-candidate-rc5c-x86/native:$PWD:$PWD/src:$V/build/audit-20261215/model-deps"
  python -c 'import vecops, alphafold3, alphafold3.cpp; print(vecops.__file__, alphafold3.__file__, alphafold3.cpp.__file__, vecops._C.current_thread_vector_lengths())'
  python -m scripts.platforms.lx2 --help
)
```

本机预期读数 (0, 0)。上述路径依赖本地 build 产物和 af3 环境。删除验收目录后应使用由同版本源码构建的包。

[跨宽专项 2578982](../../build/refactor-1215/model-arm-validation/kv-cross-width-2578982/scheduler.json)在 3,600 秒时达到墙钟限制。终止前的 [pytest 进度](../../build/refactor-1215/model-arm-validation/kv-cross-width-2578982/pytest.log)有 11 个通过标记、4 个跳过，开头 7 个为共享 K/V 文件。未取得该套件完整的 pytest 汇总和退出 0。其前序跨宽探针已完成，两个 FP32 投影另有成功的独立作业。对照[旧规划代码](../../build/refactor-1215/model-rc5c-stage/worker-waves-rc5b-all-formats.log)，新增的 12 个规划反例中 6 个能捕获旧问题。

### RC5c 正式小形状结果

[2580237 的原始汇总](../../build/refactor-1215/model-arm-validation/sp-q67-production-2580237/summary.json)与[计时程序](../../build/refactor-1215/model-arm-validation/sp-entry-q67-production.py)在 cn11208 复核三套独立包。Q=67、K=79、2 个头、头维 16、非 head-major、36 worker，VL 与 SVL 都是 64 B。A/B/C/C/B/A 全部输出哈希相同，改用 4 个 worker 时仍然得到相同结果，按两个任务组写共享面板。取每轮 48 次的中位数，再在同版两轮取中位数，单位 µs。

| 测量位置 | B0 | RC5b | RC5c | RC5c 对 B0 |
|---|---:|---:|---:|---:|
| 完整 Python 入口 | 753.74 | 904.63 | 809.55 | +7.40% |
| 已经绑定的原生调用 | 210.70 | 312.50 | 224.04 | +6.33% |
| 截停调用前的 Python 输入处理 | 317.09 | 337.12 | 323.30 | +1.96% |
| 含特化参数准备、截停执行 | 371.31 | 411.94 | 396.82 | +6.87% |

对 RC5b，RC5c 的完整入口下降 10.51%，原生调用下降 28.31%。对 B0 仍超出微基准警戒值。四个新版本轮次每次只读一次当前线程的向量状态。Python 部分的测量采用截停调用作对照，与另行测出的裸核时间不能相加作为总时长，也无法据此把 55.81 µs 的差额归到同一项检查。保留跨宽拒绝和逻辑布局验证。后续可在相同权重与张量布局下交错测量同一进程的两种生成件，并在确保绑定失效正确的前提下减少 Python 端重复构造张量描述的成本。
