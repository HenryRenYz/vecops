<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# VecOps 与 AF3 跨仓重构复验

[可筛选成绩表](matrix.html) · [Flat 和 Cache 的 34 组逐项测试](MATRIX.md#正式-34-组逐项结果) · [区域、容量、启动与失败回传](LX2.md) · [算子与模型分项记录](../../build/completion-1215/language/functional-validation.md)

[原审计](../audit-20261215/REPORT.md) · [逐项问题](../audit-20261215/TODO.md) · [上一轮验收](ACCEPTANCE.md) · [LX2 工作区报告](../../../af3-torchneo/docs/20261215_lx2_workspace/REPORT.md)

## 交付结论

P6 在 P5 的基础上仅给 AF3 的 SP 注意力增加一行生产代码，将既有的打包权重不重叠要求提前至入口。详见[三种实现的对照](#在任何输出写入前拒绝打包权重重叠)。VecOps 与 1r、DP 的执行代码沿用 P5。两个仓库改动配套使用。未更新对外 dist，未清理用户已有缓存。旧 SDK 缺少新 Torch 元数据入口时须重新构建安装。

| 主题 | 已落地的改变 | 验收重点 |
|---|---|---|
| 算子和 DSL | 在准备、执行与恢复之间统一精度、输入布局、原地写和随机语义。工作区按真实存活时段求界 | 真实位型、空输入、越界和未激活分支。x86 35×53×257 多出的 21,504 字节已消除 |
| 缓存与 Python 入口 | 会话管理工件身份和发布，显式 Torch 入口复用同一元数据检查。动态 schema 不能替代专门化选择 | 独立进程的安装及按需编译、只读恢复、输入变更和失效。模板、动态库、布局记录分别核算 |
| 图、内存与通信 | 分离权限、实际放置、共享容量与阶段退款。失败投票后回传具体请求来源。显式管理常驻团队外的严格投影 | 真实 NUMA、共享竞争、无权限拒绝、跨进程生命周期和尾批。默认关闭区域外借用 |
| AF3 消费端 | 统一入口规划，隔离现有 LX2 外部协议。修正 K/V 工作集判定，复用已打包完成的左投影 | 740aa SP2 恢复历史位型。2560 桶的单次 Triangle 原生峰值下降 1,600 MiB，整模仍可能受其他峰值限制 |
| 测试 | 复用环境夹具、公开接口和独立参考。用真实执行、资源上界、不同输入与故障后状态替代源代码形态和调用次数检查 | AF3 生产对 VecOps 内部名称的直接导入由 30 降为 0，测试由 120 降为 4。剩余四项用于验证特定动作没有发生 |

### 1r 和 DP 的整模结果

下表的单位为秒。各行的 16 项原子记录、置信度和排名指纹均与各自的 B0 相同，未要求不同 CPU 架构之间按位相同。B0 本机采用同核热 ABBA 均值，ARM 为同机实际原始测量。P5 本机分别从空缓存启动，再开新进程测热轮。ARM 每个作业从空根跑 740aa 和 8j7f，后一个输入仍有新形状要编译。ARM 准备耗时取最大 rank。

| 平台和输入 | 预编译 B0 → P5 | 纯推理 B0 → P5 | 推理变化 | P5 端到端 |
|---|---:|---:|---:|---:|
| x86 1r 热 740aa | 31.36 → 13.19 | 170.63 → 173.24 | +1.53% | 214.33 |
| x86 1r 热 8j7f | 45.91 → 13.74 | 400.57 → 401.07 | +0.13% | 446.82 |
| Flat 4r 740aa | 441.93 → 399.63 | 86.34 → 85.52 | −0.95% | 773.67 |
| Flat 4r 8j7f | 404.44 → 352.28 | 218.77 → 221.11 | +1.07% | 769.11 |
| Flat 8r 740aa | 374.85 → 366.06 | 59.90 → 59.23 | −1.12% | 726.49 |
| Flat 8r 8j7f | 335.74 → 323.62 | 141.63 → 138.08 | −2.51% | 668.43 |

[本机冷、热完整数据](../../build/completion-1215/language/x86-joint-sdk/measurements.spEOKD/summary.json)中，740aa 冷轮为 211.74 / 172.89 / 542.91 秒，8j7f 为 219.63 / 403.59 / 783.43 秒，顺序为预编译、推理、端到端。热轮相对[基线均值](../../build/completion-1215/language/x86-product-hot-abba/measurements.RXjy8e/summary.json)的端到端分别缩短 6.70% 和 6.55%。两轮热启动均为 4 个模板命中、零模板写、零原生编译，动态库摘要不变。两个输入各新增一份独立的内存布局记录。CIF 比较忽略生成时间戳。

[ARM 验收索引](../../build/completion-1215/contract/arm-production-p5/p5-completed-index.json)中，2590500 在 cn11286 用 4r 对 2587753，2590501 在 cn11307 用 8r 对 2575760。双输入 4r 的编译命令为 370、176，8r 为 368、184。8r 的 DP 输入有 5 个实际去噪 rank 和 3 个无去噪步骤的 rank。上述 8j7f 的冷准备回退在 P5 同机测量中未重现，不能据单轮保证动态编译队列每次都更快。

[P6 的 740aa 8r SP2 复验](MATRIX.md#p6-的-sp2-复验)中，Flat 2591177、Cache 2591178 的端到端冷 / 热分别为 **721.97 / 242.86** 和 **724.03 / 239.94** 秒。热轮均无原生编译，较 P5 各缩短 3.81% 和 5.25%。两组冷热输出均与各自 P5 同节点结果 16/16 一致。Cache 的模型完成后，我们的对照脚本读错了 P5 目录，调度状态为 FAILED。按正确目录独立复核通过，未更改原作业状态。Cache 冷轮虽然纯推理更快，端到端仍增加了 1.47%。

[740aa SP2 的 P5 复验](MATRIX.md#p5-的-sp2-复验)在 Flat 2590498、Cache 2590499 完成，冷／热总秒分别为 729.13／252.47、713.55／253.23。两轮各 16/16 匹配已恢复历史 SP2 数值的 P3。

### 未通过或尚有限制的部分

1. [正式 34 组矩阵](MATRIX.md)使用 P2。14 组完整，17 组容量拒绝，1 组 SDMA 完成状态无法确认，2 组到 4 小时终止。P3 起分别重测受影响的代表点，未把早期 34 组说成最终树全部重跑。未替换失败记录或用未跑完的时长填表。
2. 不能签署所有工况均无回退。P5 本机三项小输入公开调用慢约 6%–12%。Q67 的公开入口差距从 P5 的 +6.16% 降至 P6 的 +2.91%，预绑定后为 −0.73%。前向打包与返回解包两处尾块仍分别慢 11.83% 和 11.21%。六个模型点的纯推理变化为 −2.51% 到 +1.53%，x86 的扩散差距尚在。对 ARM Softmax 等波动点保留原始测量。未移除工厂、形状、内存或 DMA 安全检查换取速度。
3. 自动审批拒绝了批量删除与移动 AF3 诊断工具，担心影响在用链路。[五个待确认的旧工具](../../build/completion-1215/language/af3-diagnostic-review.md)保留在磁盘，现行路径已分离。两项额外双机诊断也因独占代价被拒绝。初版在途校验器的改写被拒后，保留原运行，用单独目录只读复核。

### 冻结与复核

[P5 本机部署源对应表](../../build/completion-1215/language/x86-joint-sdk/source-receipt-comparison.tsv)按内容核查 665 个 VecOps 包源、公共头和模板，以及 309 个 AF3 生产文件。P5 复用了未变的原生核心和通信组件，重建 Torch 运行库，实际组合安装回执反映已装的通信组件。[回执和 ELF 核对](../../build/completion-1215/language/x86-joint-sdk/install-receipt-check.txt)与[ARM 作业及清单](../../build/completion-1215/contract/arm-production-p5/submit.log)独立存档。ARM 路径为 `/eapp_test_02/youxin-vecops-lx-matrix-validation-r2-20261216/control/af3-production-p5.IbkvCUDo`，候选清单为 `981748e542e99185d4afc8ec4c49b648db73a71848d6b90238feec203ed076e6`。见[实际入口、编译及运行归档](../../build/completion-1215/contract/arm-production-p5/REPORT.md)。

## 比较范围

从 2026-12-15 21:14 的开发树继续。两个仓库都含未提交改动。下文按工作区内容比较，不能用 HEAD 差异代替本轮改动。代码审查起点为 [VecOps 的 1,745 个文件](../../build/completion-1215/baseline/vecops-neo.sha256)和 [AF3 的 727 个文件](../../build/completion-1215/baseline/af3-torchneo.sha256)，由 Git 索引和未忽略的新文件组成。上一轮 [RC5c 增量清单](../../build/refactor-1215/model-candidate-rc5c/runtime.sha256)的 85 项均与起点一致，未列入清单的文件不据此判断。性能比较仍回到原始 B0，明确区分空缓存、同根后续输入及独立进程恢复。

[静态核查脚本](../../build/completion-1215/acceptance/inventory.py) 同时覆盖 python/tests、tests/python 和应用测试。下表按导入的名字计数，同一句引入多个名字时分开计算。测试数按 AST 中以 test_ 开头的函数定义统计，执行数须另计参数化、跳过和未匹配项。直接访问属性、动态导入以及生成代码须另外检查。

| 起点 | VecOps | AF3 |
|---|---:|---:|
| 测试函数定义 | 2,672 | 753 |
| 测试中导入 VecOps 内部名称 | 1,464 | 120 |
| 测试直接调用 set_num_threads | 28 | 55 |
| 测试直接调用 set_float32_matmul_precision | 10 | 20 |

[私有依赖](../../build/completion-1215/acceptance/start/private.tsv)中，应用生产代码导入 VecOps 内部名称 30 次，工具等其他目录 22 次。反向检查发现图模板按应用命名空间直接放行的分支。测试中出现内部名称本身无法判定有错。需要按用例所验证的公开行为、编译器内部不变量、目标指令和测试基础设施区分。另有[两个测试文件直接借用其他测试文件的夹具和常量](../../build/completion-1215/acceptance/start/test-import.tsv)。

## 复验顺序

1. 先查精度、打包布局、别名和副作用在准备、Fake、执行和重放之间是否一致。数值迁移核对舍入位置、谓词、规约维度和随机坐标。
2. 再查工件可恢复性。已持有的句柄、缓存目录里的回执和新进程实际能装载的依赖分别验证。
3. 图与通信按准备、授权、绑定、读写完成和释放逐段审查。实际布局、允许的内存范围、已分配容量与机器流量分开报告。
4. 清理旧路径及测试后冻结交付候选。对被删除的分支追查生产调用、注册、生成源码、配置和测试，保留实际需要的硬件能力判断。
5. 最后对原始两个回退和六个模型点作同口径比较。仅使用冻结代码的实测数据判断性能，补跑与首次运行分列。

## 算子和数值契约

### 精度边界

[原始差分](../../build/completion-1215/contract/ambient-precision-delta.log)的 FP32 对照在本机同一进程政策切换下确实能分辨两种行为。表中计数指逐元素比较。BF16 对照均逐位相同。

| FP32 运算 | 输出不同数 | 最大绝对差 |
|---|---:|---:|
| 37 × 256 × 384 Linear | 14,208 / 14,208 | 0.145565 |
| 6 × 2048 × 3 刚体旋转 | 36,864 / 36,864 | 0.043934 |
| 37 × 37 × 64 距离分布投影 | 1,369 / 1,369 | 0.056658 |

因此把模型里的精度上下文全部换成同一个最高精度值会改变运算。推理程序在 worker 初始化时设置普通 ATen 的 medium 政策。库中严格投影、三通道旋转和分箱规约显式处理 FP32。重放入口对已捕获政策作一致性检查，拒绝混合政策或前后不一致，不在节点之间改 Torch 全局状态。外部调用方仍需保证执行期间进程级设置稳定。更改普通库调用的默认全局政策不属于库职责。

[旋转舍入对照](../../build/completion-1215/contract/rigid-rounding.log)记录两种乘加次序。选用先乘再做两次 addcmul，FP32 的 2 × 91 和 6 × 2048 两组与原最高精度 bmm 相同，1 × 17 有 14 个不同，最大绝对差 4.77 × 10⁻⁷。三组 BF16 均相同。这是不同矩阵内核的舍入边界，不能宣称任意形状逐位相同。初步本地验证见 [AF3 精度测试](../../build/completion-1215/contract/af3-precision.log)和[重放行为](../../build/completion-1215/contract/precision-graph.log)。

### 权重布局和写效果

[PackedBWeight 与 checked_packed_b](../../python/vecops/packing.py)把每个逻辑矩阵的布局与 Tensor 一起交付，调用方提供预期 N、K、前导组形状、格式和设备，校验实际元素数、连续性、末维 stride 和 dtype。两个形状落在同一个物理面板时仍须比较逻辑维度。AF3 的 [kernels](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels) 按打包、Linear、Transition、条件投影、注意力和其他模型代数拆开，移除原 registry.py。共享布局不携带 checkpoint 名称或特定模型通道数。低层 DSL 消费裸 Tensor，应用越过准备边界时保留布局。

* [首次 MSA 与 Outer](../../build/completion-1215/contract/outer-msa-contract.log)通过 3 项，[Triangle 与 Transition](../../build/completion-1215/contract/triangle-transition-contract.log)通过 13 项。两组是迁移过程的定向运行。
* [Torch 桥](../../python/vecops/_schema_bridge.py)以 KernelDef 输入访问模式生成带写标记且无返回值的底层算子。Python 包装返回调用方提供的输出。Fake 对具体元数据使用同一绑定规则，符号值须在实际调用中再次核验。精确注册核对完整声明与实现，模板重绑还核对 schema。v4 是中间版本，v5 将 dispatcher 声明、Fake 和执行注册置于同一批的失败清理范围内。[v4 导出恢复](../../build/completion-1215/contract/bridge-sdk-v4.log)和 [v5 失败回滚](../../build/completion-1215/contract/bridge-sdk-v5-installed.log)分别覆盖不同功能。
* 隔离安装和加载时保持原始第三方许可。拆分来源见[原始提交和快照](../../build/completion-1215/contract/af3-split-origin.log)，[初次拆分清单](../../build/completion-1215/contract/af3-split-licenses.sha256)只对应当时版本。

### DSL 数值、打包与随机

[数值和存储测试](../../python/tests/test_dsl_numeric_storage_contracts.py)覆盖非对称取值的方阵、负轴与全轴、空轴、无效的未激活索引、动态形状乘积及写入前的失败、跨写入的历史读、指数选项作用域、NaN 存储位型和打包背板。分开返回自有值的 pack 与写调用者背板的 pack_into。复用已打包的注意力块必须证明输入、块和工作组相符。严格模式仍用显式除法，避免把近似倒数当作等价变换。

[随机流](../../python/vecops/ops/random)分离逻辑坐标、宿主键和 Torch 输出适配，保留图内动态键。[原有随机运行](../../build/completion-1215/language/random-first.log)通过 23 项。NaN 的位型测试暴露后端把标量读成有 shape 的 tile，已修正。一次并行试验覆盖了在编译中的 SDK，触发输入变化拒绝发布，此后使用独立目录。[隔离复测](../../build/completion-1215/language/verify-local.log)覆盖原失败的 FMA 单例、四种 NaN、背板和动态键。

## 会话、安装和恢复

安装时将运行库、工作线程配置、核函数和依赖清单放进同一次校验，代次目录完成后再切换选择文件。当前读者保持原代，后续准备重新选择，避免覆盖执行中的动态库。故障注入要分别跨过选择文件切换前后。禁止把“已有对象可调用”当作“磁盘仍可恢复”。

首个真实安装的 [v4 只读进程](../../build/completion-1215/language/full-install/readonly.log)在不提供编译器时完成 AMX 打包和字节复制，使用安装实际登记的 1 worker。[81 个既有文件重验](../../build/completion-1215/language/full-install/after-readonly.sha256)均通过。[2 worker 未登记](../../build/completion-1215/language/full-install/missing-worker.log)和[缺少运行库](../../build/completion-1215/language/full-install/missing-bridge.log)都拒绝执行。

[调用开销诊断](../../build/completion-1215/language/measure-explicit-binding.py)复用 Q67 形状与真实参数描述，替换算子执行为空函数，单核交错计时。第一次统一入口从旧局部 LRU 的 8.18 增至 81.49 µs，第二次改进至 47.33 µs，同批旧入口 8.20 µs。见[首测](../../build/completion-1215/language/measure-explicit-binding.log)和[第二次测量](../../build/completion-1215/language/measure-explicit-binding-final.log)。该检查刻意排除了执行，不代表 ARM 上完整 Q67 的变化。

### ABI v5 和跨进程恢复

* [v5 当前快照的 50 项测试](../../build/completion-1215/language/final-v5-tests.log)在 PyTorch 2.9.0+cu128 CPU 侧运行。Dynamo 和 eager 需要同时跟踪当前会话、向量状态、工厂和注册变更。包的[无编译器只读运行](../../build/completion-1215/language/final-v5-readonly.log)实测两种结果哈希与前次安装相同，代次为 b673824b…。[81 项重验](../../build/completion-1215/language/final-v5-backing-unchanged.log)、[未登记的 worker](../../build/completion-1215/language/final-v5-missing-worker.log)和[缺件](../../build/completion-1215/language/final-v5-missing-bridge.log)单列。后续源码变更不能沿用该次交付身份。
* [图元数据与模板复测](../../build/completion-1215/contract/graph-discovery-template-v5-strict.log)通过 71 项。在 VecOps 内按精确声明与实现解析应用算子，去除应用命名空间放行分支，旧 list 表示不再支持。应用声明 [c10d 传输对](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py)，VecOps 负责[构建和验证](../../python/vecops/graph/torch_extension.py)。[本机通信重放](../../build/completion-1215/contract/graph-collectives-v5.log)通过 9 项。[两进程组重建](../../build/completion-1215/contract/external-transfer/latest/restore.log)在新进程把组名 1 换成 2，两个 rank 结果均精确一致，错误组被拒绝。[库与回执复查](../../build/completion-1215/contract/external-transfer/latest/verified.log)。
* 旧 conditioning 测试在 BF16 矩阵乘完后立即舍入再加 bias，与[起点源码](../../build/completion-1215/baseline/af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_transition.py)中的 FP32 投影加偏置再写回 BF16 有差别。使用能精确表示的乘积累加到 1 + 2⁻⁸，再加 2⁻⁸。先舍入会得到 1，正确输出是 1 + 2⁻⁷。[精确反例与尾部测试](../../build/completion-1215/contract/conditioning-exact-v5.log)通过 4 项。另有 [Dynamo 匹配和错误逻辑 K](../../build/completion-1215/contract/packing-dynamo-v5-final.log)及[四项真实模块捕获](../../build/completion-1215/contract/diffusion-dynamo-v5.log)。

## 图准备、内存与通信

原内存桥接测试默认指向特定构建目录的旧静态库。新头文件和旧库混用时，跨扩展测试在创建所有者时[进程中止](../../build/completion-1215/language/b5-layout-tests.log)。改用同 SDK 头文件、归档和 C++ ABI 后，[11 项重跑](../../build/completion-1215/language/b5-runtime-bridge.log)通过，其中有实际的双进程集合通信。

### 准入、导出和重放

[GraphMemoryPreparation](../../python/vecops/graph/_resources.py)承担单图、多图的需求、放置回写、容量探测和绑定。模型入口仍负责跨图的外部存储与框架生命周期。布局缓存中的结果是候选，当前容量不足时要重新协商。遇到不合格的恢复候选需要各参与方撤回该轮租约，普通分配竞争时的已获授权则可在同一协商中暂留，让其余进程看到已占的额度。区域外借用仍需显式授权。多段导出逐段取逻辑交集，检查覆盖、页对齐、可共享性、映射边界与重复物理页。独立复制计入额外容量，同一存储的多个视图按物理页并集计。

* [本机图与内存组合](../../build/completion-1215/language/b5-verify-tests.log)首次共 428 项，419 通过、7 跳过、2 项失败。修正跨图所有权对照和生成核所需的词法类型后，[单独重跑 2 项通过](../../build/completion-1215/language/b5-two-regressions.log)。另见[真实运行时](../../build/completion-1215/language/b5-real-runtime.log)、[应用元数据 55 项](../../build/completion-1215/language/b5-metadata-tests.log)、[探测和参与组 20 项](../../build/completion-1215/language/stage5-probe-and-cohort.log)。定向运行有交集，不能相加当作唯一用例数。
* Transition 早期 C++ 已显式允许输入和输出复用。迁到 DSL 时这项信息丢失，导致可复用的内部视图仍占用新输出。现由 [DSL 模板](../../python/vecops/language/template.py)声明经作者核实的同布局读写对。编译器核对读写方向、非可选输入、类型、shape 与 stride，图规划器负责最后一次别名访问的证明。模板作者对并发 tile 内外的读写次序负责，该声明没有自动证明任意算法可原位运行。见[声明正反例](../../build/completion-1215/contract/vecops-dsl-donation-contract.log)、[可复用和别名保留两种图](../../build/completion-1215/contract/transition-donation-v5.log)和[跨目录只读恢复](../../build/completion-1215/contract/vecops-dsl-donation-cache-retest.log)。

## 源码与测试清理

起点之后，另一个开发工作在应用树内加入了 compat/lx2、旧配置和旧命令入口。按追加的[入口方案](LX2.md)保留已有外部调用协议，内部直接切换到新版规划和资源绑定。移除项目早先在迁移到 DSL 后无生产使用的旧 C++ 资源和相关试验工具，保留[移除补丁](../../build/completion-1215/contract/af3-old-resources-removal.patch)。生产从未调用的路径不再作为功能验证依据。

### 安装与测试边界

* [私有 wheel 构建](../../build/completion-1215/contract/af3-wheel.log)后，第一次从外部目录执行仍受已有 Conda editable 安装影响，不能证明独立安装。改用禁用自动 site 初始化的解释器，先加载私有 SDK 和 wheel，再加入第三方依赖目录。运行前核实 [cpp 扩展、runner 和 vecops 的真实位置](../../build/completion-1215/contract/af3-installed-cli-smoke-verified.log)，用轮包内附资源[生成数据](../../build/completion-1215/contract/af3-installed-data.log)。命令行成功完成输入规范化与落盘。此项跳过模型执行，模型证据另列。
* [Grid 独立参考](../../build/completion-1215/contract/af3-grid-maps-independent.log)四项通过。旧资源退出后，用张量计算检查坐标、遮罩和数值。通信的[多进程 provider 用例](../../build/completion-1215/contract/vecops-b5-provider-cohort-retest.log)按选择通过 13 项，还有 2 项未选。
* [本机原生、SDK 和编译目标复核](../../build/completion-1215/language/functional-validation.md)使用 GCC 13.3 和 PyTorch 2.9 CPU 路径。v5 私有 SDK 的 94 项通过，含 JIT、数值存储、重复准备、原生捐赠与 Torch。LayerNorm 的 Scalar、AVX512、Native 分别通过 22 项，各 ISA 内四个分片分别实例化一种输入类型，三组[注册集合一致且无重复](../../build/completion-1215/language/stage5-layernorm-shards-audit.log)。这三个目标没有覆盖所有 ISA。


### 夹具、通信与副作用

* [首次应用组合](../../build/completion-1215/contract/af3-stage5-context.log)通过 255 项，4 项失败。两项组准备测试缺少 rank 信息，缓存测试仍改旧环境变量，短尾用例消费了未经冷准备的组。修正测试的初始化与配置入口后，[涉及的 128 项](../../build/completion-1215/contract/af3-stage5-context-retest.log)通过。[Grid 与 Linear 的 35 项](../../build/completion-1215/contract/af3-grid-linear-stage5-retest.log)另列。这些结果按快照和选集记录。
* [非默认通道的首次反例](../../build/completion-1215/contract/af3-checkpoint-active-slots.log)直到 einsum 才报告 12 与 8 不匹配。将输入要求前移到构造，并用实际前向测试 checkpoint 参数。见[模型契约复测](../../build/completion-1215/contract/af3-model-contract-final.log)，18 项通过。
* [转置输入构造](../../python/tests/test_dsl_transpose_const_half_output.py)由元数据测试和实际调用直接共享，不再反射、提取、编译并执行测试自己的源码。内存配额隔离由[通用 fixture](../../python/tests/conftest.py)提供，改测试文件名不再影响是否隔离。独立 worker 进程仍自行设置团队宽度。
* 删除无调用的 WorkspaceContext 按运行期任务数转发重载，保留正常执行团队和静态实例。[Scalar 的 18 项](../../build/completion-1215/language/stage5-x86-workspace.log)通过。保留编译器能力探测、硬件可用性分支和有实际输入覆盖的向量算法。旧宏若只是一种编译期实例化手段，不能因为同名环境项已作废而删除。例如 Copy.cpp 中的 VECOPS_COMM_COPY_VARIANT 仍承担不同通路的命名空间选择。


* [Query 加偏置用例](../../../af3-torchneo/tests/acceleration/test_diffusion_q_bias.py)用完整、部分、SP、SP 头优先四条真实调用识别舍入位置，取代源文件文本和版本串计数。Query 要求先将投影舍入 BF16 再加偏置，与前述 conditioning 融合投影的顺序有意不同。对于完整注意力，投影中点配合抵消项使正确 logit 为 0，错误融合会得到 0.5。输出能区分两种顺序。测试不再要求特定 C++ 文件或内联次数。
* [地址原型重验](../../build/completion-1215/contract/vecops-prepared-internal-contract-retest.log)的 4 项通过。原有桩用字符串代替具有页属性的池，[失败位置](../../build/completion-1215/contract/vecops-prepared-internal-contract.log)显示没有走到所需的真实预留。应用测试通过公开接口消费会话，涉及内部所有权的断言移回 VecOps。
* [进程组契约复测](../../build/completion-1215/contract/vecops-template-context-reassignment.log)区分启动时主机名与实际分组、线程宽度，前者规范化后可重用，后者改变需令对应模板失效。修复了[构建队列](../../python/vecops/_precompile.py)收到失败后跳过清理的问题。只有全组都返回状态时，才有依据让创建者清理本轮共享目录。联络失败且无法确认同伴停用时不抢删其文件。[协调及异常路径 46 项](../../build/completion-1215/contract/vecops-preparation-coordination-retest.log)通过。


### Triangle 的工作区

聚合时按完整 K 收集，尾批用接收区的连续前缀。相邻批次复用这块空间。原先只考虑了收集区和两个打包面板，遗漏了与面板同时存活的 FP32 累加结果。以 L 表示本地行数、N 表示全序列长度、P 表示 rank 数、C 表示通道、b 表示批宽，计算面大小 S = 2LN。采用宽度 b 时接收区为 P·b·S，每个活动槽需两份实际布局的 BF16 面板及 4L² 的 FP32 空间。三项分别按 worker_buffer_alignment(64) 返回的物理对齐补齐。还需计入活跃张量，正向 3CS、需要重排时 4CS。这是该算法阶段的逻辑峰值，不含整图其他存活量。640 MiB 局部工作区上限不代表物理池已准入。

| P / L / N / C | 批宽 | 接收 MiB | 两面板 MiB | FP32 MiB | 三者合计 MiB | 加正向活跃量 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 320 / 1280 / 128 | 32 | 100 | 50 | 12.5 | 162.5 | 462.5 |
| 8 / 320 / 2560 / 128 | 32 | 400 | 100 | 12.5 | 512.5 | 1112.5 |
| 8 / 320 / 2560 / 144 | 36 | 450 | 112.5 | 14.0625 | 576.5625 | 1251.5625 |

以上为[规划器](../../../af3-torchneo/src/alphafold3/torch/triangle_channel.py)公式值。核对 [x86 原生小形状](../../build/completion-1215/contract/triangle-arm/local-preflight-asserted.log)、[SME 64 字节交叉生成](../../build/completion-1215/contract/triangle-arm/sme-lowering.py)、[4r 生成源码的三项申请](../../build/completion-1215/contract/triangle-arm/lower-peer-4-32-320.cpp#L596)和[18 项规划复测](../../build/completion-1215/contract/af3-triangle-peak-retest.log)。生成源码能证明请求表达式，实际分配槽数和物理驻留情况须分别验证。


## 目标机与性能复核

### ARM 构建与测试

920f-lx 在独占计算作业运行。首次 [2583477](../../build/completion-1215/language/stage5-lx-r1-confirmed-status.json) 少打包 tools/numa-loader，配置中断。补齐依赖后 [2583664](../../build/completion-1215/language/stage5-lx-r2-status.json) 在 cn11201 使用 20 核、64 GiB、2400 秒，停在 [93/97](../../build/completion-1215/language/stage5-lx-r2-current.log)，未发布不完整 SDK。确认作业终态后，在同一源码和 Ninja 目录继续。

* 根目录为 /home/share/youxin/vecops-completion-1215/language-r2-complete，子目录 source、native-build、sdk-final。见 [CMake 和安装命令](../../build/completion-1215/language/stage5-lx-r2-build.sh)及[续建脚本](../../build/completion-1215/language/stage5-lx-r2-resume.sh)。[2584271](../../build/completion-1215/language/stage5-lx-r2-resume-status.json) 用 36 核、96 GiB、5400 秒上限，Clang 23.1.7、PyTorch 2.14.0+cpu.sve512.bisheng.uv1，C++ ABI=1。[_C、通信扩展和 v5 桥加载通过](../../build/completion-1215/language/stage5-lx-r2-resume.log)。作业最终退出 1，原因是[随后运行的独立源码](../../build/completion-1215/language/stage5-lx-r2-resume-artifacts/stderr.log)将 vecops::bfloat16_t 导入全局，与 arm_bf16.h 的同名声明冲突。测试限定类型名后继续使用同一 SDK。
* [2584386](../../build/completion-1215/language/stage5-lx-r2-verify.log) 的可变长度和固定 512 位两种目标均实际完成 SVE 拓宽和访存转换。编译模式不同不等于运行时 VL 和 SVL 不同，实际执行长度单独记录。
* 本机[随机数和注意力](../../build/completion-1215/language/stage5-x86-random-attention.log) 63 项、[绑定与失效](../../build/completion-1215/language/q67-x86-binding-tests.log) 8 项、[准备与元数据](../../build/completion-1215/contract/vecops-preparation-io-and-offset-retest.log) 45 项、[应用策略和内存准入](../../build/completion-1215/contract/af3-final-policy-and-admission.log) 71 项、[Grid 残差舍入](../../build/completion-1215/contract/af3-grid-bf16-residual-rounding.log) 2 项通过。

### 首轮模型差分

本机使用 0–55 核、NUMA 0、1r。[740aa 预热](../../build/completion-1215/language/x86-model-preheat-run/preheat/740aa_4A5S/driver.log)编译 235.45 秒，纯推理 179.76 秒。[与 B0 对照](../../build/completion-1215/language/x86-model-preheat-run/preheat/740aa_4A5S/fingerprints.json)中 5 份 summary 一致，排名、5 份 atom_site 和 5 份逐项置信度不一致。最高分由样本 1 的 0.96632989 变为样本 3 的 0.96615986。保留这次差分用于诊断，不能依据四舍五入后的 summary 或运行时间接受该候选。


[本机 8j7f 预热](../../build/completion-1215/language/x86-model-preheat-run/preheat/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/driver.log)为 220.83 / 429.64 秒，[16 组均不一致](../../build/completion-1215/language/x86-model-preheat-run/preheat/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/fingerprints.json)。预热期间还有诊断负载，耗时不用于验收。[ARM 4r 740aa 诊断](../../build/completion-1215/contract/arm-formal/diagnose-2584381/740aa_4A5S/summary.json)为 407.38 / 84.12 秒，也有 [11 组不一致](../../build/completion-1215/contract/arm-formal/diagnose-2584381/740aa_4A5S/paired.json)。以下对照使用不同进程独立保存数据，没有调低阈值。

1. 先检查 XYZ 旋转。[x86 重放](../../build/completion-1215/language/x86-rotation-parity.log)与 eager 一致，37 行有差异，1024 行、17760 行与原最高精度 bmm 一致。[更大形状](../../build/completion-1215/contract/rotation-rounded-probe-x86.log)与 [ARM 18 组](../../build/completion-1215/contract/triangle-arm/job-2584596.log)未复现该偏移。不能据此声明对任意形状等价。
2. 再检查严格投影。[本机权重实测](../../build/completion-1215/contract/strict-projection-checkpoint-x86.log)的 1 × 256 × 384 噪声投影，VecOps FP32 相比原始 ATen highest 有 325/384 项不同，最大绝对差 1.91 × 10⁻⁶，直接转 BF16 时差异为 0。medium 为 384/384，转换后仍有 197 项不同。[SGEMM 对照](../../build/completion-1215/contract/explicit-sgemm-probe-x86.log)精确复现四种投影、每种三个行数。但在[完整五样本对照](../../build/completion-1215/language/x86-projection-control/full-5x200-fingerprints.json)中，仅切换这条路径仍不能恢复 B0。
3. 将 [B0](../../build/completion-1215/language/x86-phase-diagnostics/base/driver.log) 和[候选](../../build/completion-1215/language/x86-phase-diagnostics/candidate/driver.log)限制为 1 次 recycle 和 1 次扩散。输入特征 target 同为 92ad9d5d…，初始位置同为 f74489cf…，Evoformer 的 pair 和 single 已经不同。位置一致可排除这组初始噪声作为两版偏差的来源，未排除其他随机操作。短流程只用于定位。

### 编译队列、集体通信与槽位核对

* [3r 恢复失败](../../build/completion-1215/contract/af3-distributed-prepared-cache-workflow.log)在[跟踪的失败轮](../../build/completion-1215/contract/af3-collective-context-trace-all.log)出现实际团队变化。保持模板中的有效 CPU 集合检查，固定测试的 worker 资源后，[四个全新进程恢复场景](../../build/completion-1215/contract/af3-distributed-prepared-cache-bound.log)全部通过，含非等长组、借用消费者和部分成员冷失效。
* ARM 2584596 在 cn11203 用 36 核。独立 [Triangle 原生回执](../../build/completion-1215/contract/triangle-arm/job-2584596.log)中，4r 的两个面板每份 819,200 B，8r 为 1,638,400 B，FP32 各为 409,600 B。4r 的 32、29 通道以及 8r 的 32、36、31 通道，三种槽的实际副本数均等于当次通道数。该项观察为本地算子描述，未产生四或八进程的数据传输。该[作业最终退出 1](../../build/completion-1215/contract/triangle-arm/job-2584596-status.json)，不将输出行视为整个作业成功。


* 2584596 的失败断言来自将访问对齐 64 误当作物理副本对齐。[C++ 物理布局](../../include/vecops/execution/BufferPlan.h#L578)先按访问和并发隔离两者的较大值求对齐，随后补齐 stride 再乘副本数。该次独立作业观测为 256，五组原始字节都是 256 的整倍数，表中数值不变。正式 launcher 的进程设置可能不同，不能把 256 写死。[公共查询](../../python/vecops/memory/__init__.py)读取同一原生规则。
* ARM 2584386 的 [Python 运行](../../build/completion-1215/language/stage5-lx-r2-verify.log)先通过 22/23 及两个实际 worker 测试。多种宽度的输出融合到一次遍历时，标量根经过广播也消耗向量，而旧合法化只对 TileType 保留转换余量，u64 写回产生 8 word 的 ScalableTag，超过当前 4 word 支持范围。[修正合法化](../../python/vecops/language/_compiler/passes/vector.py#L101)令最终根的存储宽度参与计划，不强制中间标量也向量化。原用例保留。[本机](../../build/completion-1215/language/x86-vector-retest.log)与 [ARM 2584685](../../build/completion-1215/language/stage5-lx-vector-retest.log)均为 23/23。另有 [SP 测试确证导入路径](../../build/completion-1215/language/q67-af3-frozen-pinned-imports.log)和[本机 6 过、1 SME 专项跳过](../../build/completion-1215/language/q67-af3-frozen-verified-tests.log)。更早一次复测仅冻结了测试脚本，仍有 editable 安装介入，未采用。
* [8j7f 4r](../../build/completion-1215/contract/arm-formal/diagnose-2584381/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/summary.json)为 374.32 / 220.84 秒，16 组输出均不同。cn11308 的 2584381 完成两次推理后因数值对照失败退出。两个输入从独立的作业缓存空根依次启动，8j7f 可重用 740aa 已发布的适用工件。8j7f 实际编译 26 / 24 / 27 / 11 个模块，第一位 rank 的五个批次为 3 / 6 / 2 / 14 / 1，尾单模块耗时 27.53 秒。最后一位 rank 在编译汇合处等待 62.38 秒。各 rank 并行工作，不能把这些数相加作为可节省时间。
* 原方案每个 lowering 批次等待全部完成才发布。新方案在原有并发许可下独立补充两组工作，已声明的原生任务不再反复读取其来源清单。[阻塞对照](../../build/completion-1215/contract/vecops-prepare-lowering-barrier-control-live-session.log)在旧版失败，[新流程 46 项](../../build/completion-1215/contract/vecops-prepare-lowering-windows-retest.log)通过。能更早提交后续工作不保证最终冷启动变快，需看实际汇合耗时。

### 按阶段定位数值变化

[阶段汇总](../../build/completion-1215/acceptance/phase-review.py)只读取已执行的日志，按阶段、出现次数和张量名比对形状、类型及 SHA-256。未跳过重复阶段。[逐层跟踪](../../build/completion-1215/acceptance/trunk.tsv)确认 trunk 输入的 pair 与 single 相同，第一轮 template 后 pair 最先变化。分布式实验性融合要求先把投影写为 BF16 再加残差。共享函数采用这一语义后，普通本地 Grid 也受到影响，包括 1r 在内。原始本地调用要求先用 FP32 相加，再舍入一次写到目标。仅恢复该顺序后，[原生图对照](../../build/completion-1215/acceptance/grid.tsv)中 Evoformer 两项均恢复，conditioning 的两个结果仍不同。第一处偏移清除后仍须继续检查下游。


[联合短流程](../../build/completion-1215/acceptance/combined.tsv)使用 Grid 单次舍入和独立 SGEMM，17 个位置的类型、形状与内容逐位一致，含两路归一化、严格投影、两个 Transition 以及最后的扩散位置。此处 SGEMM 为诊断实现。

## 新增的站点启动与分配范围

[入口与内存专项记录](LX2.md)对照 12 月 16 日补充的方案。此前把并行新增的适配器排除在范围外。补充要求后，已有外部入口对新配置的依赖也纳入复核，保留实际有人调用的脚本。新入口与 VecOps 内部无需旧格式兼容。旧协议的职责限于输入解释、提交与回执转换。


## 第 1 项的独立控制

[修正本地残差后 64 项通过](../../build/completion-1215/contract/af3-grid-local-rounding-frozen-verified.log)。日志开头同时记录了冻结目录的 Grid Python 模块和应用原生扩展路径。对 x86 的严格 FP32 投影，[实现](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/strict_projection.py)与[原生入口](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/_StrictProjection.cpp)对接当前 Torch 的 CPU 数值提供方，[实权重复验](../../build/completion-1215/contract/af3-fp32-provider-eager-retest.log)单列。通用 SGEMM 的数学等价并不能保证高层模型对 B0 的逐位复现。

### 小形状入口

[2584589 脚本](../../build/completion-1215/language/stage1-lx-launch.sh)在 cn11202 的独占作业内交错运行 B0、候选、候选、B0。此版本尚未切换内存模板。各形状的四轮输出摘要一致，[日志末行](../../build/completion-1215/language/stage1-lx.log)汇总如下。单位为微秒，百分比为候选相对 B0 的耗时变化。完整入口和裸核分开计时，两者直接相减不能作为单一函数的归因。

| Q | 完整 B0 | 完整候选 | 差异 | 裸核 B0 | 裸核候选 | 差异 |
|---:|---:|---:|---:|---:|---:|---:|
| 31 | 498.77 | 904.64 | +81.37% | 129.31 | 161.09 | +24.58% |
| 67 | 620.29 | 1,014.80 | +63.60% | 198.43 | 200.50 | +1.04% |
| 640 | 9,050.29 | 8,839.99 | −2.32% | 8,357.85 | 7,731.80 | −7.49% |
| 1280 | 15,906.53 | 15,198.06 | −4.45% | 14,793.54 | 13,607.46 | −8.02% |

[2585109 分解尝试](../../build/completion-1215/language/stage1-lx-profile-all.log)在 B0 访问了新版才有的向量长度查询，未得到两版对照。


### 8j7f 预编译隔离对照

2584836 和 2584381 均独占 cn11308，按相同顺序从各自空目录启动两个输入。改动限于构建队列。[740aa 启动日志](../../build/completion-1215/contract/arm-formal/lowering-windows-2584836/740aa_4A5S/out/latest-dist.log)和 [8j7f 启动日志](../../build/completion-1215/contract/arm-formal/lowering-windows-2584836/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/out/latest-dist.log)保留 rank 前缀。

| 输入 | B0 预编译 | 改前 | 改后 | 改后最长 rank | 纯推理改前 → 改后 |
|---|---:|---:|---:|---:|---:|
| 740aa | 429.59 | 407.38 | 403.60 | 403.60 | 84.12 → 84.66 |
| 8j7f | 354.76 | 374.32 | 348.28 | 348.33 | 220.84 → 220.47 |

单位为秒。除显式标注最长 rank 外均取 rank 0。逐项复查两次作业各自 paired.json 的 before 和 after，B0 引用一致，两次诊断的输出 32/32 相同。和 B0 比，两个输入仍有 11 和 16 项差异。这轮验证队列对相同数值实现的作用，作业因 B0 数值检查失败退出。单轮 26.04 秒的预编译收益不足以外推到其他布局。

### x86 算子首轮

[HostServer](../../build/completion-1215/language/stage1-x86-vecops-pair/hostname) 68–71，取 [A](../../build/completion-1215/language/stage1-x86-vecops-pair/a-base/matmul.csv)、[B](../../build/completion-1215/language/stage1-x86-vecops-pair/b-candidate/matmul.csv)、[B](../../build/completion-1215/language/stage1-x86-vecops-pair/c-candidate/matmul.csv)、[A](../../build/completion-1215/language/stage1-x86-vecops-pair/d-base/matmul.csv) 的各版两次均值相除。Norm 先取进程内中位数。BF16 Matmul 35 × 53 × 257 静态/动态耗时 +5.54%/+5.11%，1 × 1152 × 896 为 +1.25%/−1.18%，256 立方为 +13.63%/+14.85%。对应方阵 C++ 控制 +6.32%/+3.62%。64 行宽 128、769 的 LayerNorm 为 +0.04%/+1.43%，Softmax 为 +0.52%/+2.60%。方阵两次同向，需复核。


### 后续复核

* [4r 编译分解](../../build/completion-1215/contract/arm-formal/lowering-windows-2584836/comparison.json)中，8j7f 关键 rank 由 0 变为 2，队列用时由 249.15 降到 223.72 秒。rank 0 自身完成只用 172.16 秒，之后仍等了 51.56 秒。以 rank 0 的工作时间推算整体节省会明显高估。
* [740aa 首次完整 x86 检查](../../build/completion-1215/language/x86-numeric-candidate/warm/740aa_4A5S/driver.log)在准备阶段暴露仅 eager 可用的严格投影。原生请求已被捕获，缺少可由图绑定的内存契约。改为单任务 KernelBuilder，在元数据阶段声明输入输出，不申请应用侧额外 scratch。[冻结树单文件差异](../../build/completion-1215/language/x86-numeric-recordable/changed-assets.diff)、[eager 工作区描述](../../build/completion-1215/contract/x86-strict-projection-recordable-retest.log)、[图捕获两项通过](../../build/completion-1215/contract/x86-strict-projection-captured.log)。该方案依赖 Torch 可提供相应 SGEMM 符号。数值结论仅适用于实测工具链与形状。


[仅变更为可记录投影后的双点结果](../../build/completion-1215/language/x86-numeric-recordable/fingerprints.json)逐项核查 before 与 after，740aa 和 8j7f 各有 16 项，字典完全相同。原始 CIF 整文件不同，逐字段复查十份 CIF 仅记录组名中的生成时间变化。[740aa](../../build/completion-1215/language/x86-numeric-recordable/warm/740aa_4A5S/driver.log)预编译 219.75、纯推理 178.19 秒，[8j7f](../../build/completion-1215/language/x86-numeric-recordable/warm/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/driver.log)分别为 189.91、415.21 秒。两点均有实际编译活动，目录名 warm 不代表纯热恢复。这一组仍用切换 HostPlan 以前的程序。

[2585213 配对拆解](../../build/completion-1215/language/lx-2585213-latest.log)在同一节点依次记录 Q67 入口 631.57、878.18、967.54、633.69 微秒。原生 205.55、204.61、214.80、218.23 微秒。仅绑定不执行计算为 198.51、362.25、371.02、197.19 微秒。不能把入口差异归给矩阵计算。候选单次原生向量读取约 0.7 微秒，包装后约 3 微秒。重点复查绑定身份、工厂引用校验和打包格式的重复构造。[v17 JIT 与 Dynamo 35 项](../../build/completion-1215/language/q67-x86-typed-v17-tests.log)通过。此前 API 16 的二进制和新 Python 混用会被明确拒绝，相关失败不计作性能样本。

[2585743](../../build/completion-1215/language/stage1-lx-sp-typed-v17-summary.json)用同一组形状交错测量，四个输出摘要保持一致。按 Q31、67、640、1280 顺序，入口差异为 +56.73%、+34.9%、+7.0%、−3.25%。Q67 的 619.28→835.68 微秒仍未达到 B0，裸核约 −4.2%。不同作业的绝对数值波动大，不跨节点相减估算某一改动的收益。x86 在同进程编译新旧方阵源码、共享头和编译器的[诊断对照](../../build/completion-1215/language/stage1-x86-vecops-pair/matmul-same-process/paired.csv)里静态和动态分别为 −24.03%/−17.56%。为适配当前 ABI，这一项对旧生成代码补入空捐赠声明，仅用于区分生成代码和运行环境。

### ARM 原生槽位复验

[2586793 的五种原生计划](../../build/completion-1215/contract/triangle-arm/native-final-2586793.verified.json)使用实际 SDK 的 256 字节工作线程对齐。前一次按 64 字节常量断言的探针不再作为判定依据。下表按每个活动线程同时存在的两个打包槽和一个累加槽合计。它们是本段同时活跃的容量，不能代替整个调用的 RSS、共享页或内存流量。

| peers | 通道 | 活跃线程 | 两个打包槽各自字节 | 累加槽字节 | 并发字节 |
|---:|---:|---:|---:|---:|---:|
| 8 | 128 | 32 | 1,638,400 | 409,600 | 117,964,800 |
| 8 | 144 | 36 | 1,638,400 | 409,600 | 132,710,400 |
| 8 | 127 | 31 | 1,638,400 | 409,600 | 114,278,400 |
| 4 | 128 | 32 | 819,200 | 409,600 | 65,536,000 |
| 4 | 125 | 29 | 819,200 | 409,600 | 59,392,000 |

[2586829 原生 C++ 验证](../../build/completion-1215/contract/triangle-arm/explicit-worker-alignment-2586829.log)由安装的 CMake 目标构建。[测试](../../build/completion-1215/contract/triangle-arm/ExplicitWorkerAlignment.cpp)把 33,000 字节的请求显式提高到 32,768 字节对齐，三个副本步长 65,536，实际偏移 0、65,536、131,072，总长 196,608。显式大对齐由单独的非整倍数请求验证，五个模型形状本身区分不了这些对齐选择。

### 本机首轮完整交错对照

[固定输入、命令与 SDK](../../build/completion-1215/language/x86-final-abba/README.md)按[实际顺序](../../build/completion-1215/language/x86-final-abba/measurements/order.tsv)在 CPU 0–55 独立启动进程。每个输入先 B0 冷再候选冷，再依次运行候选热与 B0 热。两个输入有独立根。这是采用受管池修正前的版本。下表将[原始汇总](../../build/completion-1215/language/x86-final-abba/measurements/summary.json)中 B0 和候选同阶段的数值配对，全部为秒。八个进程各自的 16 项指纹完全匹配参照，CIF 另查生成时间字段。

| 输入 | 轮次 | 准备 B0 → 候选 | 纯推理 B0 → 候选 | 其中扩散 B0 → 候选 | 端到端 B0 → 候选 |
|---|---|---:|---:|---:|---:|
| 740aa | 冷 | 205.69 → 210.65 | 172.70 → 198.51 | 46.939 → 68.822 | 517.80 → 570.74 |
| 740aa | 热 | 31.94 → 13.33 | 172.13 → 175.89 | 47.974 → 49.844 | 232.67 → 218.23 |
| 8j7f | 冷 | 211.35 → 211.12 | 411.73 → 409.72 | 81.408 → 83.834 | 767.92 → 786.13 |
| 8j7f | 热 | 30.75 → 13.85 | 398.71 → 402.13 | 78.231 → 81.128 | 460.72 → 448.25 |

热端到端分别减少 6.20% 和 2.71%，纯推理分别增加 2.18% 和 0.86%。8j7f 候选冷轮的 412.21 秒含 2.49 秒样本提取。740aa 候选冷轮单扩散就多用 21.88 秒，该阶段与其他本机测试有用核重叠，需保留这次观测并另作隔离复验。不能把全部差异直接归因于干扰，也不能用热恢复的收益抵销纯推理的变化。

### 隔离计时与 ARM 同节点控制

[本机再测的原始数据](../../build/completion-1215/language/x86-740aa-managed-abba/measurements/summary.json)覆盖修正自动受管池后的版本。此处在同一 CPU 0–55 上顺序运行，其他本轮编译和模型测试未同时运行。[进程采样](../../build/completion-1215/language/x86-740aa-managed-abba/measurements/inference-other-process-samples.json)仍有少量后台活动，不能断言任意时刻 56 核都无人干扰。该机实际受管候选只有 linux/pool[0]，没有借用。

| 740aa | 准备 B0 → 候选 | 推理 B0 → 候选 | 其中扩散 B0 → 候选 | 端到端 B0 → 候选 |
|---|---:|---:|---:|---:|
| 冷 | 205.28 → 207.46 | 172.53 → 175.04 | 47.330 → 49.535 | 516.85 → 542.43 |
| 热 | 30.02 → 13.38 | 170.60 → 175.82 | 45.863 → 50.470 | 228.29 → 217.75 |

首轮冷推理约 15% 的增加没有重现，仍有 1.45% 和 3.06% 的纯推理增幅。两轮扩散均更慢。四次完整运行的每份 16 项输出一致。4r 与 8r 的 ARM 测量使用与本机不同的硬件和部署，在下表单列。

| 920f-lx Flat，36 计算核每 rank | 旧作业 → 新作业 | 最大预编译秒 B0 → 候选 | 纯推理秒 B0 → 候选 | 指纹 |
|---|---|---:|---:|---:|
| cn11286，4r 740aa | 2587753 → 2587449 | 441.93 → 410.50 | 86.34 → 85.87 | 16/16 |
| cn11286，4r 8j7f | 2587753 → 2587449 | 404.44 → 362.13 | 218.77 → 215.05 | 16/16 |
| cn11307，8r 740aa | 2575760 → 2586844 | 374.85 → 359.33 | 59.90 → 59.08 | 16/16 |
| cn11307，8r 8j7f | 2575760 → 2586844 | 335.74 → 324.26 | 141.63 → 135.40 | 16/16 |

[4r 的逐 rank 对照与直接指纹](../../build/completion-1215/contract/arm-matrix/alternate-b0-control/matched-canonical-0440.json)使用同一台替代节点，先测新版本再回放 B0。原 cn11308 上，[2586843](../../build/completion-1215/contract/arm-matrix/flat-b0-4r-2586843-failure.log)与[2587448](../../build/completion-1215/contract/arm-matrix/flat-b0-4r-2587448-failure.log)都在 740aa 完成后无法为 8j7f 的 6,348,020,094 字节预留找到足够空间，未改变 local、增加区域或手动清理文件缓存。原主机历史 B0 和替代主机新版本不能相减归因。

8r 的 [740aa 基线](../../build/refactor-1215/evidence/b0/arm/runs/8-2575760/740aa_4A5S/console.log)和 [8j7f 基线](../../build/refactor-1215/evidence/b0/arm/runs/8-2575760/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/console.log)分别取 8 个 rank 预编译耗时的最大值，对应[同机候选](../../build/completion-1215/contract/arm-matrix/matched-status-0421-p2.raw.json)。旧报告两处使用 rank 0 的 374.01、334.63 秒，与这里的最大值有小幅差异。各组合先运行 740aa，再使用同根运行 8j7f。后者仍有新形状编译，与 8j7f 重复热恢复不同。

### x86 严格投影和回放线程

原来的 FP32 投影保留 oneMKL 的 SGEMM 数值路径。投影由一个执行者调用外部并行库，图把它放进常驻团队后，其他线程仍在等这个执行者返回。[同输入计时](../../build/completion-1215/language/x86-diffusion-latency/profile-summary.json)里，740aa 扩散的 199 行稳态 scan 从 B0 的 46.032 秒变为 48.899 秒。仅在诊断副本中拆分常驻执行区间，测到 46.954 秒，三份输出一致。这说明线程执行边界会影响耗时。一次绑定约 11 毫秒，不能解释这几秒的差异。

[KernelBuilder](../../include/vecops/execution/KernelPlan.h#L616)允许只需一个执行者、又会调起独立线程池的计划要求同步回放。[严格投影](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/_StrictProjection.cpp#L17)做此声明，原生计划检查活动宽度和嵌套执行条件，准备与重绑定仍使用已有接口。正常可驻留的算子继续由常驻团队执行。未增加 ABI 字段，也没有把实验用的额外视图带进生产。见 [24 个 C++ 测试](../../build/completion-1215/language/x86-diffusion-caller-plan/native-tests-final.log)、[两项 Torch 实际捕获](../../build/completion-1215/language/x86-diffusion-caller-plan/source-test.log)和 [37 项 JIT 回归](../../build/completion-1215/language/stage1-x86-final-sp-validation/full-jit-test.log)。

[本机 P3 与 P2 的文件摘要差异](../../build/completion-1215/language/x86-diffusion-caller-plan/changes-from-p2.json)包括 SDK 内 14 项和 AF3 内 6 项。原生库、扩展和安装目录单独构建，另外有绑定、图准备、数值访问与缓存相关变动。[P3 的 740aa 计时](../../build/completion-1215/language/x86-diffusion-caller-plan/verified-model.log)中稳态 scan 冷热为 46.385 和 46.820 秒，两轮各 16/16 与 B0 相同。避免将整包变动的全部差值归因于单个改动。

| 本机 P3，带 scan 计时 | 预编译秒 | 纯推理秒 | 199 行稳态秒 | 启动至退出秒 |
|---|---:|---:|---:|---:|
| [740aa 冷](../../build/completion-1215/language/x86-diffusion-caller-plan/verification/preheat/740aa_4A5S/driver.log) | 211.07 | 174.10 | 46.385 | 542.13 |
| [740aa 热](../../build/completion-1215/language/x86-diffusion-caller-plan/verification/warm/740aa_4A5S/driver.log) | 13.16 | 174.96 | 46.820 | 216.13 |
| [8j7f 冷](../../build/completion-1215/language/x86-diffusion-caller-plan/verification-8j7f/preheat/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/driver.log) | 222.14 | 402.04 | 78.249 | 784.60 |
| [8j7f 热](../../build/completion-1215/language/x86-diffusion-caller-plan/verification-8j7f/warm/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/driver.log) | 18.31 | 404.57 | 78.023 | 455.97 |

[8j7f 结果复核](../../build/completion-1215/language/x86-diffusion-caller-plan/verified-8j7f.log)也是两轮各 16/16。冷准备时另有七条轻量测试在 CPU110，纯推理期间无并行计时。四轮的预热包括新建工件。热轮通过新进程读回同根缓存。独立复核回放阶段可改善，并不表示 x86 全部推理时间都已回到 B0。

### Triangle 的工作区污染与算术参考

ARM 的一项测试曾把两种不同的 BF16 收缩实现直接按位比较。由此得出的失败混合了工作区是否受旧值影响与不同规约顺序的舍入差异。[2588768 控制实验](../../build/completion-1215/contract/arm-matrix/probes-live-0540.log)锁定输入、实例、绑定和算法，只把工作区初值从全零换为全 0xff。三组输入、两个方向逐位相同。前两组随机输入的 incoming 方向与 ATen 分别有 3 个和 2 个元素不同，ATen 本身与 FP64 参考也分别有 2 个和 1 个元素不同。

[修改后的测试](../../../af3-torchneo/tests/acceleration/test_triangle_channel_workspace_lifetime.py)保留两组随机输入，交错检查实例替换、输入只读、有限性和初值无关性。另外加入 1/16 的小整数倍，让所有乘积和部分和精确落在 FP32，再按 FP64 独立参考只舍入一次到 BF16，两个方向均逐位相同。这避免把某个后端的累加次序固化成通用契约。[同批 ARM 的内存选集](../../build/completion-1215/contract/arm-matrix/verification-progress-0542.log)为 258 项通过、1 条警告。沿用旧编译器适配层的失败未计入通过。

### 能否再减少一张 Triangle 整面

对非分片 [multiplication](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_triangle.py#L254)单独验证了以下改动。左、右投影按通道块读进独立的打包存储。当前块打包全部完成后，这一块左投影再无读者，收缩可以把结果写回这张私有整面。后续块只访问自己的通道区间。外部输入、输出及分布式 peer 缓冲的别名承诺保持原样。[实际生成的阶段顺序](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/r2/source-phase-order-0552.log#L53)可看到打包和收缩间的团队屏障。

[首个探针](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/terminal-r1-2588716.log)替换局部变量时生成重复前缀，未得到有效计时。修正后用独立的 [2588750](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/r2/terminal-or-near-0558.log)复测。下表使用准备后的原生需求，按各存储的生存区间求同时有效字节数的最大值。它不等于整模 RSS 或每个阶段都能省下的物理页。使用[同一驱动](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/r2/compare.py)，同一作业内交错执行旧实现、新实现、新实现、旧实现。

| B、序列长、通道 | 面板宽 | 峰值 B，旧 → 复用 | 结果 |
|---|---:|---:|---|
| 2、37、32 | 32 | 3,433,984 → 3,258,752 | 逐位一致 |
| 2、129、33，含转置和双尾 | 8 | 18,221,632 → 16,024,960 | 逐位一致 |
| 1、640、64 | 64 | 325,779,456 → 273,350,656 | 逐位一致 |
| 1、2560、128 | 16 | 5,477,367,808 → 3,799,646,208 | 逐位一致 |

2560 方阵减少 1,677,721,600 字节。原版两次为 1.284959、1.277635 秒，复用后为 1.346211、1.336002 秒，均值慢 4.67%。因此本次启动整模验证仍用三面版本。即使节约一面，另外两面及其他算子的同尺寸工作槽仍然存在，不能按减少的字节量推算原本失败的模型就能运行。

### ARM 代表算子，独占同机 ABBA

[作业 2587908](../../build/completion-1215/language/stage1-lx-final-vecops-2587908/results/paired-summary.json)使用 cn11282，B0 与独立的 sdk-memory-qualified-r2 按旧、新、新、旧顺序运行，计时窗口无编译。这里比较同一 DSL 入口在两份代码之间的时间，单位为微秒。未用后续 P3 的严格投影同步回放声明。每个形状都是抽样，不能代表完整 Matmul 目录。

| BF16 矩阵乘或归一化 | 规格 | B0 | 候选 | 变化 |
|---|---|---:|---:|---:|
| 35×53×17 | Const | 1.344 | 1.356 | +0.89% |
| 35×53×17 | Dynamic | 2.135 | 2.137 | +0.08% |
| 1×1152×896 | Const | 623.33 | 621.22 | −0.34% |
| 1×1152×896 | Dynamic | 526.09 | 536.78 | +2.03% |
| 256³ | Const | 378.41 | 380.35 | +0.51% |
| 256³ | Dynamic | 401.63 | 405.92 | +1.07% |
| LayerNorm | 64×128 | 63.47 | 61.92 | −2.44% |
| LayerNorm | 64×769 | 89.45 | 86.58 | −3.21% |
| Softmax | 64×128 | 67.05 | 65.75 | −1.93% |
| Softmax | 64×769 | 112.51 | 117.98 | +4.86% |

769 宽 Softmax 的两轮 B0 相差约 5.4%，同轮独立 C++ 测量也增加 2.65%。这一点有增幅，但凭这一轮不能证明有稳定的 4.86% 代码回退。x86 的 BF16 尾部矩阵 K=257，和此处 ARM K=17 是不同测点。

### 补齐应用侧旧性能 TODO

对照[原始编号 49、50、51、59、61](../audit-20261215/TODO.md#L84)，使用[形状和执行入口说明](../../build/completion-1215/language/x86-audit-operator-pairs/README.md)。96 行 MSA 对应 768 桶的 8 分片，每片使用 1024 MSA 深度。OuterProductMean 保留完整的 768 桶。B0 已把旧 back_pack 合进发回各 peer 的收缩，故测试真实的融合发送端和接收解包端。Q/F 使用实际步长，同时区分标准配置和显式打开的路径。

[核授权完整的配对结果](../../build/completion-1215/language/x86-audit-operator-pairs/production-summary.txt)包含 13 组，每组均通过跨版本逐位核对。两次配对的百分比直接列出，避免把一次系统波动误报成持续退化。逐样本与形状见[测量数据](../../build/completion-1215/language/x86-audit-operator-pairs/production-granted/summary.json)。

| x86 实际入口 | 第一对 | 第二对 |
|---|---:|---:|
| MSA 96 行，投影 | −0.87% | −1.84% |
| MSA 96 行，消费 | −2.16% | +0.37% |
| OuterProductMean | −1.59% | −0.71% |
| 64 通道 outgoing 发送 | +107.40% | +2.41% |
| 64 通道 outgoing 尾块 | +5.72% | +9.65% |
| 64 通道 incoming 发送 | +0.25% | +1.07% |
| 64 通道 incoming 尾块 | −38.79% | +2.46% |
| 64 通道接收解包 | +4.78% | +0.27% |
| 64 通道接收解包尾块 | +10.90% | +16.40% |
| 128 通道前向打包 | +0.84% | +0.04% |
| 128 通道前向打包尾块 | +17.76% | +14.57% |
| Q/F 标准配置 ATen | −0.70% | −1.12% |
| Q/F 显式原生 | −3.84% | +10.83% |

前向打包尾块由 221.04 到 258.05 微秒，接收解包尾块由 225.97 到 256.90 微秒。对应的 [front](../../build/completion-1215/language/x86-audit-operator-pairs/front-tail-generated.diff) 与 [back](../../build/completion-1215/language/x86-audit-operator-pairs/back-unpack-tail-generated.diff) 的核函数源码不变，需继续分离其公共包装、绑定、计划执行和机器码。旧注释里手写与 DSL 的百分比无法用本表替代，此处同一生产入口按 B0 与候选比较。

### 小形状 Q67 的剩余差异

[分项诊断与生产入口交错对照](../../build/completion-1215/language/q67-ready-diagnostic.md)确认共享 K/V、Tensor 视图和绑定检查需要分别核对。当前调用通过[统一入口](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_bindings.py#L40)把张量元数据交给 JIT 工厂。普通 CPU 张量按类型、设备、布局、梯度、推理状态、dtype、形状和步长匹配最近一次专门化，不持有原张量。会话、工厂依赖与线程向量状态独立检查。不能用输出算子的动态 schema 替代工厂的精确选择条件，否则可能把另一规格错误派给可接受宽形状的算子。

[2588145](../../build/completion-1215/language/q67-ready-diagnostic.md)每组 96 个样本，Q31、67、640、1280 相对 B0 改变 −2.62%、+12.15%、+2.97%、−1.17%。其中 Q67 从 524.53 到 588.27 微秒。[2589319](../../build/completion-1215/language/stage1-lx-q67-binding-breakdown-2589319/stdout.log)确认全命中。Q67 正常运行 601.29 微秒，加细分计时后为 638.89 微秒。仪表化绑定 153.08 微秒内，Tensor 元数据 50.77、工厂观察 35.64、类型键 13.71、VL/SVL 8.31、已编译状态验证 6.57，其余约 37.91 微秒含计时本身与查表。测量增加的部分不可再当作正常入口的开销。

[2588692 的隔离 CPython 对照](../../build/completion-1215/language/stage1-lx-q67-native-guard-2588692/stdout.log)把引用和 getter 扫描同时挪至扩展后，Q67 从 589.89 到 567.73 微秒，仍高于 B0。没有为这一步额外维护一种独立扩展或第二套检查规则。

### 同一物理位置重测后采用左投影复用

[2589116 的默认分配](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/r2/warm-sides/final-2589116/summary.json)按同一输入、输出地址，随机轮换 A/A、原版对左复用、原版对右复用，每种做 8 组 ABBA 或 BAAB。重复原版的比值中位数变化 −0.077%，左、右复用分别慢 2.64%、6.69%。检查发现三个版本的工作区同时存活，承诺分散到三个 Linux 内存池。输入输出都在 N0，不能代表中间工作区也在 N0。将三个实例的独立工作区全部强制放进单池时，第一份之后的默认工作区不再能同时容纳，该次没有有效耗时。

[2589394 的同址测量](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/r2/warm-sides/same-pool/same-slab/selected/final-2589394/summary.json)改用已有原生计划的外部缓冲绑定，三种计算顺序复用同一份 N0 存储。为控制物理位置，试验特意按最大版本承诺 5,477,367,808 字节，观测实际驻留 5,472,649,216 字节。该控制实验用于比较耗时，节省量另由各自的实际计划计算。每个测量组共 4 次执行，顺序交替，各组单独计算同组时间比值。见[真实 NUMA 与逐样本计时](../../build/completion-1215/contract/arm-matrix/triangle-plane-reuse/r2/warm-sides/same-pool/same-slab/selected/final-2589394/results.jsonl)。

| 相对原版 | 8 组中位数变化 | 最小到最大 |
|---|---:|---:|
| 原版 A/A | −0.037% | −0.256% 到 +0.205% |
| 覆盖左投影 | −0.284% | −0.424% 到 −0.063% |
| 覆盖右投影 | −0.027% | −0.328% 到 +0.246% |

控制工作区位置后，未重现先前的稳定增时。初次测量没有相同的物理位置回执，故不能反推初次 4.67% 的每个来源。三种输出逐位相同，左复用少一张整面且没有额外拷贝或用户开关。选用这一种实现。固定 N0 和三版本共用存储只属于计时控制，生产分配仍由实际规划决定。

### P3 本机正式热启动交错测量

[执行顺序](../../build/completion-1215/language/x86-product-hot-abba/measurements.RXjy8e/order.tsv)为每个输入独立 B0、P3、P3、B0。使用 CPU 0–55 和各版本可读的预热工件，关闭诊断 trace。表内为各版本两个独立进程的均值，秒。[逐次数据](../../build/completion-1215/language/x86-product-hot-abba/measurements.RXjy8e/summary.json)包括最大阶段、输出校验及模板状态。

| 1r 输入 | 预编译 B0 → P3 | 纯推理 B0 → P3 | 扩散 B0 → P3 | 启动到退出 B0 → P3 |
|---|---:|---:|---:|---:|
| 740aa | 31.36 → 13.54 | 170.63 → 172.64，+1.18% | 46.27 → 48.10，+3.96% | 229.73 → 214.15，−6.78% |
| 8j7f | 45.91 → 16.53 | 400.56 → 401.74，+0.29% | 79.07 → 80.31，+1.57% | 478.15 → 449.92，−5.90% |

8 次运行各有 16 个输出指纹匹配对应 B0。两份工件均未重编原生库。B0 两个输入各次重建了 4 个区域模板，P3 各次都是 4 个模板命中、没有区域模板重写。[740aa](../../build/completion-1215/language/x86-product-hot-abba/measurements.RXjy8e/740aa_4A5S/candidate-cache.diff) 与 [8j7f](../../build/completion-1215/language/x86-product-hot-abba/measurements.RXjy8e/8j7f_a_289_b_289_c_289_d_289_e_20_1176_data/candidate-cache.diff) 的缓存树各多出一份独立的内存布局记录。旧版按原有行为实测，没有临时修复旧模板命中。两点端到端均更快。740aa 两次扩散都比 B0 慢，8j7f 的纯推理增量低于同基线两轮的差值，尚不足以判定全模型每个阶段都无回退。

### 两面复用的可回归契约

[本机和目标机共用的测试](../../../af3-torchneo/tests/acceleration/test_triangle_channel_workspace_lifetime.py#L142)只对实际同时存活的全局字节设上界。它用公开的 packed_size 和实际对齐计算两侧打包容量，容许后续实现继续减少或合并缓冲。测试换输入、在工作区填充 NaN，并核查输入没有被覆盖。独立数学对照另行执行。与硬编码缓冲名、固定缓冲个数或指定 ISA 的断言相比，这个条件直接约束真实峰值。

[ARM 正反对照](../../build/completion-1215/contract/arm-production-p4-capacity/TRIANGLE.md)在 2589580 跑完 P4 两个正例，实测峰值 574,144 字节。旧版测试的编译在该短作业中被截断。只对未完成的负例续测 2589708，P3 实际需要 661,760 字节，因此在相同上界失败。x86 AMX 使用相同测试得到 656,064 字节，不能跨架构直接套用 ARM 的字节数。[两个大输入的未通过项](MATRIX.md#降低-triangle-峰值后的容量复验)另列。

### ARM C++ 计时中的工作区所有权

上一节原始文件也包含独立 C++ 入口。256³ C++ 每次乘法约 44,749 微秒，64×128 Softmax 每次约 102,163 微秒，单独查看这两项会高估计算代价。Matmul 在一次 native 调用内创建一次 owning Workspace，重复两次后除以 2。Softmax 在每个样本内使用 400 次创建自有工作区的入口。[2589882 的独立验证](../../build/completion-1215/language/stage1-lx-workspace-boundary/standalone/r3/status-0734.txt)固定在 cn11283，SVE 与 SVL 均为 64 字节，表内每格先 B0 后候选，单位为微秒。此处 Matmul 按两次一起计。三个测量分别运行，受动态分配时间波动影响，不能相加减求内核时间。

| 同一调用边界 | 创建工作区并执行 | 仅创建工作区 | 调用方已持有工作区 |
|---|---:|---:|---:|
| Softmax 64×128 | 94,428 → 92,814 | 94,096 → 93,185 | 7.33 → 8.57 |
| 256³ Matmul 连续两次 | 94,541 → 93,315 | 93,651 → 92,670 | 167.48 → 159.91 |

两版都有约百毫秒的分配开销。原 one-shot 数据只能代表包含该生命周期的调用，两者与 DSL 计时的比值不能用于内核排名。复用后的 Softmax 本次增加约 1.24 微秒，应与包括分配的耗时分开看。没有引入进程级常驻池。

### P4 两面版本的 ARM 整模

[候选清单](../../build/completion-1215/contract/arm-production-p4-model-verification/submit.log)为 `4b25923392e9063d17efe0454b6d8155fdcad65d505b477624d17eb02c5277af`。同 P4 容量测试的[生产文件对照](../../build/completion-1215/contract/arm-production-p4-model-verification/product-comparison-0711.log)另存。两个作业独立空根，分别在同一作业中先跑 740aa 再跑 8j7f。原始 B0 参照为同机 2587753 和 2575760。8j7f 有以前一个输入未见过的请求，不能算零编译热轮。[完整汇总](../../build/completion-1215/contract/arm-production-p4-model-verification/p4-matched-0737.summary.json)中四份输出各 16/16 相同。时间单位为秒。

| 作业和主机 | 输入 | 最大预编译 B0 → P4 | 纯推理 B0 → P4 | P4 端到端 | P4 编译数 |
|---|---|---:|---:|---:|---:|
| 2589778 cn11286 4r | 740aa | 441.93 → 431.41 | 86.34 → 86.38 | 804.36 | 370 |
| 2589778 cn11286 4r | 8j7f | 404.44 → 359.02 | 218.77 → 220.31 | 777.43 | 176 |
| 2589779 cn11307 8r | 740aa | 374.85 → 362.06 | 59.90 → 59.00 | 717.72 | 368 |
| 2589779 cn11307 8r | 8j7f | 335.74 → 350.14 | 141.63 → 138.13 | 694.24 | 184 |

8r 8j7f 最大预编译较 B0 增加 14.40 秒，较 P2 增加 25.88 秒。[两版逐 rank 队列](../../build/completion-1215/contract/arm-production-p4-model-verification/precompile-study/queue-critical-summary.txt)中 P2、P4 的请求与未命中数相同，合计都是 184 个编译命令、89 个生成任务。共享编译队列进入时间为 84.65 → 85.73 秒，全组编译就绪为 266.58 → 290.76 秒。P2 最后完成的是 rank 6 从 208.13 秒开始的 4 个任务，耗时 58.44 秒。P4 最后完成的是 rank 0 在 230.02 秒开始的 5 个任务，耗时 60.75 秒，rank 7 在这一轮等待编译共识达 88.74 秒。图准备的起点推迟 25.40 秒，耗时本身 32.98 → 32.78 秒。能确认本次尾批完成较晚，不能仅由一次动态分派判定三面和两面算法各自的编译代价。

### P4 本机 1r 冷热

[源清单与测量说明](../../build/completion-1215/language/x86-product-p4/README.md)和[实际测量](../../build/completion-1215/language/x86-product-p4/measurements.Lek7Ay/summary.json)逐个输入建立独立空缓存，再由新进程恢复。与 P3 使用同一原生 SDK，应用侧更改为两面 Triangle 及对应文件摘要。

| 1r 输入 | 冷／热预编译秒 | 冷／热推理秒 | 冷／热端到端秒 | B0 输出 |
|---|---:|---:|---:|---:|
| 740aa | 206.25 / 13.19 | 172.63 / 174.22 | 535.44 / 215.16 | 两轮均 16/16 |
| 8j7f | 210.50 / 13.71 | 404.28 / 402.82 | 776.17 / 448.32 | 两轮均 16/16 |

两个热进程均为 4 个图模板命中，区域模板 0 写，原生编译 0 次。各自产生一份此前未写入的内存布局记录，动态库清单不变。相对 P3 两轮热测均值，P4 单次纯推理变化约 +0.92% 与 +0.27%。相对 B0 热 ABBA 均值，分别为 +2.10% 与 +0.56%，端到端分别为 −6.34% 与 −6.24%。不同时间窗口的单次值不单独作为稳定回退或无回退证明。

### x86 尾部矩阵乘的根因与修复

35×53×257 BF16 在原生 prepared replay 仍有稳定增时。同一 CPU71 的采样中，超过 98% 周期在生成核内。给原编译命令加行表后，两份可执行段各自逐字节未变。热指令落在 B 面板的尾部写入，然而两版该段源码一致。[保留循环只互换工作区声明的反例](../../build/completion-1215/language/stage1-x86-matmul-aa-control/direct/ablation/measurements.hXFdN3/summary.json)中，旧循环换新声明变慢，新循环换旧声明恢复。17 个原生槽中仅两个物理容量放大，分别 24,576 → 36,864 和 18,432 → 27,648 字节，合计多 21,504 字节。

[容量求界](../../python/vecops/language/_compiler/backends/cpu/workspace.py#L112)先确认实际执行映像中的 [cache_info](../../src/CacheInfo.cpp#L200) 是一次初始化的固定值。若可用更紧的循环界但需要运行时算术检查，只有同时存在独立、安全的结构上界时，才在检查通过后取两者较小值。检查失败走安全上界，无法证明时保留原保守处理。对可能随执行模式变化的向量宽度没有放宽。没有写入特定 L1、L2 容量或某个矩阵尺寸。

[修复后原生复验](../../build/completion-1215/language/x86-workspace-tight-bound/x86.GNOGgV/summary.json)的 17 槽与 B0 逐项一致，所有输出逐位一致。下表为与上一版的时间变化，顺序互换，负数更快。

| 每次执行的重复数 | 第一组 | 反序组 |
|---:|---:|---:|
| 1 | −9.01% | −8.38% |
| 2 | −10.23% | −9.28% |
| 41 | −12.28% | −12.39% |

相对原始 B0 为 −2.24% 到 +0.42%。[实际运行日志](../../build/completion-1215/language/x86-workspace-tight-bound/x86-driver.log)保留旧工件在新实现的严格只读模式下被拒绝的记录。新生成并发布后，同一目录恢复成功，旧动态库内容未被覆盖。11 项边界测试覆盖空维度、零除、溢出、未激活路径与原向量模式约束。前述 P4 模型冻结早于此修复，单项结果不能倒填至 P4。

### 统一 Torch 元数据检查

最终使用一个 [Torch 适配器](../../python/vecops/_torch_bridge.cpp)随原有 libvecops_torch_rt 发布。已有的 C 注册接口还是 v5，Python 元数据入口单独标记 v1。按需构建切换到 torch-runtime-v2，包含当前解释器的 SOABI 和头文件内容。已安装组件从回执确认支持，缺少新入口的旧版要重新安装。新 [构建](../../python/vecops/_torch_bridge_build.py)首次需要当前解释器开发头和 libtorch_python。没有第二份独立动态库，未给纯原生使用者增加 Torch 初始化要求。

[调用选择](../../python/vecops/_schema_bridge.py#L501)只在已加载的适配器上获取检查器。尚未加载时执行普通绑定，不缓存一次缺件判断。原型中与 allocator 混放的实现及重复 Python 匹配器均未保留。Tensor 输入通过 Torch 类型转换后只保存精确类型和元数据，比较尺寸、步长、设备、布局、dtype、梯度和 inference 状态。组合参数仍交给工厂检查，实际执行仍经 Torch dispatcher，普通张量子类和追踪不会被误判为相同的 eager 张量。

[ARM 2590093 的安装与按需回执](../../build/completion-1215/contract/torch-metadata-guard/arm-receipts/)和 [x86 联合验证](../../build/completion-1215/contract/torch-metadata-guard/x86-combined.log)均涵盖已装组件、按需构建、真实算子与原生图，两种形态均由独立进程只读恢复。验证禁止启动编译子进程，缓存树前后摘要不变。[自动化用例](../../build/completion-1215/contract/torch-metadata-guard/automation/receipts/)覆盖拒绝旧回执与缺件行为。[ARM 2590067](../../build/completion-1215/language/x86-workspace-tight-bound/extended-proof/evidence/stdout.log)还通过 8 条工作区边界检查。

[第一次联合比较](../../build/completion-1215/contract/torch-metadata-guard/combined/compare-eager.py)仅替换了定义模块中的函数。JIT 已直接导入之前的函数引用，故两边实际上都在用原生检查。2590153 的计时只作 A/A，对应正确性和只读结果保留。[修正后的 2590471](../../build/completion-1215/contract/torch-metadata-guard/combined/paired-qualified-current.log)在计时前对每个形状验证两条路径各创建一次、命中三次，分别返回 Python function 与原生 builtin。去掉计数探针再预热和计时，12 对中 Q31 从 509.64 到 464.11 微秒，成对变化中位数 −8.81%，Q67 从 595.96 到 566.07 微秒，成对中位数 −6.54%。本项选择基于同一运行时、同一批输入上的 A/B。不能把这里的数与不同时间的原始 B0 当成同轮配对。

[本机三版本六进程热测](../../build/completion-1215/language/x86-joint-sdk/operators.G7Ck6j/summary.json)固定同一组实际输入和输出。单位为微秒。公开调用包含工厂和包装，已绑定调用已选定算子，两者分开计时。

| 输入 | B0 公开 | P4 公开 | 联合公开 | 联合相对 B0 | 已绑定 B0 → 联合 |
|---|---:|---:|---:|---:|---:|
| Q67 | 87.08 | 105.30 | 92.45 | +6.16% | 33.67 → 40.36 |
| 前向打包尾块 | 144.03 | 182.53 | 161.06 | +11.83% | 123.06 → 118.91 |
| 返回解包尾块 | 141.03 | 166.76 | 156.84 | +11.21% | 128.55 → 123.55 |

三项输出逐位相同。与 P4 比分别缩短 12.21%、11.76%、5.95%，相对 B0 仍有差距。两项尾块在已绑定入口更快，残差集中于框架前置工作。Q67 的 [P4 与联合版机器码摘要](../../build/completion-1215/language/x86-joint-sdk/operators.G7Ck6j/q67-code/text.sha256)相同，不能直接把已绑定耗时的变化解释为核生成改变。

## P5 源码与测试清点

和 21:14 的[起点](../../build/completion-1215/acceptance/start/)对照，按同一份清点程序复核[开发树清单](../../build/completion-1215/acceptance/final/)和[文件差异](../../build/completion-1215/acceptance/final/changed.tsv)，汇总见[原始输出](../../build/completion-1215/acceptance/final-summary.log)。这包括并行加入工作树的外部入口与用户报告，不能直接作为本次独立贡献的行数。

| 静态量 | VecOps 前 → 后 | AF3 前 → 后 |
|---|---:|---:|
| Git 索引和未忽略新文件 | 1,745 → 1,765 | 727 → 705 |
| test_ 函数定义 | 2,672 → 2,738 | 753 → 731 |
| 生产目录 TODO / FIXME | 30 → 0 | 27 → 4 |
| 测试显式导入 VecOps 内部名 | 1,464 → 1,524 | 120 → 4 |
| 测试直接设置 Torch 线程数 | 28 → 23 | 55 → 50 |
| 测试直接设置 FP32 matmul 策略 | 10 → 1 | 20 → 13 |
| 测试调用 inspect.getsource | 1 → 0 | 1 → 0 |

[九个测试文件间的符号导入](../../build/completion-1215/acceptance/start/test-import.tsv)已消除。原生 runtime、编译器、故障注入和迁入的白盒测试仍会检查内部边界，VecOps 自身测试的私有导入没有下降。将所有内部检查删除会丢失对旧工件、错误分支、回收时机和实际生成需求的直接证据。上述统计不代表覆盖率，也没有把多次变更后的子集复测加成一个完整套件数字。

[应用边界核对](../../build/completion-1215/contract/af3-remaining-test-boundaries/REVIEW.md)和 [2590140 的 4 项复验](../../build/completion-1215/contract/af3-remaining-test-boundaries/receipts/test-2590140.out)用真实 tiny DSL 工件、实际 lease 和预算退款替换假注册及内部清理次数断言。[剩余四处](../../build/completion-1215/acceptance/final/private.tsv)专门禁止准备期数值回放、放置后额外复制和模板命中后再次执行 pointwise 或 donation 规划。应用工具目录等的私有引用从 22 降到 6，来自五个待确认的实验文件中的 Python 部分及一个独立的历史复现。[反向文字命中](../../build/completion-1215/acceptance/final/reverse.tsv)为注释和 docstring。

[四条剩余性能注释](../../build/completion-1215/acceptance/final/todos.tsv)分别涉及 MSA 投影、OuterProductMean、Q/F 拷贝和前向打包。前文已对当前生产路径补测。注释中的数字来自其他历史实现，不能靠本轮新旧入口比较证明它们全部失效。旧返回打包入口已融合，按实际收缩与解包链路复测。

[新增文件复核清单](../../build/completion-1215/acceptance/final/review.tsv)有 21 条位于 AF3 的旧入口快照、旧配置、报告或数据文件。它们相对起点新增，未擅自重签外部冻结输入或补写用户文档的权属。VecOps 新源文件、测试以及迁入的 7 项署名记录已核对，原许可证保留在 [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md) 和 [LICENSES](../../LICENSES/) 中。AF3 当前 30 个带 MIT 标记的源文件与[其清单](../../../af3-torchneo/THIRD_PARTY_NOTICES.md)摘要一致。两个仓库 git diff --check 无输出。

## 交付包与独立复查

[完整 CMake 配置](../../build/completion-1215/language/x86-joint-sdk/cmake-receipt.ZgPNJf/configure.log)启用通信、allocator 和 Torch 运行库，MPI 关闭。[标准安装规则](../../build/completion-1215/language/x86-joint-sdk/verify-combined-cmake-receipt.log)声明两个动态库及 runtime.json，生成的 11 项与实测 P5 组合回执全部相同。用户按正常构建路线生成，无需手工改配置。未把此处的配置验证写成重新构建全部依赖的额外性能结果。

[独立的 740aa 扩散诊断](../../build/completion-1215/language/x86-joint-sdk/scan-only/measurements.fAiZb2/summary.json)保留 13 个常驻区间相同的尺寸序列。B0 → P5 的 199 行 scan 为 47.397 → 46.918 秒，整个扩散阶段为 48.403 → 48.129 秒，输出相同。这个对照没有重现正式测量中的增时。保留两组记录，最终表仍采用无诊断的完整进程。

### Q67 的两种计时边界

[原生 C++ 正反序对照](../../build/completion-1215/language/x86-joint-sdk/q67-native/measurements.lE0Aq0/summary.json)在同一进程、同一运行库上加载 B0、P4、P5 的生成库。9 份输入输出底层数据相同，投影权重按各版真实 ABI 分别取 [1,1024] 和 [1024] 视图。首次回放前填入干扰值，结果与 Torch 逐位相同。1 个工作线程时两种顺序分别为 41.00 → 41.01 和 40.28 → 41.28 微秒。6 个工作线程为 36.13 → 86.65 和 35.89 → 86.76 微秒。P4、P5 之间两个次序相差均不足 1 微秒。

[B0 生成代码](../../build/completion-1215/language/x86-joint-sdk/operators.G7Ck6j/q67-code/base.cpp#L16625)的两段网格共享工作线程。[P5 生成代码](../../build/completion-1215/language/x86-joint-sdk/operators.G7Ck6j/q67-code/joint.cpp#L13755)在两段之间判断投影权重与输出的别名并按条件建立快照，网格由两次调用分别提交。6 线程工作区从 46 槽 725,056 B 增至 50 槽 745,536 B。不能把快照准备当作每次均发生了拷贝，也不能将独立原生计时的倍率套用到公开入口。正式比较仍为 87.08 → 92.45 微秒（+6.16%）。

### 在任何输出写入前拒绝打包权重重叠

在[同一版 SDK 的三个对照](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/summary.json)中，分别保留 P5、[提前构造权重视图](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/placement.diff)及[提前声明既有的不重叠要求](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/guard.diff)。[矩阵配方](../../python/vecops/language/_compiler/backends/cpu/recipes.py#L194)本有外部 packed 输入和矩阵输出不得重叠的要求。[SP 实现](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_diffusion_attention.py#L328)采用与该文件 self_attention 相同的入口断言。没有扩大对普通输入的限制，也没有为 Q67 加特例。

| 6 线程，本机 CPU 0–5 | 公开调用，微秒 | 预绑定 Torch，微秒 | 两个网格 | O/Y 非法重叠，拒绝前无写入 |
|---|---:|---:|---|---:|
| P5 | 89.16 | 39.13 | 分两次提交 | 0/24 |
| 仅提前构造视图 | 87.73 | 35.11 | 共享普通线程组 | 0/24 |
| P6 入口断言 | 85.75 | 36.10 | 可借用常驻线程组 | 24/24 |

三版合法输入结果逐位相同，包括同一存储中互不相交的视图。拒绝测试分为同起点、向前和向后局部重叠，每种 8 次。旧实现会拒绝全部三种重叠，但可能在报告失败前写入其他块。新实现失败时整个底层存储不变。[公开封装](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/diffusion_attention.py#L349)主动新建输出，重叠用显式绑定入口构造。普通输入 Z 与输出局部错位时，早先一次 P5 探针出现位型偏差，后续未复现。同一网格内不同任务的写入覆盖对方读区不符合 [T.grid 独立访问约定](../Python.md#L945)，这些诊断不建立任意错位重叠都安全的新承诺。

[正序](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/guarded.6.ab.tsv)及[反序](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/guarded.6.ba.tsv)的同进程 C++ 预绑定回放，P5 → P6 分别为 85.23 → 33.96、86.36 → 35.25 微秒。6 线程工作区回到 46 槽、725,056 B。[工作区明细](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/guarded.6.ab.native-plan.tsv)对应正常执行计划。表中三组计时用于对照调度方式，与前面 P5 的六进程测量分开记录。

[直接比较 B0 和 P6](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/production-abba.5UELAF/summary.json)采用四个独立进程，每个使用相同的 6 个 CPU，按 B0、P6、P6、B0 的顺序执行。公开调用 87.070 → 89.607 微秒，增加 **2.91%**。预绑定 Torch 33.624 → 33.377 微秒，缩短 0.73%。四个输出指纹相同，均未重新编译。不同进程组合的绝对时间有波动，正式的基线差距采用这次与 B0 同轮的数值。P5 与 P6 的测量说明提前检查有益，不能用其 85.75 微秒与另一轮的 B0 直接判定提速。

### P6 源码与测试清点

[生产文件比对和调用路径](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/production-and-routing.txt)确认唯一区别在 SP 的入口。两个本机 1r 模型实际生成的注意力使用 self_attention 和 cross_attention_indexed，未调用 sp_attention。DP 的分支同样不调用这个函数。保留各自真实的 P5 标签，SP2 在 P6 [单独重新验收](MATRIX.md#p6-的-sp2-复验)。

[新增回归](../../../af3-torchneo/tests/acceleration/test_diffusion_parallel_kernels.py#L179)通过能够显式提供输出的接口检查同一存储上的三种视图。先验证相邻而不重叠的结果，再填入干扰值，确认同起点与局部重叠都拒绝且整块存储不变。[本机验证](../../build/completion-1215/language/x86-joint-sdk/q67-view-placement.dcNvzM/targeted-regression.lnj3vW/final-pytest.xml)通过。相对上面的 P5 清点，AF3 多一个测试定义，合计 732 个，私有 VecOps 导入保持 4 个。仅生产文件、MIT 清单与测试文件的摘要变化。VecOps 仅变更本次验收文档并新增可筛选页面。[开发树复核](../../build/completion-1215/acceptance/p6-summary.log)与[文件记录](../../build/completion-1215/acceptance/p6/)记载源和测试的内容摘要。
