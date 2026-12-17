<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# DSL 循环域与运行时检查审计

## 根因复核

- **恒空内层循环。** 改动前，SME 64 B 和 AMX 均为 `serial(i, min(i, cap))` 生成越界检查。分别求取 `start` 与 `stop` 的端点丢失了 `stop ≤ start`。
- **floor-div 作用域。** 改动前，`i + (j + cap)//2` 的预检引用硬件 owner 内才声明的 `i`。推导跳过内层商，先消去外层变量。代入依赖外层变量的内层上界时，又引入了 `i`。起始工作树已能处理 `(2*i+j)//2+1`。
- **AF3 尾块。** 分别编译执行 `check-ragged-index-old.cpp` 与 `check-ragged-index-candidate.cpp`。旧版第 35 个任务上界 2720，实际长度 2707，36 个任务中 1 个误报。局部修正版 0 个误报。混合不可同时到达的尾起点和长度扩大了地址范围。Grid 提供任务执行域，误报出自任务内的硬件预检。
- **Scratch。** 起始工作树已将 `T.alloc((i+j//2+1,))` 降成容量 4。新增同一关系由支配分支建立的用例。旧 scratch 另建全 kernel 作用域表，可能丢失分支条件或使用未来定义，容量也可能重复推导。
- **切片后索引。** 旧版接受 `A[2:4][2]`，因为它投影到合法的 backing 坐标 `A[4]`。标量选轴丢失了父切片的下标范围。
- **Strided SME。** 旧版用 backing 轴跨度检查 word。float32 在 SVL 64 B 时，`A[:31:2]` 和 `A[:32:2]` 均为 16 个逻辑元素，`A[:33:2]` 为 17 个元素。指令契约限制逻辑元素数。

空域、floor-div 与尾块共享关系和作用域信息丢失的问题。Scratch 另有词法推导入口重复的问题。切片选轴和 strided SME 各有一个独立的坐标契约问题。

## 检查边界

- `ScopedGeometry` 提供程序点定义和支配条件。`IterationConstraints` 表示词法有序的整数域。端点代入由内向外，保留外层参数。对正除数的 floor/ceil，使用单位增量上下界判断单调性。被消去的坐标不能出现在返回的端点中。
- 可证空域时消去访问义务。能静态证明的比较在编译期结束。动态充分条件可以认证整个域。充分条件无法认证时，在硬件 owner 外沿原始词法控制流检查实际可达的元数据。循环声明支配后备路径中的引用。合成条件只有在可安全求值时才提前发射。
- 硬件访问记录父切片的逻辑下标和 backing tensor 的地址投影。SME word 以逻辑长度计。AMX tile、机器 stride 和布局仍按各自的指令契约检查。
- Grid 的入口只读取到该点已确定的量。逻辑 tile 下标可用词法证明消去断言。普通张量的显式标量坐标由调用方保证。由载荷决定的 gather/scatter 下标在实际读取点按 active mask 检查。
- Grid 的 worker 数允许由已支配的纯元数据声明算出。`where` 等算式即使对仿射分析不透明，仍可沿声明点核验其依赖。AF3 `pack_linear_b` 的 worker 数属于这种用法。作用域终检可重验 Grid 计划，生成代码只消费同一个计划。
- 容量计划提供 scratch 描述器和存储复用使用的上界。形状有效性无法证明时，在使用点保留容量检查。同一发射作用域内，共享相同物理前缀的 packed 解码和别名快照只校验一次。独立的支配作用域各自建立承诺。

## 适用范围

模型覆盖嵌套整数域、仿射算式、正整数除法、可判单调的 `min/max` 和可表示的分支收紧。非线性关系、动态模约束及不规则步长可使端点保守。硬件使用精确可达路径处理未证义务，scratch 可取有证明的容量余量，多维预留仍取各维上界的乘积。无法给出只依赖入口元数据的容量时，编译拒绝物化分配。容量推导只把字节需求交给现有的工作区选池路径。

删除了 SME recipe 中只为辅助旧预检而增加的 `_fringe_coordinate` 裁剪。对固定 SVL 64 B 的动态 BF16 matmul，移除这层裁剪的版本通过 6 个尾块与空轴元数据探针。诊断 lowering 在保留裁剪时生成 476,764 字节，移除后生成 371,538 字节。两次单轮 lowering 分别为 10.37 和 7.01 秒。这些数据覆盖元数据和源码生成。 [尾块探针](../build/relational-constraints/no-fringe-metadata.log) · [源码统计](../build/relational-constraints/no-fringe-cost.log)

## 配对硬件矩阵

| 用例 | x86 AMX 结果 | 检查数 | 预检中的循环局部量 |
|---|---|---|---|
| 恒空域，cap 为 3/4/5/9/16 | 全部通过 | 0 | 无 |
| 未证空域，cap 为 0 或 1 | 0 通过，1 越界拒绝 | 1 | 后备路径的两层循环在预检内声明 |
| `i + (j + cap)//2` | 0/3/16 通过，−1/32 越界拒绝 | 1 | 后备路径的两层循环在预检内声明 |
| `(2*i+j)//2+1` | 通过 | 0 | 无 |
| `A[i+1]`，`i<16` | 以 `hardware view index is outside its tensor` 拒绝 | 1 | 后备路径的一层循环在预检内声明 |
| `A[2:4][pos]` | 0/1 通过，−1/2/5 越界拒绝 | 1 | 无 |
| Grid 768/767/0 行 | 逐元素匹配 | 0 | 无 |
| 相关 alloc 容量 | 循环和等价分支都得到 `checked_shape({4})` | 1 次容量请求，0 次循环内 `require` | 无 |

最终冻结的 x86 合并矩阵为 106 通过、4 项仅原生 SME 的跳过。另有 95 项硬件回归、51 项 workspace 相关回归、8 项 Grid/packed 相关回归通过。实际 AF3 `pack_linear_b` 源码在 AVX-512 和 SME 均能生成 resident Grid。 [合并矩阵](../build/relational-constraints/x86-v4-matrix.log) · [实际打包源码探针](../build/relational-constraints/pack-linear-lowering.csv) · [硬件回归](../build/relational-constraints/hardware-regression-v2-x86.log) · [workspace 回归](../build/workspace-relations-final.log)

SME 布局源代码和元数据回归 23 项通过。旧测试把字符串传给私有的 dtype 对象参数，独立 HEAD 快照也会在 `.itemsize` 处报错。测试夹具现按生产调用传入 `DType`。 [SME 布局回归](../build/relational-constraints/sme-layout-source.log)

920f-lx 作业 2466316 在 `cn11238` 使用原生 SME，VL 和 SVL 均为 64 B。36 项全部通过，包括相同的硬件、Grid、向量、packed 与 workspace 用例。前六行硬件用例与 x86 的结果、检查数、后备循环数一致。两个目标都用生成结构测试确认快速条件无 owner 内局部量。 [ARM 矩阵](../build/relational-constraints/arm-2466316/relational-arm-v2-2466316.out)

从该作业留存的 ARM native `kernel.cpp` 核对，关系循环和等价分支各生成一次 `checked_shape(std::int64_t{4})`，循环内 `.require` 均为 0。

| SME `float32` 输入切片 | ARM 原生结果 | 生成检查数 | 预检中的循环局部量 |
|---|---|---|---|
| `n=16, step=1` | 逐元素匹配 | 0 | 无 |
| `n=31, step=2` | 逐元素匹配 | 0 | 无 |
| `n=32, step=2` | 逐元素匹配 | 0 | 无 |
| `n=33, step=2` | 17 个元素超过 16 lane，按契约拒绝 | 1 | 无 |

## 算子性能

本机以 `/usr/bin/g++ -O3 -march=sapphirerapids` 构建 `add`、`tail`、`sum`、`stride` 的两个版本，固定 CPU 15，单进程交替顺序采样。每个形状 17 对样本，每个样本 10,000 次调用。逐元素校验含全空输入。16 个有时序样本的用例，候选/对照几何均值为 0.994，范围 0.920–1.008。4 个对应内核的 `.text` 完全相同，个别时序差异无法归因于生成指令。四个翻译单元编译墙钟合计 10.56/10.49 秒。单次 Python lowering 合计 114.6/110.8 毫秒，包含各自在进程内的初始化开销。 [执行 CSV](../build/relational-constraints/x86-kernel.csv) · [编译 CSV](../build/relational-constraints/x86-compile.csv)

`cn11238` 同一个独占作业用 Clang 23.1.7、`-O3 -march=armv9.2-a+sve2+sme+sme-fa64+bf16 -msve-vector-bits=512` 构建并配对运行同四个算子。16 组几何均值 0.9994，范围 0.9944–1.0017，输出逐元素相同。4 个对应内核的 `.text` 完全相同。四个翻译单元墙钟合计 58.53/59.62 秒，用户态 CPU 合计 45.22/45.25 秒，系统态合计 9.06/9.09 秒。约 1.09 秒变化集中在墙钟与 CPU 时间的差额。 [执行 CSV](../build/relational-constraints/arm-2466316/relational-arm-2466316-kernel.csv) · [编译 CSV](../build/relational-constraints/arm-2466316/arm-compile-times.csv)

## 740aa 整模验证

使用 `740aa_4A5S`、bucket 768、8 rank，每 rank 36 个计算线程和 1 个通信线程，NUMA 顺序 `[0,4,1,5,2,6,3,7]`。`num_recycles=1` 执行两轮 Evoformer，5 个 Diffusion 样本各 3 步。HBM Flat 使用现有 `hbm-die.toml`，按 rank 本地候选配置，无 HBM/DDR 交织。单 kernel 编译启动器的墙钟预算为 2400 秒。

- `cn11207` 对照 2466338 在 Clang 23 的 AArch64 指令选择阶段崩溃。修正 `where` worker 数准入前的候选 2466340 在 AF3 `pack_linear_b` 的 Grid 降低阶段失败。准入回归通过后，后续候选使用了新快照。
- BiSheng 5.0 的对照 2466979 和候选 2466980 都到达权重发布，rank 0 在 SDK 的 `prepare_byte_rows` 字节拷贝中段错误。BiSheng 5.2 的对照 2467151 复现同一发布阶段错误。
- 对后续隔离试跑，在测试观察器中用同步 `Tensor.copy_` 复制权重发布的原有字节范围。对照和候选使用同一个观察器。
- `cn11238` 的隔离对照 2467744 完成权重发布和后续 native 编译，图准备在本地 HBM 预留失败。rank 7 需要 14,155,776 B，规划器采样剩余 2,112,856,064 B、待兑现预留 2,106,515,456 B。另有 rank 0 报告预算快照过期。该尝试未到达整模 forward。
- `cn11207` 的隔离对照 2468738 复用了已成功构建的 native 库。在图元数据绑定时，rank 6 调用同一个 SDK 字节行拷贝适配器并段错误。随后提交的 2469176/2469177 在 `cn11205` 用同一个测试观察器隔离准备阶段的 Python 字节行拷贝入口，继续使用相同的 rank 本地 HBM 放置配置。该隔离下的准备耗时应按隔离条件解释。
- `cn11205` 的图回放对照 2469176 和候选 2469177 均在进入 forward 后于 native graph replay 的 `run_tensors` 中段错误。另在 `cn11236` 的 2469617/2469618 关闭 AF3 的 Evoformer/Diffusion 图捕获及图内存复用，以既有 eager VecOps 路径运行同一输入和步数。 [图回放对照日志](../build/relational-constraints/relational-control-byte-rows-2469176/console.log) · [图回放候选日志](../build/relational-constraints/relational-candidate-byte-rows-2469177/console.log)
- eager 对照 2469617 和候选 2469618 均在全部 8 rank 完成两轮 Evoformer。逐 rank 的两轮耗时相加后取最大值，对照 91.846 秒、候选 89.012 秒。两者随后都在 Diffusion 原子条件的 `linear_packed` native Torch 调用中段错误，均未写出完整的样本或排名。这个配对只支持已完成的 Evoformer 阶段计时。其余两次图回放候选中，2467745 进入 Confidence 后段错误，2468739 在图准备阶段遇到过期预算快照。 [Evoformer 逐 rank 记录](../build/relational-constraints/eager-evoformer-phases.json) · [eager 对照日志](../build/relational-constraints/relational-control-eager-2469617/console.log) · [eager 候选日志](../build/relational-constraints/relational-candidate-eager-2469618/console.log)

**整模验收未通过。** 对照和候选均没有完整的五个样本输出，无法做整模正确性比对。最终两套配对的原始命令、NUMA 拓扑、编译器版本和日志与上述链接同目录。矩阵和四个算子的配对性能有独立的原生执行证据。
