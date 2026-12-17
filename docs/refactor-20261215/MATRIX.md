<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# 920f-lx 完整冷、热运行

[核心重构](COMPLETION.md) · [内存与启动](LX2.md) · [历史工况](../../../af3-torchneo/docs/20261214_lx2_startup/REPORT.md) · [原始参数和计时](../../../af3-torchneo/docs/20261214_lx2_startup/results.json) · [历史指纹](../../../af3-torchneo/docs/20261214_lx2_startup/output-digests.json)

## 结果速查

[最新的 P6 复验](#p6-的-sp2-复验)中，740aa 8r SP2 的冷 / 热端到端为 Flat 721.97 / 242.86 秒，Cache 724.03 / 239.94 秒。Cache 的模型完成后比对脚本失败，保留原调度结果，另行复核通过。两条 [1AON 显式借用对照](#1aon-的显式借用对照)均在冷轮到限。以下 34 条按正式 P2 的原版本统计。

[打开可筛选成绩表](matrix.html)。在本机浏览器按输入、模式、结果筛选，也可以按冷启动、热启动和热轮纯推理排序。两张 P6 卡片单列，表内的 34 条记录均来自 P2。

按[终态回执](../../build/completion-1215/contract/arm-matrix/matrix-status-0713-p2-final.signoff.json)核对，正式清单 P2 的 34 个作业全部结束。详见[逐项速度表](#正式-34-组逐项结果)、[可导入表格的 TSV](../../build/completion-1215/acceptance/p2/timings.tsv)和[每个作业的主机、执行和指纹](../../build/completion-1215/acceptance/p2/receipts.json)。后面的对照单列版本和作业号，原表保留首次结果。

| 模式 | 冷热均完成 | 容量拒绝 | SDMA 中止 | 4 小时终止 |
|---|---:|---:|---:|---:|
| Flat | 9 | 5 | 1 | 2 |
| Cache | 5 | 12 | 0 | 0 |
| 合计 | 14 | 17 | 1 | 2 |

14 组冷、热输出分别都有 16/16 指纹相同，热轮编译命令均为零。可作 Flat 与 Cache 同布局比较的四对冷轮输出也均相同。按每组的冷耗时除以热耗时计算，端到端比值中位数 1.84，范围 1.39–3.20，预编译中位数 7.05，纯推理中位数 0.994。恢复缓存的主要收益来自启动准备。冷热相同不能证明与历史版本也一致。两组 740aa SP2 在 P2 与历史只有 4/16 相同，修复后[两种模式的 P3](#修正后的-740aa-sp2-生产版对照)均恢复到 16/16。

下表列同一输入、同一模式中端到端最快的完整正式记录，单位为秒。各项仅测一次，不能把几秒的差距推广到其他节点。1AON 在默认权限下没有完整速度。

| 模式与输入 | 冷轮最短 | 热轮最短 |
|---|---|---|
| Flat 740aa | 8r DP，708.62 | 8r DP，236.65 |
| Cache 740aa | 8r SP2，725.20 | 8r DP，234.26 |
| Flat T1044 | 8+8 SP4，1178.51 | 8+8 SP4，638.75 |
| Cache T1044 | 16r SP4，1366.29 | 16r SP4，834.13 |
| Flat DMD | 8+8 SP4，1996.05 | 8+8 SP4，1432.98 |

Flat [DMD 8r SP2](../../build/completion-1215/contract/arm-matrix/long-terminal/2586950/scheduler.json) 和 [1AON 16r SP4](../../build/completion-1215/contract/arm-matrix/long-terminal/2586953/scheduler.json) 各在作业开始 14,400 秒时由 Donau 触发终止。分别在 07:07:40 和 07:12:22 到限，进程收到终止信号，调度退出码 11003，进程退出码 143。表内调度墙钟的 14,410 和 14,413 秒包含信号处理和回收时间。两组都没有完整冷轮，也没有开始热轮。未重新提交这两个超时配置。

## 口径

12 月 16 日追加实机验证，扩大了前一版验收的测试范围。每种内存模式分别 3 + 5 + 5 + 4 = 17 组。Flat 和 Cache 合计 34 组，完成一组需冷启动和热恢复各一次完整推理。不同布局可以并发，在同一分配内按顺序运行冷和热两轮。单个作业硬上限 14,400 秒，含两轮及作业内的准备和检查。调度等待另计。冷轮超时时，热轮标为未执行。不得把提前失败、残缺的前向或仅到准备完成的耗时算作完整热轮。

| 输入 | 桶 | Seed | 单机 | 双机，每台的 rank 数 |
|---|---:|---:|---|---|
| 740aa_4A5S | 768 | 1 | 4r DP+PP、8r DP、8r SP2 | — |
| T1044_data | 2560 | 42 | 8r DP、8r SP2、16r SP4 | 4+4 SP2、8+8 SP4 |
| DMD_P11532_3685aa_data | 4096 | 42 | 8r SP2、8r SP4、16r SP4 | 4+4 SP2、8+8 SP4 |
| 1AON_GroEL14_5120tokens | 5120 | 1 | 8r SP2、8r SP4、16r SP4 | 8+8 SP4 |

1AON 对应历史 5120 tokens 的截取输入。本报告中的“完整”指按该输入跑完特征处理、模型与写出阶段，不外推到整个未截取的复合物。

每次 10 次 recycle、5 个样本、每样本 200 步。按[原并行约定](../../../af3-torchneo/docs/20261211_920f-lx_audit/REPORT.md)及历史实际调用数，4r DP+PP 使用 migrate，单样本每步在一个 rank 上计算，五条轨迹在四个执行者之间迁移。历史 4r 各 250 步。8r DP 的五个执行者各 200 步，另三者不承担扩散步。SP2 和 SP4 的扩散成员累计分别为 2,000 和 4,000 个 rank 步，单机和双机均须核对组员。样本数、步数、rank 数及串并行口径不可互换。

历史完整热轮只有上述 740aa 的三个布局。2026-12-14 的其他输入仅记录到进入热轮前向，不能拿这些数比较本轮完整时间。旧 Flat 1AON 8r SP2 和 SP4 的无借用版本在准入阶段失败。旧显式借用 SP2（2565590）在 33,287 秒后仍未完成，SP4（2560833）冷端到端 15,938.57 秒。两者均已超出本轮允许的时间，所以必须单列本轮终态、进度和是否发生借用。

[输入来源与 SHA-256](../../build/completion-1215/language/lx-matrix-input-and-baselines.md)含历史执行参数。[远端摘要](../../build/completion-1215/language/lx-matrix-remote-input.sha256)与本机逐项匹配。候选[提交脚本](../../build/completion-1215/contract/arm-matrix/submit_matrix.py)按[参数表](../../build/completion-1215/contract/arm-matrix/cases.tsv)生成独占作业。[运行器](../../build/completion-1215/contract/arm-matrix/run_pair.sh)为每个作业创建单独根目录，检验应用、SDK 和输入文件，分开记录两次命令、资源与输出。另有两项 Flat 历史控制，按 B0 从 740aa 到 8j7f 顺序运行，供旧基线比较，不能拿其中的 8j7f 作为独立空缓存测试。

## 运行与复核

[冻结配置说明](../../build/completion-1215/contract/arm-matrix/PROVENANCE.md)列出工具链和两个配置摘要。远端根为 `/eapp_test_02/youxin-vecops-lx-matrix-final-20261216`，首次发布矩阵的候选清单摘要为 `0c9abb59106e1b983f8b2e50eeb797a775d5b54461c843896345dd4391ce70b4`。共用 SDK 由 2586118 构建。每个作业 36 核计算加 1 核通信乘以本机 rank 数，跨机用 PMIx。在[单机及先行双机](../../build/completion-1215/contract/arm-matrix/second-wave-initial-submission.log)和[后续双机](../../build/completion-1215/contract/arm-matrix/third-wave-dual-submission.log)中按配置去重得到 34 个独立作业号，12 单机加 5 双机各两套。提交记录的 already-submitted 表示重用同一作业号。后续失败的补运行另计。

### 为什么要区分调度状态与模型结果

[先行两组逐 rank 日志](../../build/completion-1215/contract/arm-matrix/cold-rank-diffusion-rows.log)中，8r DP 的 0、1、3、4、6 各有 200 步，2、5、7 在交接阶段完成自己的工作，没有进入 [Diffusion 调用](../../../af3-torchneo/src/alphafold3/model/model.py#L436)。首版验收要求每个 rank 都提供扩散统计，误判了后面三者。不能把任意缺行都当 0 步。已封存运行保留原退出码，在独立目录 `/eapp_test_02/youxin-vecops-lx-matrix-validation-r2-20261216/reports` 读回各 rank 的交接、实际阶段、成功退出和输出。[先行组独立结果](../../build/completion-1215/contract/arm-matrix/pilot-model-results-0238.log)中 2586322 和 2586323 的冷热均成功完成，冷热各 16 项指纹一致，冷轮记录 368 个编译命令，热轮均为 0。调度器仍显示原验收程序失败，未重新标为成功。

[固定参照 4r 2586324](../../build/completion-1215/contract/arm-matrix/first-cold-failure-0231.log)在 cn11308 的 rank 0 申请 2,514,215,294 字节框架预算，DDR0 只剩 808,198,144 字节可用，未放置 1,706,017,150 字节。此例精确绑定单个普通节点，不能把其他域的余量记在该节点。保留原拒绝，同布局另选有足够余量的节点复验。

[独立复核的同根证据](../../build/completion-1215/contract/arm-matrix/matrix-status-0240-reconciled-v2.json)还区分了登录节点和计算节点。两次计算前后，同一作业在计算节点上比较目录的设备号和 inode，通过后才生成两轮对照文件。登录节点看到同一路径的设备号 70，计算节点为 64。分别核实两次作业目录 inode 为 18014507000433281 和 108086499570671233，缓存目录独立，比较文件内的前后指纹与各轮输出一致。[复核方法](../../build/completion-1215/contract/arm-matrix/reconcile_matrix.py)保留了设备号差异。仅从“零次编译”不能确定两轮使用同一目录。

### 初版的适用范围

按[封存的初版终态](../../build/completion-1215/contract/arm-matrix/matrix-status-0527-p1-final.raw.json)，34 组有 38 次提交，其中两种模式的 740aa 8r DP 各有两次额外尝试。每次均限时 14,400 秒，调度成功 4 次，失败 34 次。[调度原表](../../build/completion-1215/acceptance/p1-final/timings.tsv)按每组最后一次提交列出。[加入两个 DP 的独立复核](../../build/completion-1215/acceptance/p1-reconciled/timings.tsv)时按作业号和目录匹配，仅补入模型回执，6 组 740aa 的冷热均完整。两个版本之间不拼接冷轮与热轮。

在初版 2586322 和 2586323 中，Flat 与 Cache 的冷／热端到端分别为 768.34／241.73 和 718.15／227.85 秒。两种模式均与历史同布局冷轮 16 项一致，模式之间也一致。只比较这两次实际运行，不能推出 Cache 使推理更快，后者两轮的纯推理用时均较长。更重要的是，初版缩小了自动受管的候选池，[LX2 复核](LX2.md#普通分配与受管-storage-的差别)说明其影响。后续候选需另计。

[受管分配复验](../../build/completion-1215/contract/arm-matrix/managed-pool-proof-submit.log)另建根 `/eapp_test_02/youxin-vecops-lx-matrix-managed-20261216`，清单 SHA-256 为 `bb37d03d2a698e47e40ee4f26343662bf20314741f571065056e0d1bd812ec90`。首组 2586764 与 2586324 同为 cn11308、4r、严格 local、无区域外借用。[额外空闲 rank 验证](../../build/completion-1215/contract/arm-matrix/managed-first-progress-0257.log)在 cn11305 完成，作业 2586605。两步均由 rank 0 计算，rank 1 在未进入扩散计算时写出空组、组宽零、两种步数均为零且未计算 conditioning。此项只测试记录语义，未计入模型时长表。

[两份清单对照和原始命令](../../build/completion-1215/contract/arm-matrix/p2-frozen-delta-and-first-command.log)中生产文件差异为 AF3 的 scripts/cli/runtime.py、model/model.py 和 VecOps 的 memory/placement.py、memory/torch.py。四个文件和作业脚本 run_pair.sh、验收脚本 validate_phase.py 的本机 SHA-256 均逐项核对。两版未更换原生扩展。[第二版完整提交](../../build/completion-1215/contract/arm-matrix/managed-full-matrix-submission.log)按[03:10 状态](../../build/completion-1215/contract/arm-matrix/matrix-status-0310-p2.raw.json)去重确认为 34 个独立作业，34 个 -T 均为 14,400 秒。2586764 冷热均跑完，分别为 792.29、254.24 秒，370 和 0 个编译命令。冷热同机、同组、同缓存，16/16 指纹相同。

### SP2 历史差异核对

初版 2586404 的 740aa 8r SP2 与 2026-12-14 的同一布局只匹配 4/16 项。但[本次 SP2 输出](../../build/completion-1215/contract/arm-matrix/historical-740aa-shape-diff-2586936/old-sp2-vs-p1-sp2.json)的 16 个摘要与[B0 的 DP 输出](../../build/completion-1215/contract/arm-matrix/historical-740aa-shape-diff-2586936/b0-dp-vs-old-dp.json)完全相同。历史 DP 和 B0 DP 本就一致，[历史两布局间的差异](../../build/completion-1215/contract/arm-matrix/historical-740aa-shape-diff-2586936/old-dp-vs-old-sp2.json)可以逐项解释两版 SP2 输出的距离。这个结果还不能说明是哪一处算子改变了舍入。

[八份可执行图](../../build/completion-1215/contract/arm-matrix/p1-sp2-2586404-native-receipt.json)中已有分片投影和注意力，Q 为 [1,16,384,48]，KV 为 [2,1,16,768,48]。图中保存的两个去噪迭代样本共 48 个 sp_projection、48 个 sp_attention，每个样本还有 25 对发布与等待。循环记录为 200 次。实际执行的八个 rank 组成相邻的四个二元组，每个 rank 计算 250 步，组内只由一方计逻辑步。该组按 SP2 计时。

[差异测量](../../build/completion-1215/contract/arm-matrix/compare_historical_outputs.py)按原样本号逐一对齐。每份均双向匹配 6,062/6,062 个原子与 740/740 个 token，无离群点剔除，五者排名均未变。数值为原始新旧 SP2 对照。

| 样本 | 未对齐全原子 RMSD Å | 对齐全原子 RMSD Å | pLDDT 最大绝对差 | PAE 最大绝对差 Å | 旧／新排名 |
|---:|---:|---:|---:|---:|---|
| 0 | 0.10545 | 0.02257 | 3.10 | 5.3 | 5／5 |
| 1 | 0.06464 | 0.06374 | 1.60 | 4.1 | 2／2 |
| 2 | 0.20032 | 0.08332 | 1.02 | 6.6 | 4／4 |
| 3 | 0.03148 | 0.01884 | 1.41 | 5.3 | 1／1 |
| 4 | 0.06518 | 0.06228 | 1.84 | 5.1 | 3／3 |

#### 触发算法变化的条件

直接对照 shared K/V 与按查询块处理时有两个变量。预打包改变读取方式，还改变了是否需要在工作区预算中计入局部副本。[库内的选择条件](../../python/vecops/language/_library/attention.py#L578)与[两份实际生成的 C++](../../build/completion-1215/contract/arm-matrix/sp2-generated-budget-inequalities.log)都按 L2 的四分之一作预算。作业 2587568 在 cn11305 实测 L2 为 786,432 字节，未用回退值，系统也报告 768 KiB。32 行查询的每个键需要 32 × (4 + 2 × 2) = 256 字节，两个维度均为 48 的 BF16 局部副本另需 192 字节。768 个键对应 196,608 与 344,064 字节。共享后恰好等于阈值，选择 materialized，直读选择 streaming。

[2587265](../../build/completion-1215/contract/arm-matrix/sp2-ablation-2587265-numerics.log)的旧源码可能经过 editable 安装，该次只用于定位。[2587568 重新隔离后的同算法对照](../../build/completion-1215/contract/arm-matrix/failures-and-controlled-0411.log#L52)已核对实际旧 DSL 路径和摘要。冻结历史、当前 streaming 直读、当前 streaming 预打包三者逐位一致。当前 materialized 两种存储方式也逐位一致。固定预打包只改变算法，两片原始注意力输出分别有 115,173 和 115,179 个元素变化，每片 294,912 个元素。完整残差输出分别有 2,097 和 2,117 个元素变化，最大绝对差 0.015625。此处的差异来自规约与舍入路径改变，不能解释为共享缓冲覆盖或打包损坏。

<!-- FORMAL-MATRIX-BEGIN -->
## 正式 34 组逐项结果

截至北京时间 2026-12-16 07:13，按[调度与模型原始记录](../../build/completion-1215/contract/arm-matrix/matrix-status-0713-p2-final.raw.json)复核。14 组 SUCCEEDED，20 组 FAILED。有完整冷轮 14 次、热轮 14 次。

以下仅列清单 bb37d0 的正式作业。所有时间为秒。每格先冷后热。端到端为各自 worker 启动命令的墙钟时间，准备取所有 rank 的最大值，推理为模型记录的纯前向，不含提取与写出。作业用时另含作业环境和检查。缺失项用 —，未执行的热轮没有耗时。编译数按 rank 日志加总，指纹列为同一配置冷热相同项数。双机按每台 rank 数加和，4r DP+PP 与 8r DP 的分工见表首说明。

[逐项 TSV](../../build/completion-1215/acceptance/p2/timings.tsv)和[指纹、步数、主机与目录](../../build/completion-1215/acceptance/p2/receipts.json)由[复核程序](../../build/completion-1215/acceptance/matrix-evidence.py)生成。历史一致列只比较可找到的同名同布局文件。历史报告未提供这一布局时保留空白。

### Flat 模式

| 输入与并行 | 作业 | 状态 | 作业秒 | 端到端 | 预编译 | 推理 | 编译数 | 指纹 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 740aa 4r DP+PP | 2586764 | 成功 | 1083 | 792.29 / 254.24 | 414.99 / 48.86 | 88.01 / 84.90 | 370 / 0 | 16/16 |
| 740aa 8r DP | 2586958 | 成功 | 983 | 708.62 / 236.65 | 349.95 / 42.29 | 60.23 / 60.53 | 368 / 0 | 16/16 |
| 740aa 8r SP2 | 2586959 | 成功 | 1024 | 740.35 / 250.27 | 371.01 / 51.55 | 68.64 / 69.06 | 374 / 0 | 16/16 |
| T1044 8r DP | 2586960 | 成功 | 2234 | 1359.71 / 835.30 | 371.74 / 53.79 | 625.38 / 629.44 | 376 / 0 | 16/16 |
| T1044 8r SP2 | 2586961 | 成功 | 2188 | 1332.67 / 817.68 | 390.52 / 59.07 | 593.70 / 597.43 | 382 / 0 | 16/16 |
| T1044 4+4 SP2 | 2586842 | 成功 | 2554 | 1624.90 / 888.24 | 627.24 / 80.68 | 609.41 / 611.06 | 384 / 0 | 16/16 |
| T1044 16r SP4 | 2586962 | 失败 | 826 | — / — | — / — | — / — | — / — | — |
| T1044 8+8 SP4 | 2586973 | 成功 | 1856 | 1178.51 / 638.75 | 424.76 / 79.57 | 394.49 / 394.51 | 388 / 0 | 16/16 |
| DMD 8r SP2 | 2586950 | 失败，4h 超时终止 | 14410 | — / — | — / — | — / — | — / — | — |
| DMD 8r SP4 | 2586963 | 失败 | 792 | — / — | — / — | — / — | — / — | — |
| DMD 16r SP4 | 2586951 | 成功 | 3795 | 2186.05 / 1562.21 | 483.90 / 93.94 | 1200.99 / 1202.66 | 380 / 0 | 16/16 |
| DMD 4+4 SP2 | 2586976 | 失败 | 830 | — / — | — / — | — / — | — / — | — |
| DMD 8+8 SP4 | 2586977 | 成功 | 3471 | 1996.05 / 1432.98 | 451.60 / 80.01 | 1098.22 / 1105.82 | 382 / 0 | 16/16 |
| 1AON 8r SP2 | 2586952 | 失败 | 905 | — / — | — / — | — / — | — / — | — |
| 1AON 8r SP4 | 2586964 | 失败 | 901 | — / — | — / — | — / — | — / — | — |
| 1AON 16r SP4 | 2586953 | 失败，4h 超时终止 | 14413 | — / — | — / — | — / — | — / — | — |
| 1AON 8+8 SP4 | 2586978 | 失败 | 834 | — / — | — / — | — / — | — / — | — |

### Cache 模式

| 输入与并行 | 作业 | 状态 | 作业秒 | 端到端 | 预编译 | 推理 | 编译数 | 指纹 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 740aa 4r DP+PP | 2586965 | 成功 | 1104 | 796.14 / 270.25 | 397.16 / 45.52 | 105.25 / 105.02 | 370 / 0 | 16/16 |
| 740aa 8r DP | 2586966 | 成功 | 1022 | 748.64 / 234.26 | 393.47 / 43.15 | 64.81 / 66.66 | 368 / 0 | 16/16 |
| 740aa 8r SP2 | 2586967 | 成功 | 1010 | 725.20 / 245.84 | 356.05 / 45.57 | 74.46 / 75.64 | 374 / 0 | 16/16 |
| T1044 8r DP | 2586968 | 失败 | 684 | — / — | — / — | — / — | — / — | — |
| T1044 8r SP2 | 2586969 | 失败 | 686 | — / — | — / — | — / — | — / — | — |
| T1044 4+4 SP2 | 2586841 | 失败 | 802 | — / — | — / — | — / — | — / — | — |
| T1044 16r SP4 | 2586970 | 成功 | 2239 | 1366.29 / 834.13 | 396.12 / 65.82 | 598.82 / 594.78 | 386 / 0 | 16/16 |
| T1044 8+8 SP4 | 2586979 | 成功 | 2643 | 1546.85 / 1054.05 | 411.95 / 115.00 | 730.85 / 736.90 | 388 / 0 | 16/16 |
| DMD 8r SP2 | 2586954 | 失败 | 801 | — / — | — / — | — / — | — / — | — |
| DMD 8r SP4 | 2586971 | 失败 | 827 | — / — | — / — | — / — | — / — | — |
| DMD 16r SP4 | 2586955 | 失败 | 790 | — / — | — / — | — / — | — / — | — |
| DMD 4+4 SP2 | 2586980 | 失败 | 886 | — / — | — / — | — / — | — / — | — |
| DMD 8+8 SP4 | 2586981 | 失败 | 910 | — / — | — / — | — / — | — / — | — |
| 1AON 8r SP2 | 2586956 | 失败 | 872 | — / — | — / — | — / — | — / — | — |
| 1AON 8r SP4 | 2586972 | 失败 | 896 | — / — | — / — | — / — | — / — | — |
| 1AON 16r SP4 | 2586957 | 失败 | 842 | — / — | — / — | — / — | — / — | — |
| 1AON 8+8 SP4 | 2586982 | 失败 | 875 | — / — | — / — | — / — | — / — | — |
<!-- FORMAL-MATRIX-END -->

## 如何解读没有速度的配置

无法组成完整冷热对时保留已完成的一轮，不用调度时长冒充模型时间。下表是首批失败在当次已批准的候选池上出现的缺口。单位 GB 为十进制，区间是各个有具体错误的 rank 报告值。它们可能引用相同的物理可用空间，不可相加。原作业没有在出错瞬间同时保存每个域的 MemFree、可回收文件页、水位和全部共享账本。故这些值只能说明当次预算不足，不能推断机器物理容量上限。

| 配置与作业 | 准入所需 GB | 未放置 GB | 失败位置 |
|---|---:|---:|---|
| Flat DMD 8r SP4 2586963 | 8.419 | 4.223–4.440 | 框架待兑现预留 |
| Flat 1AON 8r SP2 2586952 | 13.132 | 10.315–10.334 | 框架待兑现预留 |
| Flat 1AON 8r SP4 2586964 | 13.132 | 3.213–3.283 | 框架待兑现预留 |
| Cache T1044 8r DP 2586968 | 6.917 | 0.487 | 框架待兑现预留 |
| Cache T1044 8r SP2 2586969 | 6.582 | 1.190 | 框架待兑现预留 |
| Cache DMD 8r SP2 2586954 | 8.419 | 0.079–0.247 | 框架待兑现预留 |
| Cache DMD 16r SP4 2586955 | 6.235 | 4.120 | 框架待兑现预留 |
| Cache DMD 8r SP4 2586971 | 2.146–2.150 | 0.375–0.548 | 框架待兑现预留 |
| Cache 1AON 8r SP2 2586956 | 2.687–2.688 | 1.449–1.490 | 框架待兑现预留 |
| Cache 1AON 16r SP4 2586957 | 6.595 | 3.872 | 框架待兑现预留 |

来自[16r 和早期 Cache](../../build/completion-1215/contract/arm-matrix/failures-0418-exact.log)、[Flat 1AON SP2](../../build/completion-1215/contract/arm-matrix/first-p2-1aon-2586952-0325.log)、[Flat 1AON SP4](../../build/completion-1215/contract/arm-matrix/controls-0507.log)及[其余单机日志](../../build/completion-1215/contract/arm-matrix/failures-and-diagnostic-0512-precise.log)。首轮的普通与受管池混淆已在本版修正。这里的缺口发生在修正后。

[Cache 双机 T1044 4+4 的原作业](../../build/completion-1215/contract/arm-matrix/first-p2-cache-2node-2586841.log) 2586841 只报告了对端拒绝。[同组主机 cn11201、cn11202 的独立诊断](../../build/completion-1215/contract/arm-matrix/failures-and-diagnostic-0510.log) 2587671 使用新错误回传，rank 6 先报告，但原请求来自全局 rank 0。Triangle 的一个原生工作槽需要 1,677,721,600 字节。四个候选的规划余量分别为 0、303,104、13,131,776、48,472,064 字节，连合计也不足。不能通过把未兑现的跨域容量算在本地或直接缩小槽描述符解决。原工作区报告已经测到对应规模的真实需求。真正降低这一峰值还要改变工作分段并重新验证结果与吞吐。对照解释了该配置一次重现的原因，不能倒填为原作业未写出的那一行。

[Flat T1044 16r SP4](../../build/completion-1215/contract/arm-matrix/flat-T1044-16r-sp4-sigabrt-exact-0452.log) 2586962 在完成约 415 秒预编译并进入 Evoformer 后，以 SIGABRT 结束。多份 rank 日志均明确记录 SDMA 完成状态未证实。[CopyEngine](../../src/comm/collective/CopyEngine.h)只有在没有不确定写入时才允许 CPU 接手。该条没有作为容量失败计数。

[17 组早期失败的各 rank 记录](../../build/completion-1215/contract/arm-matrix/p2-terminal-rank-errors-0520.jsonl)还包括以下五组。与上面 10 组给出字节数的拒绝、1 组独立复现和 1 组 SDMA 中止合计正好 17 组。原文件没有给出失败请求大小，不能直接套用相同输入其他布局的缺口。

| 作业 | 布局 | 能确认的最早失败阶段 |
|---|---|---|
| 2586976 | Flat DMD 4+4 SP2 | 同伴框架预留失败 |
| 2586978 | Flat 1AON 8+8 SP4 | 同伴框架预留失败 |
| 2586980 | Cache DMD 4+4 SP2 | 同伴模型规划失败 |
| 2586981 | Cache DMD 8+8 SP4 | 同伴模型规划失败 |
| 2586982 | Cache 1AON 8+8 SP4 | 同伴模型规划失败 |

两组 Flat 双机完整诊断的追加请求被自动审批拒绝，原因是额外的两次双机独占可能挤占正式排程，每次最长四小时。没有替换这两次正式作业，也没有把未知的请求量估算为实测值。首版运行时替换已封存校验脚本的请求也曾被拒绝，保留了原始版本和退出状态，上文复核在独立目录只读完成。

## 独立复现与修复验证

### 740aa SP2 的整模干预

[2587569 的执行记录](../../build/completion-1215/contract/arm-matrix/sp2-2587569-and-b0-2587753-0430.log)在 cn11282 使用完整 Flat 8r SP2。只将这段注意力改回流式算法。[直接复核](../../build/completion-1215/contract/arm-matrix/sp2-2587569-exact-digests.json)显示冷热分别 730.861 和 248.116 秒，纯前向 67.92 和 67.86 秒，374 和 0 个编译命令。冷热 16/16 一致，历史 SP2 也恢复到 16/16。由此把算子层的控制实验与最终输出对应起来。

生产实现保留自动选择。[稠密分支的容量计算](../../python/vecops/language/_library/attention.py#L588)分别判断 K、V 与对应面板的存储，分开占用时计入两份读入开销。仅使用打包表示时仍按其实际表示计算。没有形状名单、主机名或强制 streaming 的环境变量。[2588331](../../build/completion-1215/contract/arm-matrix/controls-0507.log)的真实 ARM 小规模及跨阈值对照通过。相同输入上的两种合法算法可能恰好给出相同结果，不能要求它们必须产生数值差。

### 长作业的最后可证实位置

[Flat DMD 8r SP2 和 Flat 1AON 16r SP4 的原始阶段文本](../../build/completion-1215/contract/arm-matrix/long-groups-existing-evidence-0531.log)中，较早的 26.907 及 29.229 秒是准备期记录。真正执行的输入交接分别耗时 4.308 和 10.156 秒，之后 rank 0 输出进入 diffusion 的提示，带回车而非换行。[24 份逐 rank 回执](../../build/completion-1215/contract/arm-matrix/long-groups-checkpoint-budgets-0533.jsonl)都将交接列为全组检查点。依据[退出检查](../../python/vecops/graph/prepared.py#L627)，进入下一阶段前已有全员成功票，旧额度已经归还。

[模型](../../../af3-torchneo/src/alphafold3/model/model.py#L438)先记录阶段进入，再进入内存阶段并开始条件计算、采样与组间交换。扩散窗口列出的增量需求分别为 9,456,668,030–9,828,745,224 及 8,101,010,814–14,862,151,688 字节。规划需求不代表已兑换的实际驻留量。05:33 核对时未见 24 个 rank 报告完成步数或退出。不能由一个进入标记判定所有组已经在计算采样步，也不能由 CPU 时间增量判定已取得多少进展。

### Cache 1AON 8r SP4

[2586972 的逐 rank 文件](../../build/completion-1215/contract/arm-matrix/p2-terminal-rank-errors-0535.jsonl)显示 cn11203 的 rank 1 至 7 报同伴模型容量拒绝。未找到 rank 0 的具体请求。与前 17 组早期失败合计 18 组，其中 17 组在容量准入阶段结束，1 组中止于 SDMA。

## 与历史同布局的冷轮并列

下表使用 12 月 14 日完整运行数据，先旧后新。两组机器不完全相同，预编译缓存、启动代码与运行期规划也有变化。只有 740aa 的旧数据包含完整热前向。历史版本与本次代码审计前的 B0 是两个不同的比较点。此表不会将 12 月 14 日到当前的全部差异归给本轮重构。

| Flat 输入和布局 | 旧作业 | 旧 → 新节点，省略 cn | 预编译秒 | 推理秒 | 端到端秒 | 端到端差 |
|---|---:|---|---:|---:|---:|---:|
| 740aa 4r DP+PP | 2556640 | 11280 → 11308 | 435.32 → 414.99 | 87.67 → 88.01 | 822.61 → 792.29 | −3.7% |
| 740aa 8r DP | 2556641 | 11307 → 11284 | 375.19 → 349.95 | 59.76 → 60.23 | 741.41 → 708.62 | −4.4% |
| 740aa 8r SP2 | 2556642 | 11282 → 11284 | 361.82 → 371.01 | 64.70 → 68.64 | 783.00 → 740.35 | −5.4% |
| T1044 8r DP | 2556643 | 11283 → 11284 | 427.96 → 371.74 | 993.82 → 625.38 | 1802.90 → 1359.71 | −24.6% |
| T1044 8r SP2 | 2556644 | 11284 → 11280 | 407.01 → 390.52 | 853.87 → 593.70 | 1692.30 → 1332.67 | −21.3% |
| DMD 16r SP4 | 2556649 | 11302 → 11280 | 407.80 → 483.90 | 1173.76 → 1200.99 | 2062.18 → 2186.05 | +6.0% |
| DMD 8+8 SP4 | 2556650 | 11303、11304 → 11302、11304 | 416.79 → 451.60 | 1520.40 → 1098.22 | 2401.71 → 1996.05 | −16.9% |

DMD 单机 16r 的冷轮增加了 123.87 秒，其中预编译多出 76.10 秒，纯前向多出 27.23 秒。740aa SP2 在这版正式作业中又有数值路径差异。两者均不据此判为无回退。旧报告中 T1044 使用的另一版 [DP](../../../af3-torchneo/docs/20261215_lx2_refactor/REPORT.md) 和 [SP2](../../../af3-torchneo/docs/20261215_lx2_workspace/REPORT.md) 已经有更近的工作区优化，不能把跨两天的降幅当作对紧邻版本的加速。

## SDMA 中止的独立对照

[2588556 调度回执](../../build/completion-1215/contract/arm-matrix/supplemental/2588556/scheduler.json)在另一台 Flat 主机 cn11320，使用含 SDMA 错误诊断的独立构建。相同 T1044 16r SP4 [完整冷热对照](../../build/completion-1215/contract/arm-matrix/supplemental/2588556/T1044/pair-summary.json)如下。

| 轮次 | 预编译秒 | 纯推理秒 | 端到端秒 | 编译命令 |
|---|---:|---:|---:|---:|
| 冷 | 383.56 | 479.32 | 1268.47 | 386 |
| 热 | 85.98 | 481.62 | 752.06 | 0 |

[16 项输出](../../build/completion-1215/contract/arm-matrix/supplemental/2588556/T1044/cold-warm.json)、布局与工作量在本对照内完全一致。该作业未重现错误。原作业没有驱动返回值和请求完成数，尚不能区分请求计数不完整、查询返回错误与超期。保留对不确定异步写入的终止保护。诊断副本不进入交付 SDK。

[跨布局补充比对](../../build/completion-1215/contract/arm-matrix/p2-historical-fingerprints-0538.json)中，Cache T1044 16r SP4 与历史 8r SP4 的 16 项一致。由于 rank 数与模式不同，正式表的同布局历史列继续留空。

## Cache DMD 8r SP2 的可用容量

初次 cn11204 的 2586954 在 8,418,754,561 字节的窗口有约 79–247 MB 缺口。[2588747](../../build/completion-1215/contract/arm-matrix/failure-diagnostics/cache-dmd-sp2-memory/results-2588747/scheduler.json)沿用 Cache、8r、SP2、52G/rank，在 cn11203 发生了更早的拒绝。[八个 rank 的现场采样](../../build/completion-1215/contract/arm-matrix/failure-diagnostics/cache-dmd-sp2-memory/results-2588747/summary.json)覆盖 DDR 0–7。一开始整段预留未能通过，程序随后按公共检查点逐段试配。下面只列在 feat_embedding 检查点失败的进程，单位为字节。

| rank | 请求 | 未放置 | 区域 MemFree | 扣除 zone 保留后 | 该进程待兑现量 | 再采样时可分配 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2150072320 | 1545768960 | 117064187904 | 113025003520 | 6041894912 | 835493888 |
| 4 | 2150072320 | 1586696192 | 117022900224 | 112981671936 | 31142707200 | 802312192 |
| 7 | 2150072320 | 1627840512 | 116958388224 | 112908898304 | 6041894912 | 740532224 |

上述物理容量是从三个进程观察同一片授权资源，不能按 rank 加总。整段预留失败时的八份进程待兑现量在约 98 毫秒内采得，求和为 100,940,275,712 字节。这个近似量只解释压力的大致规模，不是后一个检查点的原子快照。Inactive(file) 约 63 GB，没有作为已保证可申请量。原生读取的 cgroup 约束没有有限上限。进程之间仍在并发试配，事后采样的可分配量和失败时的已放置量不能逐字节相减归因。

进一步核查大额预留是否被重复计算。三个失败进程在两个检查点的待兑现字节分别相同，均未残留整段预留。原生[共享额度实现](../../src/memory/SharedCapacityAuthority.cpp#L679)将仍待兑现的额度与实际占用分开，在已考虑物理空闲的采样上只继续扣待兑现量。进程间采样与实际映射重叠仍有短暂保守的可能。[原生验证](../../build/completion-1215/contract/vecops-cgroup-budget-tests.log#L114)覆盖扣待兑现、避免再次扣已兑现和冲突提交。

[整段预留与逐段试配](../../python/vecops/graph/prepared.py#L659)在第一次失败投票后清除临时 lease，再做切换决定。各检查点的临时额度在下一段开始前归还。[回归用例](../../python/tests/test_graph_framework_budget.py#L134)包含保留异常 traceback 时的退款。没有看到整段预留与阶段试配同时持有的证据。单次角色分配仍可能导致非均匀峰值，尤其是 0 和 4 两个 rank。降低峰值需要先检查真实的原生工作区与不能提前释放的跨阶段输入。

## 修正后的 740aa SP2 生产版对照

[生产版 P3 的提交清单](../../build/completion-1215/contract/arm-production-final-v3/models/production-p3-submissions.log)摘要为 `61b98e55c0c6b184b6740206acb8492f21cbd0351157c3d7071e556480ac17a8`，AF3 清单为 07a08f53…，SDK 为 9f1b63ca…。两份均保留原三面 Triangle，依靠自动预算决定稠密注意力算法。各自独占 8×37 核、35G/rank，作业上限 14,400 秒。对照使用这次修复实际影响的 SP2 布局，其他布局仍按 P2 报告。

| 模式和版本 | 节点 | 作业 | 端到端秒 | 预编译秒 | 纯推理秒 | 编译命令 | 与历史 SP2 |
|---|---|---:|---:|---:|---:|---:|---:|
| 历史 Flat | cn11282 | 2556642 | 783.00 / 241.59 | 361.82 / 45.63 | 64.70 / 66.02 | 见原表 | 参照 |
| [Flat P3](../../build/completion-1215/contract/arm-production-final-v3/models/2589102/verification.json) | cn11282 | 2589102 | 727.92 / 253.67 | 349.96 / 51.18 | 68.35 / 67.97 | 374 / 0 | 16/16 |
| [Cache P3](../../build/completion-1215/contract/arm-production-final-v3/models/2589101/verification.json) | cn11204 | 2589101 | 745.07 / 244.37 | 358.55 / 44.86 | 80.52 / 75.82 | 374 / 0 | 16/16 |

[Flat](../../build/completion-1215/contract/arm-production-final-v3/models/2589102/historical-cold.json) 与 [Cache](../../build/completion-1215/contract/arm-production-final-v3/models/2589101/historical-cold.json) 的 8 个 rank 均为二元组，每 rank 250 步，冷热指纹与同一历史布局均一致。数值问题已经复现、定位和验证。Flat 与历史同一节点比较，冷端到端缩短 7.0%，热端到端增加 5.0%，纯推理分别增加 5.6% 和 3.0%。这是一组跨版本同机对照，未在相同时间窗口交错测量。

[同机 rank 0 阶段复核](../../build/completion-1215/contract/arm-production-final-v3/models/2589102/historical-stage-diff/segment-delta.json)把热轮多用的 12.08 秒拆开。预编译增加 6.00 秒，其中图准备增加 4.35 秒，已包含绑定的 1.63 秒。推理增加 1.95 秒，特征化和提取合计增加 0.82 秒，阶段间和收尾另占约 3.31 秒。热推理内，Evoformer 为 34.231 → 34.216 秒，扩散 26.800 → 29.022 秒，收集 0.456 → 1.036 秒，其他阶段有减少。冷推理中的扩散和收集分别增加 2.52、1.54 秒。以上是单 rank 的前向记录，不能和表内全组最大预编译时长直接相减。

## 降低 Triangle 峰值后的容量复验

[两面复用的依据](COMPLETION.md#同一物理位置重测后采用左投影复用)来自同一物理工作区的交错对照。P4 的[容量验证提交](../../build/completion-1215/contract/arm-production-p4-capacity/submit.log)使用原主机、原并行度与授权，未开启区域外借用。冷轮均在前向前退出，不能给出整模速度。

| 作业 | 模式与布局 | 旧表现 | 两面后 |
|---|---|---|---|
| [2589541](../../build/completion-1215/contract/arm-production-p4-capacity/results-2589541/T1044/cold/console.log) | Cache T1044 双机 4+4 SP2，cn11201、cn11202 | 2587671 复现 1,677,721,600 字节原生单槽放不下 | 通过原生规划。框架在 evoformer 检查点的试配被拒 |
| [2589542](../../build/completion-1215/contract/arm-production-p4-capacity/results-2589542/summary.json) | Flat DMD 单机 8r SP4，cn11284 | 2586963 框架缺 4.223–4.440 GB | 仍是 evoformer 检查点，缺 2.710–2.934 GB |

前者最低失败全局 rank 为 4，请求 3,305,472,001 字节，授权 DDR 0–3 余量为 0、3,018,752、7,929,856 和 3,232,833,536 字节，共 3,243,782,144 字节，仍缺 61,689,857 字节。后者两次请求都是 8,418,754,561 字节，rank 1 的缺口从 4,440,076,289 变到 2,934,046,721 字节。两次可用物理页也在变，不能把缺口减少量全部记为工作区收益。新回传在两例中均给出来源 rank。

## P5 的 SP2 复验

[P5 清单](../../build/completion-1215/contract/arm-production-p5/submit.log)包含两面 Triangle、工作区精确界和统一的 Torch 元数据检查。两组在与 P3 相同的机器上重跑完整 740aa 8r SP2。各 rank 250 步，四个二元组，10 次 recycle。冷热均与修正后的 P3 同布局逐样本 16/16 相同，P3 已直接与历史同布局核过。时间单位为秒。[执行记录](../../build/completion-1215/contract/arm-production-p5/progress-0831.log)和[最终验收](../../build/completion-1215/contract/arm-production-p5/REPORT.md)单独保存。

| 模式与节点 | 作业 | 端到端 | 预编译 | 纯推理 | 热编译命令 |
|---|---|---:|---:|---:|---:|
| Flat cn11282 | 2590498 | 729.13 / 252.47 | 362.08 / 50.16 | 69.22 / 68.80 | 0 |
| Cache cn11204 | 2590499 | 713.55 / 253.23 | 333.18 / 46.50 | 77.90 / 77.95 | 0 |

相对 P3，Flat 冷热端到端分别变化 +0.17% 和 −0.48%，Cache 为 −4.23% 和 +3.62%。这两组热端到端相差不到一秒，Cache 的热前向仍长 9.15 秒。每项一次，用于确认 P5 代码的结果和计时。不能据此判断两种内存模式在其他布局上的总体优劣。原 34 组仍按实际运行的 P2 报告。


## 1AON 的显式借用对照

另行复查历史 5120 tokens 的同一输入。两条 Flat 8r 作业仅显式允许向区域外的 DDR 8–15 申请普通内存，正式矩阵依然默认关闭区域外借用。两次均由 Donau 按 14,400 秒的上限终止，调度退出码 11003、进程退出码 143。下表为北京时间 12 月 16 日，调度日志记录终止指令时已到上限后 1 秒。两次冷轮未完成，均没有热轮。不能用这两条作业替代正式矩阵内的容量拒绝。

| 作业与节点 | 开始 | 调度终止指令 | 进程记录退出 | 调度结束 | rank 0 最后可证实的真实阶段 |
|---|---|---|---|---|---|
| [2587329](../../build/completion-1215/contract/arm-matrix/long-terminal/2587329/scheduler.json) cn11285，SP2 | 03:27:48 | 07:27:49 | [07:27:50](../../build/completion-1215/contract/arm-matrix/long-terminal/2587329/exit.txt) | 07:28:02 | [已进入 Evoformer](../../build/completion-1215/contract/arm-matrix/long-terminal/2587329/receipt-summary.json)，未见完成 |
| [2588593](../../build/completion-1215/contract/arm-matrix/long-terminal/2588593/scheduler.json) cn11280，SP4 | 05:07:47 | 09:07:48 | [09:07:49](../../build/completion-1215/contract/arm-matrix/long-terminal/2588593/exit.txt) | 09:08:03 | [Evoformer 用时 2 小时 31 分 14.601 秒](../../build/completion-1215/contract/arm-matrix/long-terminal/2588593/receipt-summary.json)，仅见样本输入交接开始 |

[SP2 的 226 个采样](../../build/completion-1215/contract/arm-matrix/long-terminal/2587329/1AON/cold/borrow-residency.jsonl)中有 225 个采集了 8 个 rank。匹配绑定的映射中，DDR 8–15 各 rank 驻留字节和单次最高为 1,773,735,936 B，末次为 0。[SP4 的 218 个采样](../../build/completion-1215/contract/arm-matrix/long-terminal/2588593/1AON/cold/borrow-residency.jsonl)有 217 个采集了 8 个 rank，均未在这一范围观察到匹配的驻留。该求和可能重复计算共享页，不等于物理独占量或访问流量。采样仅覆盖符合条件的映射，不能据此判断整个进程从未借用、断言到达扩散阶段或解释超时原因。

## P6 的 SP2 复验

[封存记录](../../build/completion-1215/contract/arm-production-p6/freeze.log)核对了 SDK 清单 03212232… 与 P5 一致，应用侧只有 SP 打包权重的入口断言和对应的授权清单摘要变化。[新清单](../../build/completion-1215/contract/arm-production-p6/REPORT.md)为 271d904f2e51c1e12ab12fa472332e558ce6f1e885f73fc6ee4d1e0c996000fa。[两条作业](../../build/completion-1215/contract/arm-production-p6/submit.log)分别使用与 P5、P3 相同的节点和 740aa 8r SP2 布局，冷热轮使用新的作业专用缓存根。

| 740aa SP2 | 调度状态 | 冷 / 热端到端，秒 | 预编译 | 纯推理 | 编译命令 | 端到端相对 P5 |
|---|---|---:|---:|---:|---:|---:|
| [Flat 2591177](../../build/completion-1215/contract/arm-production-p6/2591177/740aa/pair-summary.json) | SUCCEEDED | 721.97 / 242.86 | 364.32 / 51.21 | 62.43 / 63.16 | 374 / 0 | −0.98% / −3.81% |
| [Cache 2591178](../../build/completion-1215/contract/arm-production-p6/2591178/740aa/pair-summary.json) | FAILED，后处理错误 | 724.03 / 239.94 | 356.87 / 42.50 | 67.68 / 68.54 | 374 / 0 | +1.47% / −5.25% |

**Cache 的调度失败保留。** 我们在对照脚本中错填了 P5 的目录后缀。[进度日志](../../build/completion-1215/contract/arm-production-p6/2591178/progress.log)显示冷、热模型分别于 09:16:08 和 09:20:09 完成。当时 [P3 比对、冷热比对](../../build/completion-1215/contract/arm-production-p6/final-driver-diagnostics.log)已有产物，两个 P5 对照文件均为零字节。[进程返回 1](../../build/completion-1215/contract/arm-production-p6/2591178/exit.txt)，[调度退出码 10001](../../build/completion-1215/contract/arm-production-p6/2591178/scheduler.json)。对正确的 2590499 原目录[独立只读比较](../../build/completion-1215/contract/arm-production-p6/2591178/p5-reconciled.jsonl)后，两轮各 16/16 相符。没有重算模型或改写失败状态。计时覆盖模型命令，未把核对脚本用时算入。

[本地独立复核程序](../../build/completion-1215/acceptance/p6-review.py)直接读取 P5、P6 各自的原始输出摘要和每个 rank 的工作记录，核对 P3 同节点比对和 Cache 的补充比对。[结果](../../build/completion-1215/acceptance/p6-reconciled.json)显示两种模式冷热输出与各自 P5 都是 16/16 相同。各轮为 8 个 rank、4 个双 rank 组，各执行 250 步。相对同节点 P5，Flat 冷、热纯推理分别缩短 9.81%、8.20%，Cache 分别缩短 13.12%、12.07%。Cache 冷预编译多用 23.69 秒，总时间多 10.48 秒。单轮整模结果不宜外推到其他桶或并行布局。
