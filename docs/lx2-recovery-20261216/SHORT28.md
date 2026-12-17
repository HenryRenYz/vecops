<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# LX2 Flat 与 Cache 模型短轮补测

2026-12-16，920f-lx。**本轮补测的 28 组全部通过**，其中 Flat 13 组、Cache 15 组。全部 140 个样本成功写出，28 × 19 = 532 份输出与各自参考指纹相符。最长作业是 Cache 1AON 8r SP4，墙钟 59 分 08 秒，无作业触发 4 小时上限。测试期间最多同时跑了 15 组。后半程可调度的 Cache 节点只有三台，双机组依次执行。

结合[前一轮的 6 组](FIXES.md)，原矩阵 **34/34** 有成功的短轮记录。下表标“旧”的沿用先前快照，其余 28 组使用本次组装的同一快照。结论限于所测容量、短轮和授权配置，尚未在同一版上重测全部 34 组，也没有据此验收全长性能。

- 740aa、T1044、DMD 的新增 22 组及 1AON 16r、8+8 新增的 2 组都在本地授权区域完成。包括此前缺口较大的 Cache DMD 8r SP4、4+4 和 8+8。
- 1AON 8r 的四组都显式允许借用。Cache 两组观测到区域外物理页。Flat 两组没有观察到持续的大量借用，仍不能把这两组算入禁用借用测试。
- **最慢的是 Cache 1AON 8r SP4。** 相比同模式 8r SP2，前向多 542.12 秒，主干多 555.59 秒，扩散反而少 68.82 秒。这次差距主要出现在主干。两组主机不同，单次短轮不足以将差距归因于 SP 宽度或借用。

## 逐组前向耗时

| 输入 | 布局 | Flat 作业 | 前向秒 | Cache 作业 | 前向秒 |
|---|---|---:|---:|---:|---:|
| 740aa | 4r DP+PP | [2596597](../../build/lx-fix-1216/short28/results/jobs/flat-01-b/) | 17.86 | [2596655](../../build/lx-fix-1216/short28/results/jobs/cache-01/) | 18.47 |
| 740aa | 8r DP | [2596598](../../build/lx-fix-1216/short28/results/jobs/flat-02-b/) | 13.49 | [2596656](../../build/lx-fix-1216/short28/results/jobs/cache-02/) | 13.48 |
| 740aa | 8r SP2 | [2596599](../../build/lx-fix-1216/short28/results/jobs/flat-03-b/) | 14.28 | [2596657](../../build/lx-fix-1216/short28/results/jobs/cache-03/) | 13.85 |
| T1044 | 8r DP | [2596595](../../build/lx-fix-1216/short28/results/jobs/flat-04-b/) | 123.81 | [2596652](../../build/lx-fix-1216/short28/results/jobs/cache-04/) | 139.31 |
| T1044 | 8r SP2 | [2596596](../../build/lx-fix-1216/short28/results/jobs/flat-05-b/) | 133.15 | [2596653](../../build/lx-fix-1216/short28/results/jobs/cache-05/) | 145.13 |
| T1044 | 4+4 SP2 | [2596594](../../build/lx-fix-1216/short28/results/jobs/flat-06-b/) | 147.9 | [2594152](FIXES.md) 旧 | 146.33 |
| T1044 | 16r SP4 | [2596593](../../build/lx-fix-1216/short28/results/jobs/flat-07-b/) | 127.52 | [2596654](../../build/lx-fix-1216/short28/results/jobs/cache-07/) | 192.82 |
| T1044 | 8+8 SP4 | [2596592](../../build/lx-fix-1216/short28/results/jobs/flat-08-b/) | 111.48 | [2596649](../../build/lx-fix-1216/short28/results/jobs/cache-08/) | 110.31 |
| DMD | 8r SP2 | [2594153](FIXES.md) 旧 | 465.69 | [2595363](FIXES.md) 旧 | 546.65 |
| DMD | 8r SP4 | [2594252](FIXES.md) 旧 | 515.66 | [2596651](../../build/lx-fix-1216/short28/results/jobs/cache-10/) | 580.5 |
| DMD | 16r SP4 | [2596591](../../build/lx-fix-1216/short28/results/jobs/flat-11-b/) | 301.04 | [2596650](../../build/lx-fix-1216/short28/results/jobs/cache-11/) | 461.94 |
| DMD | 4+4 SP2 | [2596589](../../build/lx-fix-1216/short28/results/jobs/flat-12-b/) | 753.83 | [2596646](../../build/lx-fix-1216/short28/results/jobs/cache-12/) | 543.63 |
| DMD | 8+8 SP4 | [2596590](../../build/lx-fix-1216/short28/results/jobs/flat-13-b/) | 284.22 | [2596647](../../build/lx-fix-1216/short28/results/jobs/cache-13/) | 340.09 |
| 1AON | 8r SP2 授权借用 | [2596587](../../build/lx-fix-1216/short28/results/jobs/flat-14-b/) | 1670.99 | [2596644](../../build/lx-fix-1216/short28/results/jobs/cache-14-b/) | 1933.59 |
| 1AON | 8r SP4 授权借用 | [2596588](../../build/lx-fix-1216/short28/results/jobs/flat-15-b/) | 1639.32 | [2596645](../../build/lx-fix-1216/short28/results/jobs/cache-15/) | 2475.71 |
| 1AON | 16r SP4 | [2595102](FIXES.md) 旧 | 617.42 | [2596586](../../build/lx-fix-1216/short28/results/jobs/cache-16-b/) | 850.07 |
| 1AON | 8+8 SP4 | [2594428](FIXES.md) 旧 | 705.33 | [2596585](../../build/lx-fix-1216/short28/results/jobs/cache-17-b/) | 712.01 |

## 运行与比对口径

- 每组用实际输入、一个种子、1 次额外 recycle、5 个样本、每样本 4 步，执行预编译、真实前向、置信度计算和结果写出。740aa、1AON 用种子 1，T1044、DMD 用种子 42。表中前向为 rank 0 的模型计时，单位为秒，不含预编译及文件导出。[逐组记录](../../build/lx-fix-1216/short28/results/current.tsv)另列调度墙钟、各阶段、主机、NUMA、复用来源和参考作业。
- [验收脚本](../../build/lx-fix-1216/short28/check.py)检查 Donau 独占、时限、退出状态、各主机放置、各 rank 的分配授权和实际扩散分组。每个 rank 使用 36 个计算核与 1 个通信核。每组共 20 个逻辑步，按 SP 宽度分别为 20、40 或 80 个 rank 步。740aa 4r 的 DP+PP 使用迁移模式，四个 rank 各执行 5 步。8r DP 只有五个活跃 rank，各执行 4 步。检查所有 rank 后再核对 5 行有限分数和完整产物。
- [指纹脚本](../../build/lx-fix-1216/short28/verify.py)覆盖排序表、最佳结果和每个样本的 CIF、置信度及摘要 JSON，每组 19 份。仅将 6 份 CIF 的 `_ma_model_list.model_group_name` 内生成时间归一化，保留原始 SHA-256。T1044、DMD、1AON 分别与[先前指纹](../../build/lx-fix-1216/results/fingerprints.jsonl)中的 2594152、2594153、2594428 比较。它们是缩短时间轴的参考，无法证明与完整 200 步相等。
- **740aa 的 DP、SP2 有既有差异。** 两者最佳样本分别为 2、4，跨布局 19 份中 14 份不同。另起未叠加本次修改的 P6 Flat 8r [DP 2596950](../../build/lx-fix-1216/short28/results/controls/flat-02/) 和 [SP2 2596949](../../build/lx-fix-1216/short28/results/controls/flat-03/) 对照，复现相同差异。本轮 Flat 和 Cache 的 4r DP+PP、8r DP 都与 P6 8r DP 比较，8r SP2 与 P6 8r SP2 比较。该差异在 P6 已存在，不能据此宣称 DP 与 SP2 数值等价。

## 初始内存与清理

三台 Cache 节点的初始匿名页仅约 2.3–2.5 GiB。普通文件缓存可以回收，`/tmp`、`/dev/shm` 上遗留的内存盘文件会持续占用物理页。初始快照中最大的进程是系统服务 dpc，RSS 约 5.1–5.4 GiB。主要可释放项为共享账号遗留的 WRF 工作目录，另有旧共享内存文件。[节点快照汇总](../../build/lx-fix-1216/short28/results/occupancy.tsv)给出内存、进程和文件系统读数。

| 节点 | 启动时可用 GiB | Cached 减 Shmem GiB | 两处内存盘清理前 → 后 GiB | 下个作业启动时可用 GiB |
|---|---:|---:|---:|---:|
| cn11202 | 385.76 | 39.28 | 67.91 → 0.30 | 454.00 |
| cn11203 | 354.08 | 4.19 | 104.68 → 0.32 | 459.27 |
| cn11204 | 390.51 | 31.39 | 66.09 → 0.40 | 456.23 |

[转存脚本](../../build/lx-fix-1216/short28/offload.py)限定独占作业节点、当前用户和已知目录名，核对进程引用、修改时间和文件清单，归档落盘后用 tar 对比源文件，再复查并释放源副本。[44 项归档清单](../../build/lx-fix-1216/short28/results/saved/)记录原路径与归档文件名，44 个压缩包合计约 222.55 GiB，保存在远端本轮目录下的 `saved/<主机>/<作业目录>/`。两处内存盘按 df 计净减 **237.65 GiB**。清理与首批 Cache 1AON 16r、8+8 有时间重叠，后两组计时包含这一干扰。没有终止其他作业或系统服务，未全局清空文件缓存。后续作业用实际起始余量判断，未将可回收估值加到内存额度中。

### 1AON 8r 的区域外内存

只有这四组使用本地 NUMA 0–7 并显式授权 8–15。其余新测配置的借用列表为空。部分任务将 8–15 直接作为本地，例如 Cache DMD 8r SP4，这种放置无需借用。

| 模式 | 布局 | 0–7 合计最小空闲 GiB | 8–15 的 Shmem 最大增量 GiB | 区域外物理页证据 |
|---|---|---:|---:|---|
| Flat | SP2 | 12.17 | 0.008 | 未观察到持续的大量区域外驻留 |
| Flat | SP4 | 24.80 | 0.008 | 未观察到持续的大量区域外驻留 |
| Cache | SP2 | 2.92 | 37.06 | [rank 2 的 VecOps 池约 2448 MiB](../../build/lx-fix-1216/short28/results/jobs/cache-14-b/view-where-1797413764.log) |
| Cache | SP4 | 2.93 | 28.51 | [rank 3 的 VecOps 池约 4963 MiB](../../build/lx-fix-1216/short28/results/jobs/cache-15/view-where-1797413764.log) |

[驻留汇总](../../build/lx-fix-1216/short28/results/residency.tsv)从约每 20 秒的整机 NUMA 计数和作业进程映射分别取证。Shmem 是整机共享内存指标，包含其他来源。单 rank 的数字来自 17 时 36 分读取的 `numa_maps` 中 `memfd:vecops-pool` 在 N8–N15 上的页数，选当次观测最大的 rank。共享映射可能被重复计入，不能将各 rank 的值相加估算整机借用，也不能由驻留推算访问流量。`current.tsv` 内的 borrow 采样列只匹配显式 bind 到授权外域的映射，会漏掉以本地策略映射、物理页位于外域的共享段。Flat 的结果也不能证明禁用借用一定能跑。

## 复核路径

使用 920f-lx 上的 `/eapp_test_02/youxin-vecops-lx-matrix-managed-20261216/fix.kTd3hUvm/short28`。[快照组装](../../build/lx-fix-1216/short28/stage.sh)以冻结的 P6 为底，叠加 probe14 目录的代码和前一轮 `arm/native` 构建产物，未注入短路探针。运行入口为 `python -m scripts.platforms.lx2`。通过 [Donau 提交脚本](../../build/lx-fix-1216/short28/submit.py)使用 HMPI，每个任务独占，时限 14400 秒。[首批入口](../../build/lx-fix-1216/short28/run.first.sh)和[后续入口](../../build/lx-fix-1216/short28/run.sh)保留了具体环境。实际 dsub 参数和完整启动命令见各作业的 `spec.json` 和 `command.sh`，调度终态见 `final.json`。部分批处理缺少末尾的 exit 文件，已核对调度器和模型自身的完成记录。

初次 15 个提交因测试目录缺少通信配置相对引用的 `lx2-shared.json`，在模型执行前退出。补齐并比对配置后重新提交，旧尝试不计入通过数。一个等待指定主机的 Cache 作业在启动前撤回，改按可用 Cache 节点池排队。没有修改生产代码或发布目录。部分 Cache 任务复用已结束的同布局 Flat 原生编译缓存，图、内存规划和输出各自独立。这里没有做同版、同缓存状态的冷热配对，也没有覆盖全程的后期步数及长时间内存峰值。

在 VecOps 根目录对已收回材料复核可执行以下命令。

```bash
Y=build/lx-fix-1216/short28
python "$Y/check.py"
python "$Y/occupancy.py"
python "$Y/residency.py"
python "$Y/table.py"
```
