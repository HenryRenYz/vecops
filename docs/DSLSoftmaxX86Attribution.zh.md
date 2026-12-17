<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->

# x86 Strict Softmax 性能复查

2026-12-11 在 HostServer（Xeon w9-3495X，单 socket，4 KiB 页）复查 FP32、2049 项、单线程 Strict Softmax。对照的是上轮报告产生 +4.23% 和 +1.84% 的两组冻结产物。两组共用同一个基线 DSO，候选 DSO 各自独立。冻结 SDK 的 `vecops._C` 在基线与两套候选中逐字节一致。

**结论。** 原来的 1.84% 至 4.23% 差异可以由独立进程的调用计时复现。让每个进程运行两版后，约 4% 的慢速随进程保留。共享数据物理页，并控制 DSO 装载虚拟地址后，两组冻结候选的内核及原调用均未复现该量级退化。这个用例无需修改 Softmax、DSL lowering 或调用实现。历史进程未记录堆和缓存状态，无法进一步定位当时的具体地址冲突。

## 同址分层计时

同进程测试中，每一对调用共用输入、输出和两块工作区的绝对地址和物理页，各加载独立的 A、B 和字节相同的 A2。三轮使用不同物理核，跨 10 种页内偏移。每轮在每种布局、每层、每种对照下各做 28 个 ABBA 或 BAAB 四样本块。每个样本执行 768 次，共 840 个块/层/对照。调整加载顺序，使 A 在 B 的地址上下两侧都被测到。候选相对基线的线程 CPU 时间中位差在内核体为 **+0.083%**，ABI 为 **+0.016%**，Python 位置参数入口为 **+0.008%**。对应 A/A 为 **+0.104%**、**−0.060%**、**−0.047%**。这一步通过安装产物绑定入口直达同一个 `_C.Operator`，后续用原 source provider 复测。 [A/B 与 A/A 汇总](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/controlled-thread.txt) · [墙钟汇总](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/controlled-wall.txt)

同装载地址测试先为输入、输出和工作区建立共享映射，再 fork worker，串行交错运行。A、B 和 A2 的 DSO 装载基址与内核入口虚拟地址一致。每组用上轮缓存的身份信息恢复原 source provider，核对实际选中的 DSO。+4.23% 那一组每层 80 个 A/B 块和 80 个 A/A 块，+1.84% 那一组分别 64 个，每样本 4096 次。各层输出逐位一致，工作区受控测试也核对了每层实际写入位置和内容。以下耗时与相对差用线程 CPU 时钟，区间为按轮次分层重采样的块内 95% 区间。

| 调用层 | 基线 μs/次 | +4.23% 原始组 A/B | 95% 区间 | 同组 A/A | +1.84% 原始组 A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原生函数体 | 1.055 | −0.004% | [−0.070%, +0.104%] | +0.014% | +0.038% |
| 已绑定工作区的 prepared replay | 1.068 | +0.130% | [+0.014%, +0.259%] | +0.100% | +0.066% |
| DSO ABI 入口，工作区重放已预热 | 1.293 | +0.049% | [−0.012%, +0.153%] | +1.096% | −0.065% |
| Python `.invoke(call)`，复用参数包 | 13.426 | −0.178% | [−0.514%, −0.038%] | +0.026% | −0.159% |
| 上轮使用的 Python 位置参数入口 | 17.692 | −0.032% | [−0.312%, +0.145%] | −0.024% | −0.038% |

原生函数体约占位置参数调用总耗时的 6%。同组基线的位置参数入口比预构造参数入口多约 4.27 μs，原生 ABI 入口比函数体多约 0.24 μs。这些是分层计时的差值。用墙钟统计，两个候选的原调用分别为 −0.027% 和 −0.077%。当前样本可以辨认上轮百分之几的差异，也保留亚百分比量级的环境波动。 [原 source provider 统计](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/source-fixed-thread.txt) · [第二组统计](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/repeat-fixed-thread.txt) · [共享地址和哈希](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/source-fixed-1.json)

## 复现与归因

- 保留上轮输入、输出的页内偏移 0 B 和 64 B，恢复各独立进程的默认分配及 20 ms 自适应批次。六轮各 36 对 A/B 和 A/A。A/B 的单轮墙钟中位差为 −0.54% 至 +5.12%，A/A 为 −0.004% 至 +3.89%。追踪显示默认工作区首地址在测试中均为 4 KiB 对齐，但各进程使用不同的地址与页。 [逐轮数据与汇总](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/source-natural-wall.txt)
- 在历史 CPU 72 上重新采计数，A/B 墙钟慢 3.83%，线程 CPU 时间慢 3.65%，每次调用的核心周期多 3.78%。周期与参考周期的比值基本一致，退休指令少约 0.51%。通用 cache-misses 事件的每次调用中位数从约 1.19 增到 2.38。这次复现中，差异大部分发生在执行时，现有计数无法把额外周期归给某个具体缓存层、访存地址或调用子步骤。 [CPU 72 原始 PMU 数据](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/source-pmu-72.csv)
- 让每个独立进程运行两版，且同一进程内 A/B 共用输入、输出和工作区。CPU 70 的一轮里，慢进程相对快进程在 A/A 上多 4.57%，在 B/B 上多 4.83%，把两个进程的 A/B 分配对调后仍多 4.23% 和 4.77%。慢进程内部的 A/B 只有 +0.002%。额外两轮同时测函数体、ABI、预绑定调用和位置参数调用，各有八个进程，在这两轮观察到的较小跨进程差异也主要出现在较外层调用。 [跨进程交换结果](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/crossover-summary.txt) · [分层交换明细](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/crossover-layers-summary.txt)
- 单独移动页内偏移的 A/A 测试只加载一份基线 DSO，逐项交错改变输入、输出或工作区的偏移。原生体中位差为 −0.17% 至 +0.42%，最大差异是工作区偏移 4032 B。两轮分别为 +0.410% 与 +0.425%，约 4.5 ns/次。已测试的页内偏移效应比原来整个调用的差额小约两个数量级。 [A/A 偏移扫描](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/offsets-thread.txt)

两组候选的实际 `__kernel__` 入口偏移、大小与基线一致。归一化只替换 RIP 位移，467 条指令一致。13 条 RIP 相对载入的目标地址均移动 32 B，引用的 12 个常量逐字节一致。计时保留这项实际二进制布局变化。 [终版函数体审计](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/audit-body-final.log) · [第二组函数体审计](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/audit-body-repeat.log)

## 复现材料

在本机对冻结产物运行，原生探针用系统 `g++ 13.3` 和 `-O3 -DNDEBUG` 构建。入口脚本会运行同址对照、页内偏移扫描、独立进程和交换实验。PMU 实验使用本机用户态计数权限。 [复现脚本](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/reproduce.sh) · [C++ 探针](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/measure.cpp) · [受控测试原始样本](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/source-fixed-1.csv) · [交叉测试原始样本](/home/renyz/project/vecops-neo/build/x86-softmax-attribution.N2dHItC0/crossover-pinned-70.csv)
