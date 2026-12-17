<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# LX2 启动与内存范围复核

[原方案](../../../af3-torchneo/docs/20261216_memory_review/PLAN.md) · [主要验收](COMPLETION.md) · [Cache 历史测量](../../../af3-torchneo/docs/20261215_lx2_cache/REPORT.md)

## 审查边界

2026-12-16 收到补充方案后，保存了[应用入口及配置的 87 个文件](../../build/completion-1215/acceptance/pre-lx/af3-torchneo.sha256)和[库内存与通信的 102 个文件](../../build/completion-1215/acceptance/pre-lx/vecops-neo.sha256)。这些工作区文件已经包含前面几轮重构和并行开发修改。下文对照这组文件复核启动路径。原报告 11 个回放和旧作业的分析是问题线索，不能当作本次测试结果。

## 复现依据与取舍

| 范围 | 进入本轮时的情况 | 验收要求 |
|---|---|---|
| 普通内存目标 | [prepare_host](../../build/completion-1215/acceptance/pre-lx/af3-torchneo/scripts/platforms/lx2/launch.py#L189)先检查 rank_numa，随后根据计算掩码重算 homes，覆盖已验证的内存 ID | CPU 在 0–7、内存选 8–15，原请求、下发、worker 及分配器必须对得上。不能满足时拒绝，不得自动改回 0–7 |
| Cache 与自定义硬件 | [select_memory](../../build/completion-1215/acceptance/pre-lx/af3-torchneo/scripts/platforms/lx2/launch.py#L29)仅为 Flat 创建区域。强制 generic 可以丢掉模板，指定 custom 时却仍返回 custom | 系统普通分配偏好和原生新建 backing 的授权同时落地。物理存在、作业获准及运行时容量分别核实。不为硬件缓存再造一份可分配池 |
| 成本与许可 | [RuntimePolicy](../../build/completion-1215/acceptance/pre-lx/vecops-neo/src/memory/RuntimePolicy.cpp#L102)在指定 home 时也用它查计算 agent，并比较池的节点编号与 CPU 编号 | 成本用真实执行位置，授权由目标和关系决定。区域内多池分担、下一层及明确开启的区域外借用分别记账。导入别人已拥有的物理页不产生新分配权限 |
| 入口和重入 | [worker](../../build/completion-1215/acceptance/pre-lx/af3-torchneo/scripts/cli/worker.py#L331)按 model 是否含内部字段决定是否强制绑定，[worker_memory](../../build/completion-1215/acceptance/pre-lx/af3-torchneo/scripts/cli/runtime.py#L63)直接复用现有 runtime | 本地启动和站点启动统一交接目标，校验继承的状态，不允许用透传、重入或旧环境绕过 |
| 适配器 | [旧版配置](../../build/completion-1215/acceptance/pre-lx/af3-torchneo/compat/lx2/config.py#L23)直接继承当前选项，序列化后新字段会进入旧用户的 dry-run 输出 | 旧外部入口已有调用者。维持其原有调度副本到逻辑 rank 的转换，不能让新版按旧接口选择放置算法。禁止改写参考快照消除差异 |
| 性能 | 原方案包含额外平台、长输入、多机与多次交错的研究性对照 | 沿用本次明确指定的本地 x86 与 920f-lx。原 740aa、8j7f 的 1r、4r、8r 分别比较。Cache 补充运行按其自身授权和拓扑判断，不能和 Flat 混算。研究矩阵中未实跑的项目不记作通过 |

同一个决策的不同层次要分开检查。启动回执证明意图，生效配置和绑定证明下发，资源视图说明可申请范围，分配器回执说明计划或已建立的 backing，物理页位置说明驻留。任何一层都不足以证明实际控制器流量。涉及容量、共享页或跟踪输出时，按对应证据注明范围。


## 目标机拓扑证据

[2584929 的命令](../../build/completion-1215/language/lx2-topology-facts.sh)在 cn11201 产生[原始事实](../../build/completion-1215/language/lx2-topology-facts.log)，[状态成功](../../build/completion-1215/language/lx2-topology-facts-status.json)。possible 与 online 都是 0–31，has_cpu 和 has_memory 都是 0–15。16–31 虽然有距离信息，MemTotal 为零。仅观察目录数量或在线标记无法决定可分配池。该节点的 die_id 为 -1，不能解释成所有核共享同一 die。设备文件的存在也不证明对应传输通路已经通过运行验证。


## 机器配置与通信

* [0.4 公共模板](../../configs/memory/hardware/920f-lx-common.toml)声明计算组、物理实例和网络资源，[Flat](../../configs/memory/hardware/920f-lx-flat.toml)与 [Cache](../../configs/memory/hardware/920f-lx-cache.toml)分别描述可寻址的介质和复制能力。Flat 明确列出关联、设备、适用池和门槛。Cache 不提供可单独放置的高速内存，也未借用 Flat 的读写测量值。[解析和缓存标识](../../python/vecops/memory/_resource.py)使用展开后的硬件文本，避免只散列顶层文件而漏掉公共项变化。校准参考记录不作为默认值。
* [通信设备清单](../../python/vecops/distributed/_transfer_topology.py)读取绑定返回的 CPU、拓扑标签及链路模板，另查实际端口的 NUMA 和链路状态。只观察 PCI 标识、端口等操作系统格式，移除了从资源 ID 正则解析 socket/die/roce_port 和按首个核排序推断 die 的代码。[初轮测试 10 项](../../build/completion-1215/language/lx2-transfer-topology-tests.log)。单机和模拟测试不能替代双机吞吐测量。
* [2585251](../../build/completion-1215/language/lx2-isolation-probe-submit.json) 用 cn11204 的 Clang 23.1.7 对[前后两个版本](../../build/completion-1215/language/lx2-isolation-probe.sh)分别编译。[原始结果](../../build/completion-1215/language/lx2-isolation-probe.log)为硬件行 64、本地隔离 256、跨域隔离 256 字节。旧逻辑的 max(local, 128) 在这里取 256。保留现有数值接口 VECOPS_INTER_NUMA_BYTES，在[站点配置](../../../af3-torchneo/configs/lx2.toml)指定 256，移除 VecOps 内的 LX2 字符串分支。新二进制不指定数值时在本机也为 256。0、127、低于本地下限的 128 和含尾随字符的值均报错。其他编译器或硬件的默认值仍由其自身决定。

## 入口回放过程

[引入新权限模型时的失败回放](../../build/completion-1215/contract/af3-p0-replays-and-legacy.log)包含旧入口输出漂移。新出现的模型设置会通过通用序列化渗入旧 CLI 的输出。适配器应明列对外字段，内部只能读取新版选项。[第一版放置记录](../../build/completion-1215/contract/af3-lx-host-plan-replay.log)通过 117 项，9 项在解析后摘要不匹配，另有通信核冲突。数字键在 JSON 对象里变为字符串，按整数排序和按字符串排序在两位数编号上会产生不同的顺序。[发布和读取](../../../af3-torchneo/scripts/cli/host_plan.py)统一在字符串键表示上规范化。


[本机 v17 联合测试](../../build/completion-1215/contract/af3-lx-v17-authority-final-local.log)为 209 项通过。旧生命周期测试曾绕过启动器直接构造多进程选项，改为明确传递同主机的预算目录和每个 rank 的授权。已删除只剩测试使用的第二套 plan_affinity。测试从统一布局入口构造计划，既检查 CPU 预算、进程数和拓扑，也检查最终 worker 读取值。[11 个用例](../../../af3-torchneo/tests/test_lx_launch.py#L117)中预检文件及读回为真实代码，主机事实、绑定、原生资源探测为模拟，不能据此认定实际驻留成功。表中的普通目标均为 8–15。

| 回放 | 期望与结果 |
|---|---|
| Flat、Cache、自定义 | 三者都保留区域和 rank 独立目标，选择对应资源来源 |
| Flat、Cache 计算域 0–7 | 两套编号按各自用途保留，rank 0 的目标为 8 |
| Flat 缺 16–19 授权 | 物理模板完整且所选普通域可用时允许启动，额外域仍受实际权限限制 |
| 从 model 注入内存区域 | 预检拒绝，不产生有效配置 |
| Flat 机器指定 generic | 不依赖 Flat 模板，保留普通区域和显式借用 0 |
| 强制 generic 同时指定自定义模板 | 报告冲突。两者没有隐式覆盖次序 |
| 另有编号 44 的内存 | 交回模板绑定层校验，不在启动器按目录数量判为 Flat 缺失 |
| 计算核重叠 | 预检拒绝 |

独立 [C++ 探测、模板、校准 41 项](../../build/completion-1215/language/lx2-x86-template-tests.log)均通过。覆盖真实本机只读探测、稀疏和重排绑定、不一致的物理事实、Cache 零容量在线节点、资源改名、嵌套配置、路径选择与缺失容量等。[运行时策略 19 项](../../build/completion-1215/contract/vecops-runtime-test-v17.log)另计。这些是开发中不同批次的记录，不能相加作为同一次全库通过数。


12 月 16 日后续指令把完整大输入冷热和双机配置纳入交付。以[34 组实机矩阵](MATRIX.md)列出的实际范围为准，覆盖前文所述选测项中用户新增的部分。

### 权限与共享额度

两条入口共用 [certify_memory 与 rank 读取](../../../af3-torchneo/scripts/cli/host_plan.py)以及[运行时初始化](../../../af3-torchneo/scripts/cli/runtime.py)。硬件、策略、校准摘要共用 VecOps 的 configuration_identity，另核对主机、内核启动标识和完整配置。普通目标、允许区域、显式借用、容量目录和参与者分别下发。[原生限制](../../src/memory/RuntimePolicy.cpp)用实际执行 agent 估算借用路径，普通目标具有自己的授权。预算侧保留 Linux 策略的实际限制，[工作池选择](../../python/vecops/memory/placement.py)不得用计算核的最近池覆盖已选内存。新建共享副本要同时满足发布者可分配和读取者可访问。只读映射继续由原物理所有者计费。

[Linux cgroup 观测](../../src/memory/LinuxCgroupBudget.cpp)先按当前进程解析挂载与有效层级，识别 v1 的层级开关与无限哨兵和 v2 的有限祖先。对可读的硬上限和当前使用量取差，减去同域待兑现的普通页，再取各级最小值。已兑现且已进入内核使用量的页不重扣。无法确认属于其他域的参与者按可能重叠处理。HugeTLB 仍有自己的页容量判断。无可核实值时不以调度器数字填充。运行时创建时发现的有限层级才参与后续重读，未承诺透明追踪任意迁组或把原无限层级动态改为有限层级。局部与[共享事务](../../src/memory/SharedCapacityAuthority.cpp)在准入与快照使用该约束，不能推出外部进程不会在之后占用资源。

[本机增量测试](../../build/completion-1215/contract/vecops-cgroup-budget-tests.log)分别通过 RuntimePolicy 21 项和 SharedCapacityAuthority 24 项。控制器测试使用可控文件系统事实，覆盖 v1 非层级、无限值、v2 父子、并列组和进程迁出。实际作业的可见控制器仍取决于调度器挂载。

## 安装与目标机联调

[本机 SDK 的模板对照](../../build/completion-1215/language/x86-final-abba/candidate/native-template-generation.log)将 Flat 展开为 32 池，Cache 为 16 池。两个配置均原生识别网络收发角色，改成非法方向时都在解析阶段报错。本机 Linux 发现路径独立运行。x86 的模板展开不代表对 ARM 机器完成了绑定。

ARM 2585949 通过了通用发现、ABI 及模板文本读取。首次双机 Flat 预检 2586014 随后暴露出原生扩展和资源不一致。复制保留源时间戳后，增量构建沿用了未处理 network_direction 的解析对象。该代包不用于批量验收。对照[重建命令](../../build/completion-1215/contract/arm-memory-qualified/build-r2.sh)和[新双机作业](../../build/completion-1215/contract/arm-matrix/dual-smoke-r2-submissions.log)，以完整实例化和真实资源绑定为准。版本号可相同，单独比较版本号或 TOML 合并成功不能排除原生产物过期。

较早的 Flat 4r 2585597 在 cn11308 专门执行[显式跨域用例](../../build/completion-1215/contract/arm-memory-v17/af3-smoke-stage/smoke.sh)，CPU 所在域 0–3，普通内存目标 8–11，无借用。使用 1 次 recycle、1 个样本、2 步，仅检查启动、分配及结果写出。不能与 10 次 recycle、5 个样本、每样本 200 步的 B0 比速度或做 16 项指纹对照。

[2585597 原始分配记录](../../build/completion-1215/contract/arm-matrix/flat-4-explicit-placement.json)保留各 rank 的框架池和退出前仍在账的根分配。四个 rank 各约 1,010 MiB，均在指定一侧的普通目标，记录中没有借用。没有该作业的物理页样本，不能从额度或计划推断全部驻留。

[原报告选集初次运行](../../build/completion-1215/contract/af3-original-lx-suite-and-detach.log)还有 15 个失败，包含模拟 Donau 分配时使用无法加载的空资源模板、旧布局入口与错误消息的断言。[调整后复跑](../../build/completion-1215/contract/af3-original-lx-suite-and-detach-final.log) 222 项全部通过，无跳过。与前一批 209 项有重叠。旧输出以冻结的 launcher-ab.UOBNkt03/base 为准，未用候选结果替换参考。[新构建 wheel](../../build/completion-1215/contract/af3-complete-wheel.log)与[安装后的 CLI 回执](../../build/completion-1215/contract/af3-complete-wheel-cli-smoke.log)验证 alphafold3 包的 Python、cpp 扩展和处理后数据文件。启动脚本和配置来自部署目录，生成的 CCD 数据来自同一组组件的 build_data 步骤。单独安装 Python wheel 不包含 Donau 作业脚本，也不等于部署好输入和参数。

[重建 2586118](../../build/completion-1215/contract/arm-memory-qualified/receipts/submit-r2.json)在 cn11306 核对真实 Flat 32 池绑定与请求 Cache 被拒的反例。第一次推理批次 2586233、2586234 在调用模型前发现计算节点缺少外部 time，已改用 Bash 内建计时，参考对照的目录也改用调度器可接受的字符。[首批命令回执](../../build/completion-1215/contract/arm-matrix/first-wave-orchestration-r2.log)与[双机启动回执](../../build/completion-1215/contract/arm-matrix/dual-smoke-r3-submissions.log)分别保存。

### 驻留单独验证

[2586295 脚本](../../build/completion-1215/contract/arm-matrix/confirm-physical-target.py)在 cn11321 固定到 CPU 1、2，Linux CPU 域均为 0。指定普通内存域 8，允许区域 8–11，不借用。分配 8 MiB，逐字节写入后以张量指针定位对应 VMA，比对原生归属与该 VMA 的 numa_maps。[实测](../../build/completion-1215/contract/arm-matrix/physical-target-2586295.json)为域 8 上 2,048 页，没有其他节点记录。该项确认了显式跨域普通内存选择对这笔实际分配生效，不推出全部 AF3 张量的驻留或内存控制器流量。

正式运行首批再遇作业初始化脚本的 mode 变量名与站点 HPCKit 初始化冲突。修正为初始化完成后解析实验参数，未调整站点环境。已为每个作业隔离全局 Git 配置写入目标。[更新后的提交回执](../../build/completion-1215/contract/arm-matrix/first-wave-orchestration-r3.log)替代先前仅取得调度号的记录。

### 普通分配与受管 Storage 的差别

[初版运行的错误](../../build/completion-1215/contract/arm-matrix/matrix-failed-roots-0242.log)说明，普通分配的 Linux 限制不得直接套用到显式放置的分配器。2586325 在 740aa 结束后进入 8j7f，rank 0 申请 6,335,175,038 字节，只考虑 DDR0，余量 1,403,289,600 字节。2586398 的 DMD 和 2586399 的 1AON 在 rank 1 只申请 128 和 160 MiB 也被拒绝，分别只剩 7,897,088 和 2,019,328 字节。此时不能仅靠降低单次峰值估算解决。

[历史逐 rank 记录](../../build/completion-1215/language/lx-matrix-historical-framework-pool-receipts.jsonl)显示 740aa 4r rank 0 的最大新增需求为 2,515,919,230 字节，和本轮 2586324 的 2,514,215,294 相差不到 0.1%。但历史受管预算可在本区的 DDR0–3 与本地 HBM 之间安排，其中 1,605,988,352 字节预留给 DDR1。此处为 reserved 记录，不能据此认定所有预留均兑现或远端实际读写了同等字节。

沿着[入口](../../../af3-torchneo/scripts/cli/runtime.py)跟到[作用域](../../python/vecops/memory/placement.py)、[分配器安装](../../python/vecops/memory/torch.py)与[图绑定](../../python/vecops/graph/prepared.py)可见，初版对普通分配按 get_mempolicy 收窄是合理的。但在自动配置的受管场景里，Torch CPU Storage 通过显式指定 backing 放置，受约束于进程可用区域、运行时授权、池映射能力与 arena 限制。误把普通分配的 MPOL_BIND 作为它唯一的配置来源，会让实际分配器和对应图预算同时失去原来有权使用的其他候选。单独检查“二者候选相同”发现不了这个问题。

复核标准为三项同时成立。普通 malloc 的授权保持严格，显式单池选择仍只用指定池。自动受管的分配与图预算使用同一组有序、允许映射的池。默认配置没有区域外借用，不以更改 local 策略、放大容量、跳过预检或宽松回落来换取通过。

## 方案中保留或调整的部分

| 建议 | 本轮判断与实现边界 |
|---|---|
| 将机器实例全部改成新对象模型 | 保留已有的 Linux 发现、模板展开和运行时视图。HostPlan 是可复核的启动交接，worker 重读、验证，再投影到已有的运行时。避免让 Python 复制一套原生资源图。实际适配以 Flat/Cache、generic 和用户指定配置的回放为准。 |
| 删除所有内存配置环境入口 | 应用启动时解析配置并记录其内容身份，站点入口清除已被归并的环境回退。独立 Python、原生 C++ 和公开运行时的资源初始化还有独立调用者。[WorkspaceArena](../../src/WorkspaceArena.cpp)与[Python Runtime](../../python/vecops/memory/_resource.py)保留这些用途。worker 不能仅凭已存在的 runtime 推断权限相同。 |
| 128 字节隔离 | 按 2585251 实测保留 256 字节。旧站点参数在[独立适配器](../../../af3-torchneo/compat/lx2/adapter.py)入口消化，原生热路径不再根据机型字符串选值。 |
| 将 NUMA loader 的配置直接替换成普通内存目标 | [实际 loader](../../tools/numa-loader/NumaLoader.c#L193)按启动时的 CPU 掩码选唯一覆盖它的代码副本组。分号分隔的是不同组，并非客户端允许分配的池。用 DDR 节点号改写规则会破坏计算域和普通目标不同时的代码放置。保留站点配置的副本分组，worker 在真正加载前应用核绑定并验证重新执行身份。跨多个独立组时不承诺加载到某一组副本。 |
| 一并删除所有诊断入口 | 删除无消费的路径。AF3_RUN_SCRIPT 仍被[精度对照](../../../af3-torchneo/tools/diffusion_validation_entry.py)、[并行基准](../../../af3-torchneo/tools/parallel_evo_benchmark_entry.py)和[站点 worker 集成](../../../af3-torchneo/tests/test_donau.py)使用。保留这些路径和离线诊断能力。冻结的历史实验不加入生产路径。 |
| 内存不足时尝试全机回收或自动外借 | 未启用。作业内的可复用与可退还存储按其所有权处理。区域外借用按配置另行验证，不能把缓存文件可能释放的物理页直接加到受保证的局部额度上。 |
| 同时支持旧入口与新平台内部实现 | 独立适配器只解释旧外部协议，站点配置、分配器、图和运行时不保留两套执行逻辑。入口原有的参数与脱离适配器的测试分别计数。未对现有 dist 做替换，原方案的整套多平台、多次 A/A 实验不作为本轮实测。 |

## 失败回执

双机 Cache 2586841 只留下非起因 rank 的通用拒绝提示。对端先上报错误时 MPI 可能在起因进程写全日志以前终止。保留当时的运行和[原始日志](../../build/completion-1215/contract/arm-matrix/first-p2-cache-2node-2586841.log)。[图准备组](../../python/vecops/graph/_preparation.py#L53)在终止决定一致后，才按组内次序传递首个具体容量拒绝原因，并映射到全局 rank。选择组内编号最小的拒绝者，不比较不同主机的时钟。原生规划器与框架预检共用一份逻辑。不增加正常成功路径的同步。只有布尔共识、没有已声明进程组的自定义调用仍不能据此交换错误详情。

[本机失败路径的五项测试](../../build/completion-1215/contract/arm-matrix/failure-diagnostics/x86-capacity-diagnostics.log)包括竞争拒绝、子组、回退、撤销预留和随后执行集体通信。正式 34 组已先冻结，没有在运行中更换错误收集程序。复核失败时同时记录首次可见的错误和另行诊断后的原因。

## 完整部署与后续对照

[首次 P3 构建](../../build/completion-1215/contract/arm-production-final-v3/build-2588729.log)漏带仓库内的 toml++ 头文件，独立源码包不能构建。补全冻结输入后，[2588809](../../build/completion-1215/contract/arm-production-final-v3/r2/build-and-publish-2588809.log)使用[显式编译命令](../../build/completion-1215/contract/arm-production-final-v3/r2/build.sh)，独立安装到 `/home/share/youxin/vecops-completion-1215/language-r2-complete/sdk-production-p3-20261216`。原生 ABI 17、Torch bridge 5，保留 P2 和错误诊断构建各自的版本。实际冷热作业按[清单与作业号](MATRIX.md)区分，不能用 SDK 构建成功代替实机模型回放。

[2588605 的 ARM 恢复](../../build/completion-1215/language/stage1-lx-sp-layout-production-v4-2588605/receipt.log)使用独立的 SP 图模板测试快照。新进程读取合格模板一次，重新捕获次数为零，两次变更输入的原生重放计数分别为 1，输出摘要与冷轮和 eager 均相同。工件命中后仍验证执行、输入变化和真实输出。

## 旧配置中保留的两个名字

[920f-lx-base.toml](../../../af3-torchneo/configs/920f-lx-base.toml#L16)仍带旧模板路径和 VECOPS_PLATFORM_PROFILE。该文件 SHA-256 为 `f6cca7a6a58a22de116c1cd6948e536bc0115487b19c55d7b7ad3b423ec9e913`，与[旧输入清单](../../../af3-torchneo/compat/lx2/manifest.toml#L13)中的签名相同。它是旧提交格式的受测输入。[入口转换](../../../af3-torchneo/compat/lx2/adapter.py#L80)移除 lx2 标记，缺省写入 256 字节隔离量，移除旧内置模板路径，让站点按实际 Flat 或 Cache 选择已安装资源。把这个输入直接改成固定 Flat 路径会破坏 Cache 主机选择和冻结载荷的验证。因此只在这一边界保留旧值，新的原生配置使用 [lx2.toml](../../../af3-torchneo/configs/lx2.toml)。不要绕过适配器，直接把旧预设传给新核心。
