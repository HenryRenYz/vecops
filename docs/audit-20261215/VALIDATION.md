<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# 实测、复现与重构验收

[结论](REPORT.md) · [方案](PLAN.md) · [迁移](MIGRATION.md) · [ARM 实测](ARM.md)

**这里建立的是改造前工作区的基线。** 没有候选版本，不能给出“性能不回退”结论。下列微基准的 DSL/C++、unroll 2/1 也不是版本间比值。用时均取各程序直接记录，未把不同硬件的分数当作模型精度基线。

## 输入与构建来源

* [版本与目录摘要](../../build/audit-20261215/summary)、[文件 SHA-256](../../build/audit-20261215/manifest.tsv)、[偏移复查](../../build/audit-20261215/drift.tsv)。V 与 A 均为 feat/new-dsl 加本地改动。重放须按文件清单验证，单独 checkout 两个提交不能还原本轮工作区。
* [模型与输入](../../build/audit-20261215/input.sha256)的三个 SHA-256 前缀依次为 6b3e5d5d、0cab36c5、4fbcd4ee。ARM 作业内复验。使用已准备的输入，模型运行不包含数据库检索。740aa_4A5S 用 seed 1，bucket 768；8j7f 的 1,176 个 token 用 seed 30066，bucket 1280。每个输入 10 recycles、5 个样本、每样本 200 步。
* 本机 HostServer，Xeon w9-3495X，112 个逻辑 CPU，gcc/g++ 13.3，Python 3.11.11，Torch 2.9.0+cu128 的 CPU 路径。使用 [x86.sh](../../build/audit-20261215/x86.sh) 的 Release / Ninja / -j12，构建在 D/build，私有安装 D/native，启用编译器、Python、内存与 Torch runtime，关闭通信和 MPI。因此本地没有验证多进程通信。
* 早期 [pytest.log](../../build/audit-20261215/pytest.log) 使用已有扩展和不完整 SDK，33 通过、3 失败。废弃该环境的结果，按当前源重新构建后，[定向测试](../../build/audit-20261215/current-tests.log) 80 通过，212.96 s。覆盖 test_dsl_softmax_inverse、conditions、relational_access、attention_codegen。没有跑完整单测，也没有把发现反例的探针算作通过测试。
* AF3 初次缺少 Python 依赖，前两次启动记录保留在 [af3.log](../../build/audit-20261215/af3.log) 和 [af3-2.log](../../build/audit-20261215/af3-2.log)。在 D/model-deps 单独安装 orjson 3.13.0 和 safetensors 0.8.0，未更改共享环境。模型文件取本机已有的 safetensors，见脚本。没有复制模型到报告。

## 本机 1r 端到端

[实际命令](../../build/audit-20261215/af3.sh) · [原始日志](../../build/audit-20261215/af3-3.log) · [运行回执](../../build/audit-20261215/af3-out/.runs) · [逐样本摘要](../../build/audit-20261215/local-output.jsonl)

| 秒，除请求数外 | 740aa | 8j7f |
|---|---:|---:|
| 特征化，总计 | 7.00 | 31.65 |
| 原生请求数 | 201 | 210 |
| 预编译 | 204.94 | 261.28 |
| 其中图准备 | 7.56 | 90.81 |
| 其中 metadata_bind_seconds | 4.679 | 88.634 |
| **纯推理** | **164.00** | **385.32** |
| 其中 Evoformer | 110.629 | 297.063 |
| 其中 diffusion | 43.860 | 75.256 |
| 提取五个样本 | 1.83 | 3.30 |
| 进程墙钟 | 498.885 | 695.915 |
| 最高排名分数 | 0.9663298886441892 | 0.7620897367756189 |
| 最高分样本 | 1 | 0 |

两组都为 compute CPU 0–55、membind 0、56 线程、预编译并行度 16、tcmalloc、metadata、两个 graph capture 开、matmul_dispatch 关、graph_memory_reuse 关。图准备与 metadata_bind 是嵌套口径，不能再与预编译相加。8j7f 的 metadata_bind 占相应图准备约 97.6%，应拆分装载、绑定、内存映射和等待再归因。740aa 先跑，8j7f 复用了相同缓存根，不能称为两个完全冷启动。每点只有一次，期间有少量其他探针或编译并发。

本机旧脚本通过 runtime.env 传入 AF3_DIFFUSION_STEPS=200。该变量无消费，实际步数依据 [标志](../../../af3-torchneo/scripts/run_alphafold.py#L373) 和 [模型默认](../../../af3-torchneo/src/alphafold3/model/network/diffusion_head.py#L178)，未在本地逐步插桩计数。配对复测应显式设置 model.num_diffusion_steps=200 和 model.num_recycles=10。不能将这个环境变量当作有效的短轮控制。

[输出检查程序](../../build/audit-20261215/outputs.py)逐样本核验 seed、编号、排名有限且与 summary 的舍入一致、PAE 与 contact_probs 形状及有限性、pLDDT 有限、CIF 坐标有限且原子数与置信度一致。本机 10/10 通过，分别 6,062 和 9,554 个原子。保留坐标及每个样本三份文件的 SHA-256。仅检查输出完整性，未与重构后或其他模型的结构做精度评估。对同一模型的多种硬件配置另做了[逐样本比较](ARM.md)。

## 数值与语义探针

| 证据 | 结论边界 |
|---|---|
| [probes.py](../../build/audit-20261215/probes.py) / [日志](../../build/audit-20261215/probes.log) | JIT 正负零与关键字次序、真实 Torch 精度泄漏和逻辑右移。安装回执丢文件是合成反例 |
| [jit_real.py](../../build/audit-20261215/jit_real.py) / [日志](../../build/audit-20261215/jit_real.log) | 原生写回哨兵 1、1、1，清装饰器后 2、2，错误已传到机器码调用端 |
| [pack.py](../../build/audit-20261215/pack.py) / [日志](../../build/audit-20261215/pack.log) | K=0 和同桶 K 错配是实际 AF3 AMX pack 和 Linear。外层缓存代次是人为工厂 |
| [mapping.py](../../build/audit-20261215/mapping.py) / [日志](../../build/audit-20261215/mapping.log) | CPU enabled=True 的整块、余块、树轴和空输入，不代表当前两次模型调用发生相同错误 |
| [lower.py](../../build/audit-20261215/lower.py) / [日志](../../build/audit-20261215/lower.log) | 简单循环、错误策略名、Atom 三个 grid、缓存覆盖项。只检查生成源码的项目不声称已执行 |
| [缓存对照](../../build/audit-20261215/iter-control.sh) / [命中观察](../../build/audit-20261215/cache_diagnosis.log) | 基准声称支持的 cache-only 在 off 路径失败，默认请求有命中 |
| [rcp.cpp](../../build/audit-20261215/rcp.cpp) / [x86](../../build/audit-20261215/rcp.log) / [ARM](../../build/audit-20261215/lx2-rcp.log) | 输入 x=1+i/2048，i 从 1 到 1,000,000，另测最大有限值，结果仅取 lane 0 |

| strict rcp 与标量 1/x 不相等的样本数 | FP32 | FP64 | 最大有限输入 |
|---|---:|---:|---|
| 本机 x86 | 0 | 1,022 | 两种精度均为 0 对非零次正规值 |
| 920f-lx，cn11204，2572400 | 72 | 31 | 同上 |

这是可否替换的反例，不能用于宣称任一后端超出 1 ULP。首次作业 2572373 在 cn11203 因 grep 管道提前结束收到 141，未产生数值结论。重跑将指令改为 grep -m1。[脚本](../../build/audit-20261215/lx2.sh)使用 clang++ 23.1.7、-mcpu=native、-msve-vector-bits=512。向量宽度为 16 个 float 或 8 个 double。

## VecOps 代表性微基准

[归一化消融](../../build/audit-20261215/quiet-norm.py)使用 benchmarks/dsl_norm.py 的实际 kernel，FP32、64 行，固定 reduction unroll=2 和其余 pass 选项，只变化 serial unroll。输入 RNG 13，Torch 单线程，两实现均和 Torch 比较，atol 5e−6、rtol 5e−5。CPU 52，每种先运行 60 次，20 对，交替顺序，每组 400 次。时间为每种的中位微秒，倍数取配对比值中位数，二者不必相除恰好相等。

| x86 | 宽度 | unroll=1 | unroll=2 | 2 / 1 | 配对比值 P25–P75 |
|---|---:|---:|---:|---:|---:|
| LayerNorm | 128 | 19.8623 | 19.5927 | 0.988 | 0.983–0.991 |
| LayerNorm | 769 | 29.2083 | 34.8506 | 1.192 | 1.187–1.196 |
| Softmax | 128 | 22.8895 | 22.8477 | 0.998 | 0.992–1.000 |
| Softmax | 769 | 50.2247 | 59.5563 | 1.183 | 1.180–1.188 |

[本机模型结束后复测](../../build/audit-20261215/quiet/norm.log)与[首次和编译并发的探索](../../build/audit-20261215/unroll.log)方向一致。宽度 128 的差异小，不能用来证明展开 2 总有收益。宽度 769 的两种算子均有可测损失。行循环和内层规约分别有调度决定，不能单凭宽度断定根因是尾块或寄存器压力。比较时保持同一份输入和相同输出缓冲区，未测多线程吞吐。

### 迭代、规约和扫描

[原命令](../../build/audit-20261215/bench.sh)与[原始 JSON 列表](../../build/audit-20261215/iteration.csv)。CPU 32，单核，每轮 2,000 次，9 轮。程序验证输出并预热。单位微秒，最后一列越小越快。最初有测试编译并发，表中是该次观察值。

| 类型 | 长度 | 默认 | off | C++ | 默认 / C++ |
|---|---:|---:|---:|---:|---:|
| SIMD | 257 | 0.06598 | 0.04371 | 0.03994 | 1.652 |
| SIMD | 4096 | 0.73131 | 0.47157 | 0.34490 | 2.120 |
| moments | 257 | 0.03758 | 0.03805 | 0.03218 | 1.168 |
| moments | 4096 | 0.29446 | 0.29662 | 0.26713 | 1.102 |
| scan | 257 | 0.31798 | 0.36690 | 0.58828 | 0.541 |
| scan | 4096 | 4.86530 | 4.86155 | 10.25897 | 0.474 |

SIMD 默认路径值得单独追踪。off 同时关闭 loop_fusion 和限制 max_fused_reductions，无法把差异归因于单个 pass。C++ 扫描参考是串行累加，不能由此泛化为所有 DSL 扫描更快。
[重跑脚本](../../build/audit-20261215/quiet-iteration.py)在每个实现之前将 B、C、R 填为 NaN，按实际操作分别复核 B 与 C、R、扫描 C。通过后才进入原生计时，未改源文件。[18 路通过](../../build/audit-20261215/quiet/iteration.log)，[重测结果](../../build/audit-20261215/quiet/iteration.json)中两种尺寸的 SIMD 比值为 1.471 / 1.617，moments 为 1.166 / 1.098，scan 为 0.561 / 0.473。尤其 SIMD 4096 的差异说明跨轮绝对数容易波动。重跑使用 read-write，不能将其当作 cache-only 通过。

### 本机 BF16 Matmul

[命令](../../build/audit-20261215/matmul.sh) · [10 行原始表](../../build/audit-20261215/matmul.csv) · [源码清单](../../build/audit-20261215/matmul.json) · [日志](../../build/audit-20261215/matmul.log)

CPU 32，单线程，plain，B 为 col，level=matmul，9 轮，12 个工件。数值以同次 C++ 和 NumPy 路径校验，rtol 5e−3、atol 3e−4。单位微秒，最后两列分别是同模式的 DSL / C++ 时间比。

| M × N × K | 静态 DSL | 静态 C++ | 动态 DSL | 动态 C++ | 静态比值 | 动态比值 |
|---|---:|---:|---:|---:|---:|---:|
| 16×16×128 | 0.280 | 3.264 | 0.362 | 3.287 | 0.086 | 0.110 |
| 35×53×257 | 7.972 | 48.592 | 8.825 | 47.971 | 0.164 | 0.184 |
| 1×1152×896 | 320.144 | 207.554 | 263.049 | 239.462 | **1.542** | **1.099** |
| 128×1024×768 | 904.482 | 2259.487 | 922.192 | 2226.091 | 0.400 | 0.414 |
| 256×256×256 | 96.546 | 1087.920 | 102.551 | 1034.334 | 0.089 | 0.099 |

保留单行投影为反例。大幅占优的点仍需核对 C++ 参考实际 ISA 和打包工作量；未定位前不把比值归因于某条指令。以上是本次五个形状的定向基线，不是全目录评测，也未接续既有的全矩阵优化工作。
[反汇编统计](../../build/audit-20261215/instructions.tsv)按工件 manifest 映射到形状，[脚本](../../build/audit-20261215/instructions.py)对 12 个 kernel.so 做 objdump。静态 M=1 的 DSL 与 C++ 都有 vdpbf16ps、无 tdpbf16ps；静态 256 方阵两侧都有 tdpbf16ps 和 tileloadd。动态 DSL 产物的 tdpbf16ps 为 280 处、vdpbf16ps 为 0 处，动态 C++ 为 59 和 22 处。这里的数字是静态出现次数，不是运行指令计数，不能证明某条动态分支执行。后续先查分派、布局、pack、执行团队和代码体积，不以“参考实现未用 AMX”解释整张表。

## 920f-lx 作业与测量条件

通过 Donau q_buaa_yhl，单节点独占。登录节点仅做文件同步、依赖准备、提交与查状态。同步列表为 [V](../../build/audit-20261215/lx-V.list)、[A](../../build/audit-20261215/lx-A.list)，另传 dsl_norm.py、测量脚本和隔离环境依赖。首次在 home 的 [rsync 失败](../../build/audit-20261215/transfer.log)是用户配额错误，后续小文件写入恢复，未删除旧数据。模型用独立项目盘根目录，未修改开发目录或 dist。

| 路径代号 | 远端根目录 | 用途 |
|---|---|---|
| R | /home/share/youxin/tmp/vecops-audit-1215-run.Wt8JBI | 头文件与 reciprocal 探针 |
| S | /work_hdd/scratch/eapp/vecops-audit-1215.UTWrMGVk | 初始微基准构建，build 与 sdk |
| P | /eapp_test_02/youxin-vecops-audit.YC3afvDc | VecOps 和 AF3 私有副本、SDK、微基准及模型计时 |

* 2572396 / cn11203 使用 [lx-build.sh](../../build/audit-20261215/lx-build.sh)，2572580 / cn11201 使用 [lx-sdk.sh](../../build/audit-20261215/lx-sdk.sh)。均为 64 CPU、110G、1800 s，组级亲和性、Ninja 并行度 48，目录分别为 S/build 和 P/build。更换文件系统后同样进度偏慢。二者不是模型所用 SDK。
* **正式 SDK** 来自 2572671 / cn11204，见 [pin.sh](../../build/audit-20261215/pin.sh) 与 [编译器启动器](../../build/audit-20261215/compiler-cpu.py)。使用已批准的独占 CPU，按 AF3 的 lx_cpu 资格集合给每个编译进程锁定一个核心。记录 48 个不同 CPU。P/pinned-build 下 Ninja 83 项约 216 s，安装在 P/pinned-sdk，Clang 23.1.7，Torch 2.14.0+cpu.sve512.bisheng.uv1，PyTorch runtime、通信、MPI、NUMA loader 均打开。节点、并发环境和启动方式有差别，无逐进程观测证明之前的编译都落在同一个核。
* 2572671 的模型预检拒绝该节点，原因是 flat 要求的 memory-only NUMA 不可用。日志还暴露环境中 editable 映射会优先解析到 ~/af3-torchneo。修复**本次测量环境**后使用 [import-guard](../../build/audit-20261215/import-guard/sitecustomize.py) 隔离重定向，检查实际导入路径。AF3 的 cpp 扩展与 CCD 资源复用集群安装和现有数据，非本次重新构建。该隔离方法不作为产品设计。长期须安装可验证的完整依赖并在 worker 检查来源。
* 2572830 / cn11280 与 2572834 / cn11307 通过物理拓扑检查，因旧环境缺少 orjson，在应用导入阶段失败。远端 PyPI 和镜像均未取得 wheel，改从本地取得 CPython 3.11 aarch64 wheel，通过 rsync 传至 P/wheels，安装到 P/deps，orjson 3.13.0。已有 safetensors 0.7.0。A/pyproject.toml 已声明这两项，需验证实际部署与项目声明一致；另有 zstandard 固定版本与无版本重复声明可清理。
* 本地 [dry-run](../../build/audit-20261215/lx-dry) 只验证参数。正式提交使用 AF3 仓内的 lx-run，支持 --mode batch --defer-cpu-binding，本机通用版不接受 batch。[提交脚本](../../build/audit-20261215/submit-model.sh)、[4r](../../build/audit-20261215/lx-model-4.sh)、[8r](../../build/audit-20261215/lx-model-8.sh) 给出完整参数。每作业 1 个驱动进程，drun + AF3 launcher 启动 4/8 个 rank，分别申请 148 CPU / 180G、296 CPU / 280G，5400 s。按顺序使用 configs/920f-lx-4r.toml 或 920f-lx-8r.toml，单 rank 36 计算核加 1 通信核，migrate，未选 SP2，未显式授权外部 DDR 池。每种 rank 数独立缓存根，均先跑 740aa 后跑 8j7f。

## 复现和验收协议

以下命令从 V 根目录执行。脚本直接对应本机路径，建议先把脚本与输入指纹放到相同目录层次的新实验目录，使用独立缓存和输出，避免覆盖本轮证据。不要把当前模型文件或私有数据加入版本控制。

```bash
D=build/audit-20261215
P=$(realpath "$D")
export PATH=/opt/anaconda3/envs/af3/bin:$PATH
export CC=/usr/bin/gcc CXX=/usr/bin/g++
bash "$D/x86.sh"
python -m pip install --target="$P/model-deps" --no-deps orjson==3.13.0 safetensors==0.8.0
export PYTHONPATH="$P/native:$P/model-deps:$PWD/../af3-torchneo/src"
g++ -std=c++23 -O3 -march=native -Iinclude -Iinclude/vecops "$D/rcp.cpp" -o "$D/rcp"
"$D/rcp"
for script in probes mapping lower pack jit_real; do
  VECOPS_CACHE_DIR="$P/pack-cache" OMP_NUM_THREADS=1 python "$D/$script.py"
done
bash "$D/bench.sh"
bash "$D/quiet.sh"
bash "$D/matmul.sh"
bash "$D/af3.sh" 740aa_4A5S 8j7f_a_289_b_289_c_289_d_289_e_20_1176_data
python "$D/outputs.py" "$D/af3-out"
```

[快照扫描](../../build/audit-20261215/inventory.py)、[依赖扫描](../../build/audit-20261215/deps.py)和[二次复查](../../build/audit-20261215/check.py)按这个顺序执行，默认将清单写到脚本所在目录。保留旧清单再生成新清单。每个实验先确认本机 CPU 空闲，关闭其他计时与编译干扰。复现 17 用 iter-control.sh，预期当前版本退出非零。

ARM 首次同步使用 rsync，不使用 --delete。以真实路径和组内已有 CCD 数据准备私有 P/af3-torchneo/src/alphafold3 的 cpp 扩展和 constants/converters 资源。先在独占分配中构建 P/pinned-sdk，明确配置 clang 和 clang++。脚本使用计算节点有效的 af3 环境。只在确认新根目录、两个节点可用后使用提交脚本，每次保存新作业号。以下是本轮具体动作索引。

| 动作 | 命令或脚本 |
|---|---|
| 倒数 | `~/.local/bin/lx-run submit --nodes 1 --ranks-per-node 1 --cpus-per-rank 1 --mem-per-rank 4G --walltime 300 --exclusive --cwd "~/tmp/vecops-audit-1215-run.Wt8JBI" --script "$D/lx2.sh"` |
| 独占编译 | [2572671 的批处理](../../build/audit-20261215/lx-model-2572671.sh)中 bash "$P/pin.sh"，正式提交时已存在 P/pinned-sdk.ready |
| 归一化 | `~/.local/bin/lx-run submit --nodes 1 --ranks-per-node 1 --cpus-per-rank 4 --mem-per-rank 16G --walltime 1800 --exclusive --cwd "$(cat "$D/lx-fast")" --script "$D/lx-micro.sh"` |
| 模型 | `bash "$D/submit-model.sh" 4` 与 `bash "$D/submit-model.sh" 8`，每组两个输入依次运行。工作目录、依赖及编译器以脚本为准 |
| 证据 | [取回](../../build/audit-20261215/fetch.sh)只取日志、位置、回执、排名与摘要。[复核](../../build/audit-20261215/read-arm.py)逐 rank 核对 36+1、核集合互斥、NUMA、模型配置及输出 |

### 从运行记录复查数字

[证据压缩包](../../build/audit-20261215/evidence.zip)中保留目录层次、脚本、原始日志、配置、排名、指纹和报告。将其解压到新目录即可查看数据。访问源码链接需有并列的 vecops-neo 与 af3-torchneo 工作区。包内不含源码全量备份、权重、坐标文件、完整置信度矩阵、编译产物或依赖安装。脚本含本次工作区的私有绝对路径，未对外发布。代码复测需另备匹配清单的源文件，不能用提交号还原未提交改动。采样和增量清单应分目录保存，check.py 若使用已有 snapshot 会先要求对应文件与清单一致。

在解压后的 vecops-neo 下执行以下两条即可复核 ARM 计时、核分配与摘要，无需访问集群或安装 Torch。

```bash
python3.11 build/audit-20261215/read-arm.py
python3.11 build/audit-20261215/compare.py
```

[低层文件比较](../../build/audit-20261215/coordinates.py)需要 NumPy 和三组原始坐标，在本机实验目录运行。若需从原作业恢复 ARM 坐标，可在有权限且原目录仍存在时运行 [cifs.sh](../../build/audit-20261215/cifs.sh)。[jobs.sh](../../build/audit-20261215/jobs.sh)只查询已经提交的作业。

### 正式配对门槛建议

这些阈值用于制定下一阶段验收，不是本轮实测结论，也不是用户预先指定的容差。

1. **固定比较对象**。B 为改动前两仓冻结快照，C 为候选。B、C 各自一套 SDK 和缓存。核实实际导入路径、依赖、编译器、向量状态、线程、NUMA、rank 顺序、通信核、模型输入和所有生效选项。优先同一物理节点内交错 B/C，保留 A/A 噪声。不得把旧项目盘的产物当 B。
2. **先验正确性**。对纯重构，同平台同版本数学策略，校验逐项输出与随机位流。每个模型点五个样本全比较。先去除确定无语义的时间戳，检查结构坐标、置信度数组、排名、缺失值、mask、失败行为和实际工作量。任何位差先定位首个算子或阶段。若有意改数学误差，再单独定义误差范围并对照参考。不得用仅最高排名相近放行，也不要求 x86 与 ARM 交叉逐位一致。
3. **分阶段计时**。每个输入与 rank 组合都报安装/首次编译、预编译、缓存命中、图准备、纯推理、提取与进程墙钟。所有 rank 记录，用同一阶段最慢 rank 和端到端关键路径判断，不求和重复计时。记录是否真有 11 次 Evoformer、migrate 每 rank 样本和步数、CPU/通信核实际亲和性、申请/准入/实际峰值、拓扑与跨 NUMA 流量。配置和启动回执不能证明运行期间所有线程始终留在指定核上。
4. **抽样和阈值**。微基准相同形状、线程与输出，推荐 9 轮起并交换顺序。模型六点各至少 1 次冷准备、3 对热执行。目标中位 C/B≤1，建议每模型点容差 3%、微基准 5%，报告配对比值与置信区间。置信区间跨容差或 A/A 本身噪声大时增加到 5–9 对再判断。用单侧上界判不劣，样本不足标记未判定，不允许平均掉某个模型点的实质下降。
5. **关键补充**。保留 SIMD 4096、归一化 769、单行投影、K 同桶错配、96 行 MSA、Triangle 8×2560 资源计划和主要 ABI 负例。每次结构改动只增加受影响的基准。记录生成源码、二进制大小、pack 与同步次数、峰值及首次加载成本。若纯推理持平但预编译、内存或工作量明显改变，单独解释和决定，禁止相互抵消。
6. **发布**。任何正确性失败、漏测、不可解释的负例或显著回退都阻止该批次宣称达标。按 B1–B7 最小变化回退。独立复算 B/C 并公开原始行和命令，不能靠加旧实现开关保留两套维护成本。
