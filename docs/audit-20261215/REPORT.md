<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# VecOps 与 AF3 跨仓审计

2026-12-15 · [破坏性重构方案](PLAN.md) · [TODO 逐项处置](TODO.md) · [删除清单和调用方](MIGRATION.md) · [测量与复现](VALIDATION.md)

**优先修正能产生错误结果的接口，再改变优化策略。** 在本机，打包了 K=3 的权重可以当成 K=2 静默计算，JIT 能把两个有可观察区别的调用归到同一个缓存项，AF3 的精度控制在正常和异常返回时都会改变调用方状态。三处问题的共同点是调用方能够观察到的信息没有进入执行契约。只改命名，或者把判断从 AF3 原样搬到编译器，都不会消除这些问题。

**版本说明**　运行期间两仓有并行更新。本文的实测及首轮统计指采样版本，后续工作区以第 20 节增量复核和[迁移清单](MIGRATION.md)为准。更新已移除 Triangle 的固定 8r×2560 放行条件和两个环境变量入口。切勿对新版重复做这些删除，也不要把本轮性能记到新算法名下。

## 重构前性能与输出基线

下表为预编译 / 纯推理秒数，各点一次。详见[本机与微基准](VALIDATION.md)、[ARM 分阶段计时与坐标比较](ARM.md)和[本地证据包](../../build/audit-20261215/evidence.zip)。本轮交付审计与重构方案，没有改动生产实现，不具备重构前后不回退的配对证据。

| 输入 | 本机 x86 1r | 920f-lx 4r | 920f-lx 8r |
|---|---:|---:|---:|
| 740aa | 204.94 / **164.00** | 404.28 / **84.81** | 351.75 / **59.66** |
| 8j7f | 261.28 / **385.32** | 380.44 / **209.09** | 365.56 / **136.71** |

30 份输出通过完整性检查，ARM 4r 与 8r 的 10 对样本导出坐标、置信度和排名一致。**跨平台差异需单列复查**。8j7f 的最高分样本均为 0，x86 与 ARM 对齐后全原子 RMSD 达 9.11 Å，主要来自 E 链相对位置。未证明与本报告的任何代码缺陷有因果关系。重构按相同平台、相同配置做版本配对。

建议先落地 B1 的 JIT、精度与分片修复，再按 B2 贯通 Linear 的生产、消费、图绑定与缓存失效。待结果等价，再移除旧入口和优化调度。跨仓依赖的迁移与每批退出条件见[实施方案](PLAN.md)。

## 范围与判据

V 指 `~/project/vecops-neo` 的 328bce4 加工作区，A 指 `~/project/af3-torchneo` 的 021fe775 加工作区。下文 L 为 V/python/vecops/language，K 为 A/src/alphafold3/torch/acceleration/vecops/kernels。扫描时两仓分别有 294、156 条 Git 状态记录。以[逐文件清单](../../build/audit-20261215/manifest.tsv)为准，含未跟踪且未忽略的文件，剔除已删除条目。没有覆盖用户改动。

| 扫描分组 | V | A |
|---|---:|---:|
| 文件内容纳入指纹 | 1,733 | 722 |
| 主代码、绑定、工具和构建脚本 | 796 | 418 |
| 上组换行数 | 232,758 | 91,162 |
| 测试 / benchmark / 配置 | 546 / 206 / 12 | 113 / 0 / 27 |
| 源码 TODO 行 | 32 | 31 |

A 的性能工具多在 tools，计入主代码。目录和扩展名规则见 [inventory.py](../../build/audit-20261215/inventory.py)。扫描涵盖两个仓库，人工追踪以 VecOps 全部子系统和 AF3 使用链为主。没有逐行复核全部文件、第三方内部实现、生成目录、历史实验数据或 AF3 的生物学模型本身。源码 63 行 TODO 全部有处置。另有一条 CIF 的 XXX 占位误中，文档旧 TODO 不计入分母。源码语义、构建产物、运行结果分别核对。静态扫描的命中数不能当缺陷数。

| 优先级 | 编号 | 风险 | 可核验依据 |
|---|---|---|---|
| P0 | 01 | JIT 热命中改变工厂结果 | 正负零、关键字次序两组冷热点 |
| P0 | 02 | 打包格式或逻辑形状丢失 | AF3 真实 pack → linear，K 错配仍返回数值 |
| P0 | 03 | 进程精度状态越过词法边界 | 成功、异常均复现，另有独立写入点 |
| P1 | 04 | 多层缓存的失效条件不同 | 模拟工厂和最小安装回执，未证明错误 DSO 执行 |
| P1 | 05–08 | 掩码、精度、形状、调度分散，优化容易破坏语义 | IR、生成 C++、数值探针、调用清单 |
| P1 | 09–12 | 资源决策、通信计划和模型绑定分叉 | 两条准备链、容量计算和历史作业 |
| P1 | 16 | AF3 分片小于一块时 eager 失败 | 长度 1 与块长 4、轴树广播、空输入 |
| P1 | 17 | 一组非空 pass 选项导致 cache-only 永久无法命中 | 原 benchmark 与只读对照 |
| P1 | 18 | 对照测试会漏掉次输出、别名和生命周期 | 重置各输出、构造负例并与正控配对 |
| P1 | 19 | 无调用的模块仍是严格权重契约的一部分 | 实际 checkpoint 头与加载器 |
| P2 | 20 | 配置摘要与可变容器可能不一致 | 独立策略对象、六组校准记录 |
| P2 | 13–15 | 兼容空壳、配置残留、构建与测试难维护 | 使用点、反向引用和删除前置条件 |

P0 表示优先补反例并阻止错误重用。P1 表示需在对应迁移前关闭的风险。P2 可随所属模块迁移删除。未发现证据能把 01–03 直接归因为某个既有 AF3 样本的错误。

## 01 · JIT 键没有保留可观察语义

[L/jit.py:17–35](../../python/vecops/language/jit.py#L17) 中，`**kwargs` 按原插入顺序递交给工厂，却排序后组成键。[expr.py:435](../../python/vecops/language/expr.py#L435) 的浮点叶以 Python 值比较，+0 和 −0 相等。读取符号位、枚举关键字都是合法的 Python 工厂行为。普通具名形参仍应按签名绑定。

| 工厂 | 第一次 | 第二次热命中 | 清缓存再执行第二次 |
|---|---|---|---|
| `math.copysign(1,x)` | +0 → 1 | −0 → **1** | −0 → −1 |
| `tuple(kw)` | a,b → (a,b) | b,a → **(a,b)** | b,a → (b,a) |

[复现](../../build/audit-20261215/probes.py) 直接执行 T.jit，工厂返回元数据，故无需模型或机器码即可证明缓存错误。进一步用[真实原生内核](../../build/audit-20261215/jit_real.py)写 int32 哨兵。正零、a,b 先写 1，随后换负零或反序均错误写 1，仅清装饰器缓存后两者都写 2。[实际输出](../../build/audit-20261215/jit_real.log)显示问题已传到执行结果。尚未证明持久化或跨 rank 污染。建议参数连同类型编码为不可变元组，浮点用约定字节序的二进制位，递归处理 tuple，保留可观察的变长关键字次序。动态维度的 observed 值只用于诊断，禁止工厂用它参与未入键的分支。不要把所有 str 都按 dtype 猜测，现有 normalize_value 连普通标签 "float32" 也会转成 DType。

## 02 · pack 和消费必须共享同一布局证明

实际路径为 [LinearVecops.prepare_native](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/modules.py#L103) → [registry.py:158–211](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/registry.py#L158) → [V/_weight_pack.py](../../python/vecops/_weight_pack.py) → [dsl_linear.py:81–107](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_linear.py#L81)。权重逻辑为 [N,K]，B 的计算视图为 [K,N]。生产端返回平坦 Tensor，消费端从输入尾维和 out_features 重建视图。合法容量只保证有位置存放数据，无法反推出原始维度。

* 本机 AMX，medium，权重两行 [1,2,3]、[4,5,6]，打包后 512 个 BF16 元素。全 1 输入 K=3 得 [6,15]，改 K=2 仍成功，得 [3,9]。16 列 × 32 个 K 元素是同一填充桶，不能用长度区分。[实测](../../build/audit-20261215/pack.log)。这是接口允许错误配对的证据，不代表当前模型正常绑定必然传错。
* K=0 时生产端得到空包，消费端 `reshape(-1,0)` 抛出歧义错误。约定 M 为前导维显式乘积；K=0 输出零乘积加原精度的 bias/residual 后执行 post-op，M/N=0 直接产生正确形状空输出。若特定入口不支持零维，则在构造时明确拒绝。
* 同类问题在 [attention.py:28–49、443–462](../../python/vecops/language/_library/attention.py#L443)。packed_blocks 只有二元组或三元组，检查 rank、dtype、块数和 ready 的长度，块长、原始尾长、源版本和所有者靠调用约定。lazy 标志是执行期可变状态，不应跨并行任务共享。缓存同形状的另一份 K/V、相同块数的不同 block_k 均应成为负例。
* `native_format()` 靠 platform.machine 选 AMX/SME，`native_b_geometry` 的非 amx 分支直接使用 SME 向量长度。AF3 又在 modules.py、registry.py、dsl_linear.py 各自判断可用类型和尺寸。硬件族、编译目标、OS 可用状态、VL/SVL、面板几何与工作量偏好是不同事实。显式非法格式应在查询处失败。C++ 的 Atom/Plan、DSL packed_view、图绑定必须从同一已选描述符派生。没有必要把每个后端写成运行时虚函数。

## 03 · 数值策略的作用域失效

[A/torch/util.py:201](../../../af3-torchneo/src/alphafold3/torch/util.py#L201) 把旧精度固定为 medium，且只在 except 恢复。medium → highest 正常退出后仍是 highest；high → highest 抛异常后变 medium。[观测](../../build/audit-20261215/probes.log)。[nn.py:219](../../../af3-torchneo/src/alphafold3/torch/nn.py#L219) 的 einsum 另写一遍，成功还原固定 medium，异常路径没有还原。model.py:289 又在 forward 写全局值，diffusion_head.py:81、121 和 distogram_head.py:33 使用上述上下文。prepared_cache.py:329、375 将当前精度纳入发现键，因而状态泄漏也可能改变缓存命中。

立即回归应覆盖正常、异常、双层嵌套、同进程连续模型、图捕获与恢复。短期在统一 Torch 边界读真实旧值并 finally 还原。目标是模型显式传计算策略，DSL 在编译时解析词法作用域，执行时不修改进程默认。ContextVar 只能隔离 Python 选择，不能隔离底层全局开关。并行的冲突策略需显式算子控制或进程隔离。

## 04 · 缓存层次越多，越需要统一失效条件

| 层 | 当前证据和失效风险 | 重构约束 |
|---|---|---|
| AF3 eager / 图 | [dsl_bindings.py:24–49](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_bindings.py#L24) 用无限 LRU 包住工厂，键只含工厂和特化实参。编图路径又走 constant marker。探针换工厂内部代次后旧绑定返回 1，直接查询返回 2 | 缓存由带代次的编译会话拥有，入口查一次稳定句柄。按实际向量状态、注册表和目标失效。探针模拟变化，未在真机切换 SVL |
| JIT | T.jit 还检查 vector token、registry、实现和函数身份，命中后可调用 debug 校验；外层命中绕过这些检查 | 不删热路径，只保留一个有完整契约的绑定缓存，Dynamo 导出携带同一守卫 |
| 安装准备 | [_installation.py:82–119](../../python/vecops/_installation.py#L82) 按 key、回执 inode 和 mtime 记忆 _find。合成回执初次有效，移走其临时必需文件后旧查询仍命中，新 _read 拒绝 | 已持有可执行对象与可供新进程恢复是两种状态。发布不可变代次，重开时校验所有引用和哈希。不要每次算子调用重新哈希 |
| 原生 DSO / 模型模板 | _installed_kernels.py 检查路径与哈希，_prepare_cache.py:133 验证 workers、桥与 manifest，prepared_cache.py:346–387 另算应用身份 | 这些校验有效，上一层的过期命中不能据此推断已经执行错误 DSO。将 discovery、prepare、bind、cache-only replay 分段记录 |
| 集体扩展 | A/torch/graph_collectives.py:15–52 无参 cache，函数内部另做编译器、源码、版本、构建目录和 rpath 管理 | 纳入构建会话，在 prepare 完成注册。若同进程固定加载唯一 ABI，后续不兼容切换须明确拒绝 |

强制破坏测试应包含缺一个 DSO、缺 Torch bridge、同名异内容、换编译器/SDK、路径迁移、同 rank 不同 group、非参与者先进入结果聚合。命中后再用只读缓存、禁用编译器的独立进程执行，才能验证完整性。

## 05 · 掩码与广播需要区分值、谓词和轴

[attention.py:14–23、54–72](../../python/vecops/language/_library/attention.py#L54) 的三件事分属不同层。bool 输入可直接构成谓词，数值输入需要明确非零语义；重复用的布尔 key mask 在特定目标上拓宽到 i32 是布局选择；没有 key mask 时 `scores == scores` 还隐含 NaN 排除。不能以删除一个 if 的方式合并三者。相邻的 masked_softmax 使用 where，pointwise 的 mask= 只接收谓词，二者应共享显式真值变换，同时保留 predicate-only 的低层约束。加入全遮挡、数字 0/−0/负数/NaN、全 True 与无 mask、无效 lane 读取的测试。对超出 finite-logit 契约的输入先定义是否拒绝，不宣称所有路径当前等价。

[ir/kernel.py:432](../../python/vecops/language/_compiler/ir/kernel.py#L432) 已按尾轴广播，动态维保留 broadcast_dim。[shapes.py:96](../../python/vecops/language/_compiler/frontend/shapes.py#L96) 插入长度 1 的轴，View 用零 stride，值形成 transform。例子 `[M,N] / [M]` 在 M=N 会静默按列除，M≠N 通常不合法。正确逐行除要 [M,1]。给 reduction 增加 keepdim，保留 expand_dims，禁止猜测轴。与 [Triton expand_dims](https://triton-lang.org/main/python-api/generated/triton.language.expand_dims.html) 和 [PyTorch 广播](https://docs.pytorch.org/docs/stable/notes/broadcasting.html) 的基本用法一致。A/dsl_common.py 的 canonical_contiguous、registry.py 的末轴规整、tensor_copy.py 的连续特例、V 随机切片的仿射折叠应共享轴描述，操作仍分开。reshape 允许发生拷贝，切片地址映射绝不允许重排逻辑随机序号。

## 06 · 数值等价要落实到操作和舍入点

1. [vec/Math.h:52–76](../../include/vecops/vec/Math.h#L52) 的 strict reciprocal 允许 1 ULP，默认还可把次正规输出刷零。本机 FP64 在 x=1.015625 时，rcp 为 `0x1.f81f81f81f81fp-1`，1/x 为 `0x1.f81f81f81f82p-1`。最大有限 FP32 输入对应 0 和 2⁻¹²⁸。在 [920f-lx 的 2572400](../../build/audit-20261215/lx2-rcp.log) 中，x=1+i/2048 的一百万个样本有 72 个 FP32 和 31 个 FP64 结果与普通除法不同。普通除法与近似倒数必须是不同 IR 语义。保留 softmax_inverse 的严格除法。sigmoid 的指数精度、归一化除法和 A/dsl_evoformer.py:466 的平滑计数应分别指定，不能让 exp 的 accuracy 顺带放宽其余舍入。
2. [library.py:53–80](../../python/vecops/language/library.py#L53) 已有 scale/bias，源码为乘再加。A/dsl_common.py:76 要求 fused_moments、unroll=4、显式 FMA，另一个 transition_norm 只选 moments。前者在模型中有 12 个调用，后者 8 个。把两者都机械内联到默认入口会丢信息。提供显式 affine contraction 选项，先比 IR、末位和尾块，再消除无策略的包装。例子 FP32 `(1+2^-23)*(1-2^-23)-1` 分步为 0，融合为 −2⁻⁴⁶。
3. T.fma 是现行 DSL 的有效拼写，L/dsl.py:210、frontend/parser.py:1039、conversion.py:240、primitives.py:386、CPU implementations.py:128 以及解释器都在使用，标量发 std::fma，向量发 fmadd。改为 fmadd 时同步 fmsub/fnmadd/fnmsub 的类型、inactive、符号、整数合法性、向量 tag、内建重写与调试。只删 DSL 旧拼写，C++ std::fma 必须保留。
4. math.py:103 将 preserve_exp_subnormals 层层传递；attention 和 sigmoid 有独立调用。作用域只提供默认，显式选项优先，非法组合在类型检查失败。区分 exp 输出策略、输入假设、硬件 FTZ、乘加收缩、累加 dtype。词法策略进 IR、图和缓存。不要给全部数学运算套同一个 strict 的误差表。
5. [L/_dtype.py:22–79](../../python/vecops/language/_dtype.py#L22) 已有 integer_min/max，暂缺完整浮点常量面；同时要核对 DSL 的属性白名单。pack_b_compensated 用除法先验防乘积溢出，但前面已有 `n+span-1`，不能靠后置检查保护中间值。需验证具体 lowering 是否已检查加法。正整数 ceildiv 用 q 加余数非零，带符号除法另立规则。容量使用 checked_add、checked_mul 和单位，补偿值保留 uint32 环绕。Grid 的 epsilon、负无穷和固定 qNaN 位型分别属于类型属性、数学常量和可复现位模式。

## 07 · 前端同时承担了契约、执行顺序和算法选择

* [parser.py:500、1499](../../python/vecops/language/_compiler/frontend/parser.py#L500) 将 static_assert 限于无前置语句且已证真的布尔常量，将 Python assert 捕获成 I.Assert。并非在宿主上执行 Python assert。静态 rank/dtype 可按主题合并并报出操作数，动态尺寸保留 preflight，依赖索引内容的检查必须在执行中发生。[Triton 静态断言](https://triton-lang.org/main/python-api/generated/triton.language.static_assert.html) 和 [device_assert](https://triton-lang.org/main/python-api/generated/triton.language.device_assert.html) 可借鉴阶段命名，生产安全检查不能随 debug 关闭。
* A/dsl_atom.py:83–101 若启用 check_bounds，会先生成各块 bad_index，单程序归约后再 gather。现行检查覆盖所有 index，包括 mask=False。生成 IR 确有三个 Grid，cpp/grid.py:12 已识别单程序串行。去掉 workers=1 与删掉整个阶段风险不同。目标是显式阶段依赖、失败时输出尚未写入。跨 grid 的 happens-before 必须在 fusion 前后都可验证。
* `T.as_value` 调用 matrix_operand(..., allow_scalar=True)，不意味着始终拷贝。应集中定义 View 的读时点、已读值幂等和 packed 的消费限制。L/_library/math.py:170 的 rank、axis、order 是元编程；T.unroll 展开 Python 结构。动态 shape 的行数乘积、transpose 后的地址变换、缓存与行循环仍可能有运行时开销。可提供支持空序列恒等值 1 的 shape product，并保留溢出检查。
* L/_compiler/backends/cpu/policies.py:9 提供 5 个具名注意力决策。frontend/primitives.py:28 用 .get(name,False) 静默接受错误名字，内部 DSL 探针故意写错名称后发出常量 2。它是私有原语，公共 T 并未导出。将算法选择放在有类型的计划阶段，保留 helper 的可见计算体。未知字段构建失败，合法不选时给出原因。
* parser.py:671 默认 unroll=2，并记录是否显式。passes/kernel/unroll.py:43–64 对控制流、写依赖和非常量 step 另行处理，loop_versioning.py:64 还消费 unroll=1。本机简单 37 元素循环默认和显式 2 的源码哈希相同，显式 1 不同。这不能外推到含 break 的注意力循环。SME packing 的 `chunks-index>4` 包含 T.serial 变量，移动分支会把判断放进每行。先证明循环不变和预取地址有效，再由编译器外提，不能假设全部 constexpr。

[调用清单](../../build/audit-20261215/calls.tsv)中，V 主代码的 T.serial 有 151 处，106 处写明 1，只有 1 处用默认。A 主代码有 54 处，48 处用默认，增量复核为 52 处中 48 处用默认。一次全局默认变更反而更易影响下游模型。先将显式禁止展开、指定因子、未指定三种状态带到计划，记录最终选择。定向结果见[两种 ISA 的相同消融](ARM.md)。

## 08 · 随机流、张量前端和图重复执行

[V/ops/random/_key.py](../../python/vecops/ops/random/_key.py) 使用 BLAKE2b 在宿主生成版本化 seed、路径和子流。内核 _kernels.py:15–35 在 Threefry 高计数位区分 bits、uniform、normal。A/model/inference_random.py:51–115 按层、步骤、样本准备 words；flat_key 从 Tensor 读 origin/k0/k1。没有证据表明每个元素做 BLAKE2b，Python 派生是否在捕获热区仍要分段计时。[JAX PRNG 设计](https://docs.jax.dev/en/latest/jep/263-prng.html) 的共同点是按键拆分和计数器，不代表相同派生算法或兼容序列。

保留算法版本和域分离，核心提供不可变 Key、Slice、StreamDescriptor 与填充操作，torch 适配层处理 out、device、contiguous、FakeTensor 和注册。冻结 dataclass 内用 object.__setattr__ 初始化是合法做法，改用工厂传全字段即可避免手写初始化。不要去掉 frozen。A/torch/util.py:180 的 collapse 是区间 reshape；_key.py:176 需要判定 stride 等式、单例、负步长和原始全局偏移。共享的是布局分析，返回值契约不同。新增随机测试应比较稠密结果的切片与分片独立生成，重放时替换 words，不同 rank 分配仍应得到相同逻辑样本。

## 09 · C++ 层的共性与合法特化

* 保持 vec 公共入口、共享 details、ISA 特化三层和定义顺序。生产扫描未发现 vec 外直接 include vec/details 的新增必要性。DataAccess.h 约 6,143 行，仍借用 Vec.h 暴露的请求解析。提取公开的访问能力查询和请求规范化，禁止靠把 details 改名为 public 解决边界。Meta 的静态证据、Tensor 布局、DataAccess 转换和 DSL 运行期 guard 需要同一组负例，而非强行共用同一种 IR。
* [IntegerGrid.h:38](../../include/vecops/vec/details/random/IntegerGrid.h#L38) 和 [sve/ConversionMemory.h:63](../../include/vecops/vec/details/sve/ConversionMemory.h#L63) 分别推导工作 Tag 能否表示。可变 VL 下 4 word 半精度扩成 8 word FP32 可能不可实例化。先按架构和 fixed/scalable 求 trait，再递归拆分与拼接。谓词、尾部、lane 序号和随机计数器都要同步。对依赖 word ordinal 的转换/内存操作，禁止直接复用 word 0。
* x86/Memory.h:728 的 i64 offset 子字 gather 仍需合法的逐 lane 路径。禁止无范围证明地截成 i32 或跨页过读。SME Backend.h:562、1223、1443 的 fp16 widening、FP64 wrapper 布局和普通 SVE MMLA 是不同问题。对有相同输入契约的 widening 操作抽统一能力；FP64 按 HAS_SME_F64F64 分支审查，独立 TU 做二进制布局对照。MMLA 复用 MOPA 布局，验证 VL≠SVL、混合符号与边缘后才考虑提升为共享接口。
* [跨层 include 候选](../../build/audit-20261215/private-includes.tsv) 包含同模块实现文件，不能按行数判违规。已核实跨仓 K/resources/GridTaskSchedule.h:6 直接用 runtime/detail/ControlSlots，AMX 和 SME Atom 依赖 execution/details 的资源，ops/Matmul*.h 引用 matmul/details 计划。资源持有、隔离粒度、队列 reset/claim、矩阵执行计划应成为少量稳定协作接口。ISA intrinsics 留在后端。

## 10 · 内存和通信要共享一个可验证的生命周期

沿 A/torch/memory_policy.py → V/memory/placement.py → graph/prepared.py → planner/compiler.py → C++ capacity ledger 与共享映射追踪。以下设计风险有源码落点，未在本轮证明越权或泄漏。

1. install_framework_allocator、working_empty、graph._replay.py:1300–1345、graph/prepared.py:1367–1404 回答了相近的池、消费者与激活问题。单图和模型两套路径都手接 configure/probe/finalize/rewrite。模型路径额外处理多个 provider、框架窗口和 layout cache。统一的是准备协议，不能把单图的单 provider 限制带进模型。
2. planner/compiler.py 横跨放置、重排、描述、绑定和 close。graph/prepared.py 反射检查 prepare_model 参数，又直接设 1 MiB slack 和 4 MiB quantum。把搜索启发式下沉至规划器。布局命中只产生候选，使用当期快照和精确额度重新准入。失败时拒绝已越出 grant 的候选，先撤销所有临时租约再重试。保留零需求窗口的集体参与语义。
3. 当前 [export_backing_range](../../python/vecops/planner/compiler.py#L2893) 已按逻辑地址返回多片；[Mapping.h:88](../../src/comm/shm/Mapping.h#L88) 的单段条件约束每个 slice。应测试跨两片的非零 offset、洞、重复物理页、尾部对齐、所有者提前关闭、发送失败后的释放。不能沿用旧的“整块只能一个 backing”结论。虚拟连续不保证物理连续，pool 可选不保证实际落页。
4. A/dist.py:513–539 的世界复用和命中先本地返回。仅首次建组需全局协商，不能为统一而在 cache hit 也握手。超时属于当前键；同 ranks 不同 timeout 在队员已分流时有再次触发建组的风险。提前枚举 group、成员、epoch 与创建次序，执行期只能查已准备的句柄。验证 8r 中 5 个样本所有者继续执行、其余先聚合的情况。失败须先证明本地及远端停止访问再回收。
5. V/graph/_replay_arena.py:11 在 leases 非空时拒绝，否则返回字典和四个空容器。_replay.py:1433、2607 继续计算空集合及统计。移除失效路径，在 capture 边界保留拒绝。borrow_readonly_state 的其他消费者、输出可借用、原位 donation 与框架存储所有者必须各自查证，不能整组删除。

## 11 · AF3 调度中隐藏的特例（实测版本）

本轮 ARM 独立快照中，K/../distributed.py:203 用 peer_consumer、8r、2560、BF16、等长 shard 和 64B SVL 放行。实际 K/dsl_triangle.py:387 分批 all_gather，再执行按 channel 分工的内核。单通道收齐 8×320×2560×2 B = 12.5 MiB，128 MiB 平分后收集区只能放 5 个通道。C128 要 26 批，计算并发还可能再受 pack 限制。旧名字无法保证仍有 peer 直接消费。这个分支不由 768 和 1280 两个桶覆盖。

另一个工作流的[独立同节点记录](../../../af3-torchneo/docs/20261215_lx2_regression/REPORT.md)在 2571766 上给出短轮稳态 62.730→36.943 s。它同时改变批宽和可用 worker，不能据此规定所有 shape 的最优预算，更不能归为本次两点收益。应在计划中同时表示有效并发、物理暂存、收集次数、面板重用与路由。对 8×2560 增加小型计划回归，保留用户指定的六个模型点。

相同设计问题延伸到 Linear 的 pack_mib、Grid 的 weighted 临时区。dsl_bindings.py:578、599、655、673 在普通路径读取配置，带 residual 的路径有独立 128 MiB 值。不要用全局一个常量替换三个预算。把完整资源需求和可分块维度交给同一个规划器，记录哪项约束限制了并行度。

## 12 · 跨仓适配层存在多份算子签名

[AST 清单](../../build/audit-20261215/bindings.tsv) 显示 10 个 _run_* 未读取 ComputeType，另有 3 个同样丢弃 OuterChannels。与 distributed Grid 的显式 FP32 校验不一致。若仅支持 FP32，就把它作为声明约束，在注册处拒绝不同值，删除下游形参；若可变化就进工厂和特化键。registry.py 约 2,825 行，既规范化、分配、选择精度，又组织通信、缓存、随机状态。将模型参数和代数交给 AF3，形状、输出、别名和后端选择交给 VecOps，绑定层只做 Tensor 编解码。私有依赖不只在 DSL，见[逐点迁移表](MIGRATION.md)。

**依赖也存在反向穿透。** [V/graph/_template.py:26–31](../../python/vecops/graph/_template.py#L26) 通过命名空间直接接受 alphafold3_native，其他外部算子检查注册项及 materialized。导出与恢复在 278、615 行使用该查询。模型层又读捕获对象的私有属性并构造相同的命名空间。新增同名前缀的算子不等于具有稳定实现、可重定位参数和完备副作用。它只绕过这一项检查，不能直接推断其余检查也被绕过。用外部算子注册的精确 schema、版本、效果和构建凭证取代命名空间特判。加入未知同前缀算子、未物化算子、版本变化和可恢复正控。

## 13–15 · 旧接口、部署和测试

* util.py:78 的逻辑右移把输入值用于计算 mask。int32(−1) 右移 1 实测为 3，期望 2147483647。未找到业务调用，连同限制 start_dim≤4、标记 buggy 的 vmap_slice 进入删除清单。保留实际调用的 collapse，另补空维测试。
* run_alphafold.py:71、452、1420、1526 分散决定设备，config、util.DEFAULT_DEVICE、分布式初始化和运行参数可能出现四份状态。用解析完成后的运行配置在创建模型前一次验证输入、设备、进程组和策略，再 materialize。移动校验时保持 rank 失败协商，不能让一部分 rank 越过初始化。
* 旧接口还包括 graph/template 双读、memory_state 纯转发、TensorDef.output、CMake 测试分片旧标记。仅在能力失效后删除其替代分支。编译器已知缺陷的窄探针应在工具链准入层有明确退出条件，不能把“去 workaround”解释为移除编译正确性保护。
* [Ruff 原始记录](../../build/audit-20261215/ruff.log) 有 335 个诊断，包含 fixture 同名、同步调用闭包和明确 del 造成的误报。prepared.py:589 的 activate 在 del admission 前同步执行，compiler.py:1849 的排序在 except 内立即完成，均不按未定义变量上报。对捕获后延迟执行的闭包应以真实延迟调用做证。性能测试中 dsl_iteration.py 的 off 同时改变两项策略，且输出 JSON 列表，脚本不会依据 .csv 后缀改变格式。归因测试应单独开关两项并校验所有有副作用的输出。
* 实测中出现了三种独立的部署偏差。旧 editable 安装能抢先解析另一目录的源码，项目虽声明 orjson 但节点环境未安装，通用 lx-run 与项目版接受的模式也不同。见 [ARM 首次失败与恢复](VALIDATION.md)。将源码身份、扩展位置、配置及其引用的外部文件、加载器与调度器能力列入同一份可核验清单。在 worker 上核验实际路径和内容，不把临时导入拦截器放进产品。

## 16 · AF3 分片函数跳过了自己的轴规范化

[model/components/mapping.py:158–230](../../../af3-torchneo/src/alphafold3/model/components/mapping.py#L158) 注释掉 _expand_axes，以单个 in_axes 映射所有位置参数，再取最大长度。文档仍承诺轴树和 None 广播。普通执行用 torch.arange 枚举整块，indexed、预编译、FakeTensor 用 range。长度 n 小于块长 s−1 时，前者对负上界抛错，后者生成空序列，形状探测可能成功而实际执行失败。

[独立反例](../../build/audit-20261215/mapping.py)强制 enabled，纯 Torch CPU 结果见[日志](../../build/audit-20261215/mapping.log)。n=5、s=2 恒等函数通过；n=1、s=4 报上下界与步长不符；(0,None) 加广播标量报 tuple 与 int 不可比较；n=0、s=2 也失败；s=0 到整除才失败。A/model/model.py:505 使用 indexed，modules.py:858、1016 用负轴，inference_subbatch 依赖同一入口。没有证据表明已测模型输入触发上述无效尺寸。

把此处和 TODO 37 一起处理。若不支持树轴，统一缩窄签名、文档和 sharded_map；若确认有调用则据 tree spec 展开。建议先支持实际调用的整数轴和显式非分片参数。所有 mapped 叶要求长度相等，轴按叶规范化并检查，块长为正。以同一份 (start, length) 计划供 eager、indexed、元数据调用。对 n=0 定义输出协议或在进入前拒绝，对 n<s 仍调用一次。预编译只复用相同特化的形状，不把第一块的值冒充不同起点的数据。
## 17 · benchmark 的 cache-only 承诺当前无法兑现

对已成功生成并计时的 [dsl_iteration.py](../../benchmarks/dsl_iteration.py#L68) 再跑相同参数，新增 --cache-only 并更换结果文件。原脚本的[对照日志](../../build/audit-20261215/quiet/control.log)在 prepare_lowerings 失败。另用[只观察命中的探针](../../build/audit-20261215/cache_diagnosis.py)核对 size=257 的三路请求，[实际记录](../../build/audit-20261215/cache_diagnosis.log)如下。

| 路径 | shareable | 查询 | 目录结构 |
|---|---|---|---|
| DSL 默认 | True | 命中 | f8579ce5…/sources.json |
| DSL 关闭融合和多规约 | False | 未命中 | 0f7c9fa5…/95079a51…/sources.json |
| C++ | 不走该 DSL 查询 | 在前一步中止 | 本次不能由此判 C++ 缺件 |

[L/_compiler/driver.py:58、88、104、197](../../python/vecops/language/_compiler/driver.py#L58) 将所有非空 options、非默认 pipeline、debug、外部 pass 一并排除在共享之外。未共享的源码写入内容散列子目录，读取直接返回 None。benchmark 还要求缓存可用，因此即使冷跑成功，包含 off 的请求也无法恢复。给同名文件补软链不能改变读取逻辑。该现象不说明 AF3 当前请求也使用非空 pass_options。

建议将“内建、确定且可规范化的选项”编码为带版本的值，与任意 Python 回调分开。不可复现的声明应在 prepare-only 之前明确报告不支持和具体原因，移除虚假的命令承诺。回归使用独立进程、相同参数、只读目录、禁编译，验证默认和 off 分别命中、改一个选项仅对应组未命中。编译选项及执行可用性单独报告。

## 18 · 正确性防线及必须保留的反例

* [Executable.cpp:258–323](../../src/runtime/Executable.cpp#L258) 检查秩、stride 数量、大小、设备、读写权限，最后验证维度关系。零元素允许空指针。这个顺序使访问 relation 的 axis 有前置保证，重构不得只保留前端 assert。它不能凭平坦包的物理形状推回原 K，所以 02 应在有逻辑描述符的地方解决。
* [Provider.cpp:146–188](../../src/runtime/Provider.cpp#L146) 的一般落盘路径比对输入 manifest 和 specialization，安装路径查表。[Operator.cpp:341](../../src/runtime/Operator.cpp#L341) 再核对 operator_name 与特化。发布使用临时目录、rename 和缺库修复，resolve 在拿到 writer 后再读一次。不要把“有库文件”当充分条件，也不要把上层安装探针失效推断成所有 Provider 都无校验。
* [HostEvents.cpp:193–239](../../src/memory/HostEvents.cpp#L193) 将终态和 accesses_stopped 分开，取消回调仍活动时会阻止宣布停止。合并事件保留各子事件的停止条件。释放检查见 399、418 行。把这些事实提升为计划与通信的共同前置条件。测试某子事件已失败、另一个仍读缓冲区，禁止见到失败即提前放行。
* [dsl_iteration.py:114–128](../../benchmarks/dsl_iteration.py#L114) 每种实现写相同缓冲区，只查选定输出。SIMD 路径对外可见的 B 属于 inout，C 正确不足以证明 B 写回。切换实现前重置 NaN，逐个检查 B、C、规约结果与扫描结果，补测未写或复用上一个实现输出时能否被发现。
## 19 · 模型结构的 TODO 要连 checkpoint 一起核对

用[只读头部脚本](../../build/audit-20261215/model_meta.py)核对本轮两个输入共用的权重，保留[键名、类型和尺寸](../../build/audit-20261215/model_meta.log)，没有读取或导出这些参数的数值。三处容易误删或误判。

* [atom_cross_attention.py:94–133](../../../af3-torchneo/src/alphafold3/model/network/atom_cross_attention.py#L94) 定义有后缀和无后缀两套 row、col、offsets、distances。前向 281、283 用 _1，A 的 VecOps 模块 457–459 也读取 _1 和 valid。无后缀四个名字在 src 的直接引用只见声明。但 diffusion_encoder 与 evoformer_conditioning 两组都在 checkpoint 中保留两套，row/col 是 [128,16]，offsets 是 [3,16]，distances 是 [1,16]。**没有业务调用不等于可直接删参数**。[checkpoint.bind](../../../af3-torchneo/src/alphafold3/model/checkpoint.py#L102) 严格加载。若删除模型字段，离线转换模型参数清单时必须逐项核对已知来源、维度和用途，发布单一新格式。绝不能打开 strict=False，或把未证实等价的两套权重按形状合并。
* Decoder 的 atom_features_layer_norm 现有 checkpoint 是单个 [128] F32 weight，未见对应 bias。其无偏置声明与该实例一致。保留非默认宽度、参数缺失或额外和不同 dtype 的负例。
* [template_modules.py:310–339](../../../af3-torchneo/src/alphafold3/model/network/template_modules.py#L310) 的最后一项使用 query_num_channels。441 行只准备前八组，452–453 行再计算 query 的归一化和末项投影。实物 query_embedding_norm 的 bias 与 weight 是 [128] F32，template_pair_embeddings.8.weight 为 [128,64] BF16，符合当前输入 128 到输出 64 的声明。此处“wrong shape”在这份配置上没有得到支持。回归使用非 128 查询宽度、不同 shard_size 与 num_res，先验证三轴约束，再删除误导注释。

该结论只适用于所核对的权重格式。运行时接口允许破坏式替换，模型数据仍要提供一次性的可验证迁移，保留原权重文件。

## 20 · 并行更新后的复核

基线快照保留不动。对照[变更路径](../../build/audit-20261215/drift.tsv)和[后续清单](../../build/audit-20261215/current/manifest.tsv)，从 ARM 作业独立目录只读取回变动的 16 份生产、配置和工具文件，SHA-256 全部匹配首轮清单。已重扫后续工作区。原 TODO 51 的注释移除，61 改行号，现有 62 条。[增量扫描后](../../build/audit-20261215/current/drift.tsv)测试、文档和工具仍有变化，分布式模块将 local_team_width 补入 __all__。两次扫描不能代表此后任意时刻的 HEAD。

**已有改善。** A 已撤去固定 8r×2560 判定、旧 Peer 与 ChannelSource C++ 资源和 source pack 环境入口。现由 [分派](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/distributed.py#L203)、[几何](../../../af3-torchneo/src/alphafold3/torch/triangle_channel.py#L54)、[分批收集](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_bindings.py#L434)和[内核](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_triangle.py#L305)协作。组内线程数不一致时 [local_team_width](../../python/vecops/distributed/__init__.py#L241) 不返回局部猜测。关注压紧尾批、原位写之前 A 已打包、跨 rank 分支一致、输入转置和恢复方向，以及是否必须把每通道选择绑定到一个工作线程。

| 序列长度 / C128，36 工人 | 4r 计划 | 8r 计划 |
|---|---|---|
| 768 | 不入选 | 不入选 |
| 1280 | 宽 32，4 批，收集 100 MiB，pack 56.25 MiB | 不入选 |
| 2560 | 不入选 | 宽 32，4 批，收集 400 MiB，pack 112.5 MiB |

[探针](../../build/audit-20261215/delta.py)与[记录](../../build/audit-20261215/delta.log)。只调用几何函数，未验证运行时进入该分支。即使两种分配各自满足 512 和 128 MiB 默认限制，仍需在实际重叠区间核验总峰值，并用实际 packed_size 和线程槽验证分配量。若单个候选超过当前预算，应比较更窄批次或更少的 pack 槽与 exchange 实测代价。布局证明也需要取自已验证设备能力，避免组内一部分 rank 认定 SME 可用，另一部分进入不同 collective。

**共享页校准。** V 新增 [Policy.profile_path](../../python/vecops/distributed/config.py#L107)，[A 通信配置](../../../af3-torchneo/configs/920f-lx-communication.toml)引用相邻 JSON。启动时按内容摘要核对所有 rank，工作负载的 [tuning.context](../../python/vecops/distributed/tuning.py#L107) 剔除 profile，避免校准键自引用。两个配置的逻辑组上下文相同符合这个目的。物理执行时 [prepare](../../python/vecops/distributed/_shared_lowering.py#L610) 还要重验站点、放置、平台与成本。用自带的 6 组时延单独调用 _choose，5 组满足默认 5% 阈值。不能由此声称模型命中 5 处，或断言已加载旧物理路线。验收需要在同一逻辑模板上切换无表、有效表、同名改内容、跨 rank 表不一致，核对实际 route、资源绑定与跨进程恢复。

**仍有缺口。** Policy 虽为 frozen dataclass，communication 仍是可变 dict。探针在独立对象上把 minimum_gain 从 0.05 改成 0.99，逻辑上下文摘要未变，满足阈值的记录从 5 变为 0。这是配置对象可失配的反例，生产 _create 自己从路径加载，未发现正常入口会这样篡改。建议解析后把嵌套容器转换成不可变值，所有派生配置重新计算语义指纹，不把文件路径塞进工作负载键。把最终选中路线和具体映射纳入物理绑定验证。

[本机后续快照测试](../../build/audit-20261215/current-tests.sh)使用同一 x86 原生 SDK 和更新后的 Python 源码。[18 项 Triangle 通过](../../build/audit-20261215/current-triangle.log)，含几何、独立额度、派发和模拟收集，另 4 项未选。相同环境下运行 `python -m pytest -q python/tests/test_shared_calibration.py`，[15 项通过](../../build/audit-20261215/current-calibration.log)。这些用例不能替代真实 SME 或跨 rank 性能复测。B5、B6 应直接使用新入口，先复测 8j7f 4r，再确认其余 5 个点，不恢复旧的特例。
