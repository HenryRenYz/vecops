<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# TODO 逐项处置

按源码行而非问号数量计。序号 1–32 属于 VecOps，33–63 属于 AF3。保留首轮编号。复核两仓现有 62 条，原 51 已移除，61 已更新行号。见[复核命中](../../build/audit-20261215/current/todos.tsv)。下列动作是建议，执行前以[验收要求](VALIDATION.md)为准。[原始命中](../../build/audit-20261215/todos.tsv)含一条排除的 CIF 占位。

## ISA、绑定和实验

| ID | 入口 | 处置与验证 |
|---:|---|---|
| 1 | [MatmulMMLAExperimentBench.cpp:202](../../benchmarks/ops/MatmulMMLAExperimentBench.cpp#L202) | 隔离 MMLA 实验，检查与生产 segment 路径的区别。保留可复现正控，失去独立覆盖后删构建选项和实验叶。 |
| 2 | [Backend.h:562](../../include/vecops/matmul/details/kernel/sme/Backend.h#L562) | FP16 widening FMA 提升的条件是低高半区映射、尾谓词和融合舍入一致。与 K 尾分支配对测。 |
| 3 | [Backend.h:1205](../../include/vecops/matmul/details/kernel/sme/Backend.h#L1205) | 此处指向同一 FP64 门控，不另开算法。用编译目标矩阵核对注释。 |
| 4 | [Backend.h:1223](../../include/vecops/matmul/details/kernel/sme/Backend.h#L1223) | 在有无 F64F64 两种构建中分别比较独立 TU 和当前 wrapper 的代码大小与未变融合算子时间。 |
| 5 | [Backend.h:1443](../../include/vecops/matmul/details/kernel/sme/Backend.h#L1443) | 保留普通 SVE 与流式 SME 的域区别。MMLA 拼 K 组测试须覆盖 VL/SVL 不等、余数及符号。 |
| 6 | [IntegerGrid.h:35](../../include/vecops/vec/details/random/IntegerGrid.h#L35) | 把 split_uniform_work 与 ConversionMemory 的可表示性查询放到同一 trait，先判断再实例化，并验证 4→8 word。 |
| 7 | [Memory.h:728](../../include/vecops/vec/details/x86/Memory.h#L728) | 保留正确的逐 lane 寻址。仅当全部活动地址有 i32 证明时尝试收窄，测试 i64 极值和保护页。 |
| 8 | [module.cpp:172](../../python/bindings/module.cpp#L172) | 模块入口限制 CPU。设备、布局、所有者由适配器提供，无新设备需求时删除前瞻性分支设想。 |

## Attention 和调度

| ID | 入口 | 处置与验证 |
|---:|---|---|
| 9 | [attention.py:72](../../python/vecops/language/_library/attention.py#L72) | 统一数值转谓词，分离复用 mask 的物理拓宽。检查全真和无 mask 在 NaN 域的差异。 |
| 10 | [attention.py:98](../../python/vecops/language/_library/attention.py#L98) | 删除 DSL fma 名，四个有符号变体共用签名和语义；同步解释器、标量与向量发射和 AF3 四处。 |
| 11 | [attention.py:210](../../python/vecops/language/_library/attention.py#L210) | 将逻辑 pack 值与写入指定 backing 分开。lazy ready 与 K/V 绑定，拒绝共享可写状态。 |
| 12 | [attention.py:231](../../python/vecops/language/_library/attention.py#L231) | 保留插轴与尾维广播，提供 reduction keepdim。方阵反例必须能区分按行和按列。 |
| 13 | [attention.py:246](../../python/vecops/language/_library/attention.py#L246) | 含 break 的循环按有序依赖处理。用 IR 和真实消融决定提示，禁止全仓无条件改 1。 |
| 14 | [attention.py:253](../../python/vecops/language/_library/attention.py#L253) | SME 路径有显式 gate。改为查询已选 B 描述符的 span、pitch，去除重复格式假设。 |
| 15 | [attention.py:401](../../python/vecops/language/_library/attention.py#L401) | 同组静态条件可 and，按 Q/K/V/rank 分组报错。无效 rank 时不得提前索引不存在的维。 |
| 16 | [attention.py:413](../../python/vecops/language/_library/attention.py#L413) | 区分编译时必证、调用前检查和数据依赖检查；动态尺寸不能改成静态证明。 |
| 17 | [attention.py:462](../../python/vecops/language/_library/attention.py#L462) | 私有策略查询是真实存在的内部入口。改为强类型计划，未知名报错，显式算法选择保留。 |

## 数学与布局

| ID | 入口 | 处置与验证 |
|---:|---|---|
| 18 | [math.py:21](../../python/vecops/language/_library/math.py#L21) | 严格除法保持原舍入，rcp(strict) 允许 1 ULP 和默认 FTZ。见实测。 |
| 19 | [math.py:38](../../python/vecops/language/_library/math.py#L38) | sigmoid 的 exp tier 与除法独立。保留稳定路径及正负无穷、负零、NaN 控制。 |
| 20 | [math.py:45](../../python/vecops/language/_library/math.py#L45) | as_value 统一视图和计算值。明确何时读、不重复读、能否传 packed view。 |
| 21 | [math.py:103](../../python/vecops/language/_library/math.py#L103) | 词法浮点配置在前端解析并固化到 IR 和身份；不能改变硬件全局状态代替。 |
| 22 | [math.py:175](../../python/vecops/language/_library/math.py#L175) | 轴次序是展开的元数据。验证生成代码中仅有实际处理行和块的循环。 |
| 23 | [math.py:179](../../python/vecops/language/_library/math.py#L179) | 统一受检形状乘积。空元组为 1，零维、动态上界、溢出分别测。 |
| 24 | [math.py:248](../../python/vecops/language/_library/math.py#L248) | 保留一个 softmax 核心，显式规定 mask、全遮挡、accuracy 和 strategy，再删双入口。 |
| 25 | [packing.py:156](../../python/vecops/language/_library/packing.py#L156) | 复用 DType 限值，补齐访问白名单和 checked geometry。不要改变补偿侧模 2³²。 |
| 26 | [sme_packing.py:15](../../python/vecops/language/_library/sme_packing.py#L15) | prefetch 含运行期索引，先做块级谓词外提对照，验证每行无重复分支再删 wrapper。 |

## 随机流

| ID | 入口 | 处置与验证 |
|---:|---|---|
| 27 | [__init__.py:147](../../python/vecops/ops/random/__init__.py#L147) | 保留 Torch 设备/输出验证，移入适配器。图重放从三字 Tensor 读取实际流。 |
| 28 | [_kernels.py:18](../../python/vecops/ops/random/_kernels.py#L18) | 把随机模板及缓存键一起改 DType，含 float64 分支、schema 与 torch_kernel 名称。 |
| 29 | [_kernels.py:20](../../python/vecops/ops/random/_kernels.py#L20) | 域编号参与随机序列。用有固定值的枚举并锁定黄金向量。 |
| 30 | [_key.py:10](../../python/vecops/ops/random/_key.py#L10) | 宿主 seed/fold/split 哈希与设备采样分层。保留已有序列，单独测每步词路径构造。 |
| 31 | [_key.py:158](../../python/vecops/ops/random/_key.py#L158) | frozen 自定义初始化要求绕过普通赋值。可用工厂创建，不要开放可变键。 |
| 32 | [_key.py:176](../../python/vecops/ops/random/_key.py#L176) | 共享仿射合并判据，保留随机切片原点、负 stride 和由内向外解码顺序。 |

## AF3 启动和模型

| ID | 入口 | 处置与验证 |
|---:|---|---|
| 33 | [run_alphafold.py:71](../../../af3-torchneo/scripts/run_alphafold.py#L71) | 把 use_cpu 等 flags 归并成配置解析入口，拒绝矛盾选项。 |
| 34 | [run_alphafold.py:452](../../../af3-torchneo/scripts/run_alphafold.py#L452) | 设备由 RunContext 和输入显式传递，先迁移全部 DEFAULT_DEVICE 消费者，再删全局写。 |
| 35 | [run_alphafold.py:1420](../../../af3-torchneo/scripts/run_alphafold.py#L1420) | 设备日志在解析后由主 rank 记录一次；去掉重复布尔比较。 |
| 36 | [run_alphafold.py:1526](../../../af3-torchneo/scripts/run_alphafold.py#L1526) | 统一设备枚举、单卡选择、分布式初始化与错误协商。CPU 不应触发 GPU 依赖。 |
| 37 | [mapping.py:57](../../../af3-torchneo/src/alphafold3/model/components/mapping.py#L57) | 轴树 flatten 需保留 None 叶和 kwargs 结构。对照混合 tuple/dict、非法前缀与零叶。 |
| 38 | [model.py:290](../../../af3-torchneo/src/alphafold3/model/model.py#L290) | 模型中局部 BF16 常量与全局精度容易混淆。分开存储、累加、输出和 checkpoint 转换。 |
| 39 | [atom_cross_attention.py:112](../../../af3-torchneo/src/alphafold3/model/network/atom_cross_attention.py#L112) | row/col 与带 _1 的投影需区分 checkpoint 槽位和活动调用。用非默认通道加载与前向验证。 |
| 40 | [atom_cross_attention.py:471](../../../af3-torchneo/src/alphafold3/model/network/atom_cross_attention.py#L471) | 补 Decoder LayerNorm 无 bias 的形状、dtype 与 checkpoint 测试，不能从注释推定缺陷。 |
| 41 | [diffusion_transformer.py:461](../../../af3-torchneo/src/alphafold3/model/network/diffusion_transformer.py#L461) | 按层列出 single_cond 的独立投影与顺序依赖。只批处理独立部分，评估重复次数及驻留开销。 |
| 42 | [diffusion_transformer.py:462](../../../af3-torchneo/src/alphafold3/model/network/diffusion_transformer.py#L462) | 同上，不能提前计算依赖 act 的部分。验证跨样本和步重用边界。 |
| 43 | [diffusion_transformer.py:632](../../../af3-torchneo/src/alphafold3/model/network/diffusion_transformer.py#L632) | 为 CrossAttTransformer 约束单条件尾维与 num_channels；自定义宽度必须命中构造检查。 |
| 44 | [template_modules.py:260](../../../af3-torchneo/src/alphafold3/model/network/template_modules.py#L260) | 模板可并行部分与有序求和分开；并行前测暂存峰值、归约顺序、grid_key 序号。 |
| 45 | [template_modules.py:326](../../../af3-torchneo/src/alphafold3/model/network/template_modules.py#L326) | wrong shape 注释不能证明 bug。以实际 query 的尾维对照权重形状和分片器。 |
| 46 | [template_modules.py:327](../../../af3-torchneo/src/alphafold3/model/network/template_modules.py#L327) | query_embedding_norm 与 Linear 输入宽度联测，覆盖本地行数与全局列数不同。 |
| 47 | [scoring.py:35](../../../af3-torchneo/src/alphafold3/model/scoring/scoring.py#L35) | 无 is_ligand 时当前全 False，显式 ligand 取原子 0。用含配体与无配体样本对照数据约定。 |

## AF3 内核与工具

| ID | 入口 | 处置与验证 |
|---:|---|---|
| 48 | [dsl_atom.py:93](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_atom.py#L93) | 三段 grid 扫描、归约、消费要保序。通过失败前输出哨兵验证，随后去单工人语法噪声。 |
| 49 | [dsl_bindings.py:166](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_bindings.py#L166) | 96 行 MSA 分片复现 gather 与 pack 开销，比较转换一次和消费端融合。不要以整机 1r 代替。 |
| 50 | [dsl_bindings.py:191](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_bindings.py#L191) | OuterProductMean 比较两次乘法之间的写回布局和读写字节；原约 9% 为注释值。 |
| 51 | [原 dsl_bindings.py:448](../../build/audit-20261215/todos.tsv#L52) 已移除 | 注释消失未证明性能差距已消失。64 通道 back pack 保持原 6 worker 配对，区分前后方向与余块；原约 8% 为注释值。 |
| 52 | [dsl_common.py:74](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_common.py#L74) | 保留融合矩和显式 affine FMA；加带融合选项的 layernorm 后迁移全部调用。 |
| 53 | [dsl_common.py:82](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_common.py#L82) | transition_norm 被多个模板复用。消除无独立语义的薄包装，保留 moments 选择。 |
| 54 | [dsl_diffusion_attention.py:204](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_diffusion_attention.py#L204) | estimate 布尔替换为明确精度，逐条保留 shared_condition、普通和局部投影现行选择。 |
| 55 | [dsl_evoformer.py:466](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_evoformer.py#L466) | 0.001 是模型平滑参数。保留原除法和常量类型，对照空掩码与稀疏计数。 |
| 56 | [dsl_grid_attention.py:57](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_grid_attention.py#L57) | 0x7fc00000 是指定的 FP32 qNaN 位型。统一 canonical_nan，检查输出位。 |
| 57 | [dsl_grid_attention.py:394](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_grid_attention.py#L394) | 用 FP32 eps 表达采样概率带下限，测边界相邻可表示值。 |
| 58 | [dsl_grid_attention.py:397](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_grid_attention.py#L397) | 用统一负无穷常量，保留显式计算 dtype。不能以最小有限值代替。 |
| 59 | [tensor_copy.py:37](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/tensor_copy.py#L37) | 按 Q/F 转置的实际 stride 复现，比较寄存器 transpose、gather、拷贝到目标页。12–19% 是注释值。 |
| 60 | [compiler.py:72](../../../af3-torchneo/src/alphafold3/torch/compiler.py#L72) | Inductor permute_fusion 等试验配置从生产移走；若保留独立编译后端，验证实际支持键及数值。 |
| 61 | [triangle_channel.py:147](../../../af3-torchneo/src/alphafold3/torch/triangle_channel.py#L147) | 128 通道 front pack 检查循环内 view 基址 reload、寄存器压力和分片。原 0–5% 是注释值。 |
| 62 | [util.py:113](../../../af3-torchneo/src/alphafold3/torch/util.py#L113) | vmap_slice 没有查到业务调用。删函数和只服务它的分支，不继续扩展四级索引。 |
| 63 | [util.py:156](../../../af3-torchneo/src/alphafold3/torch/util.py#L156) | 同一死路径的 mask-less gather 随之删除，保留 dsl_atom 真正的 gather 契约。 |
