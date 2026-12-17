<!-- SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors -->
<!-- SPDX-License-Identifier: MIT -->
# 跨仓迁移与删除清单

[审计报告](REPORT.md) · [实施顺序](PLAN.md) · [覆盖和测量](VALIDATION.md)

本清单区分立即可移除的仓内残留、先迁消费者的接口、需保留的能力与待测分支。新名字是提案。以下调用表按增量复核更新，未标注增量的宏和配置表以采样快照为准，仓外调用方不承诺兼容。旧工件应因版本不符明确失败，不允许反序列化到新布局再猜测缺失字段。

## AF3 → VecOps 私有依赖

[复核脚本](../../build/audit-20261215/check.py)同时处理 import、from、别名和多项导入中的私有名字。按语句计，src 23，scripts 4，tools 20，tests 98。11 个生产及启动文件有 27 条，完整 [145 条明细](../../build/audit-20261215/current/private.tsv)。采样时生产及启动曾有 28 条，后续 distributed.py 已删对私有向量状态的直接导入。单查 from 和首个 import _ 会漏掉 prepared_graph 的三项转发。动态导入、对象上的私有属性和 C++ include 另查。

| AF3 位置 | 当前依赖 | 目标职责或替换 |
|---|---|---|
| [run_alphafold.py:602](../../../af3-torchneo/scripts/run_alphafold.py#L602) | `from vecops._build_session import current_build_session` | BuildSession.report |
| [run_alphafold.py:886](../../../af3-torchneo/scripts/run_alphafold.py#L886) | `from vecops._build_session import current_build_session` | BuildSession.prepare |
| [run_alphafold.py:982](../../../af3-torchneo/scripts/run_alphafold.py#L982) | `from vecops._build_session import current_build_session` | BuildSession.report |
| [run_alphafold.py:896](../../../af3-torchneo/scripts/run_alphafold.py#L896) | `from vecops.graph._replay import _load_executor` | PreparedSession.prepare_executor |
| [dsl_bindings.py:11](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_bindings.py#L11) | `from vecops._weight_pack import pack_weight_b` | LinearPlan.pack |
| [dsl_common.py:8](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_common.py#L8) | `from vecops._weight_pack import native_b_geometry, native_format, packed_b_elements` | PackedLayout 查询 |
| [dsl_linear.py:51](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/dsl_linear.py#L51) | `from vecops._arm_vector_state import get_vector_state` | LinearPlan 选择 |
| [registry.py:2560](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/kernels/registry.py#L2560) | `from vecops._arm_vector_state import get_vector_state` | 算子注册时验证 target |
| [dist.py:1620](../../../af3-torchneo/src/alphafold3/torch/dist.py#L1620) | `from vecops.distributed._template import group_contract` | Group.contract |
| [graph_collectives.py:17](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py#L17) | `from vecops import _C` | ExtensionSpec 中声明 SDK 链接 |
| [graph_collectives.py:22](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py#L22) | `from vecops._compiler import default_cache_dir` | BuildSession 管理缓存 |
| [graph_collectives.py:23](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py#L23) | `from vecops._cache_lock import library_writer` | BuildSession 负责发布锁 |
| [graph_collectives.py:27](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py#L27) | `from vecops._identity import file_identity` | ExtensionSpec 输入清单 |
| [graph_collectives.py:34](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py#L34) | `from vecops._build_session import budgeted_command` | BuildSession.build_extension |
| [graph_collectives.py:49](../../../af3-torchneo/src/alphafold3/torch/graph_collectives.py#L49) | `from vecops.distributed._graph_contracts import register_tensor_transfer` | Collective.register_effects |
| [graph_replay.py:203](../../../af3-torchneo/src/alphafold3/torch/graph_replay.py#L203) | `from vecops.graph._metadata import bind_metadata, metadata_mode` | CaptureSession.bind_metadata |
| [memory_policy.py:18](../../../af3-torchneo/src/alphafold3/torch/memory_policy.py#L18) | `from vecops.memory._placement import single_pool_candidates` | PlacementPolicy.candidates |
| [prepared_cache.py:110](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L110) | `from vecops._identity import _code_digest` | 应用版本与算子注册清单 |
| [prepared_cache.py:316](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L316) | `from vecops._compiler import default_cache_dir` | BuildSession 管理缓存 |
| [prepared_cache.py:83](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L83) | `from vecops.graph._template import metadata` | Template.describe |
| [prepared_cache.py:347](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L347) | `from vecops._installation import runtime_cache_identity` | Installation.fingerprint |
| [prepared_cache.py:348](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L348) | `from vecops._identity import compiler_identity, digest, file_identity, implementation_identity` | BuildSession.fingerprint |
| [prepared_cache.py:355](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L355) | `from vecops._build_session import snapshot_value` | 快照随会话冻结 |
| [prepared_cache.py:368](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L368) | `from vecops._installed_torch import torch_installation` | Installation.torch_abi |
| [prepared_graph.py:11](../../../af3-torchneo/src/alphafold3/torch/prepared_graph.py#L11) | `_AddressPrototypes, _clone, _rebind_resident_views` | 只转发给测试，删除三项，保留公开导入 |
| [prepared_graph.py:33](../../../af3-torchneo/src/alphafold3/torch/prepared_graph.py#L33) | `from vecops._watch import content_hash` | 会话记录已加载的审计库 |
| [prepared_graph.py:78](../../../af3-torchneo/src/alphafold3/torch/prepared_graph.py#L78) | `from vecops._build_session import snapshot_value` | BuildSession.snapshot |

* [prepared_graph.py](../../../af3-torchneo/src/alphafold3/torch/prepared_graph.py#L11) 的三个私有名字只由测试经 AF3 再导入。把原地址样板、保留别名克隆、驻留视图重绑的单元测试移到 V，A/tests/test_prepared_graph.py:51、238 和 test_metadata_preparation.py:19、725 改为从公开 prepare 入口验证同一结果，随后删转发。
* [modules.py](../../../af3-torchneo/src/alphafold3/torch/acceleration/vecops/modules.py#L56) 直接读 tape._region_projection 和算子名。用 prepare 阶段枚举、算子声明的线程团队能力取代。C++ GridTaskSchedule 使用公开队列操作与工作区描述符，不导出整个 ControlSlots。
* tools 中 bench_grid、bench_triangle、meta、candidate_pool、hotspot、scheduling 等统一用公开的能力查询、prepare 统计和观察器。确实在测 V 内部 pass 的工具与单测移入 V，跨仓仅传输入描述和导出结果。保持工具可区分编译、首次执行、热重放与设备放置。测试不能因依赖私有而整批删除。
* [10 个绑定](../../build/audit-20261215/current/bindings.tsv)先在 schema 核验 ComputeType，3 个 projection 同时校验 OuterChannels 与输出通道轴。同步改声明、工厂、FakeTensor、原生签名、图参数、benchmark 和负例。禁止调用方继续提供一个被忽略的值。

## 头文件与宏

[符号表](../../build/audit-20261215/symbols.tsv)给出主代码、配置、测试、benchmark 四列行数和位置。[定义现场](../../build/audit-20261215/sites.tsv)保留原始行。二次扫描覆盖 -D 前缀与其他仓内文本，排除 docs、许可证、third_party。以下 73 项只有一处定义命中，未见 HAS_ 与 ## 直接拼接。先把真正需要的编译能力统一到一种查询方式，再删未使用定义和对应空条件块。不可顺手删编译器内建检测。

```text
HAS_ADX HAS_AMX_AVX512 HAS_AMX_COMPLEX HAS_AMX_FP8
HAS_AMX_TF32 HAS_AMX_TRANSPOSE HAS_ARM_FMA HAS_ARM_SIMD32
HAS_AVX512IFMA HAS_AVX512VBMI2 HAS_AVX512_4FMAPS HAS_AVX512_4VNNIW
HAS_AVX512_VP2INTERSECT HAS_AVX_VNNI_INT16 HAS_AVX_VNNI_INT8 HAS_BMI
HAS_BTI HAS_CB HAS_CLZ HAS_COMPLEX
HAS_CRC32 HAS_DIRECTED_ROUNDING HAS_DOTPROD HAS_DSP
HAS_FMA4 HAS_FRINT HAS_GCS HAS_HALF_PRECISION
HAS_I8MM HAS_IDIV HAS_JSCONV HAS_LDREX
HAS_LOCALLY_STREAMING HAS_LSE HAS_LZCNT HAS_MATMUL_INT8
HAS_MATRIX_EXTENSION HAS_MOPS HAS_MTE HAS_MVE_FP
HAS_NEON_FP HAS_NEON_FP16_FML HAS_NUMERIC_MAXMIN HAS_PAUTH
HAS_PCLMULQDQ HAS_POPCNT HAS_QBIT HAS_RCPC
HAS_RCPC3 HAS_RDM HAS_RDRAND HAS_RDSEED
HAS_SEL HAS_SHA HAS_SHA3 HAS_SIMD
HAS_SME2P1 HAS_SME_B16B16 HAS_SME_F16F16 HAS_SME_F8F16
HAS_SME_F8F32 HAS_SVE2_BITPERM HAS_SVE2_SHA3 HAS_SVE2_SM4
HAS_SVE_B16B16 HAS_SVE_BF16 HAS_SVE_MATMUL_FP32 HAS_SVE_MATMUL_FP64
HAS_SVE_MATMUL_INT8 HAS_SVE_VECTOR_OPERATORS HAS_UNALIGNED HAS_VPCLMULQDQ
HAS_XOP
```

例如 HAS_SVE_MATMUL_INT8 无引用，但 [WideningDot.h](../../include/vecops/vec/details/sve/WideningDot.h#L40)、[SME](../../include/vecops/matmul/details/kernel/sme/Backend.h#L790) 直接依赖 __ARM_FEATURE_SVE_MATMUL_INT8。把真实能力纳入 target trait，保留阻止不支持的 intrinsic 被解析的预处理保护。ABI 版本、include guard、符号可见性和生成代码不能靠命中数判断。CI 加一项预处理矩阵，含 scalar、x86 几档 ISA、固定和可变 SVE、带/不带可选 SME 特性。

以下 9 个是有消费者的编译期消融入口。测试保存开启和关闭的正确性与时间，默认算法达标才清理生产宏。保留尺寸、类型、目标不支持时所需的合法执行路径。benchmark 若须强制策略，在测试专用计划构造器中做，不把开关带入安装头文件。

| 宏 | 首处 | 主代码 / 测试命中行 |
|---|---|---:|
| `VECOPS_DISABLE_AMX_BATCH_ROWS_PACK_A` | [ArchitectureFamily.h:621](../../include/vecops/matmul/details/planning/families/ArchitectureFamily.h#L621) | 1 / 0 |
| `VECOPS_DISABLE_AMX_FUSED_SMALL_BF16` | [Backend.h:243](../../include/vecops/matmul/details/kernel/amx/Backend.h#L243) | 1 / 0 |
| `VECOPS_DISABLE_AMX_FUSED_SMALL_DEDUP` | [Backend.h:255](../../include/vecops/matmul/details/kernel/amx/Backend.h#L255) | 1 / 0 |
| `VECOPS_DISABLE_AMX_SMALL_VECTOR` | [Backend.h:197](../../include/vecops/matmul/details/kernel/amx/Backend.h#L197) | 3 / 0 |
| `VECOPS_DISABLE_SME_FUSED_SKINNY` | [Backend.h:862](../../include/vecops/matmul/details/kernel/sme/Backend.h#L862) | 5 / 0 |
| `VECOPS_DISABLE_SME_LARGE_PACKED_PREFETCH` | [Backend.h:277](../../include/vecops/matmul/details/kernel/sme/Backend.h#L277) | 2 / 1 |
| `VECOPS_DISABLE_SME_RANK3_QUANT_FULL_PACKING` | [ArchitectureFamily.h:875](../../include/vecops/matmul/details/planning/families/ArchitectureFamily.h#L875) | 1 / 0 |
| `VECOPS_DISABLE_SME_SVE_SKINNY` | [Backend.h:559](../../include/vecops/matmul/details/kernel/sme/Backend.h#L559) | 9 / 0 |
| `VECOPS_DISABLE_SVE_16BIT_LAYERNORM_FAST_PATH` | [Operation.h:50](../../include/vecops/ops/details/layernorm/Operation.h#L50) | 4 / 0 |

同步修改 [MatmulTest.cpp](../../tests/ops/MatmulTest.cpp#L1963) 的预取断言。VECOPS_DISABLE_ASLR 属于独立的对照计时脚本，不能归为生产入口。VECOPS_COMM_COPY_VARIANT 仍由 [distributed/_build.py](../../python/vecops/distributed/_build.py#L218) 传入 [Copy.cpp](../../src/comm/Copy.cpp#L13) 选择命名空间。

## 环境变量与配置所有权

[Python 与原生层字面量访问](../../build/audit-20261215/env.tsv)采样为 127 个名字，含工具与诊断。[复核为 125 个](../../build/audit-20261215/current/env.tsv)。AF3_TRIANGLE_CHANNEL_SOURCE_PACK 的控制与键项已一起消失，VECOPS_SHARED_PAGE_PROFILE 改用通信 TOML 中的 shared_page_profile，部署时要携带相对路径引用的 JSON 和来源记录。[检索规则](../../build/audit-20261215/deps.py)不覆盖间接变量、shell 注入、多行或封装的 getenv 与动态拼接。不能把“配置里出现但此表没有”当删除依据。重构时检查每个名字的写入者、读取时机、是否影响语义、哪个缓存消费、是否在 rank 间要求一致。

| 处置 | 当前名字 | 依据与迁移 |
|---|---|---|
| 直接删残留 | VECOPS_MIRROR_REGION_SCOPE、作为环境项的 VECOPS_COMM_COPY_VARIANT | [prepared_cache.py](../../../af3-torchneo/src/alphafold3/torch/prepared_cache.py#L211)录入执行覆盖，实际前者只有 capture.py:825 的旧说明，后者是上面的编译宏。探针设置它们就改变覆盖列表。删两条和旧文案，验证改变这两个环境变量不再改变键 |
| 拒绝无效输入 | AF3_DIFFUSION_STEPS | 在本次 x86 脚本中传了 200，生产代码未读，模型实际取默认 200。用 model.num_diffusion_steps，测试明确改成 3 后观察步数。对项目自管前缀做未识别项检查，外部库变量仍交给库 |
| 移出正向 | AF3_EVOFORMER_POINTWISE、AF3_SINGLE_FUSE_KV、AF3_SINGLE_PANELS | 默认开，有真实分支。evoformer.py:421、459、466、481 含 discovery，distributed.py:503 和 modules.py:1842 影响布局。在 prepare 阶段按能力和形状固定选择，均验证默认与关分支，再删开关 |
| 先测后收敛 | AF3_GRID_ROW_RESIDUAL | 默认关。registry.py:2516 有融合、策略变化拒绝和专用 C++ 宏。若无适用收益，连注册、资源文件、测试入口与键一起清理。若有收益则用明确计划和数值约束 |
| 规划器输入 | AF3_LINEAR_PACK_MIB、AF3_GRID_SHARED_WEIGHTED_MIB | dsl_bindings.py:98、590，后者间接读取。以实际可用空间和阶段并发选块，删除模型层预算后同步清理 prepared_cache 环境项，不能放宽物理容量上限 |
| 归数据层 | AF3_MSA_NATIVE | msa_features.py:113，实际影响数据准备，不能当作模型内核开关。核验有无原生扩展及等价性后选实现 |
| 保留启动职责 | VECOPS_NUMA_LOADER、VECOPS_NUMA_RULES、VECOPS_COMM_RANK_HOSTS、AF3_LX_JOB_STATE 等 | loader 需在解释器启动前生效，作业路径属于本次会话。校验真实载入的库和规则语义，易变目录、进程号、作业号不应直接污染可重定位模板 |
| 收拢到配置 | VECOPS_THREAD_POOL、VECOPS_THREAD_POOL_SPIN_COUNT、VECOPS_THREAD_POOL_WAKE_POLICY、VECOPS_FLUSH_SUBNORMALS | NativeThreadPool.cpp:72、84 和 Torch 执行层有消费者。线程等待策略进执行配置，FTZ 属于数值与运行状态。固定一次后验证所有工作线程 |
| 分离工具 | AF3_*_CAPTURE_*、AF3_DIAGNOSTIC_*、VECOPS_PREPARE_PROFILE、VECOPS_SHARED_PAGE_CALIBRATE* | 针对实际消费者移到 tools 或观察器，记录改变执行路径的插桩。保留校准数据的版本、适用拓扑、未命中行为，生产不自行启动校准 |
| 构建专用 | CC、CXX、VECOPS_COMM_MPI_CXX、VECOPS_TARGET_ARCH、VECOPS_PLATFORM_PROFILE、VECOPS_TORCH_BRIDGE_CC/CXX 等 | 由工具链解析一次，记录真实编译器、选项和 ABI。cache/build 目录是定位信息。改变 profile 是否影响生成代码由比较生成结果确认 |

## 旧接口与实验代码

1. **无业务调用即可删除**。A/torch/util.py 的 vmap_slice 与 bitwise_right_shift_logical，A/torch/memory_state.py 的纯转发（迁 run_alphafold.py:482、967，modules.py:444 与测试到 vecops.graph/resident_state）。先保留失败用例或历史证据，别迁移错误行为。A/scripts/cli/lx_submit.py:160 的 legacy_args 要把仓内命令和文档改为显式 -c、--input-json、--output 后同步删。
2. **单一表示**。V/_schema.py:121 的 TensorDef.output 改读 access，显式区分只写、读写和只读。V/graph/_template.py:134、_template_ir.py:82 只接受带版本的新紧凑表示，删旧 list 读法。保留对当前格式的结构、索引和边界验证。V/graph/_replay_arena.py 的空协议和对应统计随调用点删。禁止把仍有消费者的输出借用和原位能力一并删掉。
3. **统一拼写**。先把 L/__init__.py 中别名的消费者与主入口能力对齐，包含 dsl_norm benchmark、测试、AF3 helper，再删多余名字。T.fma 全部迁移，不能对 C++ std::fma 做文本替换。[调用表](../../build/audit-20261215/calls.tsv)保留按文件、位置、unroll 和 dtype 字符串筛选的依据。V 主代码 19 个直接 dtype 字符串中 14 个来自随机内核、5 个来自 test_dl.py，后者移入正规测试或删临时脚本。
4. **分片与构建**。把 LayerNormTest.cpp:3 的唯一旧分片标记改成与其他目标一致的显式分片，移除 cmake/VecopsMultiarchTargets.cmake:211、286 起的兼容解析。用每个 ISA 下所有 shard 的 gtest 枚举集合比较并集、交集和跳过原因。保留编译器能力检测，合并 _compiler_compat.py 和 VecopsTargetArch.cmake 的重复探测，无法保证正确性的组合在配置时拒绝。
5. **判断实验是否仍在生产**。[matmul.py](../../python/vecops/language/_library/matmul.py#L450) 仍调向量点积实现。先移除实验命名或将其升为常规计划候选，不能据注释直接删。MatmulMMLAExperimentBench 仅保留有独立覆盖的算例，比较完成后迁入常规基准。工具捕获、历史计时和老部署档案不属于运行时依赖，勿批量清目录。

每批检查源码引用、字符串注册、生成 C++、安装后的头和 wheel、A 的构建与六个模型点。失效旧 ABI 和缓存使用显式版本边界。不要加 fallback import、旧别名、双键读或吞异常。
