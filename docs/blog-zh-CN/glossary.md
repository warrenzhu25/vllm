# 术语表与速查手册（Glossary）

本附录汇总了全书涉及的 LLM 推理性能指标、Transformer 与注意力机制、GPU 硬件与 Roofline 模型、KV Cache 分页与前缀缓存、批处理调度与投机解码、vLLM V1 引擎内部组件，以及分布式并行与 PD 分离核心术语。每条均提供中英文对照、零门槛通俗解释、具体实例与对应章节指引，方便在阅读电子书或日常排障时随时速查。

---

## 一、核心性能与 SLO 指标

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **TTFT** | Time To First Token | **首字延迟**。从用户发出请求到客户端收到第 1 个生成字的时间（= 排队时间 + Prefill 计算时间）。例如交互式对话通常要求 TTFT ≤ 1 秒。 | 第 00、02、06 篇 |
| **TPOT** | Time Per Output Token | **每输出字平均耗时**。生成阶段平均每个 Token 的时间（不含首字）。例如 `TPOT = 25 ms` 等价于每秒吐出 `40 tokens/s`。 | 第 00、05、06 篇 |
| **ITL** | Inter-Token Latency | **字间延迟**。相邻两个输出 Token 之间的真实瞬时间隔。平均值可能很好看，但长 Prompt 插队会导致 **P99 ITL** 出现秒级卡顿尖刺。 | 第 00、02、06 篇 |
| **Throughput** | Token Throughput | **系统总吞吐**。单位时间内全机/全集群合计处理的 Token 总数（tokens/s），直接决定单百万 Token 的 GPU 成本。 | 第 00、02、06 篇 |
| **Goodput** | SLO-Attained Throughput | **有效吞吐**。在同时满足 TTFT 与 TPOT/ITL 服务等级协议（SLA）前提下能达到的最大吞吐，比盲目刷峰值吞吐更贴近线上真实价值。 | 第 00、06 篇 |

---

## 二、Transformer 与注意力架构

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **Autoregressive** | Autoregressive Generation | **自回归生成**。大模型每次只能预测下 1 个 Token，将其拼回末尾后再预测再下一个，循环直到吐出 EOS 结束符。 | 第 00 篇 |
| **Prefill** | Prefill Phase | **预填充阶段**。一次性并行处理全部输入 Prompt Token，填满初始 KV Cache 并吐出第 1 个字。属于**算力密集型（Compute-Bound）**。 | 第 00、02 篇 |
| **Decode** | Decode Phase | **解码阶段**。从第 2 个字开始，每次仅输入 1 个新 Token 推演下一个字，却要搬运全部权重与历史 KV。属于**显存带宽密集型（Memory-Bound）**。 | 第 00、02 篇 |
| **Causal Mask** | Causal Attention Mask | **因果掩码**。Decoder-only 模型中每个 Token 只能看到自己和之前的 Token，不能偷看后面；这保证了相同前缀的 KV Cache 数学上 100% 等价。 | 第 00、04 篇 |
| **MHA** | Multi-Head Attention | **多头注意力**。Query 头数与 KV 头数 1:1 相等（如 64 Q 头配 64 KV 头），KV Cache 体积最庞大。 | 第 00、06 篇 |
| **GQA** | Grouped-Query Attention | **分组查询注意力**。多个 Q 头共享一组 KV 头。如 Llama-3-70B 有 64 个 Q 头但仅 8 个 KV 头，KV Cache 直接缩小 8 倍（320 KB/Token）。 | 第 00、06 篇 |
| **MLA** | Multi-head Latent Attention | **多头潜在注意力**（DeepSeek-V2/V3/R1 核心）。把 K、V 压缩成低维潜向量存储（512+64 维），671B 模型单 Token KV 仅 ~68.6 KB（BF16）。 | 第 00、01、05、06 篇 |
| **SWA** | Sliding Window Attention | **滑动窗口注意力**（如 Gemma/Mistral）。每个 Token 只关注最近 W 个历史 Token，滑出窗口的旧 KV 块可提前释放并用 `null_block` 占位。 | 第 01 篇 |
| **MoE** | Mixture of Experts | **混合专家模型**（如 DeepSeek-V3 256 个专家每次仅激活 8 个）。总参数极大但单 Token 激活参数少，分布式部署需配合专家并行（EP）。 | 第 00、05、06 篇 |
| **Mamba / SSM** | State Space Model | **状态空间模型**。不存随长度增长的 KV Cache，而是维护固定尺寸的循环状态（Recurrent State）；vLLM V1 通过混合协调器将其与注意力层统一管理。 | 第 01、03 篇 |

---

## 三、GPU 硬件与系统性能模型

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **HBM** | High Bandwidth Memory | **高带宽显存**。GPU 主显存（如 H100 SXM 80 GB，带宽 3.35 TB/s；A100 80 GB，带宽 2.0 TB/s），存放模型权重与 KV Cache。 | 第 00、06 篇 |
| **Tensor Core** | NVIDIA Tensor Core | GPU 内部专为矩阵乘加（GEMM）设计的专用计算核心（H100 BF16 算力达 989 TFLOPS）。 | 第 00 篇 |
| **Roofline 模型** | Roofline Model | **屋顶线性能模型**。刻画硬件受限于“显存带宽斜坡”还是“算力平顶”的模型。H100 BF16 拐点（Ridge Point）为 `989 ÷ 3.35 ≈ 295 FLOPs/Byte`。 | 第 00、02、04 篇 |
| **Arithmetic Intensity** | Arithmetic Intensity (AI) | **算术强度**（每搬运 1 字节显存执行的浮点运算次数）。BF16 Decode 线性层 `AI ≈ Batch Size`，故 B=1 极度受限带宽，凑大 Batch 才能喂饱算力。 | 第 00、02 篇 |
| **GEMM / GEMV** | General Matrix Multiply / Matrix-Vector | **矩阵乘矩阵 / 矩阵乘向量**。Prefill 是高算术强度的 GEMM；单请求 Decode 退化为低算术强度的 GEMV。 | 第 00 篇 |
| **Coalesced Access** | Coalesced Memory Access | **合并访存**。GPU 同一线程束（Warp）内的相邻线程访问连续对齐的 32/128 字节显存段，合并为极少数 HBM 事务；配合单线程 128-bit 向量加载（如 `reshape_and_cache_flash_kernel`）打满带宽。 | 第 01 篇 |
| **Kernel Launch Overhead** | CUDA Kernel Launch Overhead | **算子启动开销**。CPU 通过 Python 发射单个 CUDA Kernel 约耗 5~15 μs；80 层模型近千算子累计可达 5~15 ms，必须靠 CUDA Graph 消除。 | 第 03 篇 |
| **NVLink** | NVIDIA NVLink | 单机多卡间超高带宽直连总线（H100 单卡双向达 900 GB/s），是机内张量并行（TP）每层 2 次 AllReduce 不卡顿的物理前提。 | 第 05、06 篇 |
| **GPUDirect RDMA** | GPUDirect Remote Direct Memory Access | 允许跨机 InfiniBand / RoCE 网卡绕过 CPU 内存直接读写另一台机器的 GPU 显存，是 PD 分离毫秒级搬运 GB 级 KV Cache 的生命线。 | 第 05 篇 |

---

## 四、KV Cache、显存分页与前缀缓存

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **KV Cache** | Key-Value Cache | **键值缓存**。缓存历史 Token 各层的 K 和 V 向量，以空间换时间避免 Decode 重复算历史；高并发下常占 GPU 显存 50%~80%。 | 第 00、01、06 篇 |
| **PagedAttention** | Paged Attention | **分页注意力**。将 OS 虚拟内存分页搬进 GPU：把 KV 切成固定物理块（如 16 Token），用块表映射非连续显存，将碎片浪费从 60%+ 压到 < 4%。 | 第 01 篇 |
| **Block Table** | Block Table | **块表（页表）**。每个请求持有的逻辑块号到物理块号映射表，如 `[7, 2, 5]`，支持按需分配与满块零拷贝共享。 | 第 01 篇 |
| **`slot_mapping`** | Token Slot Mapping | 一维整数数组，直接给出每个待算 Token 写入物理块池的槽位号（`block_id × block_size + offset`）；Padding 假 Token 设为 `-1` 供内核自动跳过。 | 第 01、03 篇 |
| **CoW（V0 历史）** | Copy-on-Write | **写时复制**。早期 vLLM V0 用于多分支共享未满尾块；**vLLM V1 已彻底移除 CoW**，改为前端扇出子请求 + APC 共享满块、尾块各自独立分配。 | 第 01 篇 |
| **APC** | Automatic Prefix Caching | **自动前缀缓存**。vLLM V1 默认开启，对满载物理块算链式哈希，跨请求实现单块 O(1)（单请求 O(块数)）前缀 KV 复用。 | 第 01、04、06 篇 |
| **Hash Chaining** | Chain Hashing | **链式哈希**。`hash(parent_hash, curr_tokens, extra_keys)`，确保第 k 块命中时前面所有上下文一字不差，`extra_keys` 用于隔离多模态图片与 LoRA。 | 第 04 篇 |
| **`BlockPool`** | Physical KV Block Pool | vLLM V1 物理块总管，内含侵入式双向链表 `FreeKVCacheBlockQueue`（无哈希块插队头 LIFO 复用，缓存块插队尾 LRU 淘汰）与无 GC 字典 `BlockHashToBlockMap`。 | 第 01、04 篇 |
| **`null_block`** | Null Placeholder Block | 物理块号 `block_id = 0` 的全局唯一占位块（`is_null = True`），用于滑动窗口注意力（SWA）滑出窗口后的前端占位，永不回收。 | 第 01 篇 |
| **RadixAttention** | Radix Tree Prefix Caching | SGLang 的前缀缓存结构，用压缩前缀树（基数树）存可变长 Token 边，动态分裂节点并深度配合 LPM 最长前缀优先调度。 | 第 04、05 篇 |

---

## 五、批处理、调度与投机解码

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **Continuous Batching** | Iteration-Level Continuous Batching | **迭代级连续批处理**。每吐 1 个字（每步）动态增删请求：谁吐完 EOS 立刻踢出释放块，队列新请求立刻补位，消灭静态批处理木桶效应。 | 第 02 篇 |
| **Chunked Prefill** | Chunked Prefill | **分块预填充**。按每步全局 `token_budget`（随硬件动态默认，如 H100 `vllm serve` 为 8192）把长 Prompt 切片，与在线 Decode 混在同一次前向传播里跑，大幅削平 P99 ITL 尖刺。 | 第 02、06 篇 |
| **Token Budget** | Per-Step Token Budget | 单步最大可调度总 Token 数（由 `--max-num-batched-tokens` 控制），是平衡 TTFT（预算大更低）与 ITL（预算小更稳）的核心旋钮。 | 第 02、06 篇 |
| **Preemption** | Recomputation Preemption | **重算式抢占**。KV 物理块耗尽时暂停最晚进入/最低优先级的请求，归还其物理块并将 `num_computed_tokens` 归零插回等待队头；V1 已淘汰慢速 Swap-to-CPU。 | 第 02、06 篇 |
| **Speculative Decoding** | Speculative Decoding | **投机解码**。轻量起草器一次猜出 K 个词，大模型单次前向并行验证 K+1 个位置，利用 Decode 闲置算力实现低并发 1.5×~3× 吐字提速。 | 第 04、06 篇 |
| **Rejection Sampling** | Rejection Sampling | **拒绝采样**。投机解码的数学无损保证：按 `min(1, p/q)` 接受草稿，拒绝时从残差分布 `norm(max(0, p-q))` 修正采样，分布与原模型 100% 等价。 | 第 04 篇 |
| **EAGLE / MTP / N-gram** | Draft Speculators | vLLM V1 三大主力轻量起草器：EAGLE 复用大模型隐状态挂单层预测头；MTP 用 DeepSeek 原生多步预测头；N-gram 用全 GPU Triton 内核零参数匹配历史片段。 | 第 04 篇 |
| **Structured Output** | Guided / Constrained Decoding | **结构化输出**。通过 XGrammar/Guidance 生成合法 Token 位掩码（Bitmask）强制输出合规 JSON/正则；V1 支持与前向并行算掩码并联动 `ReasoningParser` 适配 `<think>`。 | 第 03、05、06 篇 |

---

## 六、vLLM V1 引擎与编译运行时组件

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **`AsyncLLM`** | Async Frontend Engine | V1 前端 API 进程入口，专职 HTTP 接入、`InputProcessor` 分词、`OutputProcessor` 增量反分词与 `stop_strings` 中止检测，彻底不抢核心调度 GIL。 | 第 03 篇 |
| **`EngineCoreProc`** | Engine Core Process | V1 独立核心调度进程，通过 ZMQ + `msgspec` 后台线程收发请求与输出，主线程跑极简 `run_busy_loop()`，全程零文本编解码与 HTTP 杂活。 | 第 03 篇 |
| **Persistent Batch** | Persistent Input Batch | **持久化批处理**。Worker 本地常驻 `RequestState` 与预分配固定地址 GPU 张量 `InputBuffers`，每步只应用调度器发来的 `CachedRequestData` 增量 Diff。 | 第 03 篇 |
| **`AsyncScheduler`** | Asynchronous Lookahead Scheduler | 借助 `num_output_placeholders` 占位符，在 GPU 算第 N 步时提前调度第 N+1 步并提交队列，第 N 步采样结果在 GPU 侧原地回填，实现零气泡重叠。 | 第 03 篇 |
| **CUDA Graph** | CUDA Graph Capture & Replay | 将一串 GPU 算子预录为静态执行图，运行时 CPU 仅发 1 条 `replay()` 即可触发整串算子，彻底消灭数毫秒的 Kernel Launch 开销。 | 第 03、06 篇 |
| **Piecewise CUDA Graph** | Piecewise CUDA Graph | vLLM V1 核心编译绝技：在 Attention 边界切开 `torch.compile` 计算图，把占 90% 的非 Attention 段落录成静态图，让动态 Chunked Prefill 混批也能享受图加速。 | 第 03、06 篇 |
| **`gc_untrack({})`** | Python GC Untracking | 将只存原子类型（`bytes`/`int`）的超大缓存字典（如 `BlockHashToBlockMap._cache`）从 Python 循环 GC 中摘除，消除数十毫秒的 STW 延迟毛刺。 | 第 04、05 篇 |
| **`unique_reply_rank`** | Unique Reply Rank RPC | TP 多卡协同执行时，仅由指定 Rank（如 Rank 0）向 `EngineCore` 回传 `ModelRunnerOutput`，其余卡免回传，直接砍掉 87.5%（TP=8）冗余 IPC 载荷。 | 第 03 篇 |

---

## 七、分布式并行与 PD 分离

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **TP** | Tensor Parallelism | **张量并行**。按列/行切分单层矩阵（ColumnParallel + RowParallel），每层仅 2 次 AllReduce，依赖机内 NVLink，用于突破单卡显存墙与压低单请求 TPOT。 | 第 05、06 篇 |
| **PP** | Pipeline Parallelism | **流水线并行**。按层数切分到多机，仅做点对点 Send/Recv，通信量极小；配合 `AsyncScheduler` 的 `decode_stagger = pp_size` 隐藏跨机流水气泡。 | 第 05 篇 |
| **DP** | Data Parallelism | **数据并行**。起多个独立副本分摊流量，零跨卡通信税；单卡装得下模型时总吞吐永远高于 TP。 | 第 05、06 篇 |
| **EP** | Expert Parallelism | **专家并行**。将 MoE 的几十上百个专家分散到不同卡，通过 All-to-All 路由分发 Token；与 Attention DP 组合（DP Attention + EP）是 DeepSeek-V3/R1 最佳实践。 | 第 05、06 篇 |
| **EPLB** | Expert Parallelism Load Balancing | **专家动态负载均衡**。监控 MoE 热门专家热度并动态复制或重排，防止单张卡因过热成为拖累全集群的慢节点。 | 第 05 篇 |
| **DCP / PCP** | Decode / Prefill Context Parallelism | **上下文并行**。DCP 在 TP 组内按序列长度切分 KV、AllGather Q 并用 LSE 合并，专治超长上下文与 MLA+TP 的 KV 冗余复制问题。 | 第 05、06 篇 |
| **PD 分离** | Prefill-Decode Disaggregation | 将 Prefill 池（高算力压 TTFT）与 Decode 池（高带宽稳 ITL）物理拆解为独立集群，各自独立扩缩容，通过 RDMA 传输 KV Cache。 | 第 05、06 篇 |
| **`KVConnectorBase_V1`** | V1 Pluggable KV Connector | vLLM V1 标准双侧插件抽象，支持请求级异步 RDMA Pull/Push（**NIXL**）与逐层异步流水线（**LMCache** / P2P-NCCL），并已对接 **Mooncake** 等后端。 | 第 05、06 篇 |
