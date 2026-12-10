# 术语表与速查手册（Glossary）

本术语表汇总了 LLM 推理引擎领域最常用的核心指标、架构术语，以及阅读 vLLM 源码时高频出现的 Python / PyTorch / CUDA 系统工程习惯用法，全部用通俗中文解释。

---

## 一、核心性能指标

| 术语 | 英文全称 | 通俗解释 |
| :--- | :--- | :--- |
| **TTFT** | Time To First Token | **首字延迟**。从用户发完请求到屏幕上蹦出第一个字的时间，主要由排队时间和 **Prefill** 阶段耗时决定。 |
| **TPOT** | Time Per Output Token | **每输出字平均耗时**。生成阶段平均每个 Token 花费的时间（不含首字），决定了用户感知的"打字机速度"。 |
| **ITL** | Inter-Token Latency | **字间延迟**。相邻两个输出 Token 之间的真实时间间隔。Chunked Prefill 的核心目标之一就是消除长 Prompt 导致的 ITL 尖刺（卡顿）。 |
| **Throughput** | Token Throughput | **吞吐量**。系统每秒能处理的总 Token 数（tokens/s），通常区分输入吞吐与输出吞吐，衡量单卡/集群的成本效率。 |
| **Goodput** | SLO-Attained Throughput | **有效吞吐**。同时满足 TTFT 和 TPOT/ITL 服务等级协议（SLO）约束下的吞吐量，比纯峰值吞吐更贴近线上真实体验。 |

---

## 二、LLM 推理与显存管理核心概念

| 术语 | 英文全称 | 通俗解释 |
| :--- | :--- | :--- |
| **Prefill** | Prefill Phase | **预填充阶段**。一次性并行处理用户输入的全部 Prompt Token，产出第一个输出字并填满初始 KV Cache。属于**算力密集型（Compute-Bound）**。 |
| **Decode** | Decode Phase | **解码阶段**。自回归循环，每次把刚生成的 1 个 Token 喂回模型预测下一个字。属于**显存带宽与容量密集型（Memory-Bound）**。 |
| **KV Cache** | Key-Value Cache | **键值缓存**。把前面所有 Token 在每一层注意力算出的 Key 和 Value 向量缓存在显存里，避免生成下一个字时把历史文本重算一遍。 |
| **PagedAttention** | Paged Attention | **分页注意力**。借鉴操作系统虚拟内存分页思想，把 KV Cache 切成固定大小的物理块（Block），允许同一请求的 KV 离散存放，通过页表（Block Table）映射，消除显存碎片。 |
| **APC** | Automatic Prefix Caching | **自动前缀缓存**。当多个请求共享相同开头（如 System Prompt、共享文档）时，通过块级链式哈希自动命中并复用已算好的 KV 物理块，跳过重复 Prefill。 |
| **Continuous Batching** | Iteration-Level Continuous Batching | **连续批处理**。按每一步（Iteration）动态进出请求：谁吐完 EOS 就立刻退出释放显存，同时把等待队列的新请求塞进来，不再等整批最慢者。 |
| **Chunked Prefill** | Chunked Prefill | **分块预填充**。把超长 Prompt 切成受 `token_budget` 限制的小块，分多步与在线 Decode 请求混在同一次前向里计算，兼顾高吞吐与低 ITL。 |
| **Preemption** | Request Preemption | **抢占**。当显存 KV 块耗尽时，调度器暂停低优先级/最晚进入的请求、回收其显存块，等资源充裕后再恢复（vLLM V1 采用重算式抢占）。 |
| **MLA** | Multi-head Latent Attention | **多头潜在注意力**（DeepSeek-V2/V3/R1 核心架构）。把高维 K、V 压缩投影成一个共享的低维潜向量存入 KV Cache，将显存占用压缩数倍到数十倍。 |
| **SWA** | Sliding Window Attention | **滑动窗口注意力**。每个 Token 只关注最近 W 个 Token，滑出窗口的旧 KV 块可以提前释放，显存占用恒定。 |
| **Speculative Decoding** | Speculative Decoding | **投机解码**。先用极快的起草器（EAGLE / MTP / N-gram / 小模型）一次猜出多个 Token，再用大模型单次前向并行验证，结合拒绝采样（Rejection Sampling）实现数学无损加速。 |
| **Disaggregated P/D** | Disaggregated Prefill & Decode | **PD 分离**。把 Prefill 和 Decode 部署在不同节点池上，算完 Prefill 后通过 RDMA/NIXL 等 `KVConnector` 把 KV Cache 传给 Decode 节点，互不干扰且可独立扩缩容。 |
| **Structured Output** | Guided / Constrained Decoding | **结构化输出**。在采样前根据 JSON Schema / 正则表达式生成合法 Token 位掩码（Bitmask），强制模型只输出严格合规的格式。 |

---

## 三、分布式并行术语

| 术语 | 英文全称 | 通俗解释 |
| :--- | :--- | :--- |
| **TP** | Tensor Parallelism | **张量并行**。把每一层的权重矩阵切分到多张卡协同计算，每层需 AllReduce 同步，依赖机内高速 NVLink，核心目标是降低单请求延迟。 |
| **PP** | Pipeline Parallelism | **流水线并行**。把模型的不同层放到不同卡/节点上，卡间只需点对点传输激活值，适合跨机部署超大模型。 |
| **DP** | Data Parallelism | **数据并行**。部署多个模型副本分摊请求；在 MoE 模型中常采用 "DP Attention + EP" 组合避免 KV Cache 冗余复制。 |
| **EP** | Expert Parallelism | **专家并行**。将 MoE（混合专家）模型里的各个专家分散到不同卡，通过 All-to-All 通信将 Token 路由到对应专家计算。 |
| **DCP / PCP** | Decode / Prefill Context Parallelism | **上下文并行**。面对超长上下文，把单个请求的序列长度维度切分到多卡，共同分担超长 KV Cache 显存和注意力计算。 |

---

## 四、阅读 vLLM 源码常见的 Python / PyTorch / CUDA 系统习惯用法

| 习惯用法 / 机制 | 在 vLLM 源码中的典型位置 | 作用与工程原因 |
| :--- | :--- | :--- |
| **`@dataclass(slots=True)`** | `KVCacheBlock`、`InputBatch`、`CUDAGraphEntry` | 禁止为每个实例动态创建 `__dict__`，把高频元数据对象的内存占用和属性访问开销压到最低。 |
| **`gc_untrack({})`** | `BlockHashToBlockMap._cache`、`NewRequestData` | 显式告诉 Python 循环垃圾回收器跳过只存原子类型（`bytes` / `int`）的大字典或长列表，避免热路径触发全量 GC 停顿。 |
| **侵入式双向链表** | `KVCacheBlock.prev_free_block` / `next_free_block` | 直接把链表指针嵌在元数据对象里，让物理块在空闲/LRU 队列里的 `remove`、`prepend`、`append` 全是 O(1) 且零额外节点分配。 |
| **持久化静态 GPU 缓冲区** | `InputBuffers`（`vllm/v1/worker/gpu/input_batch.py`） | 启动时预分配最大尺寸 GPU 张量，每步只做原地覆盖与切片视图，消灭反复 `cudaMalloc`，并保证 CUDA Graph 输入地址恒定。 |
| **CUDA Graph（捕获与重放）** | `CUDAGraphWrapper`（`vllm/compilation/cuda_graph.py`） | 先把一连串 GPU 算子录制成静态图（Capture），推理时 CPU 只需发 1 次 `replay()` 即可触发整串算子，消除高频 Kernel Launch 开销。 |
| **Piecewise CUDA Graph** | `PiecewiseBackend`（`vllm/compilation/piecewise_backend.py`） | 把 `torch.compile` 得到的整张计算图在动态 Attention 算子处切开，非 Attention 段落全部录制为静态 CUDA Graph，让动态 Chunked Prefill 也能享受图加速。 |
| **128-bit 向量化访存** | `csrc/cache_kernels.cu`（`vectorize_with_alignment`） | 单条 GPU 访存指令一次读写 16 字节（如 8 个 BF16 元素），合并内存事务（Coalesced Memory Access），打满 HBM 显存带宽。 |
| **Padding Sentinel（`slot_idx = -1`）** | `reshape_and_cache_flash_kernel`（`csrc/cache_kernels.cu:350`） | CUDA Graph 往往需要把实际 Token 数补齐到固定档位，把补齐位置的 `slot_mapping` 设为 `-1`，内核自动跳过写入，防止污染真实 KV Cache。 |
| **ZMQ + `msgspec`** | `EngineCoreProc` 与 `AsyncMPClient` | 替代标准库 `multiprocessing.Queue` + `pickle`，用 ZeroMQ 套接字配合 C 扩展二进制编解码库 `msgspec`，大幅降低跨进程 IPC 延迟。 |
