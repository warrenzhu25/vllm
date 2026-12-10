# vLLM V1 原理与源码导读（完整单页版）

> 本文件由分章文档自动汇总，方便在 GitHub 浏览器中一页到底连续阅读。需要离线或 Kindle 阅读可下载 [vllm-study-guide-zh-CN.epub](vllm-study-guide-zh-CN.epub)。

## 目录

- [vLLM 深度解析指南：从 V1 引擎架构到 GPU 内核与分布式推理](#part-0)
- [第 1 章：LLM 推理瓶颈与 vLLM V1 多进程引擎架构](#part-1)
- [第 2 章：PagedAttention、KV Cache 管理与自动前缀缓存](#part-2)
- [第 3 章：连续批处理、统一调度器与 Chunked Prefill](#part-3)
- [第 4 章：GPUModelRunner、CUDA Graph 与高性能内核](#part-4)
- [第 5 章：分布式并行、投机解码与 PD 分离](#part-5)
- [第 6 章：vLLM V1 vs. SGLang 深度对比与系统设计启示](#part-6)
- [术语表与速查手册（Glossary）](#part-7)

---

<a id="part-0"></a>

## vLLM 深度解析指南：从 V1 引擎架构到 GPU 内核与分布式推理

本系列面向通用软件工程师与系统开发者，基于本机克隆的 vLLM 源码仓库（提交 `d4167fa`），用**原理博客 + 核心源码导读 + 术语表**的形式，系统拆解大语言模型（LLM）推理引擎 vLLM V1 的核心设计与工程实现。

每一章都遵循"先讲人话原理，再看核心源码"的阅读节奏：先用操作系统、数据库、分布式系统等通用工程直觉讲清问题与设计权衡，再结合真实文件路径、行号与源码片段逐行剖析。

---

## 阅读路线图

| 章节 | 文件 | 核心主题 | 适合读者 |
| :--- | :--- | :--- | :--- |
| 第 1 章 | [01-architecture-and-v1-engine.md](./01-architecture-and-v1-engine.md) | LLM 推理瓶颈（Prefill 与 Decode）、vLLM V1 多进程架构（`AsyncLLM` -> ZMQ IPC -> `EngineCore` -> `Executor` / `Worker`）、持久化 Batch 状态与零开销异步调度 | 所有读者（必读入门） |
| 第 2 章 | [02-paged-attention-kv-cache-and-prefix-caching.md](./02-paged-attention-kv-cache-and-prefix-caching.md) | PagedAttention 虚拟内存分页思想、`KVCacheManager` / `BlockPool` / `KVCacheCoordinator`、自动前缀缓存（APC 链式哈希 + LRU 淘汰）与混合模型 KV Cache（Mamba / SWA / MLA） | 关注显存管理与缓存的工程师 |
| 第 3 章 | [03-continuous-batching-scheduler-and-chunked-prefill.md](./03-continuous-batching-scheduler-and-chunked-prefill.md) | V1 统一调度器 `Scheduler`、Chunked Prefill（消除 ITL 尖刺）、Token Budget 分配、显存不足时的抢占与重算、异步调度器 `AsyncScheduler` | 关注调度与延迟优化的工程师 |
| 第 4 章 | [04-gpu-model-runner-cuda-graphs-and-kernels.md](./04-gpu-model-runner-cuda-graphs-and-kernels.md) | `GPUModelRunner` 与持久化 GPU 张量（`InputBuffers` / `InputBatch`）、`torch.compile` + 分段 CUDA Graph、Attention 后端（FlashAttention / FlashInfer / MLA）与自定义 CUDA 内核 | 关注 GPU 执行与性能调优的工程师 |
| 第 5 章 | [05-distributed-parallelism-speculative-and-disagg.md](./05-distributed-parallelism-speculative-and-disagg.md) | 多维并行（TP / PP / DP / EP）、投机解码（EAGLE / MTP / N-gram 与 Rejection Sampling）、Prefill-Decode 分离（PD 分离，`KVConnector` 与 NIXL） | 关注大规模集群部署的架构师 |
| 第 6 章 | [06-vllm-vs-sglang-tradeoffs-and-lessons.md](./06-vllm-vs-sglang-tradeoffs-and-lessons.md) | **vLLM V1 vs. SGLang** 深度架构对比（块哈希 APC vs. RadixAttention 前缀树、调度器、结构化输出、CUDA Graph、生态广度）与推理系统设计启示 | 做技术选型与架构评审的读者 |
| 术语表 | [glossary.md](./glossary.md) | LLM 推理核心指标与概念（TTFT、TPOT/ITL、KV Cache、PagedAttention、APC、Chunked Prefill、CUDA Graph、TP/PP/EP、MLA、投机解码、PD 分离）及 Python/PyTorch/CUDA 系统习惯用法 | 随时查阅的速查手册 |

---

## 仓库目录全景（V1 引擎布局）

在早期版本中，vLLM 曾同时维护 V0 与 V1 两套引擎代码。而在当前主干仓库中，**V1 架构已经成为绝对核心**，引擎、调度器、KV Cache 管理器、Worker 与 Attention 后端全部收敛在 `vllm/v1/` 目录下：

```text
vllm/
├── v1/                              # vLLM V1 核心推理引擎
│   ├── engine/                      # 前端异步入口与多进程引擎核心
│   │   ├── async_llm.py             # AsyncLLM：HTTP/API 前端异步门面
│   │   ├── core_client.py           # InprocClient / AsyncMPClient / DPLBAsyncMPClient（ZMQ IPC）
│   │   ├── core.py                  # EngineCore 与 EngineCoreProc（主循环与调度驱动）
│   │   ├── input_processor.py       # 分词、多模态预处理与请求构造
│   │   ├── output_processor.py      # 增量反分词（Detokenizer）与流式输出分发
│   │   └── coordinator.py           # 多 DP 实例的协调器
│   ├── core/                        # 调度与 KV Cache 显存管理
│   │   ├── kv_cache_manager.py      # KVCacheManager：面向调度器的块分配统一接口
│   │   ├── kv_cache_coordinator.py  # Unitary / HybridKVCacheCoordinator（支持混合架构）
│   │   ├── block_pool.py            # BlockPool 与 BlockHashToBlockMap（物理块池与 APC 索引）
│   │   ├── kv_cache_utils.py        # KVCacheBlock、FreeKVCacheBlockQueue、链式哈希函数
│   │   └── sched/
│   │       ├── scheduler.py         # V1 统一调度器（无 Prefill/Decode 阶段分裂）
│   │       ├── async_scheduler.py   # 异步调度器（基于占位符提前调度下一步）
│   │       └── output.py            # SchedulerOutput / NewRequestData / CachedRequestData
│   ├── executor/                    # 执行器抽象（单进程 / 多进程 / Ray）
│   │   ├── uniproc_executor.py      # 单卡单进程执行器
│   │   ├── multiproc_executor.py    # 单机多卡多进程执行器（collective_rpc）
│   │   └── ray_executor_v2.py       # 跨节点分布式 Ray 执行器
│   ├── worker/                      # 设备侧 Worker 与 ModelRunner
│   │   ├── gpu_worker.py            # GPU Worker 进程主体
│   │   └── gpu/
│   │       ├── model_runner.py      # GPUModelRunner（前向推理与采样主流程）
│   │       ├── input_batch.py       # InputBuffers 与 InputBatch（持久化 GPU 缓冲区）
│   │       ├── states.py            # RequestState（Worker 侧增量维护的请求状态）
│   │       ├── cudagraph_utils.py   # CUDA Graph 分派与 DP 同步
│   │       └── spec_decode/         # 投机解码（eagle / mtp / ngram / rejection_sampler）
│   ├── attention/                   # V1 统一 Attention 抽象与后端
│   │   ├── backends/                # flash_attn / flashinfer / triton_attn / mla / mamba2_attn
│   │   └── ops/                     # PagedAttention / FlashMLA / Triton 融合算子
│   └── structured_output/           # 结构化输出（xgrammar / guidance / outlines）
├── compilation/                     # torch.compile 与 Piecewise CUDA Graph 编译框架
│   ├── backends.py                  # 自定义编译后端
│   ├── piecewise_backend.py         # 按 Attention 边界切分子图与分段编译
│   └── cuda_graph.py                # CUDAGraphWrapper（捕获与重放）
├── distributed/                     # 分布式通信与 PD 分离
│   ├── parallel_state.py            # TP / PP / DP / EP / DCP / PCP 通信组管理
│   └── kv_transfer/kv_connector/v1/ # KVConnectorBase_V1 与 NIXL / Mooncake / LMCache 连接器
└── csrc/                            # 高性能 C++/CUDA/ROCm 自定义内核
    ├── cache_kernels.cu             # reshape_and_cache / copy_blocks 等 KV 缓存内核
    ├── attention/                   # PagedAttention 与各类注意力 CUDA 内核
    ├── moe/                         # Fused MoE 内核
    └── quantization/                # FP8 / AWQ / GPTQ / NVFP4 量化算子
```

---

## vLLM 与主流 LLM 推理引擎横向对比

在实际生产选型中，开发者常会在 **vLLM**、**SGLang**、**TensorRT-LLM** 与 **TGI（Text Generation Inference）** 之间做权衡。下表从工程定位、核心机制与生态维度做一个速览（第 6 章会对 vLLM V1 与 SGLang 做更深入的源码级对比）：

| 对比维度 | vLLM (V1) | SGLang | TensorRT-LLM | TGI (Hugging Face) |
| :--- | :--- | :--- | :--- | :--- |
| **核心定位** | 通用高吞吐生产推理引擎，模型覆盖最广 | 面向 Agent/多轮/结构化生成的高性能推理与编程框架 | NVIDIA 深度硬件优化的极致性能推理引擎 | Hugging Face 官方出品的开箱即用推理服务 |
| **KV Cache 管理** | PagedAttention + 块级链式哈希 APC（O(1) 哈希查表 + LRU 链表） | RadixAttention（基数树 Radix Tree 管理共享前缀，支持细粒度树剪枝） | Paged KV Cache + KV Cache Reuse（C++ 运行时管理） | PagedAttention（受 vLLM 启发，Rust 调度器） |
| **核心运行时语言** | Python 调度/控制面 + C++/CUDA/Triton 算子 | Python 控制面 + C++/CUDA/FlashInfer 算子 | C++ 执行引擎（TensorRT 编译期图优化）+ Python API | Rust Router/调度 + Python/CUDA 模型执行 |
| **图编译与 CUDA Graph** | `torch.compile` + Piecewise CUDA Graph（原生兼容 Chunked Prefill） | 静态 Decode CUDA Graph + FlashInfer 深度集成 | TensorRT 引擎整图编译与算子融合（构建耗时较长） | 基础 CUDA Graph 支持 |
| **结构化输出** | XGrammar / Guidance / Outlines（异步编译 + 位掩码） | 压缩有限状态机（Jump-Forward Decoding 跳跃解码） | XGrammar 集成 | Outlines / Guidance 集成 |
| **生态与上手成本** | 极低：支持绝大多数开源架构（Dense / MoE / Mamba / VLM） | 低：DeepSeek / Llama / Qwen 等主流模型优化极快 | 中高：需适配 TensorRT 生态，深度绑定 NVIDIA GPU | 低：与 HF Hub 无缝衔接，但前沿特性更新较慢 |

如果你是第一次系统学习 LLM 推理引擎，建议按顺序从 [第 1 章：背景与 V1 多进程引擎架构](./01-architecture-and-v1-engine.md) 开始阅读。


---

<a id="part-1"></a>

## 第 1 章：LLM 推理瓶颈与 vLLM V1 多进程引擎架构

## 1.1 为什么 LLM 推理这么难？（给通用软件工程师的直觉）

在传统 Web 服务或推荐系统里，模型推理通常是一次"输入特征 -> 矩阵乘法 -> 输出打分"的无状态前向计算。但大语言模型（LLM）推理完全不同——它是一个**有状态、自回归（Autoregressive）、两阶段特性截然相反**的计算过程。

当你向大模型发送一段 2000 字的提示词（Prompt），并让它生成 500 字的回复时，GPU 实际上经历了两个截然不同的阶段：

1. **Prefill（预填充阶段）**：一次性把这 2000 个输入 Token 全部送进 Transformer 网络，并行计算所有 Token 之间的注意力，并输出第一个生成 Token。这个阶段是一次大规模的矩阵乘矩阵（GEMM），**瓶颈在于 GPU 算力（Compute-Bound）**。它直接决定了用户看到第一个字的等待时间，即 **TTFT（Time To First Token，首字延迟）**。
2. **Decode（解码阶段）**：拿到第 1 个生成 Token 后，再把它喂回模型预测第 2 个 Token，如此循环 500 次。为了避免每次都把前面 2000 多个 Token 重新算一遍，引擎必须把每一层注意力计算产生的 Key 和 Value 向量缓存在显存里，这就是 **KV Cache**。在 Decode 的每一步中，模型只处理 1 个新 Token，却要把整个模型几十 GB 的权重和不断膨胀的 KV Cache 从显存（HBM）搬运到计算核心（SRAM）做一次矩阵乘向量（GEMV）。此时 GPU 算力大量闲置，**瓶颈完全卡在显存带宽（Memory-Bandwidth Bound）和显存容量（KV-Cache Bound）上**。它直接决定了后续每个字的吐字速度，即 **TPOT（Time Per Output Token）** 或 **ITL（Inter-Token Latency，字间延迟）**。

| 阶段 | 单请求单步输入 Token 数 | 核心计算形态 | 主要硬件瓶颈 | 决定核心指标 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill（预填充）** | 数百到数万（整段 Prompt） | 矩阵乘矩阵（GEMM） | GPU 算力（Compute-Bound） | TTFT（首字延迟） |
| **Decode（解码）** | 1（投机解码时为少量几个） | 矩阵乘向量（GEMV） | 显存带宽与容量（Memory-Bound） | TPOT / ITL（字间延迟） |

这个物理规律引出了 LLM 推理引擎的三大核心挑战：
- **显存容量挑战**：单个 70B 模型在 BF16 下权重约 140 GB，留给 KV Cache 的显存寸土寸金，绝不能像传统 `malloc` 那样因为预分配最大长度而产生大量碎片（第 2 章 PagedAttention 解决）。
- **批处理与延迟平衡**：Decode 阶段必须把几十上百个请求拼成一个 Batch，才能分摊搬运模型权重的显存带宽成本；但如果把长 Prefill 和短 Decode 混在一起处理不好，就会卡死所有在线用户的吐字速度（第 3 章 Chunked Prefill 解决）。
- **CPU 调度开销不能拖慢 GPU**：当单步 Decode 在 H100 上只需要几毫秒甚至不到 1 毫秒时，如果 Python 侧的 HTTP 解析、分词（Tokenization）、调度器计算、反分词（Detokenization）和 GPU 串行执行，GPU 就会出现大量空泡（Bubble）。**这正是 vLLM 从 V0 彻底重构为 V1 架构的根本动因。**

---

## 1.2 vLLM V1 的多进程隔离架构

在早期 vLLM V0 中，API 前端、分词、调度、模型前向与反分词高度耦合在同一个 Python 进程或紧耦合的事件循环里。Python 的 GIL（全局解释器锁）和垃圾回收（GC）很容易在吞吐拉高后成为瓶颈——明明 GPU 还能算，CPU 却卡在把几千个 Token ID 转成 UTF-8 字符串上。

vLLM V1 采用了类似现代浏览器或数据库的**彻底进程隔离 + 异步流水线**设计，把整个系统拆成三层：

```text
                        [ 客户端 HTTP / OpenAI API 请求 ]
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  前端进程 (Frontend / API Server Process)                               │
│  AsyncLLM (vllm/v1/engine/async_llm.py)                                 │
│  ├── InputProcessor：分词、多模态预处理                                  │
│  ├── OutputProcessor + Detokenizer：增量反分词、流式推送给客户端         │
│  └── AsyncMPClient (core_client.py)：通过 ZMQ Socket 与核心引擎异步通信  │
└───────────────────┬─────────────────────────────────▲───────────────────┘
                    │ ZMQ IPC (EngineCoreRequest)     │ ZMQ IPC (EngineCoreOutputs)
                    ▼                                 │
┌─────────────────────────────────────────────────────────────────────────┐
│  引擎核心进程 (EngineCore Process)                                       │
│  EngineCoreProc (vllm/v1/engine/core.py)                                │
│  ├── 输入/输出独立后台线程：负责 ZMQ 收发与 msgspec 序列化/反序列化      │
│  ├── Scheduler / AsyncScheduler：统一调度、Token 预算与 KV 块管理        │
│  └── run_busy_loop()：紧致无阻塞的调度与执行主循环                       │
└───────────────────┬─────────────────────────────────▲───────────────────┘
                    │ collective_rpc (SHM / ZMQ / Ray)│ ModelRunnerOutput
                    ▼                                 │
┌─────────────────────────────────────────────────────────────────────────┐
│  执行器与 GPU Worker 进程组 (Executor & Worker Processes)                │
│  MultiprocExecutor (vllm/v1/executor/multiproc_executor.py)             │
│  └── GPUWorker × N -> GPUModelRunner (vllm/v1/worker/gpu/model_runner.py)│
│      ├── RequestState：持久化缓存请求状态（增量更新，减少 IPC 载荷）      │
│      └── InputBuffers / CUDA Graph：零拷贝张量复用与极速前向执行         │
└─────────────────────────────────────────────────────────────────────────┘
```

这个架构带来了四个立竿见影的工程收益：
1. **CPU 密集型工作彻底移出关键路径**：分词、反分词、Stop String 匹配、HTTP SSE 推流全部留在前端进程 `AsyncLLM` 中；`EngineCoreProc` 只处理纯粹的整数 Token ID，完全不被字符串处理和 HTTP 事件循环阻塞。
2. **ZMQ + `msgspec` 极低延迟进程通信**：前后端之间使用 ZeroMQ（IPC 或 TCP）配合 `msgspec` 高性能二进制编码通信，且 `EngineCoreProc` 内部用独立的输入/输出线程做收发，主循环只从内存队列 `input_queue` / `output_queue` 读写。
3. **持久化输入批处理（Persistent Input Batching）**：Worker 进程在本地缓存所有活跃请求的完整信息（Prompt、采样参数、Block Table 等）。每一步调度时，`EngineCore` 只需发送**增量变更（Diff）**——新加入的请求、新追加的 KV 块 ID、已结束的请求 ID——大幅削减 IPC 序列化开销。
4. **天然支持多机与数据并行（DP）**：由于前端通过 `EngineCoreClient` 抽象（`InprocClient`、`AsyncMPClient`、`DPAsyncMPClient`、`DPLBAsyncMPClient`）与后端解耦，扩展到多 DP 副本负载均衡时，前端几乎无需改动业务逻辑。

---

## 1.3 核心源码导读

### 1.3.1 前端 `AsyncLLM` 的后台输出循环

在前端进程中，`AsyncLLM` 维护了一个后台协程 `_run_output_handler()`，它持续从 `EngineCoreClient` 拉取 `EngineCoreOutputs`，按块（`chunk_size`）交给 `OutputProcessor` 做反分词并推送到每个请求的异步流，中间主动 `await asyncio.sleep(0)` 让出事件循环，避免大批量响应饿死新进来的 HTTP 请求。

源码位置：`vllm/v1/engine/async_llm.py:892-963`

```python
    def _run_output_handler(self):
        """Background loop: pulls from EngineCore and pushes to AsyncStreams."""
        if self.output_handler is not None:
            return

        engine_core = self.engine_core
        output_processor = self.output_processor
        # ... 省略部分局部引用绑定（避免闭包对 self 形成循环引用）...
        chunk_size = envs.VLLM_V1_OUTPUT_PROC_CHUNK_SIZE

        async def output_handler():
            try:
                while True:
                    # 1) 异步等待并拉取来自 EngineCore 进程的批量输出
                    outputs = await engine_core.get_output_async()
                    num_outputs = len(outputs.outputs)

                    # 按 chunk_size 分片处理，防止单次反分词占用事件循环过久
                    engine_core_outputs = outputs.outputs
                    for start in range(0, num_outputs, chunk_size):
                        end = start + chunk_size
                        outputs_slice = engine_core_outputs[start:end]
                        # 2) 反分词并将 RequestOutput 推入各请求的 AsyncStream 队列
                        processed_outputs = output_processor.process_outputs(
                            outputs_slice,
                            outputs.timestamp,
                            iteration_stats,
                            weight_version=outputs.weight_version,
                            packed_logprobs=outputs.packed_logprobs,
                            first_output_idx=start,
                        )

                        # 分片之间主动让出事件循环，保证高并发下新请求能及时接入
                        if end < num_outputs:
                            await asyncio.sleep(0)

                        # 3) 如果反分词阶段命中了 stop_strings，通知 EngineCore 中止该请求
                        if processed_outputs.reqs_to_abort:
                            await engine_core.abort_requests_async(
                                processed_outputs.reqs_to_abort
                            )
```

注意第 3 步的细节：因为 `EngineCore` 只认识整数 Token ID 而不知道文本字符串，所以像 `stop=["\n\nUser:"]` 这类依赖文本匹配的停止条件是在前端 `OutputProcessor` 里判断的；一旦命中，前端立即通过 `abort_requests_async` 通知 `EngineCore` 释放显存。

### 1.3.2 `EngineCoreProc` 的紧致主循环

进入 `EngineCore` 进程后，核心驱动逻辑非常简洁，就是一个不断轮询输入队列并推进引擎步进的 `run_busy_loop()`。

源码位置：`vllm/v1/engine/core.py:1877-1888`

```python
    @fault_tolerant_wrapper
    def run_busy_loop(self):
        """Core busy loop of the EngineCore."""
        while self._handle_shutdown():
            # 1) 从输入队列拉取新请求/中止指令（空闲时会阻塞等待，不空转烧 CPU）
            self._process_input_queue()
            # 在 GPU 执行前后分别发布队列计数，供 DP 负载均衡器获取最新负载
            self._maybe_publish_request_counts()
            # 2) 执行一次调度 + 模型推理步进，并将结果放入 output_queue
            self._process_engine_step()
            self._maybe_publish_request_counts()

        raise SystemExit
```

`_process_engine_step()` 会调用 `self.step_fn()`。根据是否开启流水线并行（PP）或异步调度（Async Scheduling），`self.step_fn` 会指向两个方法之一：
- **标准同步路径 `EngineCore.step()`**：调度 -> 发起 `execute_model(non_block=True)` -> 在 GPU 执行期间并行计算结构化输出的 `grammar_bitmask` -> 等待模型输出与采样 -> `update_from_output()` 更新调度器状态。
- **异步批量队列路径 `EngineCore.step_with_batch_queue()`**：利用 `batch_queue`（双端队列）让 CPU **提前调度下一步并提交给 GPU**，实现 CPU 调度与 GPU 执行的完全重叠（Zero-Overhead Async Scheduling）。

先看标准 `step()` 中巧妙的**计算重叠**——甚至在同步模式下，vLLM 也会在 GPU 跑前向传播的同时，利用 CPU 计算结构化输出的 Grammar Bitmask：

源码位置：`vllm/v1/engine/core.py:713-743`

```python
    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        if not self.scheduler.has_requests():
            return {}, False
        # 1) 调度器计算本步需要执行的请求和 Token 分配方案
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1
        # 2) 非阻塞提交模型前向计算给 Executor/Worker
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        # 3) 趁 GPU 正在执行 Transformer 前向，CPU 并行生成结构化输出掩码
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with self.log_error_detail(scheduler_output):
            # 4) 等待前向完成，期间顺便处理新到达的输入请求（_handle_inputs_while_waiting）
            model_output = self._wait_for_output(future)
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
        iteration_details = self._untimed_iteration_details(scheduler_output)

        # 5) 先处理推理期间收到的 Abort，再把新采样出的 Token 写回调度器
        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)
        self._attach_weight_version(engine_core_outputs)

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

### 1.3.3 零开销异步调度：`step_with_batch_queue()`

在极低延迟场景下（例如小模型或大 Tensor Parallelism），如果每一步都要等 GPU 采样出 Token 后，CPU 才能开始算下一步的 `schedule()`，GPU 就会在两步之间干等几百微秒。

vLLM V1 通过 `step_with_batch_queue()` + `AsyncScheduler` 解决了这个问题：只要 `batch_queue` 还没满（例如队列深度为 2，或者等于流水线并行度 `pp_size`），CPU 就会先用"占位符（Placeholder）"假设第 N 步一定会产出 1 个新 Token，立刻调度第 N+1 步并提交给 GPU 队列；等第 N 步的结果真正从 GPU 返回时，再在 Worker 侧把第 N 步实际采样出的 Token ID 原地填入第 N+1 步的输入张量中！

源码位置：`vllm/v1/engine/core.py:775-859`（节选核心控制流）

```python
    def step_with_batch_queue(
        self,
    ) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        batch_queue = self.batch_queue
        assert batch_queue is not None
        assert len(batch_queue) < self.batch_queue_size

        model_executed = False
        # 1) 优先填满 batch_queue：只要队列未满且有可调度请求，立刻调度并异步提交
        if self.deferred_step is None and self.scheduler.should_schedule():
            scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
            with self.log_error_detail(scheduler_output):
                exec_future = self.model_executor.execute_model(
                    scheduler_output, non_block=True
                )
            # ... 省略 grammar_output 与 sample_tokens(non_block=True) 提交 ...
            if self.deferred_step is None:
                # 将本步的 Future 压入队列左侧
                batch_queue.appendleft((future, scheduler_output, exec_future))
                if len(batch_queue) < self.batch_queue_size and (
                    model_executed or self.scheduler.should_schedule()
                ):
                    # 队列还没满：不阻塞等待 GPU 结果，直接返回继续调度下一批！
                    return None, model_executed

        # 2) 队列已满（或暂无更多可调度请求）：从队列右侧取出最早提交的批次并等待结果
        future, scheduler_output, exec_model_fut = batch_queue.pop()
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
```

### 1.3.4 `MultiprocExecutor`：如何高效驱动多张 GPU

当单机使用多卡（例如 Tensor Parallelism = 8）时，`EngineCore` 通过 `MultiprocExecutor` 向 8 个 `GPUWorker` 进程广播指令。值得注意的是一个非常精妙的优化：`unique_reply_rank=self.output_rank`。在 TP 模式下，所有 8 张卡都会协同完成前向计算，但最终采样出的 `ModelRunnerOutput` 只需要由 `output_rank`（通常是 Rank 0）这一个 Worker 回传给 `EngineCore`，避免 8 份冗余结果塞满 IPC 通道。

源码位置：`vllm/v1/executor/multiproc_executor.py:438-462`

```python
    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            # 仅让 output_rank 回传结果，其余 TP Worker 只执行不回传，降低 IPC 开销
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )

    def sample_tokens(  # type: ignore[override]
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        return self.collective_rpc(
            "sample_tokens",
            args=(grammar_output,),
            unique_reply_rank=self.output_rank,
            non_block=non_block,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )
```

---

## 本章小结

vLLM V1 架构的精髓可以概括为三句话：
1. **进程解耦**：前端 `AsyncLLM` 专攻文本、HTTP 和流式推送，`EngineCoreProc` 专攻纯整数调度，Worker 专攻 GPU 计算，互不抢占 GIL。
2. **增量通信**：通过 `NewRequestData` 与 `CachedRequestData` 配合 Worker 侧持久化状态，每步只传 Diff，把 IPC 开销压到极致。
3. **异步重叠**：通过 `step_with_batch_queue` 与占位符机制，把 CPU 调度开销完全藏在 GPU 前向计算的时间阴影之下。

下一章我们将深入 vLLM 最负盛名的核心机制：[第 2 章：PagedAttention、KV Cache 管理与自动前缀缓存](./02-paged-attention-kv-cache-and-prefix-caching.md)。


---

<a id="part-2"></a>

## 第 2 章：PagedAttention、KV Cache 管理与自动前缀缓存

## 2.1 从操作系统虚拟内存理解 PagedAttention

在 vLLM 诞生之前，大多数推理框架管理 KV Cache 的方式非常粗暴：每个请求进来时，按照它可能生成的最大长度（比如 `max_model_len = 4096`），在显存里申请一块**连续的大数组**。

这会带来三个灾难性的浪费（操作系统课本里的经典问题）：
1. **预留浪费（Reserved）**：你给请求预留了 4096 个 Token 的空间，结果模型只回复了 50 个字就结束了，剩下 98% 的显存在请求运行期间白白占着茅坑。
2. **内部碎片（Internal Fragmentation）**：即便按当前长度动态扩容，也总要多留余量，且每次扩容都可能触发昂贵的显存拷贝。
3. **外部碎片（External Fragmentation）**：不同请求的显存大小不一，释放后在显存里留下大量不连续的小空洞，新请求明明总空闲显存够，却找不到连续空间。

vLLM 提出的 **PagedAttention**，本质上就是把操作系统的**虚拟内存分页（Virtual Memory Paging）**搬进了 GPU 显存：

- **逻辑块（Logical Block）**：在请求的视角里，它的 Token 序列是连续的，按固定大小 `block_size`（常见为 16 个 Token）切成一块块逻辑页。
- **物理块（Physical Block）**：在 GPU 显存启动初始化时，vLLM 一次性把剩余可用显存全部划成一个巨大的物理块池（`BlockPool`），按 `block_id = 0, 1, ..., num_gpu_blocks - 1` 编号。
- **页表（Block Table）**：每个请求维护一张映射表 `block_ids: list[int]`，记录"第 0 个逻辑块在物理块 7，第 1 个逻辑块在物理块 42，第 2 个逻辑块在物理块 3……"。物理块完全不需要连续！请求每多生成 16 个 Token，按需再领 1 个新物理块即可，显存浪费被压缩到最多最后一个未填满的块（平均不到 8 个 Token）。

更棒的是，分页机制天然解锁了**写时复制（Copy-on-Write）与跨请求共享**——如果两个请求的开头 1000 个 Token 完全相同（例如同一个 System Prompt 或同一篇超长文档），它们的页表可以直接指向**同一批物理块**，只需增加物理块的引用计数 `ref_cnt`！这就是**自动前缀缓存（Automatic Prefix Caching，APC）**的基石。

---

## 2.2 自动前缀缓存（APC）：链式哈希 + O(1) LRU 淘汰

怎么快速判断两个请求的开头有哪些物理块可以复用？

你不能只拿当前块里的 16 个 Token 做哈希！因为 Transformer 的自注意力是因果依赖的：同样一句话"请总结一下"，放在"文章 A"后面和放在"文章 B"后面，算出来的 KV 向量是完全不一样的。

因此，vLLM 对每个写满的物理块采用**链式哈希（Hash Chaining）**：
- 第 0 块的哈希 = `hash(NONE_HASH, block_0_tokens, extra_keys)`
- 第 1 块的哈希 = `hash(block_0_hash, block_1_tokens, extra_keys)`
- 第 k 块的哈希 = `hash(block_{k-1}_hash, block_k_tokens, extra_keys)`

其中 `extra_keys` 用来区分同一段文本下的不同上下文（例如多模态图片的哈希、LoRA Adapter ID、Prompt Embeddings 等），防止缓存串台。

当请求结束释放它的物理块时，vLLM 并不会立刻把显存里的 KV 数据清空，而是把 `ref_cnt` 减 1：
- 当 `ref_cnt` 降为 0 时，这个块进入**空闲块双向链表（`FreeKVCacheBlockQueue`）**，但它的 `block_hash` 依然保留在哈希表 `BlockHashToBlockMap` 中！
- 如果在这块显存被别人覆盖之前，又来了一个拥有相同前缀的新请求，只要查表命中，直接把 `ref_cnt` 从 0 加回 1，并把它从空闲链表中摘除（`touch`），**零计算复用整个前缀的 KV Cache**。
- 如果显存紧张需要分配新块，就从空闲链表的**头部（最久未使用，LRU）**弹出一个块，擦除它旧的哈希记录并复用它的显存。同时，那些**从未被缓存过的普通块（无哈希）**释放时会插到链表头部（LIFO 优先复用），而**带哈希的缓存块**释放时插到链表尾部（FIFO/LRU 最后淘汰），保证有效缓存尽可能晚被驱逐！

---

## 2.3 混合模型架构的 KV Cache 协调（Mamba / SWA / MLA）

现代大模型不再只有单一的标准全注意力（Full Attention）层了：
- **滑动窗口注意力（Sliding Window Attention, SWA）**（如 Gemma、Mistral）：只需要保留最近 W 个 Token 的 KV，滑出窗口的旧块可以提前释放，页表前端用 `null_block`（`block_id = 0`）占位。
- **状态空间模型混合架构（Mamba + Attention Hybrid）**（如 Jamba、MiniMax、Qwen3-Next）：Mamba 层存的不是逐 Token 增长的 KV，而是固定大小的循环状态（Recurrent State），其块大小和缓存语义与全注意力层完全不同。
- **多头潜在注意力（MLA，Multi-head Latent Attention）**（如 DeepSeek-V2/V3/R1）：把 K 和 V 压缩成一个低维潜向量存储，单块显存结构与标准 GQA 不同。

vLLM V1 的设计非常优雅：它没有在调度器里写满 `if is_mamba: ... elif is_swa: ...`，而是引入了三层抽象：
1. **`KVCacheManager`**（`vllm/v1/core/kv_cache_manager.py`）：面向 `Scheduler` 的统一门面，对外只暴露 `get_computed_blocks()`、`allocate_slots()`、`free()`。
2. **`KVCacheCoordinator`**（`vllm/v1/core/kv_cache_coordinator.py`）：根据模型是否包含多种 KV 类型，自动选择 `UnitaryKVCacheCoordinator`（纯注意力模型）、`HybridKVCacheCoordinator`（混合架构）或 `KVCacheCoordinatorNoPrefixCache`。它负责协调所有 **KV Cache Group**，确保前缀缓存命中的长度在所有层组之间是对齐且一致的。
3. **`SingleTypeKVCacheManager`**（`vllm/v1/core/single_type_kv_cache_manager.py`）：针对单一类型（`FullAttentionManager`、`SlidingWindowManager`、`MambaManager`、`CrossAttentionManager`）的具体分配与回收策略，底层全部共享同一个 `BlockPool`。

| 组件 | 核心职责 | 典型子类 / 数据结构 |
| :--- | :--- | :--- |
| `KVCacheManager` | 调度器交互门面：前缀查表、槽位分配、释放、指标统计 | `KVCacheBlocks`（按 Group 分组的块列表） |
| `KVCacheCoordinator` | 跨层组协调，处理不同 Group 块大小对齐与最短木板命中长度 | `UnitaryKVCacheCoordinator`、`HybridKVCacheCoordinator` |
| `BlockPool` | 物理块池管理：O(1) 分配/回收、引用计数、LRU 驱逐与 APC 哈希映射 | `FreeKVCacheBlockQueue`、`BlockHashToBlockMap` |
| `KVCacheSpec` | 描述每层 KV 张量几何形状与语义（位于 `vllm/v1/kv_cache_interface.py`） | `AttentionSpec`、`MLAAttentionSpec`、`MambaSpec` |

---

## 2.4 核心源码导读

### 2.4.1 物理块元数据与链式哈希

先看物理块在内存里的表示 `KVCacheBlock`：它使用了 `@dataclass(slots=True)` 消除 Python 实例字典的内存开销，并且直接把双向链表指针 `prev_free_block` / `next_free_block` 内嵌在节点里（侵入式链表），让节点在空闲链表中的插入与摘除都是严格 O(1) 且零额外对象分配。

源码位置：`vllm/v1/core/kv_cache_utils.py:159-185`

```python
@dataclass(slots=True)
class KVCacheBlock:
    """KV-cache block metadata."""

    # 物理块编号，范围 0 到 num_gpu_blocks - 1
    block_id: int
    # 引用计数：>0 表示正在被活跃请求使用；==0 表示在空闲链表中（可能是 APC 淘汰候选）
    ref_cnt: int = 0
    # 指向所属 BlockPool 的弱引用，避免循环引用
    pool: "weakref.ref[BlockPool] | None" = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    # 块写满并加入前缀缓存后的哈希键（包含 block_hash + group_id）
    block_hash: BlockHashWithGroupId | None = None
    # 该哈希覆盖的前缀 Token 数量（完整块时等于块边界，部分命中时可在块内）
    block_hash_num_tokens: int | None = None

    # 侵入式双向链表指针，专供 FreeKVCacheBlockQueue 做 O(1) LRU 操作
    prev_free_block: "KVCacheBlock | None" = None
    next_free_block: "KVCacheBlock | None" = None

    # 是否为占位空块（block_id=0），永不参与缓存与引用计数释放
    is_null: bool = False
```

再看链式哈希的实现 `hash_block_tokens()`，简短却直击本质：

源码位置：`vllm/v1/core/kv_cache_utils.py:747-777`

```python
def hash_block_tokens(
    hash_function: Callable[[Any], bytes],
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    if not parent_block_hash:
        # 第一个块没有父块，使用全局种子 NONE_HASH
        parent_block_hash = NONE_HASH

    curr_block_token_ids_tuple = tuple(curr_block_token_ids)
    # 将 (父块哈希, 当前块 Token 序列, 扩展键如多模态/LoRA) 整体哈希
    return BlockHash(
        hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))
    )
```

### 2.4.2 `BlockHashToBlockMap` 与 Python GC 优化细节

在 `vllm/v1/core/block_pool.py` 中，藏着一个极具 Python 系统工程味的优化：`BlockHashToBlockMap` 在 `_cache` 字典里**只存 `int` 类型的 `block_id`，不存 `KVCacheBlock` 对象引用**，并且显式调用 `gc_untrack({})` 让 Python 的循环垃圾回收器跳过这个可能包含数十万条目的字典！因为一旦在热路径上触发完整 GC 扫描几十万个 Python 对象，延迟立刻飙升几十毫秒。

源码位置：`vllm/v1/core/block_pool.py:56-70`

```python
    def __init__(self, blocks: list[KVCacheBlock]):
        self._blocks = blocks
        # 仅保存 key -> block_id (int)，并显式取消 GC 跟踪，避免百万级缓存拖慢 Python GC
        self._cache: dict[BlockHashWithGroupId, int] = gc_untrack({})
        # 仅当同一个哈希存在多个重复物理块时，才放到 _dup_ids 中（保证主表无嵌套容器）
        self._dup_ids: dict[BlockHashWithGroupId, dict[int, None]] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """Gets any block with the given block hash key."""
        block_id = self._cache.get(key)
        return None if block_id is None else self._blocks[block_id]
```

### 2.4.3 `BlockPool` 的分配、命中（`touch`）与差异化释放（`free_blocks`）

下面这段代码展示了 PagedAttention + APC 物理块生命周期的完整闭环：
- **`get_new_blocks()`**：从空闲链表左端（头部）弹出 `num_blocks` 个块；如果弹出的块带有旧的 `block_hash`，触发 `_maybe_evict_cached_block()` 把它从 APC 哈希表驱逐，再把 `ref_cnt` 设为 1。
- **`touch()`**：前缀缓存命中时调用，如果该块原本 `ref_cnt == 0`（正躺在空闲链表里等待被淘汰），立刻 `remove()` 救回，并将 `ref_cnt += 1`。
- **`free_blocks()`**：释放块时，未缓存的块放到队列头部（`prepend_n`，LIFO 优先复用，GPU 缓存局部性更好）；已缓存的块放到队列尾部（`append_n`，FIFO 实现 LRU 淘汰）。

源码位置：`vllm/v1/core/block_pool.py:673-714` 与 `780-845`（节选核心逻辑）

```python
    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        # 从双向链表头部批量弹出最优先复用/最久未使用的空闲块
        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)
        if self._reuse_watchers:
            self._notify_reuse(ret)

        if self.enable_caching:
            for block in ret:
                # 若该块曾是 APC 缓存块，覆盖前先从哈希表驱逐并清理旧哈希
                if block.block_hash is not None:
                    self._maybe_evict_cached_block(block)
                assert block.ref_cnt == 0
                block.ref_cnt = 1
        # ... 省略关闭 caching 与 metrics_collector 分支 ...
        return ret

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        for block in blocks:
            if block.is_null:
                continue
            # ref_cnt==0 说明它当前处于空闲链表（淘汰候选），命中后立即移出链表
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        for block in ordered_blocks:
            if block.is_null:  # null_block 永不回收
                continue
            # ... 省略跨池释放处理 ...
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                if block.block_hash is None or not self.enable_caching or evict_first:
                    # 无哈希块：插到队头，下次优先复用
                    blocks_to_evict_first.append(block)
                else:
                    # 已缓存块：插到队尾，保留尽可能久（LRU）
                    blocks_to_evict_last.append(block)

        self.free_block_queue.prepend_n(blocks_to_evict_first)
        self.free_block_queue.append_n(blocks_to_evict_last)
```

### 2.4.4 `KVCacheManager.allocate_slots()` 的五段式槽位视图

在 `vllm/v1/core/kv_cache_manager.py:477-498` 中，源码注释用一张非常经典的布局图解释了单次分配需要处理的所有 Token 区间：

```text
----------------------------------------------------------------------
| < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
----------------------------------------------------------------------
                                          |   < to be computed >     |
----------------------------------------------------------------------
                          |            < to be allocated >           |
----------------------------------------------------------------------
```

这 5 段分别代表：
1. **`comp`**：之前步骤已经算好且已在页表里的 Token（`request.num_computed_tokens`）。
2. **`new_comp`**：本步刚通过本地 APC 命中的前缀缓存块（需要 `touch` 增加引用计数，无需重算）。
3. **`ext_comp`**：外部存储或 PD 分离中由 `KVConnector` 传过来的已计算 Token（需要分配物理块承接数据，无需重算）。
4. **`new`**：本步真正要送进 GPU 计算的新 Token（包含 Prompt 分块、新生成 Token 或待验证的投机 Draft Token）。
5. **`lookahead`**：为 EAGLE 等带 KV Cache 的投机解码模型预留的前瞻槽位。

此外，在 `get_computed_blocks()`（`vllm/v1/core/kv_cache_manager.py:345-356`）里还有一个容易被忽略的细节：即使整段 Prompt 100% 命中了前缀缓存，vLLM 也会把最大命中长度限制在 `prompt_length - 1`——因为至少要重新跑最后一个 Token 的前向计算，才能拿到 logits 来采样生成第一个输出字！

---

## 本章小结

- **PagedAttention** 把操作系统虚拟内存分页引入显存管理，用非连续物理块 + 页表彻底消灭外部碎片与预分配浪费。
- **APC（自动前缀缓存）** 通过父子链式哈希确保注意力因果一致性，结合侵入式双向链表与无 GC 跟踪哈希表，以 O(1) 开销实现跨请求 KV 复用与 LRU 淘汰。
- **混合架构协调器**（`HybridKVCacheCoordinator`）把 Full Attention、Sliding Window、Mamba 和 MLA 统一在同一个物理块池与分组抽象下，让上层调度器无需关心底层模型的注意力形态。

下一章我们将看调度器如何利用这套 KV Cache 管理器，在每一步把 Prefill 和 Decode 完美揉进同一个 Batch：[第 3 章：连续批处理、统一调度器与 Chunked Prefill](./03-continuous-batching-scheduler-and-chunked-prefill.md)。


---

<a id="part-3"></a>

## 第 3 章：连续批处理、统一调度器与 Chunked Prefill

## 3.1 从静态批处理到 Continuous Batching 与 Chunked Prefill

为了理解 vLLM V1 调度器的精妙之处，先回顾一下推理调度演进的三个阶段：

1. **静态批处理（Static Batching）**：凑齐 8 个请求一起跑，必须等最长的那个请求吐完最后一个字，这批才算结束。短请求早早结束了却占着显存干等，GPU 利用率极低。
2. **迭代级连续批处理（Continuous Batching，Orca / vLLM V0）**：把调度粒度缩小到**每一个前向迭代步（Step）**。只要某个请求输出了 EOS（结束符），立刻在下一步把它踢出 Batch，同时从等待队列塞进一个新请求。
3. **Chunked Prefill（分块预填充）与统一调度（Sarathi / vLLM V1）**：传统连续批处理有个致命痛点——当一个包含 16,000 Token 的超长 Prompt 新请求插队进来做 Prefill 时，这一步的前向计算会耗时几百毫秒甚至上秒，导致同批里所有正在流畅吐字的 Decode 用户全部卡顿，**ITL（字间延迟）出现剧烈尖刺**。

**Chunked Prefill** 的解法像操作系统的**时间片轮转（Time-Slicing）**：
- 给每一步设定一个全局的 **Token 预算（`token_budget = max_num_batched_tokens`，例如 2048 或 8192）**。
- 先满足所有正在运行的请求（主要是每次只需要 1 个 Token 的 Decode 请求），假设 100 个在线 Decode 请求消耗了 100 个预算。
- 剩下的 `2048 - 100 = 1948` 个预算，才分给长 Prompt 的 Prefill 请求——只算它前 1948 个 Token，算完存进 KV Cache，剩下的留到下一步再继续算！
- 更妙的是，Decode 的 100 个 Token 和 Prefill 分块的 1948 个 Token 拼在**同一次 GPU 前向传播**里一起算：原本 Memory-Bound 的 Decode 顺便"搭了便车"，而原本 Compute-Bound 的 Prefill 被切成了可控的小片，吞吐和延迟（ITL）同时达到最优。

| 调度策略 | Prefill 与 Decode 是否混跑 | 长 Prompt 对在线 Decode 延迟影响 | GPU 算力与显存带宽利用率 |
| :--- | :--- | :--- | :--- |
| 静态批处理 | 否（全批同步等最慢者） | 极高（队头阻塞严重） | 低 |
| 传统 Continuous Batching | 否（单独切出 Prefill Step） | 高（长 Prefill 期间 Decode 停顿） | 中 |
| **V1 统一调度 + Chunked Prefill** | **是（单步按 Token 预算混批）** | **极低（长 Prefill 被切片平滑分摊）** | **高（Compute 与 Memory 互补）** |

---

## 3.2 vLLM V1 统一调度器的核心哲学

在 vLLM V0 中，调度器把请求分成 `waiting`、`running`、`swapped` 三个队列，并且硬编码区分"当前步是 Prefill 还是 Decode"。随着前缀缓存、Chunked Prefill、投机解码、多模态编码器等特性叠加，V0 调度器的状态机变得极其复杂。

vLLM V1 的 `Scheduler`（`vllm/v1/core/sched/scheduler.py`）用一句极其优美的抽象重构了整个世界——**调度器里根本没有"Prefill 阶段"和"Decode 阶段"的概念！**

每个请求只需要追踪两个数字：
- `num_computed_tokens`：已经算好并存入 KV Cache 的 Token 数。
- `num_tokens_with_spec`：当前需要计算的目标总长度 = `len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`。

**调度器在每一步要做的唯一一件事，就是在 `token_budget` 和显存块允许的范围内，给每个请求分配一批 `num_new_tokens`，帮助它的 `num_computed_tokens` 追上 `num_tokens_with_spec`！**
- 如果 `num_computed_tokens < len(prompt_token_ids)`，追赶过程自然就是 Prefill（若预算不够一次追完，自然就是 Chunked Prefill；若 APC 命中了一部分，`num_computed_tokens` 直接跳过命中长度）。
- 如果 `num_computed_tokens == len(prompt_token_ids) + len(output_token_ids) - 1`，需要追赶的恰好是刚生成的 1 个新 Token，这自然就是 Decode。
- 如果开启了投机解码，目标长度多了 `K` 个 `spec_token_ids`，需要追赶的就是 `1 + K` 个 Token，自然就是投机验证（Verification）。

所有特性被统一进了同一套简洁的数学模型里。

---

## 3.3 显存不足时怎么办：抢占（Preemption）与重算

当并发请求不断生成新 Token，KV Cache 物理块耗尽时，调度器必须腾出显存给高优先级（或更早到达）的正在运行的请求，否则会发生死锁。

在 vLLM V0 中，抢占支持两种方式：Swap（把 KV Cache 换出到 CPU 内存）和 Recomputation（直接丢弃 KV Cache，等显存够了再把已生成文本拼回 Prompt 重新 Prefill）。但在 **vLLM V1** 中，由于 Chunked Prefill 极其高效，且 PCIe 换入换出在现代高算力 GPU 上往往比直接重算更慢、还会引入复杂的异步状态，V1 调度器采用了简洁直接的**重算式抢占（Recomputation Preemption）**：
1. 按调度策略（默认 FCFS 选 `self.running[-1]` 最后进入的请求；PRIORITY 策略选优先级最低且最晚到达的请求）挑出一个受害者 `preempted_req`。
2. 调用 `_preempt_request()`：释放它占用的所有 KV 块和编码器缓存，把它的 `status` 设为 `PREEMPTED`，把 `num_computed_tokens` 归零，然后**插回 `self.waiting` 队列头部**（优先等待恢复）。
3. 当之后显存空出来、它被重新调度时，已生成的 `output_token_ids` 会和原 Prompt 一起作为新的 `prefill_token_ids` 进行重算——而且如果前面部分块仍在 APC 缓存里还没被覆盖，还能直接命中复用！

---

## 3.4 核心源码导读

### 3.4.1 `Scheduler.schedule()`：预算分配与 RUNNING 队列调度

打开 `vllm/v1/core/sched/scheduler.py`，开篇就是作者 Woosuk 写下的核心设计注释，紧接着是 `token_budget` 初始化与优先调度 `self.running` 队列的主循环。

源码位置：`vllm/v1/core/sched/scheduler.py:748-783` 与 `821-872`（节选）

```python
    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        # NOTE(woosuk) on the scheduling algorithm:
        # 调度器中不再区分 "decoding phase" 或 "prefill phase"。
        # 每个请求只需追踪 num_computed_tokens 和 num_tokens_with_spec，
        # 每一步尝试为请求分配 Token，让 num_computed_tokens 追上目标长度。

        scheduled_new_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        # 本步全局 Token 预算（通常等于 max_num_batched_tokens）
        token_budget = self.max_num_scheduled_tokens
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
        # ... 省略暂停状态与 PP 微批上限裁剪 ...

        # 第一阶段：优先调度正在运行的 RUNNING 队列（保证在线请求低延迟）
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break
            # ... 省略异步调度完结检查、PP 交错步检查、DP Prefill 节流检查 ...

            # 核心公式：计算该请求还需要追赶多少个 Token
            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            # 若配置了长 Prefill 阈值，限制单请求单步最大分块，防止饿死其他请求
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            # 受全局 token_budget 和输入缓冲区上限约束
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )
            # 确保不会超过模型最大上下文长度 max_model_len
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )
```

紧接着在 `scheduler.py:931-980`，调度器尝试为该请求调用 `self.kv_cache_manager.allocate_slots()` 分配物理块。如果返回 `None`（显存不够），就会进入 `while True` 循环不断抢占 `self.running` 中最低优先级的请求，直到腾出足够的块，或者连自己都被抢占为止。

### 3.4.2 抢占逻辑 `_preempt_request()`

源码位置：`vllm/v1/core/sched/scheduler.py:1967-2013`（节选）

```python
    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        # 1) 归还该请求持有的所有 KV Cache 块与多模态编码器缓存
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        # 2) 重置已计算进度为 0，下次恢复时重新 Prefill（仍可命中 APC 缓存）
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        # 3) 异步调度兼容：将在途未返回的 Token 标记为 stale，防止后续错乱累加
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0
        request.num_preemptions += 1

        # 4) 插回等待队列头部，保证被抢占的老请求优先恢复
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)
```

### 3.4.3 增量调度输出 `SchedulerOutput` 与 `CachedRequestData`

调度器在每一步结束时构造 `SchedulerOutput` 发给 Worker。为了不把每个运行中请求几千个 Token 的 Prompt 和完整页表重复序列化发给 Worker，V1 严格区分了首次调度的 `NewRequestData` 和已在运行中的 `CachedRequestData`：

源码位置：`vllm/v1/core/sched/output.py:142-152` 与 `246-275`

```python
@dataclass
class CachedRequestData:
    req_ids: list[str]
    # 非流水线并行时为空（Worker 本地已经知道上一步自己采样出的 Token）
    new_token_ids: list[list[int]]
    # 只传输本步新分配、需要追加到页表末尾的物理块 ID（Diff！）
    new_block_ids: list[tuple[list[int], ...] | None]
    num_computed_tokens: list[int]
    num_output_tokens: list[int]

@dataclass
class SchedulerOutput:
    # 首次进入运行的请求：发送完整 Prompt、采样参数和初始块表
    scheduled_new_reqs: list[NewRequestData]
    # 已在 Worker 缓存状态的请求：仅发送增量 Diff，极大压缩 IPC 体积
    scheduled_cached_reqs: CachedRequestData
    # req_id -> 本步分配的 Token 数
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict[str, list[int]]
    scheduled_encoder_inputs: dict[str, list[int]]
    # 上一步刚结束的请求 ID，通知 Worker 清理持久化状态
    finished_req_ids: set[str]
```

### 3.4.4 仅 62 行的 `AsyncScheduler`：占位符的魔法

前文提到 V1 可以让 CPU 在 GPU 还没算完第 N 步时，提前调度第 N+1 步。具体是怎么实现的？答案就在极其精炼的 `AsyncScheduler` 里——它只重写了 `_update_after_schedule()`！

源码位置：`vllm/v1/core/sched/async_scheduler.py:10-56`

```python
class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # 流水线并行下，同一个请求相邻两次 Decode 间隔 pp_size 步以匹配微批节奏
        self.decode_stagger = self.parallel_config.pipeline_parallel_size

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # 用 -1 作为下一步投机 Draft Token 的占位符
        spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule

        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            # 还在 Prefill 分块中的请求本步不会采样新字，无需加占位符
            if request.is_prefill_chunk:
                continue

            # 乐观假设本步将采样出新 Token，提前把占位计数加上
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            request.num_output_placeholder_steps += 1
            # 真正的 Token ID 会在 GPU Worker 侧原位回填，不阻塞 CPU 调度
            request.spec_token_ids = spec_token_placeholders
            request.next_decode_eligible_step = self.current_step + self.decode_stagger
```

当下一轮 `schedule()` 执行到公式 `num_new_tokens = request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens` 时，正是靠这个提前加上的 `num_output_placeholders`，调度器才能在**尚未收到上一步采样结果**的情况下，准确算出下一步需要为该请求分配 1 个新 Token 的计算槽位和 KV 块！等上一步的 GPU 输出真正回来后，`update_from_output()` 再把占位符替换为真实生成的 Token ID（如果请求碰巧输出了 EOS，多跑的一步结果会被安全丢弃）。

---

## 本章小结

- **Chunked Prefill** 用全局 `token_budget` 将长 Prompt 切片，并与 Decode 混跑在同一次前向传播中，在保住高吞吐的同时彻底压平了 ITL 延迟尖刺。
- **V1 统一调度模型**消灭了 Prefill/Decode 阶段分裂，一切调度都归结为"让 `num_computed_tokens` 追上 `num_tokens_with_spec`"。
- **`AsyncScheduler`** 借助 `num_output_placeholders` 占位符，仅用几十行代码就实现了 CPU 调度与 GPU 执行的完全异步流水线。

下一章我们将深入 GPU 侧，看看 `GPUModelRunner` 如何接过 `SchedulerOutput`，并用持久化 GPU 缓冲区、分段 CUDA Graph 和手写 CUDA 内核榨干硬件性能：[第 4 章：GPUModelRunner、CUDA Graph 与高性能内核](./04-gpu-model-runner-cuda-graphs-and-kernels.md)。


---

<a id="part-4"></a>

## 第 4 章：GPUModelRunner、CUDA Graph 与高性能内核

## 4.1 Worker 侧的核心挑战：消除每一步的 CPU 与启动开销

在第 3 章中，调度器算出了这一步要跑哪些请求、每个请求算几个 Token，把轻量级的 `SchedulerOutput` 发给了 GPU Worker。接下来接棒的就是 **`GPUModelRunner`**（注意：在当前最新 vLLM V1 源码中，早期的 `gpu_model_runner.py` 已经模块化重构为 `vllm/v1/worker/gpu/` 目录，主入口位于 `vllm/v1/worker/gpu/model_runner.py`）。

在 GPU 上执行一次前向推理，如果不做极致优化，会遇到三大隐形杀手：

1. **张量重复分配与 CPU->GPU 拷贝开销**：如果每一步都重新用 Python `list` 拼装 `input_ids`、`positions`、`block_table`，再调 `torch.tensor(..., device="cuda")`，不仅触发高频显存分配，还会让 CPU 花大量时间序列化数据。
2. **CUDA Kernel 启动开销（Launch Overhead）**：一个 80 层的 Transformer 模型前向传播包含几百上千个小算子（RMSNorm、RoPE、线性投影、残差相加、SiLU、Attention 等）。如果每个算子都由 Python 逐个发起 CUDA Launch（每次约 5-15 微秒），在中小 Batch 的 Decode 阶段，**CPU 发指令的速度甚至赶不上 GPU 算完的速度**，导致 GPU 出现大量缝隙。
3. **动态形状与 CUDA Graph 的矛盾**：**CUDA Graph** 可以把一整串算子录制（Capture）成一张静态执行图，运行时 CPU 只需发 1 次 `graph.replay()` 就能启动整套算子，彻底消灭启动开销。但 CUDA Graph 有个死规矩——**图内所有张量的显存地址和形状必须完全固定，且不支持复杂的动态控制流**。而 Chunked Prefill 场景下，每一步混在一起的 Prefill 长度、Decode 数量、KV 页表都在剧烈变化，传统整图 CUDA Graph 根本抓不住！

vLLM V1 用一套组合拳漂亮地同时解决了这三个问题：
- **持久化 GPU 缓冲区（`InputBuffers` + `RequestState`）**：启动时一次性在 GPU 上预分配好固定地址的静态大张量，每一步只把增量 Diff 原地写入固定地址，既省去分配开销，又天然满足 CUDA Graph 对固定输入地址的要求。
- **`torch.compile` + 分段 CUDA Graph（Piecewise CUDA Graph）**：把整个 Transformer 计算图在 **Attention 算子边界切开**——Attention 之外的线性层、Norm、激活、MoE 全部做算子融合并录制成 Piecewise CUDA Graph（只依赖总 Token 数 `num_tokens`，不管内部怎么混排 Prefill/Decode！）；而动态变化剧烈的 Attention 算子则按需以 Eager 模式执行，或对纯 Decode 批次启用 Full CUDA Graph。
- **多后端 Attention 与手写 C++/CUDA/Triton 内核**：针对不同硬件和模型结构自动路由到 FlashAttention、FlashInfer、FlashMLA 或 Triton 算子，并用手写向量化 CUDA 内核处理 KV Cache 写入。

---

## 4.2 Attention 后端家族与自定义 CUDA 内核

在 `vllm/v1/attention/backends/` 下，vLLM V1 为不同场景准备了高度专化的注意力后端：

| 后端模块 | 源码路径 | 核心适用场景与优势 |
| :--- | :--- | :--- |
| **FlashAttention** | `vllm/v1/attention/backends/flash_attn.py` | NVIDIA Ampere/Hopper（FA2 / FA3）主力通用后端，同时支持变长 Chunked Prefill 与 Paged KV Cache |
| **FlashInfer** | `vllm/v1/attention/backends/flashinfer.py` | 针对高并发 Decode、FP8 KV Cache 与多种注意力变体做了极致调度优化的模板库 |
| **FlashMLA / MLA 家族** | `vllm/v1/attention/backends/mla/flashmla.py` 等 | 专为 DeepSeek-V2/V3/R1 的多头潜在注意力（MLA）优化，支持权重吸收（Weight Absorption）与稀疏注意力 |
| **Mamba / 线性注意力** | `mamba_attn.py` / `mamba2_attn.py` / `gdn_attn.py` | 服务混合架构大模型中的 SSM / 线性注意力层，维护循环状态而非传统 KV |
| **Triton Unified Attention** | `vllm/v1/attention/backends/triton_attn.py` | 纯 Python Triton 编写的跨平台通用后端，方便快速原型与非标准 Head 维度支持 |

而在 Attention 真正开始计算之前，每一步新算出来的 Key 和 Value 向量必须先按照页表写进非连续的物理块里。这个高频热路径由 `csrc/cache_kernels.cu` 中的手写 CUDA 内核完成——每个 Token 对应一个 `slot_mapping[token_idx]`（物理块号乘以 `block_size` 再加块内偏移），内核直接用 128-bit 向量化指令并发写入，并顺带支持在线 FP8 量化缩放！

---

## 4.3 核心源码导读

### 4.3.1 持久化 GPU 缓冲区 `InputBuffers` 与 `InputBatch`

打开 `vllm/v1/worker/gpu/input_batch.py`，可以看到 `InputBuffers` 在初始化时就按 `max_num_tokens` 和 `max_num_reqs` 在 GPU 上分配好固定内存地址的张量；每次前向传播生成的 `InputBatch` 只是对这些持久化缓冲区的切片视图（Slice View），保证指针地址稳定，让 CUDA Graph 可以安全重放。

源码位置：`vllm/v1/worker/gpu/input_batch.py:23-40`

```python
class InputBuffers:
    def __init__(self, max_num_reqs: int, max_num_tokens: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.device = device

        # 持久化预分配的 GPU 静态缓冲区，避免每步反复 cudaMalloc，
        # 同时为 CUDA Graph 重放提供恒定的显存基地址
        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.is_padding = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
        # 变长序列累积偏移数组（类似 CSR 格式的 row_ptr），长度为 max_num_reqs + 1
        self.query_start_loc = torch.zeros(
            max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # Decode 上下文并行（DCP）场景下的局部序列长度缓冲
        self.dcp_local_seq_lens = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
```

### 4.3.2 `GPUModelRunner.execute_model()`：一步推理的完整编排

下面这段代码展示了 GPU Worker 收到 `SchedulerOutput` 后，如何增量同步本地状态、选择 CUDA Graph 档位、准备输入张量与注意力元数据。

源码位置：`vllm/v1/worker/gpu/model_runner.py:1873-1998`（节选主干）

```python
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        # ... 省略部分可选标志 ...
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        # 1) 如有外部 KV Connector（如 PD 分离），先排空可能正在读取旧页的传输
        self.kv_connector.handle_preemptions(scheduler_output)
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
            # 2) 按 SchedulerOutput 里的增量 Diff 更新 Worker 本地持久化状态
            has_forward = scheduler_output.total_num_scheduled_tokens > 0
            self.update_pp_decode_requests(has_forward)
            self.finish_requests(scheduler_output)   # 移除已结束请求
            self.free_states(scheduler_output)       # 释放关联状态槽位
            self.add_requests(scheduler_output)      # 插入首次调度的新请求
            self.update_requests(scheduler_output)   # 追加新分配的 KV 块与计数
            # 一次性把暂存的块表修改批量刷写到 GPU 张量
            self.block_tables.apply_staged_writes()
            if scheduler_output.total_num_scheduled_tokens == 0:
                return self.kv_connector.add_kv_checksums(
                    self._merge_ec_connector_no_forward(
                        scheduler_output, self.kv_connector.no_forward(scheduler_output)
                    )
                )

        # 3) 根据本步总 Token 数、请求数与是否纯 Decode，分派最合适的 CUDA Graph 档位
        #    并在数据并行（DP）各卡之间同步 Padding 后的 Batch 描述符
        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )

        # 4) 将本步输入拷贝到 InputBuffers，并生成各层 Attention 所需的块表与 slot_mapping
        if not dummy_run:
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # 若为 Mamba 混合模型，在前缀缓存命中跨越块边界时先迁移循环状态
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )
```

### 4.3.3 `CUDAGraphWrapper`：分段捕获与零开销重放

`vllm/compilation/cuda_graph.py` 中的 `CUDAGraphWrapper` 是 vLLM 编译层执行 CUDA Graph 的核心包装器。它同时支持 `FULL`（整图）和 `PIECEWISE`（分段图）两种模式，以 `BatchDescriptor`（如填充后的 `num_tokens`）作为键缓存每档录好的图。

源码位置：`vllm/compilation/cuda_graph.py:234-289`

```python
    def __call__(self, *args: Any, **kwargs: Any) -> Any | None:
        if not is_forward_context_available():
            return self.runnable(*args, **kwargs)

        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

        # 若当前步骤要求 Eager 执行，或模式与当前 Wrapper（FULL / PIECEWISE）不匹配，直接透传执行
        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode
        ):
            return self.runnable(*args, **kwargs)

        assert batch_descriptor is not None
        if batch_descriptor not in self.concrete_cudagraph_entries:
            self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
                batch_descriptor=batch_descriptor
            )

        entry = self.concrete_cudagraph_entries[batch_descriptor]

        if entry.cudagraph is None:
            # 首次遇到该 BatchDescriptor：记录输入张量的显存地址并录制 CUDA Graph
            input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            entry.input_addresses = input_addresses
            cudagraph = torch.cuda.CUDAGraph()

            with ExitStack() as stack:
                if self.cudagraph_options.gc_disable:
                    # Piecewise 模式下每层都会录一个子图，录制期间临时关闭 GC 以大幅提速
                    ...
```

而在已录好图的热路径上，后续调用只需检查 `entry.cudagraph is not None`，直接调用 `entry.cudagraph.replay()` 并返回弱引用绑定的输出张量，CPU 侧几乎零开销！

### 4.3.4 手写 CUDA 内核：`reshape_and_cache_flash_kernel`

最后看一眼真正把新 Token 的 K、V 写入 Paged KV Cache 物理块的 CUDA 内核。这段代码把 PagedAttention 底层显存寻址讲得明明白白：

源码位置：`csrc/cache_kernels.cu:336-385`

```cpp
__global__ void reshape_and_cache_flash_kernel(
    const scalar_t* __restrict__ key,    // [num_tokens, num_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_heads, head_size]
    cache_t* __restrict__ key_cache,     // [num_blocks, block_size, num_heads, head_size] (NHD)
    cache_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]：每个 Token 的目标物理槽位
    const int64_t block_stride, const int64_t page_stride,
    const int64_t head_stride, const int64_t key_stride,
    const int64_t value_stride, const int num_heads, const int head_size,
    const int block_size, const float* k_scale, const float* v_scale,
    const int kv_scale_stride) {
  // 每个 CUDA Thread Block 负责处理 1 个 Token
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  // 如果是 CUDA Graph 补齐的 Padding Token，slot_idx 为 -1，直接跳过不写显存！
  if (slot_idx < 0) {
    return;
  }
  // 将一维逻辑槽位号拆解为：(物理块号, 块内 Token 偏移)
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int n_elems = num_heads * head_size;

  const scalar_t* __restrict__ key_src = key + token_idx * key_stride;
  const scalar_t* __restrict__ value_src = value + token_idx * value_stride;

  // 计算目标物理块中的准确显存地址
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * block_stride + block_offset * page_stride;
  cache_t* __restrict__ value_dst =
      value_cache + block_idx * block_stride + block_offset * page_stride;

  const bool is_contiguous_heads = (head_stride == head_size);
  // FP16/BF16 时每次拷贝 8 个元素（128-bit 向量化访存），最大化 HBM 带宽利用率
  constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;

  if (is_contiguous_heads && kv_scale_stride == 0) {
    float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
    float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;
    CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

    vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, n_elems, threadIdx.x,
                                       blockDim.x, k_op);
    vectorize_with_alignment<VEC_SIZE>(value_src, value_dst, n_elems,
                                       threadIdx.x, blockDim.x, v_op);
  }
```

注意第 350 行那个精妙的 `if (slot_idx < 0) return;`：当 CUDA Graph 需要把 13 个真实 Token 补齐（Pad）到 16 个 Token 才能命中已录制的图时，多出来的 3 个 Padding Token 只要把 `slot_mapping` 设为 `-1`，内核就会自动空转跳过，绝不会污染任何真实物理块的 KV 数据！

---

## 本章小结

- **`GPUModelRunner`** 借助持久化静态缓冲区 `InputBuffers` 和增量更新的 `RequestState`，彻底消除了每步重建输入张量的 CPU 与显存分配开销。
- **`torch.compile` + Piecewise CUDA Graph** 在 Attention 边界切分计算图，让 Chunked Prefill 动态混批也能享受无 Kernel Launch 开销的图加速。
- **多后端 Attention + 向量化 CUDA 内核**（如 `reshape_and_cache_flash_kernel`）通过 `slot_mapping`、128-bit 向量访存和在线 FP8 量化，把 GPU 显存带宽吃干榨净。

下一章我们将视野从单机单实例扩展到超大规模集群与前沿加速技术：[第 5 章：分布式并行、投机解码与 PD 分离](./05-distributed-parallelism-speculative-and-disagg.md)。


---

<a id="part-5"></a>

## 第 5 章：分布式并行、投机解码与 PD 分离

当模型参数量迈向 70B、405B 甚至 DeepSeek-V3/R1 这样的 671B 超大 MoE 模型，单张 GPU 无论显存还是算力都远远不够；同时，为了突破自回归解码"一步只能吐一个字"的物理瓶颈，以及消除 Prefill 与 Decode 互相干扰的问题，vLLM V1 在分布式并行、投机解码和 PD 分离三大方向上构建了完整的工业级基础设施。

---

## 5.1 多维分布式并行：TP、PP、DP、EP 与 CP

在 `vllm/distributed/parallel_state.py` 中，vLLM 用 `GroupCoordinator` 抽象统一管理了多套正交的通信进程组，让你能像搭积木一样组合不同维度的并行策略：

| 并行维度 | 全称与核心切分方式 | 主要通信原语 | 适用场景与核心权衡 |
| :--- | :--- | :--- | :--- |
| **TP** | 张量并行（Tensor Parallelism）：把单层矩阵按行/列切分到多卡协同计算 | 每层 2 次 AllReduce（依赖 NVLink） | 单机多卡降低单请求延迟（TPOT），最常用，通常限于机内 2/4/8 卡 |
| **PP** | 流水线并行（Pipeline Parallelism）：按层数切分，不同卡负责不同层 | 点对点 Send/Recv（微批流水） | 跨机部署超大模型，通信量远小于 TP，但会增加流水线气泡 |
| **DP** | 数据并行（Data Parallelism）：起多个独立引擎副本分摊流量 | Attention 层独立，MoE 层可协同 | 高吞吐部署，尤其适合 DeepSeek 等 MoE 模型做 Attention DP + Expert EP |
| **EP** | 专家并行（Expert Parallelism）：把 MoE 的几十上百个专家分散到不同卡 | All-to-All（Token 路由分发与回收） | 超大 MoE 模型必备，极大减少单卡显存占用并提升专家计算效率 |
| **DCP / PCP** | 解码/预填充上下文并行（Context Parallelism）：按超长序列长度切分 KV | Ring / AllGather 跨卡合并注意力 | 超长上下文（128K - 1M Token）场景，分摊单请求的超长 KV 显存 |

在 DeepSeek-V3/R1 这样的大规模 MoE 推理部署中，行业最佳实践是 **Attention 做 DP + MoE 做 EP（即 DP Attention + EP）**：因为 MLA 的 KV Cache 已经非常小，如果强行做 TP=8 会把 KV 复制 8 份浪费显存；改用 Attention DP 后，每张卡独立服务不同请求的 Attention，到了 MoE 层再通过 `ep_group` 做 All-to-All 把 Token 路由给对应的专家卡计算。

---

## 5.2 投机解码（Speculative Decoding）：打破"一步一字"的魔咒

前面说过，Decode 阶段是典型的 Memory-Bandwidth Bound：GPU 把 140 GB 模型权重从 HBM 搬到算力核心，算 1 个 Token 要花 20 毫秒，**算 5 个 Token 其实也只花约 20.5 毫秒**（算力本来就闲着）！

**投机解码**的直觉就像 CPU 的**分支预测（Branch Prediction）**：
1. **起草（Draft）**：用一个极轻量的起草器（耗时不到 1-2 毫秒），一口气先猜出接下来的 `K` 个 Token（比如 `K = 4`）。
2. **并行验证（Verify）**：把当前 Token 连同猜出来的 `K` 个 Draft Token 一共 `K + 1` 个 Token，**打包在同一次目标大模型前向传播里并行算完**，得到大模型对每个位置的真实概率分布。
3. **拒绝采样（Rejection Sampling）**：逐位比对大模型的分布与起草器的分布。猜对的全部一次性接收，遇到第一个猜错的位置时，从残差分布里修正采样出 1 个保证数学无损的新 Token，丢弃后面的草稿。如果全猜对了，还能白赚最后多出的 1 个 Bonus Token（单步最多产出 `K + 1` 个字）！

**核心保证**：通过严格的拒绝采样算法，投机解码生成的输出分布与原始大模型**在数学上完全等价（无损加速）**。

在 `vllm/v1/worker/gpu/spec_decode/` 下，vLLM V1 已经内置了丰富的起草器家族：
- **EAGLE / EAGLE-3**（`eagle/speculator.py`）：复用目标大模型的隐藏状态（Hidden States），只用极轻量的单层 Draft Head 预测后续 Token，接受率极高。
- **MTP（Multi-Token Prediction）**（`mtp/speculator.py`、`multi_module_mtp/`）：原生支持 DeepSeek-V3 等模型自带的多 Token 预测头，无需额外训练外部 Draft 模型。
- **N-gram / Suffix 匹配**（`ngram/speculator.py`、`suffix/`）：零额外参数！直接从当前 Prompt 和已生成文本里检索重复出现的 N-gram 片段作为草稿，在代码补全、文档编辑、RAG 摘录等高重复场景下几乎零成本提速 2x 以上。
- **独立小模型（Standalone AR）**（`standalone_ar/`）：用同族小模型（如 Llama-8B 起草、Llama-70B 验证）。

---

## 5.3 Prefill-Decode 分离（Disaggregated Prefill / Decode，PD 分离）

虽然 Chunked Prefill 已经大幅缓解了 Prefill 和 Decode 混跑的干扰，但在超大规模在线服务中，两者对硬件配置和并行策略的最优诉求依然是冲突的：
- **Prefill 节点（P 节点）**追求算力最大化（Compute-Bound），适合较低的并行度或专门的高算力卡，优化目标是压低 **TTFT**。
- **Decode 节点（D 节点）**追求大 Batch 和高显存容量/带宽（Memory-Bound），适合更大的 DP+EP 集群，优化目标是压低 **TPOT/ITL** 且绝不受突如其来的 32K 长 Prompt 扰动。

**PD 分离**把集群分成专门的 P 节点池和 D 节点池：
1. 新请求先路由到 P 节点，完成整个 Prompt 的 Prefill 计算，产出首字和完整的 KV Cache。
2. 通过高速网络（InfiniBand RDMA / RoCE / NVLink / UCX），利用 **`KVConnector`** 把这份 KV Cache 直接从 P 节点的显存零拷贝传输到 D 节点的显存。
3. D 节点拿到 KV Cache 后，直接从第 2 个字开始流畅 Decode，全程与 P 节点彻底解耦，各自独立扩缩容！

在 `vllm/distributed/kv_transfer/kv_connector/v1/` 中，vLLM V1 定义了标准的双侧插件接口 **`KVConnectorBase_V1`**（一侧挂在 Scheduler 决定哪些块需要远程收发，一侧挂在 Worker 负责异步搬运），目前已经支持 **NIXL（NVIDIA Inference Xfer Library，支持 Pull/Push 双模式与 RDMA/UCX）**、**Mooncake**、**LMCache** 以及 **CPU Offloading** 等多种后端。

---

## 5.4 核心源码导读

### 5.4.1 多维并行通信组 `parallel_state.py`

在 `vllm/distributed/parallel_state.py` 中，所有并行维度的通信组都通过 `GroupCoordinator` 暴露出统一获取函数，模型层代码只需按需调用即可，无需直接操作底层 PyTorch Distributed / NCCL 细节。

源码位置：`vllm/distributed/parallel_state.py:1609-1735`（节选接口总览）

```python
def get_tp_group() -> GroupCoordinator: ...     # 张量并行组（单层权重切分）
def get_etp_group() -> GroupCoordinator: ...    # MoE 专用专家张量并行组
def get_dcp_group() -> GroupCoordinator: ...    # Decode 上下文并行组
def get_pp_group() -> GroupCoordinator: ...     # 流水线并行组（按层切分）
def get_dp_group() -> GroupCoordinator: ...     # 数据并行组（多实例负载均衡与 DP Attention）
def get_ep_group() -> GroupCoordinator: ...     # 专家并行组（MoE All-to-All 路由）
def get_eplb_group() -> GroupCoordinator: ...   # 专家负载均衡（EPLB）动态重排组
def get_pcp_group() -> GroupCoordinator: ...    # Prefill 上下文并行组
```

### 5.4.2 投机解码：全 GPU Triton N-gram 扫描与拒绝采样

过去很多推理引擎把 N-gram 匹配写在 CPU Python 循环里，一旦上下文拉长到几万 Token，CPU 扫描反而成了瓶颈。看看 vLLM V1 是怎么做的：它直接用 **Triton GPU 内核**在显存里并行扫描整个序列，把 `(匹配长度 n, 最右匹配位置 pos)` 打包成一个 64 位整数做一次 `tl.max` 归约，微秒级完成 N-gram 起草！

源码位置：`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py:67-87`

```python
    best_score = tl.zeros([BLOCK_L], dtype=tl.int64)

    # 在 GPU 上并行尝试从 MIN_N 到 MAX_N 的所有后缀匹配长度
    for n_iter in tl.static_range(MIN_N, MAX_N + 1):
        max_pos_n = seq_len - n_iter - 1
        match = (pos >= 0) & (pos <= max_pos_n)
        for j in tl.static_range(0, n_iter):
            tok = tl.load(
                token_ids_ptr + row_off + (pos + j),
                mask=match,
                other=0,
            ).to(tl.int32)
            suf_idx = (MAX_N - n_iter) + j
            suf_val = tl.sum(tl.where(suf_iota == suf_idx, suffix, 0))
            match = match & (tok == suf_val)

        # 将 (匹配长度 n_iter, 匹配位置 pos) 编码为单整数，一次 max 即可选出"最长且最靠右"的匹配
        cand = n_iter * Lp1 + pos + 1
        best_score = tl.where(match, cand, best_score)

    block_best = tl.max(best_score, axis=0)
    tl.store(scratch_ptr + scratch_off, block_best)
```

而在验证端（`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:42-64`），为了避免超大词表（如 150K+ 词表）下同时验证几百个 Draft Token 把 FP32 Logits 显存撑爆，vLLM 还会按 `MAX_CHUNK_BYTES = 1GB` 自动把请求分组切块验证（`_iter_request_chunks`），既保证显存安全，又不拆散单个请求的采样一致性。

### 5.4.3 PD 分离核心抽象：`KVConnectorBase_V1` 与 `NixlBaseConnector`

看看 `KVConnectorBase_V1` 为 Worker 侧设计的分层异步流水线接口：它允许**按层（Layer-by-Layer）异步加载与保存 KV Cache**——当第 1 层正在 GPU 上做前向计算时，RDMA 网卡已经在后台把第 2 层的 KV Cache 搬进显存，把网络传输延迟藏在计算流水线里！

源码位置：`vllm/distributed/kv_transfer/kv_connector/v1/base.py:428-493`（节选抽象方法）

```python
    @abstractmethod
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """发起将远端 KV Cache 异步加载到 vLLM 分页显存缓冲区的操作。"""
        pass

    @abstractmethod
    def wait_for_layer_load(self, layer_name: str) -> None:
        """在具体某个 Attention 层执行前阻塞，确保该层异步加载的 KV 已就位（支持逐层流水线）。"""
        pass

    @abstractmethod
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        """在 Attention 层算完后立刻异步写出该层 KV，与后续层的 GPU 计算重叠。"""
        pass

    @abstractmethod
    def wait_for_save(self):
        """在每步结束后提交保存请求并做必要同步；异步保存时需保住源物理块直到传输完成。"""
        pass
```

而在 NIXL 连接器实现（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:79-98`）中，vLLM 同时提供了 `NixlPullConnector`（D 节点主动 RDMA READ 拉取）和 `NixlPushConnector`（P 节点主动 RDMA WRITE 推送）两种模式，并通过 `KVCacheAccess.REGISTERS | KVCacheAccess.EXPORTS_FABRIC` 把 GPU 显存直接注册到 UCX / RDMA 内存域，实现节点间零拷贝 GPUDirect RDMA 传输，甚至通过 `SupportsHMA` 原生兼容 Mamba + Full Attention 混合模型的跨节点 KV/状态迁移。

---

## 本章小结

- **多维并行**：通过 `GroupCoordinator` 正交解耦 TP、PP、DP、EP、DCP/PCP，尤其通过 DP Attention + EP 完美适配 DeepSeek 等超大 MoE 模型。
- **投机解码**：利用 Decode 阶段算力富余，通过 EAGLE / MTP / 全 GPU Triton N-gram 起草 + 数学无损的拒绝采样，大幅降低单请求 TPOT。
- **PD 分离**：通过 `KVConnectorBase_V1` 与 NIXL RDMA 连接器，实现 Prefill 与 Decode 池化独立扩缩容与逐层异步 KV 搬运。

下一章我们将站在架构师视角，把 **vLLM V1 与 SGLang** 放在显微镜下做一次硬核对比，并提炼出值得所有系统工程师收藏的 LLM 推理系统设计经验：[第 6 章：vLLM V1 vs. SGLang 深度对比与系统设计启示](./06-vllm-vs-sglang-tradeoffs-and-lessons.md)。


---

<a id="part-6"></a>

## 第 6 章：vLLM V1 vs. SGLang 深度对比与系统设计启示

在当今开源 LLM 推理引擎领域，**vLLM（V1）** 和 **SGLang** 无疑是最耀眼的双子星。两者在架构演进中互相借鉴（例如两者都采用了多进程解耦、零开销异步调度、Chunked Prefill、DP+EP 和 PD 分离），但在底层核心数据结构和设计哲学上，依然存在着非常鲜明的工程权衡。

本章结合前五章读过的 vLLM V1 真实源码，从五个核心维度把 vLLM V1 与 SGLang 做一次深度拆解。

---

## 6.1 核心维度深度对比

| 对比维度 | vLLM V1 | SGLang | 工程权衡点评 |
| :--- | :--- | :--- | :--- |
| **前缀缓存数据结构** | **块级链式哈希表（APC）**：固定 `block_size`（如 16），`BlockHashToBlockMap` + `FreeKVCacheBlockQueue` 双向链表 LRU | **RadixAttention（基数树 Radix Tree）**：树边存任意长度 Token 切片，叶子节点 LRU 驱逐，天然支持树状分支与逐 Token 细粒度匹配 | 块哈希 O(1) 极简、易与分页显存/混合模型/分布式事件对接；Radix 树粒度更细、在多轮 Agent/树搜索下前缀匹配更直观且天然配合缓存感知调度 |
| **调度器架构** | **统一 Token 追赶模型**（`Scheduler` + `AsyncScheduler`）：无 Prefill/Decode 阶段分裂，按 `token_budget` 混批 + 占位符异步调度 | **重叠调度器（Zero-Overhead Batch Scheduler）**：同样实现了 CPU 调度与 GPU 执行 1 步重叠，并内置最长前缀匹配（LPM）重排 | 两者调度开销均已压至极低；SGLang 的 LPM（Longest Prefix Match）默认深度绑定 Radix Tree，vLLM V1 也有 `_reorder_waiting_by_cached_prefix()` 且扩展到混合模型/多模态更全面 |
| **结构化输出（Guided Decoding）** | `StructuredOutputManager`（`vllm/v1/structured_output/`）：线程池异步编译语法 + XGrammar / Guidance / Outlines 位掩码，并与模型前向重叠计算 | 压缩有限状态机（Compressed FSM）+ **Jump-Forward Decoding**（把确定的 JSON 固定骨架如 `{"name": "` 一次性跳过，直接 Prefill 多 Token）+ XGrammar | SGLang 的 Jump-Forward 在强模板 JSON 场景下能省去大量单步 Decode；vLLM V1 的异步掩码 + 与 Reasoning Parser（思考过程）联动在复杂推理模型上更稳健 |
| **CUDA Graph 与图编译** | **`torch.compile` + Piecewise CUDA Graph**（`vllm/compilation/`）：自动融合算子并分段录制，**Chunked Prefill 混批也能走 CUDA Graph** | 高度精简的手工静态 Decode CUDA Graph + FlashInfer 深度调优（冷启动极快，Decode 延迟极具竞争力） | vLLM 借助 `torch.compile` 泛化能力强、Chunked Prefill 也能加速，但首次编译/冷启动略重；SGLang 轻量直接、Decode 峰值延迟调优极为激进 |
| **模型广度与硬件生态** | **行业事实标准**：第一时间覆盖几乎所有主流及冷门架构（Dense / MoE / Mamba 混合 / 多模态 VLM / Embedding / Audio），支持 NVIDIA / AMD ROCm / TPU / XPU / CPU | 聚焦主流旗舰模型（DeepSeek / Llama / Qwen / Wan 等），在 DeepSeek-V3/R1 等热门模型上迭代极快，核心聚焦 NVIDIA / AMD GPU | 业务模型繁杂、含 Mamba/多模态/多硬件时 vLLM 优势明显；聚焦少数头部模型追求极致单点压榨时 SGLang 极具吸引力 |

---

## 6.2 深入解剖两个典型设计分歧

### 6.2.1 块哈希（Block Hashing）vs. RadixAttention 前缀树

这两种前缀缓存方案体现了截然不同的数据结构美学：

1. **vLLM 的块哈希（`BlockPool` + `BlockHashToBlockMap`）**：
   - 把 Token 序列按 `block_size`（如 16）切块，用链式哈希直接映射到物理块 ID。
   - **优点**：查找是纯粹的哈希表 O(1) 访问，不需要维护树分裂（Split）与合并（Merge），非常容易把缓存变更抽象成扁平的 `BlockStored` / `BlockRemoved` 事件广播给外部路由网关（KV-Aware Router）或跨节点缓存池（LMCache）。更重要的是，当遇到 Mamba + Full Attention 这种不同层块大小不同的混合模型时，只需在 `HybridKVCacheCoordinator` 里要求块大小是 `hash_block_size` 的整数倍即可统一协调。
   - **代价**：存在块边界对齐限制——如果两个请求共享了 31 个 Token 而 `block_size = 16`，只有前 16 个 Token 能完整命中，后 15 个 Token 必须重算（除非开启部分块哈希命中）。

2. **SGLang 的 RadixAttention（基数树）**：
   - 树上的每条边保存一段可变长度的 Token 序列和对应的 KV 索引，每当两个请求在任意位置分叉时，动态分裂树边。
   - **优点**：理论上可以精确到单个 Token（或 Page Size = 1）的粒度复用前缀，且结合 LPM（最长前缀优先）调度策略，能把具有相同前缀的等待请求聚在一起连续执行，极大减少反复换入换出，在 Tree-of-Thought、多分支 Agent 采样等工作负载下命中率极高。
   - **代价**：树结构的动态分裂、引用计数维护与跨不同架构层组（如 Mamba 状态）的统一抽象比扁平块哈希复杂得多。

### 6.2.2 结构化输出（Structured Output）的实现细节

在生产环境中，让大模型严格输出符合 JSON Schema 或正则表达式的格式（例如 Function Calling / Tool Use）是刚需。如果在每一步采样时都在主线程里同步编译语法或逐个 Token 查状态机，CPU 开销会把吞吐直接打腰斩。

看看 vLLM V1 的 `StructuredOutputManager`（`vllm/v1/structured_output/__init__.py`）是怎么把这套开销藏起来的：
1. **后台线程池异步编译语法**：新请求到达后进入 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 状态，由 `ThreadPoolExecutor` 后台编译 XGrammar/Guidance 语法树，不阻塞调度主循环。
2. **前向与掩码计算重叠**：回想第 1 章看到的 `EngineCore.step()`（`vllm/v1/engine/core.py:726-731`），`execute_model(non_block=True)` 发出去之后，GPU 在算 80 层 Transformer 的同时，CPU 同步调用 `self.scheduler.get_grammar_bitmask(scheduler_output)` 并行填充每个请求的合法 Token 位掩码（Bitmask），算完直接交给 `sample_tokens(grammar_output)` 在 GPU 上把非法 Token 的 Logit 置为负无穷。
3. **原生适配思考模型（Reasoning Parser）**：对于 DeepSeek-R1 等先输出 `<think>...</think>` 再输出 JSON 的模型，vLLM V1 直接在 `StructuredOutputManager` 中集成了 `ReasoningParser`，确保在思考阶段放开自由推理，退出思考标签后才精确施加 JSON 语法约束！

源码位置：`vllm/v1/structured_output/__init__.py:74-114`（节选）

```python
        self._grammar_bitmask: torch.Tensor | None = None
        self._full_mask = torch.tensor(-1, dtype=torch.int32)

        # 大 Batch（>128）时启用专用线程池并行填充 Bitmask，避免单线程成为瓶颈
        max_batch_size = self.vllm_config.scheduler_config.max_num_seqs
        self.fill_bitmask_parallel_threshold = 128
        if self.fill_bitmask_parallel_threshold < max_batch_size:
            self.fill_bitmask_parallel_batch_size = 16
            max_workers = max(1, min(multiprocessing.cpu_count() // 2, 8))
            self.executor_for_fillmask = ThreadPoolExecutor(max_workers=max_workers)

        if not self.vllm_config.model_config.skip_tokenizer_init:
            # 语法编译是 CPU 密集型任务，限制线程数为 CPU 核数一半，避免与推理进程争抢
            max_workers = max(1, (multiprocessing.cpu_count() + 1) // 2)
            self.executor = ThreadPoolExecutor(max_workers=max_workers)
            # ... 加载 ReasoningParser，实现思考阶段与结构化输出阶段的无缝切换 ...
```

---

## 6.3 给系统工程师的 6 条 LLM 推理架构启示

通读 vLLM V1 源码后，即便你不打算从零写一个大模型推理引擎，下面这 6 条反复出现的系统工程铁律也同样适用于数据库、分布式缓存、高性能网关与实时计算引擎：

1. **隔离控制面与数据面，保护热路径免受语言运行时拖累**
   Python 的 GIL 和循环 GC 在毫秒级延迟下都是致命伤。vLLM V1 把文本编解码和 HTTP 隔离到 `AsyncLLM` 进程，甚至在 `BlockHashToBlockMap` 中主动调用 `gc_untrack({})`、用 `int` 代替对象引用，才保住了微秒级的调度确定性。
2. **用持久化状态 + 增量 Diff 取代全量同步**
   不要在高频 IPC 循环里重复传输不变的大对象。Worker 侧维护持久化 `RequestState` 和 `InputBuffers`，调度器每步只传 `CachedRequestData` 增量块 ID，这是高吞吐分布式系统的通用法宝。
3. **一切皆可重叠（Overlap Everything）**
   CPU 调度与 GPU 执行重叠（`AsyncScheduler` + `step_with_batch_queue`）、Grammar Bitmask 计算与模型前向重叠、RDMA KV 传输与逐层计算重叠（`wait_for_layer_load` / `save_kv_layer`）。只要关键路径上有两种独立硬件资源（CPU / GPU / 网卡），就绝不让它们串行干等。
4. **寻找更本质的统一抽象，消灭状态机爆炸**
   vLLM V1 删掉 Prefill/Decode 阶段区分、统一成"让 `num_computed_tokens` 追上 `num_tokens_with_spec`"，一行概念重构同时收编了 Chunked Prefill、APC、投机解码与抢占重算。好抽象不是增加分支，而是减少概念。
5. **用经典计算机系统思想解决新领域问题**
   PagedAttention 是虚拟内存分页，Chunked Prefill 是时间片轮转，投机解码是 CPU 分支预测，PD 分离是存算/读写分离。底层硬件物理规律变了，但操作系统与体系结构的核心思想历久弥新。
6. **把动态性隔离在局部，把静态性留给编译器和硬件**
   Piecewise CUDA Graph 的智慧在于不强求把动态的 Attention 硬塞进静态图，而是精准切出边界——静态算子享受整段图编译和零 Launch 开销，动态算子保持灵活。这和 JIT 编译器里"热路径特化 + 慢路径回退"如出一辙。

---

## 本章小结

vLLM V1 和 SGLang 代表了当代 LLM 推理引擎工程化的最高水准：vLLM V1 以极佳的统一抽象、Piecewise CUDA Graph 和无与伦比的模型/硬件广度稳居通用基础设施首选；SGLang 则以 RadixAttention、Jump-Forward 和极简低延迟运行时在 Agent 与热门模型压榨上独树一帜。理解两者的设计取舍，能让你在架构选型和性能调优时做到心中有数。

如需随时查阅本系列涉及的所有缩略词、指标公式与 PyTorch/CUDA 习惯用法，请移步 [术语表与速查手册](./glossary.md)。


---

<a id="part-7"></a>

## 术语表与速查手册（Glossary）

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

