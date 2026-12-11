> **零门槛先修**：如果直接读源码较吃力，建议先读 [原理与架构设计博客系列（通俗入门版）](../blog-zh-CN/README.md) · [原理博客单页版](../blog-zh-CN/vllm-blog-full.md) · [原理博客 EPUB](../blog-zh-CN/vllm-blog-zh-CN.epub)

> **在线阅读**：[单页完整版 Markdown（浏览器直接预览）](vllm-study-guide-full.md) · [Kindle EPUB 下载（2:1 等宽字体）](vllm-study-guide-zh-CN.epub)

# vLLM 深度解析指南：从 V1 引擎架构到 GPU 内核与分布式推理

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
