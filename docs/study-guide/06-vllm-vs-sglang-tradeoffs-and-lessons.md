# 第 6 章：vLLM V1 vs. SGLang 深度对比与系统设计启示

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
