# 第 1 章：LLM 推理瓶颈与 vLLM V1 多进程引擎架构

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
