# 第 3 章：连续批处理、统一调度器与 Chunked Prefill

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
