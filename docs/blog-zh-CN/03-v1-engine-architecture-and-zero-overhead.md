# 03 vLLM V1 架构重写：多进程隔离、持久化 Batch、零开销异步循环与分段 CUDA Graph

前两章讲的都是 GPU 显存与算力调度的故事：PagedAttention 拆掉了显存墙，Chunked Prefill 消除了长 Prompt 卡顿。你可能会觉得：既然 GPU 已经榨干了，vLLM 团队为什么还要大动干戈，把整个核心引擎从 V0 推倒重写成 **V1 架构**呢？

答案让很多工程师大跌眼镜：**随着 H100、H200、B200 这类新一代 GPU 算力与带宽暴涨，真正卡死大模型的往往不再是 GPU，而是站在门口指挥 GPU 干活的 Python CPU 控制面！**

本章将彻底拆开 vLLM V1 的引擎外壳，带你从第一性原理看清“CPU 气泡”是怎么产生的，以及 V1 如何用**三层多进程 ZMQ 隔离 + 持久化 Batch 增量 Diff + 零开销异步调度循环 + Piecewise 分段 CUDA Graph** 这四记重拳，把 CPU 调度开销压到接近于零。

---

## 一、前置背景知识：当 GPU 跑得比 Python CPU 还快

### 1. 超级流水线与“慢吞吞的工头”

你可以把 GPU 想象成一座每分钟能造一万辆汽车的**超级自动化工厂**，而 CPU 是站在工厂门口发指令的**工头**。

每走一步推理（吐出一个新字），CPU 工头在幕后要干一大堆琐碎杂活：
1. 接收 FastAPI HTTP 网络请求、解析 JSON；
2. 用分词器（Tokenizer）把文本切成 Token ID 列表；
3. 跑一遍调度器（`Scheduler`），算清楚这步哪些请求上车、分配哪些物理 KV 块；
4. 把几十上百个请求的 `input_ids`、`positions`、`block_table`、`slot_mapping` 和采样参数拼装成 PyTorch 张量，拷贝到 GPU 显存；
5. 通过 Python 逐个调用 PyTorch 算子，向 GPU 发射几百上千个 CUDA Kernel 指令；
6. 等 GPU 算完采样出新 Token ID，拷贝回主机内存，再用反分词器（Detokenizer）增量拼回 UTF-8 字符串，检查 `stop_strings`，通过 SSE 推流给用户。

在几年前的 A100 上跑大模型，GPU 算一步要 30~50 毫秒，CPU 磨蹭 3 毫秒无伤大雅。但在 **H100/B200** 上跑一个 8B 小模型或大 TP 并行的 70B 模型，GPU 算完一整步前向传播可能只需要 **3 到 6 毫秒**！此时，三大隐形杀手瞬间浮出水面：

1. **Python GIL 与循环 GC 停顿**：vLLM 控制面用 Python 编写以拥抱 PyTorch 生态，但 Python 的全局解释器锁（GIL）导致多线程无法并行；一旦 HTTP 推流、字符串反分词和调度挤在同一个进程里，单核 CPU 瞬间打满 100%，再加上 Python 周期性垃圾回收（GC）扫描几十万个对象导致的几十毫秒毛刺，GPU 只能干瞪眼。
2. **每步全量重建张量（Per-Step Rebuild）**：即便 Batch 里 64 个请求有 62 个都是老面孔，老架构依然每一步重新用 Python 循环拼接整批元数据和页表，再反复触发 `torch.tensor(..., device="cuda")` 和高频显存拷贝。
3. **CUDA Kernel 启动开销（Launch Overhead）**：一个 80 层的 Transformer 前向传播，包含 RMSNorm、QKV 投影、RoPE、KV 写入、Attention、O 投影、残差相加、SwiGLU/MoE 等 **800 到 1500 个独立小算子**。CPU 每发射一个 CUDA Kernel 约耗时 **5~15 微秒**；1000 个算子光靠 Python 逐个发射就要花 **5~15 毫秒**——比 GPU 真正干活的时间还要长！

反映在 GPU 性能剖析（Nsight Systems，NVIDIA 官方的 CPU/GPU 时间线剖析工具）时间线上，就是一片触目惊心的**GPU 气泡（Idle Bubbles）**：

```text
  [vLLM V0 同步模式下的典型时间线] ── GPU 大量时间在干等 CPU！
  CPU: [HTTP/分词][调度+重建张量][发射 800 个 Kernel...][等GPU][反分词]
  GPU:            (空转气泡!)    [算子1] [算子2] [算子3]..(气泡)..[采样]
                                       ▲ Kernel 启动间隙全是空转！
```

---

## 二、vLLM V1 的三层多进程彻底隔离架构

为了把所有脏活累活彻底赶出 GPU 关键路径，vLLM V1 采用了类似现代浏览器（UI 进程 / 渲染进程 / GPU 进程）或数据库内核的**三层多进程隔离架构**，进程之间抛弃了缓慢的 Python `multiprocessing.Queue` + `pickle`，改用超低延迟的 **ZeroMQ（ZMQ IPC 进程间通信 / TCP）+ `msgspec` 二进制编解码**。

```text
                        [ 客户端 HTTP / OpenAI API 请求 ]
                                       │
                                       ▼
┌────────────────────────────────────────────────────────────────────┐
│  第 1 层：前端进程 (Frontend / API Server Process)                 │
│  AsyncLLM (vllm/v1/engine/async_llm.py)                            │
│  ├── InputProcessor：HTTP 解析、分词、多模态预处理                  │
│  ├── OutputProcessor + Detokenizer：增量反分词、stop_strings 检测   │
│  └── AsyncMPClient：通过 ZMQ 异步收发，绝不阻塞事件循环            │
└───────────────────┬────────────────────────────▲───────────────────┘
                    │ ZMQ IPC (EngineCoreRequest)│ ZMQ IPC (Outputs)
                    ▼                            │
┌────────────────────────────────────────────────────────────────────┐
│  第 2 层：引擎核心进程 (EngineCore Process)                         │
│  EngineCoreProc (vllm/v1/engine/core.py)                           │
│  ├── 独立 I/O 后台线程：专门跑 ZMQ 收发与 msgspec 序列化/反序列化   │
│  ├── Scheduler / AsyncScheduler：纯整数 Token 调度与 KV 块管理      │
│  └── run_busy_loop()：零字符串、极简紧致的调度驱动主循环            │
└───────────────────┬────────────────────────────▲───────────────────┘
                    │ collective_rpc (SHM / ZMQ) │ ModelRunnerOutput
                    ▼                            │ (仅 Rank 0 回传!)
┌────────────────────────────────────────────────────────────────────┐
│  第 3 层：执行器与 GPU Worker 进程组 (Executor & Workers)           │
│  MultiprocExecutor -> GPUWorker × N -> GPUModelRunner              │
│  ├── RequestState：持久化本地缓存所有活跃请求状态（只收增量 Diff）  │
│  ├── InputBuffers：预分配固定显存地址的静态 GPU 张量缓冲区          │
│  └── Piecewise / Full CUDA Graph + 高性能 Attention 后端           │
└────────────────────────────────────────────────────────────────────┘
```

顺着一条请求的真实轨迹，看看这三层如何把每一微秒都抠到极致：

### 1. 前端进程 `AsyncLLM`：吃掉全部网络与文本开销

- **入口处理**：`InputProcessor` 完成分词和多模态预处理，把 `prompt_token_ids`、请求 ID 和采样参数封装成 `EngineCoreRequest`，通过 `AsyncMPClient` 丢进 ZMQ Socket 立刻返回。如果单机高并发短文本把单个前端 API 进程的 CPU 吃满，可通过 **`--api-server-count N`** 水平拉起多个前端进程分担文本编解码压力。
- **后台防饿死推流循环 `_run_output_handler()`**：前端起了一个异步协程持续从 ZMQ 拉取 `EngineCoreOutputs`。注意一个极具高并发工程味的细节：拿到一整批输出后，它并不会一口气全部反分词，而是按 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 分片处理，每处理完一片主动执行一次 **`await asyncio.sleep(0)`** 让出 Python `asyncio` 事件循环，防止大批量反分词把新进来的 HTTP 建连请求饿死。
- **文本停止符的反向中止**：因为 `EngineCoreProc` 全程根本不知道字符串长什么样（只认识整数 Token ID），像 `stop=["\n\nUser:"]` 这类文本级停止条件是在前端 `OutputProcessor` 反分词时判断的；一旦命中，前端立即通过 `abort_requests_async()` 向 `EngineCore` 发一条极轻量的中止指令，立刻释放对应请求的 GPU 物理块！

### 2. 核心进程 `EngineCoreProc`：独立 I/O 线程 + 纯整数紧致主循环

进入 `EngineCoreProc` 后，世界瞬间清净了——这里没有任何 HTTP、JSON、UTF-8 编码或正则表达式。
- **收发与主循环解耦**：`EngineCoreProc` 内部启动了专门的后台输入线程和输出线程，负责把 ZMQ 套接字里的二进制帧用 `msgspec` 反序列化塞进内存队列 `input_queue`，以及把 `output_queue` 里的输出打包发回前端。
- **极简 `run_busy_loop()`**：主线程只做两件事——从 `input_queue` 拿新请求（空闲时阻塞挂起，绝不空转烧 CPU），然后调用 `self._process_engine_step()` 推进一次调度与执行。
- **天然适配数据并行（DP）**：由于前端通过 `EngineCoreClient` 接口（`InprocClient`、`AsyncMPClient`、`DPAsyncMPClient`、`DPLBAsyncMPClient`）与后端解耦，扩展成多副本 DP 负载均衡集群时，前端和核心循环几乎零侵入改动。

### 3. 执行器与多卡协同：`UniProcExecutor` vs `MultiprocExecutor`

- **单卡模式（`TP = 1`）**：默认走 **`UniProcExecutor`**，GPU Worker 直接运行在 `EngineCore` 进程内部，省去一次多余的本地进程跳转，仅保留前端 `AsyncLLM` 与 `EngineCore` 之间的 ZMQ 隔离。
- **多卡模式（`TP > 1`）**：`EngineCore` 通过 **`MultiprocExecutor`** 的 `collective_rpc`（底层走共享内存队列 SHM，即 Shared Memory，或 ZMQ）向 N 个独立的 `GPUWorker` 进程广播调度指令；一旦任意子进程崩溃，监控线程会立刻向上层传播 **`EngineDeadError`** 防止服务假死。
- **`unique_reply_rank` 巧思**：在多卡协同算完前向和采样后，最终产出的新 Token ID 在同层所有 TP 卡上是完全一致的。vLLM 设置 `unique_reply_rank = self.output_rank`（即**最后一个流水线并行 PP 阶段的 TP Rank 0**，其中 Rank 为分布式进程编号；仅当 `PP = 1` 时等于全局 Rank 0），只让这一张卡把 `ModelRunnerOutput` 回传给 `EngineCore`，其余卡只管干活免回传，在 TP=8 下直接砍掉 87.5% 的冗余 IPC 载荷！
- **多副本 DP + MoE 协同**：在数据并行（DP）模式下，每个 DP Rank 运行独立的 `EngineCore` 进程，由 DP Coordinator 协调步调（MoE 场景下空闲 Rank 会执行轻量 Dummy Batch 以配合全集群 All-to-All 全对全专家路由同步，详见第 05 篇）。

---

## 三、持久化 Batch（Persistent Batch）与增量 Diff

观察一个 64 并发的在线服务就会发现一个强烈的**时间局部性规律**：从第 100 步走到第 101 步，Batch 里的 64 个请求通常有 **62 个还是老面孔**，只不过每个人都多长了 1 个新字；顶多 1 个老请求吐完 EOS 结束了，1 个新请求刚插进来。

老版 V0 傻傻地在每一步把这 64 个请求的全部 Prompt、采样参数、完整块表从头打包序列化、再在 Worker 侧从头重建 GPU 张量。vLLM V1 彻底改写了这套通信协议与内存模型：

### 1. 调度器侧：极简增量 `SchedulerOutput`

`Scheduler` 构造的 `SchedulerOutput` 严格将请求拆成两类：
- **`scheduled_new_reqs: list[NewRequestData]`**：只包含**本步首次进入运行**的新请求，携带完整的 Prompt Token ID、采样参数和初始块表。通常每步只有 0~2 个。
- **`scheduled_cached_reqs: CachedRequestData`**：对于已经在运行的几十个老请求，**只发送极小的增量 Diff**——包括 `req_ids`、`new_block_ids`（按 KV Cache Group 组织、仅传本步新追加到块表末尾的物理块号：常规 Decode 通常为 0~1 个，Chunked Prefill 续片可能达数十个）、`num_computed_tokens` 与 `num_output_tokens`。甚至在非 PP 模式下，连上一步刚采样出来的 `new_token_ids` 都不用传，因为 GPU Worker 自己本地早就知道了！
- **`finished_req_ids: set[str]`**：上一步刚结束或被中止的请求 ID，通知 Worker 原地腾空槽位。

### 2. Worker 侧：`RequestState` 与持久化静态缓冲区 `InputBuffers`

GPU Worker 里的 `GPUModelRunner`（在当前模块化重构后的 `vllm/v1/worker/gpu/model_runner.py` 中，用 `RequestState` + `InputBuffers` 替代了早期 V1 `gpu_model_runner.py` 中的 `CachedRequestState` + `InputBatch`）在本地持久化维护着两样宝贝：
1. **`RequestState`**：常驻记录所有活跃请求的完整元数据、采样参数与二维块表。每步收到 `SchedulerOutput` 后，只需执行增量四步曲：`finish_requests()`（删旧）→ `add_requests()`（插新）→ `update_requests()`（追加增量块号）→ `block_tables.apply_staged_writes()`（将暂存的块表 Diff 一次性批量刷写到 GPU 张量）。
2. **`InputBuffers`（持久化静态 GPU 缓冲区）**：服务启动时按 `max_num_tokens` 和 `max_num_reqs` 在 GPU 上**一次性预分配好固定显存基地址**的静态张量：
   - `input_ids`（`[max_num_tokens]`）
   - `positions`（`[max_num_tokens]`）
   - `query_start_loc`（`[max_num_reqs + 1]`，类似 CSR 压缩稀疏行格式的行偏移数组，用来在单个扁平一维张量里精确界定每个变长请求的起止范围）
   - `seq_lens`（`[max_num_reqs]`）

每次前向计算只需把小体积的增量输入从锁页内存（Pinned CPU Buffer，禁止操作系统换出到磁盘、支持 GPU 直接异步高速拷贝的主机内存）拷入固定位置，生成的 `InputBatch` 只是对这些持久化缓冲区的**零分配、显存基地址固定的切片视图（Slice View）**！这不仅彻底消灭了每步的 `cudaMalloc` 与 Python 对象重建，更顺手满足了后面 CUDA Graph 最苛刻的前提——**输入张量的显存指针地址永远恒定不变**！

---

## 四、零开销异步调度循环：把 CPU 延迟彻底藏进 GPU 阴影里

就算把 CPU 单步调度压到了 0.5 毫秒，在串行执行模式下，CPU 思考的这 0.5 毫秒里 GPU 依然在发呆——因为 CPU 必须等 GPU 把第 N 步的新 Token 采样出来、从 GPU 拷贝回主机内存，才能知道哪些请求结束了、下一步该给谁分配新块。

vLLM V1 用两层**重叠（Overlap）**设计，把 CPU 耗时彻底隐藏在 GPU 前向计算的时间阴影之下：

### 1. 第一层重叠：标准 `step()` 中的结构化输出掩码并行

哪怕在标准同步模式下，`EngineCore.step()` 也不会傻等：
1. `scheduler.schedule()` 算完本步方案；
2. 立刻调用 `model_executor.execute_model(scheduler_output, non_block=True)` **非阻塞**把 80 层 Transformer 前向丢给 GPU；
3. **趁着 GPU 正在埋头算 80 层矩阵乘法**，CPU 并行调用 `scheduler.get_grammar_bitmask(scheduler_output)`，为开启了 JSON Schema / 正则约束的请求计算合法 Token 位掩码，顺便把新到达的输入请求从队列读进来预处理；
4. GPU 前向算完瞬间，掩码刚好就绪，立刻执行 `sample_tokens(grammar_output)` 完成受控采样！

### 2. 第二层重叠：`AsyncScheduler` + `step_with_batch_queue()` 的乐观占位符魔法

为了彻底消灭步与步之间的 GPU 空泡，vLLM V1 引入了异步批量队列路径 `step_with_batch_queue()` 与极其精炼的 **`AsyncScheduler`**（核心逻辑仅几十行代码）。

它的核心思想就像 CPU 的**超标量流水线预取**——**乐观假设正在 GPU 上跑的第 N 步一定还没结束、且一定会产出 1 个新 Token**！

看看这幅 3 步时空交错流水线图：

```text
  时间轴 ─────────────────────────────────────────────────────────►

  CPU (EngineCore):
  [调度 Step N]─►[提前排 Step N+1 (占位符)]─►[收 N 结果 & 排 N+2]
        │                    │                          │
        ▼ (提交 GPU)         ▼ (预入 GPU 指令队列)       ▼
  GPU (Worker):
  [=== 执行 Step N 前向+采样 ===][原地回填][=== 执行 Step N+1 ===]
                                  ▲ 零气泡无缝衔接！GPU 接近 100%！
```

具体是怎么做到在“不知道第 N 步吐出什么字”的情况下，提前把第 N+1 步排进 GPU 的？
1. 在调度完第 N 步后，`AsyncScheduler._update_after_schedule()` 会为每个非 Prefill 分块的请求提前加上 **`request.num_output_placeholders += 1`**（若开了投机解码，则加上对应的草稿占位符 `[-1, -1, ...]`）。
2. 当 CPU 立刻接着跑第 N+1 步的 `schedule()` 时，还记得第 02 篇的核心追赶公式吗？
   `num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens`
   靠着这个提前加上的占位符，调度器不需要等第 N 步的结果回来，就能准确算出第 N+1 步需要为该请求分配 1 个新 Token 槽位和可能的新物理 KV 块，并提前把第 N+1 步的指令压入 GPU 队列！
3. 当 GPU 真正算完第 N 步的采样结果（还躺在 GPU 显存里，根本不用绕回 CPU！）时，GPU 侧的一个极轻量子内核直接把第 N 步刚采出来的真实 Token ID **原地回填（In-place Patch）**到第 N+1 步的 `InputBuffers.input_ids` 里，紧接着第 N+1 步的 GPU 前向无缝开跑！
4. 等第 N 步的采样结果通过锁页内存（Pinned Memory）在独立流上异步传回 CPU 后，`update_from_output()` 把占位符替换成真实记录；如果某个请求碰巧在第 N 步吐出了 EOS 结束符，已经多排进 GPU 跑了的第 N+1 步结果会被安全丢弃（注意：由于文本 `stop_strings` 是在前端进程检测的，开启 `--async-scheduling` 时命中停止词的请求可能会多超跑 1~2 步再由前端中止，多余输出会被前端截断丢弃）。

这是一笔极其划算的工程交易：**用偶发不到 1% 的尾步算力浪费，换取了大幅压缩步间气泡、逼近满载的 GPU 利用率！**（注：通过 `--async-scheduling` 开关控制，不同版本对 PP、投机解码或结构化输出的组合兼容性在持续完善中，上线前建议按所用版本核对。）

---

## 五、`torch.compile` 与分段 CUDA Graph（Piecewise CUDA Graph）

解决了进程隔离、增量状态和异步重叠，还剩最后一只拦路虎：**单步 800~1500 个 CUDA Kernel 的逐个发射开销（Launch Overhead）**。

### 1. CUDA Graph 的威力与“死规矩”

NVIDIA 提供的 **CUDA Graph** 技术，可以理解为 GPU 世界的“宏录制”：
- **捕获（Capture）阶段**：在服务启动预热时，把一整串 1000 个算子在 GPU 上空跑一遍，驱动程序把它们的调用顺序、依赖关系和显存地址完整录制成一张静态执行图；
- **重放（Replay）阶段**：线上推理时，CPU 只需发 **1 条** `graph.replay()` 指令（耗时仅 ~10 微秒），GPU 硬件调度器就能在内部全速连贯跑完所有 1000 个算子，彻底消灭 5~15 毫秒的 Python 发射开销！

但 CUDA Graph 有一条铁律：**图内所有张量的显存基地址、张量形状（Shape）以及控制流必须 100% 静态固定！**

这立刻和第 02 篇的 **Chunked Prefill 动态混批** 撞了个满怀：
- 在 Chunked Prefill 下，第 1 步可能是“32 个 Decode + 1 个 500 字 Prefill 切片”，第 2 步可能是“30 个 Decode + 2 个不同长度的 Prefill 切片”，每一步每个请求的上下文长度、块表深度都在剧烈变化！
- 因此在 vLLM V0 和早期引擎里，静态整图 CUDA Graph **只能用于纯 Decode 批次**；只要批次里混进了哪怕 1 个 Prefill 切片，就不得不退回慢吞吞的 Eager 逐算子发射模式。

### 2. vLLM V1 的神来之笔：在 Attention 边界“切开”计算图

vLLM V1 联合 PyTorch 2 的 **`torch.compile`**（借助内置的 Inductor 编译器后端自动将多个小算子融合为高效内核）玩了一手极其精妙的 **Piecewise CUDA Graph（分段 CUDA Graph）**。

它的洞察直击 Transformer 结构本质：
- 整个 80 层大模型里，**只有 Self-Attention 这一个算子**关心“这批 Token 分别属于哪几个请求、各自有多长历史、页表长什么样”；
- 其余占计算图 90% 以上的算子——**RMSNorm、QKV 线性投影、RoPE、O 投影、残差相加、SwiGLU FFN、MoE 门控与专家计算**——全部都是逐 Token 独立的，它们**只关心本步的总 Token 数 `num_tokens`**，根本不在乎这些 Token 是 Prefill 还是 Decode！

于是 vLLM V1 的 `PiecewiseBackend` 和 `CUDAGraphWrapper`（`vllm/compilation/cuda_graph.py`）把整张编译后的计算图，精准地在**每一层的 Attention 算子处切开**：

```text
  [Piecewise CUDA Graph 分段执行（Prefill+Decode 混批也能加速）]

  ┌──────────────────────────────────────────────────────┐
  │ 分段 Graph #1 (静态录制，仅按总 Token 数档位匹配)    │
  │  RMSNorm -> QKV 投影 -> RoPE -> (Inductor 融合算子)  │ ◄─ replay
  └──────────────────────────┬───────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │ 动态边界: Self-Attention (FlashAttn / FlashInfer)    │ ◄─ 变长混批
  └──────────────────────────┬───────────────────────────┘
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │ 分段 Graph #2 (静态录制，1 条 replay 跑完大段算子)   │
  │  O 投影 -> 残差 -> RMSNorm -> FFN/MoE -> 下层 QKV    │ ◄─ replay
  └──────────────────────────────────────────────────────┘
```

具体如何落地？
1. **分档 Padding（Bucketing）**：启动预热时，vLLM 按精心设计的细粒度档位（默认 `cudagraph_capture_sizes` 为 `[1, 2, 4] + range(8, 256, 8) + range(256, max+1, 16)`，上限 `max_cudagraph_capture_size` 通常约 512，而非粗放的 2 的幂次！）为每段非 Attention 子图分别录制 CUDA Graph，以 `BatchDescriptor` 为键缓存起来。
2. **线上补齐与哨兵保护**：如果某步实际总 Token 数是 47，只需补齐（Pad）**1 个假 Token** 到紧邻的 **48** 档位，直接 `replay()` 对应的 Piecewise Graph！多出来的 1 个 Padding Token 在写入 KV Cache 时靠 `slot_mapping = -1` 哨兵自动跳过，绝不污染真实显存。
3. **双模自动路由（`FULL_AND_PIECEWISE`）与大 Batch 边界**：
   - 对于纯 Decode 批次，默认走 **Full CUDA Graph**（整图模式，连 Attention 也录进图里，把单步延迟压到极致）；
   - 对于总 Token 数 ≤ `max_cudagraph_capture_size`（如 512）的 Chunked Prefill 混批，走 **Piecewise CUDA Graph**；
   - 当某步总 Token 数超过 `max_cudagraph_capture_size`（例如包含 2,048 个 Prefill 切片的大批次）时，引擎会跳过 CUDA Graph、直接执行 `torch.compile` / Inductor 融合后的内核——这完全合理，因为在大批次下 GPU 计算耗时已达数十毫秒，几毫秒的算子发射开销已被彻底摊薄！

### 3. 多后端高性能 Attention 路由矩阵

在被切出来的 Attention 动态边界上，vLLM V1（`vllm/v1/attention/backends/`）会根据 GPU 架构（Ampere 如 A100 / Hopper 如 H100 / Blackwell 如 B200）和模型形态自动路由到最优底层内核：

| Attention 后端 | 适用硬件与模型 | 核心工程特点 |
| :--- | :--- | :--- |
| **FlashAttention (FA2 / FA3)** | NVIDIA Ampere (A100) / Hopper (H100) 主力通用后端 | 完美支持变长 Chunked Prefill 混批与 Paged KV Cache，FA3 深度利用 Hopper 架构的 TMA（张量内存异步搬运引擎）与 WGMMA（线程束组异步矩阵乘加指令） |
| **FlashInfer** | 高并发 Decode、FP8 KV Cache、多种自定义注意力变体 | 极致的模板化内核与负载平衡调度，对高并发 Decode 与投机解码验证优化极深 |
| **FlashMLA / MLA 家族** | DeepSeek-V2 / V3 / R1 等 MLA 模型 | 专为低维潜向量分页存储与权重吸收（Weight Absorption）定制，大幅压缩显存与带宽 |
| **Mamba / 线性注意力后端** | Jamba / Qwen3-Next / MiniMax 等混合架构 | 管理固定大小的循环状态（SSM State，状态空间模型隐状态）更新，兼容前缀缓存跨块状态迁移 |
| **Triton Unified Attention** | 跨平台（AMD ROCm 计算平台 / 特殊 Head 维度 / 快速原型） | 使用 Triton（OpenAI 开源的类 Python GPU 核函数语言）编写，免去繁琐 C++ 编译，泛化能力极强 |

---

## 六、架构权衡、性能收益与适用边界

把 vLLM V1 与老版 V0 及两大竞品放在同一张显微镜下审视，V1 重写的工程含金量一目了然：

| 对比维度 | vLLM V0（旧架构） | vLLM V1（新架构） | SGLang | TensorRT-LLM (1.0+) |
| :--- | :--- | :--- | :--- | :--- |
| **进程隔离** | API 与调度耦合，GIL 竞争严重 | 多进程彻底解耦（AsyncLLM + ZMQ + EngineCore + Workers） | 多进程解耦（Tokenizer / Scheduler / Detokenizer） | 默认 PyTorch 后端（Python 编排）+ 可选 C++ 引擎 |
| **Batch 状态维护** | 每步全量重建张量与序列化 | 持久化 `RequestState` + `InputBuffers` + 仅传增量 Diff | 轻量状态维护 + 异步重叠调度 | 预分配缓冲区 + 异步调度 |
| **CPU/GPU 重叠** | 同步等待多，GPU 气泡明显 | `AsyncScheduler` 占位符 + Grammar 并行掩码 | Zero-Overhead Batch Scheduler（前瞻 1 步） | 异步执行流水线 |
| **图编译与加速** | 仅纯 Decode 支持静态 CUDA Graph | `torch.compile` + Piecewise & Full 双模 CUDA Graph | 静态 Decode + Piecewise CUDA Graph + FlashInfer | PyTorch CUDA Graph + 可选 TRT 编译期整图融合 |

- **真实性能收益**：在完全相同的硬件与模型下，仅凭从 V0 升级到 V1 架构，端到端核心吞吐即可获得 **1.5× 到 1.7×** 的提升；在 7B/8B 小模型、高并发短文本和视觉多模态（VLM）这类原本极易被 CPU 拖死的工作负载里，GPU 利用率能从 60% 左右直接拉升至接近 100%，P99 ITL 抖动收敛一个数量级。
- **架构代价与适用边界**：
  1. **冷启动编译时间**：首次启动服务时，`torch.compile` 算子融合加上多档位 Piecewise CUDA Graph 捕获会消耗数十秒到一两分钟的预热时间（vLLM 会将编译产物落盘缓存到 `~/.cache/vllm/torch_compile_cache`，二次重启可大幅缩短）。因此 V1 最适合**常驻在线推理集群**，不适合几秒钟就销毁的冷启动 Serverless 函数；如果用于本地快速调试，可临时加 `--enforce-eager` 跳过图编译。
  2. **跨进程状态一致性要求极高**：持久化 Batch 与增量 Diff 意味着 `EngineCore` 调度器与 GPU Worker 两侧的请求状态必须严格对齐，一旦增量补丁错位就会触发错误；vLLM V1 通过统一的 `SchedulerOutput` 契约与完备的状态机断言来守住这条底线。

到这里，我们已经把“老老实实算完每一个 Token”这件事在显存、调度和 CPU/GPU 流水线上全部做到了极致。如果想让推理速度**再翻 2× 到 10×**，就必须打破“每个字都从头算、每步只吐 1 个字”的思维定式——下一章我们揭秘推理加速的两大“合法作弊器”：**自动前缀缓存（APC）与投机解码（Speculative Decoding）**。
