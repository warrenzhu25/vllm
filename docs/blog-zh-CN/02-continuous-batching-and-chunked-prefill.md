# 02 连续批处理与分块 Prefill：vLLM V1 统一 Token 预算调度器全解

上一章我们用 PagedAttention 把 GPU 显存切成了规整的物理块，成功在单卡里塞下了几十甚至上百个并发请求。但紧接着第二个大坑就冒了出来：**怎么调度这批请求上 GPU 计算？**

如果调度策略没设计好，线上立刻就会出现两个让用户抓狂的现象：
- 要么一个只需要回答 20 个字的短问题，被前面一篇 4000 字的长回答死死堵在队列后面动弹不得（**队头阻塞**）；
- 要么 50 个老用户正在流畅地看着屏幕一行行吐字，画面突然卡死 2 秒钟，然后猛地蹦出一大段——仅仅因为隔壁刚插进来一个 16K Token 的超长 Prompt（**生成卡顿尖刺，Generation Stall**）。

vLLM V1 用一套极其简洁优雅的统一架构彻底治好了这两个顽疾：**迭代级连续批处理（Continuous Batching）+ 统一 Token 预算的分块预填充（Chunked Prefill）**。更令人拍案叫绝的是，它在调度器里**彻底删掉了“Prefill 阶段”和“Decode 阶段”的二元分裂**。

---

## 一、前置背景知识：批处理的物理本质与时间片直觉

### 1. 为什么一定要拼命“凑 Batch”？

回到第 00 篇的 Roofline 物理定律：在 BF16 精度下，Decode 阶段线性层的算术强度近似等于当前并发的 Batch Size（`B`），而 H100 的算力拐点高达 **295 FLOPs/Byte**。
- 当 `B = 1` 时，搬运一次 70B 模型的 140 GB 权重只换来 **1 个 Token**，99.5% 的算力在空转；
- 当 `B = 64` 时，同样只搬运 **1 次** 140 GB 权重，却顺手一口气算出 **64 个 Token**，单步总耗时几乎不怎么增加，吞吐量却暴涨几十倍！

这就是大模型推理引擎必须拼命凑 Batch 的第一性原理。问题在于：**凑 Batch 的方式不对，就会引入灾难性的排队与卡顿。**

### 2. 操作系统里的“时间片轮转”直觉

如果你写过操作系统或高性能后端网关，一定对**队头阻塞（Head-of-Line Blocking）**深恶痛绝：一个耗时 2 秒的重计算任务霸占着 CPU 核心，后面 50 个只需要 10 毫秒的轻请求全部被迫干等。

操作系统的解法是**时间片轮转（Time Slicing）**——绝不允许单个重任务一口气把 CPU 占死，而是把它切成每次 10 毫秒的小片，和轻任务交替执行。大模型推理里的 **Chunked Prefill**，本质上就是 GPU 调度世界里的时间片轮转。

---

## 二、调度策略的三代演进与痛点剖析

要看懂 vLLM V1 统一调度器的威力，只需对比推理调度演进的三代时间线。

### 第一代：静态批处理（Static Batching）的“木桶效应”

原生 Hugging Face Transformers 和早期推理框架采用静态批处理：把 4 个请求打包成固定一组送进 GPU，直到**整组里最慢的那个请求吐完最后一个字**，这一批才算结束，新请求才能进场：

```text
  [第一代：静态批处理 Static Batching] ── 严重浪费显存与算力
  请求 1: [P][D][D][D] ─────── 早就结束了，空等！ ─────────
  请求 2: [P][D][D][D][D][D][D][D][D][D][D][D][D] (超长回答)
  请求 3: [P][D][D] ────────── 早就结束了，空等！ ─────────
  请求 4:              (干等前面整批结束才能进场...)  [P][D]
```

显存和算力都被“最长木桶板”白白浪费掉。

### 第二代：迭代级连续批处理（Orca / vLLM V0）与“卡顿尖刺”

为了消灭木桶效应，Orca 论文与早期 vLLM V0 引入了**迭代级连续批处理（Iteration-Level Continuous Batching）**：把调度粒度从“整条请求”缩小到**“每一个前向迭代步（Step）”**。每吐完 1 个字，调度器立刻检查——谁吐出了 EOS 结束符就立刻踢出 Batch 释放 KV 块，同时从等待队列把新请求插进空位。

但第二代调度器没有对超长 Prompt 做切片：
- Orca 的 Selective Batching 虽然已允许在同一迭代内混跑 Prefill 与 Decode，但仍要求一次性算完整个长 Prompt；
- vLLM V0 在未开启 Chunked Prefill 时的默认策略更是把 Prefill 步与 Decode 步互斥分开——只要来了一个 16,000 Token 的长文档请求，整步前向计算就要耗时几百毫秒甚至超过 1 秒（以 Llama-3-70B 4×H100 TP 为例）：

```text
  [第二代：无 Chunked Prefill 的连续批处理] ── 老用户被卡死！
  Step 1: [老用户 Decode × 32 ── ~18ms]
  Step 2: [新长 Prompt: 16,000 Token 一口气算完 ──── ~1,000ms!!]
          ▲ 32 个老用户冻结约 1 秒，P99 ITL 瞬间爆炸！
  Step 3: [老用户 Decode × 32 + 新请求 Decode × 1 ── ~19ms]
```

### 第三代：Chunked Prefill + 统一混批（Sarathi-Serve / vLLM V1 默认）

由 **Sarathi-Serve** 论文发扬光大、并成为 vLLM V1 默认机制的 **Chunked Prefill**，给每一步设定了一个全局的 **Token 预算（`token_budget = max_num_batched_tokens`，例如 2048）**，把长 Prompt 切成受预算限制的小片，和在线 Decode 请求打包在**同一次前向传播**里一起跑（下图以中小模型或较低预算 1024~2048 为例）：

```text
  [第三代：vLLM V1 统一 Chunked Prefill] ── 预算混排，丝滑平稳
  Step 1: [Decode × 32] + [长 Prompt 片 1 (2016 Token)] (~95ms)
  Step 2: [Decode × 32] + [长 Prompt 片 2 (2016 Token)] (~95ms)
  Step 3: [Decode × 32] + [长 Prompt 片 3 (2016 Token)] (~95ms)
  ...
  Step 8: [Decode × 32] + [长 Prompt 末片 (1888 Token)] (~90ms)
  Step 9: [Decode × 32] + [新请求自然转入 Decode × 1]   (~19ms)
```

| 调度策略 | 长 Prompt 处理方式 | 首字延迟 TTFT | 字间流畅度 ITL | GPU 算力与带宽综合利用率 |
| :--- | :--- | :--- | :--- | :--- |
| 静态批处理 | 整批同步等待最慢者 | 极差（队头阻塞） | 差 | 极低 |
| 基础连续批处理（V0 默认 / Orca） | 整段 Prompt 一次算完 | 极好（新请求抢占整步） | **差（长 Prompt 引发秒级卡顿尖刺）** | 中 |
| **V1 统一调度 + Chunked Prefill** | **按 Token 预算切片与 Decode 混批** | **良好且平滑可控** | **极稳（大幅削平 P99 ITL 尖刺）** | **高（算力与带宽互补拼车）** |

### 隐藏的硬件红利：“算力 + 带宽”的拼车效应（及物理边界）

Chunked Prefill 绝不仅仅是为了平滑延迟，它还触发了显著的 Roofline 拼车红利（注意看清拐点边界）：
- 32 个纯 Decode 请求的线性层算术强度只有 `AI ≈ 32 << 295`（H100 BF16 拐点），搬运权重时 Tensor Core 几乎全在发呆；
- 此时往同一个 Batch 里塞进约 **260 个 Prefill 切片 Token**，总等效 Token 数刚好爬升到 295 拐点——**这第一批约 260 个 Prefill Token 几乎是免费“搭了 Decode 搬运权重的顺风车”**，几乎不增加线性层耗时！
- 超过 295 个 Token 之后，线性层进入算力密集区，步长会随 Token 数线性增长（例如在 Llama-3-70B 4×H100 TP 上，2,016 个切片 Token 需 `2,016 × 140 GFLOP ≈ 282 TFLOP`，即使按 100% 峰值也要 ~71 ms，实际约 90~110 ms）；但即便如此，把这 2,016 个 Prefill Token 和 32 个 Decode 混在一起跑，依然省掉了 1 次完整的权重搬运，**综合总吞吐明显高于把 Prefill 和 Decode 拆开单独跑**！

---

## 三、vLLM V1 统一调度器的核心哲学：消灭阶段分裂

在老版 vLLM V0 中，调度器维护着 `waiting`、`running`、`swapped` 三条队列，代码里充斥着大量 `if is_prefill: ... else: ...` 分支。随着自动前缀缓存（APC）、Chunked Prefill、投机解码（Speculative Decoding）、多模态视觉编码器（VLM）等特性层层叠加，V0 调度器的状态组合爆炸，改一行代码动辄牵动全局。

vLLM V1 的 `Scheduler`（`vllm/v1/core/sched/scheduler.py`）用一句极其优美的抽象推翻了整个旧世界：

> **调度器里根本不存在“Prefill 阶段”和“Decode 阶段”！每个请求只是一段正在不断追赶目标长度的 Token 序列。**

在 V1 调度器的眼里，每个 `Request` 对象只需要追踪两个核心整数：
1. **`num_computed_tokens`**：已经算好并安全存入 KV Cache 的 Token 数量。
2. **`num_tokens_with_spec`**：当前需要计算的目标总长度：
   `num_tokens_with_spec = len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`

于是，调度器在每一步要做的唯一一件事，就是在 **`token_budget`**（单步算力上限）和 **物理 KV 块数**（显存容量上限）的约束下，给每个请求分配一批 `num_new_tokens`，让它的 `num_computed_tokens` 努力追上 `num_tokens_with_spec`（在异步调度下再加上 `num_output_placeholders`，第 03 篇详解）！

看看这一个极其简单的“追赶公式”，如何一口气统一了五种截然不同的推理语义：

| 业务场景 | `num_computed_tokens` | `num_tokens_with_spec` | 差值（待追赶 Token 数） | 自然表现出的行为 |
| :--- | :--- | :--- | :--- | :--- |
| **普通短 Prompt 首步** | 0 | 500 | 500（≤ 预算） | 一次性完成 **Prefill**，采样第 1 字 |
| **超长 Prompt 首步** | 0 | 8,000 | 8,000（> 预算 2048） | 截断为 2048，自然成为 **Chunked Prefill**（本步不采样，下步继续追） |
| **APC 前缀缓存命中** | 0 → 直接跳到 3,000 | 3,200 | 200 | 跳过前 3,000 字，只算末尾 **200 字增量 Prefill** |
| **常规逐字生成** | 3,200 | 3,201（刚吐了 1 字） | 1 | 只算新生成的 1 字，自然成为 **Decode** |
| **投机解码验证** | 3,200 | 3,205（1 字 + 4 草稿） | 5 | 一次并行验证 5 个位置，自然成为 **Spec Verification** |

好抽象不是堆砌更多的 `if-else` 分支，而是找到更本质的统一概念。正是这套统一追赶模型，让 vLLM V1 的调度器能把复杂特性无缝融为一炉。

---

## 四、`Scheduler.schedule()` 单步执行全流程推演

为了让读者彻底掌握调度器内部究竟发生了什么，我们按真实执行顺序，走一遍 `Scheduler.schedule()` 在每一个迭代步（Step）里的四段核心流程。

假设本步配置：`max_num_batched_tokens = 2048`（全局 `token_budget = 2048`），`max_num_seqs = 128`，`long_prefill_token_threshold = 0`（默认不额外限制单请求长 Prefill 切片）。

```text
  Scheduler.schedule() 单步执行全景
  -----------------------------------------------------------------
  初始化：token_budget = max_num_batched_tokens (如 2048)

  [阶段一] 优先遍历 running 队列（老用户优先，保障低 ITL）
    for req in running:
      1. num_new = target - num_computed_tokens
      2. 受限于 token_budget / long_prefill / max_model_len
      3. 调 kv_cache_manager.allocate_slots(req, num_new)
      4. 若显存不足返回 None ─► 触发 [阶段二] 重算式抢占腾出物理块
      5. 扣减 token_budget -= num_new

  [阶段三] 若未发生抢占 且 token_budget > 0 且 running 未满
    遍历 waiting 队头（接纳新请求 / 被抢占恢复的请求）：
      1. 跳过尚在等待语法编译(WAITING_FOR_FSM)或远端KV的请求
      2. get_computed_blocks(req) 查本地 APC 前缀命中
      3. 命中长度 <= prompt_len - 1 且按 block_size 向下对齐
      4. 按剩余 token_budget 切出首片 num_new（含多模态编码器预算）
      5. 调 allocate_slots() 分块（不够则 break 留给下步）
      6. 移入 running 队列，扣减 token_budget

  [阶段四] 构造增量 SchedulerOutput (NewRequestData + Diff)
          发送给 Executor / GPU Worker
  -----------------------------------------------------------------
```

### 实战步进推演：3 个请求如何走过连续 3 个 Step

光看流程图还不够过瘾，我们来手工跑一遍真实数字，直观感受统一调度器的简洁之美。假设 `max_num_batched_tokens = 1024`，`block_size = 16`：

- **初始状态**：
  - `running` 中已有请求 **R1**（正在 Decode：Prompt 500 字 + 已输出 20 字，`num_computed = 519`，`target = 520`）。
  - `waiting` 队头刚进来两个新请求：**R2**（长文档 Prompt 2,500 字，APC 命中 0 字）和 **R3**（短问题 Prompt 300 字，APC 命中 160 字）。
- **Step 101 调度过程**：
  1. 初始化 `token_budget = 1024`。
  2. **阶段一（running）**：处理 **R1**，`num_new = 520 - 519 = 1`。分到 1 个槽位，扣预算后 `token_budget = 1023`。
  3. **阶段三（waiting）**：取出队头 **R2**（需算 2,500 字），受 `token_budget = 1023` 截断，切下首片 **`1023` Token**，分配 64 个物理块，移入 `running`。此时 `token_budget = 0`，循环结束（**R3** 留在 `waiting` 队头）。
  4. **GPU 执行**：单次前向混跑 `1 + 1023 = 1024` 个 Token。R1 顺利吐出第 21 个字；R2 处于分块中间（`is_prefill_chunk = True`），不采样，更新 `num_computed = 1023`。
- **Step 102 调度过程**：
  1. 初始化 `token_budget = 1024`。
  2. **阶段一（running）**：先给 **R1** 分 `1` Token（预算剩 `1023`）；再给仍在 `running` 的 **R2** 续切下一片 `1023` Token（`num_computed` 推进到 `2046`），预算清零。
- **Step 103 调度过程**：
  1. 初始化 `token_budget = 1024`。
  2. **阶段一（running）**：**R1** 分 `1` Token，**R2** 算完最后 `454` Token 并采样出它的第 1 个生成字！
  3. **阶段三（waiting）**：剩余 `1024 - 1 - 454 = 569` 预算立刻分给一直在排队的 **R3**——R3 跳过 APC 命中的 160 字，一口气算完剩余 `140` 字并吐出第 1 个字！

全程没有任何“切换到 Prefill 模式”或“切回 Decode 模式”的状态跳转，三个请求像水流一样丝滑接力。

注意这个流程里藏着五个极其精妙的工程边界细节：

1. **为什么阶段一必须优先照顾 `running` 队列（以及 running 自身超预算怎么办）？**
   正在运行的请求已经占用了大量 KV Cache 物理块，且用户正在盯着屏幕等下一个字。优先让 `running` 队列拿到 Token 预算并尽快跑完吐出 EOS，既能保住极低的 ITL，又能最快释放物理块池。如果极端情况下仅 `running` 里的在线 Decode 数就超过了 `token_budget`（例如 `max_num_seqs` 设得很大而预算较小），排在后面的 `running` 请求会被平滑顺延到下一步再跑。
2. **`long_prefill_token_threshold` 防饥饿旋钮**：
   如果 `max_num_batched_tokens` 设得很大（如 8192）以追求高吞吐，但偶尔来了个 32K 的超长 Prompt，它单步就可能吃掉整整 8192 预算。此时可配置 `--long-prefill-token-threshold`（如 2048），限制单个超长 Prefill 请求每步最多只切 2048 Token，把剩余预算公平分给其他中等长度的排队请求。
3. **本步发生抢占或 FCFS（First-Come First-Served，先到先服务）队头显存不足**：
   如果连 `running` 队列都显存吃紧到不得不抢占，阶段三直接跳过；同样，在默认 FCFS 策略下，如果 `waiting` 队头的超长请求当前分不到块，`break` 会暂停接纳后续请求（保证先到先服务的公平性，但也可能引起短暂的等待队列队头阻塞）。此外，多模态请求还受 `encoder_budget` 约束，且需要异步准备语法编译（`WAITING_FOR_FSM`，其中 FSM 即有限状态机，用于约束输出严格符合 JSON 等结构化格式）或远端 KV（`WAITING_FOR_REMOTE_KVS`）的请求会暂留等待，不阻塞其他普通请求。
4. **APC 命中的“按块对齐 + `prompt_length - 1`”边界规则**：
   前缀缓存命中是**严格按 `block_size` 向下对齐**的，且最大跳过长度不会超过 `prompt_length - 1`（因为至少要重算末尾部分以产出预测第 1 个生成字的 Logits，即 Softmax 之前模型输出层的原始候选词打分向量）。举两个具体例子（`block_size = 16`）：
   - 1,000 Token 的 Prompt（末尾半块 8 字本来就不会入缓存）：最多命中 62 个满块（992 Token），重算末尾 **8 个 Token**；
   - 1,024 Token 的 Prompt（刚好 64 个满块）：命中上限被卡在 `1024 - 1 = 1023`，再按 16 向下对齐为 63 个满块（1,008 Token），重算最后 **1 个整块（16 个 Token）**！

---

## 五、显存耗尽的终极防线：为什么 V1 淘汰了 Swap-to-CPU，坚持重算式抢占？

即使有 PagedAttention，由于每个请求最终生成的长度不可预测，高并发下依然可能遇到**物理块池彻底耗尽**的瞬间：比如当前有 80 个请求在 `running` 队列里同时越写越长，某一步需要为它们新分配 5 个物理块，而 `BlockPool` 里只剩 2 个空闲块了。如果不做干预，所有请求都会卡死等待别人释放显存，形成经典**死锁**。

此时调度器必须触发**抢占（Preemption）**：挑选一个“受害者”请求（默认 FCFS 策略下选 `running[-1]`，即最晚进入运行队列的请求；开启优先级调度 `PRIORITY` 策略时选优先级最低且最晚到达的请求），强行暂停它并回收它占用的全部 KV 块，保住其他老请求先顺利跑完释放大块显存。

### 为什么 vLLM V1 彻底砍掉了 V0 的 Swap-to-CPU？

在老版 vLLM V0 里，被抢占的请求有两种处理方式：**Swap（把 KV Cache 换出到主机 CPU 内存，等显存空出来再换回）** 和 **Recomputation（直接丢弃 KV Cache，等显存空出来把已生成内容拼回 Prompt 重新 Prefill）**。

但在 vLLM V1 中，团队果断**彻底移除了抢占路径上的 Swap-to-CPU 机制**（注：这里仅指抢占模式；如果需要把冷 KV 卸载到主机内存做二级缓存，V1 通过独立的 `OffloadingConnector` / LMCache 开源 KV 缓存卸载插件承接），全部统一为**重算式抢占（Recomputation Preemption）**。

让我们实事求是地算一笔账——在 **4×H100 (TP=4)** 上抢占一条 8K 上下文的 Llama-3-70B 请求：
- **纯计算耗时对比**：单看纯重算，8K Token 在 70B 模型上的 Prefill 计算量高达 `2 × 70B × 8,192 ≈ 1.15 PFLOP`（1 PFLOP = 千万亿次浮点运算），在 4×H100（~3.96 PFLOPS 峰值）上即使按 100% 峰值也要 **~290 ms**，实测约 **400~600 ms**；而把每卡 640 MB 的 KV 通过 PCIe Gen5（第五代外设互联总线，连接 GPU 与主机 CPU 内存的高速通道，有效带宽 ~25~50 GB/s）换出再换回，单程只需约 13~26 ms。也就是说，**如果完全没有任何前缀缓存、每次都要全量重算 8K，Swap 其实比纯重算更快！**
- **那为什么 vLLM V1 依然坚决砍掉 Swap？真正压倒性的工程理由有三条**：
  1. **大幅消除架构复杂度**：砍掉 Swap 就彻底消灭了 `swapped` 第三条队列、庞杂的 CPU 物理块池管理器以及 GPU↔CPU 异步拷贝流的同步状态机，才换来了 V1 极简高速的统一调度器；
  2. **抢占在健康集群中本应极少发生**：只要容量规划合理（第 06 篇详解），`vllm:num_preemptions_total` 长期应接近 0，为了极低频的极端事件把整个引擎的热路径拖重得不偿失；
  3. **逆序释放 + APC 前缀缓存兜底**：被抢占请求的物理块在释放时是**按逆序归还到 `BlockPool` 的**，而且满块依然留在 APC 哈希表里直到被 LRU 挤出！当它在几步后恢复重算（把原 Prompt + 已生成的 `output_token_ids` 拼在一起重新 Prefill）时，前面绝大部分前缀块往往**直接命中 APC 缓存，零计算跳过**，实际只需重算末尾很小一段！

### `_preempt_request()` 的精准状态清理

当 `Scheduler` 决定抢占某个请求时，`_preempt_request()` 会一丝不苟地完成四步善后：
1. 调用 `_free_request_blocks(request)`（按逆序归还 KV 物理块，让尾块先于前缀块被淘汰）与 `encoder_cache_manager.free(request)`，立即释放多模态编码器缓存；
2. 将 `request.status` 设为 `PREEMPTED`，把 `request.num_computed_tokens` 归零，清空未验证的 `spec_token_ids`，并把抢占计数 `request.num_preemptions += 1`（Prometheus 导出指标为 `vllm:num_preemptions_total`）；
3. **异步调度防错乱处理**：如果开启了异步调度（第 03 篇详解），把在途尚未返回的占位符计数清零并标记 `num_stale_output_tokens`，防止 GPU 上一步算完回来的过时 Token 错误累加到已重置的请求上；
4. 调用 `self.waiting.prepend_request(request)`，把它**插回等待队列的最头部**，确保这个倒霉的受害者一旦显存腾出空位，就能享有最高优先级立刻恢复，绝不饿死。

---

## 六、核心调优权衡：`max_num_batched_tokens` 的跷跷板

在 vLLM V1 的调度器里，最核心、对线上体验影响最大的旋钮就是 **`--max-num-batched-tokens`**。注意它的默认值并非一成不变，而是由 `EngineArgs` 根据**显卡显存规格与启动入口**动态决定的（且可能随版本微调）：
- **大显存显卡（≥ 70 GiB，如 H100 / H200）**：在线 API 服务（`vllm serve`）默认为 **8192**（`max_num_seqs` 默认 1024），离线 `LLM` 类默认为 **16384**；
- **中小显存显卡（< 70 GiB，如 L40S / A10G）**：在线服务默认为 **2048**（`max_num_seqs` 默认 256），离线 `LLM` 默认为 **8192**（底层 `SchedulerConfig` 裸默认值为 2048 / 128）。

它直接决定了每一步的全局 `token_budget`，精准控制着 **TTFT 与 ITL 的跷跷板**：

| `max_num_batched_tokens` 设置 | 首字延迟 TTFT | 字间流畅度 ITL | 系统总吞吐 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **偏小（512 ~ 1024）** | 长 Prompt 需切更多刀，TTFT 略升 | **极其丝滑平稳**，单步耗时极短 | 略低（长 Prompt 分片过多会重复读取历史 KV） | 对打字机流畅度要求严苛的实时语音/交互对话 |
| **默认均衡（2048 ~ 4096）** | 良好可控 | 稳定无明显卡顿 | **高** | 绝大多数通用在线 API 服务 |
| **偏大（8192 ~ 16384+）** | **极低**（长 Prompt 几步算完） | 长 Prompt 到达时单步耗时飙升，ITL 波动变大 | **最高**（充分吃满 GEMM 算力，减少分片重复读 KV） | 离线批量推理、批量摘要、长文档批处理 |

> **避坑提醒**：Chunked Prefill 虽然好，但每把一个 16K Prompt 切成 8 刀（每刀 2K），计算第 8 刀时 Attention 必须把前面 14K 的历史 KV 重新从 HBM 读一遍。如果把预算设得过小（比如 256），16K Prompt 被切 64 刀，历史 KV 会被反复读取 64 遍，显存带宽开销反而会拖慢长文本的 TTFT！因此切忌盲目把 `max_num_batched_tokens` 调得过小。

---

## 七、性能收益与适用边界

- **真实收益**：
  - 根据 Orca 与 vLLM 的基准实测，连续批处理相比静态批处理在请求长度分布不均的流量下可带来数倍吞吐提升；
  - 根据 Sarathi-Serve 与 vLLM V1 的混批基准测试，开启 Chunked Prefill 后，在混合长短 Prompt 的生产负载下能显著削平 **P99 字间延迟（ITL）尖刺**（具体降幅取决于长 Prompt 占比与预算设置），彻底告别“看字看到一半屏幕卡死一两秒”的糟糕体验。
- **适用边界（何时需要跨出单卡？）**：
  - 当业务同时充斥着超长上下文（例如 64K~128K Token 的代码库分析或长文档 RAG，即 Retrieval-Augmented Generation 检索增强生成）且对 **TTFT（< 1s）** 和 **P99 ITL（< 50ms）** 都有极端严苛的双重 SLA 时，单靠同卡混排的 Chunked Prefill 依然会摸到硬件物理极限——无论怎么切分，超长 Prefill 都会持续拉高同卡 Decode 的单步延迟。
  - 到了这个规模，就需要祭出集群级解耦架构——**PD 分离（Prefill-Decode Disaggregation）**，把 Prefill 和 Decode 彻底拆到两套独立硬件池上跑（第 05 篇详述）。

到这里，我们已经把 GPU 里的显存（第 01 篇）和调度算法（第 02 篇）全部榨干了。但当你把这套系统部署到最新一代 H100/B200 显卡上跑小模型或高并发时，却会撞上一个意想不到的瓶颈：**GPU 算得太快，Python CPU 指挥不过来了！** 下一章我们拆解 vLLM V1 架构重写的灵魂——**多进程 ZMQ 隔离、持久化 Batch、零开销异步循环与分段 CUDA Graph**。
