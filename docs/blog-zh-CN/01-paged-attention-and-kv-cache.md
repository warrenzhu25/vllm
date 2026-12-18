# 01 PagedAttention 与 KV Cache 块池管理：把操作系统虚拟内存分页搬进 GPU 显存

上一章我们算清了一笔显存账：在 64 并发、8K 上下文的在线服务里，哪怕模型权重本身只占 16 GB，KV Cache 也能瞬间吃掉 64 GB 显存。更讽刺的是，在 vLLM 诞生之前，这被吃光的昂贵 GPU 显存里，竟然有超过 **60% 到 80%** 是白白浪费掉的！

vLLM 原始论文一战成名的核心发明 **PagedAttention**，并没有发明什么深奥的新数学公式，而是把每一个学过计算机操作系统的工程师都烂熟于心的经典设计——**虚拟内存分页（Virtual Memory Paging）**——精准移植到了 GPU 显存管理里。而在 vLLM V1 架构中，这套机制更是进一步演化成一套能同时驾驭标准注意力、滑动窗口注意力（SWA）、Mamba 状态空间模型与 DeepSeek MLA 潜向量缓存的统一显存操作系统。

本章将从零拆解 PagedAttention 的显存布局、物理块池数据结构、写时复制、混合模型协调器，一直讲到最底层的 128-bit 向量化 CUDA 写入内核。

---

## 一、前置背景知识：从操作系统分页到 GPU 显存碎片

### 1. 为什么传统做法非要“一整块连续显存”？

在 PyTorch 等传统深度学习框架里，张量（Tensor）默认对应一块**物理地址连续**的内存数组，就像 C 语言里用 `malloc` 申请出来的一整段连续空间。常规 Attention 算子在写代码时，也习惯假设一个请求从第 0 个字到第 2047 个字的 K、V 向量紧挨着排成一条直线，这样只需做简单的指针加法就能寻址。

但大模型推理有一个传统神经网络没有的致命特征：**请求开始前，系统根本不知道模型最终会回复多少个字！**

用户问“什么是 Redis”，模型可能 50 个字就答完结束，也可能洋洋洒洒写出 2000 字长文。面对这种动态未知的长度，早期系统走了两条各有死穴的老路：
- **原生 HF Transformers 默认 `DynamicCache`**：每吐 1 个字就用 `torch.cat` 拼接扩容，反复触发显存重分配与整段拷贝，再加上静态批处理内为了对齐短长请求而填充的大量 Padding，开销惊人；
- **FasterTransformer / Orca 风格的连续预分配**：为了避免反复拷贝，按最大可能长度（例如 `max_model_len = 4096`）一次性划走一整块连续显存。

连续预分配立刻引爆了操作系统教科书里的三种经典内存浪费：

```text
  [传统连续 KV Cache 分配的三种浪费]

  请求 A (最大 2048, 已算 120, 最终 200):
  |=已用120=|-未满80-|====== 预留浪费 1848 (永远用不到) ======|

  请求 B (最大 1024, 已算 50, 最终 100):
  |=50=|-50-|======= 预留浪费 924 =======| [空隙400: 塞不下!]
                                            ▲ 外部碎片
```

1. **预留浪费（Reserved）**：为未来可能生成的字提前锁死的显存，直到请求彻底结束前别人都不能用，哪怕它最后只吐出 50 个字。
2. **内部碎片（Internal Fragmentation）**：已经划给请求但当前尚未写满的尾部空间，在漫长的逐字生成期间一直处于空转。
3. **外部碎片（External Fragmentation）**：不同请求的最大长度各不相同，反复申请和释放后，显存里遍布零散的空洞；空洞加起来还有十几 GB，却连一个需要 4 GB 连续空间的新请求都塞不进去。

vLLM 原始论文对 FasterTransformer / Orca 风格连续预分配系统的实测触目惊心：在这三重夹击下，真正用于存储有效 KV 数据的显存往往仅占 **20.4% 到 38.2%**，高达 **60%~80%** 的 HBM 显存被纯纯浪费！

### 2. 操作系统的教科书解法：虚拟内存分页

早在几十年前，操作系统内核就完美解决了“多进程堆内存动态增长且不可预测”的同类困境：
- **切分物理页帧（Physical Page）**：把整块物理内存切成大小完全一致的小格子（如每页 4 KB），彻底消灭外部碎片——因为任何两个空闲页尺寸完全一样，随时可以互换。
- **逻辑连续、物理离散**：每个进程依然看到连续的虚拟地址空间，底层通过一张**页表（Page Table）**把连续的逻辑页号映射到任意离散的物理页帧号。
- **按需分配（Demand Paging）与写时复制（Copy-on-Write）**：进程真正写到哪一页才分配哪一页；多个进程共享只读代码段或 `fork()` 出来的内存时，直接让页表指向同一份物理页，引用计数加 1，直到某一方真正要修改内容时才拷贝独立副本。

PagedAttention 做的，就是把整套操作系统的虚拟内存子系统原封不动搬进 GPU 的 HBM 显存。

---

## 二、PagedAttention 的核心原理与显存布局

### 1. 逻辑块、块表与物理块

在 PagedAttention 里，每个最小分页单元叫做一个 **KV Block（块）**，固定存放 `block_size` 个连续 Token 的 K 和 V 向量（vLLM 默认通常为 **16 个 Token**，在部分 MLA 或特定后端上可为 32 或 64）。

- **逻辑块（Logical Block）**：在请求视角里，它的 Token 序列按 0..15、16..31、32..47……切分为连续编号的逻辑块 0、1、2……。
- **物理块（Physical Block）**：vLLM 服务启动时，一次性把扣除模型权重后剩余的所有可用 GPU 显存，静态分配成一张巨大的连续物理张量，按 `block_id = 0, 1, ..., num_gpu_blocks - 1` 编号。
- **块表（Block Table）**：每个请求只需维护一张极轻量的整数数组 `block_ids: list[int]`，记录每个逻辑块对应的物理块编号。

```text
  请求 A 逻辑视图         块表映射              GPU 物理块池
  +----------------+     (逻辑 -> 物理)      +---+---------------+
  | 逻辑0 (T0..15) |                         | 0 | [Null Block]  |
  | 逻辑1 (T16..31)|     逻辑 0 ──► 物理 7   | 1 | [空闲 Free]   |
  | 逻辑2 (T32..35)|     逻辑 1 ──► 物理 2   | 2 | [A: T16..31]  |
  +----------------+     逻辑 2 ──► 物理 5   | 5 | [A: T32..35]  |
                                             | 7 | [A: T0..15]   |
  * 物理块 7、2、5 在显存里完全无需相邻      +---+---------------+
  * 外部碎片 = 0；内部碎片仅发生在最后 1 块
```

让我们算一笔直观的碎片账：
- 当请求 A 只有 36 个 Token 时，它只占用 3 个物理块（容量 48 Token），未填满的碎片仅有 12 个 Token。
- 每多生成 1 个字，直接填进物理块 5 的下一个槽位；直到写满第 48 个字、要写第 49 个字时，调度器才从空闲队列弹出第 4 个物理块追加进块表。
- 平均每条请求只浪费**半个块（8 个 Token）**。对于一条平均长度 1000 Token 的对话，显存浪费率仅为 `8 / 1000 = 0.8%`，远低于 **4%**！外部碎片更是彻底归零。

### 2. 启动时的显存摸底探测（Memory Profiling）

你可能会好奇：vLLM 是怎么知道启动时到底能划出多少个物理块（`num_gpu_blocks`）的？

vLLM 在服务初始化阶段会执行一次精准的**显存摸底探测（Profile Run）**：
1. 先把完整的模型权重加载到 GPU 显存中。
2. 构造一个达到最大单步 Token 预算（`max_num_batched_tokens`）和最大序列数（`max_num_seqs`）的虚拟最坏负载（Dummy Run），空跑一次前向传播，精确测出模型中间激活值（Activations）与临时工作空间在峰值时的显存占用。
3. 计算可用于 KV Cache 的总预算显存（注意 `gpu_memory_utilization` 是按**整张 GPU 总显存**计算的，因此同卡运行的其他进程显存也会计入消耗；如需精细覆写也可直接指定 `--kv-cache-memory-bytes`）：
   `可用 KV 显存 = GPU 总显存 × gpu_memory_utilization（默认 0.9） - 模型权重 - 峰值激活 - CUDA Graph 捕获 / NCCL（NVIDIA 多卡集合通信库）缓冲与非 PyTorch 显存`
4. 计算单个物理块在**所有层合计**占用的字节数（FlashAttention——利用片上高速 SRAM 分块计算、大幅减少 HBM 读写的高性能注意力内核——后端中每一层各有一张独立 KV 张量，形状为 `[2, num_gpu_blocks, block_size, num_kv_heads, head_size]`，故单块总字节必须乘以总层数 `L`）：
   `单块全层字节数 = block_size × 单 Token 全层 KV 字节数`
5. 两者相除取整，即得到 `num_gpu_blocks`，随后一次性 `torch.empty(...)` 预分配所有层的物理 KV 张量，运行期间**永不再做 KV 显存的动态 `cudaMalloc`（CUDA 底层动态显存分配）**！

在单层 GPU 物理显存中，标准 FlashAttention 后端采用的 KV 张量布局通常为 **NHD 格式**（维度顺序按块内 Token 数 `N` × KV 头数 `H` × 单头维度 `D` 排布）：
- `kv_cache[0]`（Key）与 `kv_cache[1]`（Value）形状均为 `[num_gpu_blocks, block_size, num_kv_heads, head_size]`。

为了把任意一个新算出来的 Token 的 K、V 快速写进对应的物理块槽位，vLLM 为每个待计算 Token 生成一个一维整数索引 **`slot_mapping[token_idx]`**：

```text
  slot_idx     = physical_block_id × block_size + offset_in_block
  反向解码：
  block_idx    = slot_idx // block_size
  block_offset = slot_idx % block_size
```

有了 `slot_mapping`，GPU 写内核根本不需要在显存里二次查二维块表，一条整数除法和取模指令就能算出精准的目标 HBM 地址！

### 3. 从 V0 写时复制（CoW）到 V1“子请求扇出 + APC 满块共享”的演进

在并行采样（如设置 `n = 4`，让模型对同一个 Prompt 并行生成 4 个候选答案，或束搜索 Beam Search，即每步保留得分最高的若干条候选序列继续扩展）场景下，如何让多个分支共享 Prompt 的 KV Cache？vLLM V0 与 V1 走出了两代截然不同的工程演进：

- **vLLM V0（历史做法：页表级写时复制 CoW）**：在 V0 中，多个子序列直接共享包括最后一个“未写满的半块”在内的全部 Prompt 物理块；当第 1 步 Decode 各分支吐出不同字时，再检查 `ref_cnt > 1` 触发 GPU 块拷贝（Copy-on-Write）。这带来了复杂的块级写时复制状态机和内核拷贝调用。
- **vLLM V1（现行做法：极简的“前端扇出 + APC 共享满块”）**：**vLLM V1 彻底移除了 `BlockPool` 中的 Copy-on-Write！** 当用户请求 `n = 4` 并行采样时，前端进程（`ParentRequest`）直接将其拆成 4 条独立的子请求送入 `EngineCore`（Beam Search 同样在前端编排）。这 4 条子请求如何共享显存？
  1. 假设 Prompt 有 20 个 Token（`block_size = 16`）：前 16 个 Token 构成完整的**满块（逻辑块 0，物理块 #7）**，写入后自动注册进 **APC 前缀缓存**，4 条子请求的块表直接指向同一个物理块 #7（`ref_cnt = 4`，彻底零拷贝共享，且满块不可变，永远无需 CoW！）；
  2. 末尾未满的 4 个 Token（T16..19）属于半块，4 条子请求**各自独立分配物理块**，从第 1 步起就互不干扰地原地追加生成！

用极微小的尾部半块开销（每分支不到 1 块），彻底砍掉了整个引擎最容易出 Bug 的写时复制状态机——这正是 vLLM V1“以简单换可靠与极致速度”的典型工程品味。

---

## 三、vLLM V1 内部核心数据结构与块池引擎

为了让你不用翻源码也能完全看懂 vLLM V1 内存管理器的真实运作方式，我们把 `vllm/v1/core/` 里的核心数据结构和三层抽象原原本本拆开来看。

### 1. 物理块元数据 `KVCacheBlock` 与侵入式双向链表

在 80 GB 显卡上，物理块总数 `num_gpu_blocks` 动辄几万甚至几十万个。如果每个块用普通的 Python 对象包装，再塞进标准 `collections.deque` 或额外封装链表节点，每步调度频繁分配回收块时，Python 的对象内存开销和垃圾回收（GC）会瞬间成为灾难。

vLLM V1 的 `KVCacheBlock`（位于 `vllm/v1/core/kv_cache_utils.py`）用了两个非常硬核的系统工程技巧：
1. **`@dataclass(slots=True)`**：彻底禁用 Python 实例的动态 `__dict__`，把每个块元数据对象的内存占用和属性访问开销压到极限。
2. **侵入式双向链表（Intrusive Doubly-Linked List）**：直接把 `prev_free_block` 和 `next_free_block` 两个指针字段嵌在 `KVCacheBlock` 结构体自身里！

它的核心字段只有寥寥几个，却撑起了整个分页显存与前缀缓存：
- `block_id: int`：物理块编号（`0` 到 `num_gpu_blocks - 1`）。其中 `block_id = 0` 被保留为全局唯一的 **`null_block`**（`is_null = True`），永不参与回收和缓存。
- `ref_cnt: int`：引用计数。`> 0` 表示正在被活跃请求使用；`== 0` 表示已归还至空闲链表 `FreeKVCacheBlockQueue`（可能是待淘汰的前缀缓存块）。
- `block_hash: BlockHashWithGroupId | None`：当该块被 `block_size` 个 Token 写满且开启自动前缀缓存（APC）时，记录它的链式哈希键。
- `prev_free_block` / `next_free_block`：空闲双向链表指针，支持严格 **O(1)** 的任意位置摘除、头部弹出和尾部追加，且**零额外包装对象分配**。

### 2. `BlockPool` 的差异化回收策略（LIFO 复用 + LRU 淘汰）

物理块池 `BlockPool`（`vllm/v1/core/block_pool.py`）管理着所有物理块的完整生命周期，它的 `FreeKVCacheBlockQueue` 双向链表藏着一个极其精妙的**双端差异化回收**设计：

```text
  FreeKVCacheBlockQueue（双向空闲链表）

  [弹出分配 ◄─ 队头 Head]                  [队尾 Tail ◄─ 插入]
  +--------+   +--------+   +--------+   +--------+   +--------+
  |无哈希块|<->|无哈希块|<->|老缓存块|<->|中缓存块|<->|新缓存块|
  +--------+   +--------+   +--------+   +--------+   +--------+
       ▲                                                   ▲
  无哈希块: prepend_n 插队头            已缓存块: append_n 插队尾
  (LIFO 优先复用, 不误杀缓存)           (LRU 保护, 逆序释放先淘尾块)
```

看看这四个核心操作如何完美闭环：
1. **分配 `get_new_blocks(n)`**：总是从双向链表**左端（队头）**批量弹出 `n` 个块。如果弹出的块刚好带着旧的 `block_hash`（说明无哈希块已经用完了，不得不淘汰最老的缓存块），先把它从 APC 哈希表 `BlockHashToBlockMap` 中驱逐并清空旧哈希，再把 `ref_cnt` 置为 1。
2. **缓存命中复活 `touch(blocks)`**：当新请求通过链式哈希在 `BlockHashToBlockMap` 中命中了某个物理块时，如果该块当前的 `ref_cnt == 0`（说明它正躺在空闲链表里等待淘汰），利用侵入式指针 **O(1)** 将它从链表中间直接 `remove()` 救回，并将 `ref_cnt += 1`。
3. **释放 `free_blocks(blocks)`**：`KVCacheManager.free()` 会按**逆序（从序列尾部到头部）**传入待释放块，先将 `ref_cnt -= 1`，当 `ref_cnt` 归零时：
   - 如果该块没有哈希（比如请求最后未写满的半块，或未开启缓存），用 `prepend_n` **插到队头**——保证下一次分配立刻优先复用它（LIFO，Last In First Out，后进先出），既提升局部性，又保护后面的缓存块不被驱逐；
   - 如果该块带有有效的 `block_hash`，用 `append_n` **插到队尾**——天然形成严格的 **LRU（Least Recently Used，最近最少使用）淘汰队列**；且因为是逆序释放，**同一条请求里最不易被别人共享的尾部块会先入队、先被淘汰，公共前缀头部块留得最久！**
4. **越过 `null_block`**：遇到 `block.is_null == True` 的占位块直接跳过，不做任何计数修改。

### 3. 三层抽象与混合架构协调（Full / SWA / Mamba / MLA）

早期大模型只有一种注意力层（所有层都是全注意力 Full Attention）。但到了 2025~2026 年，开源模型的架构百花齐放：
- **滑动窗口注意力（SWA）**（如 Gemma 2/3、Mistral）：每层只看最近 `W` 个 Token（例如 4096）。一旦序列长到 5000，前 904 个 Token 已经彻底滑出窗口视野，再把它们的物理块占在显存里就是纯浪费！
- **Mamba / 线性注意力混合架构**（如 Jamba、Qwen3-Next、MiniMax）：Mamba 或线性注意力层保存的不是随长度线性增长的 KV Cache，而是固定尺寸的循环状态（Recurrent State），其物理显存形状和缓存语义与注意力层完全不同。
- **多头潜在注意力（MLA）**（DeepSeek-V2/V3/R1）：缓存的是压缩潜向量，每块字节数与标准 GQA 不同，但在分页语义上与全注意力完全一致，因此直接由 `FullAttentionManager` 配合 `MLAAttentionSpec` 管理，无需单独写新管理器。

如果把这些判断全部硬编码进调度器，代码立刻就会变成一团无法维护的 `if-else` 意大利面。vLLM V1 设计了极其干净的三层抽象，让上层 `Scheduler` 对底层注意力形态完全无感：

```text
  [Scheduler 调度器] (主要调用 get_computed / allocate / free 等)
           │
           ▼
  [KVCacheManager]   (统一门面：屏蔽底层异构，管理 KVCacheBlocks)
           │
           ▼
  [KVCacheCoordinator] (Unitary 单一 / Hybrid 混合架构协调器)
           │            负责统一页大小并对齐跨组前缀命中长度
     ┌─────┴────────────────┬────────────────────┐
     ▼                      ▼                    ▼
  [FullAttentionMgr]   [SlidingWindowMgr]   [MambaManager]
  全注意力/MLA 分组    滑出窗口旧块立刻释放 固定状态页分配与
  按块增长、完整 APC   并用 null_block 占位 跨块边界状态迁移
     └─────┬────────────────┴────────────────────┘
           ▼
  [统一共享的 BlockPool 物理块池] (所有层组共用大池，绝不割裂显存)
```

为了把不同层组塞进**同一个统一物理块池**而不割裂显存，vLLM V1 的混合分配器要求所有 KV Cache Group 必须对齐到**完全一致的单页字节大小（Uniform Page Size）**——同一个 `block_id` 映射到不同层组张量中相同大小的字节区间（对于 Mamba 混合模型，系统会自动拉大注意力 `block_size` 或对状态页做 Padding 对齐；且 Mamba 层的前缀缓存需开启专门的块对齐状态检查点模式）。

以 **Gemma 2（半数层为 Full Attention + 半数层为 Sliding Window 4096）** 为例，看看这套三层抽象有多优雅：
- 模型初始化时，所有层被分成两个等页大小的 **KV Cache Group**：Group 0（Full Attention 层组）和 Group 1（Sliding Window 层组），底层共享同一个 `BlockPool`。
- 当一条对话长到第 6,000 个 Token 时，Group 0 的块表依然完整保留全部 375 个物理块；而 Group 1 的 `SlidingWindowManager` 会自动把滑出 4096 窗口视野的**前约 119 个（1,904 个 Token）逻辑块**释放回 `BlockPool` 供别人使用，并在块表前端填上全局唯一的 `null_block`（`block_id = 0`）占位！
- 当开启前缀缓存时，`HybridKVCacheCoordinator` 会检查所有层组的命中情况，按“最短木板原则”取齐所有层组共同认可的安全命中边界，确保绝不会出现 Full Attention 命中了 1000 字而其他层组状态没对齐的 Bug。

### 4. `allocate_slots()` 的五段式槽位视图与显存耗尽处理

每当调度器在某一步决定推进一个请求时，都会调用 `KVCacheManager.allocate_slots()`。为了同时统一普通 Prefill/Decode、本地前缀缓存、PD 分离远端传来的 KV、以及投机解码前瞻槽位，vLLM V1 把单条请求在这一步的 Token 序列清晰地切分为 **5 个连续区间**：

```text
  |< comp >|< new_comp >|< ext_comp >|<  new  >|< lookahead >|
  | 已算好 | 命中本地   | 外部/PD    | 本步送  | 为 EAGLE 等 |
  | 在页表 | APC 缓存   | 远程拉取   | GPU 算  | 预留的前瞻  |
  |        | (touch)    | (需新分配) | 新字    | KV 槽位     |
  +--------+------------+------------+---------+-------------+
                                     |<-- 本步 GPU 计算 ---->|
                        |<------ 本步新分配物理块 ---------->|
```

> **物理块耗尽了会 OOM 吗？不会！** 和原生框架直接抛出 `CUDA out of memory` 崩溃不同，vLLM 启动时就静态划定了固定的 `BlockPool`。当高并发导致空闲块耗尽、`allocate_slots()` 返回 `None` 时，引擎绝不会崩溃，而是交由上层 `Scheduler` 触发**排队限流或重算式抢占（Preemption）**，优雅腾出物理块保住系统稳健运行（第 02 篇详述）。

---

## 四、底层硬件视角：Block Size 权衡与 CUDA 写入内核

### 1. 核心架构权衡：Block Size 为什么通常是 16，而不是 1 或 256？

既然块越小末尾碎片越少，为什么不把 `block_size` 设为 1 个 Token，彻底实现 0% 碎片呢？这是非常典型的**显存碎片 vs GPU 访存效率 vs 缓存命中率**三难权衡：

| Block Size 选项 | 末尾内部碎片 | 块表元数据体积 | GPU HBM 访存效率 | APC 前缀缓存命中率 |
| :--- | :--- | :--- | :--- | :--- |
| **太小（1 或 4）** | 几乎为 0 | 暴涨 4×~16×，块表查表本身成瓶颈 | **极差**：随机小步跳跃访存破坏合并访存（Coalesced Access，让相邻线程访问连续地址以合并为一次显存总线传输），Attention 带宽大幅下滑 | 极高（任意短前缀易对齐） |
| **工程甜点（16 / 32）** | 极低（平均 8~16 字，< 4%） | 轻量可控 | **高**：单块连续字节足够打满 GPU Warp（线程束，32 个同步执行的并行硬件线程）突发传输 | **高**：16 Token 粒度对多轮对话与系统指令非常友好 |
| **太大（128 / 256）** | 明显增大（短请求浪费高） | 极小 | 极高 | **明显下降**：必须完整凑齐 256 个一字不差的 Token 才能命中 1 块 |

因此，vLLM 对标准 MHA/GQA 模型默认选定 **`block_size = 16`**（在 FlashMLA——专为 DeepSeek MLA 架构优化的分页注意力内核——等特定底层要求下会选用 64），在三个维度间取得最佳平衡。

### 2. 窥探手写 CUDA 内核：`reshape_and_cache_flash_kernel`

每一步前向计算算出新 Token 的 K 和 V 向量后，必须立刻把它们按 `slot_mapping` 散写（Scatter）到非连续的物理块池中。这个每层都要跑一遍的高频热路径，由 `csrc/cache_kernels.cu` 中的手写 CUDA 内核完成，内部暗藏三个教科书级的 GPU 优化细节：

1. **线程块映射（1 Block = 1 Token）**：启动 `num_tokens` 个 CUDA Thread Block（线程块，GPU 调度到单个 SM 上协同执行的一组线程），每个 Block 负责把 1 个 Token 的全部 `num_kv_heads × head_size` 个元素写入目标物理块，线程间完全无锁、全并行。
2. **Padding 哨兵（`slot_idx < 0` 直接返回）**：后面第 03 篇会讲到，为了命中静态录制的 CUDA Graph，引擎常常会把 13 个真实 Token 补齐（Pad）成 16 个送进 GPU。对于多出来的 3 个假 Token，vLLM 只需把它们的 `slot_mapping` 填为 **`-1`**——内核入口第一行就是 `if (slot_idx < 0) return;`，直接空转跳过，绝不污染任何真实物理块的 KV 数据！
3. **128-bit 向量化访存 + 在线 FP8 量化**：GPU 读取或写入 HBM 时，如果每个线程每次只写 2 字节（1 个 BF16），显存控制器效率极低。内核使用 `vectorize_with_alignment<VEC_SIZE>`（BF16 下 `VEC_SIZE = 8`，即单条指令读写 **16 字节 = 128-bit**），最大化合并内存事务（Coalesced Memory Access）；更妙的是，如果用户开启了 `--kv-cache-dtype fp8`，内核在搬运的**同一条寄存器流水线里顺手乘以缩放因子并转换为 FP8**，不增加任何额外的显存读写遍数！

### 3. 补齐另一半拼图：PagedAttention 的读路径（Read Path）

上面讲的是把新 KV **写进**物理块；而在真正算 Self-Attention 时，GPU 是怎么从离散的物理块里把整条历史 KV **高速读出来**的？
1. **传入二维块表与序列长度**：Worker 把形状为 `[num_reqs, max_blocks_per_req]` 的二维整数张量 `block_table` 和一维 `seq_lens` 传给 FlashAttention / FlashInfer 分页内核；
2. **块级遍历与片上归约**：对每个请求，内核按逻辑块索引 `i = 0, 1, ..., ceil(seq_len / block_size) - 1` 查 `phys_id = block_table[req_id, i]`，定位到物理块 `kv_cache[phys_id]` 的起始显存地址，一次性将整块 16 个 Token 的 K 和 V 加载进 SM 片上 SRAM 做局部注意力得分计算，并通过 Online Softmax（在线分块归一化算法，无需把整条长序列的注意力矩阵写回 HBM 就能逐块合并结果）完成最终计算；
3. **为何“非连续”并不慢**：只有**跨块跳转**时指针才是不连续的，**每一个物理块内部的 16 个 Token 在 HBM 里依然 100% 物理连续**！只要 `block_size ≥ 16`，每个块内的数据宽度就足以让 GPU 线程束（Warp）触发高效的合并访存，因此查表读路径几乎没有额外带宽损失。

---

## 五、性能收益与适用边界

| 对比维度 | 传统连续 KV 预分配 | vLLM PagedAttention | SGLang RadixAttention | TensorRT-LLM Paged KV |
| :--- | :--- | :--- | :--- | :--- |
| 显存分配粒度 | 整条序列按最大长度预留 | 固定物理 Block（如 16 Token） | 分页显存 + 基数树索引 | 固定物理 Block |
| 有效显存利用率 | 极低（浪费 60%~80%） | **极高（浪费 < 4%）** | 极高（浪费 < 4%） | 极高（浪费 < 4%） |
| 跨请求共享 KV | 几乎无法共享，需整块拷贝 | V1 满块引用计数 + APC 零拷贝共享 | 原生支持任意前缀树节点共享 | 支持块级 KV 复用 |
| 异构/混合模型兼容 | 需各自定制独立显存池 | **V1 统一 Coordinator 共享单一物理块池**（Full/SWA/Mamba/MLA） | 侧重主流 Transformer 与 MLA | 侧重主流 Transformer |

- **真实性能收益**：把 KV 显存利用率提升 2×~4× 后，同一张 GPU 能同时承载的并发请求数（Batch Size）直接翻倍。结合第 00 篇的 Roofline 物理定律，在 Decode 显存带宽受限阶段把 Batch Size 翻倍，**系统端到端吞吐量通常能直接提升 2× 到 4×**，且在数学上与连续 Attention 完全等价（注：由于 GPU 浮点归约顺序随 Batch 组合略有差异，不同批次间未必逐比特一致）。
- **适用边界与代价**：
  - PagedAttention 引入了“查块表再寻址”的间接访问，因此底层依赖专门适配分页 KV 的高性能内核（FlashAttention 2/3、FlashInfer、FlashMLA，或 PyTorch 较新引入的 FlexAttention 可编程灵活注意力分页后端），而最基础的连续 `scaled_dot_product_attention` 无法直接读取离散块。
  - 如果业务场景永远是单并发（`Batch Size = 1`）且无共享前缀，分页显存带来的并发红利无从体现；它的真正威力在**中高并发在线服务、长上下文对话与多候选并行采样**中才会彻底释放。

显存墙拆掉了，GPU 终于能同时装下上百个并发请求。但紧接着第二个大坑立刻扑面而来：**这上百个长短不一、处于不同阶段的请求，每一步究竟该怎么调度上 GPU 计算，才能既把算力吃满，又不让在线用户卡顿？** 下一章我们拆解 vLLM V1 的心脏——**连续批处理、统一调度器与 Chunked Prefill**。
