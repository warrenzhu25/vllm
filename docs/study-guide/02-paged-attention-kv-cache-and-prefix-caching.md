# 第 2 章：PagedAttention、KV Cache 管理与自动前缀缓存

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
