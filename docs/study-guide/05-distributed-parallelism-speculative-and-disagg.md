# 第 5 章：分布式并行、投机解码与 PD 分离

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
