# 05 分布式并行、PD 分离与引擎终极选型：从多卡协同到超大规模推理集群

当你的模型膨胀到 70B（BF16 权重 140 GB）甚至 DeepSeek-V3/R1 这样的 671B 巨无霸，单张 80 GB GPU 连权重都塞不下；或者当线上流量飙到数千 QPS、动辄涌入 64K~128K 超长文档，单机 Chunked Prefill 已经摸到延迟与吞吐的物理天花板时，推理系统就必须从单卡迈向**多卡协同与跨机分布式集群**。

本章将彻底讲透现代 LLM 分布式推理的五大并行维度（TP / PP / DP / EP / CP）、超大规模集群的终极形态 **PD 分离（Prefill-Decode Disaggregation）**，并把 **vLLM V1、SGLang、TensorRT-LLM** 放在同一台显微镜下做一次客观、硬核的架构对决与生产选型指南。

---

## 一、多维分布式并行全景：把一个巨无霸拆到多张卡

在 vLLM 底层（`vllm/distributed/parallel_state.py`），系统通过 **`GroupCoordinator`** 抽象维护着多套彼此正交的通信进程组（`tp_group`、`pp_group`、`dp_group`、`ep_group`、`etp_group` 专家张量并行组、`dcp_group`/`pcp_group`、`eplb_group` 专家负载均衡组），让工程师像搭乐高一样按硬件拓扑和模型结构自由组合。

先用一张总览表建立全局坐标：

| 并行维度 | 全称与核心切分方式 | 主要通信原语 | 适用场景与核心权衡 |
| :--- | :--- | :--- | :--- |
| **TP** | 张量并行（Tensor Parallelism）：单层大矩阵按列/行切分 | 每层 **2 次 AllReduce**（强依赖机内 NVLink，即 NVIDIA GPU 间专有超高速直连总线） | 单机 2/4/8 卡突破显存墙、**叠加显存带宽压低单请求延迟（TPOT）** |
| **PP** | 流水线并行（Pipeline Parallelism）：按 Transformer 层数分段 | 点对点 **Send / Recv**（微批流水） | 跨机部署超大模型，通信量极小，但不降单请求延迟且有流水气泡 |
| **DP** | 数据并行（Data Parallelism）：起多个独立副本分摊流量 | 独立（MoE 场景可与 EP 协同） | 扩展系统总吞吐最高效，**单卡装得下时优先 DP 而非 TP** |
| **EP** | 专家并行（Expert Parallelism）：把 MoE 几十上百个专家分散到各卡 | **All-to-All**（按路由动态分发与回收 Token） | DeepSeek / Qwen-MoE 等超大 MoE 必备：保持单个专家权重完整、汇聚大 Batch 提升 GEMM 效率 |
| **DCP / PCP** | 解码/预填充上下文并行（Decode / Prefill Context Parallelism）：按序列长度切分 KV | **DCP：TP 组内切分 KV + AllGather（全收集）Q + LSE（对数求和指数）合并**；PCP：跨卡合并 | 解决超长上下文（128K~1M）及 **MLA+TP 下 KV 冗余复制**问题 |

下面把最关键的四大并行机制拆开讲透。

---

## 二、张量并行（TP）：每层 2 次 AllReduce 的数学魔法

很多人知道 TP 是“把矩阵劈成几份放到多卡算”，却不清楚具体怎么劈才能既不破坏数学等价性、又把通信压到最少。

vLLM 沿用了经典的 **Megatron-LM**（NVIDIA 提出的大规模 Transformer 并行框架）**列切分 + 行切分（ColumnParallel + RowParallel）** 配对设计。拿 Transformer 里占权重最大的 FFN（多层感知机）举个直观例子：

- **第一层线性投影（Up / Gate 投影）做列切分（ColumnParallelLinear）**：
  把大权重矩阵 `W_1` 竖着劈成 4 份（`W_1a, W_1b, W_1c, W_1d`），每张卡都拿到完整的输入向量 `X`，各自独立算出输出向量的 1/4，接着直接做逐元素的激活函数（如 SiLU，平滑非线性激活函数）——**全程零通信！**
- **第二层线性投影（Down 投影）做行切分（RowParallelLinear）**：
  把大权重矩阵 `W_2` 横着劈成 4 份，每张卡用自己手里那 1/4 的激活值乘以自己那 1/4 的 `W_2`，得到一个完整维度但只含部分求和结果的局部输出向量；
- **只需 1 次 AllReduce 汇总**：4 张卡通过高速总线执行一次 **NCCL AllReduce（求和并广播）**，把 4 份局部结果相加，每张卡立刻拿到 100% 完整的最终输出，准备进入下一层！

```text
  [EngineCore 调度器] ── 广播同一份轻量增量 SchedulerOutput ──┐
                                                              │
     ┌────────────┬────────────┬────────────┐                 │
     ▼            ▼            ▼            ▼                 │
  [GPU 0]      [GPU 1]      [GPU 2]      [GPU 3]   ◄──────────┘
  1/4 权重     1/4 权重     1/4 权重     1/4 权重
  1/4 KV 头    1/4 KV 头    1/4 KV 头    1/4 KV 头
  Col+Row 并行 Col+Row 并行 Col+Row 并行 Col+Row 并行
     │            │            │            │
     └════════════╧════════════╧════════════┘
        ▲ NVLink AllReduce (每层仅 2 次: O 投影后 + Down 投影后)
```

在 Attention 模块里也是完全对称的套路：Q/K/V 投影按**注意力头（Head）**做列切分（每张卡只存 `num_kv_heads / TP` 个 KV 头和对应的 KV Cache，独立算完自己那几个头的 Attention），O 投影做行切分，最后做 1 次 AllReduce。因此**整个 Transformer 每一层只需要 2 次 AllReduce**！

### TP 的三大工程铁律与隐藏坑

1. **为什么 TP 几乎只限单机 NVLink 内部？**
   一个 80 层的 70B 模型每吐 1 个字就要做 `80 × 2 = 160` 次全局同步 AllReduce！在单机 8 卡 H100 服务器里，卡间有高达 **900 GB/s** 双向带宽、微秒级延迟的 **NVLink**，160 次 AllReduce 总通信税仅需 2~4 毫秒；可一旦跨出单机走普通以太网甚至跨 PCIe 拓扑，单次同步延迟暴涨十倍，160 次叠加直接把 TP 性能砸穿地板！
2. **GQA 的 KV 头数整除红线**：
   Llama-3-70B 只有 **8 个 KV 头（`num_kv_heads = 8`）**。当你开 `TP = 4` 或 `TP = 8` 时，每张卡分到 2 个或 1 个 KV 头，显存完美均分；但如果你强行跨机开 `TP = 16`，KV 头已经没法再切分了，只能被迫把 1 个 KV 头复制到两张卡上，造成显存冗余！
3. **TP vs DP 黄金法则（延迟 vs 吞吐）**：
   如果单张卡已经能完整装下模型并留出充足 KV Cache 空间（例如 8B 模型跑在 4×H100 上），**宁可跑 4 个独立实例（DP = 4），也千万不要盲目开 TP = 4！** 因为 TP 有通信税和同步等待，DP = 4 的系统总吞吐通常显著高于 TP = 4；只有当**单卡装不下模型**，或者业务对**单请求极端低延迟（TTFT / TPOT）**有硬性要求、愿意牺牲总吞吐来叠加 4 卡显存带宽时，才使用 TP。
   （顺带一提：机内 NVLink / P2P，即 GPU 间不经 CPU 内存直接互访的 Peer-to-Peer 环境下，vLLM 针对小消息默认启用手写 **Custom AllReduce** 内核以压低延迟；若跨不支持 P2P 的 PCIe 拓扑出现异常，可通过 `--disable-custom-all-reduce` 回退到标准 NCCL。）

---

## 三、流水线并行（PP）、专家并行（EP）与上下文并行（DCP/PCP）

### 1. 流水线并行（PP）与多机启动方式

当模型实在太大（比如 405B 权重在 BF16 下高达 810 GB），单机 8×80GB（640 GB）装不下，必须跨两台 8 卡机器（16 卡）部署时，最优组合通常是 **机内 TP = 8 + 跨机 PP = 2**（多机部署可通过 `--distributed-executor-backend ray` 借助 Ray 分布式框架，或原生多节点 `mp` + `--nnodes` / `--node-rank` 启动）：
- 机器 A 负责第 1~63 层，机器 B 负责第 64~126 层；
- 跨机之间每一步只需要用点对点 **Send / Recv** 发送一次隐藏层激活张量（体积仅几 MB），通信量比跨机 TP 小两个数量级！
- 为了填满两台机器的流水线避免其中一台干等，vLLM V1 的 `EngineCore` 通过 `step_with_batch_queue` 维持 `max_concurrent_batches = pp_size` 个在途微批（Micro-batches），并由 `AsyncScheduler` 配合 **`decode_stagger = pp_size`** 让同一请求的相邻两次 Decode 交错 `pp_size` 步，最大化隐藏跨机传输延迟。

### 2. 超大 MoE 模型的黄金架构：DP Attention + 专家并行（EP）

对于 **DeepSeek-V3 / R1（671B 总参数、每层 256 个路由专家，每次激活 8 个路由专家 + 1 个共享专家 + MLA 注意力）** 这样的现代超大 MoE 模型，传统纯 TP 架构会撞上两堵致命死墙：

1. **MLA + TP = 巨大的 KV 显存浪费**：
   前面第 00 篇讲过，MLA 把所有注意力头的 K、V 压缩成了一份**所有头共享的低维潜向量**（576 维）。如果你对 MLA 做 `TP = 8`，因为潜向量没法按头切分，8 张卡被迫**完整复制 8 份一模一样的 KV Cache**，瞬间白白浪费 7/8 的 KV 显存！（注：除了下面的 DP+EP，也可以通过下文介绍的 **DCP 上下文并行**来缓解纯 TP 下的 MLA KV 复制问题。）
2. **MoE 权重切碎导致算子效率暴跌**：
   如果把 256 个小专家的权重矩阵全部再按 TP 切 8 刀，每个矩阵变得极小，GPU 矩阵乘法效率惨不忍睹。

于是行业与 vLLM V1 共同确立了大规模 MoE 推理的主流范式——**Attention 层做 DP + MoE 层做 EP（DP Attention + Expert Parallelism）**：

```text
  [Attention 层：Data Parallelism (DP=8)]
  卡 0 算请求组 A    卡 1 算请求组 B   ...   卡 7 算请求组 H
  (每卡独立存 MLA KV Cache，零重复复制！有效 KV 容量大幅提升！)
          │                 │                       │
          ▼═════ All-to-All 路由分发 (按门控发往专家卡) ═════▼
  [MoE 层：Expert Parallelism (EP=8)]
  卡 0 存专家 0..31  卡 1 存专家 32..63 ...   卡 7 存专家 224..255
  (每卡存完整局部专家，汇聚 8 卡大 Batch 做高效密集 GEMM！)
          │                 │                       │
          ▼═════ All-to-All 回收结果 (发回原 DP 卡) ═════════▼
```

在工程落地上，vLLM V1 的 DP+EP 还有四项关键机制：
- **自动推导并行度**：开启 `--enable-expert-parallel` 后，系统自动按 `ep_size = tp_size × dp_size` 组建 `ep_group`，无需单独传 EP 大小；
- **锁步波次（Lockstep Waves）**：所有 DP 副本在 MoE 层必须同步执行 All-to-All，由 DP Coordinator 协调步调，即使某张卡暂时空闲也会跑一个轻量 Dummy Batch 配合同步；
- **高性能 All-to-All 后端与双批重叠**：通过 `VLLM_ALL2ALL_BACKEND` 可选用 DeepEP（DeepSeek 开源的 MoE 高性能通信库，支持高吞吐/低延迟双模式）或 pplx（Perplexity 开源的低延迟 MoE 通信内核）等定制后端，并可配合 `--enable-dbo`（Dual-Batch Overlap，双批重叠）把 All-to-All 通信与计算藏在同一时间窗口内；
- **动态专家负载均衡（EPLB，Expert Parallelism Load Balancing，`--enable-eplb`）**：通过 `eplb_group` 定期统计各专家热度，利用冗余专家副本动态重排映射，削平热门专家导致的单卡长尾毛刺。

### 3. 上下文并行（DCP / PCP）

在 vLLM V1 中，**DCP（Decode Context Parallelism，`--decode-context-parallel-size`）** 并非简单的 Ring Attention（各卡按环状拓扑轮流传递 KV 分片的经典长上下文并行算法），而是在 **TP 进程组内部按序列长度切分 KV Cache**（要求 `dcp_size` 整除 `tp_size`）：Decode 时跨卡 AllGather Query 向量，各卡用自己那一段 KV 算局部注意力，再通过 Log-Sum-Exp（LSE）修正精确合并结果。
- 这不仅能分摊 128K~1M 超长上下文的单请求 KV 显存，更是**在纯 TP 部署 DeepSeek MLA 模型时避免 8 份 KV 冗余复制的重要替代方案**！

---

## 四、PD 分离（Prefill-Decode Disaggregation）：超大规模集群的终极解耦

第 02 篇我们夸过 Chunked Prefill 是“单机同卡混排的艺术”。但为什么 DeepSeek、Moonshot（Mooncake）、字节、阿里等超大规模推理集群，最终依然纷纷走向了 **PD 分离**？

### 1. 同卡混排的物理天花板

即便做了 Chunked Prefill，只要 Prefill 和 Decode 还在同一张 GPU 上抢资源，就存在三组无法调和的底层矛盾：
1. **SLA 互相干扰**：当一个 64K 超长 Prompt 进来时，哪怕每次只切 2048 Token，它也会连续 32 步把同卡上所有在线 Decode 用户的单步耗时从 18 ms 拉高到 45 ms——用户明显感觉吐字变慢了一倍多！
2. **并行策略最优解冲突**：Prefill（算力密集）往往希望较小的并行度（如 TP=4）以减少通信税、压低 TTFT；而 Decode（带宽与显存密集）为了塞进大 Batch 往往希望更大的集群（如 DP=16 + EP=16）来分摊权重搬运。混跑在一批机器上只能被迫妥协折中。
3. **异构硬件无法物尽其用**：高算力卡（如 H100/B200）最适合做 Prefill，而高显存容量/性价比卡（如 H20 / H200）最适合扛大 Batch Decode；同卡混跑无法独立配比扩缩容。

### 2. PD 分离架构与 vLLM V1 的 `KVConnectorBase_V1`

**PD 分离**的做法干脆利落：把推理集群切分成两个专职池——**P 节点池（Prefill Pool）** 专心吃满算力压低 TTFT，**D 节点池（Decode Pool）** 专心扛高并发吐字保住稳如直线的 ITL！

```text
  用户请求 ──► [路由网关 Router (KV-Aware)]
                    │
                    ▼ 1. P 节点以 max_tokens=1 算完 Prompt KV
              [P 节点集群 (Prefill Pool)]
                    │
                    │ 2. 通过 KVConnector (GPUDirect RDMA/NVLink)
                    │    将 KV 传输至 D 节点显存并交换块元数据
                    ▼
              [D 节点集群 (Decode Pool)] ◄─ 3. 接管后丝滑连续 Decode
                    │
                    ▼ 4. 流式返回用户（零 Prefill 干扰，ITL 极稳）
```

### 3. 跨机 KV 传输的网络账本与 `KVConnectorBase_V1` 两种传输模型

PD 分离成败的唯一生死线在于：**把几 GB 的 KV Cache 从 P 节点传到 D 节点，传输本身会不会太慢？**

我们来算一笔精确的网络账（单位统一按 1024 进制 GiB 与网络十进制 GB/s 换算）：
- 一条 16K Token 的 Llama-3-70B 请求，KV Cache 总量为 `16,384 × 320 KB = 5.0 GiB（5.37 GB）`；
- 如果走普通 **25 Gbps 以太网 TCP**（有效带宽 ~2.5 GB/s）：光传输就要 **~2.1 秒**！彻底不可用；
- 如果走 **400 Gbps InfiniBand（超算级超低延迟高速网络）/ RoCE（RDMA over Converged Ethernet，基于以太网的 RDMA）**（有效 GPUDirect RDMA 带宽——即网卡绕过 CPU 直接读写 GPU 显存的零拷贝传输带宽——约 ~45 GB/s）：
  - 若共享 **单张 400G 网卡**：传输 5.37 GB 需约 **~119 ms**；
  - 若 P/D 均跑 4 卡 TP 且 **每张 GPU 配 1 张独立 400G 网卡**（每卡仅传自己那 1/4 分片即 1.25 GiB ≈ 1.34 GB）：并行传输耗时骤降至 **~30 ms**！而如果换用 DeepSeek-V3 MLA（16K KV 仅 ~1.1 GB），传输更是仅需十余毫秒！

在 vLLM V1 中，通过 **`--kv-transfer-config`**（如 `{"kv_connector":"NixlConnector","kv_role":"kv_both"}`）挂载的 **`KVConnectorBase_V1`** 支持两种截然不同的异步传输模型：
1. **请求级异步拉取 / 推送（NIXL 主力模式）**：
   - 以 `NixlConnector`（底层包含 `NixlPullConnector` RDMA READ 拉取与 `NixlPushConnector` RDMA WRITE 推送）为代表：P 节点以 `max_tokens = 1` 算完整个 Prefill 并暂留物理块，通过 `kv_transfer_params` 把块元数据交由路由代理（如 llm-d / vllm-router）转给 D 节点；
   - D 节点将请求置于 `WAITING_FOR_REMOTE_KVS` 状态，发起整条请求的 GPUDirect RDMA 零拷贝拉取——**传输延迟靠同卡上其他正在 Decode 的请求自然隐藏**！拉取完成后，D 节点仅需重算末尾未满半块即可丝滑接管生成（若偶发跨机传输失败，D 节点也能安全回退到全量重算）；此外 `NixlBaseConnector` 通过 `SupportsHMA` 原生兼容 Mamba + Full Attention 混合模型，且支持 P/D 异构 TP 并行度。
2. **逐层异步流水线搬运（Layerwise Pipeline）**：
   - `KVConnectorBase_V1` 还暴露了细粒度逐层钩子 **`save_kv_layer()`** 与 **`wait_for_layer_load(layer_name)`**——被 **LMCache（Layerwise 模式）** 与 **P2P-NCCL** 等连接器使用：算完第 `k` 层立刻异步写出、算第 `k` 层前只需等该层拉取就位，把传输彻底藏在层间计算阴影里。

三大主流连接器定位一目了然：**NIXL** 专攻点对点 GPUDirect RDMA 零拷贝直传；**Mooncake** 主打以 KV 为中心的跨节点 DRAM（主机内存）/ SSD（固态硬盘）分布式缓存池；**LMCache** 主打 GPU→CPU→NVMe（高速固态硬盘）→远端的多级分级卸载与长文档复用。而外层网关（如 llm-d / Dynamo / vllm-router）通过订阅 vLLM 的 **`--kv-events-config`** 实时缓存事件流，即可实现全局感知的 **KV-Aware 路由**。

### 4. PD 节点配比估算与适用边界（什么时候千万别上？）

在真实 PD 分离集群规划中，**P 节点数与 D 节点数的配比（P:D Ratio）**完全取决于业务的**输入/输出长度比（Input/Output Token Ratio）**：
- **长输入、短输出场景**（如 16K 文档总结输出 300 字，输入输出比 50:1）：算力全烧在 Prefill 上，典型配比往往是 **2P : 1D** 甚至 **3P : 1D**；
- **短输入、超长思考输出场景**（如 DeepSeek-R1 写代码或解奥数题，输入 500 字思考加回答输出 8,000 字，输入输出比 1:16）：负载重度压在 Decode 池，典型配比会反转成 **1P : 3D** 甚至 **1P : 4D**。

也正因如此，PD 分离绝不是中小团队的默认选项：
- 如果你的集群只有 1~2 台机器、没有高速 InfiniBand / RoCE RDMA 网络、或者业务以短 Prompt（< 2K Token）为主，强上 PD 分离只会引入复杂的跨机路由与 P/D 节点配比失衡（白天长文档多 P 池爆满 D 池闲死，晚上短问长答多 D 池爆满 P 池闲死），**单机开启 Chunked Prefill + APC 远比 PD 分离简单高效得多**！
- 只有在**多机 RDMA 集群 + 中长上下文（> 8K~16K）+ 严苛的双重延迟 SLA（同时卡死 TTFT 和 P99 ITL）** 场景下，PD 分离才能释放出碾压级的成本与体验优势。

---

## 五、终极横向对决：vLLM V1 vs SGLang vs TensorRT-LLM

在 2025~2026 年的工业界落地中，绝大多数架构师的最终选型都在这三强之间拍板。结合前五章剖析的底层原理，我们从六个核心维度做一次不吹不黑的硬核对比：

| 对比维度 | vLLM（V1 架构） | SGLang | TensorRT-LLM (1.0+) |
| :--- | :--- | :--- | :--- |
| **前缀缓存** | 块级链式哈希 **APC**（单块 O(1)，易兼容混合架构与外部 KV 事件） | **RadixAttention 基数树** + LPM 最长前缀优先重排 | 块级 KV Cache Reuse |
| **调度与运行时** | 统一 Token 追赶 + `AsyncScheduler` + ZMQ 多进程持久化 Batch | 多进程隔离 + Zero-Overhead Batch Scheduler | **默认 PyTorch 后端 (`PyExecutor`)** + 可选传统 C++ TRT 引擎 |
| **结构化输出** | `StructuredOutputManager` 异步编译 XGrammar/Guidance（语法约束引擎）+ 并行算 Bitmask（合法词位掩码）+ 集成 `ReasoningParser` | 压缩 FSM + **Jump-Forward Decoding**（跳过固定 JSON 骨架）+ XGrammar | XGrammar 集成 |
| **图编译与算子** | `torch.compile` + **Piecewise & Full 双模 CUDA Graph** | `torch.compile` + 静态 Decode 与 Piecewise CUDA Graph + FlashInfer | PyTorch CUDA Graph + 可选传统 TRT 编译期整图融合 |
| **分布式与 PD** | 正交 `GroupCoordinator`（TP/PP/DP/EP/CP）+ `KVConnector`（NIXL/Mooncake/LMCache） | 深度支持大规模 DeepSeek DP+EP 与 PD 分离，迭代激进 | 深度绑定 NVIDIA Dynamo / TensorRT 生态 |
| **模型与硬件生态** | **行业事实标准**：Dense/MoE/VLM/Mamba 当日适配；NVIDIA/AMD/TPU（Google 张量处理器）/XPU（Intel GPU）/CPU | 聚焦顶流模型（DeepSeek/Llama/Qwen），已扩展至 NVIDIA/AMD/Ascend（昇腾 NPU）/Intel | 仅限 NVIDIA GPU，旗舰新卡（Hopper/Blackwell）极限压榨强 |

### 实用选型决策树（三句话拍板）

1. **优先选 vLLM（V1）**：
   - 你需要搭建公司级通用大模型服务平台，同时托管文本、视觉多模态（VLM）、MoE 甚至 Mamba 混合架构，要求新开源模型**发布当日即可上线**；
   - 团队看重代码模块化扩展（自定义量化、自定义 KV 连接器、思考模型结构化输出）、社区稳定性以及多硬件兼容能力。
2. **优先选 SGLang**：
   - 你的核心业务高度聚焦在少数顶流模型（如 DeepSeek-V3/R1、Qwen、Llama）上的**高密度多轮 Agent、复杂树状分支采样、重度固定模板 JSON 结构化输出**；
   - 团队愿意紧跟高频社区迭代，以换取在特定场景下极致的端到端延迟与缓存命中率。
3. **优先选 TensorRT-LLM**：
   - 你有海量单一固定模型的长期稳定流量（每天数亿次请求），全部运行在最新一代 NVIDIA Hopper / Blackwell 旗舰卡上，且深度融入 NVIDIA Dynamo 生态；
   - 虽然 TRT-LLM 1.0 起已切换为更易用的 PyTorch 默认后端大幅降低了上手门槛，但在需要极致压榨最后 10%~15% 单卡性能或定制底层算子时，仍建议配备熟悉 NVIDIA 生态的专职工程师。

---

## 六、提炼给所有系统工程师的 6 条通用架构铁律

通览 vLLM V1 从单卡到集群的完整架构，即便你明天回去写的不是大模型引擎，而是数据库、分布式缓存、搜索引擎或实时网关，下面这 6 条反复闪耀的系统工程铁律也同样历久弥新：

1. **彻底隔离控制面与数据面，保护热路径免受语言运行时拖累**
   Python 的 GIL 和循环 GC 在毫秒级延迟下都是致命伤。把 HTTP 和字符串赶进 `AsyncLLM`，在 `BlockHashToBlockMap` 中用纯 `int` 加 `gc_untrack({})` 避开 GC 停顿，才能守住微秒级的调度确定性。
2. **用持久化状态 + 增量 Diff 取代全量同步**
   高频 IPC 链路切忌每步序列化不变的大对象。Worker 常驻 `RequestState` 与静态 `InputBuffers`，每步只传 `CachedRequestData` 增量块号，是所有高性能分布式系统的共同法宝。
3. **一切皆可重叠（Overlap Everything）**
   CPU 调度与 GPU 执行重叠（`AsyncScheduler`）、Grammar 位掩码与 Transformer 前向重叠、RDMA 逐层 KV 搬运与层间计算重叠（`save_kv_layer` / `wait_for_layer_load`）。只要关键路径上有两种独立硬件资源，就绝不让它们串行干等。
4. **寻找更本质的统一抽象，消灭状态机爆炸**
   删掉 Prefill/Decode 阶段分裂，统一成“让 `num_computed_tokens` 追上目标长度”，一次概念降维同时收编了 Chunked Prefill、APC、投机解码与抢占重算。好抽象永远是减少概念，而不是堆砌分支。
5. **用经典计算机系统思想降维打击新领域**
   PagedAttention 是虚拟内存分页，Chunked Prefill 是时间片轮转，投机解码是 CPU 分支预测，PD 分离是存算与读写分离。硬件在变，操作系统与体系结构的第一性原理从未过时。
6. **把动态性隔离在局部，把静态性留给编译器和硬件**
   Piecewise CUDA Graph 不强求把动态的 Attention 硬塞进静态图，而是精准切出边界——静态算子享受整段融合与零 Launch 开销，动态算子保持灵活。这与 JIT（Just-In-Time，即时编译）编译器的热路径特化异曲同工。

原理和架构已经全部打通。最后一章，我们把书本合上、打开生产终端——用最硬核的**显存/吞吐定量估算公式、vLLM V1 核心 CLI 参数调优矩阵、Prometheus 故障排障手册和 Top 10 深度工程 FAQ**，帮你把今天学到的一切真正变成线上稳如泰山的战斗力！
