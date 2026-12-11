# 05 张量并行 TP、PD 分离与选型对比：vLLM vs SGLang vs TensorRT-LLM

当你的业务模型长到 70B 甚至 671B（如 DeepSeek 满血版），一张 80 GB 的显卡连模型权重都装不下；或者当你的线上并发飙到数千 QPS，单机调度已经摸到硬件天花板时，推理系统就必须从单卡走向**多卡协同与跨机分布式**。

作为本系列的收官篇，我们把分布式推理最核心的两大架构——**张量并行**（TP）与 **PD 分离**（Prefill-Decode Disaggregation）讲透，最后给出一份客观、不吹不黑的 **vLLM vs SGLang vs TensorRT-LLM** 生产选型指南。

---

## 一、前置背景知识（零门槛）

### 1. 一张卡装不下，或者算得太慢怎么办？

把一个超大模型拆到多张 GPU 上跑，主要有三种经典切法，用一家大餐厅的后厨就能秒懂：

- **数据并行**（DP, Data Parallelism）：开 4 家一模一样的分店，每家店独立接待不同客人。适合小模型，横向扩吞吐最简单，完全不需要跨店通信。
- **流水线并行**（PP, Pipeline Parallelism）：把 80 层模型按楼层切开，卡 1 算第 1~20 层，传给卡 2 算 21~40 层，像工厂接力流水线。通信量小，但单个请求必须依次走完所有卡，无法降低单请求延迟，且容易产生流水线气泡。
- **张量并行**（TP, Tensor Parallelism）：把**每一层里面的大矩阵竖着/横着劈成 4 份**，4 张卡同时算同一层的不同切片，算完每一层立刻通过高速总线（NVLink）把结果汇总（AllReduce）再进下一层。

此外，对于混合专家模型（MoE，如 DeepSeek / Qwen3-MoE），还会用到 **专家并行**（EP, Expert Parallelism）：把几十上百个专家分散放到不同卡上，每个 Token 只路由去找激活的那几个专家算。

### 2. 为什么在线服务最终走向“PD 分离”？

还记得第 00 篇提到的“冰火两重天”吗？Prefill 是算力密集型，Decode 是显存带宽密集型。虽然第 02 篇的 Chunked Prefill 已经让它们在同一张卡上尽量和平共处，但在超大规模生产集群里，让两种性格截然相反的负载挤在同一批显卡上，依然存在根深蒂固的互相干扰：

- Prefill 节点渴望高算力、大 Batch 吞吐，甚至不需要太大显存；
- Decode 节点渴望超大显存带宽、稳如泰山的字间延迟（ITL），最怕被突如其来的长 Prompt 抢走算力。

于是行业演化出了 **PD 分离**（Prefill-Decode Disaggregation）：干脆把集群切成两组专职机器——**P 节点只管做 Prefill**，算完把生成的 KV Cache 通过高速网络（RDMA / InfiniBand / NVLink）直接传给 **D 节点，D 节点专心做 Decode 吐字**！

---

## 二、现有方案的痛点与竞品对比

### 分布式推理的两大痛点

1. **张量并行（TP）的通信税**：TP 每算完一个 Transformer 层就要做 2 次全卡同步通信（AllReduce）。在单机 8 卡内部，有高达 900 GB/s 的 NVLink 高速互联，TP 扩展效率极高；可一旦跨出单机走普通以太网，通信延迟瞬间爆炸，TP 性能会断崖式下跌。
2. **PD 分离的 KV 搬运代价**：把一条 32K 长度请求的几 GB KV Cache 从 P 节点传到 D 节点，如果走传统 TCP 网络，传输时间本身就会把省下来的延迟全部吃光！因此 PD 分离高度依赖 **NIXL / RDMA 零拷贝直传** 以及细粒度的逐层异步传输（算完第 1 层的 KV 就立刻在后台发走，不等最后一层算完）。

### 终极横向对比：vLLM vs SGLang vs TensorRT-LLM

在 2025~2026 年的生产落地中，绝大多数团队都在这三强之间做最终决策。把它们放在同一张表里，各自的强项与软肋一目了然：

| 对比维度 | vLLM（V1 架构） | SGLang | TensorRT-LLM |
| :--- | :--- | :--- | :--- |
| **核心优势** | 生态最全、工程稳健、V1 架构兼顾高吞吐与低开销 | 多轮 Agent / 复杂前缀复用与结构化生成极快 | NVIDIA 最新硬件（Hopper/Blackwell）极限单卡性能压榨 |
| **模型支持速度** | **第一梯队**（Dense / MoE / VLM / Mamba / 音频几乎当日适配） | 极快（核心聚焦 Llama / Qwen / DeepSeek 等主流大热门） | 较慢（需官方或社区针对 TRT 图算子做适配） |
| **前缀缓存机制** | 块级链式哈希 APC（O(1) 查表，简洁稳定） | RadixAttention 前缀树 + 缓存感知路由调度（复杂树状场景更优） | 块级 KV Cache Reuse |
| **结构化输出**（JSON/正则） | XGrammar / Guidance 异步掩码 | 压缩有限状态机 + Jump-Forward 跳跃解码（跳过固定语法字符） | XGrammar 集成 |
| **PD 分离与分布式** | 模块化 `KVConnector` 对接 NIXL / Mooncake / LMCache，支持 TP/PP/DP/EP | 原生深度支持 PD 分离与大规模 DeepSeek EP/DP 部署 | 深度绑定 NVIDIA Dynamo / TensorRT 分布式生态 |
| **运维与定制门槛** | **最低**（标准 Python/PyTorch 栈，社区资料与排障最丰富） | 较低（代码精炼干净，迭代极其激进） | **较高**（C++ 与引擎构建周期长，排障门槛高） |

---

## 三、核心设计原理与架构权衡

### 1. 张量并行（TP）的数据流直觉

假设一台 4 卡服务器跑一个 70B 模型（TP=4），vLLM V1 的 `MultiprocExecutor` 会起 4 个独立的 GPU Worker 进程，每张卡只存 **1/4 的权重** 和 **1/4 的注意力头**（KV Cache 也跟着均分 4 份）：

```text
  [EngineCore 调度器] ── 通过共享队列广播同一份轻量增量调度指令 ──┐
                                                                │
       ┌──────────────┬──────────────┬──────────────┐           │
       ▼              ▼              ▼              ▼           │
  [GPU 0 Worker] [GPU 1 Worker] [GPU 2 Worker] [GPU 3 Worker] ◄─┘
  权重 1/4       权重 1/4       权重 1/4       权重 1/4
  KV 缓存 1/4    KV 缓存 1/4    KV 缓存 1/4    KV 缓存 1/4
       │              │              │              │
       └══════════════╧══ NVLink AllReduce 汇总 ════╧═══════════┘
                      (每层同步一次，对外表现如同一张超大显卡)
```

这样既突破了单卡显存容量上限，又把 4 张卡的**显存带宽叠加了近 4 倍**，因此单条请求的 Decode 吐字速度（ITL）也能显著变快！

### 2. PD 分离（Prefill-Decode Disaggregation）集群架构

在 vLLM V1 中，PD 分离通过可插拔的 **`KVConnector`** 抽象实现，让调度与传输解耦：

```text
  用户请求 ──► [路由网关 Router]
                    │
                    ▼ 1. 先送去算力集群做 Prefill
             [P 节点集群 (Prefill Pool)] ── 专注吃满算力，压低 TTFT
                    │
                    │ 2. 通过 KVConnector (NIXL / RDMA) 异步直传 KV Cache
                    ▼
             [D 节点集群 (Decode Pool)]  ── 专注高并发吐字，ITL 稳如直线
                    │
                    ▼ 3. 流式返回 Token 给用户
```

### 3. 核心架构权衡：分布式里的取舍铁律

- **TP vs DP**（延迟 vs 吞吐）：如果单卡已经能装下模型，**宁可跑 4 个独立实例（DP=4）也不要盲目开 TP=4**。因为 TP 有通信税，DP=4 的总吞吐几乎永远高于 TP=4；只有当单卡装不下模型，或者业务对单请求 TTFT/ITL 延迟有极端要求时，才用 TP 换延迟。
- **PD 分离 vs 同卡 Chunked Prefill**：PD 分离不是银弹！在中小规模集群（如只有几台机器）或短 Prompt 居多的业务里，PD 分离不仅引入了跨机 RDMA 网络复杂度和 P/D 配比调优负担，如果 P 节点闲着、D 节点忙死还会造成显存和算力失衡。它真正大放异彩的舞台，是**超长上下文（>16K）、大流量高 SLA 的生产集群**，可以通过独立扩缩容 P 池与 D 池，同时把 TTFT 和 ITL 压到极致。

---

## 四、性能收益与适用边界（实用选型决策树）

如果你明天就要为公司选型 LLM 推理引擎，可以直接按下面三条经验拍板：

1. **优先选 vLLM**（V1）：
   - 你的平台需要托管多种开源模型（文本、视觉多模态 VLM、音频、MoE 甚至 Mamba 混合架构），追求新模型第一时间上线；
   - 团队看重社区成熟度、稳定性、清晰的模块化扩展（如自定义量化、自定义 KV 连接器），不想被单一硬件或黑盒编译绑定。
2. **优先选 SGLang**：
   - 你的核心场景是高密度多轮 Agent、复杂分支采样、大段公共前缀复用，或者重度依赖严格 JSON Schema 结构化输出；
   - 团队聚焦在 Llama / Qwen / DeepSeek 等少数顶流模型上，愿意跟进高频迭代以换取极致的端到端延迟与吞吐。
3. **优先选 TensorRT-LLM**：
   - 你有海量单一固定模型的长期稳定流量（如每天数亿次调用），且全部跑在最新一代 NVIDIA 旗舰卡上；
   - 团队有充足的底层 C++/CUDA 工程人力，愿意投入编译与调优成本，只为把最后 10%~20% 的单卡硬件红利榨干。

---

## 五、下一步看源码

到这里，你已经完整掌握了现代 LLM 推理引擎从单卡显存、批处理调度、零开销引擎到分布式集群的全部核心原理。如果你想继续深入源码，验证 TP/PP/DP/EP 通信组、`KVConnector` 与 PD 分离，以及 vLLM 与 SGLang 的源码级逐项对决，请阅读源码导读：[05-distributed-parallelism-speculative-and-disagg.md](../study-guide/05-distributed-parallelism-speculative-and-disagg.md) 与 [06-vllm-vs-sglang-tradeoffs-and-lessons.md](../study-guide/06-vllm-vs-sglang-tradeoffs-and-lessons.md)。
