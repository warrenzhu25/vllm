# vLLM V1 原理与架构设计（完整单页版）

> 本文件由分章原理博客自动汇总，适合在 GitHub 浏览器中一页到底连续阅读。需要离线或 Kindle 阅读可下载 [vllm-blog-zh-CN.epub](vllm-blog-zh-CN.epub)；理解原理后可继续阅读 [源码导读系列](../study-guide/README.md)。

## 目录

- [vLLM V1 原理与架构设计：从零吃透大模型推理引擎的底层机制与生产实战](#part-0)
- [00 为什么需要 vLLM：大模型推理的硬件物理定律、显存墙与推理引擎格局](#part-1)
- [01 PagedAttention 与 KV Cache 块池管理：把操作系统虚拟内存分页搬进 GPU 显存](#part-2)
- [02 连续批处理与分块 Prefill：vLLM V1 统一 Token 预算调度器全解](#part-3)
- [03 vLLM V1 架构重写：多进程隔离、持久化 Batch、零开销异步循环与分段 CUDA Graph](#part-4)
- [04 自动前缀缓存 APC 与投机解码：砍掉重复计算，打破显存带宽物理封印](#part-5)
- [05 分布式并行、PD 分离与引擎终极选型：从多卡协同到超大规模推理集群](#part-6)
- [06 生产调优、容量估算、故障排障与 Top 10 深度 FAQ](#part-7)
- [术语表与速查手册（Glossary）](#part-8)

---

<a id="part-0"></a>

## vLLM V1 原理与架构设计：从零吃透大模型推理引擎的底层机制与生产实战

> 一本面向软件工程师的独立完整技术专著。不需要懂 CUDA（NVIDIA GPU 的并行计算编程平台）编程，不需要背诵深度学习论文公式，也无需翻阅几万行源码——只靠通读本书，就能从 GPU 硬件物理定律出发，彻底掌握 vLLM V1 的显存分页、统一调度、零开销多进程引擎、前缀缓存、投机解码、分布式集群与生产调优排障。

---

## 为什么要读这本书？

如果你曾经把一个开源大模型（如 Llama-3、Qwen 或 DeepSeek）部署到 GPU 服务器上，大概率撞见过这些反直觉的线上现象：

- 明明模型权重只占了 16 GB 显存，80 GB 的 H100/A100 显卡却连几十个并发都扛不住，动不动就显存溢出（OOM，Out Of Memory）。
- 明明 GPU 算力高达上千 TFLOPS（每秒万亿次浮点运算，衡量 GPU 峰值计算能力的单位），看监控却发现生成文字时算力利用率不到 20%，像一台开着超跑引擎却在早高峰堵死的车。
- 同样问一句“你好”，平时 20 毫秒吐一个字丝滑如水，突然某次屏幕卡死两秒——仅仅因为隔壁刚插进来一篇万字长文。
- 明明开了前缀缓存、上了 4 卡并行，命中率却只有 0%，吞吐反而比单卡更低。

本书不拿“请自行去翻源码”敷衍读者，而是把操作系统虚拟内存、CPU 时间片与分支预测、GPU Roofline 模型（屋顶线模型，用来判断程序受算力还是显存带宽限制的分析工具，详见第 00 篇）等所有工程师都听得懂的第一性原理，和 vLLM V1 真实的内部架构（`AsyncLLM`、`EngineCoreProc`、ZMQ 跨进程消息队列 + `msgspec` 高性能二进制序列化、`Scheduler` / `AsyncScheduler` 调度器、`KVCacheManager`、`BlockPool`、持久化 `InputBuffers`、Piecewise CUDA Graph 分段计算图、`KVConnectorBase_V1`）直接讲透，并配齐生产容量计算公式、CLI（Command-Line Interface，命令行）参数矩阵与排障剧本。

---

## 全书阅读路线图（7 篇正文 + 术语速查）

| 章节 | 文件 | 核心主题 | 你将彻底搞懂的问题 |
| :--- | :--- | :--- | :--- |
| 第 00 篇 | [00-why-vllm.md](00-why-vllm.md) | 硬件物理定律与引擎格局 | Transformer 自回归“冰火两重天”、MHA/GQA/MLA 精确 KV 显存账、GPU Roofline 拐点（295 FLOPs/Byte）、为何重写 V1 架构 |
| 第 01 篇 | [01-paged-attention-and-kv-cache.md](01-paged-attention-and-kv-cache.md) | PagedAttention 与 KV 块池 | OS 虚拟内存分页映射、`slot_mapping` 与启动摸底、`BlockPool` 侵入式双向链表与 V1 满块共享、混合模型协调器（SWA/Mamba/MLA）与 128-bit 写入内核 |
| 第 02 篇 | [02-continuous-batching-and-chunked-prefill.md](02-continuous-batching-and-chunked-prefill.md) | 连续批处理与分块 Prefill | 三代调度演进、V1 消灭 Prefill/Decode 阶段分裂的统一追赶模型、`Scheduler.schedule()` 全推演、为何淘汰 Swap-to-CPU 改用重算抢占 |
| 第 03 篇 | [03-v1-engine-architecture-and-zero-overhead.md](03-v1-engine-architecture-and-zero-overhead.md) | V1 多进程与零开销引擎 | Python GIL 与 Kernel Launch 气泡、三层 ZMQ 多进程隔离、持久化 `InputBuffers` + 增量 Diff、`AsyncScheduler` 占位符重叠、Piecewise CUDA Graph |
| 第 04 篇 | [04-prefix-caching-and-speculative-decoding.md](04-prefix-caching-and-speculative-decoding.md) | 自动前缀缓存与投机解码 | 链式哈希 + `gc_untrack` 无 GC 字典、APC vs RadixAttention、拒绝采样 100% 数学无损证明、EAGLE / MTP / 全 GPU Triton N-gram 与并发拐点 |
| 第 05 篇 | [05-distributed-inference-and-tradeoffs.md](05-distributed-inference-and-tradeoffs.md) | 分布式并行、PD 分离与选型 | TP 每层 2 次 AllReduce、PP 交错步、DeepSeek DP Attention + EP 最佳实践、PD 分离 `KVConnectorBase_V1` 逐层异步 RDMA、vLLM vs SGLang vs TRT-LLM |
| 第 06 篇 | [06-production-tuning-pitfalls-and-faq.md](06-production-tuning-pitfalls-and-faq.md) | 生产调优、排障与 Top 10 FAQ | Llama-3-70B 与 DeepSeek-V3 显存/并发/延迟手算、vLLM V1 核心 CLI 参数矩阵、Prometheus 指标与 5 大故障剧本、Top 10 深度工程与面试 FAQ |
| 附录 | [glossary.md](glossary.md) | 术语表与速查手册 | 涵盖性能指标、注意力架构、GPU 硬件、分页缓存、调度投机、V1 引擎组件与分布式并行的中英双语速查词典 |

> **路线图首次出现缩写速览**（各章正文均会从零展开原理）：
> - **模型与缓存**：Transformer（当前主流大语言模型的基础架构，详见第 00 篇）；KV Cache（Key-Value 缓存，保存历史词元的注意力中间状态以避免重复计算）；MHA / GQA / MLA（多头 / 分组查询 / 多头潜在注意力，三种逐代压缩 KV 显存占用的注意力结构，详见第 00 篇）；SWA（Sliding Window Attention，滑动窗口注意力）与 Mamba（状态空间模型，详见第 01 篇）；FLOPs/Byte（每搬运 1 字节显存所能做的浮点运算次数，即算术强度）。
> - **调度与引擎**：Prefill / Decode（预填充阶段：一次性读入提示词 / 解码阶段：逐字生成回复，详见第 00、02 篇）；OS（操作系统）；Swap-to-CPU（把显存数据换出到主机内存，详见第 02 篇）；Python GIL（全局解释器锁，同一时刻只允许一个线程执行 Python 字节码）与 Kernel Launch（CPU 向 GPU 派发计算核函数的启动动作，详见第 03 篇）；GC（Garbage Collection，垃圾回收）。
> - **加速与缓存**：APC（Automatic Prefix Caching，自动前缀缓存，复用公共提示词的 KV 块，详见第 04 篇）；RadixAttention（基数树前缀缓存）；EAGLE / MTP / Triton N-gram（三种投机解码草稿生成方法，分别基于轻量预测头、多 Token 预测和 GPU 端短语匹配，详见第 04 篇）。
> - **分布式与生态**：TP / PP / DP / EP（张量 / 流水线 / 数据 / 专家并行，详见第 05 篇）；AllReduce（多卡间汇总并同步计算结果的集合通信操作）；PD 分离（将 Prefill 与 Decode 拆到不同机器池执行）；RDMA（Remote Direct Memory Access，绕过 CPU 的网卡直连高速显存传输）；SGLang / TRT-LLM（另外两种主流大模型推理引擎）；Prometheus（主流监控指标采集系统）；FAQ（Frequently Asked Questions，常见问题解答）。

---

## 全链路架构全景图

贯穿全书的核心主线，就是一条用户请求在 vLLM V1 内部从 HTTP 接入到流式吐出每一个 Token（词元，大模型处理文本的最小切分单位，中文通常 1~2 个字对应 1 个 Token）的完整旅程：

```text
  用户 HTTP 请求 (Prompt 文本 / 多模态输入)
        │
        ▼  [第 03 篇] 前端 AsyncLLM：分词 + ZMQ/msgspec 转发
  Token ID 序列与请求元数据
        │
        ▼  [第 02/03/04 篇] EngineCore 统一调度器 (Chunked + Async)
           └─ 接纳新请求时内部查 APC 链式哈希，复活已有 KV 块
  按 Token Budget 切分的增量 Diff 调度单 (New + Cached Diff)
        │
        ▼  [第 01/03 篇] GPU Worker (InputBuffers + Piecewise CG)
  新一代 Token (可选：[第 04 篇] EAGLE/MTP/N-gram 投机解码)
        │
        ▼  [第 05 篇] 机内 TP / 跨机 PP / MoE DP+EP / PD 分离
  前端 OutputProcessor 反分词 + stop 检测 ──► 流式 SSE 返回
```

> **图注（首次出现术语速览）**：`Prompt`（提示词，用户输入给模型的原始文本）；`Token ID`（分词器将每个 Token 映射成的整数编号）；`Token Budget`（单步调度允许处理的 Token 总额度）；`Diff`（增量差异，只同步相对上一步变化的部分）；`GPU Worker`（实际持有显卡并执行模型前向计算的工作进程）；`Piecewise CG`（Piecewise CUDA Graph，分段计算图）；`MoE`（Mixture of Experts，混合专家架构，每个 Token 只激活部分专家子网络）；`SSE`（Server-Sent Events，服务端单向流式推送协议，实现逐字打字机效果）。

---

## 按角色推荐阅读路径

- **准备上线或正在排障的后端 / 平台工程师**：建议先读 **第 00 篇** 建立显存与带宽直觉，再直奔 **第 06 篇** 套用估算公式、参数模板和排障剧本，遇到不懂的机制再回翻第 01~05 篇对应章节。
- **系统架构师 / 准备大模型 Infra（Infrastructure，底层基础设施）面试**：建议按 **00 → 01 → 02 → 03 → 04 → 05 → 06** 顺序精读，重点吃透第 00 篇 Roofline 推导、第 03 篇异步占位符与 Piecewise CUDA Graph、第 05 篇 DP+EP 与 PD 分离权衡，以及第 06 篇 Top 10 FAQ。
- **希望进一步对照真实源码研读**：通读本书后，可无缝衔接配套源码导读系列 [../study-guide/README.md](../study-guide/README.md)。


---

<a id="part-1"></a>

## 00 为什么需要 vLLM：大模型推理的硬件物理定律、显存墙与推理引擎格局

很多软件工程师第一次把开源大模型跑起来时，用的是 Hugging Face 的 `transformers` 库：短短十行 Python 代码，模型就加载进显卡开始吐字了。但只要你把它挂到线上 API，同时涌进来二三十个并发用户，灾难就会在几秒内发生——首字响应从 0.5 秒暴涨到十几秒，显存瞬间爆掉（OOM），而你用 NVIDIA DCGM（Data Center GPU Manager，数据中心 GPU 监控管理工具）看 `TENSOR_ACTIVE`（GPU 矩阵核心真正处于忙碌计算状态的时间占比）或按模型算力利用率（MFU，Model FLOPs Utilization，实际有效浮点算力占 GPU 理论峰值算力的百分比）一算，GPU 真实的算力利用率常常连 25% 都不到（讽刺的是，`nvidia-smi` 这个 NVIDIA 显卡自带的命令行状态工具里的 `GPU-Util` 反而可能显示接近 100%，因为它只统计“有没有 Kernel——即提交到 GPU 上执行的并行计算核函数——在跑”，不管核心是不是全在等显存搬数据）。

为什么跑一个大语言模型（LLM，Large Language Model）推理服务，会比跑传统 Web 服务、微服务甚至常规深度学习模型（如 ResNet 图像分类或推荐排序模型）难上一个数量级？

要真正看懂 vLLM 乃至整个现代 LLM 推理引擎的设计哲学，我们不能直接跳进代码，而必须先回到**第一性原理**——看清 Transformer 自回归生成的计算本质、KV Cache 的精确显存账本，以及现代 GPU 的硬件物理定律（Roofline 模型）。把这三笔账算明白之后，后面几章里出现的每一项精妙技术（PagedAttention、Chunked Prefill、多进程持久化 Batch 即批次管理、前缀缓存、投机解码、PD 分离），都会变成顺理成章的必然推导。

---

## 一、从第一性原理看大模型是如何“说话”的

不需要背诵复杂的深度学习公式，用普通系统工程师的视角，只需要看懂两件事：**一次前向计算里发生了什么**，以及 **为什么生成 500 个字要跑 500 遍整个模型**。

### 1. Transformer 的单步前向流水线

现代主流大语言模型（Llama 3、Qwen 3、DeepSeek-V3 等）绝大多数采用 **Decoder-only Transformer**（仅解码器结构的 Transformer，只根据前文单向预测下一个词，是当前主流大语言模型的标准骨架）架构。当你输入一段文本时，文本首先被分词器（Tokenizer）切分成一串整数编号，称为 **Token ID**（在中文里，一个 Token 大致对应 0.6 到 1.5 个汉字；在英文里大致对应 0.75 个单词）。

接着，这些 Token 进入由几十层（例如 Llama-3-70B 有 80 层）结构完全相同的 **Transformer Block** 串联而成的神经网络：

```text
  输入 Token IDs ─► [Embedding：查表转为高维向量]
                         │
     ┌───────────────────▼────────────────────┐
     │   重复 L 层（如 Llama-3-70B 共 80 层） │
     │   1. RMSNorm 归一化                    │
     │   2. Q/K/V 线性投影（大矩阵乘法）      │
     │   3. RoPE 旋转位置编码                 │
     │   4. Self-Attention 自注意力           │ ◄─ 唯一跨 Token
     │      （读写 KV Cache 显存！）          │    交互算子
     │   5. O 线性投影 + 残差相加             │
     │   6. RMSNorm 归一化                    │
     │   7. FFN / SwiGLU（或 MoE 专家网络）   │ ◄─ 占绝大部分
     │      + 残差相加                        │    模型权重
     └───────────────────┬────────────────────┘
                         │
                         ▼
       [LM Head 线性投影：映射回词表大小（如 128,256）]
                         │
                         ▼
       [Softmax + Sampling 采样：挑出下一个 Token ID]
```

> **图注（首次出现术语速览）**：`Embedding`（词嵌入层，把离散的 Token ID 查表转为连续高维浮点向量）；`RMSNorm`（均方根层归一化，缩放向量幅值防止深层网络数值爆炸或消失）；`RoPE`（Rotary Position Embedding，旋转位置编码，通过旋转向量角度为每个 Token 注入位置顺序信息）；`残差相加`（把本层输入直接加回输出，防止深层信息衰减）；`FFN / SwiGLU`（Feed-Forward Network 前馈神经网络及其门控激活变体 SwiGLU，负责对单个 Token 特征做非线性变换）；`LM Head`（语言模型输出头，把最终向量投影回词表大小的候选打分）；`Softmax + Sampling`（Softmax 把打分归一化为概率分布，Sampling 按概率抽样选出下一个 Token）。

这张图里藏着一个对推理引擎至关重要的结构特征：
- **第 2、5、7 步的线性层和 FFN/MoE**：每个 Token 的计算彼此独立，本质上是把输入向量乘以庞大的模型权重矩阵（`W_q, W_k, W_v, W_o, W_gate, W_up, W_down`）。它们占据了整个模型绝大部分的参数量（在 8B 模型中约占 87%，其余为词嵌入与 LM Head；在 70B 模型中高达约 97%）。
- **第 4 步的 Self-Attention（自注意力）**：这是唯一需要**跨 Token 交互**的算子。为了让模型理解上下文，当前 Token 的查询向量 **Q（Query）** 必须和此前所有历史 Token 的键向量 **K（Key）** 计算相似度打分，再按权重对所有历史值向量 **V（Value）** 加权求和。

### 2. 自回归生成：Prefill 与 Decode 的“冰火两重天”

大语言模型并不是一次性把整段答案算出来，而是采用**自回归（Autoregressive）**方式：每次只能预测出接下来的 **1 个 Token**，然后把这个新生成的 Token 拼回到序列末尾，再作为下一轮的输入去预测下一个 Token，直到吐出特殊的结束符（**EOS**, End of Sequence）或达到最大长度限制。

这种工作方式，把一次完整的用户请求硬生生撕裂成了两个物理特性截然相反的阶段：

1. **Prefill（预填充阶段）**：
   - **做了什么**：把用户输入的整段 Prompt（假设有 2,048 个 Token）**一次性并行**送进上面那 80 层 Transformer，一口气算出这 2,048 个 Token 的全部中间特征，把它们的 K、V 向量写入显存，并在最后一个位置采样吐出**第 1 个生成字**。
   - **计算形态**：2,048 个向量同时乘以权重矩阵，这是标准的**大矩阵乘大矩阵（GEMM，General Matrix Multiply，通用矩阵乘法）**。GPU 里成千上万个 Tensor Core（NVIDIA GPU 中专门用于高速矩阵乘加运算的专用硬件单元）被彻底喂饱，属于典型的**算力密集型（Compute-Bound）**。
   - **决定体验**：直接决定了用户发完消息后要干等多久才能看见第一个字蹦出来，即 **TTFT（Time To First Token，首字延迟）**。

2. **Decode（解码阶段）**：
   - **做了什么**：Prefill 吐出第 1 个生成字后，从下一步起进入循环：每次只把刚生成的第 `k` 个 Token 喂回模型，拿着这 1 个 Token 的 Q 向量去显存里读取前面所有历史 Token 的 K 和 V 向量算注意力，走完 80 层后产出第 `k + 1` 个字……如此循环 500 次才写完一篇 500 字的回复。
   - **计算形态**：1 个向量乘以巨大的权重矩阵，退化成了**矩阵乘向量（GEMV，General Matrix-Vector Multiply）**。计算量微乎其微，但 GPU 每吐 1 个字，都必须把动辄几十 GB 到上百 GB 的模型权重以及不断膨胀的历史 KV 向量，从显存（HBM，High Bandwidth Memory，高带宽显存，GPU 上存放模型权重与缓存的高速主显存）完整搬运到计算核心里读一遍！此时 GPU 算力 95% 以上处于空转，属于极端的**显存带宽密集型（Memory-Bandwidth-Bound）**。
   - **决定体验**：直接决定了后续文字滚动的速度是否丝滑，即 **TPOT（Time Per Output Token，每输出字平均耗时）** 与 **ITL（Inter-Token Latency，字间延迟）**。

打个最直观的比方：**Prefill** 像是食堂大厨一口气炒一大锅两千人份的大锅菜，灶台火力拉满，瓶颈在炒菜火力（算力）；**Decode** 则是每来一个客人只炒一粒米，但每炒一粒米之前，厨师都必须把仓库里几十吨的调料完整搬出来摸一遍再搬回去，瓶颈完全在搬运通道宽度（显存带宽）。

| 对比维度 | Prefill（预填充阶段） | Decode（解码阶段） |
| :--- | :--- | :--- |
| 单请求单步输入 Token 数 | 几十到数万（整段 Prompt） | 1（开启投机解码时为少量几个） |
| 核心计算形态 | 矩阵乘矩阵（GEMM） | 矩阵乘向量（GEMV） |
| 核心硬件瓶颈 | GPU 算力（Compute-Bound） | 显存带宽与显存容量（Memory-Bound） |
| 对应的用户体验指标 | TTFT（首字延迟） | TPOT / ITL（字间延迟） |
| 优化方向 | 避免重复计算（前缀缓存 APC）、切分防阻塞（Chunked Prefill） | 拼大 Batch 分摊权重搬运、压榨显存容量（PagedAttention）、单步多出字（投机解码） |

---

## 二、KV Cache 的精确显存账本：显存墙从何而来？

在 Decode 阶段，生成第 2001 个字时，Self-Attention 需要回头看前面 2000 个字的 K 和 V 向量。如果不把历史 K 和 V 存下来，每吐一个新字都得把前面所有字重新做一遍投影计算，整条序列的计算复杂度就会从 O(N²) 退化成灾难性的 O(N³)。

为了省算力，所有推理引擎都采用经典的**空间换时间**策略——**KV Cache（键值缓存）**：算完一个 Token 在每一层的 K 和 V 向量后，直接将它们常驻在 GPU 显存中，后续生成新 Token 时直接读取复用，只需计算新 Token 自己的 K、V 并追加到缓存末尾。

但天下没有免费的午餐，KV Cache 的显存膨胀速度极其惊人。我们可以用一条极其简单的精确公式把这笔账算透：

```text
  单 Token 的 KV Cache 字节数（标准 MHA / GQA 模型）
    = 2（K 和 V）× L（层数）× H_kv（KV 头数）
      × D_head（单头维度）× B（数据类型字节数）
```

其中，BF16（Brain Float 16，16 位脑浮点）和 FP16（16 位半精度浮点）数据类型 `B = 2` 字节，FP8（8 位浮点）数据类型 `B = 1` 字节。

### 1. 注意力架构演进：MHA → GQA → MLA

早期大模型（如 GPT-3、Llama-1/2-7B）采用 **MHA（Multi-Head Attention，多头注意力）**：Query 头数和 KV 头数完全相等（例如都是 64 个头），导致 KV Cache 体积极为庞大。

为了给 KV Cache 瘦身，现代模型演化出了两大主流压缩架构：
- **GQA（Grouped-Query Attention，分组查询注意力）**：以 Llama-3-70B 和 Qwen-2.5/3 为代表。让多个 Query 头共享同一组 K、V 头。例如 Llama-3-70B 有 64 个 Query 头，但只有 **8 个 KV 头**，KV Cache 体积瞬间压缩了 **8 倍**！
- **MLA（Multi-head Latent Attention，多头潜在注意力）**：以 DeepSeek-V2/V3/R1 为代表。它更进一步，不再直接缓存高维的 K 和 V，而是用低秩投影把 K 和 V 压缩成一个共享的**低维潜向量（Latent Vector，维度 `d_c = 512`）**，再拼上一个极小的解耦旋转位置编码向量（`d_R = 64`）。工程上 vLLM 在**算力密集的 Prefill 阶段**会将其展开成标准 K/V 以利用高效矩阵乘法，而在**带宽密集的 Decode 阶段**则通过数学上的“权重吸收（Weight Absorption）”技巧直接用潜向量计算注意力，避免把压缩向量展开写回显存。其 KV 字节公式为：

```text
  单 Token 的 KV Cache 字节数（DeepSeek MLA 模型）
    = L（层数） × (d_c + d_R) × B（数据类型字节数）
```

### 2. 真刀真枪算一笔显存账

我们拿四款最具代表性的开源模型，在 BF16（2 字节）精度下算一笔精确的显存账（**注：本书中 KB、MB、GB 均按 1024 二进制 KiB/MiB/GiB 计算**）：

| 模型 | 注意力架构 | 参数结构（L / H_kv / D_head） | 每 Token KV 大小 | 单条 8K 上下文 KV | 64 并发 × 8K 总 KV |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-2-7B** | **MHA (32)** | 32 层 / 32 头 / 128 维 | 512 KB | 4.00 GB | **256.0 GB** |
| **Llama-3-8B** | GQA (8) | 32 层 / 8 头 / 128 维 | 128 KB | 1.00 GB | **64.0 GB** |
| **Llama-3-70B** | GQA (8) | 80 层 / 8 头 / 128 维 | 320 KB | 2.50 GB | **160.0 GB** |
| **DeepSeek-V3 (671B)** | **MLA** | 61 层 / (512 + 64) 潜维 | **68.6 KB** | **0.54 GB** | **34.3 GB** |

> **多卡张量并行（TP）下的显存分摊提示**：对 MHA/GQA 模型开张量并行时，KV 头按 `H_kv / TP` 均分到各卡（当 `TP > H_kv` 时，如对 GQA-8 开 TP=16，KV 头被迫跨卡复制）；而 **MLA 的潜向量为所有头共享，开纯 TP 时会在每张卡上完整复制一份**（即上表 DeepSeek-V3 的 34.3 GB 在纯 TP 下是**每张卡**各占一份，而非集群均分！第 05、06 篇将展开如何用 DP Attention + EP 或 DCP 即解码上下文并行解决此问题）。

看懂这张表，你就明白为什么显存被称为“显存墙”了：
- 一张昂贵的 **NVIDIA H100 80 GB** 显卡，哪怕只跑一个小巧的 **Llama-3-8B**（BF16 模型权重仅占 16 GB），扣除框架与激活开销后剩下约 56 GB 给 KV Cache。如果并发上到 64 条 8K 对话，KV Cache 瞬间就要吃掉 **64 GB**——直接 OOM！
- 这意味着在真实线上高并发场景里，**KV Cache 动辄吃掉整张 GPU 显存的 50% 到 80%**。谁能把 KV Cache 的每一字节显存利用率榨干，谁就能在同一张显卡上塞进更多并发请求。

---

## 三、GPU 硬件物理定律与 Roofline 模型（零门槛）

为什么本章开头说，哪怕显卡没 OOM，GPU 真实算力利用率也常常不到 25%？因为绝大多数后端工程师习惯把 GPU 当成一个“算得很快的黑盒”，而忽略了它内部最致命的剪刀差：**计算速度的增长，远远甩开了显存搬运速度的增长**。

### 1. 拆开看一张 NVIDIA H100 SXM 显卡

以目前数据中心最主流的 **NVIDIA H100 SXM (80 GB)**（SXM 为 NVIDIA 面向数据中心服务器的高功耗、支持高速卡间直连的模组形态）为例，你只需要记住三个硬件数字：
- **Tensor Core 算力（BF16 稠密）**：约 **989 TFLOPS**（每秒可执行约 989 万亿次浮点运算，1 次融合乘加 FMA 计为 2 次 FLOPs，即浮点运算次数；若使用 FP8 精度，稠密算力可翻倍至约 **1,979 TFLOPS**）。
- **HBM3 显存带宽**：约 **3.35 TB/s**（每秒最多从主显存搬运 3.35 万亿字节数据到计算核心）。
- **片上缓存层次（高速片上 SRAM，静态随机存取存储器）**：每个流多处理器（SM，Streaming Multiprocessor，GPU 内部的基本并行计算核心组）内的共享内存 / L1 缓存合计约 **33 MB**（256 KB × 132 SM），另有 **50 MB 的片上 L2 缓存**，带宽远超 HBM 但容量极小。

把算力除以带宽，我们就能算出这张显卡的物理拐点——**Roofline 算术强度拐点（Ridge Point）**：

```text
  H100 BF16 算术强度拐点 = 989 TFLOPS ÷ 3.35 TB/s ≈ 295 FLOPs / Byte
```

这句话的物理含义极其直白：**你从 HBM 显存里每搬运 1 字节数据出来，必须至少对它做 295 次浮点运算，才能把 H100 的 Tensor Core 算力喂饱！** 如果每搬 1 字节只做了 1 次运算，那么超过 99% 的时间里，昂贵的 Tensor Core 都在干等显存搬运数据！

用一张 ASCII 版的 **Roofline（屋顶线）模型图** 一眼看穿 Prefill 和 Decode 的命运分水岭：

```text
  实际算力 (TFLOPS)
    ^
989 |                  ____________________ 算力屋顶 (Compute-Bound)
    |                 /  ★ Prefill (Batch×Seq 很大)
    |                /  ★ 极大 Batch 线性层 (B≳300)
    |               /
    |              /   斜坡：显存带宽屋顶 (Memory-Bound)
    |             /    斜率 = 3.35 TB/s
    |   ★ Decode /
    |    (B=32) /
    | ★ Decode /
    |  (B=1)  /
    +--------/--------+------------------► 算术强度 (对数刻度)
            1        295 (Ridge Point 拐点)
```

### 2. 用精确算术强度证明：为什么必须拼命凑 Batch？

我们来算一下一个 70B（BF16，权重约 140 GB）模型在 **Decode 阶段** 的算术强度：
- 对于一次线性层矩阵乘法（输入维度 `[B, d]` 乘以权重 `[d, d]`），总浮点运算量约为 `2 × B × P`（`P` 为参数量，`B` 为当前并发的 Batch Size，即同时打包计算的请求批大小）。
- 搬运一次 BF16 权重的数据量约为 `2 × P` 字节（每个参数 2 字节）。
- 忽略相对较小的激活值和短上下文 KV 读取，Decode 阶段线性层的算术强度近似为：

```text
  线性层算术强度 AI ≈ (2 × B × P) FLOPs ÷ (2 × P) Bytes = B FLOPs / Byte
```

这是一个令人震撼的简洁结论：**在 BF16 权重下，Decode 阶段线性层的算术强度在数值上几乎就等于你的 Batch Size（B）！**

- 当 **Batch Size = 1** 时：`AI ≈ 1 FLOP/Byte`，远小于 H100 的拐点 295！GPU 算力利用率连 **0.5%** 都不到。把 140 GB 权重按 4 卡 TP（每卡 35 GB，HBM 带宽 3.35 TB/s）搬运一遍，仅理论最低耗时就需要 `35 GB ÷ 3.35 TB/s ≈ 10.4 ms`（实测含 KV 读取、有效带宽折损和通信约 15~25 ms）。
- 当 **Batch Size = 128**（且为**短上下文**）时：线性层 `AI ≈ 128 FLOP/Byte`，依然没有撞到算力屋顶！这意味着在短上下文下把 128 个请求打包一起做一次 Decode，搬运权重的耗时几乎不变，但系统单步产出从 1 个字暴涨到 **128 个字**，吞吐量大幅攀升，单 Token 的 GPU 成本直接打了一折！
- 反观 **Prefill 阶段**：哪怕只有 1 个请求，只要 Prompt 长度是 1,024 个 Token，等效 `B = 1024 >> 295`，瞬间逼近算力屋顶（实测 MFU 通常可达 60%~80%）！

### 3. 两个不可忽略的进阶物理规律：Decode Attention 与量化

上面“线性层 `AI ≈ B`”的结论有两大关键边界，直接决定了长上下文和量化的性能表现：
1. **长上下文下的 Decode Attention 瓶颈**：线性层的权重是全 Batch 共享的，但 **Attention 读取的 KV Cache 是每个请求各自私有的**！因此 Decode Attention 的算术强度**不会随 Batch Size 增大而提升**，而是恒定在约等于 **GQA 分组数**（Llama-3-70B 为 64/8 = **8 FLOPs/Byte**）。当上下文拉长到 8K、并发达 128 时，4×H100 上每卡要读的 KV 高达 `128 × 2.5 GB ÷ 4 = 80 GB`，远超每卡 35 GB 的模型权重！此时 **KV 读取彻底取代权重搬运主导 TPOT**，步长会显著拉长。
2. **量化如何改写 Roofline**：将权重从 BF16 量化为 **FP8（1 字节）或 INT4（4 位整型量化，每参数仅占 0.5 字节）**，搬运字节数减半或降至 1/4，线性层算术强度瞬间翻倍或翻四倍（`AI ≈ 2B` 或 `4B`），同时 H100 的 FP8 Tensor Core（~1,979 TFLOPS）把算力屋顶也拉高一倍；而 **FP8 KV Cache**（如 DeepSeek 常用的 `fp8_ds_mla`）则直接将长上下文的 KV 搬运字节砍半。

现在把前面两节拼在一起，大模型推理最核心的因果链条彻底闭环了：
1. 为了压低单 Token 成本、提升总吞吐，Decode 阶段**必须拼命拉大并发 Batch Size**；
2. 要把 Batch Size 拉大到几十甚至几百，最大的拦路虎是 **KV Cache 吃光了显存（显存墙）**；
3. 当你好不容易用分页显存装下了 128 个并发请求后，新来的长 Prompt Prefill 又会瞬间抢占 GPU 算力、把这 128 个在线用户卡成 PPT（调度阻塞）；
4. 当你用新一代 H100/B200 显卡把单步执行压到几毫秒时，指挥 GPU 干活的 **Python CPU 控制面**又反客为主成了瓶颈（CPU 气泡）。

---

## 四、推理服务的核心指标与帕累托权衡

传统 Web 后端主要看 QPS（每秒查询数）和 P99（第 99 百分位，即最慢 1% 请求的延迟门槛）接口响应时间；而 LLM 推理是流式吐字的，生产环境必须同时盯住四个指标：

- **TTFT（Time To First Token，首字延迟）**：从请求发出的那一刻起，到客户端收到第 1 个输出 Token 的时间。由**队列排队时间 + Prefill 计算时间**组成。交互式对话通常要求 TTFT ≤ 500 ms ~ 2 s。
- **TPOT（Time Per Output Token）与 ITL（Inter-Token Latency）**：
  - TPOT 是单条请求生成阶段平均每个输出 Token 的耗时（不含首字），例如 `TPOT = 30 ms` 等价于每秒吐出 `33.3 tokens/s`（人类快速阅读速度约 5~8 tokens/s，即约 250 词/分）。
  - ITL 是相邻两个真实吐出的 Token 之间的瞬时时间间隔。TPOT 平均值可能很好看（30 ms），但如果中间某一步因为插队进来了长 Prefill 导致卡顿了 1.5 秒，用户的真实体感就会极差——这就是为什么要严控 **P99 ITL**。
- **Throughput（总吞吐量）**：集群每秒合计产出的总 Token 数（tokens/s），直接决定了你的 GPU 采购与租用账单。
- **Goodput（有效吞吐）**：在**同时满足 TTFT 和 TPOT/ITL 两个 SLA（Service Level Agreement，服务等级协议）红线**的前提下，系统能够承载的最大吞吐量。只谈峰值吞吐不谈延迟 SLA，在生产中毫无意义。

在推理引擎的世界里，**TTFT、ITL 和 Throughput 构成了一道无法凭空突破的帕累托前沿（Pareto Frontier）**：
- 拼命增大并发 Batch Size 可以拉高吞吐，但单步执行时间会随 KV Cache 读取量增大而缓慢爬升，推高 TPOT/ITL；
- 让新到达的 Prefill 立刻插队可以压低 TTFT，却会让正在看字的老用户出现 ITL 卡顿尖刺。

现代推理引擎的全部工程价值，就是在不违背硬件物理定律的前提下，消除一切无谓的显存浪费、算力空转和 CPU 气泡，把这条延迟-吞吐的帕累托曲线整体向外推进一大步。

---

## 五、现有方案的痛点、三大引擎格局与 V1 架构重写动因

### 1. 原生 Hugging Face Transformers 与早期框架为何无法直接上线？

直接拿原生 PyTorch / Hugging Face `generate()` 或早期连续分配推理框架跑线上服务，会立刻撞上两堵死墙：
1. **连续 KV Cache 导致的严重显存浪费与反复拷贝**：
   - 在原生 HF Transformers 中，默认 `DynamicCache` 每吐 1 个字就通过 `torch.cat` 重新分配并拷贝整段历史 KV，引发高频内存重分配与碎片；且静态批处理为了对齐批次内不同长度的请求，还要填充大量无用 Padding（填充占位符，为凑齐最大长度而补的无意义 Token；只有显式启用 `StaticCache` 才会按最大长度预分配）。
   - 在 FasterTransformer / Orca 风格的早期推理系统中，为了避免反复拷贝而按 `max_model_len` 一次性预分配连续显存，vLLM 论文实测其有效 KV 显存利用率仅有 **20.4%~38.2%**，高达 **60%~80%** 的 HBM 显存被纯纯浪费！
2. **静态批处理的“木桶效应”**：把 8 个请求凑成一批送进 GPU，其中 7 个写完 30 个字结束了，却必须占着显存干坐着等第 8 个写完 2000 个字，才能统一释放显存并接纳新请求。

### 2. 开源与工业界三大主力引擎格局

为了榨干昂贵的 GPU，行业收敛出了三大主力生产级推理引擎：**vLLM（V1 架构）**、**SGLang** 与 **TensorRT-LLM**。

| 对比维度 | 原生 HF Transformers | vLLM（V1 架构） | SGLang | TensorRT-LLM |
| :--- | :--- | :--- | :--- | :--- |
| **核心定位** | 模型训练与快速原型验证 | 通用高吞吐生产推理事实标准 | 面向多轮 Agent（智能体）、前缀复用与热门模型极致加速 | NVIDIA 深度硬件优化的分布式推理引擎 |
| **显存与前缀管理** | `DynamicCache` 拼接或静态预分配 | PagedAttention 分页 + 块级链式哈希 APC | 分页显存 + RadixAttention 基数树前缀缓存 | Paged KV Cache + 块级复用 |
| **调度与执行循环** | 静态批处理，Python 同步开销极高 | V1 多进程 ZMQ 隔离 + 统一分块 Prefill + 异步持久化 Batch | 多进程隔离 + 零开销前瞻调度 + 最长前缀优先重排 | 1.0 起默认 **PyTorch 后端**（Python 编排）+ 可选 C++ TRT 引擎；支持多机 TP/PP/EP 与 PD 分离 |
| **图编译与算子** | Eager 逐算子发射（即刻执行，不提前录图） | `torch.compile`（PyTorch 算子融合编译器）+ Full / Piecewise 双模 CUDA Graph | 静态 Decode + Piecewise CUDA Graph + FlashInfer（高性能注意力内核库）调优 | PyTorch 后端支持 CUDA Graph；可选传统 TensorRT 编译期整图融合 |
| **模型与硬件生态** | 生态最全，零门槛 | **开源模型覆盖最全最快**（Dense 稠密模型 / MoE / VLM 视觉多模态 / Mamba），多硬件支持 | 主流旗舰模型（Llama/Qwen/DeepSeek）迭代极快，支持多硬件 | 深度绑定 NVIDIA GPU，旗舰新卡压榨极强 |

### 3. 为什么 vLLM 要彻底推翻 V0、重写成 V1 架构？

vLLM 早期版本（V0）凭借 PagedAttention 一战成名，奠定了开源推理基础设施的地位。但随着 H100/B200 普及以及长上下文、视觉多模态（VLM）、MoE、投机解码、Mamba 混合架构相继涌现，V0 积累了三大难以修补的架构债务：

1. **CPU 控制面反客为主**：V0 中 HTTP 接入、分词/反分词、调度器与主循环耦合过紧，Python GIL 竞争和每步全量重建输入张量的开销高达数毫秒。当 H100 跑一个 8B 模型 BF16 单步仅需约 5~7 ms（FP8 权重或 B200 上甚至压到 ~3 ms）时，GPU 大量时间都在等 Python 发指令。
2. **Prefill 与 Decode 逻辑分裂、状态机爆炸**：V0 维护了 `waiting`、`running`、`swapped` 三条队列并硬编码区分当前步是 Prefill 还是 Decode。每加一个新特性（Chunked Prefill、前缀缓存、投机解码、多模态编码器），调度器的分支组合就呈指数级膨胀。
3. **CUDA Graph 与动态混批不兼容**：V0 的静态 CUDA Graph 只能用于纯 Decode 批次，一旦开启 Chunked Prefill 混排就回退到慢速的 Eager 逐算子发射模式。

于是 vLLM 团队彻底重构推出了 **V1 架构**（在较新版本中老版 V0 已被完全移除，V1 已成为唯一核心引擎）：
- **彻底多进程隔离**：把 HTTP 与文本编解码赶进前端 `AsyncLLM` 进程，`EngineCoreProc` 独立进程通过 ZMQ + `msgspec`（高性能二进制编解码库）极速通信；
- **持久化 Batch + 增量 Diff**：Worker 侧常驻持久化状态与预分配静态 GPU 缓冲区（在当前模块化的 `vllm/v1/worker/gpu/` 运行器中为 `RequestState` + `InputBuffers`，早期 V1 中为 `CachedRequestState` + `InputBatch`），每步调度只传“谁进来、谁离开、新分了哪几个块”的极小 Diff；
- **统一 Token 追赶调度模型**：彻底删掉 Prefill/Decode 阶段概念，统一归结为在 `token_budget` 内让 `num_computed_tokens` 追上目标长度，并用 `AsyncScheduler` 占位符实现零开销异步重叠；
- **Full + Piecewise 双模 CUDA Graph**：默认采用 `FULL_AND_PIECEWISE` 模式——纯 Decode 批次走 Full 整图，动态混排的 Chunked Prefill 配合 `torch.compile` 在 Attention 边界切分走 Piecewise 分段图。

---

## 六、全书架构全景图：三条战线协同作战

把整套 vLLM V1 引擎的工程智慧压缩成一张问题-解法映射图，你会发现它始终在**显存墙**、**算力/带宽不匹配**和**Python CPU 开销**三条战线上同步突围：

```text
  [战线 1: 显存墙]       [战线 2: 算力与延迟]   [战线 3: Python CPU]
  KV 吃掉 50%~80%        Prefill 阻塞 Decode    每步重拼张量、GIL
  连续分配浪费 60%+      单步 Decode 带宽受限   千个算子逐个 Launch
         │                      │                      │
         ▼                      ▼                      ▼
  第01篇 PagedAttention  第02篇 ContinuousBatch 第03篇 V1 多进程 ZMQ
  虚拟内存分页+混合协调  + Chunked Prefill 混排 + 持久化 Batch 异步
  第04篇 前缀缓存 APC    第04篇 投机解码加速    + Piecewise CG
         │                      │                      │
         └──────────────────────┼──────────────────────┘
                                ▼
       第 05 篇: 多维并行 (TP/PP/DP/EP/CP) + PD 分离 (NIXL)
                                ▼
       第 06 篇: 显存吞吐估算 + CLI 调优矩阵 + 排障与 Top10 FAQ
```

- **真实性能收益**：官方基准显示，相比原生 Hugging Face 推理，vLLM 在高并发负载下**最高可达（up to）10× 至 24×** 的吞吐提升；而 V1 架构相比老版 V0，在单机高并发、小模型低延迟和多模态场景下**最高可再获 1.5× 至 1.7×** 的端到端吞吐增益，同时让 P99 ITL 抖动显著收敛。
- **术语提示**：上图中涉及的分布式并行简称（TP 张量并行 / PP 流水线并行 / DP 数据并行 / EP 专家并行 / CP 上下文并行）以及高性能 KV 传输库 NIXL、注意力后端 FlashInfer 等，会在后续章节逐一展开，也可随时查阅书末 [术语表（Glossary）](glossary.md)。

带着这套“显存公式 + Roofline 拐点 + 三条战线”的底层直觉，下一章我们就正式拆开 vLLM 最具代表性的核心发明——**PagedAttention 与 KV Cache 块池管理**。


---

<a id="part-2"></a>

## 01 PagedAttention 与 KV Cache 块池管理：把操作系统虚拟内存分页搬进 GPU 显存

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


---

<a id="part-3"></a>

## 02 连续批处理与分块 Prefill：vLLM V1 统一 Token 预算调度器全解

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


---

<a id="part-4"></a>

## 03 vLLM V1 架构重写：多进程隔离、持久化 Batch、零开销异步循环与分段 CUDA Graph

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


---

<a id="part-5"></a>

## 04 自动前缀缓存 APC 与投机解码：砍掉重复计算，打破显存带宽物理封印

经过前三章的系统工程打磨，我们已经把 GPU 显存利用率、批处理调度和 CPU/GPU 异步流水线都推到了物理极限。但如果想让大模型的响应速度**再翻 2 倍甚至 10 倍**，就必须跳出“把每个字老老实实从头算一遍，每次只吐一个字”的思维定式，学会两门高阶武功——**偷懒**与**猜题**：

- **自动前缀缓存（Automatic Prefix Caching, APC）**：专门砍掉 **Prefill 阶段** 70%~95% 的重复计算，把首字延迟（TTFT）从几秒压到几十毫秒；
- **投机解码（Speculative Decoding）**：专门打破 **Decode 阶段**“搬运一次权重只能吐 1 个字”的显存带宽物理封印，用数学 100% 无损的“草拟 + 批改”让单用户吐字速度直接翻倍。

---

## 上篇：自动前缀缓存（APC）——让 GPU 不再反复咀嚼同一段文字

### 一、前置背景：为什么前缀缓存数学上 100% 等价？

先看一眼真实线上业务的流量分布，你会发现大模型每天在干海量无意义的重复劳动：
- **多轮对话与 Coding Agent**：第 1 轮发了 4,000 字的 System Prompt（系统提示词，设定模型角色与规则的固定前置指令）和几十个工具（Tool）定义；第 2 轮把第 1 轮问答拼在后面发过去；到了第 15 轮，整段 12,000 字的输入里，前面 **95%** 和第 14 轮一字不差！
- **企业知识库问答（RAG）**：100 个员工同时对着同一份 20,000 字的财报或技术手册提问，前 20,000 字完全相同，只有最后一行问题不同。

在 Decoder-only Transformer 里，注意力机制带有严格的**因果掩码（Causal Mask）**：第 `i` 个 Token 只能关注第 `0` 到第 `i` 个 Token，绝对看不到后面的第 `i + 1` 个 Token。

这个数学性质带来一个极其美妙的推论：**只要两段输入文本的前 N 个 Token 完全一字不差，它们在每一层算出来的 K 和 V 向量在数学上就是 100% 完全一致的！** 哪怕后面跟着截然不同的用户问题，前面这 N 个 Token 的 KV Cache 也可以直接零计算复用。

### 二、链式哈希（Hash Chaining）：像 Git Commit 一样给物理块打指纹

vLLM V1 的自动前缀缓存（默认开启 `--enable-prefix-caching`）完全长在 PagedAttention 的物理块之上。怎么在微秒内判断一段新请求的开头哪些块已经在显存里算过了？

**切忌只拿当前块里的 16 个 Token 单独算哈希！** 因为“请总结一下”这几个字，跟在《红楼梦》后面和跟在《财务报表》后面，上下文不同，算出来的 KV 向量天差地别。

因此，vLLM 对每一个写满 16 个 Token 的物理块采用**链式哈希（Hash Chaining）**——和 Git Commit ID 或区块链一模一样，每个块的指纹都把**父块的哈希值**揉了进去：

```text
  Hash(块 k) = hash_fn(parent_hash, block_tokens, extra_keys)

  具体示例（block_size = 16）：
  块 0: hash(NONE,   [T0..15],  ext) = 0xA1B2 ─► 命中块 #12 (System)
  块 1: hash(0xA1B2, [T16..31], ext) = 0xC3D4 ─► 命中块 #35 (System)
  块 2: hash(0xC3D4, [T32..47], ext) = 0xE5F6 ─► 命中块 #88 (历史)
  块 3: hash(0xE5F6, [T48..63], ext) = 0x9988 ─► 未命中！(GPU 重算)
```

- **因果完整性与哈希算法选择**：只要块 2 的哈希对上了，在启用 `--prefix-caching-hash-algo sha256`（或基于确定性 CBOR 二进制编码的 `sha256_cbor`）等密码学哈希算法时，几乎可以零碰撞地保证从第 0 个字到第 47 个字的整条前缀一字不差（早期 Python 内置 `hash()` 存在进程间随机化与 64 位碰撞风险，因此 vLLM 提供了密码学 `sha256` 与高速非加密 `xxhash` 等可选算法，并用全局种子 `NONE_HASH` 初始化第 0 块父哈希）。
- **为什么必须加入 `extra_keys`？** 现代推理不止有纯文本——如果两个请求发了完全相同的文本 `"请描述这张图"`，但附带了**两张不同的图片**，或者挂载了**不同的 LoRA（Low-Rank Adaptation，低秩适配微调插件，可在共享底座模型上动态切换业务权重）**、使用了不同的 `Prompt Embeddings`（直接传入的输入嵌入向量），没有 `extra_keys` 就会发生严重的缓存串台！vLLM 把多模态图片内容哈希、LoRA Adapter ID、缓存盐值（Cache Salt，用于多租户隔离）全部塞进 `extra_keys`，彻底杜绝跨上下文污染。

### 三、零成本生命周期与 `BlockHashToBlockMap` 的 Python 工程细节

把第 01 篇讲过的 `BlockPool` 双向空闲链表和 APC 哈希表合在一起，就能看清 vLLM V1 前缀缓存的完整零开销闭环：

1. **写入并注册**：请求 A 的逻辑块 0 写满 16 个 Token 后，立即算出链式哈希 `0xA1B2`，登记到 `BlockHashToBlockMap` 中映射到物理块 #12。
2. **结束不销毁（保留尸体）**：请求 A 回答完毕释放显存时，物理块 #12 的 `ref_cnt` 减为 0。系统**绝不清空显存里的 KV 数据**，而是把它挂到 `FreeKVCacheBlockQueue` 的**队尾（LRU 保护区）**，同时保留 `0xA1B2 → #12` 的哈希表记录。
3. **O(1) 单块命中复活**：几秒后请求 B 带着相同 System Prompt 进来，调度器逐块算链式哈希查表——单块 O(1) 命中物理块 #12！调用 `BlockPool.touch()` 把 #12 从空闲链表里 O(1) 摘除复活，`ref_cnt` 变回 1，跳过全部 Prefill 计算！
4. **显存紧张自动淘汰**：如果没有新请求命中且物理块池快满了，`get_new_blocks()` 自然会从空闲链表**队头**弹出最久没人碰过的老缓存块，擦除它的旧哈希记录并复用显存。**无需额外划出独立“专用缓存区”，闲置物理块自然兼职缓存、用时随需淘汰！**

#### 隐藏在源码里的 Python GC 避坑细节：`gc_untrack({})` 与 `gc.freeze()`

在大显存多卡机器或外接主机内存缓存池上，`BlockHashToBlockMap` 字典里可能同时躺着**几十万甚至上百万个缓存块条目**。如果用普通 Python 字典直接存 `dict[Hash, KVCacheBlock]`，一旦 Python 的分代循环垃圾回收器（Cyclic GC）触发全量扫描，遍历几十万个带引用的对象瞬间就会造成 **30~100 毫秒的“世界停止（STW，Stop-The-World）”毛刺**，直接击穿推理延迟 SLA！

vLLM V1 在 `vllm/v1/core/block_pool.py` 里做了两手极为老道的优化：
- 主映射表 `_cache` **只存纯整数 `block_id`（`dict[BlockHashWithGroupId, int]`）**，不直接嵌套 `KVCacheBlock` 对象引用；
- 初始化时显式调用 **`gc_untrack({})`**，把整个字典从 Python 循环垃圾回收器的追踪链表里彻底摘除（同时引擎初始化完成后配合 `gc.freeze()` 冻结常驻对象），大幅削减热路径上的 GC 扫描停顿。

#### 两个关键边界细节
1. **按块对齐的 `prompt_length - 1` 规则**：前面第 02 篇提到过，APC 命中严格按 `block_size` 向下对齐且上限为 `prompt_length - 1`。例如 `block_size = 16` 时，1,024 Token 的 Prompt 最多命中前 63 块（1,008 Token），最后 1 个整块（16 Token）必须送进 GPU 重算，以产出预测第 1 个生成字的 Logits。
2. **混合模型与 Mamba 状态对齐**：对于包含 Sliding Window 或 Mamba 层的混合架构模型，`HybridKVCacheCoordinator` 不仅要取齐各层组的安全命中边界，对于 Mamba / 线性注意力层还必须开启专门的**块对齐循环状态检查点**模式才能安全复用前缀，避免状态漂移。

### 四、vLLM APC（块哈希）vs SGLang RadixAttention（基数树）

在前缀缓存赛道上，vLLM 的链式块哈希和 SGLang 的 RadixAttention 是两种极具代表性的数据结构美学：

| 对比维度 | vLLM 自动前缀缓存（APC） | SGLang RadixAttention |
| :--- | :--- | :--- |
| **底层数据结构** | **扁平链式哈希表** + 侵入式双向链表 LRU | **压缩前缀树（Radix Tree）**，树边存可变长 Token 切片 |
| **匹配粒度** | 按固定 `block_size`（如 16 Token）对齐匹配 | 动态分裂树边，默认 `page_size = 1` 即可做到逐 Token 细粒度复用 |
| **查询与维护开销** | **单块 O(1)、单请求 O(块数)**，无树分裂/合并维护成本 | **单请求 O(前缀长度)** 树遍历 + 节点分裂与引用计数维护 |
| **调度协同与扩展性** | 极易广播扁平事件（`BlockStored`/`BlockRemoved`）给外部路由器和 LMCache；易与混合架构整合 | 原生深度配合 **LPM（Longest Prefix Match，最长前缀优先）** 调度重排，在树状分支采样和复杂多轮 Agent 中命中率极其亮眼 |

### 五、APC 生产落地三大避坑指南

1. **千万别把动态变量放在 System Prompt 最开头！**
   很多业务喜欢在 System Prompt 第一行写 `Current time: 2026-05-01 14:23:05` 或 `Request ID: uuid-xxxx`。由于链式哈希像多米诺骨牌，**第 0 块只要变了一个字符，后面几万字的所有块哈希全部改变，缓存命中率瞬间跌成 0%！** 铁律：**静态不变的指令和文档放最前面，动态时间戳、用户 ID 和提问放最末尾**。
2. **注意 16-Token 块对齐**：如果一段共享提示词有 31 个 Token 而 `block_size = 16`，只有前 16 个能成满块命中，后 15 个每次都要重算；对极短的公共前缀无需过度期待。
3. **多副本部署需要 KV-Aware 路由**：如果后端跑了 8 个独立的 vLLM 实例（DP=8），前端负载均衡器还用纯随机轮询（Round-Robin），同一位用户的第 2 轮对话被随机打到另一台机器上，本地 APC 依然会 Miss！大规模集群务必配合**前缀感知路由器（KV-Aware Router / 会话亲和性 Session Affinity）**，把共享前缀的请求粘到同一台节点。

---

## 下篇：投机解码（Speculative Decoding）——打破“一步一字”的物理封印

### 六、物理直觉：用 Decode 闲置的算力白嫖吐字速度

回顾第 00 篇的 Roofline 算术强度账本：以 70B BF16 模型（140 GB 权重）为例，单卡 H100 搬运权重理论约需 42 ms，而在 **4×H100 (TP=4)** 上每卡仅 35 GB，低并发（`Batch Size = 1~8`）的 Decode 阶段：
- 搬运一次权重算 **1 个 Token**，含通信与 KV 读取约 **18~20 ms**（95%+ 的时间在等显存搬运）；
- 搬运一次权重同时并行算 **5 个 Token**，耗时几乎只增加不到 **1 ms**（因为 Tensor Core 原本就闲着）！

可是因为自回归生成“第 2 个字依赖第 1 个字”，大模型被迫一次只能算 1 个字。怎么破局？

灵感直接来自现代 CPU 的**分支预测（Branch Prediction）**——像老板带实习生写代码：
- **起草（Draft）**：让反应极快的“实习生”（轻量起草器，耗时仅 1~2 ms），一口气先猜出接下来的 `K = 4` 个字；
- **并行验证（Verify）**：让“大模型老板”用 **1 次前向计算**，把当前字连同猜出来的 4 个草稿字一共 **5 个位置一次性全部批改完**；
- **合并与修正**：猜对的全部直接接受，遇到第一个猜错的位置老板亲手改对，再让实习生接着往下猜！

```text
  [1. 极速起草 Draft (~1.5 ms)]
  上下文: "今天的天气" ─► 草稿器串行猜出 K=4 个字:
    [猜1: "真"] -> [猜2: "的"] -> [猜3: "很"] -> [猜4: "热"]

  [2. 大模型单次前向并行验证 Verify (~20.5 ms)]
  5 个位置一次性送入大模型，并行算出真实分布 p_0 .. p_4：
    位置 0 ("真"): 通过! (接受)
    位置 1 ("的"): 通过! (接受)
    位置 2 ("很"): 通过! (接受)
    位置 3 ("热"): 打回! (拒绝采样修正为 "不错"，丢弃后续)

  [3. 最终产出]
  1 次大模型前向耗时，无损吐出 4 个 Token: "真" "的" "很" "不错"！
```

### 七、数学无损的核心：拒绝采样（Rejection Sampling）全推演

很多工程师第一次听说投机解码，第一反应都是怀疑：“让一个小模型去猜词，生成质量不会变差、模型不会变笨吗？”

答案是斩钉截铁的：**不会！通过拒绝采样（Rejection Sampling）算法，投机解码最终输出的概率分布与大模型老老实实一个字一个字算出来的分布，在数学上严格等价**（注：工程上受 GPU 浮点归约非确定性影响，输出未必逐比特一致，但分布无偏）！

下面用最直观的概率推导和具体数字走查一遍，你一分钟就能彻底信服：

假设在某个位置，目标大模型给出的真实概率分布是 **`p(x)`**，草稿模型给出的猜测分布是 **`q(x)`**，且草稿模型实际猜出了词 `x`。
1. **如果 `p(x) ≥ q(x)`**（大模型比草稿模型更看好这个词）：以 **100% 概率直接接受** `x`！
2. **如果 `p(x) < q(x)`**（草稿模型过度自信了）：生成 `[0, 1)` 均匀随机数 `r`，仅当 **`r < p(x) / q(x)`** 时接受 `x`；否则**拒绝** `x`！
3. **一旦拒绝，从残差分布修正采样**：把草稿模型“少猜了概率”的那些词收集起来，构成归一化残差分布 **`p'(x) = norm(max(0, p(x) - q(x)))`**，从中采样出 1 个补偿词作为最终结果，并丢弃该位置之后的所有草稿。
4. **全中彩蛋（Bonus Token）**：如果 `K` 个草稿词全部通过验证，别忘了大模型一次算了 `K + 1` 个位置，第 `K + 1` 个位置的真实分布 `p_K` 已经顺手算出来了！直接再免费采样出第 `K + 1` 个 **Bonus Token**！

**我们来代入一组具体数字验证为什么总概率 100% 守恒**：
假设词表只有两个词 `A` 和 `B`：
- 大模型真实分布：`p(A) = 0.6`，`p(B) = 0.4`；
- 草稿模型分布：`q(A) = 0.8`（过度自信），`q(B) = 0.2`（低估了 B）。

算一下经过上述规则后，最终输出 `A` 和 `B` 的总概率：
- **最终输出 `A` 的概率**：只有草稿猜了 `A`（概率 0.8）且被接受（概率 `p(A)/q(A) = 0.6/0.8 = 0.75`）时才输出 `A` → `0.8 × 0.75 = 0.60 = p(A)`！
- **最终输出 `B` 的概率**：
  - 路径 1：草稿猜了 `B`（概率 0.2）且被直接接受（因 `p(B) > q(B)`，接受率 100%）→ `0.20`；
  - 路径 2：草稿猜了 `A`（概率 0.8）但被拒绝（拒绝率 `1 - 0.75 = 0.25`），进入残差分布 `max(0, p - q)`：词 `A` 残差为 `0`，词 `B` 残差为 `0.4 - 0.2 = 0.2`，归一化后 100% 采样出 `B` → `0.8 × 0.25 × 1.0 = 0.20`；
  - 两条路径相加：`0.20 + 0.20 = 0.40 = p(B)`！

数学上严丝合缝！哪怕草稿模型猜得再离谱，最终输出分布依然分毫不差地等于大模型本身，绝不掉一点智商。

如果草稿单步平均接受率为 `α`（例如 `α = 0.8`），猜测步数 `K = 4`，则单次验证平均期望产出 Token 数为：
`E[tokens] = (1 - α^(K+1)) / (1 - α) = (1 - 0.8^5) / (1 - 0.8) ≈ 3.36 个 Token`！

> **vLLM V1 实践补充**：在 vLLM V1 中，EAGLE / MTP 起草器默认以贪心方式提出草稿（不传 `draft_probs`，等价于把 `q` 视为 one-hot 分布——即 100% 概率押在单个预测词上，以目标概率 `p(x)` 直接接受），N-gram 同样无 `q` 分布；而在贪心解码（温度参数 `temperature = 0`，即关闭随机采样）下，拒绝采样退化为最简单的 `argmax`（直接取最高分候选词）精确比对。

### 八、vLLM V1 的四大起草器家族与工程实现

早期投机解码需要单独部署一个同族小模型（如 Llama-8B 配 Llama-70B），不仅多占显存、还得操心两个模型的词表和 KV Cache 同步。在当前模块化重构后的 vLLM V1（`vllm/v1/worker/gpu/spec_decode/`）中，起草器生态已经演进到四大主力路线：

| 起草路线 | 工作原理 | 额外显存与耗时 | 典型平均接受步数与最佳场景 |
| :--- | :--- | :--- | :--- |
| **EAGLE / EAGLE-3** | 复用目标模型隐状态的轻量起草架构：EAGLE-1/2 接单层解码头（共享 Embedding 与 LM Head）；**EAGLE-3 进一步融合浅/中/深多层隐状态** | 轻量（70B 目标模型约 0.8B+），起草耗时 < 1.5 ms，支持独立 CUDA Graph | 接受率极高（均产 **2.5~4.0** 字/步），通用对话与代码全能首选 |
| **MTP（Multi-Token Prediction）** | 原生利用模型自带的多步预测头（如 DeepSeek-V3/R1 训练时内置的 MTP 模块），无需训练外部草稿模型 | 极小（原生权重自带） | 均产 **2.0~3.0** 字/步，DeepSeek 系列开箱即用 |
| **N-gram / Suffix 匹配** | **零额外模型参数！** 直接从当前 Prompt 和已生成历史里检索重复出现的连续 N 个词元（N-gram）片段作为草稿 | **0 字节额外权重**，耗时微秒级 | 代码补全、文档改写、RAG 摘录等高重复场景轻松 **2×~3×** 提速 |
| **独立小模型（Standalone AR）** | 用同词表独立自回归（AR）小模型（如 Qwen-0.5B 搭 Qwen-72B）起草 | 需额外显存与独立 KV Cache | 通用但维护成本偏高，正逐步被 EAGLE / MTP 替代 |

#### 两个硬核源码级工程细节与运维提示
1. **全 GPU Triton N-gram 扫描**：在当前重构后的 GPU Runner（`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py`）中，vLLM 摒弃了早期 CPU 侧匹配，直接用 **Triton GPU 内核**在显存里并行扫描整条历史序列，巧妙地把 `(匹配长度 n, 匹配位置 pos)` 编码成一个 64 位整数 `cand = n × (L + 1) + pos + 1`，用一次 GPU 归约 `tl.max` 就在几微秒内找出“最长且最靠右”的最佳草稿匹配！
2. **超大词表验证防 OOM 保护**：现代模型词表越来越大（如 Qwen/Llama-3 超过 128K~152K）。在 64 并发验证 `K = 5`（6 位置）时，FP32（32 位单精度浮点，每数值 4 字节）Logits 约占 `64 × 6 × 152K × 4 B ≈ 233 MB`；而一旦并发飙到 **512+** 且叠加多份采样中间缓冲，FP32 Logits 瞬间就会膨胀至数 GB 触发 OOM！因此 `rejection_sampler.py` 内置了 **`MAX_CHUNK_BYTES = 1 GB`** 的自动分块验证机制（`_iter_request_chunks`），按请求边界切分批验证，既保住显存红线，又不拆散单条请求的采样一致性。
3. **快速上线与选 `K` 建议**：通过 `--speculative-config '{"method":"eagle3","model":"...","num_speculative_tokens":3}'` 即可启用；线上用 Prometheus 指标 `vllm:spec_decode_num_accepted_tokens_per_pos` 监控各位置接受率，`K` 通常选 **3~5**（过大反而增加起草耗时与拒绝浪费）。

### 九、核心权衡：低并发神器 vs 高并发累赘

投机解码不是无脑开启的“免费午餐”，它的收益高度依赖当前系统的 **Batch Size（算术强度位置）**：

```text
  加速比 / 吞吐变化
    ^
 2.5| ★ 低并发 (B=1~16): 算力严重富余，验证 K+1 字几乎不加耗时
    |   单用户吐字速度 (1/TPOT) 暴涨 1.8×~3.0×！
 1.5|        \
    |         \
 1.0|----------\---------------- 盈亏平衡点 (约 B≈32~64，视 K 而定)
    |           \
 0.7|            ★ 高并发 (B=128+): 算力已饱和，猜错草稿浪费 FLOPs
    |              系统总吞吐反而下降！
    +---------------------------------------------► 并发 Batch Size
```

#### 工程实践：EAGLE 与 `lookahead` 槽位的协同细节

在 vLLM V1 中，为了把投机解码和第 01~03 篇的统一调度器、分页显存与 CUDA Graph 严丝合缝地融合在一起，引擎做了两处极其漂亮的协同：
1. **统一进 `Scheduler` 的追赶公式**：调度器根本不需要为投机解码写一套独立的验证调度逻辑！每步起草器产出 `K` 个草稿 Token 后，只需写入 `request.spec_token_ids`，目标长度 `num_tokens_with_spec` 自动增加 `K`，下一步 `Scheduler.schedule()` 自然就会给这个请求分配 `1 + K` 个 Token 预算和对应的物理块槽位；
2. **EAGLE 的 `lookahead` 前瞻槽位**：由于 EAGLE/MTP 起草器本身也有自己的轻量 KV Cache，如果在验证前不给它提前留好块表槽位，连续多步起草时就会越界。第 01 篇提到的 `allocate_slots()` 五段式布局中的第 5 段 **`lookahead`**，正是专门为 EAGLE/MTP 预留的前瞻物理槽位——验证结束后，未通过的草稿槽位直接被下步覆盖，绝不浪费物理块！

- **什么时候必开**：交互式低延迟场景（如 Coding Copilot、个人助理、VIP 专线），并发不高（`B ≤ 32`），核心诉求是把单用户吐字速度从 30 tok/s 拉到 80~100 tok/s。
- **什么时候慎开/关闭**：离线大批量吞吐集群或并发已打满 128+ 的高负载服务（GPU 算力本身已经逼近 Roofline 拐点），此时再烧算力去验证会被拒绝的草稿 Token，反而会让总吞吐下滑、延迟升高。此外，在极高 `temperature`（极度随机发散的创意写作）下，草稿接受率会明显下降，收益也会缩水。

---

## 十、本章小结

- **APC（自动前缀缓存）** 依托 PagedAttention 的物理块与链式哈希，用 `gc_untrack` 无 GC 字典和侵入式 LRU 链表实现了 O(1) 零成本前缀复用，在多轮对话、Coding Agent 和 RAG 场景下可将 TTFT 削减 **5×~10×**、Prefill 算力消耗砍掉 **70%+**——但切记**静态内容置前、动态变量置尾**。
- **投机解码（Speculative Decoding）** 利用 Decode 阶段闲置的 Tensor Core 算力，通过 EAGLE / MTP / 全 GPU Triton N-gram 起草配合数学 100% 无损的拒绝采样，在低中并发场景下可将单用户吐字速度提升 **1.5×~3×**。

至此，单机单卡和单实例内部的全部核心秘密我们已经彻底打通。但当模型膨胀到 70B 甚至 671B（如 DeepSeek-V3/R1），一张 80 GB 显卡连权重都装不下；或者线上并发飙到数千 QPS 需要跨机协同、独立扩缩容 Prefill 与 Decode 池时，系统架构该如何演进？下一章我们迈入集群世界——**多维分布式并行（TP/PP/DP/EP/CP）、PD 分离与三大引擎终极选型**。


---

<a id="part-6"></a>

## 05 分布式并行、PD 分离与引擎终极选型：从多卡协同到超大规模推理集群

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


---

<a id="part-7"></a>

## 06 生产调优、容量估算、故障排障与 Top 10 深度 FAQ

读懂架构原理只是上半场，真正检验一名基础设施工程师功力的，是**上线前的容量规划**、**面对复杂业务的参数调优**，以及**凌晨三点告警响起时的快速排障**。

本章将前六章的全部原理浓缩为四份可直接落地到生产环境的硬核实战手册：**显存与吞吐定量估算公式、vLLM V1 核心 CLI 参数调优矩阵、Prometheus 可观测性与故障排障剧本，以及 Top 10 架构与面试高频深度 FAQ**。

---

## 一、生产 GPU 显存、并发上限与吞吐/延迟定量估算

上线任何大模型服务前，切忌靠“先启动试试，OOM 了再改参数”的盲猜法。用下面四步精确公式，5 分钟就能在纸面上算出准确的机器配比与并发天花板。

### 1. 精确 KV Cache 字节公式（MHA / GQA / MLA）

先记住两条放之四海而皆准的显存公式：

```text
  [标准 MHA / GQA 模型]
  单 Token KV 字节数 = 2 × L × H_kv × D_head × B_kv

  [DeepSeek-V2 / V3 / R1 等 MLA 模型]
  单 Token KV 字节数 = L × (d_c + d_R) × B_kv
```

参数说明：`L` = Transformer 层数；`H_kv` = KV 头数；`D_head` = 单头维度；`d_c` = MLA 压缩潜向量维度（DeepSeek-V3 为 512）；`d_R` = MLA 解耦 RoPE 维度（DeepSeek-V3 为 64）；`B_kv` = KV 数据类型字节数（BF16/FP16 为 **2 字节**，FP8 为 **1 字节**）。

### 2. 实战算例 1：Llama-3-70B 部署在 4×H100 (80 GB) 上能扛多少并发？

已知 Llama-3-70B 结构参数：`L = 80`，`H_kv = 8`（GQA），`D_head = 128`，参数量 70B。

- **第 1 步：算单 Token KV 体积（BF16, `B_kv = 2`）**
  `2 × 80 × 8 × 128 × 2 = 327,680 字节 ≈ 320 KB / Token`
- **第 2 步：算可用 KV Cache 总显存池**
  - 4×H100-80GB 总物理显存 = `320 GB`；
  - 设置 `--gpu-memory-utilization 0.90` → vLLM 可用预算 = `288 GB`；
  - 扣除 BF16 模型权重：`70B × 2 B ≈ 140 GB`（TP=4 每卡 35 GB）；
  - 扣除中间激活值、CUDA Graph 缓冲与 PyTorch 运行时开销：每卡约留 `5 GB`（4 卡合计 ~20 GB）；
  - **净剩 KV Cache 显存池** ≈ `288 - 140 - 20 = 128 GB`（每卡约 32 GB）。
- **第 3 步：算最大可容纳 Token 总数与并发上限**
  - 池中可存总 Token 数 ≈ `128 GB ÷ 320 KB ≈ 419,430 Tokens`（约 26,214 个 16-Token 物理块）；
  - 假设线上业务平均单请求总上下文长度（Prompt + Output）为 **4,096 Tokens**：
    **理论并发天花板** ≈ `419,430 ÷ 4,096 ≈ 102 条并发请求`；
  - 若开启 **`--kv-cache-dtype fp8`**（`B_kv = 1`，每 Token 降至 160 KB）：
    净剩 KV 显存池可存总 Token 数直接翻倍至 **~838,860 Tokens**，4K 平均长度下的并发天花板瞬间跃升至 **~204 条**！
- **第 4 步：用 Roofline 算理论下界、实测延迟与 QPS 换算**
  - **Decode TPOT 估算**：每张 H100 SXM 峰值 HBM3 带宽为 **3.35 TB/s**（真实内核通常能跑出峰值的 **70%~80%**，即 ~2.5 TB/s）。TP=4 下单卡需读权重 `35 GB`：理论 100% 峰值仅搬运权重下界为 `35 GB ÷ 3.35 TB/s ≈ 10.4 ms`，按 75% 有效带宽并加上 160 次 NVLink AllReduce（约 2~3 ms）和 KV 读取，**实际 `Batch = 1` TPOT 约 17~20 ms（~50~58 tokens/s）**。换成 4×A100-80GB（峰值 2.0 TB/s，有效 ~1.5 TB/s），实际单请求 TPOT 约 **25~30 ms**。
  - **Prefill TTFT 估算**：计算量约 `2 × N_params × prompt_tokens`。例如 70B 模型在 4×H100（~3.96 PFLOPS 峰值，实测 MFU 按 65% ≈ 2.57 PFLOPS）上算 4,096 Token 的 Prompt：`2 × 70B × 4,096 ÷ 2.57 PFLOPS ≈ 223 ms`（纯计算耗时，不含排队）。
  - **并发上限 ≠ QPS（利特尔法则 Little's Law）**：`QPS ≈ 并发数 ÷ 单请求平均端到端耗时`。以上面 102 条并发为例，若平均每条请求生成 500 字（耗时 ~12 秒），则系统可持续支撑 `102 ÷ 12 ≈ 8.5 QPS`！

### 3. 实战算例 2：DeepSeek-V3 (671B FP8) 在 8×H200 (141 GB) 上的精确估算

已知 DeepSeek-V3 结构参数：`L = 61`，MLA 潜维 `d_c + d_R = 512 + 64 = 576`，总参数 671B（其中路由专家约 654B，其余约 17~20B 为 MLA 权重、3 层稠密 FFN、共享专家、Embedding 与 LM Head）。
- **部署在单机 8×H200-141GB（总显存 1,128 GB）采用 DP=8 (Attention) + EP=8 (MoE)**：
  - **别漏算非路由权重的跨卡复制！** 在 DP Attention（每 DP 副本 TP=1）下，只有 ~654B 路由专家均分到 8 卡（每卡 ~82 GB），而 MLA / 稠密层 / 共享专家 / Embedding / LM Head（FP8 约 **17~20 GB**）必须在**每张卡完整复制一份**！因此每卡实际权重约 **~100 GB**（全机合计 ~800 GB，而非简单除以 8 的 84 GB/卡）；
  - 90% 预算 = `1,015 GB`；扣除 ~800 GB 权重与 ~75 GB 激活/CUDA Graph/通信开销，**全机净剩 KV 显存池约 `140 GB`**（每卡 ~17.5 GB）；
  - 单 Token MLA KV 体积（BF16）：`61 × 576 × 2 = 70,272 B = 68.6 KB`（FP8 下仅 **34.3 KB**）；
  - **并发天花板**：8 卡互不复制 KV，BF16 下全机可存约 **`209 万 Tokens`**（16K 上下文并发约 **127 条**）；开启 FP8 KV Cache 后可存约 **`418 万 Tokens`**（16K 上下文并发跃升至 **~255 条**）！
  - **对比纯 TP=8（不开 DCP）**：虽然纯 TP=8 每卡权重确实只有 ~84 GB（单卡净剩 KV 池约 ~33 GB），但因 MLA 潜向量在 8 卡全量复制 8 份，全机有效 KV 容量仅等于单卡的 33 GB（比 DP+EP 的 140 GB 缩水 **4× 以上**）！若业务必须用纯 TP 压低单请求延迟，务必叠加 **`--decode-context-parallel-size`（DCP）** 消除 MLA KV 重复复制。

---

## 二、vLLM V1 核心 CLI 参数与调优矩阵

以下所有参数名称与默认值均已核对 vLLM V1 源码（`vllm/config/`）：

| CLI 参数 | V1 默认值 | 生产调优指南与常见误区 |
| :--- | :--- | :--- |
| `--gpu-memory-utilization` | `0.9` | 独占卡可提到 `0.92~0.95` 榨干 KV 池；若 CUDA Graph 捕获 OOM 降至 `0.85`；也可用 `--kv-cache-memory-bytes` 精确指定 KV 字节数 |
| `--max-model-len` | 模型上限 | 决定单条满长请求能否塞进 KV 池及块表/缓冲区大小（注意启动 Profile 激活显存主要取决于 `max_num_batched_tokens`），按业务上限显式调小更稳妥 |
| `--max-num-batched-tokens` | **动态决定**（H100 `vllm serve`: `8192`，离线 `LLM`: `16384`；中小卡 `2048`/`8192`） | **TTFT vs ITL 核心旋钮**：追求极稳 ITL 主动调低至 `1024~2048`；离线高吞吐设 `8192~16384`；切忌过小（<512）导致长文本反复读 KV |
| `--max-num-seqs` | **动态决定**（H100 `vllm serve`: `1024`；中小卡 `256`；裸 Config `128`） | 控制最大并发运行数与 `InputBuffers` 大小；显存紧、防抢占风暴时适当调低 |
| `--enable-prefix-caching` / `--block-size` | `True` / `16`（MLA 等可为 64） | 多轮、RAG、Agent 保持开启 APC；`block_size` 保持默认即可兼顾碎片、访存与缓存命中 |
| `--enable-chunked-prefill` / `--long-prefill-token-threshold` | `True` / `0`（不限） | 大预算（8192）下可设 `--long-prefill-token-threshold 2048` 防单个超长 Prompt 饿死其他请求 |
| `--kv-cache-dtype` / `--calculate-kv-scales` | `auto` / `False` | H100 / Ada（L40S 等架构）/ Blackwell 强烈推荐 `fp8` 使 KV 翻倍；若模型未自带校准缩放因子，默认 scale=1.0，可开 `--calculate-kv-scales` 动态计算保精度 |
| `-tp` / `-pp` / `-dp` / `--decode-context-parallel-size` | `1` / `1` / `1` / `1` | 硬约束为 `num_attention_heads % tp == 0`（`num_kv_heads` 需整除 `tp` 或被 `tp` 整除并复制）；纯 TP 跑 MLA 时可配 DCP 避免 KV 复制 |
| `--enable-expert-parallel` / `--enable-eplb` | `False` / `False` | 超大 MoE 配合 `-dp` 开启 EP（自动按 `tp×dp` 推导），高负载下可开 `--enable-eplb` 动态均衡热门专家 |
| `--quantization` | `None` | H100/H200 首选 `fp8`（W8A8，即 8 位权重配 8 位激活，算力翻倍）；A100 等无 FP8 核心的卡可选 `awq`/`gptq`（W4A16，即 4 位整型权重配 16 位激活，压低 Decode 搬运带宽） |
| `--speculative-config` | `None` | JSON 配置：如 `{"method":"eagle3","model":"...","num_speculative_tokens":3}` 或 `{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_max":4}` |
| `--compilation-config` / `--async-scheduling` | 默认 `FULL_AND_PIECEWISE` | 保持默认即可；显存极紧可缩减捕获档位；开启 `--async-scheduling` 可大幅压缩步间 GPU 气泡（上线前按版本核对与 PP/结构化输出的兼容性） |
| `--kv-transfer-config` / `--reasoning-parser` | `None` / `None` | PD 分离用 `--kv-transfer-config` 挂 NIXL/Mooncake/LMCache；DeepSeek-R1 等思考模型用 `--reasoning-parser` 联动结构化输出 |

### 四大典型业务场景推荐参数模板

```text
  1. 实时交互对话 / 语音助手（主动调低预算压极稳 ITL）
     --max-num-batched-tokens 1024  --max-num-seqs 128
     --enable-prefix-caching  --async-scheduling
     （注：H100 默认为 8192，设 1024 是主动降预算保 ITL；
      低并发可加 EAGLE 投机解码把吐字速度翻倍）

  2. 企业级长文档 RAG / Coding Agent（高前缀复用 + 扛长上下文）
     --max-model-len 32768  --max-num-batched-tokens 4096
     --long-prefill-token-threshold 2048  --kv-cache-dtype fp8
     --enable-prefix-caching  （前端网关务必配 KV-Aware 前缀亲和路由！）

  3. 离线大批量推理 / 数据标注（极致总吞吐，不敏感单步抖动）
     --max-num-batched-tokens 16384  --max-num-seqs 512
     --gpu-memory-utilization 0.94  --kv-cache-dtype fp8
     （关闭投机解码；单卡装得下时优先拉满 DP 实例数）

  4. DeepSeek-V3 / R1 超大 MoE 生产集群（8×H200 单机为例）
     --data-parallel-size 8  --enable-expert-parallel
     --kv-cache-dtype fp8  --max-num-batched-tokens 4096
     --speculative-config \
       '{"method":"deepseek_mtp","num_speculative_tokens":1}'
```

---

## 三、线上可观测性与五大高频故障排障手册

vLLM V1 原生暴露了丰富的 `/metrics` Prometheus 监控端点（源码位于 `vllm/v1/metrics/loggers.py`）。线上看板至少必须盯紧以下 10 个核心指标：

| Prometheus 指标名 | 指标含义 | 告警红线与诊断意义 |
| :--- | :--- | :--- |
| `vllm:time_to_first_token_seconds` | 首字延迟 TTFT 直方图 | 飙升时先拆分对比 `request_queue_time_seconds`（排队）与 `request_prefill_time_seconds`（纯计算） |
| `vllm:inter_token_latency_seconds` | 字间延迟 ITL 直方图 | P99 出现尖刺通常源于 `max_num_batched_tokens` 过大、抢占风暴或 NCCL 通信抖动 |
| `vllm:request_time_per_output_token_seconds` | 单请求平均 TPOT | 反映整体 Decode 流畅度；随 Batch 增大而平缓上升属正常物理规律 |
| `vllm:kv_cache_usage_perc` | GPU KV 物理块占用率（0~1） | **长期 > 0.90 是显存告急前兆**，随时可能引爆抢占风暴 |
| `vllm:num_requests_running` | 当前正在 GPU 上运行的并发数 | 结合 `kv_cache_usage_perc` 判断瓶颈在显存容量还是 `max_num_seqs` 上限 |
| `vllm:num_requests_waiting` | 排队等待接入的请求数 | 持续积压说明集群算力或显存已过载，需扩容或限流 |
| `vllm:num_preemptions_total` | 累计触发重算式抢占的次数（Counter） | **正常生产应接近 0！** 只要 `rate(...)` 持续跳涨，说明 KV 池严重超载 |
| `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` | APC 前缀缓存命中 / 查询 Token 累计值 | 用 PromQL（Prometheus 查询语言）`rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])` 算实时命中率；多轮/Agent 低于 40% 必有异常 |
| `vllm:kv_block_idle_before_evict_seconds` | 缓存块从归零到被驱逐的存活时间（需开启 `--kv-cache-metrics`） | 极短（如 < 5 秒）说明 KV 池太小，热前缀还没来得及被下一轮复用就被顶掉了 |
| `vllm:spec_decode_num_accepted_tokens_per_pos` | 投机解码各草稿位置的累计接受数 | 监控平均接受率；若第 1 位置接受率跌破 40%，说明当前业务不适合开投机解码 |

> **压测与底层诊断工具箱**：上线前务必用官方 `vllm bench serve`（或 `guidellm`）按真实 Prompt/Output 分布压测 Goodput；看 GPU 真实计算利用率时看 **DCGM `TENSOR_ACTIVE` / MFU** 而非容易误导的 `nvidia-smi` `GPU-Util`；排查多卡通信故障时加环境变量 **`NCCL_DEBUG=INFO`** 确认走的是 NVLink/SHM 还是回退了慢速 Socket。

### 五大高频生产故障排查剧本

#### 故障 1：抢占与重算风暴（Preemption Storm）
- **现象**：`vllm:kv_cache_usage_perc` 死死贴在 98%~100%，`vllm:num_preemptions` 疯狂递增，TTFT 和 P99 ITL 同时暴涨 5× 以上，GPU 算力明明满载，有效输出吞吐却断崖暴跌。
- **根因**：并发涌入大量长输出请求，物理块池被瞬间吃干；调度器不断踢出老请求释放块、过两步显存一松又接纳进来重算、算到一半又被踢出，陷入**显存抖动（Thrashing）**死循环。
- **根治方案**：
  1. 开启 `--kv-cache-dtype fp8` 立刻把物理块容量翻倍；
  2. 适当调低 `--max-num-seqs`（限制同时放进 `running` 队列的请求数，宁可在 `waiting` 队列优雅排队，绝不放进来互相踩踏）；
  3. 提高 `--gpu-memory-utilization`（如 0.90 → 0.93）或横向扩容实例。

#### 故障 2：启动阶段 CUDA Graph 捕获 OOM
- **现象**：模型权重加载成功，Profile 摸底也通过了，但在打印 `Capturing CUDA graphs` 进度条到一半时进程直接 `CUDA out of memory` 崩溃。
- **根因**：`--gpu-memory-utilization` 设得太满（如 0.95~0.98），留给 CUDA Graph 录制多档位内部私有显存池和临时工作区的余量不足；或者 `--max-num-seqs` 过大导致持久化 `InputBuffers` 和捕获图显存膨胀。
- **根治方案**：
  1. 将 `--gpu-memory-utilization` 下调 0.03~0.05（例如降至 `0.88`）；
  2. 通过 `--compilation-config` 减少过密的 `cudagraph_capture_sizes` 档位，或按真实业务收紧 `--max-model-len` 与 `--max-num-seqs`。

#### 故障 3：前缀缓存（APC）命中率断崖跌至 0%
- **现象**：明明是多轮对话或同一份系统提示词，但监控里 `prefix_cache_hits / prefix_cache_queries` 几乎为 0，TTFT 居高不下。
- **排查与根治**：
  1. **头号杀手——动态字段置前**：抓包检查发给模型的完整 Prompt 开头，是否塞了动态时间戳、UUID、随机顺序的 Tool JSON 列表（Python 字典序列化键序不稳定！）。务必固定 Tool 定义顺序，把所有动态字段移到 Prompt 最末尾；
  2. **多副本无亲和路由**：检查上游 Nginx / Envoy / Gateway 是否在把同一个 Session 的多轮请求随机轮询到不同的 DP 实例，切换为前缀感知路由（KV-Aware Router）；
  3. **KV 池过小导致缓存早夭**：查看 `vllm:kv_block_idle_before_evict_seconds`，若只有几秒说明缓存还没等到用户下一轮发消息就被新流量挤出 LRU 队列，需扩大 KV 显存或挂载 LMCache / Mooncake 二级缓存。

#### 故障 4：TP 多卡 NCCL AllReduce 抖动、吞吐远不及预期
- **现象**：70B 模型跑在 4 卡或 8 卡 TP 上，单步 TPOT 比理论值慢 3× 以上，偶发几百毫秒卡顿。
- **排查与根治**：
  1. 运行 `nvidia-smi topo -m` 检查卡间互联拓扑：确认是否是 `NV#`（NVLink 直连）；注意 `PIX`（同一 PCIe 交换机下，通常支持 P2P）尚可，但如果显示 `PHB`（经过 CPU 主机桥 Host Bridge）或 `SYS`（跨 CPU 插槽 Socket 走慢速 QPI/UPI 处理器互联总线），TP 通信性能必然崩盘——务必将 TP 组绑定在同一 NUMA（非统一内存访问，即单个 CPU 直连的本地硬件域）/ NVLink 域内；
  2. 检查容器启动参数是否缺少 `--ipc=host` 或 `/dev/shm`（Linux 共享内存文件系统，NCCL 与多进程 SHM 队列的默认挂载点，容器默认仅 64 MB 极易撑爆）过小（过小通常直接引发 NCCL 报错崩溃，可用 `NCCL_DEBUG=INFO` 定位）；
  3. 检查是否有其他进程争抢 PCIe/NVLink 带宽或 CPU 绑核冲突。

#### 故障 5：P99 TTFT / ITL 偶发毛刺（均值很好看，长尾很难看）
- **现象**：平均 TPOT 只有 25 ms，但 P99 ITL 动辄飙到 300~500 ms。
- **排查与根治**：
  1. 若日志显示当时有超长 Prompt 到达：调小 `--max-num-batched-tokens`（如从 8192 降至 2048）或设置 `--long-prefill-token-threshold 1024`；
  2. 若业务大量使用动态生成的 JSON Schema 结构化输出：首次遇到全新 Schema 时请求会在 `WAITING_FOR_FSM` 等待后台线程编译语法树（拉长自身 TTFT），业务侧应复用标准 Schema 模板以命中编译缓存；
  3. 检查 Python 循环 GC 停顿（排查常驻大对象或确认 `gc.freeze()` 生效）及前端 API 进程 CPU 利用率：高并发短文本下如果单个前端 `AsyncLLM` 进程的分词/反分词打满单核，用 `--api-server-count` 拉起多前端进程分担压力。

---

## 四、Top 10 架构设计、生产排障与面试高频深度 FAQ

以下 10 个问题几乎覆盖了大模型推理系统评审、线上排障与高级系统工程师面试中最高频、最容易踩坑的硬核考点，每个问题直接给出斩钉截铁的结论与底层逻辑。

### Q1：vLLM V1、SGLang、TensorRT-LLM 到底该怎么选？
**结论**：通用多模型平台与稳健生产首选 **vLLM V1**；聚焦少数顶流模型（DeepSeek/Qwen/Llama）的复杂多轮 Agent、树状分支与强模板 JSON 优先评估 **SGLang**；单一固定巨量流量模型跑在最新 NVIDIA 旗舰卡且有专职 CUDA 团队再选 **TensorRT-LLM**。
- vLLM V1 凭借统一调度器、Piecewise CUDA Graph 和无敌的模型/硬件广度（Dense/MoE/VLM/Mamba），综合工程风险最低；SGLang 的 RadixAttention + Jump-Forward 在特定 Agent 负载下优势鲜明；TRT-LLM 编译门槛和迭代成本最高，但单卡极限压榨仍有 10%~15% 优势。

### Q2：为什么 vLLM V1 砍掉了 V0 的 Swap-to-CPU，坚持重算式抢占？
**结论**：并非重算在所有场景都比 Swap 快，而是出于**架构极简、抢占本应极稀少、以及 APC 前缀缓存兜底**三大压倒性工程考量（若需冷 KV 卸载主机内存，V1 改由 `OffloadingConnector` / LMCache 插件承接）。
- 按精确算账，4×H100 上全量重算 8K 上下文 70B 模型需 ~1.15 PFLOP（峰值 ~290 ms，实测 400~600 ms），反而慢于 PCIe Gen5 单程换出 640 MB（~13~25 ms）。但砍掉 Swap 彻底消除了 `swapped` 队列、CPU 块池与异步拷贝状态机，极大简化了 V1 调度器；且在健康集群中抢占极少发生，即便偶发，被逆序释放的物理块大多仍留在 APC 缓存里，恢复时可直接命中前缀、只重算末尾一小段！

### Q3：开启 FP8 KV Cache 会让模型变笨吗？精度与吞吐怎么权衡？
**结论**：在绝大多数对话、总结、RAG 与代码任务中，**FP8（尤其是 `fp8_e4m3`，即 4 位指数 + 3 位尾数的高精度 8 位浮点格式，配合校准后的缩放因子）几乎无感知精度损失**，却能直接换来 **KV 显存容量翻倍（并发翻倍）+ Decode 读 KV 显存带宽减半**，性价比极高。
- 实操坑点：如果模型权重里**没有自带校准好的 KV scale**，vLLM 默认会使用 `scale = 1.0`（可能导致动态范围大的模型轻微掉点），建议加上 **`--calculate-kv-scales`** 动态计算缩放因子或先做离线校准；若极少数敏感层仍有波动，还可通过 `kv_cache_dtype_skip_layers` 跳过敏感层仅量化其余层。

### Q4：为什么 DeepSeek-V3 这样的 MoE 模型要用 EP + DP Attention，而不是纯 TP？
**结论**：两个核心原因——**避免 MLA KV Cache 冗余复制** + **避免把小专家矩阵切得太碎损失 GEMM 效率**。
- MLA 的压缩潜向量被所有注意力头共享，纯 TP=8 会把同一份 KV 复制 8 份；改用 Attention DP 后每卡独立存自己那批请求的 KV（配合 EP 把 256 个专家分散到各卡、汇聚全集群大 Batch 做高效密集 GEMM），有效容量与吞吐双双起飞。（若业务因低延迟诉求必须用纯 TP，也可配合 `--decode-context-parallel-size` 解决 MLA KV 复制问题。）

### Q5：PD 分离的 KV 传输（NIXL / Mooncake）瓶颈在哪？什么时候千万别上？
**结论**：唯一瓶颈是**跨节点网络带宽**（普通 25G TCP 传几 GB KV 要几秒，彻底失效；必须配 400G IB / RoCE GPUDirect RDMA 异步传输）。
- **什么时候千万别上**：小规模集群（1~2 台机）、无 RDMA 网络、或以短 Prompt（< 2K）为主的业务。强上 PD 分离只会导致 P/D 池配比失衡、一边忙死一边闲死，且运维复杂度暴增；此时单机开 Chunked Prefill + APC 完胜。

### Q6：为什么单卡能装下模型时，DP=4 的总吞吐通常显著高于 TP=4？
**结论**：TP 每层都要做 2 次全局同步 AllReduce（80 层就是 160 次），必然要交通信税和木桶同步等待；而 DP=4 四个副本完全独立运行、**零跨卡通信开销**，且能各自独立处理不同 Batch 长度。
- 只有两个理由让你开 TP：（1）单卡显存根本装不下模型权重或留不出足够 KV 空间；（2）业务对单请求绝对延迟（TTFT/TPOT）有硬 SLA，愿意牺牲集群总吞吐来叠加多卡 HBM 带宽。

### Q7：投机解码为什么在低并发神效，到了高并发反而拖垮总吞吐？
**结论**：看**等效验证 Token 数 `B × (K + 1)`** 相对于 Roofline 拐点的位置！
- 低并发（如 `B = 8, K = 3`）时，等效 Token 数仅 `8 × 4 = 32 << 295`（H100 BF16 拐点），GPU 仍处于显存带宽受限区，并行验证 `K + 1` 个草稿几乎是“白嫖闲置算力”，单用户吐字速度翻 2×~3×；
- 高并发（如 `B = 128, K = 3`）时，虽然纯 Decode（`B = 128`）本身还在带宽区，但一旦乘上 `K + 1 = 4`，等效验证 Token 数瞬间飙到 **`128 × 4 = 512 > 295`**，把这一步硬生生推过拐点撞进算力密集区（且 Attention KV 读取也随 `K + 1` 膨胀）！此时每猜错并丢弃一个草稿 Token，都是在真金白银地烧算力拉长步长，导致系统总有效吞吐反降。

### Q8：为什么开了 APC 自动前缀缓存，线上命中率还是 0%？
**结论**：90% 的情况逃不出三个原因：（1）**System Prompt 开头放了动态变量**（时间戳、UUID、无序 JSON 键），链式哈希第 0 块就变了导致整条链路全盘击穿；（2）**多实例负载均衡没有开前缀亲和路由**，多轮对话被打散到不同节点；（3）**Prompt 太短不够 1 个 `block_size`（16 Token）**或 KV 池太小导致刚缓存就被 LRU 顶掉。

### Q9：Piecewise CUDA Graph 和 Full CUDA Graph 有什么区别？冷启动慢怎么解？
**结论**：vLLM 支持 `NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY` 与默认的 **`FULL_AND_PIECEWISE`** 五种模式。Full CUDA Graph 把包含 Attention 在内的整步前向录成 1 张大图（在 FA3 等支持后端上甚至可捕获混批），发射开销最低；**Piecewise CUDA Graph** 在 Attention 边界切开，把非 Attention 段落录成静态子图、Attention 留给动态内核，通用性最强。默认 `FULL_AND_PIECEWISE` 对均匀 Decode 走 Full、对混批走 Piecewise。
- 冷启动慢的解法：把 `~/.cache/vllm/torch_compile_cache` 挂载到持久卷或打进预热镜像可跳过漫长的 `torch.compile` 编译（注意：该缓存只存编译产物，CUDA Graph 录制本身每次重启仍需重新执行，耗时通常十余秒）。

### Q10：开启结构化输出（JSON Schema / 正则）会不会拖慢推理？遇到 DeepSeek-R1 这类 `<think>` 思考模型怎么办？
**结论**：在语法缓存命中后的稳态运行期额外开销很小，且通过 `--reasoning-parser` 原生兼容思考模型；但**首次遇到动态新 Schema 时仍有编译等待开销**。
- `StructuredOutputManager` 把 XGrammar/Guidance 语法编译放进后台线程池异步完成（首次编译期间该请求停留在 `WAITING_FOR_FSM` 会增加自身 TTFT，对应前文故障 5）；进入运行后，`EngineCore.step()` 趁 GPU 算前向的间隙并行填充合法 Token 位掩码，把绝大多数掩码计算藏在前向阴影里；
- 面对 `<think>...</think>` 思考模型，启动时配置 **`--reasoning-parser`**（如 `deepseek_r1`），`StructuredOutputManager` 会在思考阶段完全放开自由推理，检测到退出思考标签后才精确施加 JSON 语法约束！

---

至此，从第 00 篇的 GPU 硬件物理定律，到第 01~05 篇的分页显存、统一调度、V1 零开销引擎、前缀缓存与投机解码、多维分布式与 PD 分离，再到本章的定量估算与生产排障，你已经完整掌握了现代大语言模型推理引擎的绝大部分核心知识体系。如需随时速查全书涉及的任何缩写、指标与底层机制，请翻阅附录 **[术语表与速查手册（Glossary）](glossary.md)**。


---

<a id="part-8"></a>

## 术语表与速查手册（Glossary）

本附录汇总了全书涉及的 LLM 推理性能指标、Transformer 与注意力机制、GPU 硬件与 Roofline 模型、KV Cache 分页与前缀缓存、批处理调度与投机解码、vLLM V1 引擎内部组件，以及分布式并行与 PD 分离核心术语。每条均提供中英文对照、零门槛通俗解释、具体实例与对应章节指引，方便在阅读电子书或日常排障时随时速查。

---

## 一、核心性能与 SLO 指标

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **TTFT** | Time To First Token | **首字延迟**。从用户发出请求到客户端收到第 1 个生成字的时间（= 排队时间 + Prefill 计算时间）。例如交互式对话通常要求 TTFT ≤ 1 秒。 | 第 00、02、06 篇 |
| **TPOT** | Time Per Output Token | **每输出字平均耗时**。生成阶段平均每个 Token 的时间（不含首字）。例如 `TPOT = 25 ms` 等价于每秒吐出 `40 tokens/s`。 | 第 00、05、06 篇 |
| **ITL** | Inter-Token Latency | **字间延迟**。相邻两个输出 Token 之间的真实瞬时间隔。平均值可能很好看，但长 Prompt 插队会导致 **P99 ITL** 出现秒级卡顿尖刺。 | 第 00、02、06 篇 |
| **Throughput** | Token Throughput | **系统总吞吐**。单位时间内全机/全集群合计处理的 Token 总数（tokens/s），直接决定单百万 Token 的 GPU 成本。 | 第 00、02、06 篇 |
| **Goodput** | SLO-Attained Throughput | **有效吞吐**。在同时满足 TTFT 与 TPOT/ITL 服务等级协议（SLA）前提下能达到的最大吞吐，比盲目刷峰值吞吐更贴近线上真实价值。 | 第 00、06 篇 |

---

## 二、Transformer 与注意力架构

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **Autoregressive** | Autoregressive Generation | **自回归生成**。大模型每次只能预测下 1 个 Token，将其拼回末尾后再预测再下一个，循环直到吐出 EOS 结束符。 | 第 00 篇 |
| **Prefill** | Prefill Phase | **预填充阶段**。一次性并行处理全部输入 Prompt Token，填满初始 KV Cache 并吐出第 1 个字。属于**算力密集型（Compute-Bound）**。 | 第 00、02 篇 |
| **Decode** | Decode Phase | **解码阶段**。从第 2 个字开始，每次仅输入 1 个新 Token 推演下一个字，却要搬运全部权重与历史 KV。属于**显存带宽密集型（Memory-Bound）**。 | 第 00、02 篇 |
| **Causal Mask** | Causal Attention Mask | **因果掩码**。Decoder-only 模型中每个 Token 只能看到自己和之前的 Token，不能偷看后面；这保证了相同前缀的 KV Cache 数学上 100% 等价。 | 第 00、04 篇 |
| **MHA** | Multi-Head Attention | **多头注意力**。Query 头数与 KV 头数 1:1 相等（如 64 Q 头配 64 KV 头），KV Cache 体积最庞大。 | 第 00、06 篇 |
| **GQA** | Grouped-Query Attention | **分组查询注意力**。多个 Q 头共享一组 KV 头。如 Llama-3-70B 有 64 个 Q 头但仅 8 个 KV 头，KV Cache 直接缩小 8 倍（320 KB/Token）。 | 第 00、06 篇 |
| **MLA** | Multi-head Latent Attention | **多头潜在注意力**（DeepSeek-V2/V3/R1 核心）。把 K、V 压缩成低维潜向量存储（512+64 维），671B 模型单 Token KV 仅 ~68.6 KB（BF16）。 | 第 00、01、05、06 篇 |
| **SWA** | Sliding Window Attention | **滑动窗口注意力**（如 Gemma/Mistral）。每个 Token 只关注最近 W 个历史 Token，滑出窗口的旧 KV 块可提前释放并用 `null_block` 占位。 | 第 01 篇 |
| **MoE** | Mixture of Experts | **混合专家模型**（如 DeepSeek-V3 256 个专家每次仅激活 8 个）。总参数极大但单 Token 激活参数少，分布式部署需配合专家并行（EP）。 | 第 00、05、06 篇 |
| **Mamba / SSM** | State Space Model | **状态空间模型**。不存随长度增长的 KV Cache，而是维护固定尺寸的循环状态（Recurrent State）；vLLM V1 通过混合协调器将其与注意力层统一管理。 | 第 01、03 篇 |

---

## 三、GPU 硬件与系统性能模型

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **HBM** | High Bandwidth Memory | **高带宽显存**。GPU 主显存（如 H100 SXM 80 GB，带宽 3.35 TB/s；A100 80 GB，带宽 2.0 TB/s），存放模型权重与 KV Cache。 | 第 00、06 篇 |
| **Tensor Core** | NVIDIA Tensor Core | GPU 内部专为矩阵乘加（GEMM）设计的专用计算核心（H100 BF16 算力达 989 TFLOPS）。 | 第 00 篇 |
| **Roofline 模型** | Roofline Model | **屋顶线性能模型**。刻画硬件受限于“显存带宽斜坡”还是“算力平顶”的模型。H100 BF16 拐点（Ridge Point）为 `989 ÷ 3.35 ≈ 295 FLOPs/Byte`。 | 第 00、02、04 篇 |
| **Arithmetic Intensity** | Arithmetic Intensity (AI) | **算术强度**（每搬运 1 字节显存执行的浮点运算次数）。BF16 Decode 线性层 `AI ≈ Batch Size`，故 B=1 极度受限带宽，凑大 Batch 才能喂饱算力。 | 第 00、02 篇 |
| **GEMM / GEMV** | General Matrix Multiply / Matrix-Vector | **矩阵乘矩阵 / 矩阵乘向量**。Prefill 是高算术强度的 GEMM；单请求 Decode 退化为低算术强度的 GEMV。 | 第 00 篇 |
| **Coalesced Access** | Coalesced Memory Access | **合并访存**。GPU 同一线程束（Warp）内的相邻线程访问连续对齐的 32/128 字节显存段，合并为极少数 HBM 事务；配合单线程 128-bit 向量加载（如 `reshape_and_cache_flash_kernel`）打满带宽。 | 第 01 篇 |
| **Kernel Launch Overhead** | CUDA Kernel Launch Overhead | **算子启动开销**。CPU 通过 Python 发射单个 CUDA Kernel 约耗 5~15 μs；80 层模型近千算子累计可达 5~15 ms，必须靠 CUDA Graph 消除。 | 第 03 篇 |
| **NVLink** | NVIDIA NVLink | 单机多卡间超高带宽直连总线（H100 单卡双向达 900 GB/s），是机内张量并行（TP）每层 2 次 AllReduce 不卡顿的物理前提。 | 第 05、06 篇 |
| **GPUDirect RDMA** | GPUDirect Remote Direct Memory Access | 允许跨机 InfiniBand / RoCE 网卡绕过 CPU 内存直接读写另一台机器的 GPU 显存，是 PD 分离毫秒级搬运 GB 级 KV Cache 的生命线。 | 第 05 篇 |

---

## 四、KV Cache、显存分页与前缀缓存

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **KV Cache** | Key-Value Cache | **键值缓存**。缓存历史 Token 各层的 K 和 V 向量，以空间换时间避免 Decode 重复算历史；高并发下常占 GPU 显存 50%~80%。 | 第 00、01、06 篇 |
| **PagedAttention** | Paged Attention | **分页注意力**。将 OS 虚拟内存分页搬进 GPU：把 KV 切成固定物理块（如 16 Token），用块表映射非连续显存，将碎片浪费从 60%+ 压到 < 4%。 | 第 01 篇 |
| **Block Table** | Block Table | **块表（页表）**。每个请求持有的逻辑块号到物理块号映射表，如 `[7, 2, 5]`，支持按需分配与满块零拷贝共享。 | 第 01 篇 |
| **`slot_mapping`** | Token Slot Mapping | 一维整数数组，直接给出每个待算 Token 写入物理块池的槽位号（`block_id × block_size + offset`）；Padding 假 Token 设为 `-1` 供内核自动跳过。 | 第 01、03 篇 |
| **CoW（V0 历史）** | Copy-on-Write | **写时复制**。早期 vLLM V0 用于多分支共享未满尾块；**vLLM V1 已彻底移除 CoW**，改为前端扇出子请求 + APC 共享满块、尾块各自独立分配。 | 第 01 篇 |
| **APC** | Automatic Prefix Caching | **自动前缀缓存**。vLLM V1 默认开启，对满载物理块算链式哈希，跨请求实现单块 O(1)（单请求 O(块数)）前缀 KV 复用。 | 第 01、04、06 篇 |
| **Hash Chaining** | Chain Hashing | **链式哈希**。`hash(parent_hash, curr_tokens, extra_keys)`，确保第 k 块命中时前面所有上下文一字不差，`extra_keys` 用于隔离多模态图片与 LoRA。 | 第 04 篇 |
| **`BlockPool`** | Physical KV Block Pool | vLLM V1 物理块总管，内含侵入式双向链表 `FreeKVCacheBlockQueue`（无哈希块插队头 LIFO 复用，缓存块插队尾 LRU 淘汰）与无 GC 字典 `BlockHashToBlockMap`。 | 第 01、04 篇 |
| **`null_block`** | Null Placeholder Block | 物理块号 `block_id = 0` 的全局唯一占位块（`is_null = True`），用于滑动窗口注意力（SWA）滑出窗口后的前端占位，永不回收。 | 第 01 篇 |
| **RadixAttention** | Radix Tree Prefix Caching | SGLang 的前缀缓存结构，用压缩前缀树（基数树）存可变长 Token 边，动态分裂节点并深度配合 LPM 最长前缀优先调度。 | 第 04、05 篇 |

---

## 五、批处理、调度与投机解码

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **Continuous Batching** | Iteration-Level Continuous Batching | **迭代级连续批处理**。每吐 1 个字（每步）动态增删请求：谁吐完 EOS 立刻踢出释放块，队列新请求立刻补位，消灭静态批处理木桶效应。 | 第 02 篇 |
| **Chunked Prefill** | Chunked Prefill | **分块预填充**。按每步全局 `token_budget`（随硬件动态默认，如 H100 `vllm serve` 为 8192）把长 Prompt 切片，与在线 Decode 混在同一次前向传播里跑，大幅削平 P99 ITL 尖刺。 | 第 02、06 篇 |
| **Token Budget** | Per-Step Token Budget | 单步最大可调度总 Token 数（由 `--max-num-batched-tokens` 控制），是平衡 TTFT（预算大更低）与 ITL（预算小更稳）的核心旋钮。 | 第 02、06 篇 |
| **Preemption** | Recomputation Preemption | **重算式抢占**。KV 物理块耗尽时暂停最晚进入/最低优先级的请求，归还其物理块并将 `num_computed_tokens` 归零插回等待队头；V1 已淘汰慢速 Swap-to-CPU。 | 第 02、06 篇 |
| **Speculative Decoding** | Speculative Decoding | **投机解码**。轻量起草器一次猜出 K 个词，大模型单次前向并行验证 K+1 个位置，利用 Decode 闲置算力实现低并发 1.5×~3× 吐字提速。 | 第 04、06 篇 |
| **Rejection Sampling** | Rejection Sampling | **拒绝采样**。投机解码的数学无损保证：按 `min(1, p/q)` 接受草稿，拒绝时从残差分布 `norm(max(0, p-q))` 修正采样，分布与原模型 100% 等价。 | 第 04 篇 |
| **EAGLE / MTP / N-gram** | Draft Speculators | vLLM V1 三大主力轻量起草器：EAGLE 复用大模型隐状态挂单层预测头；MTP 用 DeepSeek 原生多步预测头；N-gram 用全 GPU Triton 内核零参数匹配历史片段。 | 第 04 篇 |
| **Structured Output** | Guided / Constrained Decoding | **结构化输出**。通过 XGrammar/Guidance 生成合法 Token 位掩码（Bitmask）强制输出合规 JSON/正则；V1 支持与前向并行算掩码并联动 `ReasoningParser` 适配 `<think>`。 | 第 03、05、06 篇 |

---

## 六、vLLM V1 引擎与编译运行时组件

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **`AsyncLLM`** | Async Frontend Engine | V1 前端 API 进程入口，专职 HTTP 接入、`InputProcessor` 分词、`OutputProcessor` 增量反分词与 `stop_strings` 中止检测，彻底不抢核心调度 GIL。 | 第 03 篇 |
| **`EngineCoreProc`** | Engine Core Process | V1 独立核心调度进程，通过 ZMQ + `msgspec` 后台线程收发请求与输出，主线程跑极简 `run_busy_loop()`，全程零文本编解码与 HTTP 杂活。 | 第 03 篇 |
| **Persistent Batch** | Persistent Input Batch | **持久化批处理**。Worker 本地常驻 `RequestState` 与预分配固定地址 GPU 张量 `InputBuffers`，每步只应用调度器发来的 `CachedRequestData` 增量 Diff。 | 第 03 篇 |
| **`AsyncScheduler`** | Asynchronous Lookahead Scheduler | 借助 `num_output_placeholders` 占位符，在 GPU 算第 N 步时提前调度第 N+1 步并提交队列，第 N 步采样结果在 GPU 侧原地回填，实现零气泡重叠。 | 第 03 篇 |
| **CUDA Graph** | CUDA Graph Capture & Replay | 将一串 GPU 算子预录为静态执行图，运行时 CPU 仅发 1 条 `replay()` 即可触发整串算子，彻底消灭数毫秒的 Kernel Launch 开销。 | 第 03、06 篇 |
| **Piecewise CUDA Graph** | Piecewise CUDA Graph | vLLM V1 核心编译绝技：在 Attention 边界切开 `torch.compile` 计算图，把占 90% 的非 Attention 段落录成静态图，让动态 Chunked Prefill 混批也能享受图加速。 | 第 03、06 篇 |
| **`gc_untrack({})`** | Python GC Untracking | 将只存原子类型（`bytes`/`int`）的超大缓存字典（如 `BlockHashToBlockMap._cache`）从 Python 循环 GC 中摘除，消除数十毫秒的 STW 延迟毛刺。 | 第 04、05 篇 |
| **`unique_reply_rank`** | Unique Reply Rank RPC | TP 多卡协同执行时，仅由指定 Rank（如 Rank 0）向 `EngineCore` 回传 `ModelRunnerOutput`，其余卡免回传，直接砍掉 87.5%（TP=8）冗余 IPC 载荷。 | 第 03 篇 |

---

## 七、分布式并行与 PD 分离

| 术语 | 英文全称 | 通俗解释与工程实例 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **TP** | Tensor Parallelism | **张量并行**。按列/行切分单层矩阵（ColumnParallel + RowParallel），每层仅 2 次 AllReduce，依赖机内 NVLink，用于突破单卡显存墙与压低单请求 TPOT。 | 第 05、06 篇 |
| **PP** | Pipeline Parallelism | **流水线并行**。按层数切分到多机，仅做点对点 Send/Recv，通信量极小；配合 `AsyncScheduler` 的 `decode_stagger = pp_size` 隐藏跨机流水气泡。 | 第 05 篇 |
| **DP** | Data Parallelism | **数据并行**。起多个独立副本分摊流量，零跨卡通信税；单卡装得下模型时总吞吐永远高于 TP。 | 第 05、06 篇 |
| **EP** | Expert Parallelism | **专家并行**。将 MoE 的几十上百个专家分散到不同卡，通过 All-to-All 路由分发 Token；与 Attention DP 组合（DP Attention + EP）是 DeepSeek-V3/R1 最佳实践。 | 第 05、06 篇 |
| **EPLB** | Expert Parallelism Load Balancing | **专家动态负载均衡**。监控 MoE 热门专家热度并动态复制或重排，防止单张卡因过热成为拖累全集群的慢节点。 | 第 05 篇 |
| **DCP / PCP** | Decode / Prefill Context Parallelism | **上下文并行**。DCP 在 TP 组内按序列长度切分 KV、AllGather Q 并用 LSE 合并，专治超长上下文与 MLA+TP 的 KV 冗余复制问题。 | 第 05、06 篇 |
| **PD 分离** | Prefill-Decode Disaggregation | 将 Prefill 池（高算力压 TTFT）与 Decode 池（高带宽稳 ITL）物理拆解为独立集群，各自独立扩缩容，通过 RDMA 传输 KV Cache。 | 第 05、06 篇 |
| **`KVConnectorBase_V1`** | V1 Pluggable KV Connector | vLLM V1 标准双侧插件抽象，支持请求级异步 RDMA Pull/Push（**NIXL**）与逐层异步流水线（**LMCache** / P2P-NCCL），并已对接 **Mooncake** 等后端。 | 第 05、06 篇 |

