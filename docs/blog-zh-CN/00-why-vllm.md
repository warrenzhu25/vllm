# 00 为什么需要 vLLM：大模型推理的硬件物理定律、显存墙与推理引擎格局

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
