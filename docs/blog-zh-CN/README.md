> **在线阅读**：[单页完整版 Markdown（浏览器直接预览）](vllm-blog-full.md) · [Kindle EPUB 下载（2:1 等宽字体）](vllm-blog-zh-CN.epub) · [进阶：源码导读系列](../study-guide/README.md)

# vLLM V1 原理与架构设计：从零吃透大模型推理引擎的底层机制与生产实战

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
