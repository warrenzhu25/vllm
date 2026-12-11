> **在线阅读**：[单页完整版 Markdown（浏览器直接预览）](vllm-blog-full.md) · [Kindle EPUB 下载（2:1 等宽字体）](vllm-blog-zh-CN.epub) · [进阶：源码导读系列](../study-guide/README.md)

# vLLM（V1 架构）原理与架构设计：从零读懂大模型推理引擎的核心权衡

> 面向普通软件工程师的原理与架构设计系列。不需要懂 CUDA 编程，也不需要背诵 Transformer 公式——在打开源码之前，先把大模型推理的每一层瓶颈、设计直觉和架构取舍讲透。

---

## 为什么要先看这组原理博客？

如果你曾经把一个开源大模型（比如 Llama 或 Qwen）部署到 GPU 服务器上，大概率遇到过这些令人困惑的现象：

- 明明模型权重只占了 16 GB 显存，80 GB 的 A100 显卡却只能同时服务寥寥几个并发请求，动不动就显存溢出（OOM）。
- 明明 GPU 算力高达几百 TFLOPS，看监控却发现生成文字时 GPU 利用率低得可怜，像一台开着法拉利引擎却在早高峰堵车的跑车。
- 同样一个用户问“你好”，有时 50 毫秒就吐出第一个字，有时却要干等好几秒——仅仅因为旁边正好有另一个用户发了一篇万字长文。

直接一头扎进几万行 Python、C++ 和 CUDA 混合的源码，很容易迷失在进程通信、张量切片和算子分发里。本系列博客旨在充当**源码前的原理导游**：用操作系统虚拟内存、CPU 时间片调度、浏览器缓存等所有软件工程师都熟悉的类比，配合清晰的 ASCII 架构图与竞品对比，先把现代 LLM 推理引擎的通用套路与 vLLM V1 架构的工程取舍讲明白。

---

## 阅读路线图

本系列共 6 篇，每篇都严格遵循同一条认知路径：**零门槛前置背景 → 现有方案痛点与竞品对比 → 核心设计原理与架构权衡 → 性能收益与适用边界 → 下一步源码入口**。

| 章节 | 文件 | 核心主题 | 你将搞懂的问题 |
| :--- | :--- | :--- | :--- |
| 第 00 篇 | [00-why-vllm.md](00-why-vllm.md) | 为什么需要 vLLM | 自回归生成的“冰火两重天”（Prefill vs Decode）、显存墙从何而来、vLLM 与 SGLang / TensorRT-LLM 的格局 |
| 第 01 篇 | [01-paged-attention-and-kv-cache.md](01-paged-attention-and-kv-cache.md) | PagedAttention 与 KV Cache | 为什么 KV Cache 会吃掉 50%~80% 显存？如何借鉴 OS 虚拟内存分页把显存浪费从 60% 压到 4% 以下 |
| 第 02 篇 | [02-continuous-batching-and-chunked-prefill.md](02-continuous-batching-and-chunked-prefill.md) | 连续批处理与分块 Prefill | 静态批处理为何会堵车？Chunked Prefill 如何用时间片切分平衡首字延迟 TTFT 与吐字间隔 ITL |
| 第 03 篇 | [03-v1-engine-architecture-and-zero-overhead.md](03-v1-engine-architecture-and-zero-overhead.md) | vLLM V1 架构重写 | 为什么 Python CPU 调度会拖垮昂贵的 GPU？多进程 ZMQ 隔离、零开销调度循环与持久化 Batch 如何破局 |
| 第 04 篇 | [04-prefix-caching-and-speculative-decoding.md](04-prefix-caching-and-speculative-decoding.md) | 自动前缀缓存与投机解码 | 多轮对话与长系统提示词如何避免重复计算？“小模型草拟 + 大模型批改”如何突破显存带宽物理极限 |
| 第 05 篇 | [05-distributed-inference-and-tradeoffs.md](05-distributed-inference-and-tradeoffs.md) | 分布式推理与选型对比 | 张量并行 TP、PD 分离（Prefill/Decode 解耦）的原理与代价，以及 vLLM、SGLang、TensorRT-LLM 的终极选型指南 |

---

## 全链路全景图（先建立直觉）

贯穿本系列的核心主线，就是一个用户请求从进入 API 服务到流式吐出每一个字（Token）的完整旅程：

```text
  用户 HTTP 请求 (Prompt 文本)
        │
        ▼  [第 03 篇] 前端进程 (AsyncLLM) 分词 & ZMQ IPC 转发
  Token ID 序列
        │
        ▼  [第 04 篇] 自动前缀缓存 (APC) 哈希匹配，复用已有 KV 块
  待计算 Token 流
        │
        ▼  [第 02/03 篇] V1 统一调度器 (Chunked Prefill + Continuous Batching)
  按 Token Budget 切分的混合批次
        │
        ▼  [第 01/03 篇] GPU Worker 持久化 Batch + PagedAttention 非连续显存读写
  新一代 Token (可选：[第 04 篇] 投机解码一次验证多个 Token)
        │
        ▼  [第 05 篇] 多卡张量并行 (TP) / PD 分离跨节点协同
  流式反分词并逐字返回给用户
```

读完这 6 篇后，你可以无缝衔接配套的源码导读 [../study-guide/README.md](../study-guide/README.md)，带着清晰的架构地图逐层验证每一处工程实现。
