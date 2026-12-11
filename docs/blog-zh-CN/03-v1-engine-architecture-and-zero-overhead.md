# 03 vLLM V1 架构重写：多进程隔离、零开销调度循环与持久化 Batch 如何消除 Python CPU 瓶颈

前两篇讲的都是 GPU 里的故事：分页显存、连续批处理、分块预填充。你可能会觉得：既然 GPU 已经榨干了，vLLM 为什么还要大动干戈，把整个核心引擎从 V0 彻底重写成 V1 呢？

答案让很多工程师大跌眼镜：**随着 H100、B200 这类新一代 GPU 越来越快，真正卡死大模型的居然不再是 GPU，而是指挥 GPU 干活的 Python CPU 代码**！

---

## 一、前置背景知识（零门槛）

### 1. GPU 和 CPU 是怎么配合干活的？

你可以把 GPU 想象成一个手速快到离谱的**超级流水线工厂**，而 CPU 是站在门口发指令的**工头**。

每次推理走一步（吐出一个字），CPU 工头需要做一堆琐碎的杂活：接 HTTP 网络包、把中文句子切成分词编号（Tokenize）、跑一遍调度算法决定这步算哪些请求、把几十个请求的块表和参数拼装成张量（Tensor）传给 GPU，最后再把 GPU 算出来的新 Token 编号翻译回文字（Detokenize）推给前端。

GPU 干完这一步矩阵计算，在 H100 上跑一个 8B 小模型，可能只需要 **3 到 5 毫秒**。如果 CPU 工头磨磨蹭蹭花了 **4 毫秒**才把下一步的指令准备好，GPU 就得在原地白白发呆！监控里就会看到明显的“GPU 气泡（Bubble）”。

### 2. Python 的 GIL 与“每步重做”诅咒

vLLM 的控制面是用 Python 写的（为了无缝对接 PyTorch 和庞大开源模型生态）。但 Python 有全局解释器锁（GIL），多线程无法真正并行利用多核 CPU；再加上频繁创建和销毁 Python 对象、每一步把完整请求列表重新打包成 NumPy/PyTorch 数组，很容易把单核 CPU 打满到 100%，让价值几十万的 GPU 干等着。

---

## 二、现有方案的痛点与竞品对比

### vLLM V0 的三大历史包袱

在老版 V0 架构里，HTTP API 服务、分词/反分词、调度器和主推理循环常常挤在同一个 Python 进程里（或存在沉重的同步序列化开销）：

1. **前端杂活抢占调度 CPU**：只要并发高一点，FastAPI 收发 JSON、分词和流式反分词就会死死抢占 Python GIL，导致核心调度循环卡顿，GPU 出现大量空闲气泡。
2. **每步全量重传与重建张量**：即使 Batch 里 32 个请求有 31 个在连续吐字、状态几乎没变，V0 依然在每一步把整个 Batch 的所有元数据、采样参数、块表从头到尾重新构建一遍，再传给 Worker。
3. **CUDA Graph 与 Chunked Prefill 难以兼得**：为了减少 CPU 逐个发射几百个 CUDA 算子的开销，大家会用 **CUDA Graph**（把一整串 GPU 指令提前录成“宏脚本”，运行时 CPU 一条指令一键回放）。但传统整图 CUDA Graph 要求输入形状完全固定，一旦遇上长度动态变化的 Chunked Prefill 混合批次，就很难直接套用。

| 对比维度 | vLLM V0（旧架构） | vLLM V1（新架构） | SGLang | TensorRT-LLM |
| :--- | :--- | :--- | :--- | :--- |
| 进程隔离 | API 与调度耦合较紧，GIL 竞争明显 | 多进程彻底解耦（前端 AsyncLLM + ZMQ IPC + EngineCore） | 多进程解耦（Tokenizer / Scheduler / Detokenizer 分离） | C++ 核心多线程并发，无 Python GIL 掣肘 |
| Batch 状态维护 | 每步全量重建输入元数据与张量 | 持久化 Batch + 仅传增量 Diff（谁进来、谁离开） | 轻量级状态维护 + 异步重叠调度 | C++ 原生内存池与预分配缓冲 |
| CPU 与 GPU 重叠 | 同步等待较多，存在明显 GPU 气泡 | 零开销异步循环（GPU 算第 N 步，CPU 提前排第 N+1 步） | 经典的 Zero-Overhead Batch Scheduler（前瞻一步调度） | C++ 异步执行流水线 |
| 图编译与加速 | 仅 Decode 支持静态 CUDA Graph | `torch.compile` + Piecewise 分段 CUDA Graph（兼容混排） | 静态 Decode CUDA Graph + FlashInfer 深度融合 | TensorRT 编译期整图融合（极快但编译耗时） |

---

## 三、核心设计原理与架构权衡

vLLM V1 为了把 CPU 开销压到接近于零，一口气落地了四项硬核工程设计：

### 1. 多进程彻底隔离：把“杂活”赶出核心循环

V1 把整个服务按职责硬拆成互不干扰的独立进程，进程之间通过超低延迟的 **ZeroMQ（ZMQ）进程间通信** 传递消息：

```text
  [API 前端进程: AsyncLLM]             [核心调度进程: EngineCore]            [GPU Worker 进程们]
  +------------------------+           +--------------------------+          +-----------------------+
  | FastAPI HTTP 接入      |           | 极简主循环 (死磕调度):    |          | 持久化 InputBatch     |
  | Tokenizer 分词         | == ZMQ ==>| 1. 接收新请求            | == RPC =>| 仅应用增量 Diff       |
  | Detokenizer 增量反分词 | <== ZMQ ==| 2. 跑统一调度器          | <== 回传 | Piecewise CUDA Graph  |
  | 流式 SSE 推送给用户    |           | 3. 下发增量调度结果      |          | GPU 极速矩阵前向计算  |
  +------------------------+           +--------------------------+          +-----------------------+
       (吃掉所有文本与网络开销)             (无任何文本处理，极速纯数值)           (GPU 永不空转)
```

前端进程专门伺候网络 I/O 和字符串编解码；`EngineCore` 进程眼不见心不烦，全程只和纯整数 Token ID 打交道，彻底摆脱了前端高并发带来的 GIL 抖动。

### 2. 持久化 Batch（Persistent Batch）与增量 Diff

观察一个 64 并发的在线推理服务就会发现：从第 100 步走到第 101 步，这 64 个请求里通常有 **62 个还是老面孔**，只不过每个人都多长了 1 个新字；顶多 1 个老请求结束了，1 个新请求插进来。

V1 抓住了这个局部性规律：
- GPU Worker 侧常驻一块**预先分配好的持久化缓冲区**（Persistent InputBatch），一直记着当前正在跑的请求状态、块表和采样参数。
- 每走一步，`EngineCore` 调度器不再把 64 个请求全量打包发过去，而是**只发送一份极小的增量补丁**（Delta / Diff）：比如“删掉槽位 5 的请求 A，把新请求 B 塞进槽位 5，其余 62 个请求原地推进 1 个 Token”。
- Worker 收到后，原地做极少的数组切片更新即可直接发车，CPU 构造输入数据的耗时骤降一个数量级！

### 3. 异步调度循环：让 CPU 跑在 GPU 前面

如果 CPU 非要死等 GPU 把第 N 步的采样结果算完、传回主机内存，才开始规划第 N+1 步的调度，那么 CPU 思考的那 1~2 毫秒里，GPU 永远在干等。

V1 的异步调度器打破了这种串行等待：**当 GPU 正在埋头计算第 N 步时，CPU 立刻假设这些请求都还没说完，先用一个“占位符”提前把第 N+1 步的调度方案、块分配和指令全准备妥当并排进 GPU 指令队列**！等 GPU 算完第 N 步，真正的 Token ID 写进显存，第 N+1 步无缝接上执行，把 CPU 延迟彻底隐藏在 GPU 计算时间背后。

### 4. 分段 CUDA Graph（Piecewise CUDA Graph）

前面提到，Chunked Prefill 的批次里既有变长的 Prefill 切片，又有 Decode Token，没法直接用传统的整图 CUDA Graph。

vLLM V1 配合 PyTorch 2 的 `torch.compile` 玩了一手极其巧妙的**分段捕获**：
- 整个大模型里，只有 **Attention 算子** 的内部计算模式随变长上下文剧烈变化；其余 90% 的线性层（MLP、QKV 投影、归一化）只关心总 Token 数。
- 于是 V1 把计算图按 Attention 层作为边界“切开”：所有非 Attention 的大段算子依然录制成 **CUDA Graph** 高速回放，遇到 Attention 边界时切回灵活的高性能内核（FlashAttention / FlashInfer），算完立刻无缝切回下一段 CUDA Graph！

### 5. 核心架构权衡：简洁性与工程复杂度的平衡

- **进程拆分与增量状态同步**大幅消除了 Python CPU 瓶颈，但也意味着调试链路变长（跨 ZMQ 进程），且调度器与 Worker 两侧的状态必须严格一致（一旦 Diff 对不上就会算错或崩溃）。
- **异步前瞻调度**压榨出了极限吞吐，但当某个请求恰好在第 N 步吐出结束符（EOS）时，提前多排的一步可能会浪费极少量算力——这是一笔极其划算的交易：用不到 1% 的偶发浪费，换取了全程 100% 的 GPU 饱和度。

---

## 四、性能收益与适用边界

- **真实收益**：相比老版 V0，vLLM V1 在相同硬件和模型下，仅靠架构重写就带来了 **1.5x 到 1.7x 的核心吞吐提升**；尤其是在小模型（7B/8B）、高并发短文本或视觉多模态（VLM）这类原本极易被 CPU 拖后腿的场景里，GPU 利用率能从 60% 左右直接拉升至接近满载，且 **ITL（字间延迟）抖动大幅收敛**。
- **适用边界**：
  - 首次启动服务时，`torch.compile` 和分段 CUDA Graph 捕获会增加数十秒到一两分钟的冷启动预热时间（可通过磁盘缓存编译产物缓解）。因此 V1 更适合**常驻在线推理服务**，而不适合频繁启停的几秒钟短命 Serverless 函数。

---

## 五、下一步看源码

如果你想顺着代码追踪 `AsyncLLM`、ZMQ 通信、`EngineCore` 主循环以及 `GPUModelRunner` 的持久化缓冲区与分段 CUDA Graph 实现，请阅读源码导读：[01-architecture-and-v1-engine.md](../study-guide/01-architecture-and-v1-engine.md) 与 [04-gpu-model-runner-cuda-graphs-and-kernels.md](../study-guide/04-gpu-model-runner-cuda-graphs-and-kernels.md)。
