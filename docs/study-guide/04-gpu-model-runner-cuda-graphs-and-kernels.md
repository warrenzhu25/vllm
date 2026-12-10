# 第 4 章：GPUModelRunner、CUDA Graph 与高性能内核

## 4.1 Worker 侧的核心挑战：消除每一步的 CPU 与启动开销

在第 3 章中，调度器算出了这一步要跑哪些请求、每个请求算几个 Token，把轻量级的 `SchedulerOutput` 发给了 GPU Worker。接下来接棒的就是 **`GPUModelRunner`**（注意：在当前最新 vLLM V1 源码中，早期的 `gpu_model_runner.py` 已经模块化重构为 `vllm/v1/worker/gpu/` 目录，主入口位于 `vllm/v1/worker/gpu/model_runner.py`）。

在 GPU 上执行一次前向推理，如果不做极致优化，会遇到三大隐形杀手：

1. **张量重复分配与 CPU->GPU 拷贝开销**：如果每一步都重新用 Python `list` 拼装 `input_ids`、`positions`、`block_table`，再调 `torch.tensor(..., device="cuda")`，不仅触发高频显存分配，还会让 CPU 花大量时间序列化数据。
2. **CUDA Kernel 启动开销（Launch Overhead）**：一个 80 层的 Transformer 模型前向传播包含几百上千个小算子（RMSNorm、RoPE、线性投影、残差相加、SiLU、Attention 等）。如果每个算子都由 Python 逐个发起 CUDA Launch（每次约 5-15 微秒），在中小 Batch 的 Decode 阶段，**CPU 发指令的速度甚至赶不上 GPU 算完的速度**，导致 GPU 出现大量缝隙。
3. **动态形状与 CUDA Graph 的矛盾**：**CUDA Graph** 可以把一整串算子录制（Capture）成一张静态执行图，运行时 CPU 只需发 1 次 `graph.replay()` 就能启动整套算子，彻底消灭启动开销。但 CUDA Graph 有个死规矩——**图内所有张量的显存地址和形状必须完全固定，且不支持复杂的动态控制流**。而 Chunked Prefill 场景下，每一步混在一起的 Prefill 长度、Decode 数量、KV 页表都在剧烈变化，传统整图 CUDA Graph 根本抓不住！

vLLM V1 用一套组合拳漂亮地同时解决了这三个问题：
- **持久化 GPU 缓冲区（`InputBuffers` + `RequestState`）**：启动时一次性在 GPU 上预分配好固定地址的静态大张量，每一步只把增量 Diff 原地写入固定地址，既省去分配开销，又天然满足 CUDA Graph 对固定输入地址的要求。
- **`torch.compile` + 分段 CUDA Graph（Piecewise CUDA Graph）**：把整个 Transformer 计算图在 **Attention 算子边界切开**——Attention 之外的线性层、Norm、激活、MoE 全部做算子融合并录制成 Piecewise CUDA Graph（只依赖总 Token 数 `num_tokens`，不管内部怎么混排 Prefill/Decode！）；而动态变化剧烈的 Attention 算子则按需以 Eager 模式执行，或对纯 Decode 批次启用 Full CUDA Graph。
- **多后端 Attention 与手写 C++/CUDA/Triton 内核**：针对不同硬件和模型结构自动路由到 FlashAttention、FlashInfer、FlashMLA 或 Triton 算子，并用手写向量化 CUDA 内核处理 KV Cache 写入。

---

## 4.2 Attention 后端家族与自定义 CUDA 内核

在 `vllm/v1/attention/backends/` 下，vLLM V1 为不同场景准备了高度专化的注意力后端：

| 后端模块 | 源码路径 | 核心适用场景与优势 |
| :--- | :--- | :--- |
| **FlashAttention** | `vllm/v1/attention/backends/flash_attn.py` | NVIDIA Ampere/Hopper（FA2 / FA3）主力通用后端，同时支持变长 Chunked Prefill 与 Paged KV Cache |
| **FlashInfer** | `vllm/v1/attention/backends/flashinfer.py` | 针对高并发 Decode、FP8 KV Cache 与多种注意力变体做了极致调度优化的模板库 |
| **FlashMLA / MLA 家族** | `vllm/v1/attention/backends/mla/flashmla.py` 等 | 专为 DeepSeek-V2/V3/R1 的多头潜在注意力（MLA）优化，支持权重吸收（Weight Absorption）与稀疏注意力 |
| **Mamba / 线性注意力** | `mamba_attn.py` / `mamba2_attn.py` / `gdn_attn.py` | 服务混合架构大模型中的 SSM / 线性注意力层，维护循环状态而非传统 KV |
| **Triton Unified Attention** | `vllm/v1/attention/backends/triton_attn.py` | 纯 Python Triton 编写的跨平台通用后端，方便快速原型与非标准 Head 维度支持 |

而在 Attention 真正开始计算之前，每一步新算出来的 Key 和 Value 向量必须先按照页表写进非连续的物理块里。这个高频热路径由 `csrc/cache_kernels.cu` 中的手写 CUDA 内核完成——每个 Token 对应一个 `slot_mapping[token_idx]`（物理块号乘以 `block_size` 再加块内偏移），内核直接用 128-bit 向量化指令并发写入，并顺带支持在线 FP8 量化缩放！

---

## 4.3 核心源码导读

### 4.3.1 持久化 GPU 缓冲区 `InputBuffers` 与 `InputBatch`

打开 `vllm/v1/worker/gpu/input_batch.py`，可以看到 `InputBuffers` 在初始化时就按 `max_num_tokens` 和 `max_num_reqs` 在 GPU 上分配好固定内存地址的张量；每次前向传播生成的 `InputBatch` 只是对这些持久化缓冲区的切片视图（Slice View），保证指针地址稳定，让 CUDA Graph 可以安全重放。

源码位置：`vllm/v1/worker/gpu/input_batch.py:23-40`

```python
class InputBuffers:
    def __init__(self, max_num_reqs: int, max_num_tokens: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.device = device

        # 持久化预分配的 GPU 静态缓冲区，避免每步反复 cudaMalloc，
        # 同时为 CUDA Graph 重放提供恒定的显存基地址
        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.is_padding = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
        # 变长序列累积偏移数组（类似 CSR 格式的 row_ptr），长度为 max_num_reqs + 1
        self.query_start_loc = torch.zeros(
            max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # Decode 上下文并行（DCP）场景下的局部序列长度缓冲
        self.dcp_local_seq_lens = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
```

### 4.3.2 `GPUModelRunner.execute_model()`：一步推理的完整编排

下面这段代码展示了 GPU Worker 收到 `SchedulerOutput` 后，如何增量同步本地状态、选择 CUDA Graph 档位、准备输入张量与注意力元数据。

源码位置：`vllm/v1/worker/gpu/model_runner.py:1873-1998`（节选主干）

```python
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        # ... 省略部分可选标志 ...
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        # 1) 如有外部 KV Connector（如 PD 分离），先排空可能正在读取旧页的传输
        self.kv_connector.handle_preemptions(scheduler_output)
        if not dummy_run:
            self.draft_tokens_handler.begin_step(scheduler_output)
            # 2) 按 SchedulerOutput 里的增量 Diff 更新 Worker 本地持久化状态
            has_forward = scheduler_output.total_num_scheduled_tokens > 0
            self.update_pp_decode_requests(has_forward)
            self.finish_requests(scheduler_output)   # 移除已结束请求
            self.free_states(scheduler_output)       # 释放关联状态槽位
            self.add_requests(scheduler_output)      # 插入首次调度的新请求
            self.update_requests(scheduler_output)   # 追加新分配的 KV 块与计数
            # 一次性把暂存的块表修改批量刷写到 GPU 张量
            self.block_tables.apply_staged_writes()
            if scheduler_output.total_num_scheduled_tokens == 0:
                return self.kv_connector.add_kv_checksums(
                    self._merge_ec_connector_no_forward(
                        scheduler_output, self.kv_connector.no_forward(scheduler_output)
                    )
                )

        # 3) 根据本步总 Token 数、请求数与是否纯 Decode，分派最合适的 CUDA Graph 档位
        #    并在数据并行（DP）各卡之间同步 Padding 后的 Batch 描述符
        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )

        # 4) 将本步输入拷贝到 InputBuffers，并生成各层 Attention 所需的块表与 slot_mapping
        if not dummy_run:
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # 若为 Mamba 混合模型，在前缀缓存命中跨越块边界时先迁移循环状态
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )
```

### 4.3.3 `CUDAGraphWrapper`：分段捕获与零开销重放

`vllm/compilation/cuda_graph.py` 中的 `CUDAGraphWrapper` 是 vLLM 编译层执行 CUDA Graph 的核心包装器。它同时支持 `FULL`（整图）和 `PIECEWISE`（分段图）两种模式，以 `BatchDescriptor`（如填充后的 `num_tokens`）作为键缓存每档录好的图。

源码位置：`vllm/compilation/cuda_graph.py:234-289`

```python
    def __call__(self, *args: Any, **kwargs: Any) -> Any | None:
        if not is_forward_context_available():
            return self.runnable(*args, **kwargs)

        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

        # 若当前步骤要求 Eager 执行，或模式与当前 Wrapper（FULL / PIECEWISE）不匹配，直接透传执行
        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode
        ):
            return self.runnable(*args, **kwargs)

        assert batch_descriptor is not None
        if batch_descriptor not in self.concrete_cudagraph_entries:
            self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
                batch_descriptor=batch_descriptor
            )

        entry = self.concrete_cudagraph_entries[batch_descriptor]

        if entry.cudagraph is None:
            # 首次遇到该 BatchDescriptor：记录输入张量的显存地址并录制 CUDA Graph
            input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            entry.input_addresses = input_addresses
            cudagraph = torch.cuda.CUDAGraph()

            with ExitStack() as stack:
                if self.cudagraph_options.gc_disable:
                    # Piecewise 模式下每层都会录一个子图，录制期间临时关闭 GC 以大幅提速
                    ...
```

而在已录好图的热路径上，后续调用只需检查 `entry.cudagraph is not None`，直接调用 `entry.cudagraph.replay()` 并返回弱引用绑定的输出张量，CPU 侧几乎零开销！

### 4.3.4 手写 CUDA 内核：`reshape_and_cache_flash_kernel`

最后看一眼真正把新 Token 的 K、V 写入 Paged KV Cache 物理块的 CUDA 内核。这段代码把 PagedAttention 底层显存寻址讲得明明白白：

源码位置：`csrc/cache_kernels.cu:336-385`

```cpp
__global__ void reshape_and_cache_flash_kernel(
    const scalar_t* __restrict__ key,    // [num_tokens, num_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_heads, head_size]
    cache_t* __restrict__ key_cache,     // [num_blocks, block_size, num_heads, head_size] (NHD)
    cache_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]：每个 Token 的目标物理槽位
    const int64_t block_stride, const int64_t page_stride,
    const int64_t head_stride, const int64_t key_stride,
    const int64_t value_stride, const int num_heads, const int head_size,
    const int block_size, const float* k_scale, const float* v_scale,
    const int kv_scale_stride) {
  // 每个 CUDA Thread Block 负责处理 1 个 Token
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  // 如果是 CUDA Graph 补齐的 Padding Token，slot_idx 为 -1，直接跳过不写显存！
  if (slot_idx < 0) {
    return;
  }
  // 将一维逻辑槽位号拆解为：(物理块号, 块内 Token 偏移)
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int n_elems = num_heads * head_size;

  const scalar_t* __restrict__ key_src = key + token_idx * key_stride;
  const scalar_t* __restrict__ value_src = value + token_idx * value_stride;

  // 计算目标物理块中的准确显存地址
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * block_stride + block_offset * page_stride;
  cache_t* __restrict__ value_dst =
      value_cache + block_idx * block_stride + block_offset * page_stride;

  const bool is_contiguous_heads = (head_stride == head_size);
  // FP16/BF16 时每次拷贝 8 个元素（128-bit 向量化访存），最大化 HBM 带宽利用率
  constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;

  if (is_contiguous_heads && kv_scale_stride == 0) {
    float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
    float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;
    CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

    vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, n_elems, threadIdx.x,
                                       blockDim.x, k_op);
    vectorize_with_alignment<VEC_SIZE>(value_src, value_dst, n_elems,
                                       threadIdx.x, blockDim.x, v_op);
  }
```

注意第 350 行那个精妙的 `if (slot_idx < 0) return;`：当 CUDA Graph 需要把 13 个真实 Token 补齐（Pad）到 16 个 Token 才能命中已录制的图时，多出来的 3 个 Padding Token 只要把 `slot_mapping` 设为 `-1`，内核就会自动空转跳过，绝不会污染任何真实物理块的 KV 数据！

---

## 本章小结

- **`GPUModelRunner`** 借助持久化静态缓冲区 `InputBuffers` 和增量更新的 `RequestState`，彻底消除了每步重建输入张量的 CPU 与显存分配开销。
- **`torch.compile` + Piecewise CUDA Graph** 在 Attention 边界切分计算图，让 Chunked Prefill 动态混批也能享受无 Kernel Launch 开销的图加速。
- **多后端 Attention + 向量化 CUDA 内核**（如 `reshape_and_cache_flash_kernel`）通过 `slot_mapping`、128-bit 向量访存和在线 FP8 量化，把 GPU 显存带宽吃干榨净。

下一章我们将视野从单机单实例扩展到超大规模集群与前沿加速技术：[第 5 章：分布式并行、投机解码与 PD 分离](./05-distributed-parallelism-speculative-and-disagg.md)。
