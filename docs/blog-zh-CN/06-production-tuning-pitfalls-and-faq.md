# 06 生产调优、容量估算、故障排障与 Top 10 深度 FAQ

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
