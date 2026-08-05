# vLLM (v1 engine) — Architecture & Request Flow

This note assumes no prior background in LLM inference. If you haven't
read nano-vllm's `LEARNING_NOTES.md`, read Part 0 there first — it builds
up, from scratch, the concepts this note assumes: why generation is a
token-by-token loop, prefill vs. decode, the KV cache, why batching
requests together matters (continuous batching), and paged/block-structured
KV cache memory (PagedAttention). This note explains those same concepts
again briefly where load-bearing, but focuses on what changes when you go
from a ~1200-line teaching implementation to a production engine that
needs to: survive Python's GIL contending against a hot scheduling loop,
serve HTTP traffic, run across many GPUs and machines, swap in different
attention kernels per piece of hardware, and support features like
speculative decoding and grammar-constrained output.

## 1. Component map

```
LLM (entrypoints/llm.py)          AsyncLLM + OpenAI server (entrypoints/openai/)
        │  offline, sync                  │  online, async, HTTP
        └───────────────┬──────────────────┘
                  v1/engine/llm_engine.py / async_llm.py
                  (InputProcessor, OutputProcessor, EngineCoreClient)
                         │  ZMQ (separate OS process by default)
                  v1/engine/core.py :: EngineCore / EngineCoreProc
                         │
             ┌───────────┴────────────┐
      v1/core/sched/scheduler.py   v1/executor/*.py (Executor)
      Scheduler + KVCacheManager        │  shared-memory ring buffer (TP/PP)
                                   v1/worker/gpu_model_runner.py
                                   (GPUModelRunner, per rank)
```

Same two-brain split as nano-vllm: a **scheduler** decides *what* runs each
step (which requests, prefill or decode), a **model runner** decides *how*
it runs on the GPU (build tensors, forward pass, sample). The difference:
here they live in **different OS processes**, talking over a network-style
message-passing protocol (ZeroMQ, "ZMQ" — a library for passing messages
between processes/machines without you having to hand-roll sockets) instead
of one Python object calling another directly.

## 2. Entry points — two front doors, one internal request format

vLLM can be used two ways, and it's worth understanding both because the
architecture is explicitly built to support both from the same core:

- **Offline / batch mode**: you write a Python script, construct an `LLM`
  object, call `.generate()` on a list of prompts, and get all the outputs
  back. Good for offline batch jobs (e.g. scoring a dataset). No HTTP
  involved.
- **Online / server mode**: you run vLLM as a long-lived HTTP server
  ("OpenAI-compatible" means it exposes the same request/response JSON
  shape as OpenAI's API, so existing client code that talks to OpenAI can
  point at vLLM instead). Multiple concurrent HTTP clients stream requests
  in and results out continuously.

`LLM.__init__` (`entrypoints/llm.py:177`) builds
`LLMEngine.from_engine_args()` (`v1/engine/llm_engine.py:174`).
`LLM.generate()` (`llm.py:414`) calls `LLMEngine.add_request()` then loops
`LLMEngine.step()` — structurally identical to nano-vllm's
`add_request`/`step` loop, just synchronous and blocking until everything's
done (fine for offline batch use).

`entrypoints/openai/api_server.py` instead builds an `AsyncLLM`
(`v1/engine/async_llm.py`) — the async version, needed because an HTTP
server must handle many requests concurrently arriving and finishing at
unpredictable times, not run one blocking `.generate()` call to
completion. Its `generate()` (`async_llm.py:550`) docstring spells out a
4-stage async pipeline: wrap the caller in an `AsyncStream` (so tokens can
be streamed back to the HTTP client as they're generated, rather than
waiting for the whole response), process the input, register with the
detokenizer, and hand off to `EngineCore` — which the docstring explicitly
notes runs in a **separate process** (see Part 3 for why).

Both paths tokenize the prompt into an `EngineCoreRequest` and hand it to
an `EngineCoreClient` (`v1/engine/core_client.py`) — an abstraction that
hides *where* `EngineCore` actually lives: `InprocClient` (same process,
used for debugging) or `SyncMPClient`/`AsyncMPClient` (a separate child
process — the default, controlled by `VLLM_ENABLE_V1_MULTIPROCESSING=1`).

## 3. Process architecture: why put the scheduler in its own process?

`EngineCore` (`v1/engine/core.py:103`) is nano-vllm's `LLMEngine.step()`
inner loop, factored out into its own OS process. The motivation is
Python's **GIL** (Global Interpreter Lock — only one thread of a Python
process can execute Python bytecode at a time, even on a multi-core
machine). Tokenizing incoming text, detokenizing output tokens back to
text, and handling HTTP requests are all CPU-bound Python work. If that
work shared a process (and therefore a GIL) with the scheduling loop that
needs to run every few milliseconds to keep the GPU fed, it could stall the
GPU pipeline. Putting `EngineCore` in its own process means it has its own
GIL, immune to contention from the HTTP-facing side.

`EngineCoreProc` (`core.py:1004`) wraps `EngineCore` for multiprocessing;
it's spawned via Python's standard `multiprocessing` module
(`v1/engine/utils.py:165`). The client and the core process talk over
**ZeroMQ** sockets (`core_client.py`, using `zmq.ROUTER`/`zmq.PULL` socket
types) — pushing `EngineCoreRequest` objects in, pulling
`EngineCoreOutputs` (token ids as they're produced) back out. This is an
explicit serialize-and-send IPC boundary, in contrast to nano-vllm's
rank-0-calls-a-Python-method shortcut.

For **data parallelism** (running multiple independent full copies of the
model, each on its own set of GPUs, to serve more concurrent traffic —
different from tensor parallelism, which splits *one* model's weights
across GPUs, covered in Part 6) there's an additional `coordinator.py`
process that load-balances incoming requests across several `EngineCore`
replicas.

## 4. Scheduler — no prefill/decode split at all

`v1/core/sched/scheduler.py`, class `Scheduler`. This is the biggest
conceptual departure from nano-vllm, so it's worth dwelling on.

Recall nano-vllm's scheduler runs two *separate* loops each step: try to
fill the batch with prefill work; if none available, fill it with decode
work — never mixed (except one partially-chunked sequence). This is simple
but limiting: a scheduler that only ever produces "pure prefill" or "pure
decode" batches can't cleanly express things like **speculative decoding**
(where verifying several draft tokens against the real model looks like a
small extend/prefill-shaped step, not a clean 1-token decode step — see
Part 8) without special-casing.

vLLM v1's scheduler collapses this distinction entirely. A design comment
at `scheduler.py:441` states it outright: there is no "decoding phase" or
"prefill phase" in the scheduler at all. Every request just tracks two
numbers — `num_computed_tokens` (how much of it the model has already
processed) and `num_tokens_with_spec` (how much it needs processed,
including any speculative draft tokens) — and `schedule()`
(`scheduler.py:439`) fills a single per-step `token_budget`
(`max_num_scheduled_tokens`) with whatever mix of prefill-chunks,
decode-steps, and speculative-decode draft-verification tokens fits,
across *any* number of requests, in one pass. Chunked prefill (splitting a
long prompt's initial processing across multiple steps so it doesn't
monopolize a step's token budget and starve other requests' decode steps)
and encoder-input scheduling (for multimodal models with image/audio
encoders) fall out of this same unified loop for free, instead of needing
their own special-cased code paths like they would bolted onto nano-vllm's
two-loop design.

Preemption still exists (`preempted_reqs`) — the same "we're out of KV
cache space, evict the lowest-priority running request and make it
redo its prefill later" idea as nano-vllm's `preempt()`.
`update_from_output()` (`scheduler.py:1670`) reconciles sampled (and, for
speculative decoding, possibly rejected) tokens back into scheduler state —
the `postprocess()` equivalent.

## 5. KV cache management — nano-vllm's BlockManager, generalized

Quick recap from nano-vllm Part 0.6: instead of giving each request one
contiguous slab of GPU memory for its KV cache (wasteful — most requests
are shorter than the worst case, and identical prefixes can't share
memory), the cache is cut into fixed-size **blocks**, and each request just
holds a list of which blocks are "its" (its block table — like an OS page
table). Blocks with identical token content can be shared across requests
(prefix caching) via a content hash.

`v1/core/kv_cache_manager.py` (`KVCacheManager`) is the scheduler-facing
API for this — `allocate_slots()` — sitting on top of **`BlockPool`**
(`v1/core/kv_cache_utils.py`/`block_pool.py`), which is structurally the
same idea as nano-vllm's `BlockManager`: a `list[KVCacheBlock]`, a free
list (here a doubly-linked `FreeKVCacheBlockQueue`, ordered so the
*least-recently-used* free-but-still-cached block gets reclaimed first —
an LRU eviction policy, vs. nano-vllm's simpler FIFO free list), and a hash
map (`cached_block_hash_to_block`) from block-content-hash to block for
prefix-cache lookups.

**Why it needs to be more elaborate than one hash map**: real production
models don't use one uniform attention pattern for every layer. A single
model might mix ordinary ("full") attention layers, sliding-window
attention layers (each token only attends to the last N tokens, bounding
memory — used in some long-context models), Mamba/linear-attention layers
(a different architecture entirely that doesn't need a traditional KV
cache the same way), and cross-attention layers (for encoder-decoder or
multimodal models). Each pattern needs a different KV cache layout and a
different eviction policy — you can't evict a sliding-window block the same
way you'd evict a full-attention block. So there's a coordinator layer on
top of `BlockPool`: `v1/core/kv_cache_coordinator.py` picks
`UnitaryKVCacheCoordinator` (the model only has one KV cache type — the
common case, and structurally just like nano-vllm) or
`HybridKVCacheCoordinator` (multiple "KV cache groups," one per attention
pattern present in the model), each delegating to a
`SingleTypeKVCacheManager` subclass per pattern (`FullAttentionManager`,
`SlidingWindowManager`, `MambaManager`, `CrossAttentionManager`, etc. in
`single_type_kv_cache_manager.py`). Prefix-cache hashes are computed
per-group, since two requests might share a prefix in their full-attention
layers but not in some other independently-managed layer type.

## 6. Worker / model runner / executor

**What "executor" means here**: nano-vllm hardcodes exactly one
parallelism strategy (spawn N-1 extra processes for tensor parallelism, or
run alone if N=1). Production deployments need to choose from several
strategies depending on hardware: one process, many processes on one
machine, or many processes across many machines (using Ray, a
general-purpose Python framework for distributed computing, instead of
raw `multiprocessing`, when GPUs span more than one physical machine).
`Executor` (`v1/executor/abstract.py`) is the abstraction that makes this
swappable: `UniProcExecutor` (single process, e.g. tensor-parallel size 1),
`MultiprocExecutor` (spawns one `WorkerProc` per tensor/pipeline-parallel
rank, all on one machine), `RayDistributedExecutor` (Ray actors, for
multi-node clusters).

**Tensor parallelism (TP) recap**: splitting one model's weight matrices
across multiple GPUs so a model too big for one GPU can still run, with
all GPUs processing the same batch in lockstep and periodically exchanging
partial results (an "all-reduce"). **Pipeline parallelism (PP)** is a
different split: instead of every GPU doing a slice of *every* layer, each
GPU owns a *contiguous range of whole layers*, and activations flow GPU 1 →
GPU 2 → GPU 3 like an assembly line. Both exist in vLLM; nano-vllm only
implements TP.

`MultiprocExecutor` broadcasts each step's scheduling decision
(`SchedulerOutput`) to its workers over a **shared-memory ring buffer**
(`vllm.distributed.device_communicators.shm_broadcast.MessageQueue`) — the
same core idea as nano-vllm's hand-rolled `SharedMemory` mailbox for
broadcasting "run this method" to other TP ranks, but built as a reusable,
general-purpose primitive rather than a one-off.

**`GPUModelRunner`** (`v1/worker/gpu_model_runner.py`, the default runner)
is nano-vllm's `ModelRunner`, generalized to match the unified scheduler
from Part 4: `_prepare_inputs()` doesn't branch on prefill-vs-decode the
way nano-vllm's `prepare_prefill`/`prepare_decode` do — it flattens
*whatever mix* the scheduler produced (prefill chunks and decode steps
together) into one contiguous token/position buffer. One tensor-prep code
path handles every kind of step.

**CUDA graphs, extended**: recall from nano-vllm Part 0/6 that a CUDA
graph records a fixed sequence of GPU kernel launches to replay with much
lower CPU overhead, but is frozen to one exact tensor shape — which is why
nano-vllm only graphs decode (fixed shape per batch size) and runs prefill
eagerly (shape varies every request). vLLM adds a middle ground:
`CUDAGraphMode.PIECEWISE` combines CUDA graphs with `torch.compile`
(PyTorch's just-in-time compiler) so that the *static-shaped* parts of a
forward pass (most of the model) get graphed, while the small
dynamic-shaped parts (e.g. attention, whose shape depends on how many
tokens are in this ragged/varlen batch) are left as regular, un-graphed
calls in between — "piecewise" graphing. `CUDAGraphMode.FULL` is the
nano-vllm-style whole-step graph, `NONE` is fully eager.

## 7. Attention backends — pluggable, not hardcoded

nano-vllm hardcodes one attention kernel implementation, FlashAttention.
vLLM defines an `AttentionBackend(ABC)` abstraction (`v1/attention/backend.py`)
with a registry (`v1/attention/backends/registry.py`) of interchangeable
implementations, selected automatically at startup based on your
hardware/model: `flash_attn.py`, `flashinfer.py` (another popular
attention-kernel library), `flex_attention.py` (PyTorch's own flexible
attention compiler), `triton_attn.py`, plus AMD-ROCm and CPU variants, and
MLA variants (a memory-efficient attention variant used by DeepSeek-style
models). Same paged-KV-cache *contract* as nano-vllm's `Attention` layer in
every case — just a different kernel underneath, chosen for whatever GPU
vendor/model you're actually running.

## 8. Sampling, structured output, speculative decoding

`v1/sample/sampler.py` covers what nano-vllm's `Sampler` does
(temperature scaling, §0.5 of the nano-vllm note) plus **top-k** (only
consider the k highest-probability tokens), **top-p**/nucleus sampling
(only consider the smallest set of tokens whose probabilities sum to p),
repetition penalties, a "bad words" list (tokens that must never be
produced), returning **logprobs** (the model's confidence scores alongside
the chosen token, useful for evaluation/debugging), and a pluggable
`LogitsProcessor` interface for custom sampling logic. Two capabilities
nano-vllm has no equivalent of at all:

- **Speculative decoding** (`v1/spec_decode/`: strategies named EAGLE,
  Medusa, n-gram matching, a separate small "draft" model, ...). The idea:
  decode is memory-bandwidth-bound (§0.2 of the nano-vllm note) — reading
  the model's weights costs the same whether you use that read to produce
  one token or several. So a cheap method proposes several *candidate*
  future tokens at once (e.g. a tiny draft model, or just pattern-matching
  recent n-grams), and the real model verifies all of them in a single
  batched forward pass (`rejection_sampler.py` decides which prefix of the
  candidates to accept). If the guesses are good, you get several tokens
  for the memory-bandwidth cost of one. This is exactly why the scheduler
  had to stop treating "decode" as a rigid one-token-per-step phase
  (Part 4) — verifying K draft tokens is shaped like a tiny prefill/extend
  step, not a decode step.
- **Structured output** (`v1/structured_output/`, backends named xgrammar,
  outlines, guidance): forces the model's output to conform to a schema
  (e.g. valid JSON matching a specific shape, or a regex). Mechanically, a
  "grammar bitmask" — which vocabulary tokens are currently legal, given
  everything generated so far and the grammar's rules — is computed each
  step (`Scheduler.get_grammar_bitmask`) and applied to the logits before
  sampling, so illegal tokens simply can't be chosen.

## 9. Quick reference: nano-vllm concept → vLLM v1 location

| nano-vllm | vLLM v1 |
|---|---|
| `LLMEngine.step()` loop | `EngineCore.step()` (`v1/engine/core.py:580`), driven remotely via ZMQ from a separate process |
| `Scheduler` (prefill/decode loops) | `v1/core/sched/scheduler.py` (unified loop, no phase split — Part 4) |
| `BlockManager` | `KVCacheManager` + `BlockPool` (+ `KVCacheCoordinator` for models with mixed attention types) |
| `Sequence` | `Request` / `EngineCoreRequest` types (`v1/engine/`, `v1/request.py`) |
| `Context` (global step tensors) | `SchedulerOutput` (`v1/core/sched/output.py`) → per-runner batch tensors |
| in-process rank-0 shortcut + shared-memory mailbox for TP | `MultiprocExecutor` + `shm_broadcast.MessageQueue` |
| `ModelRunner.prepare_prefill`/`prepare_decode` | `GPUModelRunner._prepare_inputs()` (unified, one path for any mix) |
| one flash-attn call, hardcoded | `AttentionBackend` registry, many interchangeable kernels |
| `Sampler` (temperature only) | `v1/sample/` (temperature/top-k/top-p/penalties/logprobs/logit processors) |
| — (none) | `v1/spec_decode/` (speculative decoding) |
| — (none) | `v1/structured_output/` (grammar-constrained decoding) |
