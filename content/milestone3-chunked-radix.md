本讲对应 Stanford CS349D **Lecture 13**（Programming Assignment Meeting 2）与 **MiniEngine Milestone 3** 官方实验规范，在 [Milestone 2 分页 KV 引擎](../milestone2-paged-kv/)的基础之上系统落地两项核心推理引擎优化：**分块预填充**（Chunked Prefill，对应 [Lecture 06](../lec06-disaggregation/) 中的 SarathiServe 机制）与 **Radix 前缀缓存**（Radix Prefix Cache，对应 [Lecture 03](../lec03-serving-engines/) 与 [Lecture 08](../lec08-sglang-guest/) 中的 SGLang RadixAttention 机制），并延伸至高阶加分项——**解码期抢占回退**（Retraction）。下文完整覆盖 `milestones/milestone3.md` 的全部实验要求、MiniEngine 底层源码架构（`__init__.py`、`__main__.py`、`core.py`、`kv_memory_pool.py`、`model.py`、`engine.py`、`scheduler.py`、`server.py`、`radix_cache.py`）、显存与屋顶线（Roofline）定量分析，以及 `bench_cache.py` / `bench_serving.py` / `bench_accuracy.py` 的评测方法论。

---

## 1. 实验目标与 MiniEngine 架构基线

### 1.1 Milestone 3 实验目标（Objective）

在 Milestone 2 分页引擎之上叠加两项正交优化：

1. **分块预填充**（Chunked Prefill）：限制单步 Prefill 前向传播的激活显存（activation memory）峰值占用，使长提示词（long prompts）与高并发（high concurrency）请求不会击穿注意力分数、MLP 中间张量等激活缓冲区而触发 CUDA OOM。
2. **Radix 前缀缓存**（Radix Prefix Cache）：消除共享 Token 前缀请求之间的冗余 Prefill 计算——适用于带检索上下文的 RAG、重发对话历史的多轮对话（multi-turn chat）、复用相同示例块的 Few-shot 评测等典型工作负载。

两项优化均构建在 Milestone 2 的分页 KV 显存池（paged KV pool）之上。**实施顺序：先实现 Part A（分块预填充），再在其上构建 Part B（Radix 前缀缓存）。**

### 1.2 MiniEngine 整体架构与模块分工

MiniEngine（版本号 `__version__ = "0.1.0"`，定义于 `miniengine/__init__.py`）是一个面向教学的极简 LLM 推理服务引擎，设计灵感源自 [mini-sglang](https://github.com/sgl-project/mini-sglang)。引擎对外暴露兼容 OpenAI 的 HTTP API，并将**调度器**（Scheduler）确立为贯穿各里程碑的核心优化对象。

```text
┌──────────┐     ┌─────────────┐     ┌───────────┐
│  Client   │────▶│  HTTP Server │────▶│ Scheduler  │
│ (curl/py) │◀────│  (FastAPI)   │◀────│  (Thread)  │
└──────────┘     └─────────────┘     └─────┬─────┘
                                           │
                                     ┌─────▼─────┐
                                     │   Engine   │
                                     │ (HF Model) │
                                     └───────────┘
```

| 模块 | 源码文件 | 核心职责 |
| :--- | :--- | :--- |
| **core** | `miniengine/core.py` | 核心数据结构：`RequestStatus`、`Request`、`SamplingParams`、`TokenOutput`（含 Milestone 3 缓存命中计数器 `cache_hit_tokens`） |
| **model** | `miniengine/model.py` | 纯 PyTorch 实现的 Qwen3 架构（GQA + QK-Norm + RoPE + SwiGLU），直接加载 HuggingFace safetensors 权重，支持 `flashinfer` 与 `flash_attn` 分页变长注意力 |
| **kv_memory_pool** | `miniengine/kv_memory_pool.py` | 预分配分页 KV 显存池（页优先布局与空闲链表）；Milestone 3 需接入缓存驱逐回调 |
| **radix_cache** | `miniengine/radix_cache.py` | Milestone 3 Part B 骨架：基于 Radix Tree 的页粒度前缀缓存与 LRU 驱逐、引用计数锁 |
| **engine** | `miniengine/engine.py` | 封装 `model.CausalLM`——负责分词、分页 Prefill / Decode、KV 池尺寸计算与可选的 CUDA Graph 捕获回放 |
| **sampler** | `miniengine/sampler.py` | Top-k / Top-p / Temperature / Repetition Penalty 采样 |
| **scheduler** | `miniengine/scheduler.py` | 后台调度线程与迭代循环（**核心优化靶点**） |
| **server** | `miniengine/server.py` | 兼容 OpenAI API 的 FastAPI 服务器（SSE 流式输出）及 `/cache_stats` 观测端点 |
| **cli** | `miniengine/__main__.py` | 命令行参数解析与 `Engine` / `Scheduler` / `uvicorn` 装配入口 |

### 1.3 核心数据结构（`miniengine/core.py`）与 CLI 入口（`miniengine/__main__.py`）

请求在系统中的完整流转路径为：`Client request → Server → Scheduler → Engine → Scheduler → Server → Client response`。`miniengine/core.py` 已预先为 Milestone 3 埋设了 `Request.cache_hit_tokens` 字段，由调度器在前缀匹配完成后写入、由 HTTP 服务层在生成结束时序列化进响应的 `usage` 字典：

```python
"""
Core data structures for the serving engine.

These structures flow through the entire system:
  Client request → Server → Scheduler → Engine → Scheduler → Server → Client response

Key types:
  - SamplingParams: controls token generation (temperature, top_k, top_p, etc.)
  - Request: tracks the full lifecycle of a single generation request
  - TokenOutput: a single streamed token delivered to the client
"""

import queue
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class RequestStatus(Enum):
    """Lifecycle states for a generation request."""

    WAITING = auto()  # Queued, not yet scheduled
    RUNNING = auto()  # Actively being prefilled or decoded
    FINISHED = auto()  # Generation complete


@dataclass
class SamplingParams:
    """Parameters that control how the next token is sampled."""

    max_new_tokens: int = 256
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    repetition_penalty: float = 1.0
    # If temperature == 0 → greedy decoding (argmax)


@dataclass
class Request:
    """
    A single generation request flowing through the engine.

    The scheduler moves requests through WAITING → RUNNING → FINISHED.
    During RUNNING, the engine fills output_ids one token at a time and
    pushes TokenOutput objects into token_queue for streaming.
    """

    request_id: str
    input_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)

    # Per-request KV cache (set by Engine during prefill, updated on each decode)
    kv_cache: Any = None

    # Streaming output channel — scheduler pushes, server consumes
    token_queue: queue.Queue = field(default_factory=queue.Queue)

    # ── Milestone 3 perf counters (set by scheduler; read by server) ───
    # Number of prompt tokens served from the radix prefix cache.  Stays
    # 0 when the cache is disabled or the lookup missed.  Surfaced in
    # the response's ``usage`` block so clients can record per-request
    # cache effectiveness.
    cache_hit_tokens: int = 0

    # ── Derived properties ─────────────────────────────────────────────

    @property
    def num_input_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def is_finished(self) -> bool:
        return self.num_output_tokens >= self.sampling_params.max_new_tokens


@dataclass
class TokenOutput:
    """One streamed token pushed from the scheduler to the server."""

    token_id: int
    token_text: str
    finished: bool
```

在 `miniengine/__main__.py` 中，Milestone 2 已注册了分页模式与加速相关参数（`--mode`、`--page-size`、`--attention-backend`、`--flashinfer-workspace-mb`、`--mem-fraction-static`、`--kv-pool-gb`、`--activation-reserve-gb`、`--max-position`、`--torch-compile`、`--cuda-graph`、`--cuda-graph-batch-sizes`、`--cuda-graph-max-pages`）。进入 Milestone 3 后，需要在 `parse_args()` 中新增两项必选 CLI 标志并将其向下透传至 `Engine` 与 `Scheduler`：

```python
    # ── Milestone-2 paged-mode flags ───────────────────────────────────
    p.add_argument(
        "--page-size",
        type=int,
        default=256,
        help="paged: tokens per KV page.  flashinfer (default backend) "
        "works with any page size, including small ones (16, 32).  "
        "flash_attn 2.x typically requires page_size %% 256 == 0.",
    )
    p.add_argument(
        "--attention-backend",
        type=str,
        default="flashinfer",
        choices=list(ATTENTION_BACKENDS),
        help="paged: attention kernel backend.  flashinfer (default) "
        "supports any page size and has a tensor-core decode kernel; "
        "flash_attn varlen is battle-tested but requires "
        "page_size %% 256 == 0 in standard builds.",
    )
    p.add_argument(
        "--mem-fraction-static",
        type=float,
        default=None,
        help="paged: fraction of total GPU memory pre-allocated for static "
        "tensors (model weights + KV pool).  Pool capacity is derived from "
        "this; e.g. 0.85 leaves ~15%% for activations.",
    )
    p.add_argument(
        "--max-position",
        type=int,
        default=16384,
        help="paged: max RoPE position; cos/sin tables are sized at engine init",
    )
```

在 `main()` 装配阶段，需要将新增的 `args.prefill_chunk_size` 传入 `Scheduler`（用于单步分块预算裁剪），并将 `enable_radix_cache=not args.disable_radix_cache` 传入 `Engine`（仅在 `mode == "paged"` 且未禁用时初始化 `RadixCache` 并绑定到 `KVMemoryPool`）。注意：`--page-size` 在 `__main__.py` 中的代码默认值为 `256`，但 Milestone 3 评测命令统一显式使用 `--page-size 32` 配合默认后端 `flashinfer`，因为小页能显著提升前缀缓存的页对齐命中粒度并降低序列尾部碎片。

---

## 2. Part A：分块预填充（Chunked Prefill）

### 2.1 官方规范与验收目标

Milestone 2 的 Prefill 阶段会在一次打包变长（packed varlen）前向传播中处理所有已准入请求的完整提示词——单步的 Query Token 总数（per-step q-token total）可能飙升至数万个，由此产生的激活张量（activation tensors）体积会超出 GPU 剩余可用显存，直接引发 **CUDA OOM**。分块预填充通过可配置的 Token 预算上限对单步 q-token 数量封顶，从而使激活显存占用仅随**分块大小**（chunk size）扩展，而不再随**提示词总长度**（prompt length）扩展。

除了规避 OOM 之外，分块预填充还为 Part B 解锁了一项关键的**显存压力兜底机制**（memory-pressure backstop）：当多个并发长提示词无法以完整长度一次性装入 KV 池时，调度器可以每次仅准入一个分块（one chunk at a time），并依靠缓存驱逐或已有请求完成来逐步回收物理页。

#### 必选命令行参数

| 参数标志 | 说明 |
| :--- | :--- |
| `--prefill-chunk-size N` | 单步 Prefill 的 Token 预算上限。设为 `0` 表示禁用分块（回退至 Milestone 2 单次全量路径）。 |

#### 验收目标（Target）

- **OOM 规避**（OOM avoidance）：构造一组在你的 GPU 上使用 `--prefill-chunk-size 0` 会触发 OOM、而配置合理分块大小后可成功完成的 `bench_serving` 运行参数（增大 `--input-len`、提高 `--concurrencies`，或两者兼有）。完整展示未分块运行时的失败现象（服务端日志出现 CUDA OOM，客户端返回 HTTP 5xx 或流式连接错误）以及启用分块后的成功结果。
- **无性能与精度回归**（No regression）：选择一组能够**真正触发分块执行**的分块大小与输入长度——例如 `--prefill-chunk-size 512` 搭配 `--input-len 4096`（每条请求约切分为 8 个分块）——并确认分块路径在吞吐量（throughput）、TTFT p50/p99、TPOT（在并发度 `1 / 4 / 16` 下运行 `bench_serving`）以及模型精度（`bench_accuracy` MMLU）上均与未分块基线在噪声范围内持平。所选输入长度必须足够长以保证分块逻辑实际生效，同时又必须足够短以保证未分块基线仍能装入显存——与一个直接 OOM 崩溃的基线做性能对比没有意义。**在实验报告中，必须明确写出选择 `chunk_size` 与 `input_len` 的工程推理**：`chunk_size` 过小会为每个分块付出额外的 kernel 启动开销；`chunk_size` 过大则会丧失规避激活显存 OOM 的效果；`chunk_size`、`input_len`、`concurrency` 与 GPU 剩余激活显存之间的定量关系正是本实验要求刻画的核心，务必将这些权衡显式说明。

### 2.2 显存预算与分块大小权衡的第一性原理分析

在官方统一评测平台 **NVIDIA L4**（24 GB GDDR6，显存带宽约 300 GB/s，FP16/BF16 Tensor Core 算力约 121 TFLOPS 稠密）与 **`Qwen/Qwen3-8B`**（36 层、$d_{\text{model}} = 4096$、$d_{\text{ff}} = 12288$、$n_q = 32$、$n_{kv} = 8$、$d_h = 128$、$V = 151936$、FP16/BF16 每元素 $b = 2$ 字节）下，显存划分严格遵循 `Engine._compute_kv_pool_bytes` 的逻辑：

```python
    def _compute_kv_pool_bytes(
        self,
        mem_fraction_static: float | None,
        kv_pool_gb: float | None,
        activation_reserve_gb: float,
    ) -> int:
        if kv_pool_gb is not None:
            return int(kv_pool_gb * 1e9)

        if not torch.cuda.is_available():
            raise RuntimeError("paged mode requires a CUDA device")
        free, total = torch.cuda.mem_get_info()
        used = total - free

        if mem_fraction_static is not None:
            static_budget = int(total * mem_fraction_static)
            kv_pool_bytes = max(0, static_budget - used)
            return kv_pool_bytes

        kv_pool_bytes = max(int(1e9), int(free - activation_reserve_gb * 1e9))
        return kv_pool_bytes
```

当配置 `--mem-fraction-static 0.85` 时，静态显存预算为 $0.85 \times 24\text{ GB} = 20.4\text{ GB}$：

- **模型权重与 CUDA 上下文**：`Qwen3-8B` 在 FP16 下约占 $16.4\text{ GB}$。
- **分页 KV 池**：约占 $20.4 - 16.4 = 4.0\text{ GB}$。每页（$P = 32$）占用显存为：
  $$M_{\text{page}} = 2 \cdot L_{\text{layers}} \cdot n_{kv} \cdot P \cdot d_h \cdot b = 2 \times 36 \times 8 \times 32 \times 128 \times 2 = 4{,}718{,}592\text{ B} = 4.5\text{ MiB}$$
  因此 $4.0\text{ GB}$ KV 池约可容纳 $N_{\text{pages}} \approx 850$ 页，即总计约 $27{,}000$ 个 Token 的 KV 容量。
- **剩余激活显存余量**（Activation Headroom）：仅余约 $(1 - 0.85) \times 24\text{ GB} \approx 3.6\text{ GB}$，其中还需扣除 FlashInfer 临时工作区（默认 `--flashinfer-workspace-mb 128`，即 $128\text{ MB}$）与 PyTorch CUDA Caching Allocator 的块对齐碎片。

#### 为什么未分块 Prefill 会击穿 3.6 GB 激活余量？

设单步打包前向传播的 Query Token 总数为 $T = \sum_{i=1}^{B} q_i$（未分块时 $T = \sum_{i=1}^{B} L_i$）。观察 `miniengine/model.py` 中单层 `TransformerBlock` 的前向峰值激活张量：

1. **SwiGLU MLP 峰值**：`MLP.forward` 执行 `self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))`。在乘法表达式求值瞬间，GPU 上同时驻留 `gate_proj(x)`、经 `silu` 激活后的张量、`up_proj(x)` 以及逐元素相乘结果（共约 $3 \sim 4$ 份 $(1, T, d_{\text{ff}})$ 张量），加上残差 `residual` 与归一化输入 `hidden`：
   $$M_{\text{MLP}}(T) \approx 4 \cdot T \cdot d_{\text{ff}} \cdot b + 2 \cdot T \cdot d_{\text{model}} \cdot b$$
   代入 `Qwen3-8B`（$d_{\text{ff}} = 12288, d_{\text{model}} = 4096, b = 2$）：每 1,000 个 Token 仅 MLP 瞬时激活就消耗约 $115\text{ MB}$。
2. **Attention 投影与 QK-Norm / RoPE 峰值**：`q_proj`、`k_proj`、`v_proj`、FP32 转换中的 `RMSNorm`（`x.to(torch.float32)` 产生 4 字节中间张量！）、RoPE 旋转副本 `_rotate_half`、`transpose().contiguous()` 的拷贝，以及注意力的输出张量：
   $$M_{\text{Attn}}(T) \approx T \cdot (n_q d_h + 2 n_{kv} d_h) \cdot 6b + 2 \cdot T \cdot d_{\text{model}} \cdot 4$$
   每 1,000 个 Token 约需额外 $120 \sim 160\text{ MB}$ 瞬态缓冲。
3. **LM Head 保护机制**：`CausalLM.forward` 已通过 `logits_indices` 在进入 `lm_head` 前按序列末尾索引做 `index_select`，从而避免了实例化 $(1, T, 151936)$ 的巨型 Logits 张量（若未裁剪，每 10,000 Token 仅 Logits 就高达 $3.04\text{ GB}$）。
4. **总激活峰值与并发放大**：综合 PyTorch 缓存分配器的块分裂与保活开销，单步打包 $T$ 个 Token 的峰值瞬态显存约为：
   $$M_{\text{act}}(T) \approx (0.20 \sim 0.28)\text{ MB/token} \times T + M_{\text{workspace}}$$
   当 `--input-len 4096`、`--concurrencies 8` 同时到达并被调度器一次性打包进单步 Prefill 时，$T \approx 32{,}768$（或 `--input-len 8192` × `conc 4`），峰值激活可达 $6.5 \sim 9.0\text{ GB}$，瞬间击穿 3.6 GB 余量导致 `torch.OutOfMemoryError`。

#### 分块大小 $C$ 的屋顶线（Roofline）定量权衡

引入 `--prefill-chunk-size C` 后，每步打包的总 q-token 被严格限制在 $T \le C$，峰值激活被锁定在 $M_{\text{act}}(C)$（例如 $C = 512$ 时仅约 $120 \sim 150\text{ MB}$），彻底消除长提示词与高并发导致的激活 OOM。但 $C$ 的取值存在明确的双侧权衡：

- **下界约束（计算利用率与权重重读）**：一条长度为 $L$ 的提示词被切分为 $K = \lceil L / C \rceil$ 个分块。每执行一个分块，GPU 都必须将全部模型权重 $W_{\text{model}}$（约 16.4 GB）从显存完整读取一遍，并额外付出 36 层 Python 调度与 CUDA Kernel 启动开销。设硬件算力-带宽拐点（Roofline Ridge Point）为 $I_{\text{ridge}} = \frac{\text{FLOPs}_{\text{peak}}}{\text{BW}_{\text{HBM}}}$（L4 FP16 约 $\frac{121\text{ TFLOPS}}{300\text{ GB/s}} \approx 403\text{ FLOPs/Byte}$，即批尺寸约 $200\text{ tokens}$）。
  - 若 $C \ll I_{\text{ridge}} / 2$（如 $C = 32$ 或 $64$），每个分块的线性层矩阵乘法均落入**显存带宽受限区**（Memory-Bound），权重读取流量被放大 $K$ 倍，Prefill 吞吐断崖式下跌且 TTFT 显著劣化。
  - 当 $C \ge 512$（略高于 L4 的算术强度拐点并足以填满 SM 矩阵乘分块）时，每个分块的 GEMM 重新进入**计算受限区**（Compute-Bound），总 FLOPs 与未分块完全一致；且在 FlashAttention / FlashInfer 分块计算中，第 $k$ 个分块的 $C$ 个 Query 读取前缀长度为 $kC$ 的 KV 缓存，其总 KV 读取量在 $C \ge B_r$（Query Tile 高度，通常 64–128）时近似与 $C$ 无关，仅多出少量跨分块发射开销。
- **上界约束（激活显存封顶）**：$C$ 必须满足 $M_{\text{act}}(C) + M_{\text{workspace}} < (1 - \text{mem\_fraction\_static}) \cdot M_{\text{total}}$。在 L4 24 GB + `--mem-fraction-static 0.85` 环境下，$C \in [512, 2048]$ 处于兼具高计算利用率与低激活占用的工程甜点区，官方示例推荐 `--prefill-chunk-size 512`。

### 2.3 基线源码解剖：`model.py` 与 `engine.py` 的分页注意力路径

理解如何实现 Chunked Prefill（以及后续的 Radix Prefix Cache）的关键在于看清 **非对称因果注意力**（Asymmetric Causal Attention，$q_{\text{len}} < k_{\text{len}}$）在底层内核中的语义。查阅 `miniengine/model.py` 可发现，模型前向路径已经原生支持任意 `q_len` 与 `k_len` 的变长组合——**Part A 与 Part B 均不需要修改注意力内核本身**。

#### `miniengine/model.py` 核心分页前向路径

```python
@dataclass
class FlashInferContext:
    """Per-forward bundle threaded through the model for the flashinfer
    paged backend.  Shared across all transformer layers in a forward —
    metadata is identical for each layer, only the K/V tensors differ.

    The wrapper itself (``BatchPrefillWithPagedKVCacheWrapper`` or
    ``BatchDecodeWithPagedKVCacheWrapper``) has already had ``plan()``
    called by the engine; layers just call ``run()`` with their layer's
    K/V pool tensors.
    """

    wrapper: Any  # flashinfer Batch{Prefill,Decode}WithPagedKVCacheWrapper
    # append_paged_kv_cache args — same for every layer in this forward
    batch_indices: torch.Tensor   # (T,) int32  — request idx per token
    positions: torch.Tensor       # (T,) int32  — slot offset within request
    kv_indptr: torch.Tensor       # (B+1,) int32 — page-table prefix sums
    kv_indices: torch.Tensor      # (total_pages,) int32 — flat page list
    kv_last_page_len: torch.Tensor  # (B,) int32 — fill of last page
```

在 `Attention.forward` 中，当 `kv_pool is not None` 时，新计算出的 $T$ 个 Token 的 `k_v` 与 `v_v` 先按元数据分散写入分页 KV 池，随后由选定后端读取整个前缀页表执行因果注意力：

```python
        # ── Paged paths (flash_attn or flashinfer) ─────────────────────
        if kv_pool is not None:
            # q/k/v are (1, num_heads, T, head_dim) with bsz == 1; both
            # backends want (T, num_heads, head_dim).
            T = seq_len
            q_v = q[0].transpose(0, 1).contiguous()
            k_v = k[0].transpose(0, 1).contiguous()
            v_v = v[0].transpose(0, 1).contiguous()
            k_pool, v_pool = kv_pool

            if fi_ctx is not None:
                # flashinfer path: append_paged_kv_cache scatters K/V into
                # the pool by (batch_indices, positions); the wrapper's
                # ``run`` then reads back via the planned page table.
                from flashinfer import append_paged_kv_cache

                append_paged_kv_cache(
                    k_v,
                    v_v,
                    batch_indices=fi_ctx.batch_indices,
                    positions=fi_ctx.positions,
                    paged_kv_cache=(k_pool, v_pool),
                    kv_indices=fi_ctx.kv_indices,
                    kv_indptr=fi_ctx.kv_indptr,
                    kv_last_page_len=fi_ctx.kv_last_page_len,
                    kv_layout="NHD",
                )
                out = fi_ctx.wrapper.run(q_v, (k_pool, v_pool))
            else:
                # flash_attn varlen path
                from flash_attn import flash_attn_varlen_func

                # Scatter freshly computed K/V into pool slots; the kernel
                # reads them back via block_table.
                k_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                    0, slot_mapping, k_v
                )
                v_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(
                    0, slot_mapping, v_v
                )

                out = flash_attn_varlen_func(
                    q_v,
                    k_pool,
                    v_pool,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                    causal=True,
                    block_table=block_table,
                )  # (T, num_heads, head_dim)
            return self.o_proj(out.reshape(1, T, -1)), None
```

同时，在 `TransformerModel.forward` 中，分页模式使用无同步纯 GPU 查表 `self.rotary_emb.forward_indexed(position_ids)`（前提是在引擎初始化时调用了 `preallocate(max_position, ...)`）；而在 `CausalLM.forward` 中，`logits_indices` 负责只抽取需要采样的隐藏状态位置：

```python
        hidden, new_kv_caches = self.model(
            input_ids, position_ids, kv_caches, attention_mask, **paged_kwargs
        )
        if logits_indices is not None:
            # hidden: (1, T, hidden) — gather along the seq dim before lm_head.
            hidden = hidden[0].index_select(0, logits_indices).unsqueeze(0)
        if self.config.tie_word_embeddings:
            logits = F.linear(hidden, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden)
        return logits, new_kv_caches
```

#### `miniengine/engine.py` 基线单次全量 Prefill 实现

Milestone 2 的 `paged_batched_prefill` 假定每条请求均从零开始一次性处理全部 `r.input_ids`（`s.cache_seq_len = 0`、`q_len == k_len == len(r.input_ids)`）：

```python
@dataclass
class _PagedState:
    """Per-request paged-mode bookkeeping, stored inside the engine."""

    page_table: list[int] = field(default_factory=list)
    cache_seq_len: int = 0
```

```python
    @torch.inference_mode()
    def paged_batched_prefill(self, requests: list[Request]) -> list[int]:
        """Pack N prompts into one varlen forward; sample first token each."""
        if not requests:
            return []
        assert self.pool is not None
        states = [self._state(r) for r in requests]
        for r, s in zip(requests, states):
            s.page_table = self.pool.allocate(self.pool.pages_needed(len(r.input_ids)))
            s.cache_seq_len = 0

        seq_lens = [len(r.input_ids) for r in requests]
        cu = _cu_seqlens(seq_lens, self.device)

        flat_ids = [t for r in requests for t in r.input_ids]
        flat_pos = [p for n in seq_lens for p in range(n)]
        input_ids = _to_long(flat_ids, self.device).unsqueeze(0)  # (1, T) packed
        position_ids = _to_long(flat_pos, self.device).unsqueeze(0)
        last_idx = (cu[1:] - 1).long()

        common = dict(
            kv_pool_caches=self._kv_pool_caches,
            logits_indices=last_idx,
        )
        if self.attention_backend == "flashinfer":
            backend_kwargs = self._fi_kwargs_prefill(states, seq_lens)
        else:
            backend_kwargs = self._fa_kwargs_prefill(states, seq_lens, cu)

        logits, _ = self.model(input_ids, position_ids, **common, **backend_kwargs)
        # (1, num_seqs, vocab) thanks to logits_indices

        out: list[int] = []
        for i, (r, s, n) in enumerate(zip(requests, states, seq_lens)):
            s.cache_seq_len = n
            out.append(
                sample_token(logits[0, i : i + 1], r.sampling_params, r.output_ids)
            )
        return out
```

对应的两个后端元数据构造器如下：

```python
    def _fa_kwargs_prefill(
        self, states: list[_PagedState], seq_lens: list[int], cu: torch.Tensor
    ) -> dict:
        """flash_attn varlen prefill metadata: slot_mapping + block_table."""
        ps = self.page_size
        slot_mapping = _to_long(
            [
                s.page_table[i // ps] * ps + i % ps
                for s, n in zip(states, seq_lens)
                for i in range(n)
            ],
            self.device,
        )
        # max_seqlen_* pinned to max_position (a constant) so torch.compile
        # doesn't retrace as actual lengths grow.  The kernel uses
        # cu_seqlens_* for true lengths; max_seqlen_* only sizes the grid.
        return dict(
            slot_mapping=slot_mapping,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=self.max_position,
            max_seqlen_k=self.max_position,
            block_table=_page_table([s.page_table for s in states], self.device),
        )

    def _fi_kwargs_prefill(
        self, states: list[_PagedState], seq_lens: list[int]
    ) -> dict:
        """flashinfer prefill metadata: plan() the wrapper and bundle the
        per-token append metadata."""
        assert self._fi_prefill_wrapper is not None
        ps = self.page_size

        batch_indices = torch.tensor(
            [b for b, n in enumerate(seq_lens) for _ in range(n)],
            dtype=torch.int32,
            device=self.device,
        )
        positions = torch.tensor(
            [p for n in seq_lens for p in range(n)],
            dtype=torch.int32,
            device=self.device,
        )

        page_counts = [len(s.page_table) for s in states]
        kv_indptr = _to_int32_cumsum(page_counts, self.device)
        kv_indices = torch.tensor(
            [p for s in states for p in s.page_table],
            dtype=torch.int32,
            device=self.device,
        )
        kv_last_page_len = torch.tensor(
            [((n - 1) % ps) + 1 if n > 0 else 0 for n in seq_lens],
            dtype=torch.int32,
            device=self.device,
        )
        qo_indptr = _to_int32_cumsum(seq_lens, self.device)

        self._fi_prefill_wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=kv_indices,
            paged_kv_last_page_len=kv_last_page_len,
            num_qo_heads=self._num_qo_heads,
            num_kv_heads=self._num_kv_heads,
            head_dim_qk=self._head_dim,
            page_size=ps,
            causal=True,
            q_data_type=self.dtype,
        )

        return dict(
            fi_ctx=FlashInferContext(
                wrapper=self._fi_prefill_wrapper,
                batch_indices=batch_indices,
                positions=positions,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                kv_last_page_len=kv_last_page_len,
            )
        )
```

### 2.4 分块预填充的通用非对称元数据与调度状态机

将单次全量 Prefill 升级为**增量分块 Prefill**（同时也直接复用给 Part B 的前缀命中续算）只需统一抽象如下语义：

设批次中第 $b$ 条请求已经拥有 $p_b = s_b.\text{cache\_seq\_len}$ 个有效 KV Token（来自之前已完成的 Prefill 分块，或来自 Part B 命中的 Radix 前缀缓存页），本步为其分配的增量计算长度为 $q_b \ge 1$，满足 $p_b + q_b \le L_b = \text{len}(r_b.\text{input\_ids})$，且本步总预算受限于 $\sum_b q_b \le C$。令该请求执行完本步后的总 KV 长度为 $k_b = p_b + q_b$。

#### 1. 增量页表分配

仅在 `pages_needed(k_b) > len(s_b.page_table)` 时按需追加缺失的物理页：

$$\Delta \text{pages}_b = \left\lceil \frac{p_b + q_b}{P} \right\rceil - \text{len}(s_b.\text{page\_table})$$

这种**按块增量分配**正是官方规范中提到的显存压力兜底机制：一条 8192 Token 的长提示词在启动时无需一次性抢占全部 256 页，而是随着分块推进逐步申领页面。

#### 2. 打包输入与位置编码

- `flat_ids`：对每条请求仅切片本步待计算区间 `r_b.input_ids[p_b : p_b + q_b]`。
- `flat_pos`：每条请求对应的 RoPE 绝对位置为连续整数区间 $[p_b, p_b + q_b)$，而**绝不是** $[0, q_b)$。

#### 3. 因果掩码右下角对齐（Bottom-Right Causal Alignment）

`flashinfer` 与 `flash_attn` 2.x 在 `causal=True` 且 $q_b < k_b$ 时均采用右下角对齐（bottom-right alignment）：第 $j \in \{0, \dots, q_b - 1\}$ 个 Query 自动对应绝对位置 $k_b - q_b + j = p_b + j$，允许关注 $[0, p_b + j]$ 范围内的全部 Key/Value，并遮蔽 $(p_b + j, k_b - 1]$。因此两套后端的增量元数据公式精确对应如下：

| 元数据项 | FlashInfer 后端 | FlashAttention Varlen 后端 |
| :--- | :--- | :--- |
| Query 偏移 | `qo_indptr = cumsum([0, q_0, q_1, ...])` | `cu_seqlens_q = cumsum([0, q_0, q_1, ...])` |
| KV 总长度 | `kv_indptr`（每请求有效页数 `pages_needed(k_b)` 前缀和）与 `kv_last_page_len = ((k_b - 1) % P) + 1` | `cu_seqlens_k = cumsum([0, k_0, k_1, ...])` |
| 新 KV 写入位置 | `batch_indices` 重复 $q_b$ 次 $b$；`positions` 为 $[p_b, p_b + q_b)$ | `slot_mapping` 为 `[pt[pos // P] * P + pos % P for pos in range(p_b, k_b)]` |
| 页表索引 | `kv_indices` 扁平拼接 `s_b.page_table[:pages_needed(k_b)]` | `block_table` 打包为 `(B, max_pages)` 二维 `int32` 张量 |

#### 4. 中间分块免采样（`logits_indices` 裁剪）

只有当 $p_b + q_b == \text{len}(r_b.\text{input\_ids})$（即该请求的最后一个 Prefill 分块完成）时，才需要计算 LM Head Logits 并采样首个输出 Token；处于中间分块的请求（$p_b + q_b < L_b$）只需更新 `s_b.cache_seq_len = p_b + q_b`，**无需执行 `lm_head` 投影或采样**。若本步没有任何请求完成最后一块，可将 `logits_indices` 设为仅含 0 元素的空索引张量（或跳过 `lm_head`），返回 `list[int | None]`，其中 `None` 代表「本请求仍在进行分块预填充，尚未产出首 Token」。

#### 5. 调度器分块循环（`miniengine/scheduler.py`）

观察基线 `Scheduler._step_paged`：

```python
    def _step_paged(self) -> list[Request]:
        finished: list[Request] = []
        pool = self.engine.pool
        assert pool is not None, "scheduler in paged mode but engine has no KV pool"

        # ── Phase 1: admit + batched paged prefill ──────────────────────
        with self._lock:
            to_prefill: list[Request] = []
            while (
                self.waiting
                and len(self.running) + len(to_prefill) < self.max_running
            ):
                req = self.waiting[0]
                if pool.num_free < pool.pages_needed(len(req.input_ids)):
                    break  # can't fit; wait for pages to free
                to_prefill.append(self.waiting.popleft())

        if to_prefill:
            for req in to_prefill:
                req.status = RequestStatus.RUNNING
            for req, token_id in zip(
                to_prefill, self.engine.paged_batched_prefill(to_prefill)
            ):
                req.output_ids.append(token_id)
                self._stream_token(req, token_id)
                if self._check_finished(req, token_id):
                    self._finish_request(req, finished)
                else:
                    self.running.append(req)

        # ── Phase 2: paged batched decode ───────────────────────────────
        if self.running:
            token_ids = self.engine.paged_batched_decode(self.running)
            still_running: list[Request] = []
            for req, token_id in zip(self.running, token_ids):
                req.output_ids.append(token_id)
                self._stream_token(req, token_id)
                if self._check_finished(req, token_id):
                    self._finish_request(req, finished)
                else:
                    still_running.append(req)
            self.running = still_running

        return finished
```

升级为分块调度后，调度器需维护一个 `prefilling: list[Request]`（正在进行多块预填充的在途队列，计入 `max_running` 并发配额）：

1. **优先续推在途分块请求**：按 FIFO 顺序遍历 `prefilling`，在剩余 Token 预算 `budget = prefill_chunk_size` 与剩余可用 KV 页的共同约束下，为每条请求切出 `chunk_len = min(remaining_prompt_tokens, budget)` 并扣减预算。注意检查增量所需新页是否可由 `pool.num_free`（加上 Part B 的 `num_evictable`）满足。
2. **用剩余预算准入新请求**：若 `budget > 0` 且总活跃请求数 `len(running) + len(prefilling) < max_running`，从 `waiting` 队首准入新请求，同样只为其切出不超过 `budget` 的首块并放入 `prefilling`。
3. **打包执行单步 Prefill 与状态迁移**：将本步选中的所有 `(req, chunk_len)` 打包进一次前向传播。完成最后一块的请求采样首 Token、推流至 `token_queue`，若未结束则移入 `running` 参与同一步（或下一步）Decode；尚未完成的请求留在 `prefilling`，等待下一轮调度继续推进。
4. **回退兼容**：当 `--prefill-chunk-size 0` 时，令 `budget = ∞` 即可自然退化为 Milestone 2 的单次全量路径，保持两套路径代码高度统一、便于零回归验证。

> **工程细节提示**：若某条超长请求在 `prefilling` 中已占用了部分物理页，此时不要忘记在 `_loop` 判空条件 `has_work` 中把 `bool(self.prefilling)` 纳入判断，否则当 `waiting` 和 `running` 同时为空但仍有请求处于 `prefilling` 时，调度线程会误以为空闲并挂起睡眠。

---

## 3. Part B：Radix 前缀缓存（Radix Prefix Cache）

### 3.1 官方规范与四项硬性约束

在分页 KV 池之上增加一个「Token 前缀 → KV 物理页」缓存，使提示词存在重叠前缀的请求能够直接复用已算好的 KV 状态。包含数据结构不变量与方法存根的骨架代码位于 `miniengine/radix_cache.py`，需要补全全部实现并将其接入 `engine.py`、`scheduler.py` 与 `kv_memory_pool.py`。

缓存实现必须严格满足以下**四项硬性约束**：

1. **页粒度匹配**（page granularity）：受限于当前分页注意力内核的元数据格式，绝不允许共享半满的页（partial-page sharing）。所有匹配长度与树边 Token 数必须是 `page_size` 的整数倍。
2. **同时缓存提示词与生成输出**（prompt + generation）：当请求完成时，将其提示词与生成输出拼接后的完整序列（`input_ids + output_ids`）对应的满页写入缓存树，从而使多轮对话能够直接命中上一轮模型生成的回复。
3. **与显存池空闲链表共存**（coexist with the pool's free list）：被缓存树持有的物理页**不在**显存池的空闲链表中；当空闲页不足时，`KVMemoryPool.allocate` 必须在抛出 OOM 之前先向 RadixCache 请求按 LRU 驱逐足够数量的未锁定页面。
4. **锁定在途借用页**（pin in-flight matches）：对正在执行中的请求所借用的缓存前缀节点加引用计数锁，确保它们在请求运行期间不会被底层驱逐。

#### 仓库已提供的脚手架与自实现范围

仓库已内置以下观测与评测脚手架：

- **`/cache_stats` HTTP 端点**（`miniengine/server.py`）：暴露全局命中率、查询计数、插入与驱逐页数及显存池余量。
- **`usage.cache_hit_tokens` 字段**（`miniengine/server.py`）：每次 `/v1/chat/completions` 响应（流式末帧及非流式响应体）的 `usage` 块中均附带本请求命中的页对齐前缀 Token 数。
- **`benchmark/bench_cache.py`**：内建 `shared` 与 `multiturn` 两类共享前缀基准负载。
- **`Request.cache_hit_tokens` 字段**（`miniengine/core.py`）：用于记录单请求的前缀缓存命中量。

需要自行补全的部分：CLI 参数 `--disable-radix-cache`、`miniengine/radix_cache.py` 中的全部方法体，以及 `engine.py` / `scheduler.py` / `kv_memory_pool.py` 三层之间的完整打通。

#### 必选命令行参数

| 参数标志 | 说明 |
| :--- | :--- |
| `--disable-radix-cache` | 禁用前缀缓存（默认情况下前缀缓存处于开启状态）。 |

### 3.2 服务层观测脚手架（`miniengine/server.py`）

`miniengine/server.py` 通过鸭子类型（`getattr`）读取 `engine.radix_cache` 与 `pool.num_evictable`，因此你必须在 `Engine` 上挂载 `self.radix_cache` 属性，并在 `KVMemoryPool` 上暴露 `num_evictable` 属性，才能让 `/cache_stats` 与基准测试脚本的统计全部点亮：

```python
@app.get("/cache_stats")
async def cache_stats():
    """Snapshot of radix-cache effectiveness counters.

    Returns ``{"enabled": False}`` if the engine doesn't have a radix
    cache wired up yet — students see this until they implement Part B.
    """
    cache = getattr(engine, "radix_cache", None) if engine else None
    if cache is None:
        return {"enabled": False}
    m = cache.metrics
    pool = engine.pool
    return {
        "enabled": True,
        "hit_rate": m.hit_rate,
        "total_lookups": m.total_lookups,
        "total_query_tokens": m.total_query_tokens,
        "total_hit_tokens": m.total_hit_tokens,
        "total_inserted_pages": m.total_inserted_pages,
        "total_evicted_pages": m.total_evicted_pages,
        "num_cached_pages": getattr(cache, "num_cached_pages", 0),
        "pool_num_free": pool.num_free if pool is not None else 0,
        "pool_num_evictable": getattr(pool, "num_evictable", 0),
    }
```

以及响应体中的单请求 `usage` 组装逻辑：

```python
def _usage_from_request(req: Request) -> dict:
    """Build the OpenAI-style ``usage`` block straight off the request.

    ``cache_hit_tokens`` is our extension — number of prompt tokens
    served from the radix prefix cache (page-aligned).
    """
    p = req.num_input_tokens
    c = req.num_output_tokens
    return {
        "prompt_tokens": p,
        "completion_tokens": c,
        "total_tokens": p + c,
        "cache_hit_tokens": req.cache_hit_tokens,
    }
```

### 3.3 官方骨架源码完整解剖：`miniengine/radix_cache.py`

以下完整保留官方仓库 `miniengine/radix_cache.py` 的全部原始定义、不变量注释与待实现方法签名：

```python
"""Radix-tree prefix cache — Milestone 3, Part B.

Stores already-computed KV pages keyed by token prefix so a new request whose
prompt starts with a cached prefix can reuse those pages instead of
recomputing them.  This file is the **skeleton** — fill in the methods marked
``TODO``.

The data structure is a radix tree whose nodes own KV pages from the
``KVMemoryPool``.  Pages held by the cache are *not* in the pool's free list;
they return there only when the cache evicts them (LRU) or when an in-flight
insert chooses to free a redundant duplicate.

Performance counters in ``CacheMetrics`` are read by the ``/cache_stats``
endpoint and by the scheduler's per-prefill-batch INFO log line.  Update them
inside your implementation so those observability hooks light up.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from miniengine.kv_memory_pool import KVMemoryPool

logger = logging.getLogger(__name__)


@dataclass
class CacheMetrics:
    """Aggregate cache statistics — surfaced via ``/cache_stats``."""

    total_lookups: int = 0
    total_query_tokens: int = 0
    total_hit_tokens: int = 0
    total_inserted_pages: int = 0
    total_evicted_pages: int = 0

    @property
    def hit_rate(self) -> float:
        if self.total_query_tokens == 0:
            return 0.0
        return self.total_hit_tokens / self.total_query_tokens


class RadixNode:
    """A radix-tree node.  Design hints — adjust to fit your implementation:

    * ``parent`` / ``children`` form the tree.
    * ``key`` carries the tokens on the edge from the parent.
    * ``pages`` are the KV pages corresponding to those tokens; for safety
      against partial-page sharing, keep ``len(key)`` a multiple of
      ``page_size`` and ``len(pages) == len(key) // page_size``.
    * ``ref_count`` should reflect "number of locked leaves in this
      subtree" so eviction can check a single field.  Manipulated by
      ``inc_lock_ref`` / ``dec_lock_ref``.
    * ``last_access`` drives LRU.
    """

    __slots__ = ("parent", "children", "key", "pages", "ref_count", "last_access")

    def __init__(self) -> None:
        self.parent: RadixNode | None = None
        self.children: dict = {}
        self.key: list[int] = []
        self.pages: list[int] = []
        self.ref_count: int = 0
        self.last_access: float = time.monotonic()


@dataclass
class MatchResult:
    """Result of a prefix lookup.

    ``matched_tokens`` is page-aligned (multiple of ``page_size``);
    ``matched_pages`` carries the KV pages for those tokens.
    ``last_node`` is the deepest node the walk reached — callers lock it
    (``inc_lock_ref``) for the lifetime of the borrowing request.
    """

    matched_pages: list[int] = field(default_factory=list)
    matched_tokens: int = 0
    last_node: RadixNode | None = None


class RadixCache:
    """Token-prefix → KV-pages cache backed by a radix tree.

    Required behaviours (see milestone 3 doc):
      * page-aligned matching — never return a partial-page result
      * LRU eviction of unlocked subtrees
      * eviction-on-allocate: ``KVMemoryPool.allocate`` should call
        ``cache.evict(n)`` when the free list is short
      * ``inc_lock_ref`` / ``dec_lock_ref`` protect in-flight requests
        (same names as sglang's radix cache).
    """

    def __init__(self, pool: "KVMemoryPool") -> None:
        self.pool = pool
        self.page_size = pool.page_size
        self.root = RadixNode()
        self.metrics = CacheMetrics()

    @property
    def num_cached_pages(self) -> int:
        """Total pages currently held by the tree."""
        raise NotImplementedError("TODO: track and report")

    def num_evictable_pages(self) -> int:
        """Pages that an LRU sweep could free right now."""
        raise NotImplementedError("TODO: walk the tree, count unlocked pages")

    # ── Lookup ─────────────────────────────────────────────────────────

    def match_prefix(self, tokens: list[int]) -> MatchResult:
        """Find the longest page-aligned prefix of ``tokens`` in the tree.

        Update ``metrics.total_lookups`` / ``total_query_tokens`` /
        ``total_hit_tokens`` so the perf counters are accurate.
        """
        raise NotImplementedError("TODO: walk the tree page by page")

    # ── Lock ref counting (sglang-style) ───────────────────────────────

    def inc_lock_ref(self, node: RadixNode | None) -> None:
        """Lock ``node`` (and the path to root) against eviction."""
        raise NotImplementedError("TODO: increment ref_count along the path")

    def dec_lock_ref(self, node: RadixNode | None) -> None:
        """Release a lock.  Refresh ``last_access`` while walking."""
        raise NotImplementedError("TODO: decrement ref_count along the path")

    # ── Insertion ──────────────────────────────────────────────────────

    def insert_and_return(
        self, tokens: list[int], pages: list[int]
    ) -> tuple[RadixNode, list[int]]:
        """Insert (tokens, pages) into the tree.

        Returns ``(leaf_node, redundant_pages)``: ``redundant_pages`` are
        pages the caller handed in that were duplicates of pages already
        cached at the same prefix — the caller should return them to the
        pool.  Update ``metrics.total_inserted_pages`` to reflect what
        actually got added.
        """
        raise NotImplementedError("TODO: walk down, split at page boundaries")

    # ── Eviction ───────────────────────────────────────────────────────

    def evict(self, n_pages_needed: int) -> int:
        """LRU-evict at least ``n_pages_needed`` pages (best effort).

        Return the number actually freed.  Bump
        ``metrics.total_evicted_pages``.  Never touch a locked node.
        """
        raise NotImplementedError("TODO: walk leaves, free oldest until N freed")

    # ── Maintenance ────────────────────────────────────────────────────

    def reset(self) -> None:
        """Drop the whole tree, return every page to the pool."""
        raise NotImplementedError("TODO: walk + return_pages(...) + reset root")
```

### 3.4 分页显存池源码与「驱逐-分配」协同（`miniengine/kv_memory_pool.py`）

以下是 Milestone 2 中 `miniengine/kv_memory_pool.py` 的完整原始实现：

```python
"""Pre-allocated paged KV cache memory pool — Milestone 2, Part A.

The pool owns a fixed amount of GPU memory, divided into equal-size
**pages**.  Each page holds the KV state for `page_size` tokens for one
layer.  Requests acquire pages as their KV grows and return them when
they finish; the cache itself never reallocates.

Storage layout
--------------
Per layer we keep two tensors

    K, V  :  (num_pages, page_size, num_kv_heads, head_dim)

i.e. page-major.  This shape was chosen because:

* `flash_attn_varlen_func` (and `flash_attn_with_kvcache`) accepts a
  *block table* whose entries are page indices into a tensor with this
  exact layout (`(num_pages, page_size, num_kv_heads, head_dim)`),
  so no reshape/transpose at the kernel boundary.
* `view(-1, num_kv_heads, head_dim)` flattens the first two dims into a
  global slot space, so a per-token `slot_mapping` (`page_idx * page_size
  + offset`) writes directly into the right cell with `index_copy_`.

Page 0 is reserved as a graph-padding scratch sink.  Under-full
CUDA-graph batches address this page at distinct offsets so their
throwaway K/V writes never clobber a real request's KV.
"""

from __future__ import annotations

import logging
import math

import torch

logger = logging.getLogger(__name__)


class KVMemoryPool:
    """Pre-allocated paged KV cache pool.

    Args:
        num_pages:    Total pages in the pool (capacity).  Page 0 is
                      reserved as a CUDA-graph scratch sink, so the
                      number of pages actually handed out is
                      ``num_pages - 1``.
        page_size:    Tokens per page.  Tunable knob — exposed as
                      ``--page-size`` on the CLI.
        num_layers:   Number of transformer layers.
        num_kv_heads: KV heads per layer (GQA).
        head_dim:     Per-head dimension.
        dtype:        KV dtype (typically bfloat16).
        device:       e.g. ``"cuda"``.
    """

    SCRATCH_PAGE = 0  # never handed out — graph padding writes here

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if num_pages < 2:
            raise ValueError(
                f"KV pool needs at least 2 pages (1 scratch + 1 usable), got {num_pages}"
            )

        self.num_pages = num_pages
        self.page_size = page_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]

        # Free list: every page except the reserved scratch page.
        self._free: list[int] = list(range(1, num_pages))

        elem = torch.tensor([], dtype=dtype).element_size()
        bytes_total = (
            2 * num_layers * num_pages * page_size * num_kv_heads * head_dim * elem
        )
        logger.info(
            "KVMemoryPool: %d pages × %d tokens (%.2f GB total, %d usable pages)",
            num_pages,
            page_size,
            bytes_total / 1e9,
            len(self._free),
        )

    # ── Allocation API ─────────────────────────────────────────────────

    def allocate(self, num_pages: int) -> list[int]:
        """Reserve ``num_pages`` pages and return their indices.

        Raises ``RuntimeError`` if the pool cannot satisfy the request.
        """
        if num_pages < 0:
            raise ValueError(f"num_pages must be non-negative, got {num_pages}")
        if num_pages == 0:
            return []
        if len(self._free) < num_pages:
            raise RuntimeError(
                f"KV pool exhausted: requested {num_pages}, "
                f"have {len(self._free)} free pages"
            )
        out = self._free[:num_pages]
        self._free = self._free[num_pages:]
        return out

    def free(self, page_indices: list[int]) -> None:
        """Return the listed pages to the free pool."""
        if not page_indices:
            return
        self._free.extend(page_indices)

    def pages_needed(self, seq_len: int) -> int:
        """How many pages are required to store ``seq_len`` tokens."""
        if seq_len <= 0:
            return 0
        return math.ceil(seq_len / self.page_size)

    # ── Introspection ──────────────────────────────────────────────────

    @property
    def num_free(self) -> int:
        """Pages currently available for allocation (excludes scratch)."""
        return len(self._free)

    @property
    def kv_caches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer ``(K, V)`` cache tensors.

        The attention path holds references to these and indexes into
        them via per-request page tables.  The shape is stable for the
        whole lifetime of the pool: no reallocation, no resizing, no
        swapping the tensors out after construction.
        """
        return list(zip(self.k_caches, self.v_caches))

    # ── Construction helpers ───────────────────────────────────────────

    @classmethod
    def from_budget(
        cls,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        bytes_budget: int,
    ) -> "KVMemoryPool":
        """Convenience: derive ``num_pages`` from a memory budget.

        Picks the largest ``num_pages`` whose total K+V allocation fits
        in ``bytes_budget``.  A floor of 16 pages is enforced so the
        pool is always usable; if the budget is below that the caller
        should bump it (or surface an OOM later).
        """
        elem = torch.tensor([], dtype=dtype).element_size()
        bytes_per_page = (
            2 * num_layers * num_kv_heads * page_size * head_dim * elem
        )
        num_pages = max(16, bytes_budget // bytes_per_page)
        return cls(
            num_pages=int(num_pages),
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
```

#### 物理页所有权守恒定律与池-缓存集成

启用 RadixCache 后，显存池中除 `SCRATCH_PAGE = 0` 外的全部可用物理页 $N_{\text{usable}} = \text{num\_pages} - 1$ 始终满足严格的**所有权互斥守恒**：

$$N_{\text{usable}} = N_{\text{free}} + N_{\text{cached\_unlocked}} + N_{\text{cached\_locked}} + N_{\text{private\_running}}$$

每一张物理页在任意时刻属于且仅属于上述四个集合之一：

1. **空闲链表**（`_free`）：未被任何请求或缓存树持有，立即可分配。
2. **缓存树未锁定页**（`cached_unlocked`）：由 `RadixCache` 持有且节点 `ref_count == 0`，随时可被 `evict()` 回收至 `_free`。
3. **缓存树锁定页**（`cached_locked`）：由 `RadixCache` 持有且 `ref_count > 0`，正被一条或多条在途请求借用读取，**禁止驱逐、禁止写入、请求结束时不得调用 `pool.free()`**。
4. **在途请求私有页**（`private_running`）：由某条在途请求独占（例如新计算的未命中尾部、或尚未凑满一页的末尾残页），在请求完成时其中的满页可移交所有权给 `RadixCache`，未满残页（以及与缓存重复的冗余页）归还 `pool.free()`。

据此，`KVMemoryPool` 需扩展三处接口：

- **绑定缓存引用**：`set_evict_callback` 或保存 `self._radix_cache: RadixCache | None = None`。
- **分配时触发驱逐**（Eviction-on-Allocate）：在 `allocate(num_pages)` 中，当 `len(self._free) < num_pages` 且绑定了缓存时，先调用 `self._radix_cache.evict(num_pages - len(self._free))`，再重新检查 `len(self._free) < num_pages`；仍不足时才抛出 `RuntimeError`。
- **可驱逐容量查询**：暴露属性 `num_evictable -> int`（返回 `self._radix_cache.num_evictable_pages()` 或 `0`）以及总有效可用容量 `num_available = num_free + num_evictable`。调度器准入判定必须使用 `num_available`，否则一旦缓存占满显存池，调度器看到 `num_free == 0` 就会永久死锁拒收新请求。

### 3.5 `RadixCache` 核心算法设计与不变量证明

#### 1. 树边键（Edge Key）与页对齐不变量

为什么不能共享半满的页？假设请求 A 的提示词长度为 40（$P = 32$），第 2 页只填入了 8 个 Token（偏移 $0 \dots 7$）。若将该半满页放入缓存，并发请求 B（与 A 共享前 40 个 Token 但第 41 个 Token 不同）若借用该页并向偏移 $8$ 写入自己的新 KV，将与请求 A 在 Decode 阶段写入偏移 $8$ 的 KV 发生**写写冲突与数据污染**。因此必须维持以下硬不变量：

$$\forall u \neq \text{root}: \quad \text{len}(u.\text{key}) = m \cdot P \; (m \ge 1), \qquad \text{len}(u.\text{pages}) = m$$

- **子节点索引键**：以边首块（首个完整页的 Token 元组 `tuple(key[:page_size])`）作为 `parent.children` 的字典键，实现 $O(1)$ 分支查找且天然保证任意兄弟节点在第一页边界即发生分叉，绝不出现页内分叉。
- **最长页对齐前缀比较**：给定查询序列 `tokens` 与某条边 `node.key`，以步长 `page_size` 逐页比较 `tokens[pos : pos + P] == node.key[offset : offset + P]`，得到的匹配长度必为 $k \cdot P$。

#### 2. 前缀查找（`match_prefix`）与节点分裂

从 `root` 出发，计算可匹配的完整页上限 `usable_len = (len(tokens) // P) * P`（或者若整个提示词恰好全部命中缓存，需要**至少保留最后 1 个 Token 重新前向计算**，以便生成首个输出 Token 的 Logits！这是至关重要的边界条件：如果提示词 100% 命中且 $q = 0$，模型将没有任何 Query Token 产出首字 Logits；因此在调用 `match_prefix` 前或匹配后，须约束 $\text{matched\_tokens} \le \lfloor (\text{len}(\text{prompt}) - 1) / P \rfloor \cdot P$，确保至少留出 $1 \sim P$ 个尾部 Token 执行 Prefill）。

逐层下行过程：

1. 取当前偏移处的首页元组 `first_page = tuple(tokens[pos : pos + P])` 查找 `curr.children`。若不存在，终止遍历。
2. 找到子节点 `child` 后，按页步长 `P` 计算 `child.key` 与 `tokens[pos:]` 的最长公共页数 `matched_pages_in_edge`。
3. 收集 `child.pages[:matched_pages_in_edge]`，推进 `pos += matched_pages_in_edge * P`。
4. **部分边命中时的节点分裂**（Split）：若 `matched_pages_in_edge < len(child.pages)`，则在页边界处将 `child` 一分为二——创建新的中间父节点 `mid` 持有前 `matched_pages_in_edge` 页，将原 `child` 截断为后半段并挂到 `mid.children` 下。关键之处在于 **`mid.ref_count` 必须继承自原 `child.ref_count`**（因为原 `child` 子树中的所有已锁定在途请求依然穿过 `mid`！），且 `mid.last_access = child.last_access`。返回 `last_node = mid`，以便调用方只锁定真正被借用的前缀路径，而不误锁未命中的后半段兄弟分支。
5. 若整条边完全匹配，刷新 `child.last_access = time.monotonic()`，置 `curr = child` 继续向下迭代。
6. 更新 `CacheMetrics`：`total_lookups += 1`、`total_query_tokens += len(tokens)`、`total_hit_tokens += matched_tokens`。

#### 3. SGLang 风格引用计数锁（`inc_lock_ref` / `dec_lock_ref`）

```text
root (ref=2)
 └── node_A [pages 0..3] (ref=2)
      ├── node_B [pages 4..5] (ref=1)  ← Request 1 锁定
      └── node_C [pages 6..7] (ref=1)  ← Request 2 锁定
           └── node_D [pages 8..9] (ref=0) ← 未锁定叶节点，可驱逐！
```

- `inc_lock_ref(node)`：从 `node` 沿 `parent` 指针一路向上走到 `root`（不含 `root` 或统一维护），将路径上每个节点的 `ref_count += 1`，同时刷新 `last_access = now`。
- `dec_lock_ref(node)`：从 `node` 沿 `parent` 指针向上走，将路径上每个节点的 `ref_count -= 1`（断言 `ref_count >= 0`），并刷新 `last_access = now`。

该设计保证了**单字段 $O(1)$ 可驱逐判别**：任意节点 $u$ 的 `ref_count == 0` 当且仅当以 $u$ 为根的整个子树中没有任何节点被在途请求锁定。

#### 4. 插入与并发去重（`insert_and_return`）

当一条请求完成（或完成 Prefill）准备将其满页 `(tokens[:n_full * P], pages[:n_full])` 插入缓存树时，可能存在另一条几乎同时到达的并发请求已经把同一段前缀写入了树中。`insert_and_return(tokens, pages)` 必须优雅处理这种并发重复：

1. 先按页对齐截断：`n_full = min(len(tokens) // P, len(pages))`。
2. 从 `root` 出发逐页下行：
   - 凡是已存在于树中的页，**保留树中原有的物理页**（绝不覆写树中可能正被他人引用的旧页！），将调用方传入的对应页加入 `redundant_pages` 列表——注意一种特殊情况：如果调用方传入的页 ID **本身就是**树中同一个页 ID（即调用方此前借用了这段前缀并在结束时把完整 `page_table` 传了回来），则**绝对不能**把它放进 `redundant_pages` 释放回空闲池！仅当 `caller_page != tree_page` 时才属于真正冗余的副本页。
   - 若在某条边中途发生分叉，按页边界分裂该边，再将剩余未命中的 `(tokens[pos:], pages[pos // P:])` 作为新叶节点挂到分裂点下，并将新增页数计入 `metrics.total_inserted_pages` 与 `self._num_cached_pages`。
3. 返回 `(leaf_node, redundant_pages)`；调用方随后对 `redundant_pages` 调用 `pool.free(redundant_pages)`（以及释放未满一页的末尾残页）。

#### 5. LRU 叶优先驱逐（`evict`）与重置（`reset`）

为什么只能从**叶节点**开始驱逐？因为内部节点的前缀被其所有后代节点依赖；驱逐内部节点会破坏整棵子树的上下文连续性。标准算法采用最小堆（`heapq`）：

1. 遍历全树，收集所有满足 `len(node.children) == 0 and node.ref_count == 0`（且 `node is not self.root`）的可驱逐叶节点，按 `(node.last_access, id(node), node)` 压入最小堆。
2. 循环弹出 `last_access` 最小的叶节点 `leaf`（直到已回收页数 `freed >= n_pages_needed` 或堆为空）：
   - 将 `leaf.pages` 归还给 `self.pool.free(leaf.pages)`；
   - 更新 `freed += len(leaf.pages)`、`self._num_cached_pages -= len(leaf.pages)`、`self.metrics.total_evicted_pages += len(leaf.pages)`；
   - 从父节点 `parent.children` 中摘除 `leaf`；
   - **级联向上检查**：若 `parent is not self.root` 且此时 `len(parent.children) == 0 and parent.ref_count == 0`，则 `parent` 成为新的可驱逐叶节点，立即将其压入最小堆继续参与本轮驱逐！
3. 返回 `freed`。

`reset()` 则深度遍历整棵树（跳过 `root`），将所有节点持有的全部 `pages` 一次性归还 `self.pool.free(...)`，重置 `self.root = RadixNode()` 与 `self._num_cached_pages = 0`。

### 3.6 端到端请求生命周期打通（含 Chunked Prefill 与 CUDA Graph 交互）

在同时开启 Part A（Chunked Prefill）与 Part B（Radix Cache）的完整引擎中，一条请求的生命期严格经历五个阶段：

1. **准入与前缀匹配**：请求首次从 `waiting` 准入时，先调用 `match = radix_cache.match_prefix(req.input_ids[:-1])`（保留末尾至少 1 个 Token 供首字采样），获得 `matched_pages`、`matched_tokens` 与 `last_node`。
   - 立即调用 `radix_cache.inc_lock_ref(match.last_node)` 锁定借用页。
   - 初始化 `_PagedState`：`page_table = list(match.matched_pages)`、`cache_seq_len = match.matched_tokens`、记录 `locked_node = match.last_node` 与 `num_borrowed_pages = len(match.matched_pages)`。
   - 设置 `req.cache_hit_tokens = match.matched_tokens`（供 `/v1/chat/completions` 的 `usage` 字段汇报）。
2. **增量分块预填充**：剩余未命中的提示词长度仅剩 `len(req.input_ids) - match.matched_tokens`。Chunked Prefill 从 `cache_seq_len = match.matched_tokens` 起步，每次推进最多 `chunk_size` 个 Token，**完全跳过已命中前缀的计算**！
3. **分页解码**：与 Milestone 2 的 `paged_batched_decode` 完全兼容——因为借用页与私有页在 `s.page_table` 中是无缝拼接的物理页索引列表，且解码期新写入的 KV 落在 `s.cache_seq_len >= match.matched_tokens`（即已越过所有借用的满页），绝不会覆写任何共享缓存页；若启用了 `--cuda-graph`，`CudaGraphRunner` 也无需任何改动即可直接工作。
4. **请求结束与回插缓存**（`free_paged_state`）：
   - 构造完整已计算的 Token 序列 `full_tokens = req.input_ids + req.output_ids[:s.cache_seq_len - len(req.input_ids)]`（注意边界：最后采样出的停止 Token 可能尚未经过下一次前向写入 KV 池，因此严格以 `s.cache_seq_len` 为实际已写入 KV 池的精确 Token 长度！）。
   - 计算完整满页数 `n_full = s.cache_seq_len // page_size`。
   - **先解锁还是先插入？** 推荐先调用 `radix_cache.dec_lock_ref(s.locked_node)`，再调用 `_, redundant = radix_cache.insert_and_return(full_tokens[:n_full * page_size], s.page_table[:n_full])`（或先插后解，两者均处于单线程调度器主循环内，无并发驱逐竞争）。
   - 归还冗余副本页 `pool.free(redundant)` 以及超出 `n_full` 的未满末尾残页 `pool.free(s.page_table[n_full:])`。
   - 注意异常/取消路径：若请求尚未完成 Prefill 就被中止或回退，务必同样释放 `locked_node` 并仅归还私有页 `s.page_table[num_borrowed_pages:]`，防止物理页泄漏或误释共享页。

---

## 4. 基准测试套件与验收目标

### 4.1 Part B 官方验收目标

使用 `benchmark/bench_cache.py` 对比开启缓存（默认）与关闭缓存（`--disable-radix-cache`）两套配置：

- **`shared` 工作负载**：$K$ 组 × $N$ 题，可调节 `--shared-prefix-len` 与 `--question-len`。**目标：在缓存应明显奏效的前缀长度下（例如 `--shared-prefix-len 2000`），达到至少 2× 吞吐量提升以及至少 2× TTFT 降低。** 同时需对前缀长度执行扫描（sweep），证明加速比随前缀长度增长而持续放大。
- **`multiturn` 工作负载**：$N$ 个会话 × $M$ 轮对话。逐轮命中率应随轮次稳步爬升；`bench_cache` 打印的逐轮明细（per-turn breakdown）应呈现第 0 轮为 `0%`，随后轮次持续上升。**目标：跨轮次聚合实现至少 50% 吞吐量提升以及至少 50% TTFT 降低。** 由于缓存前缀仅能短路 Prefill 计算，多轮对话的总体吞吐增益受限于每个请求中「Prefill Token」相对于「新生成 Token」的占比——需合理选择 `--turns-per-session`（及每轮生成上限 `--max-tokens`），使累积缓存前缀占主导地位。
- **无性能回归**（No regression）：在 `bench_serving` 默认负载（WildChat 风格，前缀共享极低）下，开启缓存与 `--disable-radix-cache` 在并发度 `1 / 4 / 16` 下的吞吐、TTFT 与 TPOT 均应在噪声范围内持平。

### 4.2 `benchmark/bench_cache.py` 负载机制与参数详解

`bench_cache.py` 通过 `aiohttp` 向运行中的服务器发送流式 `POST /v1/chat/completions`（`temperature=0`、`stream=True`），实时记录首 Token 到达时刻（TTFT）、整句延迟，并从 SSE 末帧提取 `usage.cache_hit_tokens`：

#### 1. `shared` 工作负载构造原理

模拟生产环境中按学科分组的 5-shot MMLU 或 RAG 批量问答拓扑，但使用合成文本消除外部数据集依赖并支持自由调节长度：

```python
FILLER_LINE = (
    "The fox is a small omnivorous mammal belonging to several genera. "
)

def make_synthetic_prefix(group_id: int, target_tokens: int) -> str:
    header = f"Group {group_id} context: "
    repeats = max(1, target_tokens // 13 + 1)
    return header + (FILLER_LINE * repeats)

def make_synthetic_question(question_id: int, target_tokens: int) -> str:
    base = f"Question {question_id}: please answer briefly."
    if target_tokens <= 10:
        return base
    needed = target_tokens - 10  # rough length of base in tokens
    repeats = max(0, needed // 15)
    if repeats == 0:
        return base
    return base + " " + (FILLER_LINE * repeats)
```

- **防跨组污染**：每组前缀开头编码 `Group {group_id} context:`，确保不同组在第 1 页即产生不同 Token，在 Radix 树中成为独立分支。
- **防跨题伪命中**：每道题尾部编码全局唯一的 `Question {question_id}:`，确保同组内不同问题仅能命中共享组前缀，而不会在问题尾部产生意外重合。
- **按组 FIFO 派发**：请求按组依次入队，使得每组的首个请求先预热（prime）缓存，同组后续 $N-1$ 个请求即可命中共享前缀。

#### 2. `multiturn` 工作负载构造原理

受 SGLang `benchmark/hicache/bench_multiturn.py` 启发，同时并发运行 $N$ 个会话，每个会话内部串行推进 $M$ 轮：

- 每个会话以包含 `Session {session_id}` 的专属系统提示词开场（约 80–110 Token，跨越多个 32-token 页且防止跨会话串扰）。
- 第 $k$ 轮完成后，将模型真实返回的 `assistant` 文本追加到 `messages` 列表：`messages.append({"role": "assistant", "content": text})`。因此第 $k+1$ 轮的提示词自动包裹了此前全部历史轮次的用户输入与助手回复——这直接检验了 Part B 约束 #2（缓存必须同时插入 `prompt + generation`）。

#### 3. `bench_cache.py` 命令行参数一览

| 参数标志 | 默认值 | 适用负载 | 说明 |
| :--- | :--- | :--- | :--- |
| `--base-url` | `http://localhost:8001` | 通用 | 目标 MiniEngine 服务地址（注意：MiniEngine 默认端口为 `8000`，评测时请按需传入 `--base-url http://localhost:8000`） |
| `--workload` | *必填* | 通用 | 选择 `shared` 或 `multiturn` |
| `--concurrency` | `8` | 通用 | 客户端并发协程数 |
| `--max-tokens` | `64` | 通用 | 单请求最大生成长度；值越小越偏向 Prefill 主导，缓存加速比越显著 |
| `--num-groups` | `10` | `shared` | 独立共享前缀的组数 $K$ |
| `--questions-per-group` | `10` | `shared` | 每组共享同一前缀的问题数 $N$ |
| `--shared-prefix-len` | `500` | `shared` | 每组共享前缀的目标 Token 数 |
| `--question-len` | `0` | `shared` | 每道题独立尾部的目标 Token 数（`0` 表示仅使用约 5–10 Token 的简短问句） |
| `--num-sessions` | `16` | `multiturn` | 并发多轮对话会话总数 $N$ |
| `--turns-per-session` | `5` | `multiturn` | 每个会话串行执行的对话轮数 $M$ |

### 4.3 缓存加速比的阿姆达尔定律（Amdahl's Law）定量建模

设单条请求的提示词长度为 $L_p$（其中缓存命中率为 $h \in [0, 1]$），生成长度为 $L_d$。记单步 Prefill 吞吐率为 $R_p$（tokens/s），Decode 吞吐率为 $R_d$（tokens/s，通常在低并发下 $R_p \gg R_d$）。

- **TTFT 加速比**：TTFT 近似完全由未命中的 Prefill 计算时间主导，因此理论加速比可达：
  $$S_{\text{TTFT}} \approx \frac{L_p / R_p + t_{\text{overhead}}}{(1 - h) L_p / R_p + t_{\text{overhead}}} \longrightarrow \frac{1}{1 - h}$$
  在 `shared` 负载（$K=10, N=10, L_{\text{prefix}} = 2000, L_{\text{question}} \approx 10$）中，每组首题未命中、后 9 题命中约 99% 前缀，全局命中率 $h \approx 0.9 \times 0.99 \approx 89\%$，因此 TTFT p50 降幅通常远超 2×（可达 5×–20×）。
- **端到端吞吐加速比**：受限于未加速的 Decode 阶段时间 $T_d = L_d / R_d$：
  $$S_{\text{throughput}} = \frac{T_p + T_d}{(1 - h) T_p + T_d} = \frac{1 + T_d / T_p}{(1 - h) + T_d / T_p}$$
  在 `multiturn` 负载中，设每轮新增用户输入与回复总长为 $\Delta L$，系统提示词为 $L_0$，则第 $t$ 轮（$t = 0, \dots, M-1$）的提示词长度呈等差数列 $L_p(t) = L_0 + t \cdot \Delta L$，而总前缀计算量呈二次增长 $\sum_{t=0}^{M-1} L_p(t) = M L_0 + \frac{M(M-1)}{2}\Delta L$，总解码量仅随 $M$ 线性增长 $M L_d$。因此**增大轮数 $M$（例如 `turns-per-session` 取 10–15）或适当控制 `--max-tokens`**，能够迅速拉高 Prefill 占比 $T_p / T_d$，轻松跨越「聚合吞吐提升 ≥ 50% 且 TTFT 降低 ≥ 50%」的验收门槛。

### 4.4 通用吞吐与精度回归基准（`bench_serving.py` 与 `bench_accuracy.py`）

来自 `README.md` 的标准回归命令与参数说明：

```bash
# 服务吞吐/延迟基准（默认 1024 输入 / 512 输出，randomness 0.5，并发扫描 1→32）
python -m benchmark.bench_serving

# 指定并发度做无回归验证
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50

# 自定义长度与随机度（Part A OOM 复现与 chunking 验证）
python -m benchmark.bench_serving --input-len 4096 --output-len 128 --randomness 1.0 --concurrencies 1,4,16

# MMLU 精度验证（200 道选择题，短输出，快速校验分块与缓存无数值偏差）
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200
```

| `bench_serving.py` 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--input-len` | `1024` | 目标输入长度（tokens），提示词采样自 WildChat-1M 并截断/填充 |
| `--output-len` | `512` | 目标输出长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` 固定等于目标长度；`0.0` 在 `[1, target]` 均匀分布；`0.5` 在 `[target/2, target]` 均匀分布 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环并发度扫描列表（亦支持 `--request-rate` 泊松到达开环模式） |
| `--num-requests` | 自动：`max(conc*2, 8)` | 每个并发度发送的请求总数 |

---

## 5. 加分项：解码期抢占回退（Bonus: Retraction，高阶）

### 5.1 问题根源与官方要求

即便同时启用了 Chunked Prefill 与 Radix 前缀缓存，推理引擎在 **Decode（解码）阶段**依然可能发生 OOM。根源在于解码阶段的页面增长是**增量且不可预测的**——引擎无法预先知道一条请求最终会生成多少 Token，而准入控制也不可能按 `max_new_tokens` 最坏情况提前预留全部物理页（否则会彻底摧毁并发度）。如果正在运行的请求持续生成且没有足够多的请求及时结束，KV 池最终会被耗尽；下一次解码步尝试申请新页时分配失败，整个请求乃至调度步随之崩溃。

观察 `miniengine/engine.py` 中 `paged_batched_decode` 的页面扩容逻辑即可清晰看到故障触发点：

```python
    @torch.inference_mode()
    def paged_batched_decode(self, requests: list[Request]) -> list[int]:
        """One new token per request — tries CUDA graph; falls back to eager."""
        if not requests:
            return []
        assert self.pool is not None
        states = [self._state(r) for r in requests]

        # Grow page tables if cache_seq_len + 1 outgrows the current allocation.
        for s in states:
            need = self.pool.pages_needed(s.cache_seq_len + 1)
            if need > len(s.page_table):
                s.page_table.extend(self.pool.allocate(need - len(s.page_table)))
```

当 `sum(need - len(s.page_table) for s in states) > pool.num_free + pool.num_evictable` 时，`self.pool.allocate(...)` 会抛出 `RuntimeError("KV pool exhausted ...")`。

**抢占回退**（Retraction）是生产推理引擎（如 vLLM 与 SGLang）解决此问题的标准机制：当 KV 池无法满足下一解码步的页面分配需求时，调度器从当前活跃集合（active set）中挑选一名**牺牲者**（victim），将其占用的全部 KV 物理页释放回显存池，并将该请求重新压回等待队列（waiting queue）。其余在途请求借释放出的页面得以继续推进；被回退的请求将在显存容量恢复后被重新准入并重新执行 Prefill。选择**最晚到达**（youngest）或**剩余待完成工作量最大**（largest-remaining-work）的请求作为牺牲者，是一个合理的起始启发式策略。

#### 获取加分的 3 项必选要求

1. 构造一个在未实现 Retraction 时能够稳定触发引擎解码期 OOM 的工作负载（例如：调小 `--kv-pool-gb` 或配合高 `--max-running` 与长 `--output-len`、`--randomness 1.0`，确保所有请求在 Prefill 阶段均能通过准入，但在共同 Decode 增长数十步后耗尽 KV 池）。
2. 实现 Retraction 机制，并证明同一工作负载能够顺利全部完成。
3. 在报告中详细阐述你的牺牲者选择策略（victim-selection policy）以及对各类边界情况的处理方式（包括正在执行半途的 Chunked Prefill 请求、被借用并加锁的缓存前缀页等）。

报告中需同时附上**未实现前的失败基线**与**实现 Retraction 后的成功运行**两张终端截图。

### 5.2 Retraction 的关键工程设计与边界条件

1. **前置容量检查与原子回退**：与其在 `paged_batched_decode` 循环中途分配失败后处理半分配状态（部分请求已拿到新页、后续请求抛异常），不如在调度器进入 `paged_batched_decode` 之前**预先统计本解码步整个活跃批次所需的新增总页数** `pages_to_grow`：
   $$\text{pages\_to\_grow} = \sum_{r \in \text{running}} \max\!\left(0,\; \left\lceil \frac{s_r.\text{cache\_seq\_len} + 1}{P} \right\rceil - \text{len}(s_r.\text{page\_table})\right)$$
   只要 `pool.num_free + pool.num_evictable < pages_to_grow` 且 `len(running) > 1`（或存在可回退的 `prefilling` 请求），循环挑选牺牲者执行回退，直至容量满足要求。
2. **牺牲者选择策略**：
   - **优先回退在途 `prefilling` 请求**：处于分块预填充半途的请求尚未向客户端吐出任何 Token，回退代价最低且无需维护已生成后缀。
   - **其次在 `running` 中按 LIFO（最晚到达 / 已生成最少）选择**：淘汰最新加入的请求可以最大化保护最早到达请求（避免长尾饥饿）并最大化保留已完成的解码进度；同时应优先把回退请求**压回等待队列队首**（`waiting.appendleft(victim)`），避免该请求无限次被新请求插队导致饿死。
3. **流式 SSE 语义下的无损重算**（Re-prefill Invariant）：被回退的 `running` 请求已经把 `victim.output_ids` 中的历史 Token 推送进了 `token_queue` 并通过 SSE 发给了客户端，**已发送的文本无法撤回**。因此，回退后必须保持 `victim.output_ids` 不变，在重新准入执行 Re-prefill 时，将 `victim.input_ids + victim.output_ids` 作为完整提示词序列重新计算 KV（且其中提示词前缀仍可命中 Radix Cache！），重算完成后直接采样下一个新 Token 并继续追加，**绝不重复向 `token_queue` 推送旧 Token**。同时在 `Request` 统计口径上，`num_input_tokens` 仍应只统计原始 `input_ids` 长度，避免污染 `usage.prompt_tokens`。
4. **与 Radix Cache 锁定页的正确交互**：回退牺牲者时，绝不能盲目调用 `pool.free(s.page_table)`——因为其中前 `num_borrowed_pages` 张页的所有权属于 `RadixCache`！正确销毁顺序为：
   - 仅释放该请求独占的私有页：`pool.free(s.page_table[s.num_borrowed_pages:])`；
   - 对 `s.locked_node` 调用 `radix_cache.dec_lock_ref(s.locked_node)`（若此时该前缀无其他在途请求借用，这些页会立刻变为可驱逐页，直接计入 `pool.num_evictable` 供紧接着的 `allocate` 回收！）；
   - 从 `engine._paged_state` 中清除该请求的状态，并将其状态重置为 `RequestStatus.WAITING`。
5. **防活锁与单请求不可拟合兜底**：当活跃集合中仅剩最后 1 条请求仍无法满足扩容需求时，不可将其回退（否则陷入无限「准入 → 解码 OOM → 回退 → 再准入」活锁），此时应安全终止该单条超限请求并向其 `token_queue` 发送结束信号，避免拖垮整个服务进程。

---

## 6. 运行命令与 Gradescope 交付物清单

### 6.1 标准启动命令（Running）

```bash
# Milestone-2 baseline (for comparison)
python -m miniengine --model Qwen/Qwen3-8B --mode paged --mem-fraction-static 0.85 --page-size 32

# Milestone-3 (Part A + Part B; Part B is on by default)
python -m miniengine --model Qwen/Qwen3-8B --mode paged --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512
```

### 6.2 必选服务端 CLI 参数汇总

| 参数标志 | 说明 |
| :--- | :--- |
| `--prefill-chunk-size N` | 单步 Prefill 的 Token 预算上限（`0` 表示禁用分块）。 |
| `--disable-radix-cache` | 禁用前缀缓存（默认开启）。 |

### 6.3 Gradescope PDF 实验报告交付清单

所有基准测试均须在 **NVIDIA L4 GPU** 上使用 **`Qwen/Qwen3-8B`** 运行，以保证不同提交之间的结果具备横向可比性。请为以下第 1–9 项附上清晰的终端截图，并将核心指标汇总成对比数据表：

#### Part A — 分块预填充（Chunked Prefill）

1. **OOM 规避实证**：展示一组在 `--prefill-chunk-size 0` 下发生 CUDA OOM、而在分块配置下顺利完成的 `bench_serving` 调用对比，同时呈现服务端报错日志与客户端结果。
2. **MMLU 精度校验**：运行 `bench_accuracy` MMLU，对比 `--prefill-chunk-size 0` 与分块配置下的准确率，确认差异处于噪声范围内。
3. **无性能回归评测**：在并发度 `1 / 4 / 16` 下运行 `bench_serving` 默认负载（以及说明所选 `chunk_size` 与 `input_len` 权衡推理的触发分块配置），对比 `--prefill-chunk-size 0` 与分块路径的 TTFT p50/p99、TPOT p50/p99 与生成吞吐量，确认无回归。

#### Part B — Radix 前缀缓存（Radix Prefix Cache）

4. **`shared` 固定配置对比**：在固定参数下运行 `bench_cache.py --workload shared`（例如 10 组 × 10 题、`--shared-prefix-len 2000`、`--concurrency 4`），对比开启缓存与 `--disable-radix-cache`。汇报墙钟时间、吞吐量、TTFT p50/p99 与缓存命中率。**必须达成至少 2× 吞吐提升与至少 2× TTFT 降低。**
5. **`shared` 前缀长度扫描**：在开启缓存条件下，对 `bench_cache.py --workload shared` 扫描 `--shared-prefix-len` ∈ `{200, 500, 2000, 4000}`，展示加速比随前缀长度增加而增长的趋势。
6. **`multiturn` 多轮对话对比**：运行 `bench_cache.py --workload multiturn` 对比开启与关闭缓存，完整展示逐轮明细（per-turn breakdown，第 0 轮 0% 并逐轮攀升）。**在足够长的多轮对话配置下，跨轮次聚合达成至少 50% 吞吐提升与至少 50% TTFT 降低。**
7. **低共享场景无回归**：在并发度 `1 / 4 / 16` 下运行 `bench_serving` 默认负载，对比 `--disable-radix-cache` 与默认开启状态，确认吞吐、TTFT 与 TPOT 均在噪声范围内持平。

#### Bonus — 解码期抢占回退（Retraction，选做）

8. **基线故障复现**：默认设置（无 Retraction）下稳定触发解码期 KV 池耗尽 OOM 的工作负载运行截图。
9. **Retraction 完赛与设计说明**：实现 Retraction 后同一工作负载完整运行的终端截图，以及关于牺牲者选择策略与边界条件（在途分块请求、锁定缓存页、流式无损重算等）的设计说明。

---

## 关联章节导航

- 上一里程碑：[Milestone 2：分页 KV 池、PagedAttention、torch.compile 与 CUDA Graph](../milestone2-paged-kv/)
- 下一里程碑：[Milestone 4：高阶推理优化三选一（投机解码 / PD 分离 / 量化）](../milestone4-advanced/)
- 关联理论讲次：[Lecture 03：现代推理服务引擎（PagedAttention 与 SGLang）](../lec03-serving-engines/) · [Lecture 06：Prefill-Decode 分离与 SarathiServe 分块混批](../lec06-disaggregation/) · [Lecture 08：SGLang 工业架构深度解析](../lec08-sglang-guest/) · [Lecture 10：FlashAttention 与 FlashInfer 高效注意力内核](../lec10-efficient-attention/)
