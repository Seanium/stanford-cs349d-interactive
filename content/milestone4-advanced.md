本讲对应 Stanford CS349D **MiniEngine Milestone 4**（提交截止时间为 [Lecture 18](../lec18-multitenancy/)）及结课日 **Lecture 19（Project Presentations，Wed Jun 3）**。在依次完成 [Milestone 1 连续批处理](../milestone1-batching/)、[Milestone 2 分页 KV 池与编译/图捕获](../milestone2-paged-kv/) 及 [Milestone 3 分块预填充与 Radix 前缀缓存](../milestone3-chunked-radix/) 后，Milestone 4 要求在完整的 Milestone 3 引擎之上任选一条高阶赛道完成端到端设计、代码落地与量化评测：**Track 1 HiCache（GPU + CPU 分层 KV 缓存）**、**Track 2 投机解码（Speculative Decoding）** 或 **Track 3 自主研究提案（Your Own Proposal）**。下文完整译介 `milestones/milestone4.md` 与 `README.md` 全部规范，逐文件解剖 MiniEngine 底座源码（`__init__.py`、`core.py`、`__main__.py`、`kv_memory_pool.py`、`model.py`、`engine.py`）与各赛道扩展边界，并给出面向 NVIDIA L4 + `Qwen/Qwen3-8B` 的第一性原理推导与工程实现蓝图。

---

## 1. Milestone 4 总体目标与 MiniEngine 底座架构

### 1.1 官方实验目标与三条赛道总览（Objective）

Milestones 1–3 构建了推理服务引擎的核心能力：连续批处理（Continuous Batching）、搭载 PagedAttention 的分页 KV 显存池（Paged KV Pool）、`torch.compile` + CUDA Graphs、分块预填充（Chunked Prefill）以及 Radix 前缀缓存（Radix Prefix Cache）。从这里开始进入**高阶特性**（Advanced Features）阶段——这些特性均已部署于真实生产级推理系统，且各自开辟一条独立的研究与工程演进方向。

在 Milestone 4 中，需要从下述三条赛道中**任选其一**并端到端交付：完成系统设计、代码实现，并在 `bench_serving` / `bench_cache`（选择 Track 3 时采用你自行定量论证的工作负载）上给出量化实验证明。每条赛道均设有明确的“满分（Full Credit）”达标线以及一项或多项加分机会（Bonus Opportunities）。

| 赛道 | 主题 | 参考资料 |
| :--- | :--- | :--- |
| **1** | **HiCache**：为 Radix 前缀缓存扩展 CPU 层级 KV 存储 | <https://www.lmsys.org/blog/2025-09-10-sglang-hicache/> |
| **2** | **投机解码**（Speculative Decoding）：基于草稿模型的解码加速 | <https://arxiv.org/abs/2211.17192> |
| **3** | **自主研究提案**（Your Own Proposal）：调度、算子内核、批处理或其他自选方向 | — |

所有赛道都必须**直接叠加在你的 Milestone 3 引擎之上**。严禁为了降低某条赛道的实现难度而关闭 Chunked Prefill 或 Radix Cache——所有对比实验的统一基线均为 **Milestone 3 默认配置**（milestone-3 default）。

### 1.2 MiniEngine 系统架构与模块分工（`README.md` 与 `__init__.py`）

MiniEngine 是一个面向教学的极简 LLM 推理服务引擎，受 [mini-sglang](https://github.com/sgl-project/mini-sglang) 启发。引擎对外提供兼容 OpenAI 的 HTTP API，并在架构组织上将**调度器**（Scheduler）确立为贯穿整个系列实验的核心优化靶点。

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

| 模块 | 源码文件 | 核心职责 | Milestone 4 主要修改面 |
| :--- | :--- | :--- | :--- |
| **init** | `miniengine/__init__.py` | 包元信息与版本号声明（`__version__ = "0.1.0"`） | 保持不变 |
| **core** | `miniengine/core.py` | 核心数据结构：`RequestStatus`、`Request`、`SamplingParams`、`TokenOutput` | Track 1 升级锁/统计；Track 2 草稿 KV 状态与接受计数；Track 3 调度优先级/SLO 元数据 |
| **model** | `miniengine/model.py` | 纯 PyTorch 裸金属 Qwen3（GQA + QK-Norm + RoPE + SwiGLU），直接加载 HuggingFace safetensors 权重 | Track 2 批量验证 `K+1` Logits、树掩码或 EAGLE-3 末层隐状态输出；Track 3 量化/自定义算子 |
| **kv_memory_pool** | `miniengine/kv_memory_pool.py` | 静态预分配分页 KV 池（页优先布局与 `SCRATCH_PAGE = 0`） | Track 1 配套 `CPUKVMemoryPool`（Pinned Memory）与 D2H/H2D 拷贝原语 |
| **radix_cache** | `miniengine/radix_cache.py` | Milestone 3 页粒度 Radix 前缀缓存与 LRU 驱逐 | Track 1 扩展为 `HiRadixTree`（双层节点驻留与异步降级/升级） |
| **engine** | `miniengine/engine.py` | 封装 `model.CausalLM`——分词、Prefill、单请求与批量分页 Decode、CUDA Graph 捕获回放 | Track 1 绑定 HiCache 与专用传输 CUDA Stream；Track 2 加载双模型与多 Token 验证/回滚 |
| **sampler** | `miniengine/sampler.py` | Top-k / Top-p / Temperature / Repetition Penalty 采样 | Track 2 拒绝采样（Rejection Sampling）与概率分布对齐 |
| **scheduler** | `miniengine/scheduler.py` | 后台调度线程与迭代循环（**核心优化靶点**） | Track 1 异步升级预取调度；Track 2 解码阶段投机循环接入；Track 3 新调度策略主阵地 |
| **server** | `miniengine/server.py` | 兼容 OpenAI API 的 FastAPI 服务层（SSE 流式输出）及 `/cache_stats` 观测端点 | 扩展指标暴露（如 HiCache CPU 命中率、Spec-Dec 平均接受长度与目标前向比） |
| **cli** | `miniengine/__main__.py` | CLI 参数解析与服务装配入口 | 注册各赛道必选与可选命令行标志 |

包初始化文件 `miniengine/__init__.py` 完整源码如下：

```python
"""MiniEngine - A minimal LLM serving engine for educational purposes."""

__version__ = "0.1.0"
```

### 1.3 核心数据结构（`miniengine/core.py`）

请求在系统中的全生命周期流转路径为：`Client request → Server → Scheduler → Engine → Scheduler → Server → Client response`。`miniengine/core.py` 保持与具体调度模式和注意力后端解耦，已在 Milestone 3 预留 `cache_hit_tokens` 字段以向 `/v1/chat/completions` 的 `usage` 块透传前缀缓存命中计数：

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

在 Milestone 4 中对 `Request` 进行最小化增量扩展时，需严守“公共数据契约简洁、底层状态封装在引擎内部”的设计原则：

- **Track 1（HiCache）**：沿用 `Request.cache_hit_tokens` 上报总前缀命中 Token 数（GPU 命中 + 经 H2D 升级成功的 CPU 命中），使 `bench_cache.py` 无需改动即可绘制完整的逐轮命中率对照表；可在引擎或缓存层另记 `cpu_hit_tokens` / `promoted_pages` 并在 `/cache_stats` 中暴露分层命中细分。
- **Track 2（投机解码）**：单步投机验证可能一次产出 $1 \sim K+1$ 个有效 Token，需注意 `Request.is_finished` 的截断边界（当剩余可生成预算 `max_new_tokens - num_output_tokens < accepted_count` 或中途出现停机 Token 时，必须只追加并流式推送截至终止位置的 Token）；同时可在引擎或请求级记录 `target_forwards`、`spec_accepted_tokens`、`spec_steps` 以精确计算平均接受长度与每 Token 目标前向次数。
- **Track 3（自主提案）**：若做 SLO 感知或优先级调度，可在 `Request` 上新增 `priority` / `deadline` / `tenant_id` 等可选字段，且保持默认值向后兼容 OpenAI API。

### 1.4 CLI 启动入口与参数透传（`miniengine/__main__.py`）

`miniengine/__main__.py` 负责解析所有命令行标志、装配 `Engine` 与 `Scheduler`、挂载 FastAPI 全局对象并启动 `uvicorn`。完整基线源码如下：

```python
"""
CLI entry point — launch the MiniEngine server.

Usage:
    # Milestone 1 baseline
    python -m miniengine --model Qwen/Qwen3-8B --mode batched

    # Milestone 2: paged + torch.compile
    python -m miniengine --model Qwen/Qwen3-8B \\
        --mode paged --mem-fraction-static 0.85 \\
        --page-size 32 --torch-compile

    # Plus extra-credit CUDA graphs
    python -m miniengine --model Qwen/Qwen3-8B \\
        --mode paged --mem-fraction-static 0.85 \\
        --page-size 32 --torch-compile \\
        --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32
"""

from __future__ import annotations

import argparse
import logging

import torch
import uvicorn

from miniengine.engine import Engine, ATTENTION_BACKENDS
from miniengine.scheduler import Scheduler
from miniengine import server as srv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="miniengine",
        description="Minimal LLM serving engine",
    )
    p.add_argument(
        "--model", type=str, required=True, help="HuggingFace model id or local path"
    )
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    p.add_argument("--device", type=str, default="cuda", help="Device to load model on")
    p.add_argument(
        "--max-running",
        type=int,
        default=16,
        help="Max concurrent requests in the scheduler",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="paged",
        choices=["baseline", "batched", "paged"],
        help="Scheduling mode: baseline (one request at a time), "
        "batched (iteration-level batching, milestone 1), "
        "or paged (paged KV + flash_attn varlen, milestone 2)",
    )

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
        "--flashinfer-workspace-mb",
        type=int,
        default=128,
        help="paged: scratch buffer size for flashinfer wrappers (MB)",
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
        "--kv-pool-gb",
        type=float,
        default=None,
        help="paged: explicit KV-pool size in GB (overrides --mem-fraction-static)",
    )
    p.add_argument(
        "--activation-reserve-gb",
        type=float,
        default=4.0,
        help="paged: fallback VRAM held back from the pool for forward "
        "activations when neither --mem-fraction-static nor --kv-pool-gb "
        "is set",
    )
    p.add_argument(
        "--max-position",
        type=int,
        default=16384,
        help="paged: max RoPE position; cos/sin tables are sized at engine init",
    )

    # ── Milestone-2 accelerator flags (additive) ───────────────────────
    p.add_argument(
        "--torch-compile",
        action="store_true",
        help="Enable torch.compile on per-layer MLP and RMSNorm sub-modules",
    )
    p.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture decode CUDA graphs at fixed batch sizes (requires --mode paged)",
    )
    p.add_argument(
        "--cuda-graph-batch-sizes",
        default="1,2,4,8,16,32",
        help="paged: comma-separated bucket batch sizes to capture",
    )
    p.add_argument(
        "--cuda-graph-max-pages",
        type=int,
        default=32,
        help="paged: max KV pages per sequence the captured graph supports",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("miniengine")

    dtype = getattr(torch, args.dtype)
    logger.info(
        "Initializing engine  model=%s  dtype=%s  mode=%s",
        args.model,
        args.dtype,
        args.mode,
    )

    bs_list = (
        [int(x) for x in args.cuda_graph_batch_sizes.split(",") if x.strip()]
        if args.cuda_graph
        else None
    )

    engine = Engine(
        model_path=args.model,
        dtype=dtype,
        device=args.device,
        mode=args.mode,
        torch_compile=args.torch_compile,
        cuda_graph=args.cuda_graph,
        page_size=args.page_size,
        mem_fraction_static=args.mem_fraction_static,
        kv_pool_gb=args.kv_pool_gb,
        activation_reserve_gb=args.activation_reserve_gb,
        max_position=args.max_position,
        cuda_graph_batch_sizes=bs_list,
        cuda_graph_max_pages=args.cuda_graph_max_pages,
        attention_backend=args.attention_backend,
        flashinfer_workspace_mb=args.flashinfer_workspace_mb,
    )
    sched = Scheduler(engine=engine, max_running=args.max_running, mode=args.mode)

    # Wire up the server module globals
    srv.engine = engine
    srv.scheduler = sched
    srv.model_id = args.model

    # Start scheduler background thread
    sched.start()

    logger.info("Starting server on %s:%d", args.host, args.port)
    try:
        uvicorn.run(srv.app, host=args.host, port=args.port, log_level="info")
    finally:
        sched.stop()


if __name__ == "__main__":
    main()
```

在 Milestone 3 已叠加 `--prefill-chunk-size` 与 `--disable-radix-cache` 的基础上，Milestone 4 需按所选赛道在 `parse_args()` 中增量注册以下标志并透传至 `Engine` / `Scheduler`：

- **Track 1**：`--cpu-cache-size-gb`（`type=float, default=0.0`）与 `--hicache-overlap`（`action="store_true"`）。
- **Track 2**：`--speculative-draft-model`（`type=str, default=""`）与 `--speculative-num-draft-tokens`（`type=int, default=5`）。
- **Track 3**：按一致风格自定义标志（如 `--<thing>`、`--disable-<thing>`、`--<thing>-size N`）。

### 1.5 统一评测硬件账本：NVIDIA L4 + `Qwen/Qwen3-8B` 第一性原理分析

所有提交报告均要求在 **NVIDIA L4**（24 GiB GDDR6，显存带宽 $B_{\text{HBM}} \approx 300\text{ GB/s}$，FP16/BF16 Tensor Core 稠密算力 $F_{\text{peak}} \approx 121\text{ TFLOPS}$，算术强度拐点 $I^* = F_{\text{peak}} / B_{\text{HBM}} \approx 403\text{ FLOPs/Byte}$，PCIe Gen4 x16 理论单向带宽 $31.5\text{ GB/s}$、实测锁页 DMA 有效带宽约 $20\text{--}26\text{ GB/s}$）上运行 **`Qwen/Qwen3-8B`**（36 层、$d_{\text{model}} = 4096$、$d_{\text{ff}} = 12288$、$n_q = 32$、$n_{kv} = 8$、$d_h = 128$、$V = 151936$、FP16/BF16 每元素 $b = 2\text{ B}$）。

按标准命令 `--mem-fraction-static 0.85 --page-size 32` 计算静态资源与动态瓶颈：

1. **模型权重与 CUDA 上下文占用**：`Qwen/Qwen3-8B` 参数量约 $8.19\times 10^9$，FP16 权重占用 $W_{\text{target}} \approx 16.38\text{ GB}$。
2. **GPU 分页 KV 池容量墙（Track 1 的物理根源）**：静态总预算为 $0.85 \times 24\text{ GB} = 20.4\text{ GB}$，扣除权重与上下文后 KV 池仅余约 $M_{\text{KV}} \approx 4.0\text{ GB}$。单页（$P = 32$）占用显存为：
   $$M_{\text{page}} = 2 \cdot L \cdot n_{kv} \cdot P \cdot d_h \cdot b = 2 \times 36 \times 8 \times 32 \times 128 \times 2 = 4{,}718{,}592\text{ B} = 4.5\text{ MiB}$$
   因此 GPU KV 池总容量约为：
   $$N_{\text{gpu\_pages}} = \left\lfloor \frac{4.0\text{ GB}}{4.5\text{ MiB}} \right\rfloor \approx 847\text{ 页} \quad (\text{扣除 } \texttt{SCRATCH\_PAGE} \text{ 后可用约 } 846\text{ 页} \approx 27{,}072\text{ Tokens})$$
   一旦多轮对话的工作集超过约 $27\text{K}$ Tokens，纯 HBM 的 RadixCache 必然开始大规模 LRU 驱逐，触发命中率悬崖。
3. **单并发自回归解码访存墙（Track 2 的物理根源）**：并发度 $B = 1$ 时，单步 Decode 的计算量约为 $2 W_{\text{target}}$ FLOPs，但必须将整个权重从显存读取一遍，算术强度仅约 $I \approx 1\text{ FLOP/Byte} \ll I^* \approx 403\text{ FLOPs/Byte}$。因此单步前向时延下界严格受限于显存带宽：
   $$T_{\text{target}}(1) \ge \frac{W_{\text{target}}}{B_{\text{HBM}}} \approx \frac{16.38\text{ GB}}{300\text{ GB/s}} \approx 54.6\text{ ms/step}$$
   在单次目标前向中并行验证 $K+1$（例如 $6$）个 Token 时，权重依然只需读取一次，额外算力远未达到 $I^*$ 的计算拐点，因而 $T_{\text{target}}(K+1) \approx T_{\text{target}}(1)$——这正是投机解码能够将单并发 TPOT 压低至传统自回归下界以下的第一性原理基础。

---

## 2. 赛道一（Track 1）：HiCache 分层 KV 缓存（GPU + CPU）

### 2.1 官方规范、必选 CLI、验收目标与加分项

Milestone 3 的 Radix 缓存完全驻留在 GPU HBM 中。一旦 GPU KV 池填满，LRU 驱逐机制会将页面释放回空闲列表，被驱逐的缓存前缀就此**彻底消失**——下一个本来能够命中该前缀的请求必须从头重新执行 Prefill。在长程工作负载（深度多轮对话、大量并发会话、大规模 RAG 语料库）下，纯 HBM 缓存会遭遇**命中率悬崖**（fall off a cliff）：工作集一旦超出显存容量，命中率就会急剧坍塌。

**HiCache**（SGLang 的分层缓存架构，参见 [SGLang HiCache 博客](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/) 以及 [Lecture 08](../lec08-sglang-guest/) 与 [Lecture 09](../lec09-context-management/) 中的上下文分层缓存原理）在 HBM 之下新增一层 CPU 内存池。被驱逐的 GPU 页面不再直接丢弃，而是**降级**（Demote）至 CPU 侧内存池；当后续查找命中驻留在 CPU 中的前缀时，引擎触发 H2D 拷贝在请求执行前将这些页面重新**升级**（Promote）回 GPU。同一台机器上的 CPU DRAM 容量通常是 HBM 的 $10\text{--}100\times$，因此有效缓存容量也按相同倍数放大。

在本里程碑中，你只需实现 **GPU + CPU** 两层结构。

#### 需要构建的内容（What to build）

扩展 `miniengine/radix_cache.py`（或新增同级模块 `miniengine/hicache.py`）实现 `HiRadixTree`，满足以下五项核心行为：

1. **按节点追踪驻留层级**（Tracks tier per node）：每个 Radix 节点的页面要么位于 **GPU 池**，要么位于新建的 **CPU 池**——即引擎启动时预分配的锁页内存（Pinned Memory）张量，每层形状为 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`，容量由新标志 `--cpu-cache-size-gb` 控制。
2. **GPU 驱逐时执行降级**（Demotes on GPU eviction）：当 GPU 池需要空闲页时，不再直接将 LRU Radix 条目丢弃，而是将其 KV 页面通过 **D2H** 拷贝至 CPU 池，更新节点元数据指向新的 CPU 层槽位，随后将原 GPU 页释放回 GPU 空闲池。
3. **缓存命中时执行升级**（Promotes on hit）：当查找命中一个 CPU 驻留前缀时，向 GPU 池申请新的空闲页，从 CPU 池执行 **H2D** 拷贝，把节点重新指向 GPU 页并释放对应的 CPU 槽位。随后该请求按正常的 GPU 缓存命中路径继续执行。
4. **CPU 层溢出时执行驱逐**（Evicts the CPU tier on overflow）：CPU 池同样具有容量上限。当 CPU 池填满时，按 LRU 策略驱逐最旧的 CPU 条目（直接彻底丢弃——下方没有更低存储层）。
5. **在并发下保持严格正确**（Stays correct under concurrency）：触发页面升级的请求必须在整个 Prefill 期间持有涉及页面的引用锁（沿用 Milestone 3 的 `inc_lock_ref` / `dec_lock_ref` 模式）。

请使用**专用 CUDA 流上的非阻塞拷贝**（non-blocking copies on a dedicated CUDA stream），以便在条件允许时将降级/升级流量与模型执行重叠。注意：**锁页主机内存**（Pinned Host Memory）是实现异步 H2D 拷贝的必要前提。

#### 必选命令行参数（Required CLI）

| 参数标志 | 说明 |
| :--- | :--- |
| `--cpu-cache-size-gb N` | CPU KV 缓存层大小（单位 GiB）。设为 `0` 时禁用 HiCache（Radix 缓存保持纯 GPU 模式）。 |
| `--hicache-overlap` *（可选）* | 使用专用 CUDA stream 执行异步降级/升级。默认关闭——建议先以阻塞拷贝打通正确性，再开启此开关冲刺性能优化加分项。 |

#### 验收目标（Target）

使用 `bench_cache.py --workload multiturn` 作为评测工具——它是最能清晰暴露缓存距离（cache distance）压力的工作负载：

1. **复现纯 GPU 缓存悬崖**（Demonstrate the GPU-only cliff）：在 HiCache **关闭**（即 Milestone 3 基线）的条件下，找到一组 `--num-sessions` / `--turns-per-session` 配置，使逐轮命中率细分表在早期轮次表现强劲，随后随着工作集突破 GPU 池容量而**急剧下跌**。该坍塌必须在逐轮表中清晰可见（例如第 1 轮 $\ge 70\%$，到最后一轮 $< 20\%$）。在报告中注明 GPU 池容量（`mem-fraction-static`），以便读者直观看到容量墙位置。
2. **用 HiCache 恢复高位命中率**（Restore the hit rate with HiCache）：启用 HiCache 并配置 $\ge 10\times$ GPU 池大小的 CPU 池，重跑完全相同的工作负载。逐轮命中率必须在**所有轮次维持高位**（不再坍塌）。将新的逐轮表与（1）并排对比呈现。
3. **端到端完整跑通**（End-to-end completion）：工作负载必须正确完成（Token 级输出正常、无死锁挂起、GPU 与 CPU 两层均无 OOM）。

在 **`Qwen/Qwen3-8B` / L4** 上完成（1）+（2）+（3）即可获得满分。报告中应汇报端到端吞吐量与 TTFT 数据，但**不要求**相对纯 GPU 基线必须取得提升——异步 H2D 与 CPU PCIe 带宽限制了重加载（rehydration）能够节省多少挂钟时间。

#### 加分项（Bonus points）

- 实现 `--hicache-overlap`（专用 CUDA stream、锁页内存、异步拷贝），并用定量证据证明重叠真实生效（例如 NSight 时间线截图或实测的升级耗时隐藏比例）。
- 展示**真实的端到端性能净胜**——在至少一组 `multiturn` 工作负载配置下，开启 HiCache 相对 Milestone 3 默认基线实现 **$> 20\%$ 吞吐提升** *或* **$> 20\%$ TTFT 降低**。

### 2.2 底层分页显存池源码剖析（`miniengine/kv_memory_pool.py`）

HiCache 的 CPU 池与 D2H/H2D 页面迁移必须与 GPU 端 `KVMemoryPool` 的张量布局及空闲链表不变量严格对齐。`miniengine/kv_memory_pool.py` 完整源码如下：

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

源码中对 HiCache 至关重要的三个工程不变量：

1. **Page-Major 存储布局**：每层 `k_caches[l]`、`v_caches[l]` 形状均为 `(num_pages, page_size, num_kv_heads, head_dim)`，因此单个物理页 `p` 在单层 K 或 V 中的内存切片 `k_caches[l][p]` 是完全**连续的**（`64 KiB`，针对 `Qwen3-8B` + `page_size=32`），无需任何 Transpose 即可直接作为 `cudaMemcpyAsync` 的源/目的地址。
2. **张量地址永久稳定**：`kv_caches` 的底层 GPU 显存地址在池构造后永不重分配，与 CUDA Graph 和专用传输流完全兼容。
3. **页号 0 隔离**：`SCRATCH_PAGE = 0` 绝不可进入任何 RadixNode 或 CPU 降级队列。

### 2.3 `CPUKVMemoryPool` 与 `HiRadixTree` 架构设计

#### 1. CPU 锁页内存池（`CPUKVMemoryPool`）的布局与性能陷阱

按照官方规范，CPU 池按 `--cpu-cache-size-gb N` 在引擎启动时预分配锁页主机内存（Pinned Host Memory）：

- **每页字节数**：与 GPU 池完全相同（`Qwen3-8B` + `page_size=32` + `fp16` 下每页 $4.5\text{ MiB}$）。例如 `--cpu-cache-size-gb 32`（单位 GiB，即 $32 \times 1024^3\text{ B}$）可分配 $N_{\text{cpu\_pages}} = \lfloor 32 \times 1024 / 4.5 \rfloor = 7{,}281$ 页，对应约 **$233{,}000$ Tokens**，接近 L4 上 GPU 池容量的 $8.6\times$；配置 `--cpu-cache-size-gb 40` 或略调低 `--mem-fraction-static`（如 `0.80` 使 GPU 池约 `2.8 GB`）即可轻松满足 $\ge 10\times$ 容量比。
- **页优先 vs 层优先布局权衡**：
  - 规范要求每层形状 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`，使用 `torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)` 分配，与 GPU 池一一对应。
  - 注意若逐页逐层调用 `cpu_k[l][cpu_idx].copy_(gpu_k[l][gpu_idx], non_blocking=True)`，搬运 $m$ 个页需要 $2 \cdot L \cdot m = 72m$ 次小 DMA 发射（单次仅 $64\text{ KiB}$），Python 调度与 PCIe 事务开销会显著拉低有效吞吐。工程优化手法包括：（a）将待迁移的多页连续索引合并打包或按层批量索引拷贝；（b）对于需要频繁整批迁移的场景，使用单个连续大 Pinned Buffer 切片为各层视图，或在同步前把所有层的异步拷贝一次性入队到专用传输流，由 GPU Copy Engine（CE）硬件队列自动流水化。

#### 2. 节点驻留层级不变量（Tree Tier Invariant）

在 `HiRadixTree` 中，每个 `RadixNode` 新增 `tier` 属性（`Tier.GPU` 或 `Tier.CPU`，或同时记录 `gpu_pages` / `cpu_pages`）以及维护一个**全局树前缀层级单调不变量**：

> **层级单调性不变量（Tier Monotonicity Invariant）**：若节点 $v$ 驻留在 GPU 层，则其从根到 $v$ 路径上的所有祖先节点也必须驻留在 GPU 层；等价地，GPU 驱逐（降级至 CPU）必须始终从 **GPU 子树的叶子节点**（即所有子节点均已不在 GPU 层的节点）发起，而命中升级必须沿根到匹配节点的路径按**自顶向下**顺序将所有处于 CPU 层的节点恢复至 GPU。

这一不变量带来的工程收益极大：

- 任意一次从根出发的前缀查找，路径必然呈现“前段全在 GPU，后段全在 CPU”的清晰分界，不存在交错空洞。
- GPU 驱逐只需要维护一个“GPU 前沿叶节点集合”（所有 `tier == GPU` 且 `ref_count == 0` 且不存在 `tier == GPU` 子节点的节点），按 `last_access` 选取最旧者降级即可，绝不会把正在被更深 GPU 节点依赖的祖先前缀误降级。
- CPU 驱逐只需在真正的全树叶节点（`len(children) == 0` 且 `tier == CPU` 且 `ref_count == 0`）中按 `last_access` 淘汰并释放 CPU 槽位，完全复用 Milestone 3 的 LRU 堆/遍历结构。

#### 3. 完整状态转换与并发安全协议

1. **Lookup + Promote（命中 CPU 前缀）**：
   - 沿树执行页对齐前缀匹配，收集路径上所有已命中的 GPU 节点 $P_{\text{gpu}}$ 与 CPU 节点 $P_{\text{cpu}}$。
   - 立即对命中的最深节点调用 `inc_lock_ref(last_node)`——将整条路径上锁，防止在接下来的 GPU 页分配触发驱逐时，把自己刚匹配到的祖先 GPU 节点驱逐掉（**极其关键的防自驱逐死锁约束**！）。
   - 计算 $P_{\text{cpu}}$ 所需的总 GPU 页数 $M_{\text{promote}}$。先校验 `gpu_pool.num_free + hi_cache.num_gpu_evictable_pages() >= M_promote`；若不足，则截断 CPU 匹配深度，仅升级能够安全容纳的前缀长度，绝不引发 OOM。
   - 调用 `gpu_pool.allocate(M_promote)`（若空闲页不足，内部自动回调 `hi_cache.evict_gpu(deficit)`，将其他未上锁的 GPU 节点 D2H 降级至 CPU）。
   - 按层启动 H2D 拷贝：将 `cpu_pages` 拷贝至新分配的 `gpu_pages`；同步完成后更新节点指针指向 `gpu_pages`、`tier = GPU`，并将原 `cpu_pages` 归还 `cpu_pool.free()`。
   - 请求携完整 GPU 页表进入 Chunked Prefill / Decode，待 Prefill 或整个请求完成后再调用 `dec_lock_ref(last_node)`。
2. **GPU Eviction → Demote（GPU 降级至 CPU）**：
   - 当 `evict_gpu(n)` 选中一个未上锁的 GPU 前沿叶节点（含 $k$ 页）时，先检查 CPU 池是否有足够空闲槽位：若 `cpu_pool.num_free < k`，先调用 `evict_cpu(k - cpu_pool.num_free)` 释放最旧的 CPU 叶节点。
   - 从 `cpu_pool.allocate(k)` 获取槽位，执行 D2H 拷贝把 GPU 页内容写入 CPU 槽位。
   - **安全释放时机**：若采用异步流拷贝，必须确保 D2H 拷贝在传输流上已完成后，才能把原 GPU 页放回 `gpu_pool._free`（否则后续请求立即分配并覆写该 GPU 页，会导致尚未读完的 D2H 拷贝读到脏数据——即典型的 **Use-After-Free 数据竞争**）。实现上可通过给待释放 GPU 页绑定 `torch.cuda.Event`，仅在 `event.query()` 返回完成或显式 `event.synchronize()` 后才回收进可用空闲链表。
3. **节点分裂（Split）与层级一致性**：
   - 当新请求在插入或匹配过程中恰好在某条多页边的中间页边界发生分裂（`split_node`）时，新拆出的父节点与剩余子节点必须**继承原节点的 `tier` 与 `ref_count`**，并将对应的 `gpu_pages` 或 `cpu_pages` 按页边界无损切分。

### 2.4 异步流重叠（`--hicache-overlap`）与 PCIe 带宽定量分析

#### 为什么必须用 Pinned Memory + 专用 CUDA Stream？

在 CUDA 运行时中，普通 `torch.empty(...)` 分配的是操作系统可分页内存（Pageable Memory）。对其调用 `.copy_(..., non_blocking=True)` 时，CUDA 驱动无法让 GPU DMA 引擎直接访问虚拟内存，只能在 CPU 侧隐式分配临时 Staging Buffer 并先执行一次同步内存拷贝——结果是 **`non_blocking=True` 静默退化为阻塞同步调用**，完全失去计算-通信重叠能力。

只有当 CPU 张量以 `pin_memory=True` 分配（底层调用 `cudaHostAlloc` 锁死物理页帧）且传输操作提交到独立的 `transfer_stream = torch.cuda.Stream()` 时，GPU 的硬件 Copy Engine（DMA 引擎）才能与运行在默认计算流（Default Compute Stream）上的 SM Tensor Core 并行工作。

#### 精细流同步契约（避免全局 `torch.cuda.synchronize()`）

开启 `--hicache-overlap` 时，严禁粗暴调用全局 `torch.cuda.synchronize()`（这会打断整个流水线并清空计算流队列），而应使用轻量级的 `torch.cuda.Event` 建立精确的跨流先后偏序：

- **D2H 降级前（Compute → Transfer）**：在默认计算流记录 `ev_compute = torch.cuda.Event(); ev_compute.record(compute_stream)`，传输流调用 `transfer_stream.wait_event(ev_compute)` 后再启动 D2H，确保写入该页的最后一个 Prefill/Decode kernel 已落盘。
- **H2D 升级后（Transfer → Compute）**：传输流提交完本批升级页的 H2D 拷贝后记录 `ev_h2d = torch.cuda.Event(); ev_h2d.record(transfer_stream)`，计算流在真正启动该请求的 Attention forward 之前调用 `compute_stream.wait_event(ev_h2d)`。这样在调度器准备 Python 元数据、执行其他已就绪请求的 Decode 步时，H2D 拷贝已在后台静默推进。

#### L4 上 H2D 重加载 vs 重算 Prefill 的耗时定量对比

针对 `Qwen/Qwen3-8B`（$P = 32$，每页 $4.5\text{ MiB}$），设命中前缀长度为 $L_{\text{hit}}$ Tokens（共 $m = L_{\text{hit}} / 32$ 页），传输数据量为 $V = m \times 4.5\text{ MiB} = 0.140625 \cdot L_{\text{hit}}\text{ MiB}$：

- **PCIe Gen4 x16 H2D 传输耗时**（取有效带宽 $B_{\text{PCIe}} \approx 22\text{ GB/s}$）：
  $$T_{\text{H2D}}(L_{\text{hit}}) = \frac{V}{B_{\text{PCIe}}} \approx \frac{0.140625 \times 1.0486\text{ MB}}{22{,}000\text{ MB/s}} \cdot L_{\text{hit}} \approx 6.70\ \mu\text{s/token}$$
  例如升级 $L_{\text{hit}} = 2048$ Tokens（64 页，288 MiB）耗时约 **$13.7\text{ ms}$**。
- **GPU 重新执行 Prefill 计算耗时**（L4 实测 Qwen3-8B Prefill 有效算力取约 $75\text{ TFLOPS}$，每 Token 前向计算量约 $2 W_{\text{target}} \approx 16.4\text{ GFLOPs}$）：
  $$T_{\text{prefill}}(L_{\text{hit}}) \approx \frac{16.4 \times 10^9}{75 \times 10^{12}} \cdot L_{\text{hit}} \approx 218.7\ \mu\text{s/token}$$
  重新计算 $2048$ Tokens 的 Prefill 需要约 **$448\text{ ms}$**（未计 $O(L^2)$ 注意力项）。

两者的理论比值达到 $T_{\text{prefill}} / T_{\text{H2D}} \approx 32\times$！这意味着**只要 D2H/H2D 传输未因逐页小拷贝开销退化，从 CPU 升级 KV 的速度远快于重算 Prefill**。定义升级耗时隐藏比例（Promote-Time-Hidden Ratio）来量化 `--hicache-overlap` 的效果：

$$\eta_{\text{hide}} = 1 - \frac{T_{\text{exposed\_wait}}}{T_{\text{H2D\_isolated}}}$$

其中 $T_{\text{H2D\_isolated}}$ 为无计算并发时单独测量的 H2D 拷贝时长，$T_{\text{exposed\_wait}}$ 为开启流水重叠后计算流在 `wait_event` 处实际暴露出的阻塞停顿时间。

### 2.5 `bench_cache.py --workload multiturn` 命中率悬崖参数推导

在 `benchmark/bench_cache.py` 中，`multiturn` 负载为每个会话生成一个约 `90–110` Tokens 的唯一系统提示词（含 `Session {sid}` 防止跨会话命中），并在每轮追加用户提问（约 `10–20` Tokens）与助手回复（最高 `--max-tokens`，默认 `64`）。若每个会话进行 $M$ 轮、每轮平均净增 $\Delta L \approx 85$ Tokens（含对话模板角色标记），则单个会话在第 $t$ 轮（$t = 0, \dots, M-1$）的累积上下文长度为：

$$L_{\text{session}}(t) \approx 100 + 85 \cdot t$$

当并发会话数（由 `--concurrency` 与 `--num-sessions` 控制）为 $S_{\text{active}}$ 时，为了使全部活跃会话的累积 KV 工作集 $W_{\text{KV}}(t) \approx S_{\text{active}} \cdot L_{\text{session}}(t)$ 在中后期突破 L4 的 GPU 容量墙（$C_{\text{GPU}} \approx 27{,}000$ Tokens，当 `--mem-fraction-static 0.85` 时）：

$$S_{\text{active}} \cdot (100 + 85 \cdot t) > 27{,}000$$

**悬崖配置定量示例**：

- 取 `--num-sessions 48 --turns-per-session 10 --concurrency 48 --max-tokens 96`（或适度收紧 `--mem-fraction-static 0.80` 并在服务端设置 `--max-running 32`）：
  - **Turn 0**：48 个会话首次进入，无历史可复用，命中率 $0\%$，累计占用约 $48 \times 100 \approx 4.8\text{K}$ Tokens，轻松装入 GPU。
  - **Turn 1–2**：单会话约 $200\text{--}300$ Tokens，48 会话工作集约 $10\text{K--}15\text{K}$ Tokens $< 27\text{K}$ Tokens，此前所有会话均仍驻留 GPU，**命中率跃升至 $70\%\text{--}85\%$**。
  - **Turn 5–9**：单会话增至 $600\text{--}1000$ Tokens，48 会话并发轮转总工作集高达 $30\text{K--}48\text{K}$ Tokens $> 27\text{K}$ Tokens。由于 `bench_cache.py` 的工作池轮流推进各个会话，在会话 $i$ 等待下一轮的间隙，其余 47 个会话的新页面不断涌入并把会话 $i$ 的旧页从 GPU LRU 队尾彻底驱逐——由此出现典型的 **LRU 颠簸（Thrashing）**，最终轮命中率断崖式跌落至 **$< 20\%$**（甚至接近 $0\%$）。
- **开启 HiCache（`--cpu-cache-size-gb 40`）**：有效总容量扩展至 $> 290\text{K}$ Tokens，远超 $48\text{K}$ 工作集峰值；每次被 GPU 驱逐的会话前缀平稳降级至 CPU 锁页池，并在下一轮到达时通过 H2D 升级无缝命中，各轮命中率从 Turn 1 到 Turn 9 全程稳步攀升并保持在 $80\%\text{--}90\%$ 以上。

---

## 3. 赛道二（Track 2）：投机解码（Speculative Decoding）

### 3.1 官方规范、必选 CLI、验收目标与加分项

标准自回归解码每生成一个 Token 都需要执行**一次目标模型前向传播**（one target-model forward per generated token）——在低并发下，这构成 TPOT 的完整关键路径，同时 GPU 因处于单 Token 矩阵乘（GEMV）状态而严重算力欠载。投机解码（[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)，理论精讲见 [Lecture 07](../lec07-speculative-decoding/)）同时直击这两个痛点：用一个小型**草稿模型**（Draft Model）廉价地串行生成长度为 $K$ 的候选序列（$K$ 次小模型前向），随后目标模型（Target Model）在**单次批量前向传播**（one batched forward）中并行验证全部 $K+1$ 个位置。与目标模型 argmax 一致（或通过拒绝采样检验）的候选 Token 被接收；首个失配位置替换为目标模型自身产出的 Token，其余后续草稿全部丢弃。每次目标模型前向前进的期望 Token 数称为**接受长度**（accept length）。

当接受长度 $> 1$ 时，每生成一个 Token 所需的目标模型前向次数随之下降，TPOT 相应降低——这在**低并发**下最为显著，因为此时目标前向主要受限于 kernel 启动与访存开销（launch-bound / memory-bound）而非算力受限（compute-bound），额外并行验证 $K$ 个位置的计算几乎免费。

#### 需要构建的内容（What to build）

将草稿模型接入解码循环：

1. **加载双模型**（Load both models）：目标模型（Target）为 `Qwen/Qwen3-8B`（里程碑统一模型）；草稿模型（Draft）为 [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)——与目标模型共享完全相同的分词器与词表（vocab parity）。
2. **草拟 $K$ 个 Token**（Draft K tokens）：从活跃请求的当前状态出发，自回归运行草稿模型 $K$ 步，生成候选续写序列。维护草稿模型自身的 KV 缓存，使连续多轮草稿展开保持低开销。
3. **单次目标前向验证**（Verify in one target forward）：将 $K$ 个候选 Token（加上最近一个已确认 Token，共 $K+1$ 个位置）送入目标模型执行一次前向传播；逐位置与目标模型的采样 / argmax 结果比对。接收最长连续匹配前缀，将首个失配处替换为目标模型自身 Token，并丢弃其余草稿。**回滚**（Roll back）草稿模型的 KV 缓存以保持长度对齐。
4. **保持严格正确性**（Stay correct）：在贪婪采样（`temperature == 0`）下，输出流在相同提示词上必须与非投机路径**逐 Token 完全一致**（token-identical）。（当 `temperature > 0` 时，采用标准拒绝采样公式——数学保证在于接受率与输出分布无偏，而非逐位完全一致。）
5. **与引擎其余模块整洁集成**（Integrate cleanly with the rest of the engine）：目标模型的 Paged KV 保持原样；草稿模型可以使用更简单的连续 KV 缓存（因其体积极小），也可以维护独立的小型分页池。如果投机解码与 Chunked Prefill 或 Radix Cache 存在交互细节，请在报告中明确说明——投机路径只需在 **decode** 阶段运行即可。

#### 必选命令行参数（Required CLI）

| 参数标志 | 说明 |
| :--- | :--- |
| `--speculative-draft-model NAME` | 草稿模型的 HuggingFace ID（例如 `Qwen/Qwen3-0.6B`）。留空则禁用投机解码。 |
| `--speculative-num-draft-tokens K` | 每次目标验证前草拟的候选 Token 数（典型值 3–7）。 |

#### 验收目标（Target）

使用 `bench_serving`（默认 WildChat 风格工作负载）与 `bench_accuracy`（MMLU）进行评测。满分需达成以下三项要求：

1. **管线功能完备**（Functional pipeline）：投机解码产生正确输出——`Qwen/Qwen3-8B` 在 MMLU 上的准确率与非投机基线在统计噪声范围内一致（**$\pm 1\text{ pp}$**）。
2. **平均接受长度 $> 2$**（Accept length > 2）：报告 `bench_serving` 在并发度 `conc 1` 下的**平均接受长度**（mean accept length），达标门槛为 **$\ge 2.0$**。并展示平均接受长度随 $K$ 变化的趋势。
3. **更少的目标模型前向次数**（Fewer target forwards）：埋点统计并报告每生成一个 Token 的目标模型前向传播次数。非投机解码恒为 `1.0`；开启投机解码后应接近 `1 / mean_accept_length`（远低于 `1.0`）。

#### 加分项（Bonus）

从以下三项中**任选一项**冲刺加分：

- **（a）树状并行验证**（Tree verification）：不再仅草拟单一线性 $K$ Token 序列，而是草拟一棵候选**分支树**（每步取 top-k 分支，深度 $d$），使用正确构造的树状注意力掩码在单次批量目标前向中验证全部分支，并接收最长的有效根到叶路径。证明在可比目标前向开销下，其**平均接受长度高于线性草稿基线**。
- **（b）EAGLE-3**：用消费目标模型末层隐状态的 [EAGLE-3](https://arxiv.org/abs/2503.01840) 风格草稿头替代独立的草稿小模型。与里程碑目标模型匹配的公开 EAGLE-3 权重已托管于 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)——直接加载使用即可，无需自行训练。对比其与独立草稿小模型基线在平均接受长度与 TPOT 上的表现。
- **（c）端到端真实性能净胜**（Real end-to-end win）：在你自选的 `bench_serving` 配置上，实现并发度 `conc 1` 下 **$\ge 20\%$ 的 TPOT 降低**。给出相对 Milestone 3 基线的实测数据，并解释为何你选择的 $K$ 是该配置下的最佳甜点（sweet-spot）。

### 3.2 投机解码的严格数学推导与甜点分析

#### 1. 无偏拒绝采样定理（Leviathan et al., 2022）

设给定前缀 $x_{<t}$ 时，目标模型与草稿模型在位置 $t$ 的下一个 Token 概率分布分别为 $p(x) = P_{\text{target}}(x \mid x_{<t})$ 与 $q(x) = P_{\text{draft}}(x \mid x_{<t})$。算法从草稿分布采样候选 $\tilde{x} \sim q(\cdot)$，并以如下概率接受：

$$A(\tilde{x}) = \min\!\left(1,\ \frac{p(\tilde{x})}{q(\tilde{x})}\right)$$

- 若独立均匀随机数 $r \sim \text{Uniform}(0, 1)$ 满足 $r \le A(\tilde{x})$，则**接受** $\tilde{x}$；
- 否则**拒绝** $\tilde{x}$，并从归一化残差分布重采样修正 Token：
  $$p'(x) = \operatorname{norm}\!\left(\max\!\left(0,\ p(x) - q(x)\right)\right) = \frac{\max(0,\ p(x) - q(x))}{\sum_{y} \max(0,\ p(y) - q(y))}$$

**精确分布等价证明**：任意词表符号 $x$ 被最终输出的概率分为“直接被接受”与“先拒绝某候选再从 $p'$ 采样出 $x$”两项互斥事件之和。注意到总拒绝概率恰好等于分布 $p$ 与 $q$ 的全变差距离（Total Variation Distance）：

$$\beta = \sum_{y} q(y)\!\left(1 - \min\!\left(1, \frac{p(y)}{q(y)}\right)\right) = \sum_{y} \max(0,\ q(y) - p(y)) = \sum_{y} \max(0,\ p(y) - q(y))$$

因此最终输出 $x$ 的概率为：

$$\begin{aligned}
P(\text{output} = x) &= q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \beta \cdot \frac{\max(0,\ p(x) - q(x))}{\beta} \\
&= \min(p(x), q(x)) + \max(0,\ p(x) - q(x)) = p(x)
\end{aligned}$$

无论 $q$ 与 $p$ 的差异有多大，**最终生成的 Token 序列与直接从目标模型 $p$ 采样在数学分布上严格同分布**。当 `temperature == 0`（贪婪解码）时，$p$ 与 $q$ 退化为各自 argmax 处的狄拉克脉冲分布，上述规则简化为直接比对 $\tilde{x}_i \stackrel{?}{=} \arg\max p_i$，并在首个不等位置取 $\arg\max p_i$——从而在无浮点非确定性扰动时严格保证**逐 Token 完全一致**；若全部 $K$ 个草稿均被接受，还可以免费附赠第 $K+1$ 个位置由目标模型直接采样的奖励 Token（Bonus Token），单轮最多前进 $K+1$ 个 Token！

#### 2. 期望接受长度与端到端加速比条件

假设草稿每步被目标模型接受的独立期望概率为 $\alpha = \mathbb{E}[\min(p, q)] \in (0, 1)$，单次验证包含 $K$ 个草稿位置与 1 个保底/奖励目标位置，则单轮前向推进的 Token 数量 $\tau \in \{1, 2, \dots, K+1\}$ 服从截断几何分布，其**期望接受长度**为：

$$\mathbb{E}[\tau] = \sum_{j=0}^{K} \alpha^j = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

对应**每生成 1 个 Token 的目标模型前向次数**为：

$$N_{\text{target\_fwd / tok}} = \frac{1}{\mathbb{E}[\tau]} = \frac{1 - \alpha}{1 - \alpha^{K+1}}$$

例如当 $\alpha = 0.75$、$K = 5$ 时，$\mathbb{E}[\tau] = (1 - 0.75^6)/0.25 = 3.288$，$N_{\text{target\_fwd / tok}} = 0.304$，远满足 $\ge 2.0$ 的满分门槛。

进一步记草稿模型单步前向与目标模型单步前向的耗时比为 $c = T_{\text{draft}}(1) / T_{\text{target}}(1)$，且记目标模型并行验证 $K+1$ 个位置的额外膨胀系数为 $\gamma(K, B) = T_{\text{target}}(K+1, B) / T_{\text{target}}(1, B)$，则端到端 TPOT 加速比为：

$$S(K, B) = \frac{\mathbb{E}[\tau] \cdot T_{\text{target}}(1, B)}{K \cdot T_{\text{draft}}(1, B) + T_{\text{target}}(K+1, B)} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)\bigl(K \cdot c + \gamma(K, B)\bigr)}$$

由此直接解释了工程中的两大核心现象：

1. **最优草稿长度 $K^*$（Sweet-Spot）**：随 $K$ 增大，分子 $(1 - \alpha^{K+1})$ 呈指数饱和，而分母中的串行草稿代价 $K \cdot c$ 线性增长。在 L4 上 `Qwen3-0.6B` 与 `Qwen3-8B` 参数比约为 $0.6 / 8.2 \approx 0.073$，算上 Python 调度与小算子启动开销，实际 $c \approx 0.12\text{--}0.18$（若为草稿模型开启 CUDA Graph 可压至 $\sim 0.08$）。代入 $\alpha \approx 0.70\text{--}0.78$ 可解得最优 $K^* \in [4, 6]$。
2. **高并发反转效应**：在 $B = 1$ 时处于访存受限区，$\gamma(K, 1) \approx 1.02\text{--}1.08$；但当并发度升至 $B = 32$ 时，验证步的总 Token 数变为 $B(K+1) = 192$，算术强度快速逼近 L4 的 $I^* \approx 403$ 算力拐点，导致 $\gamma(K, B)$ 显著膨胀，吞吐加速比缩水甚至反转。

### 3.3 裸金属模型层源码剖析与验证扩展点（`miniengine/model.py`）

为了将 `Qwen/Qwen3-0.6B`（或 EAGLE-3 头）及 `K+1` 批量验证无缝接入 MiniEngine，必须深入掌握 `miniengine/model.py` 的全部实现细节。以下是 `miniengine/model.py` 完整源码分段精读（覆盖全部 678 行，零省略）。

#### ① 分页后端上下文、模型配置、归一化与 RoPE（L1–L216）

```python
"""
Bare-bone Qwen3 transformer in pure PyTorch.

No HuggingFace model classes — just nn.Module, nn.Linear, and manual
attention with KV cache.  Weight names match the HuggingFace checkpoint
so we can load safetensors directly via load_state_dict().

Architecture (Qwen3-4B as reference):
    Embedding(151936, 2560)
    36 x TransformerBlock:
        RMSNorm → Attention(GQA + QK-Norm + RoPE) → RMSNorm → SwiGLU MLP
    RMSNorm
    LM Head (tied with embedding)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ── Paged-attention backend bundles ─────────────────────────────────────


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


# ── Config ──────────────────────────────────────────────────────────────


@dataclass
class ModelConfig:
    """Model architecture config, loaded from HuggingFace config.json."""

    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128  # explicit, NOT hidden_size // num_heads
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True

    @classmethod
    def from_pretrained(cls, model_path: str) -> ModelConfig:
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        return cls(
            vocab_size=hf.vocab_size,
            hidden_size=hf.hidden_size,
            intermediate_size=hf.intermediate_size,
            num_hidden_layers=hf.num_hidden_layers,
            num_attention_heads=hf.num_attention_heads,
            num_key_value_heads=hf.num_key_value_heads,
            head_dim=getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads),
            rms_norm_eps=hf.rms_norm_eps,
            rope_theta=getattr(hf, "rope_theta", 10000.0),
            max_position_embeddings=getattr(hf, "max_position_embeddings", 4096),
            tie_word_embeddings=getattr(hf, "tie_word_embeddings", False),
        )


# ── Building blocks ─────────────────────────────────────────────────────


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Variance in fp32 — bf16 mean-of-squares loses too much precision.
        input_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Precomputes and caches cos/sin tables, indexed by position_ids at
    forward time.  The cache grows on-demand so we never allocate for the
    full 256K context upfront.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._cached_len: int = 0

    @torch.no_grad()
    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            position_ids: (batch, seq_len) integer positions.

        Returns:
            cos, sin each of shape (batch, 1, seq_len, head_dim) —
            broadcastable over the head dimension.
        """
        max_pos = int(position_ids.max().item()) + 1

        if self._cos is None or max_pos > self._cached_len:
            length = max(max_pos, self._cached_len * 2, 256)
            t = torch.arange(
                length, device=self.inv_freq.device, dtype=self.inv_freq.dtype
            )
            freqs = torch.outer(t, self.inv_freq)  # (length, head_dim/2)
            emb = torch.cat([freqs, freqs], dim=-1)  # (length, head_dim)
            self._cos = emb.cos()
            self._sin = emb.sin()
            self._cached_len = length

        # Index into cache: (batch, seq_len, head_dim) → add head dim
        cos = self._cos[position_ids].unsqueeze(2)  # (batch, seq_len, 1, head_dim)
        sin = self._sin[position_ids].unsqueeze(2)
        return cos, sin

    @torch.no_grad()
    def preallocate(self, max_pos: int, device, dtype) -> None:
        """Pre-grow cos/sin tables to cover positions up to ``max_pos``.

        Called once by paged mode at engine init so the steady-state
        forward path stays allocation-free and synchronisation-free
        (no ``.item()`` on `position_ids`).  That makes the path safe
        for ``torch.compile`` and CUDA-graph capture.
        """
        if (
            self._cos is not None
            and self._cached_len >= max_pos
            and self._cos.device == torch.device(device)
        ):
            return
        length = max(max_pos, self._cached_len * 2, 256)
        t = torch.arange(length, device=device, dtype=dtype)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=dtype))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos = emb.cos()
        self._sin = emb.sin()
        self._cached_len = length

    @torch.no_grad()
    def forward_indexed(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-GPU gather variant of forward(); requires ``preallocate``.

        Shape returned matches the lazy ``forward`` path *minus* the
        head-broadcast dim — the paged attention call inserts that
        explicitly so the trace stays graph-capture friendly.
        """
        return self._cos[position_ids], self._sin[position_ids]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    Apply RoPE to x.

    x:   (batch, num_heads, seq_len, head_dim)
    cos: (batch, seq_len, 1, head_dim)  — broadcast over heads
    sin: same shape as cos
    """
    # Cast cos/sin to x.dtype — fp32 cos/sin would silently promote q/k.
    cos = cos.transpose(1, 2).to(x.dtype)
    sin = sin.transpose(1, 2).to(x.dtype)
    return x * cos + _rotate_half(x) * sin
```

#### ② 注意力双后端、SwiGLU MLP 与 TransformerBlock（L218–L462）

```python
# ── Attention ───────────────────────────────────────────────────────────


class Attention(nn.Module):
    """
    Multi-head attention with Grouped Query Attention (GQA), QK-Norm,
    and Rotary Position Embeddings.

    Q projects to  num_attention_heads  × head_dim
    K projects to  num_key_value_heads  × head_dim
    V projects to  num_key_value_heads  × head_dim
    O projects back to hidden_size
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

        # Qwen3: RMSNorm on Q and K after projection (per-head)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        # ── paged-mode kwargs (all optional, additive) ─────────────────
        kv_pool: tuple[torch.Tensor, torch.Tensor] | None = None,
        # flash_attn paged-varlen path
        slot_mapping: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        block_table: torch.Tensor | None = None,
        # flashinfer paged path (single bundled context, see engine.py)
        fi_ctx: "FlashInferContext | None" = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            hidden:         (batch, seq_len, hidden_size)
            cos, sin:       from RotaryEmbedding, broadcastable
            kv_cache:       optional (cached_k, cached_v), each
                            (batch, num_kv_heads, cache_len, head_dim)
            attention_mask: optional float mask (batch, 1, q_len, kv_len)
                            for batched decode with padded KV; 0 = attend,
                            -inf = ignore.
            kv_pool, slot_mapping, cu_seqlens_q/k, max_seqlen_q/k,
            block_table:    paged mode — when ``kv_pool`` is provided
                            new K/V are written into the pool at
                            ``slot_mapping`` and attention is computed via
                            ``flash_attn_varlen_func`` reading the pool
                            through ``block_table``.  No padding, single
                            fused kernel.

        Returns:
            output:       (batch, seq_len, hidden_size)
            new_kv_cache: (k, v) with updated cache, or ``None`` for paged
        """
        bsz, seq_len, _ = hidden.shape

        # Project Q, K, V and reshape to (batch, heads, seq_len, head_dim)
        q = (
            self.q_proj(hidden)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden)
            .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden)
            .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # QK-Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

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

        # Append to KV cache
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        # GQA: expand KV heads to match Q heads
        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            k = k.reshape(bsz, self.num_heads, -1, self.head_dim)
            v = v[:, :, None, :, :].expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(bsz, self.num_heads, -1, self.head_dim)

        # Batched decode passes an explicit float mask; otherwise fall
        # back to the is_causal kernel path.
        if attention_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        else:
            is_causal = kv_cache is None and seq_len > 1
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        # Merge heads → project back
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), new_kv


# ── MLP ─────────────────────────────────────────────────────────────────


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ── Transformer block ──────────────────────────────────────────────────


class TransformerBlock(nn.Module):
    """Pre-norm transformer layer: LN → Attn → residual → LN → MLP → residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        **paged_kwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        residual = hidden
        hidden = self.input_layernorm(hidden)
        hidden, new_kv = self.self_attn(
            hidden, cos, sin, kv_cache, attention_mask, **paged_kwargs
        )
        hidden = residual + hidden

        residual = hidden
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        hidden = residual + hidden

        return hidden, new_kv
```

#### ③ 完整模型组装与 Safetensors 零 CPU 副本加载（L464–L678）

```python
# ── Full model ──────────────────────────────────────────────────────────


class TransformerModel(nn.Module):
    """The core transformer: embedding → N layers → final norm."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, theta=config.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        # ── paged-mode kwargs (all optional, additive) ─────────────────
        kv_pool_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        # flash_attn paged-varlen metadata
        slot_mapping: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        max_seqlen_k: int | None = None,
        block_table: torch.Tensor | None = None,
        # flashinfer paged metadata (single bundled context)
        fi_ctx: FlashInferContext | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None]]:
        """
        Args:
            input_ids:      (batch, seq_len)
            position_ids:   (batch, seq_len)
            kv_caches:      list of per-layer (key, value) caches, or None
            attention_mask: optional float mask for batched-decode SDPA
            kv_pool_caches: list of per-layer (k_pool, v_pool) — paged mode
            slot_mapping, cu_seqlens_*, block_table, max_seqlen_*:
                            flash_attn paged metadata, forwarded into
                            ``Attention``.
            fi_ctx:         flashinfer paged metadata; mutually exclusive
                            with the flash_attn metadata.

        Returns:
            hidden:         (batch, seq_len, hidden_size)
            new_kv_caches:  list of per-layer (key, value) with appended tokens,
                            or list of ``None`` for paged mode
        """
        hidden = self.embed_tokens(input_ids)
        # Paged mode uses ``forward_indexed`` (no ``.item()`` sync); the
        # other modes use the lazy-grow ``forward``.  ``preallocate``
        # must already have been called by the engine for paged mode.
        if kv_pool_caches is not None:
            cos, sin = self.rotary_emb.forward_indexed(position_ids)
            cos = cos.unsqueeze(2)  # add the head broadcast dim
            sin = sin.unsqueeze(2)
        else:
            cos, sin = self.rotary_emb(position_ids)

        new_kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for i, layer in enumerate(self.layers):
            kv = kv_caches[i] if kv_caches is not None else None
            pool = kv_pool_caches[i] if kv_pool_caches is not None else None
            hidden, new_kv = layer(
                hidden,
                cos,
                sin,
                kv,
                attention_mask,
                kv_pool=pool,
                slot_mapping=slot_mapping,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                block_table=block_table,
                fi_ctx=fi_ctx,
            )
            new_kv_caches.append(new_kv)

        hidden = self.norm(hidden)
        return hidden, new_kv_caches


class CausalLM(nn.Module):
    """
    Complete causal language model: transformer + LM head.

    The LM head may be tied with the embedding (Qwen3-4B) or separate.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = TransformerModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        attention_mask: torch.Tensor | None = None,
        logits_indices: torch.Tensor | None = None,
        **paged_kwargs,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor] | None]]:
        """
        Returns:
            logits:        (batch, seq_len, vocab_size)
            new_kv_caches: per-layer KV caches (``None`` per layer for paged)

        ``logits_indices`` (optional, paged batched prefill): gather hidden
        states at exactly these positions before the lm_head.  Avoids
        materialising a (1, total_tokens, vocab) tensor when only the
        last-position logit per packed sequence is needed.
        """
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


# ── Weight loading ──────────────────────────────────────────────────────


def load_weights(
    model: CausalLM,
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> None:
    """
    Load weights from HuggingFace safetensors into the model.

    Handles both single-file and sharded checkpoints.  Weight names in the
    checkpoint match our module hierarchy exactly (by design), so we can
    use load_state_dict() directly.
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    logger.info("Downloading / locating model files for %s …", model_path)
    local_path = Path(
        snapshot_download(
            model_path,
            allow_patterns=["*.safetensors", "*.json"],
        )
    )

    # Gather all safetensor shard files
    st_files = sorted(local_path.glob("model*.safetensors"))
    if not st_files:
        # Fallback: some repos use a single "model.safetensors"
        st_files = sorted(local_path.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No safetensors files in {local_path}")

    logger.info("Loading %d safetensors shard(s) …", len(st_files))

    # Load shards straight to the target device — avoids a full CPU copy.
    state_dict: dict[str, torch.Tensor] = {}
    for f in st_files:
        for key, tensor in load_file(str(f), device=device).items():
            state_dict[key] = tensor.to(dtype=dtype)

    # Drop checkpoint keys the model doesn't expect.
    model_keys = set(model.state_dict().keys())
    extra = set(state_dict.keys()) - model_keys
    for key in extra:
        del state_dict[key]
    if extra:
        logger.info("Skipped %d unexpected checkpoint keys", len(extra))

    if "lm_head.weight" in model_keys and "lm_head.weight" not in state_dict:
        logger.info("Tying lm_head.weight to embed_tokens.weight")
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    # assign=True: replace meta tensors in-place rather than copy_ into them.
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    del state_dict
    if missing:
        logger.warning("Missing keys after load: %s", missing)
    if unexpected:
        logger.warning("Unexpected keys after load: %s", unexpected)

    # RoPE inv_freq is a non-persistent buffer (not in checkpoint), so it's
    # still on the meta device after assign=True — materialize it now.
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.inv_freq = 1.0 / (
                module.theta
                ** (
                    torch.arange(
                        0, module.head_dim, 2, device=device, dtype=torch.float32
                    )
                    / module.head_dim
                )
            )
    logger.info(
        "Weights loaded — %d parameters on %s (%s)",
        sum(p.numel() for p in model.parameters()),
        device,
        dtype,
    )
```

`model.py` 对 Track 2 提供的四项关键便利与注意事项：

1. **零改造复用加载器加载 `Qwen/Qwen3-0.6B`**：`Qwen3-0.6B` 与 `Qwen3-8B` 同属 Qwen3 架构（含 `q_norm`、`k_norm`、SwiGLU、GQA 与 $151936$ 词表），但 `Qwen3-0.6B` 为 28 层、$d_{\text{model}} = 1024$、$n_q = 16$、$n_{kv} = 8$、$d_h = 128$ 且 `tie_word_embeddings=True`，FP16 权重仅占约 **$1.2\text{ GB}$**。直接以 `with torch.device("meta"): draft_model = CausalLM(draft_cfg)` + `load_weights(...)` 即可原生加载！**加载顺序务必在 `_compute_kv_pool_bytes` 之前**，这样 `total - free` 会自动把 `Qwen3-0.6B` 的 1.2 GB 权重计入 `used`，确保目标模型 KV 池不会超额分配引发 OOM（此时 L4 24 GB 上 KV 池余量约为 $20.4 - 16.4 - 1.2 = 2.8\text{ GB} \approx 590$ 页 $\approx 18.9\text{K}$ Tokens）。
2. **`logits_indices=None` 原生支持全部 $K+1$ 位置输出**：验证前向时只需不传 `logits_indices`（或传入全索引），`CausalLM.forward` 即直接返回 `(1, B*(K+1), vocab_size)`，无需修改模型内部即可一次性获取每个候选位置及奖励位置的目标分布。
3. **EAGLE-3 隐状态钩子**：若选择 Bonus (b) EAGLE-3，只需为 `CausalLM.forward` 增加一个可选标志（如 `return_hidden: bool = False`），或记录中间层（EAGLE-3 融合低/中/高三层 hidden states，例如 `AngelSlim/Qwen3-8B_eagle3` 对应的特征层）隐藏向量并返回，即可与草稿头无缝对接。
4. **草稿模型 KV 路径选择**：草稿模型只需保留 `kv_caches` 连续张量路径（即 `model.py` 第 378–400 行的非分页 SDPA 分支），因为 `Qwen3-0.6B` 单 Token KV 大小仅 $2 \times 28 \times 8 \times 128 \times 2 = 112\text{ KiB}$，2048 长度的完整 KV 仅占 $224\text{ MB}$；回滚时对每层 `(k, v)` 直接做切片 `k[:, :, :accepted_len, :]` 即可零 bug 对齐！

### 3.4 引擎层源码剖析与多 Token 验证改造（`miniengine/engine.py`）

下面完整解剖 `miniengine/engine.py` 全部 1,129 行源码，并逐段标注 Track 1、Track 2、Track 3 的精确接入面。

#### ① 引擎初始化、KV 池尺寸计算与加速组件装配（L1–L352）

```python
"""
Model engine — wraps the bare-bone CausalLM for serving.

The engine is a "black box" that the scheduler calls into.  It handles:
  1. Model loading and GPU placement (via model.py + safetensors)
  2. Tokenization / detokenization (chat-template aware via AutoTokenizer)
  3. Prefill (prompt → first token + KV cache)
  4. Decode  (previous token + KV cache → next token + updated KV cache)
  5. Token sampling (delegated to sampler.py)

Modes:
  - baseline / batched : per-request KV cache.
        decode_step / batched_decode.
  - paged              : pre-allocated KVMemoryPool + flash_attn varlen,
        with optional torch.compile and CUDA-graph decode.

In paged mode, per-request bookkeeping (page_table, cache_seq_len) lives
inside the engine's ``_paged_state`` dict so the public Request type
stays mode-agnostic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from miniengine.core import Request
from miniengine.kv_memory_pool import KVMemoryPool
from miniengine.model import CausalLM, FlashInferContext, ModelConfig, load_weights
from miniengine.sampler import sample_token

logger = logging.getLogger(__name__)


# Supported attention backends for paged mode.  Each has tradeoffs:
#   flash_attn — battle-tested, fastest in our measurements, but the
#                installed kernel typically requires page_size % 256 == 0.
#   flashinfer — supports small page sizes (e.g. 16, 32), useful when
#                short sequences are common and the per-tail waste of
#                large pages outweighs the launch overhead of more pages.
ATTENTION_BACKENDS = ("flash_attn", "flashinfer")


@dataclass
class _PagedState:
    """Per-request paged-mode bookkeeping, stored inside the engine."""

    page_table: list[int] = field(default_factory=list)
    cache_seq_len: int = 0


class Engine:
    """Model wrapper supporting baseline / batched / paged decode.

    Three orthogonal opt-in flags layered on top of paged mode:
      ``mode="paged"``        — paged KV pool + flash_attn varlen.
      ``torch_compile=True``  — compile per-layer MLP + RMSNorms.
      ``cuda_graph=True``     — capture decode graph at fixed batch sizes
                                (paged only).
    """

    def __init__(
        self,
        model_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        mode: str = "paged",
        # ── paged + accelerator flags (additive, all opt-in) ───────────
        torch_compile: bool = False,
        cuda_graph: bool = False,
        page_size: int = 256,
        mem_fraction_static: float | None = None,
        kv_pool_gb: float | None = None,
        activation_reserve_gb: float = 4.0,
        max_position: int = 16384,
        cuda_graph_batch_sizes: list[int] | None = None,
        cuda_graph_max_pages: int = 32,
        attention_backend: str = "flashinfer",
        flashinfer_workspace_mb: int = 128,
    ):
        if cuda_graph and mode != "paged":
            raise ValueError("cuda_graph requires mode='paged'")
        if attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend must be one of {ATTENTION_BACKENDS}, got {attention_backend!r}"
            )
        self.device = device
        self.dtype = dtype
        self.mode = mode
        self.attention_backend = attention_backend

        # ── Tokenizer (still from HF — it's just a tokenizer) ──────────
        logger.info("Loading tokenizer from %s …", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )

        # ── Model (bare-bone PyTorch, loaded from safetensors) ──────────
        logger.info("Loading model config from %s …", model_path)
        config = ModelConfig.from_pretrained(model_path)
        logger.info(
            "Config: layers=%d, hidden=%d, heads=%d, kv_heads=%d, head_dim=%d, "
            "intermediate=%d, vocab=%d, tie_embed=%s",
            config.num_hidden_layers,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.intermediate_size,
            config.vocab_size,
            config.tie_word_embeddings,
        )

        # Build on meta device — load_weights replaces parameters with
        # GPU tensors directly, so we never allocate a CPU fp32 copy.
        with torch.device("meta"):
            self.model = CausalLM(config)
        load_weights(self.model, model_path, dtype=dtype, device=device)
        self.model.eval()

        # ── Stop tokens ─────────────────────────────────────────────────
        self.stop_token_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self.stop_token_ids.add(self.tokenizer.eos_token_id)
        for tok_name in ("eos_token", "pad_token"):
            tid = getattr(self.tokenizer, f"{tok_name}_id", None)
            if tid is not None:
                self.stop_token_ids.add(tid)
        for token_str in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            tid = self.tokenizer.convert_tokens_to_ids(token_str)
            if tid is not None and tid != self.tokenizer.unk_token_id:
                self.stop_token_ids.add(tid)

        # ── Paged-mode setup (only when mode == "paged") ───────────────
        self.pool: KVMemoryPool | None = None
        self.page_size = page_size
        self.max_position = max_position
        self._kv_pool_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._paged_state: dict[str, _PagedState] = {}
        self._fi_workspace: torch.Tensor | None = None
        self._fi_prefill_wrapper = None
        self._fi_decode_wrapper = None
        # Per-bucket decode wrappers + pre-allocated index buffers for the
        # flashinfer + CUDA-graph path.  Empty when graphs are disabled or
        # attention_backend != "flashinfer".
        self._fi_graph_buffers: dict[int, dict] = {}
        self._fi_graph_wrappers: dict[int, Any] = {}
        self._num_qo_heads = config.num_attention_heads
        self._num_kv_heads = config.num_key_value_heads
        self._head_dim = config.head_dim

        if mode == "paged":
            kv_pool_bytes = self._compute_kv_pool_bytes(
                mem_fraction_static=mem_fraction_static,
                kv_pool_gb=kv_pool_gb,
                activation_reserve_gb=activation_reserve_gb,
            )
            self.pool = KVMemoryPool.from_budget(
                num_layers=config.num_hidden_layers,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                page_size=page_size,
                dtype=dtype,
                device=device,
                bytes_budget=kv_pool_bytes,
            )
            self._kv_pool_caches = self.pool.kv_caches
            # Pre-grow RoPE so the paged forward stays alloc-free
            # (graph-capture and torch.compile safe).
            self.model.model.rotary_emb.preallocate(
                max_position, device=device, dtype=dtype
            )

            if attention_backend == "flashinfer":
                import flashinfer

                self._fi_workspace = torch.empty(
                    flashinfer_workspace_mb * 1024 * 1024,
                    dtype=torch.uint8,
                    device=device,
                )
                # Two wrappers: one for packed prefill (q_len > 1 per req),
                # one for q_len == 1 decode.  Both reuse the same workspace.
                self._fi_prefill_wrapper = (
                    flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                        self._fi_workspace, kv_layout="NHD"
                    )
                )
                self._fi_decode_wrapper = (
                    flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                        self._fi_workspace, kv_layout="NHD"
                    )
                )
                logger.info(
                    "flashinfer backend ready (workspace=%d MB, page_size=%d)",
                    flashinfer_workspace_mb,
                    page_size,
                )

        if torch_compile:
            logger.info("torch.compile per-layer MLP + RMSNorms (dynamic=True)")
            for layer in self.model.model.layers:
                layer.mlp = torch.compile(layer.mlp, dynamic=True)
                layer.input_layernorm = torch.compile(
                    layer.input_layernorm, dynamic=True
                )
                layer.post_attention_layernorm = torch.compile(
                    layer.post_attention_layernorm, dynamic=True
                )
                layer.self_attn.q_norm = torch.compile(
                    layer.self_attn.q_norm, dynamic=True
                )
                layer.self_attn.k_norm = torch.compile(
                    layer.self_attn.k_norm, dynamic=True
                )

        self.graph_runner: CudaGraphRunner | None = None
        if cuda_graph:
            if cuda_graph_batch_sizes is None:
                cuda_graph_batch_sizes = [1, 2, 4, 8, 16, 32]
            cuda_graph_batch_sizes = sorted(cuda_graph_batch_sizes)

            # flashinfer's graph mode needs a wrapper per bucket built with
            # use_cuda_graph=True and pre-allocated index buffers, so plan()
            # writes scheduler state at stable addresses every step.
            if attention_backend == "flashinfer":
                import flashinfer

                def _i32(*shape: int) -> torch.Tensor:
                    return torch.zeros(*shape, dtype=torch.int32, device=device)

                for bs in cuda_graph_batch_sizes:
                    bufs = dict(
                        batch_indices=torch.arange(
                            bs, dtype=torch.int32, device=device
                        ),
                        positions=_i32(bs),
                        kv_indptr=_i32(bs + 1),
                        kv_indices=_i32(bs * cuda_graph_max_pages),
                        kv_last_page_len=_i32(bs),
                    )
                    self._fi_graph_buffers[bs] = bufs
                    self._fi_graph_wrappers[bs] = (
                        flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                            self._fi_workspace,
                            kv_layout="NHD",
                            use_cuda_graph=True,
                            paged_kv_indptr_buffer=bufs["kv_indptr"],
                            paged_kv_indices_buffer=bufs["kv_indices"],
                            paged_kv_last_page_len_buffer=bufs["kv_last_page_len"],
                        )
                    )
                logger.info(
                    "flashinfer CUDA-graph wrappers built (buckets=%s, max_pages=%d)",
                    cuda_graph_batch_sizes,
                    cuda_graph_max_pages,
                )

            self.graph_runner = CudaGraphRunner(
                self,
                batch_sizes=cuda_graph_batch_sizes,
                max_pages_per_seq=cuda_graph_max_pages,
                max_seqlen_k=max_position,
            )
            self.graph_runner.capture_all()

        logger.info(
            "Engine ready  —  mode=%s, backend=%s, compile=%s, graph=%s, "
            "vocab=%d, stop_ids=%s, params=%dM",
            mode,
            attention_backend if mode == "paged" else "n/a",
            torch_compile,
            bool(cuda_graph),
            len(self.tokenizer),
            self.stop_token_ids,
            sum(p.numel() for p in self.model.parameters()) // 1_000_000,
        )

    # ── KV-pool sizing ──────────────────────────────────────────────────

    def _compute_kv_pool_bytes(
        self,
        mem_fraction_static: float | None,
        kv_pool_gb: float | None,
        activation_reserve_gb: float,
    ) -> int:
        """Resolve the KV-pool byte budget from the various CLI knobs.

        Precedence:
          1. ``kv_pool_gb`` (explicit override) wins.
          2. ``mem_fraction_static`` (the milestone-spec flag): the pool
             gets (total * fraction) - already-allocated weights.
          3. Fall back to ``free GPU memory - activation_reserve_gb``.
        """
        if kv_pool_gb is not None:
            return int(kv_pool_gb * 1e9)

        if not torch.cuda.is_available():
            raise RuntimeError("paged mode requires a CUDA device")
        free, total = torch.cuda.mem_get_info()
        # weights are already allocated by this point, so total - free is a
        # close proxy for "everything else we've claimed so far".
        used = total - free

        if mem_fraction_static is not None:
            static_budget = int(total * mem_fraction_static)
            kv_pool_bytes = max(0, static_budget - used)
            logger.info(
                "mem-fraction-static=%.2f → static budget=%.1f GB, "
                "weights/etc used=%.1f GB → KV pool=%.1f GB",
                mem_fraction_static,
                static_budget / 1e9,
                used / 1e9,
                kv_pool_bytes / 1e9,
            )
            return kv_pool_bytes

        kv_pool_bytes = max(int(1e9), int(free - activation_reserve_gb * 1e9))
        logger.info(
            "GPU free=%.1f GB, activation reserve=%.1f GB → KV pool=%.1f GB",
            free / 1e9,
            activation_reserve_gb,
            kv_pool_bytes / 1e9,
        )
        return kv_pool_bytes

    # ── Tokenization ────────────────────────────────────────────────────

    def tokenize_messages(self, messages: list[dict[str, str]]) -> list[int]:
        """Apply the model's chat template and tokenize into ids."""
        kwargs: dict[str, Any] = dict(
            tokenize=False,
            add_generation_prompt=True,
        )
        # Qwen3 models support enable_thinking; silently ignore if unsupported
        try:
            text = self.tokenizer.apply_chat_template(
                messages, enable_thinking=False, **kwargs
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, **kwargs)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_token(self, token_id: int) -> str:
        """Decode a single token id back to a string."""
        return self.tokenizer.decode([token_id], skip_special_tokens=True)
```

#### ② 非分页前向路径与分页 Prefill / Decode 双后端元数据构造（L353–L824）

```python
    # ── Forward passes (baseline / batched) ─────────────────────────────

    @torch.inference_mode()
    def prefill(self, request: Request) -> int:
        """
        Run the prefill phase for one request.

        Processes the full prompt in a single forward pass, stores the
        resulting KV cache on the request, and samples the first output
        token.

        Returns:
            The first generated token id.
        """
        input_ids = torch.tensor(
            [request.input_ids], dtype=torch.long, device=self.device
        )
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)

        logits, kv_caches = self.model(input_ids, position_ids, kv_caches=None)
        request.kv_cache = kv_caches

        # Sample from the last position
        return sample_token(
            logits[:, -1, :], request.sampling_params, request.output_ids
        )

    @torch.inference_mode()
    def decode_step(self, request: Request) -> int:
        """
        Run one decode step for a request that has already been prefilled.

        Feeds the last generated token through the model together with the
        cached KV values, updates the cache, and samples the next token.

        Returns:
            The next generated token id.
        """
        input_ids = torch.tensor(
            [[request.output_ids[-1]]], dtype=torch.long, device=self.device
        )
        # Position = current KV cache length (= num tokens already processed)
        cache_len = request.kv_cache[0][0].shape[2]  # layer 0, key tensor, seq dim
        position_ids = torch.tensor([[cache_len]], device=self.device)

        logits, kv_caches = self.model(
            input_ids, position_ids, kv_caches=request.kv_cache
        )
        request.kv_cache = kv_caches

        return sample_token(
            logits[:, -1, :], request.sampling_params, request.output_ids
        )

    def is_stop_token(self, token_id: int) -> bool:
        return token_id in self.stop_token_ids

    # ── Batched decode ──────────────────────────────────────────────────

    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        """
        Decode one token for each request in a single forward pass.

        Pads per-request KV caches to the longest in the batch, builds a
        float attention mask that ignores padding, runs the model once,
        then extracts each request's actual KV (real prefix + new token)
        and samples its next token.
        """
        if not requests:
            return []

        batch_size = len(requests)
        num_layers = len(requests[0].kv_cache)

        # Stack last generated token from each request → (batch, 1)
        input_ids = torch.tensor(
            [[req.output_ids[-1]] for req in requests],
            dtype=torch.long,
            device=self.device,
        )

        # Each request's current KV length and the per-request RoPE position
        cache_lens = [req.kv_cache[0][0].shape[2] for req in requests]
        max_cache_len = max(cache_lens)
        position_ids = torch.tensor(
            [[cl] for cl in cache_lens],
            dtype=torch.long,
            device=self.device,
        )

        # Pad and stack KV caches per layer to (batch, kv_heads, max_cache_len, head_dim)
        padded_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(num_layers):
            k_list, v_list = [], []
            for req in requests:
                k, v = req.kv_cache[layer_idx]
                pad_len = max_cache_len - k.shape[2]
                if pad_len > 0:
                    k = F.pad(k, (0, 0, 0, pad_len))
                    v = F.pad(v, (0, 0, 0, pad_len))
                k_list.append(k)
                v_list.append(v)
            padded_kv_caches.append(
                (torch.cat(k_list, dim=0), torch.cat(v_list, dim=0))
            )

        # Mask shape (batch, 1, 1, max_cache_len + 1): the attention forward
        # appends the new token to the cache, so kv_len = max_cache_len + 1.
        # Mask only the padding window [cl, max_cache_len) per request.
        attention_mask = torch.zeros(
            batch_size,
            1,
            1,
            max_cache_len + 1,
            device=self.device,
            dtype=self.dtype,
        )
        for i, cl in enumerate(cache_lens):
            attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")

        logits, new_kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=padded_kv_caches,
            attention_mask=attention_mask,
        )

        # Extract each request's real KV (actual prefix + new token at -1).
        token_ids: list[int] = []
        for i, req in enumerate(requests):
            cl = cache_lens[i]
            per_req_kv = []
            for layer_idx in range(num_layers):
                k_full = new_kv_caches[layer_idx][0][i : i + 1]
                v_full = new_kv_caches[layer_idx][1][i : i + 1]
                k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
                v_new = torch.cat([v_full[:, :, :cl, :], v_full[:, :, -1:, :]], dim=2)
                per_req_kv.append((k_new, v_new))
            req.kv_cache = per_req_kv
            token_ids.append(
                sample_token(
                    logits[i : i + 1, -1, :], req.sampling_params, req.output_ids
                )
            )
        return token_ids

    # ── Paged-mode bookkeeping ──────────────────────────────────────────

    def _state(self, req: Request) -> _PagedState:
        """Get-or-create per-request paged state, kept in the engine."""
        s = self._paged_state.get(req.request_id)
        if s is None:
            s = _PagedState()
            self._paged_state[req.request_id] = s
        return s

    def free_paged_state(self, req: Request) -> None:
        """Release a request's pages back to the pool."""
        s = self._paged_state.pop(req.request_id, None)
        if s is not None and s.page_table and self.pool is not None:
            self.pool.free(s.page_table)

    # ── Paged prefill (varlen, packed, no padding) ──────────────────────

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

    # ── Backend-specific prefill metadata builders ─────────────────────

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

        # batch_indices[i], positions[i] tell append_paged_kv_cache where
        # the i-th token in the packed flat tensor lives in the pool.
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

        # Per-request KV layout:
        #   kv_indptr  — prefix sum of pages-per-request  (B+1,)
        #   kv_indices — flat list of page indices         (sum_pages,)
        #   kv_last_page_len — fill of the last page       (B,)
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

    # ── Paged decode (varlen, q_len=1 per req) ──────────────────────────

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

        max_pages = max(len(s.page_table) for s in states)
        if self.graph_runner is not None and self.graph_runner.can_handle(
            len(requests), max_pages
        ):
            logits = self.graph_runner.run(requests, states)
        else:
            logits = self._paged_decode_eager(requests, states)

        out: list[int] = []
        for i, (r, s) in enumerate(zip(requests, states)):
            s.cache_seq_len += 1
            out.append(
                sample_token(logits[i : i + 1], r.sampling_params, r.output_ids)
            )
        return out

    def _paged_decode_eager(
        self, requests: list[Request], states: list[_PagedState]
    ) -> torch.Tensor:
        input_ids = _to_long(
            [r.output_ids[-1] for r in requests], self.device
        ).unsqueeze(0)
        position_ids = _to_long(
            [s.cache_seq_len for s in states], self.device
        ).unsqueeze(0)

        if self.attention_backend == "flashinfer":
            backend_kwargs = self._fi_kwargs_decode(states)
        else:
            backend_kwargs = self._fa_kwargs_decode(states, len(requests))

        logits, _ = self.model(
            input_ids,
            position_ids,
            kv_pool_caches=self._kv_pool_caches,
            **backend_kwargs,
        )
        return logits[0]  # strip the packed batch dim → (B, vocab)

    # ── Backend-specific decode metadata builders ──────────────────────

    def _fa_kwargs_decode(
        self, states: list[_PagedState], batch_size: int
    ) -> dict:
        """flash_attn varlen decode metadata (q_len == 1 per request)."""
        ps = self.page_size
        cu_q = _cu_seqlens([1] * batch_size, self.device)
        cu_k = _cu_seqlens([s.cache_seq_len + 1 for s in states], self.device)
        slot_mapping = _to_long(
            [
                s.page_table[s.cache_seq_len // ps] * ps + s.cache_seq_len % ps
                for s in states
            ],
            self.device,
        )
        return dict(
            slot_mapping=slot_mapping,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=1,
            # max_seqlen_k pinned to max_position so torch.compile doesn't
            # recompile as cache_seq_len grows.  See note in prefill.
            max_seqlen_k=self.max_position,
            block_table=_page_table([s.page_table for s in states], self.device),
        )

    def _fi_kwargs_decode(self, states: list[_PagedState]) -> dict:
        """flashinfer decode metadata: plan() the decode wrapper."""
        assert self._fi_decode_wrapper is not None
        ps = self.page_size

        # The "+1" reflects the freshly-appended decode token: that token
        # is being scattered into the pool now, so it counts toward the
        # KV that attention reads.
        new_lens = [s.cache_seq_len + 1 for s in states]
        page_counts = [self.pool.pages_needed(n) for n in new_lens]  # type: ignore[union-attr]
        assert all(
            pc <= len(s.page_table) for pc, s in zip(page_counts, states)
        ), "decode pages must already be allocated by paged_batched_decode"

        kv_indptr = _to_int32_cumsum(page_counts, self.device)
        kv_indices = torch.tensor(
            [
                p
                for s, pc in zip(states, page_counts)
                for p in s.page_table[:pc]
            ],
            dtype=torch.int32,
            device=self.device,
        )
        kv_last_page_len = torch.tensor(
            [((n - 1) % ps) + 1 for n in new_lens],
            dtype=torch.int32,
            device=self.device,
        )

        # The new K/V slot for each request: token index = cache_seq_len.
        batch_indices = torch.arange(
            len(states), dtype=torch.int32, device=self.device
        )
        positions = torch.tensor(
            [s.cache_seq_len for s in states],
            dtype=torch.int32,
            device=self.device,
        )

        self._fi_decode_wrapper.plan(
            indptr=kv_indptr,
            indices=kv_indices,
            last_page_len=kv_last_page_len,
            num_qo_heads=self._num_qo_heads,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            page_size=ps,
            q_data_type=self.dtype,
        )
        return dict(
            fi_ctx=FlashInferContext(
                wrapper=self._fi_decode_wrapper,
                batch_indices=batch_indices,
                positions=positions,
                kv_indptr=kv_indptr,
                kv_indices=kv_indices,
                kv_last_page_len=kv_last_page_len,
            )
        )


# ── helpers (paged) ────────────────────────────────────────────────────


def _to_long(xs: list[int], device: str) -> torch.Tensor:
    return torch.tensor(xs, dtype=torch.long, device=device)


def _cu_seqlens(seq_lens: list[int], device: str) -> torch.Tensor:
    """Cumulative seqlens prefixed with 0 — varlen API format."""
    s = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    return torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), s.cumsum(0).int()]
    )


def _to_int32_cumsum(counts: list[int], device: str) -> torch.Tensor:
    """``[0, c0, c0+c1, …]`` as int32 — flashinfer's indptr/qo_indptr format."""
    s = torch.tensor(counts, dtype=torch.int32, device=device)
    return torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), s.cumsum(0).int()]
    )


def _page_table(tables: list[list[int]], device: str) -> torch.Tensor:
    """Pack ragged per-request page tables into a (B, max_pages) int32 tensor."""
    max_pages = max(len(b) for b in tables)
    bt = torch.zeros(len(tables), max_pages, dtype=torch.int32, device=device)
    for i, b in enumerate(tables):
        bt[i, : len(b)] = torch.tensor(b, dtype=torch.int32, device=device)
    return bt
```

#### ③ 分桶 CUDA Graph 捕获与回放器（`CudaGraphRunner`，L825–L1129）

```python
# ── CUDA-graph runner (paged decode only, extra credit) ────────────────


class CudaGraphRunner:
    """Capture the paged decode forward at fixed batch sizes; replay at runtime.

    Pre-allocated input tensors hold stable identities; replay rewrites
    their contents.  Padded slots write throwaway K/V into the pool's
    reserved scratch page at distinct offsets so concurrent ``index_copy_``
    writes from the kernel don't race.

    Both paged backends are supported:

      flash_attn  — captures ``flash_attn_varlen_func``; per-step metadata
                    is `slot_mapping`, `cu_seqlens_*`, `block_table`.

      flashinfer  — captures ``wrapper.run`` + ``append_paged_kv_cache``;
                    per-step metadata is `kv_indptr`, `kv_indices`,
                    `kv_last_page_len`, `positions`.  Each bucket owns a
                    wrapper built with ``use_cuda_graph=True`` so its
                    ``plan()`` writes scheduler state into the same
                    pre-allocated buffers every step.
    """

    def __init__(
        self,
        engine: "Engine",
        batch_sizes: list[int],
        max_pages_per_seq: int,
        max_seqlen_k: int,
    ):
        assert engine.pool is not None
        self.engine = engine
        self.pool = engine.pool
        self.batch_sizes = sorted(batch_sizes)
        self.max_pages = max_pages_per_seq
        self.max_seqlen_k = max_seqlen_k
        self.scratch = self.pool.SCRATCH_PAGE
        self.device = self.pool.device
        self.page_size = self.pool.page_size
        self.graphs: dict[int, dict] = {}

    def can_handle(self, B: int, max_pages: int) -> bool:
        return B <= self.batch_sizes[-1] and max_pages <= self.max_pages

    def capture_all(self) -> None:
        self._mempool = torch.cuda.graph_pool_handle()
        for bs in self.batch_sizes:
            self._capture(bs)
        logger.info("Captured CUDA graphs for batch sizes %s", self.batch_sizes)

    def _capture(self, bs: int) -> None:
        if self.engine.attention_backend == "flashinfer":
            self._capture_flashinfer(bs)
        else:
            self._capture_flash_attn(bs)

    def _capture_flash_attn(self, bs: int) -> None:
        d = self.device
        # Pre-allocated input tensors — shapes fixed at capture, contents
        # rewritten at replay.  All point at the scratch page so a stray
        # capture-time K/V write goes nowhere harmful.
        ids = torch.zeros(1, bs, dtype=torch.long, device=d)
        pos = torch.zeros(1, bs, dtype=torch.long, device=d)
        slot = torch.full(
            (bs,), self.scratch * self.page_size, dtype=torch.long, device=d
        )
        cu = torch.arange(bs + 1, dtype=torch.int32, device=d)
        pt = torch.full((bs, self.max_pages), self.scratch, dtype=torch.int32, device=d)

        kwargs = dict(
            kv_pool_caches=self.engine._kv_pool_caches,
            slot_mapping=slot,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=1,
            max_seqlen_k=self.max_seqlen_k,
            block_table=pt,
        )
        for _ in range(3):
            with torch.inference_mode():
                _ = self.engine.model(ids, pos, **kwargs)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._mempool):
            with torch.inference_mode():
                logits, _ = self.engine.model(ids, pos, **kwargs)
        self.graphs[bs] = dict(
            graph=graph,
            input_ids=ids,
            position_ids=pos,
            slot_mapping=slot,
            cu=cu,
            page_table=pt,
            logits=logits,
        )

    def _capture_flashinfer(self, bs: int) -> None:
        """flashinfer + CUDA-graph capture.

        plan() runs *outside* the captured region (its setup kernels write
        scheduler state into the workspace at addresses pinned by the
        wrapper's construction-time buffers).  The captured region is the
        model forward, whose ``wrapper.run`` and ``append_paged_kv_cache``
        calls then read from those stable addresses on every replay.
        """
        d = self.device
        e = self.engine
        bufs = e._fi_graph_buffers[bs]
        wrapper = e._fi_graph_wrappers[bs]
        page_size = self.page_size
        max_pages = self.max_pages

        ids = torch.zeros(1, bs, dtype=torch.long, device=d)
        pos = torch.zeros(1, bs, dtype=torch.long, device=d)

        # Worst-case capture-time schedule: every request owns max_pages
        # full scratch pages.  Replay will plan() with possibly-smaller
        # totals; flashinfer's use_cuda_graph mode guarantees the kernel
        # launch shape stays constant at fixed bs.
        bufs["kv_indptr"].copy_(
            torch.arange(
                0, (bs + 1) * max_pages, max_pages, dtype=torch.int32, device=d
            )
        )
        bufs["kv_indices"].fill_(self.scratch)
        bufs["kv_last_page_len"].fill_(page_size)
        # Distinct slots in the scratch page so padded K/V scatters don't
        # race with each other.
        bufs["positions"].copy_(torch.arange(bs, dtype=torch.int32, device=d))

        wrapper.plan(
            indptr=bufs["kv_indptr"],
            indices=bufs["kv_indices"],
            last_page_len=bufs["kv_last_page_len"],
            num_qo_heads=e._num_qo_heads,
            num_kv_heads=e._num_kv_heads,
            head_dim=e._head_dim,
            page_size=page_size,
            q_data_type=e.dtype,
        )

        fi_ctx = FlashInferContext(
            wrapper=wrapper,
            batch_indices=bufs["batch_indices"],
            positions=bufs["positions"],
            kv_indptr=bufs["kv_indptr"],
            kv_indices=bufs["kv_indices"],
            kv_last_page_len=bufs["kv_last_page_len"],
        )
        kwargs = dict(kv_pool_caches=e._kv_pool_caches, fi_ctx=fi_ctx)

        for _ in range(3):
            with torch.inference_mode():
                _ = e.model(ids, pos, **kwargs)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._mempool):
            with torch.inference_mode():
                logits, _ = e.model(ids, pos, **kwargs)
        self.graphs[bs] = dict(
            graph=graph,
            input_ids=ids,
            position_ids=pos,
            bufs=bufs,
            wrapper=wrapper,
            logits=logits,
        )

    def run(
        self, requests: list[Request], states: list[_PagedState]
    ) -> torch.Tensor:
        B = len(requests)
        bs = next(b for b in self.batch_sizes if b >= B)
        if self.engine.attention_backend == "flashinfer":
            return self._run_flashinfer(requests, states, B, bs)
        return self._run_flash_attn(requests, states, B, bs)

    def _run_flash_attn(
        self,
        requests: list[Request],
        states: list[_PagedState],
        B: int,
        bs: int,
    ) -> torch.Tensor:
        g = self.graphs[bs]
        d = self.device

        g["input_ids"][0, :B].copy_(
            _to_long([r.output_ids[-1] for r in requests], d)
        )
        g["position_ids"][0, :B].copy_(
            _to_long([s.cache_seq_len for s in states], d)
        )
        g["slot_mapping"][:B].copy_(
            _to_long(
                [
                    s.page_table[s.cache_seq_len // self.page_size] * self.page_size
                    + s.cache_seq_len % self.page_size
                    for s in states
                ],
                d,
            )
        )
        seq_k = torch.tensor(
            [s.cache_seq_len + 1 for s in states], dtype=torch.int32, device=d
        )
        cu_k = torch.cat(
            [torch.zeros(1, dtype=torch.int32, device=d), seq_k.cumsum(0).int()]
        )
        g["cu"][: B + 1].copy_(cu_k)

        g["page_table"][:B].fill_(self.scratch)
        for i, s in enumerate(states):
            g["page_table"][i, : len(s.page_table)] = torch.tensor(
                s.page_table, dtype=torch.int32, device=d
            )

        if bs > B:
            n_pad = bs - B
            g["input_ids"][0, B:].zero_()
            g["position_ids"][0, B:].zero_()
            g["slot_mapping"][B:].copy_(
                self.scratch * self.page_size
                + torch.arange(n_pad, dtype=torch.long, device=d)
            )
            tail = cu_k[-1].item()
            g["cu"][B + 1 : bs + 1].copy_(
                tail + torch.arange(1, n_pad + 1, dtype=torch.int32, device=d)
            )
            g["page_table"][B:].fill_(self.scratch)

        g["graph"].replay()
        return g["logits"][0, :B]

    def _run_flashinfer(
        self,
        requests: list[Request],
        states: list[_PagedState],
        B: int,
        bs: int,
    ) -> torch.Tensor:
        g = self.graphs[bs]
        d = self.device
        e = self.engine
        bufs = g["bufs"]
        wrapper = g["wrapper"]
        page_size = self.page_size

        # Per-real-request page schedule.
        page_counts = [e.pool.pages_needed(s.cache_seq_len + 1) for s in states]
        last_lens = [((s.cache_seq_len) % page_size) + 1 for s in states]
        # Padded slots: one scratch page each (cumulative +1), last_len=1.
        n_pad = bs - B
        cum = [0]
        for pc in page_counts:
            cum.append(cum[-1] + pc)
        for _ in range(n_pad):
            cum.append(cum[-1] + 1)
        n_total = cum[-1]

        indices: list[int] = []
        for s, pc in zip(states, page_counts):
            indices.extend(s.page_table[:pc])
        indices.extend([self.scratch] * n_pad)

        positions = [s.cache_seq_len for s in states]
        positions.extend(range(n_pad))  # distinct scratch-page slots

        last_full = last_lens + [1] * n_pad

        bufs["kv_indptr"].copy_(torch.tensor(cum, dtype=torch.int32, device=d))
        bufs["kv_indices"][:n_total].copy_(
            torch.tensor(indices, dtype=torch.int32, device=d)
        )
        bufs["kv_last_page_len"].copy_(
            torch.tensor(last_full, dtype=torch.int32, device=d)
        )
        bufs["positions"].copy_(torch.tensor(positions, dtype=torch.int32, device=d))

        wrapper.plan(
            indptr=bufs["kv_indptr"],
            indices=bufs["kv_indices"][:n_total],
            last_page_len=bufs["kv_last_page_len"],
            num_qo_heads=e._num_qo_heads,
            num_kv_heads=e._num_kv_heads,
            head_dim=e._head_dim,
            page_size=page_size,
            q_data_type=e.dtype,
        )

        g["input_ids"][0, :B].copy_(
            _to_long([r.output_ids[-1] for r in requests], d)
        )
        g["position_ids"][0, :B].copy_(
            _to_long([s.cache_seq_len for s in states], d)
        )
        if bs > B:
            g["input_ids"][0, B:].zero_()
            g["position_ids"][0, B:].zero_()

        g["graph"].replay()
        return g["logits"][0, :B]
```

#### 投机解码在 `Engine` 中的精确落地设计（含 Off-by-One 边界核查）

结合上述 `engine.py` 源码，在 Milestone 3 分页引擎中落地投机解码，需要精准打通五个工程细节：

1. **草稿模型 Prefill 同步与 Radix Cache 交互**：
   - 当请求完成目标模型的（分块）Prefill 并生成首个输出 Token $y_0$ 时，目标模型的 `cache_seq_len = L_prompt`（提示词已写入分页 KV 池，尚未写入 $y_0$）。
   - 草稿模型此时只需对 `request.input_ids` 执行一次快速前向构建其自身连续 KV 缓存（注意：即使目标模型通过 RadixCache 跳过了前 $L_{\text{hit}}$ 个提示词 Token，草稿模型若没有独立前缀缓存，必须对完整 `request.input_ids` 做一次轻量 Prefill——`Qwen3-0.6B` 对 2048 Token 做一次 Prefill 在 L4 上仅需约 $8\text{ ms}$，且这只发生一次）。
2. **草稿阶段（Draft K Tokens）**：
   - 设当前请求最后一个已确认输出 Token 为 $t_0 = \texttt{req.output\_ids[-1]}$，目标与草稿 KV 中已存入的序列长度均为 $L = \texttt{s.cache\_seq\_len}$（覆盖原始提示词 + 之前全部已确认输出，不含 $t_0$）。
   - 草稿模型先喂入 $t_0$（位置 $L$），产生分布 $q_1$ 并采样第 1 个草稿 Token $d_1$，草稿 KV 长度变为 $L + 1$；再依次喂入 $d_1, \dots, d_{K-1}$（位置 $L+1, \dots, L+K-1$），分别采样 $d_2, \dots, d_K$，草稿 KV 长度变为 $L + K$（同时保存每步的概率分布 $q_1, \dots, q_K$ 供温度 $> 0$ 拒绝采样使用）。
3. **目标批量验证（Verify $K+1$ Positions in One Forward）**：
   - 为每条请求构造长度为 $q_{\text{len}} = K + 1$ 的验证输入序列 $[t_0, d_1, d_2, \dots, d_K]$，对应位置索引为 $[L, L+1, \dots, L+K]$。
   - **关键后端选择**：`BatchDecodeWithPagedKVCacheWrapper` 仅支持 `q_len == 1`，因此验证前向必须复用 **`self._fi_prefill_wrapper`**（`BatchPrefillWithPagedKVCacheWrapper`，设置 `causal=True` 并开启右下角因果对齐，即 `qo_indptr` 每请求步长 $K+1$、`kv_len = L + K + 1`、`positions = [L, L+1, ..., L+K]`），或者在 `flash_attn` 后端传入 `cu_seqlens_q`（步长 $K+1$）与 `cu_seqlens_k`（步长 $L+K+1$）！这与 Milestone 3 Chunked Prefill 中的非对称 `q_len < kv_len` 元数据构造**完全同构**。
   - 在验证前向之前，确保目标页表已扩容至能容纳 `L + K + 1` 个 Token：`need = self.pool.pages_needed(s.cache_seq_len + K + 1)`。
   - 调用 `self.model(input_ids, position_ids, kv_pool_caches=self._kv_pool_caches, logits_indices=None, **verify_kwargs)`，一次性得到 $(K+1)$ 组目标 Logits $[z_0, z_1, \dots, z_K]$：
     - $z_0$ 预测位置 $L+1$（检验 $d_1$）；
     - $z_j$ 预测位置 $L+j+1$（检验 $d_{j+1}$，$0 \le j < K$）；
     - $z_K$ 预测位置 $L+K+1$（当 $d_1 \dots d_K$ 全部通过检验时的第 $K+1$ 个奖励 Token）。
4. **验证裁决与双端 KV 精确回滚（Off-by-One 防错清单）**：
   - 设共有 $m \in \{0, 1, \dots, K\}$ 个草稿 Token 连续通过检验（即 $d_1, \dots, d_m$ 被接受）：
     - 若 $m < K$：第 $m+1$ 个草稿 $d_{m+1}$ 被拒绝，从位置 $z_m$ 采样/取 argmax 得到修正 Token $y^*$；本轮共净增 $m + 1$ 个输出 Token：$[d_1, \dots, d_m, y^*]$。
     - 若 $m = K$：全部 $K$ 个草稿被接受，并从 $z_K$ 采样/取 argmax 得到奖励 Token $y^*$；本轮共净增 $K + 1$ 个输出 Token：$[d_1, \dots, d_K, y^*]$。
   - **目标模型 KV 回滚**：前向传播期间向目标分页池写入了位置 $[L, L+K]$ 的 KV，但真正已被确认并将在下一轮作为历史前缀的 Token 是 $[t_0, d_1, \dots, d_m]$（共 $m + 1$ 个，最新产出的 $y^*$ 尚未作为输入前向过！）。因此目标模型的有效长度必须更新为：
     $$\texttt{s.cache\_seq\_len} \leftarrow L + m + 1$$
     那些落在 `[L + m + 1, L + K]` 的被拒绝草稿 KV 槽位无需显式清零（下一轮写入会直接覆写），但若 `pages_needed(L + m + 1) < len(s.page_table)`，**必须将尾部多余的物理页立即释放回 `self.pool`**，防止物理页泄漏！
   - **草稿模型 KV 回滚（最易踩坑处）**：
     - 草稿阶段已将 $[t_0, d_1, \dots, d_{K-1}]$ 写入草稿 KV（长度 $L + K$）。
     - 若 $m < K$：草稿 KV 中前 $L + m + 1$ 个位置恰好对应 $[ \dots, t_0, d_1, \dots, d_m]$，直接截断为 `draft_kv[:, :, :L + m + 1, :]` 即可与目标模型严格对齐！下一轮草稿直接从 $y^*$（位置 $L + m + 1$）起步。
     - 若 $m = K$：草稿 KV 当前长度为 $L + K$（尚未包含 $d_K$），而目标 KV 长度为 $L + K + 1$（已包含 $d_K$）。因此全接收时**草稿模型比目标模型少 1 个 Token（即 $d_K$）**！下一轮启动前，草稿模型须先将 $[d_K, y^*]$ 一同喂入（或补跑一步 $d_K$），才能与目标模型的 $L + K + 1$ 严格对齐。遗漏这一边界会导致全部接受后的下一轮出现 RoPE 位置错位与输出乱码。
5. **与 Radix Cache 及 CUDA Graph 的交互说明**：
   - **Radix Cache**：请求完成时，向 RadixCache 插入的仍然是目标模型页表的前 `len(full_tokens) // page_size` 个完整页面，与是否采用投机解码完全正交——只需保证请求结束前已按最终 `cache_seq_len` 回收了被拒绝草稿遗留的尾部空页。
   - **CUDA Graph**：Milestone 2 的 `CudaGraphRunner` 捕获的是 `q_len == 1` 的单步解码图。对于 Track 2 Bonus (c)（`conc=1` 下 TPOT 降幅 $\ge 20\%$），可以为草稿模型的单步前向（固定 `B=1, q_len=1`）和/或目标模型的固定形状验证前向（固定 `B=1, q_len=K+1`）捕获轻量级 CUDA Graph，彻底消除 Python 与小算子启动开销（草稿模型跑 $K=5$ 步在 Eager 下往往有 $3\text{--}5\text{ ms}$ 纯 CPU 发射开销，捕获图后可压缩至 $< 1.5\text{ ms}$）。

### 3.5 加分项深度设计：树状并行验证与 EAGLE-3 接入

#### Bonus (a)：树状并行验证（Tree Verification，对应 [SpecInfer / Lecture 07](../lec07-speculative-decoding/)）

线性草稿链每步只赌 1 条路径，第 1 步失配则后续 $K-1$ 个草稿全部作废。树状验证在草稿阶段按宽度 $b$（例如每步取 top-$k$ 概率最高的候选分支）与深度 $d$ 展开一棵总节点数为 $N_{\text{tree}}$ 的候选树（如 $d = 4, N_{\text{tree}} \in [8, 16]$），所有树节点在单次目标模型前向中并行验证：

1. **拓扑位置编码（Tree RoPE Positions）**：树中处于深度 $l$ 的每个候选节点共享相同的 RoPE 位置编号 $L + l$，而非扁平数组中的下标。
2. **自定义树状因果掩码（Tree Attention Mask）**：节点 $u$ 只能关注全部历史前缀 $[0, L)$ 以及树中**从根到 $u$ 的祖先路径**，绝不能看到兄弟分支。由于常规 `causal=True` 下三角掩码无法表达树结构，目标验证前向在 FlashInfer 中需通过 `BatchPrefillWithPagedKVCacheWrapper.plan(..., custom_mask=packed_tree_mask)`（或先用常规 paged attention 算前缀上下文、再用显式自定义掩码 SDPA 算树内部自注意力并通过 Online Softmax Log-Sum-Exp 合并——类似 FlashDecoding 归约思路）完成精确掩码计算。
3. **最长有效路径提取与 KV 压缩回写**：沿树根做 DFS/BFS 逐节点验证目标输出，选出最长的已接受根-叶路径（节点索引列表 $[v_0, v_1, \dots, v_m]$），仅把这条胜出路径的 KV 紧凑搬移到目标页表的连续逻辑位置 $[L, L + m]$，丢弃全部未中选分支。

#### Bonus (b)：EAGLE-3 隐状态耦合草稿头（`AngelSlim/Qwen3-8B_eagle3`）

与独立草稿小模型不同，[EAGLE-3](https://arxiv.org/abs/2503.01840)（Extrapolation Algorithm for Greater Language-model Efficiency v3）仅包含极轻量的单层特征融合与解码头，但直接以目标模型内部丰富的语义隐状态（多层特征拼接投影）结合上一 Token 嵌入作为输入，在特征空间自回归预测下一步隐状态并映射到词表分布：

- **显著降低草稿开销 $c$**：单层草稿头的参数量与延迟远小于 28 层的 `Qwen3-0.6B`，使单步草稿耗时比 $c$ 从 $\sim 0.15$ 骤降至 $\sim 0.03\text{--}0.05$。
- **更高接受率 $\alpha$**：由于直接消化了 `Qwen3-8B` 内部高维特征表征，草稿分布与目标分布的 KL 散度显著小于独立训练的小模型，往往能在相同甚至更大的 $K$ 下取得更高的平均接受长度（$\mathbb{E}[\tau]$ 可达 $3.5\text{--}5.0+$）与显著更低的 TPOT。
- **工程接入点**：下载 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) 检查其 `config.json` 与 safetensors 权重键名（含特征融合线性层 `fc`、单层 Decoder Layer 与可选的 draft-to-target 词表映射表 `d2t` / `t2d`），在 `CausalLM.forward` 中按配置捕获目标模型的指定层隐状态传入 EAGLE-3 头，并与相同的目标批量验证及回滚框架复用。

---

## 4. 赛道三（Track 3）：自主研究提案（Your Own Proposal）

### 4.1 官方规范与三大强制交付门槛

第三条赛道是开放式的。正如课堂讨论所见，针对特定场景设计新的**调度算法**（scheduling algorithm）是一个非常自然的切入点（例如：SLO 感知优先级调度、Prefill/Decode 分离、多租户公平性、长输出优先调度、前缀缓存感知准入控制等）。算子内核（Kernel）优化或新型批处理策略同样完全可行——核心是挑选一个能够切实解决当前引擎中**可测量瓶颈**的问题。课程同样欢迎不属于上述分类的提案，例如：量化（quantization）、结构化输出 / 受限解码（structured-output / constrained decoding）、不同注意力变体、带缓存状态的请求级重试（request-level retries with cached state）、Multi-LoRA 服务等——只要你能用定量数据充分证明其价值即可。如有拿不准的方向，建议提前向课程团队沟通提案（pitch it）。

选择 Track 3 **必须**完整交付以下全部三项：

1. **证明场景重要性的强定量论证**（A strong quantitative argument that the scenario matters）：绝不优化“稻草人（strawman）”问题。必须凭借真实工作负载、生产 trace、学术论文或线上数据证明你瞄准的场景足够普遍、昂贵或重要，值得做出系统级改造。“有时用户会发送长提示词”远远不够；达到标准的论证应如：“在来自 X 的 trace 中，30% 的请求提示词长度 $> 8\text{k}$ tokens，且它们贡献了 70% 的 TTFT p99。”
2. **明确的性能收益**（A clear performance benefit）：相对 **Milestone 3 默认基线**，在你所针对的场景下实现 **$\ge 20\%$** 的吞吐量提升 **或** 延迟改善（p50 或 p99 任选其一，但必须明确声明具体指标）。
3. **非目标场景的回归分析**（A regression analysis on other scenarios）：将修改后的引擎运行在**可能被你的优化拖累的非目标场景**以及 **`bench_serving` 默认负载** 上，证明性能回归**轻微且可接受**。例如：“我的新调度策略将工作负载 X 加速了 30%，而对工作负载 Y 仅造成 4% 的降速，处于单次运行的正常波动噪声内。”

Track 3 的必选 CLI 标志由你的设计决定——请选用与引擎现有命名风格一致的标志名称（如 `--<thing>`、`--disable-<thing>`、`--<thing>-size N` 等），并在报告中逐一详述。

### 4.2 高价值选题地图与课程论文脉络衔接

下表汇总适合在单卡 L4 + MiniEngine 底座上落地、且与 CS349D 课程前沿论文直接呼应的六类高价值提案方向：

| 提案方向 | 核心系统瓶颈与改进机制 | 关联课程讲次与论文 | MiniEngine 主要修改面 | 典型非目标回归检验场景 |
| :--- | :--- | :--- | :--- | :--- |
| **SLO 感知 / 抢占优先级调度** | FCFS 在长短请求混跑时导致短请求与紧 SLO 请求严重队头阻塞；引入 SJF/SRPT、SLO Attainment 优先级或 Chunked Prefill 预算动态倾斜 | [L05 Batching](../lec05-batching/)、[L06 SarathiServe](../lec06-disaggregation/)、[L15 Autellix](../lec15-agentic-workflows/) | `scheduler.py`、`core.py` | 均匀长度请求负载（检查吞吐与长尾饥饿/Fairness） |
| **前缀缓存感知批调度与准入** | 并发下多个共享前缀请求若乱序准入，会在未插入缓存前同时重算相同前缀（Thundering Herd）；按前缀哈希分组/序列化首个冷请求并优先调度高命中请求 | [L03 SGLang](../lec03-serving-engines/)、[L08 Ying Sheng](../lec08-sglang-guest/)、[L14 Preble](../lec14-routing-balancing/) | `scheduler.py`、`radix_cache.py` | 无前缀共享的 `bench_serving` 默认 WildChat 负载 |
| **权重量化 / KV Cache 量化** | L4 24 GB 显存带宽仅 300 GB/s 且 KV 池仅 ~4 GB；引入 W4A16/W8A16 权重或 FP8/INT8 KV Cache 量化（如 Triton/Marlin/FlashInfer FP8 内核），同步扩张有效带宽与 KV 容量 | [L09 CacheGen](../lec09-context-management/)、[L10 FlashInfer](../lec10-efficient-attention/) | `model.py`、`kv_memory_pool.py`、`engine.py` | `bench_accuracy` MMLU / GSM8K 精度退化与短序列反量化开销 |
| **受限解码 / 结构化输出（FSM / Grammar）** | JSON Schema / 正则约束生成若每步在 CPU 上暴力扫描全词表（151,936）会严重拖慢 Decode；引入预编译 FSM 位掩码缓存与跳转压缩（Jump-Forward Decoding） | [L03 SGLang FSM](../lec03-serving-engines/)、[L15 Parrot](../lec15-agentic-workflows/) | `sampler.py`、`engine.py`、`server.py` | 无约束自由生成负载（确认零额外开销） |
| **多租户公平性与隔离调度** | 突发大流量租户占满 `max_running` 与 KV 池导致交互式租户尾延迟飙升；引入 Virtual Token Counter（VTC）或 Deficit Round Robin 公平调度与租户 KV 配额 | [L18 LithOS / Prism](../lec18-multitenancy/) | `scheduler.py`、`core.py`、`kv_memory_pool.py` | 单租户饱和吞吐负载（确认最大吞吐无显著折损） |
| **Multi-LoRA 并发推理（S-LoRA / Punica）** | 同一基础模型上同时服务多个 LoRA 适配器；在 `Attention` / `MLP` 中接入分段矩阵乘（SGMV/BGMV）支持不同 Adapter 的请求混批 Decode | [L18 Multi-tenancy](../lec18-multitenancy/) | `model.py`、`engine.py`、`core.py` | 单基础模型（无 LoRA）`bench_serving` 默认负载 |

### 4.3 严谨实验设计与回归分析清单

- **区分闭环与开环评测**：调度类优化（如优先级、防队头阻塞、SLO 达标率）在 `bench_serving.py` 的**开环泊松到达模式**（`--request-rate` / `--request-rates`）下更能真实暴露排队延迟与尾延迟差异，而在闭环固定并发模式下排队效应往往被客户端节流掩盖。
- **固定随机种子与相同样本集**：目标场景与非目标回归场景的基线（Milestone 3 default）与实验组必须使用相同的 Prompt 序列、相同的 `--randomness`、相同的硬件温度与预热（Warmup）轮次，并报告至少 3 次重复或明确标出噪声区间。
- **完整三元组指标表**：在同一张总表中并列展示（1）目标场景核心指标（需 $\ge 20\%$ 改善），（2）受潜在副作用影响的对抗场景（例如 SJF 下的长请求 p99 延迟），以及（3）`bench_serving` 默认 WildChat 负载（1024 in / 512 out，conc 1 / 4 / 16）与 `bench_accuracy` MMLU 精度。

---

## 5. 官方运行命令、基准测试工具与交付要求（Running & Deliverables）

### 5.1 官方运行命令参考（`milestones/milestone4.md` 与 `README.md`）

#### Milestone 4 各赛道标准启动命令

```bash
# Track 1 — HiCache (multiturn cliff demo)
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32

# Track 2 — Speculative decoding
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

#### 基础环境安装与快速冒烟验证（`README.md` Quick Start）

```bash
# Install
pip install -e .

# Launch (downloads model on first run)
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# Test with curl
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

### 5.2 官方三大基准脚本完全手册

所有基准脚本均向一个**正在运行中的 MiniEngine 服务器**发送 HTTP 请求（注意：`bench_serving.py` 与 `bench_accuracy.py` 默认端口通常为 `8000`，而 `bench_cache.py` 代码中默认 `--base-url http://localhost:8001`，请务必按实际服务端口显式传入 `--base-url`）。

#### 1. 服务吞吐与延迟基准（`benchmark/bench_serving.py`）

用于测量不同并发度（或开环泊松到达率）下的吞吐量与延迟。提示词采样自 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)，并截断或填充至目标输入长度。

```bash
# Default: 1024 in / 512 out, randomness 0.5, sweep concurrency 1→32
python -m benchmark.bench_serving

# Custom lengths and randomness
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5

# Specific concurrency levels
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50
```

核心命令行标志：

| 参数标志 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--input-len` | `1024` | 目标输入提示词长度（Tokens） |
| `--output-len` | `512` | 目标生成输出长度（Tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` = 所有请求严格等于目标长度；`0.0` = 在 `[1, target]` 内均匀采样；`0.5` = 在 `[target/2, target]` 内均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环并发度扫描列表 |
| `--num-requests` | 自动：`max(conc*2, 8)` / 档位 | 每个并发档位发送的总请求数 |

每个并发档位汇报指标：**TTFT p50/p99**、**完成延迟（Completion Latency）p50/p99**、**TPOT p50/p99** 以及 **生成吞吐量（Generation Throughput，tok/s）**。

#### 2. 模型精度回归基准（`benchmark/bench_accuracy.py`）

在 MMLU（多选题）或 GSM8K（数学应用题）上校验系统优化未引入数值错误或生成逻辑退化：

```bash
# MMLU — 200 questions, fast (short outputs)
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200

# GSM8K — 100 math word problems
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# Filter MMLU by subject
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```

#### 3. 前缀缓存与多轮悬崖基准（`benchmark/bench_cache.py`）

Track 1 核心评测工具，通过解析每条流式响应末尾块中的 `usage.cache_hit_tokens` 计算整体及逐轮缓存命中率与 TTFT p50/p99：

```bash
# Track 1 multi-turn cliff test (adjust sessions/turns/concurrency to cross GPU capacity wall)
python -m benchmark.bench_cache --base-url http://localhost:8000 \
    --workload multiturn --num-sessions 48 --turns-per-session 10 \
    --concurrency 48 --max-tokens 96
```

### 5.3 实验报告交付要求与验收速查表（Deliverables）

#### 实验报告（Report）

向 **Gradescope 提交一份 PDF 报告**。所有基准测试均必须在 **NVIDIA L4 GPU** 上统一使用 **`Qwen/Qwen3-8B`** 作为目标/服务模型运行（Track 2 草稿模型使用 `Qwen/Qwen3-0.6B`），以确保各提交之间的结果具备横向可比性。报告中必须附上终端输出截图，并将各项关键指标制表对比。

无论选择哪条赛道，报告都必须完整涵盖以下四个部分：

- **设计**（Design）：你构建了什么？位于引擎的哪个模块？依赖哪些核心不变量（例如：HiCache 的锁页内存与流同步约束；投机解码中草稿与目标模型的词表一致性；Track 3 所修改的调度器/算子边界）？
- **正确性**（Correctness）：如何证明你的改动没有破坏引擎原有功能？MMLU 在噪声范围内一致是最基础的证据；在适用场景下（例如贪婪模式投机解码），逐 Token 完全一致（token-identity）的冒烟测试是更强的证据。
- **定量评估**（Quantitative evaluation）：完整给出所选赛道的达标数据——逐轮命中率对照表（Track 1）、平均接受长度与目标前向次数（Track 2），或“场景重要性 / 目标收益 / 非目标回归”三元组（Track 3）。
- **什么没有奏效，以及为什么**（What didn't work, and why）：这是本课程此阶段报告中最具价值的部分。如果你尝试了树状验证，但发现接受长度的增益不足以抵消验证开销——请直白写出来；如果你的调度策略优化了一类工作负载却拖垮了另一类工作负载——请直接用数据展示。

#### 各赛道验收速查表（Per-track quick-reference）

| 赛道 | 满分基准线（Full-credit bar） | 加分项（Bonus） |
| :--- | :--- | :--- |
| **1. HiCache** | 在 `multiturn` 上复现纯 GPU 命中率悬崖；展示 HiCache 恢复逐轮命中率至高位。 | 异步流重叠（`--hicache-overlap`）；真实的吞吐量或 TTFT 端到端净胜（$> 20\%$）。 |
| **2. Speculative decoding** | 管线功能完备，平均接受长度 $> 2$，每 Token 目标前向次数显著下降（MMLU $\pm 1\text{ pp}$）。 | 三选一：树状并行验证（更高接受长度）、EAGLE-3 草稿头，或 `conc 1` 下 TPOT 降低 $\ge 20\%$。 |
| **3. Your proposal** | 场景定量论证 + 目标场景提升 $\ge 20\%$ + 非目标场景回归分析。 | —（基线门槛本身已更高；分析深度与工程严谨度决定额外评价。） |

### 5.4 Lecture 19：期末项目展示（Project Presentations）工程答辩框架

根据 Spring 2026 课程日程，**Lecture 19（Wed Jun 3）** 为结课日 **Project Presentations**，各组/同学围绕 Milestone 4 工程成果进行现场技术汇报。高质量的系统汇报建议紧扣以下四步工程叙事结构：

1. **硬件瓶颈与系统不变量**：开篇直接给出在 L4 24 GB + `Qwen/Qwen3-8B` 上测得的瓶颈定量刻画（如 4.0 GB / ~27K Token HBM 容量墙、单并发 $54.6\text{ ms}$ 访存墙，或开环到达下的排队尾延迟曲线），随后明确你建立的系统不变量（例如 `HiRadixTree` 层级单调性与异步释放事件锁、双端 KV 回滚长度对齐公式）。
2. **非侵入式架构集成**：展示增量代码如何叠加在 Milestone 3 默认引擎（`Chunked Prefill + RadixCache`）之上，重点剖析一个最容易触发隐蔽 Bug 的状态边界（如非锁页内存静默退化、全接受 $m = K$ 时的草稿 KV 补齐、或异步 D2H 期间的物理页 Use-After-Free 防护）。
3. **硬核定量对比与灵敏度扫描**：并排呈现基线与优化系统的完整表格与扫描曲线（如 HiCache 的 Turn 0–9 命中率与 TTFT 对比表、Spec-Dec 的 $K \in \{1, 3, 5, 7\}$ 接受长度与 TPOT 曲线、或 Track 3 的目标/回归对比矩阵），同时公布 p50、p99 与 MMLU 正确性校验。
4. **负优化消融与真实系统洞察**：用 1–2 页专门剖析“什么没有奏效及底层原因”（如未合并逐层小 DMA 拷贝导致 PCIe 有效带宽跌破 $5\text{ GB/s}$、并发升至 16/32 时投机解码算术强度饱和导致吞吐反超基线、或树状验证额外掩码开销超过接受长度收益），体现对 Roofline 与底层硬件执行行为的第一性原理掌控。
