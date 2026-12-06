本节对应 Stanford CS349D **Milestone 2**（截止于 Lecture 11，May 4）官方工程规范与 `CS349D-miniengine` 参考实现全量源码解析。核心任务是在 [Milestone 1](../milestone1-batching/) 连续批处理引擎的基础上，将动态扩张的 KV Cache 替换为**预分配分页 KV 显存池**（Pre-allocated Paged KV Memory Pool），并在其上集成 **PagedAttention**（支持 FlashInfer 与 FlashAttention 双后端）、无填充打包批量预填充（Packed Batched Prefill）、针对稳定子模块的 `torch.compile` 算子融合，以及加分项手动分桶 **CUDA Graphs** 捕获与回放，最终在 NVIDIA L4 24 GB GPU 与 `Qwen/Qwen3-8B` 上完成精度回归与端到端性能验证。该分页显存底座亦直接支撑后续 [Milestone 3](../milestone3-chunked-radix/) 的 Chunked Prefill 与 Radix 前缀缓存。

---

## 1. 实验目标与系统架构演进（Objective & Architecture）

### 1.1 官方任务目标（`milestones/milestone2.md`）

正如在 Milestone 1 中观察到的那样，早期批处理实现的一个主要性能瓶颈在于 **KV Cache 的动态分配与操作**——每一步 Decode 都会通过 `torch.cat` 不断扩张张量，这会造成显存碎片化（Fragmentation）、破坏张量指针稳定性（Pointer Stability），并直接限制系统所能稳定维持的批大小（Batch Size）。

在本里程碑中，你需要用**预分配分页 KV 显存池**取代动态缓存，并在其上构建引擎的其余部分。静态显存池为推理引擎提供三项核心保障：

- 可预测的、提前锁定的显存预算（Predictable, up-front memory budgeting）；
- 整个运行生命周期内恒定不变的张量身份与显存地址（Stable tensor identities across the whole run）；
- 支撑 **PagedAttention**（通过逐请求页表读写 KV，理论基础见 [Lecture 03](../lec03-serving-engines/)）以及 **CUDA Graph 捕获**（从根本上依赖稳定的设备指针）的底层基础设施。

在完成分页化之后，进一步叠加 `torch.compile` 来降低小算子发射开销（Launch Overhead），并通过加分项手动 CUDA Graphs 几乎完全消除这部分 CPU 侧调度与发射开销。

### 1.2 MiniEngine 系统架构与模块边界（`README.md` & `core.py`）

MiniEngine 是受 [mini-sglang](https://github.com/sgl-project/mini-sglang) 启发的极简教学推理引擎（包版本号在 `miniengine/__init__.py` 中定义为 `__version__ = "0.1.0"`），对外提供 OpenAI 兼容的 `/v1/chat/completions` 流式接口，并以**调度器**（Scheduler）与**执行引擎**（Engine）作为跨里程碑的核心演进目标：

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

各核心模块在 Milestone 2 中的职责分工如下：

| 模块 | 文件路径 | 核心职责与 Milestone 2 演进 |
| :--- | :--- | :--- |
| **cli** | `miniengine/__main__.py` | 命令行入口：新增 `--mode paged`、`--page-size`、`--attention-backend`、`--mem-fraction-static`、`--torch-compile`、`--cuda-graph` 等全套 M2 参数并装配 `Engine` 与 `Scheduler` |
| **core** | `miniengine/core.py` | 公共数据结构：`RequestStatus`、`SamplingParams`、`Request`、`TokenOutput`。**关键设计**：分页模式下的逐请求元数据（`page_table`、`cache_seq_len`）保存在 `Engine._paged_state` 内部字典中，使 `Request` 保持模式无关（Mode-agnostic） |
| **kv_pool** | `miniengine/kv_memory_pool.py` | **Milestone 2 新增**：预分配逐层页主序 `K, V` 显存池、空闲页表管理与第 0 号 CUDA Graph 暂存页隔离 |
| **model** | `miniengine/model.py` | 纯 PyTorch 裸写 Qwen3（GQA + QK-Norm + RoPE + SwiGLU），直接加载 Safetensors；M2 新增 `FlashInferContext`、`RotaryEmbedding.preallocate()` / `forward_indexed()`、双后端 PagedAttention 分支及 `CausalLM` 的 `logits_indices` 预收集优化 |
| **engine** | `miniengine/engine.py` | 封装 `CausalLM`：M2 新增显存预算推导、打包变长 Prefill、分页 Decode、双后端元数据构造、`torch.compile` 子模块封装与 `CudaGraphRunner` 分桶捕获回放器 |
| **sampler** | `miniengine/sampler.py` | Top-k / Top-p / Temperature / Repetition Penalty 采样；在 CUDA Graph 模式下严格保持于**图外执行** |
| **scheduler** | `miniengine/scheduler.py` | 后台调度线程：M2 新增 `_step_paged()`，引入基于 `pool.num_free` 的显存准入控制、打包批量 Prefill 与请求结束时的物理页回收 |
| **server** | `miniengine/server.py` | OpenAI 兼容 FastAPI 服务层与 SSE 流式响应 |

### 1.3 Milestone 1 `batched` 与 Milestone 2 `paged` 核心机制对照

| 系统维度 | Milestone 1（`--mode batched`） | Milestone 2（`--mode paged`） |
| :--- | :--- | :--- |
| **KV 存储方式** | 每请求独立连续张量，每步 `F.pad` + `torch.cat` 重新分配与拷贝 | 全局预分配静态 `KVMemoryPool`，物理页非连续存储、零动态重分配 |
| **显存容量控制** | 无全局 KV 上限，高并发下动态增长极易触发 CUDA OOM | 启动时按 `--mem-fraction-static` 锁死预算，调度器按空闲页数确定性准入 |
| **Prefill 执行** | 逐请求串行前向（`for req in to_prefill: engine.prefill(req)`） | 将 $N$ 条 Prompt 展平为 `(1, T)` 打包序列，单次变长前向算完，零 Padding 浪费 |
| **LM Head 显存** | 对全部 Prompt 位置计算 logits `(1, L, V)` 后取末位 | 通过 `logits_indices` 仅收集每条序列末位隐藏态后再过 `lm_head`，节省数 GB 激活显存 |
| **Decode 注意力** | 填充至 `max_cache_len` + 构造显式 `-inf` 掩码 + SDPA + 拆包去 Padding | 写入单槽位后由 FlashInfer / FlashAttention 按页表直接聚集读取，零拷贝零掩码 |
| **RoPE 位置表** | 每步调用 `position_ids.max().item()` 触发 CPU↔GPU 同步与懒增长 | 启动时 `preallocate(max_position)`，前向走纯 GPU 查表 `forward_indexed()` |
| **Launch 优化** | 动态形状导致难以编译，且指针不稳定无法捕获 CUDA Graph | 稳定子模块启用 `torch.compile(..., dynamic=True)` + 固定地址分桶捕获 CUDA Graph |

---

## 2. 第一部分 A：预分配分页 KV 显存池（Part A: Pre-allocated Paged KV Memory Pool）

### 2.1 官方规范要求

除了每步解码时的显存分配开销外，Milestone 1 的批处理实现还极易在**高并发下发生 OOM**——每个活跃请求都在不断扩张各自的 KV 张量，全局不存在 KV 总用量上限。预先分配显存池在一开始就固定了 KV 显存预算，系统容量严格受限于池的总页数，请求准入要么确定成功，要么确定被延后等待。

本里程碑唯一的起始骨架文件是 `miniengine/kv_memory_pool.py`（实验发布时仅提供方法签名），其余组件（`engine.py`、`model.py`、`scheduler.py` 等）需基于 Milestone 1 代码或官方参考代码扩展完成。显存池必须满足以下三项要求：

- 预分配逐层的 `K` 与 `V` 张量，容纳固定数量的**页**（Pages），每页存储某一层中连续 `page_size` 个 token 的 KV 状态；
- 维护空闲页列表（Free List），使请求能够随 KV 增长按需申请页，并在请求完成时归还；
- 暴露逐层张量视图（Per-layer View），供第二部分 B 通过逐请求**页表**（Page Tables）索引。

规范要求将 `page_size` 设为**可调节的 CLI 参数**（例如 `--page-size`，规范建议默认值为 `32`）。较小的页在每条序列尾部浪费的 KV 空间更少；较大的页能保持页表更紧凑，而对原始 Decode 速度本身的影响通常很小。存储布局、空闲列表数据结构与页表表示方式由实现者自主权衡设计。

> **默认值实现差异提示**：`milestones/milestone2.md` 建议 `--page-size` 默认值为 `32`，而在参考仓库 `miniengine/__main__.py` 中，默认注意力后端为 `flashinfer` 且 `--page-size` 默认值为 `256`（以便无缝兼容标准 `flash_attn` 2.x 二进制包对 `page_size % 256 == 0` 的约束）。按规范运行评测或做页大小对比时，应显式指定 `--page-size 32`（或 `16` / `128` 等）。

### 2.2 显存预算与内碎片定量分析

对于层数为 $n_{\text{layers}}$、KV 头数为 $n_{\text{kv\_heads}}$、单头维度为 $d_{\text{head}}$、数据类型字节数为 $b_{\text{dtype}}$（FP16/BF16 为 $2\text{ B}$）的 GQA 模型，单 token 全层 KV 体积与单页全层 KV 体积分别为：

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}, \qquad C_{\text{page}} = P_{\text{page}} \cdot C_{\text{KV}}$$

以统一评测模型 `Qwen/Qwen3-8B`（$n_{\text{layers}} = 36,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128,\; b_{\text{dtype}} = 2\text{ B}$；参考代码 `model.py` 中的 `Qwen3-4B` 该四项 KV 维度完全一致）为例：

$$C_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$

当 $P_{\text{page}} = 32$ 时，单个物理页在全部 36 层共占 $C_{\text{page}} = 4.5\text{ MiB}$（$4{,}718{,}592\text{ B}$）。在 **NVIDIA L4**（24 GB GDDR6）上加载 FP16/BF16 `Qwen/Qwen3-8B`（权重约 $16.4\text{ GB}$）并设置 `--mem-fraction-static 0.85` 时，显存预算与可分配页数按 `Engine._compute_kv_pool_bytes()` 与 `KVMemoryPool.from_budget()` 推导为：

$$M_{\text{pool}} = \max\!\left(0,\; \lfloor f_{\text{static}} \cdot M_{\text{total}} \rfloor - M_{\text{used}}\right), \qquad N_{\text{pages}} = \max\!\left(16,\; \left\lfloor \frac{M_{\text{pool}}}{C_{\text{page}}} \right\rfloor\right)$$

此时静态总预算约 $20.4\text{ GB}$，扣除权重与 CUDA 上下文后 KV 显存池约占 $3.6\text{–}4.0\text{ GB}$，对应约 $800\text{–}850$ 个可用页（容量约 $25\text{k–}27\text{k}$ tokens），同时为前向激活张量保留约 $15\%$（$\approx 3.6\text{ GB}$）缓冲空间。

关于 `--page-size` 的系统权衡可以精确量化：
- **尾部内碎片**（Internal Tail Fragmentation）：长度均匀分布的序列最后一页平均浪费 $\mathbb{E}[W_{\text{tail}}] = \frac{P_{\text{page}} - 1}{2}$ 个槽位。当并发度 $B = 32$、$P_{\text{page}} = 128$ 时，仅尾部浪费即达约 $32 \times 63.5 \approx 2{,}032$ tokens（$\approx 286\text{ MiB}$）；若降至 $P_{\text{page}} = 16$，尾部浪费锐减至约 $240$ tokens（$\approx 34\text{ MiB}$）。
- **页表开销与内核访存局部性**：页表总项数为 $\sum_{r=1}^B \lceil L_r / P_{\text{page}} \rceil$。页越小，页表越长、内核每次跨越页边界重新查表的频率越高，且在 CUDA Graph 模式下相同 `--cuda-graph-max-pages` 上限所能覆盖的最大上下文长度 $P_{\text{page}} \times \text{max\_pages}$ 也按比例缩小。

### 2.3 完整源码精析：`miniengine/kv_memory_pool.py`

以下完整保留参考实现的 `miniengine/kv_memory_pool.py`（全文件 187 行）：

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

#### 关键工程设计剖析

| 符号 / 机制 | 工程语义与不变量 |
| :--- | :--- |
| **页主序 NHD 布局** | 每层分配 `(num_pages, page_size, num_kv_heads, head_dim)` 张量。一方面直接匹配 `flash_attn_varlen_func` 的 `block_table` 形状与 FlashInfer 的 `kv_layout="NHD"`，内核边界零 `transpose` / 零拷贝；另一方面 `view(-1, num_kv_heads, head_dim)` 无拷贝展平前两维为全局槽位空间，使 `index_copy_` 可按一维 `slot_mapping` 原地写入。 |
| `SCRATCH_PAGE = 0` | 物理页 0 永久保留作 CUDA Graph 填充写入隔离槽（Scratch Sink），绝不加入 `self._free`。当实时批大小小于图分桶尺寸时，虚拟填充槽将废弃 K/V 写入第 0 页的不同槽位偏移，防止覆盖真实请求上下文并避免写竞争。 |
| `allocate` / `free` | 以 Python `list[int]` 维护空闲页池（实际可用页数为 `num_pages - 1`）。请求不足时立即抛出 `RuntimeError("KV pool exhausted: ...")`；`pages_needed(seq_len)` 返回 $\lceil \text{seq\_len} / \text{page\_size} \rceil$（`seq_len <= 0` 时为 `0`）。 |
| `kv_caches` 指针稳定性 | 返回逐层 `(k_pool, v_pool)` 元组列表。池构造完毕后，所有张量的设备指针与形状在整个服务生命周期内绝对不变，直接满足 CUDA Graph 对输入/状态地址恒定的硬约束。 |

### 2.4 显存预算三级优先级解析（`Engine._compute_kv_pool_bytes`）

在 `miniengine/engine.py` 中，引擎在完成权重加载后立即调用 `_compute_kv_pool_bytes()` 推导池的字节预算，严格遵循三级优先级：**显式 `--kv-pool-gb` > 规范要求的 `--mem-fraction-static` > 回退策略 `free - activation_reserve_gb`**。

```python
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
```

---

## 3. 第二部分 B：PagedAttention 集成与无填充打包 Prefill（Part B: PagedAttention Integration）

### 3.1 官方规范要求

**PagedAttention** 是通过**页表**（Page Tables）而非逐请求连续 KV 张量来读写 KV 状态的注意力计算范式。它同时作用于 **Prefill 与 Decode 两个阶段**——两个阶段都不再分配任何新的 KV 显存，而是直接索引第一部分 A 构建的静态显存池：

- **Prefill 阶段**：将 Prompt 中每个 token 新计算出的 K/V 写入该请求所获分配的物理页中；
- **Decode 阶段**：每步将 1 个新生成 token 的 K/V 追加写入该请求当前（未满的）尾页中；注意力内核随后通过页表聚集读取该请求的完整历史 KV。

来自 [`flash-attn`](https://github.com/Dao-AILab/flash-attention) 的 `flash_attn_varlen_func` 与 `flash_attn_with_kvcache` 原生理解页表与槽位映射语义——你可以直接使用它们（或使用参考代码中集成的 `flashinfer` 后端，内核原理详见 [Lecture 10](../lec10-efficient-attention/)），也可以自行编写内核。无论采用哪条路线，注意力集成通常都是最容易出 Bug 的部分：正确性高度依赖物理页是否严格按内核预期的偏移格式完成寻址。

**必须实现无填充打包批量 Prefill**（Batched, Packed Prefill）。朴素的批量 Prefill 将所有 Prompt 填充（Pad）到同一最大长度，在无效填充位上浪费大量矩阵乘法算力。引入分页后，应将 $N$ 条 Prompt 展平拼接为一条打包序列（Packed Sequence），通过 `flash_attn_varlen_func`（或 FlashInfer 变长 Prefill 包装器）在**单次前向传播**中全部算完——零填充（No Padding）、零算力浪费。

**达标线**（Target）：相对 Milestone 1 的 `batched` 基线，PagedAttention + 无填充打包批量 Prefill 应实现**至少 2× 吞吐量提升**，且在高并发度下收益往往更大。需要扫描不同的输入/输出长度与并发级别，并报告一组最能凸显性能增益的评测配置。

### 3.2 双后端寻址数学：FlashAttention vs FlashInfer

参考代码在 `miniengine/engine.py` 中通过 `ATTENTION_BACKENDS = ("flash_attn", "flashinfer")` 同时支持两套生产级分页注意力后端，二者对同一块 NHD 显存池 `(num_pages, page_size, num_kv_heads, head_dim)` 的索引元数据表达方式截然不同：

1. **`flash_attn` 路径（二维稠密 `block_table` + 一维 `slot_mapping`）**：
   - 对于批次中第 $r$ 条序列的第 $t$ 个逻辑 token（$0 \le t < L_r$），其在展平全局槽位空间 `[num_pages * page_size, num_kv_heads, head_dim]` 中的写槽位为：

     $$\text{slot}(r, t) = \text{page\_table}_r\!\left[\left\lfloor \frac{t}{P_{\text{page}}} \right\rfloor\right] \cdot P_{\text{page}} + \left(t \bmod P_{\text{page}}\right)$$

   - 写入阶段调用 `k_pool.view(-1, H_kv, D).index_copy_(0, slot_mapping, k_v)` 将新 K/V 散射入池；
   - 读取阶段传入前缀和长度数组 `cu_seqlens_q` / `cu_seqlens_k`（长度 $B + 1$，首元素为 `0`）以及右填零的二维张量 `block_table`（形状 `(B, max_pages)`），由 `flash_attn_varlen_func(..., causal=True, block_table=block_table)` 完成因果变长注意力计算。

2. **`flashinfer` 路径（CSR 压缩页表 + 两阶段 `plan()` / `run()`）**：
   - 将所有请求的页表压平为一维压缩稀疏行格式（CSR）：
     - `kv_indptr`（长度 $B+1$）：每条请求所占页数的前缀和；
     - `kv_indices`（长度 $\sum_r \lceil L_r / P_{\text{page}} \rceil$）：紧邻拼接的物理页号；
     - `kv_last_page_len`（长度 $B$）：每条请求最后一页的有效 token 数，精确公式为：

       $$\text{last\_page\_len}(r) = \bigl((L_r - 1) \bmod P_{\text{page}}\bigr) + 1 \qquad (L_r > 0)$$

   - 写入阶段使用 `append_paged_kv_cache` 配合每 token 的 `(batch_indices, positions)` 直接散射写入 NHD 显存池；
   - 计算阶段拆分为**前向开始前调用一次 `wrapper.plan(...)`**（在共享 `workspace` 上规划 CTA 负载划分）与**每层调用一次 `wrapper.run(q_v, (k_pool, v_pool))`**，36 层完全复用同一份调度元数据。

| 对比维度 | `flashinfer`（参考代码默认后端） | `flash_attn`（`flash_attn_varlen_func`） |
| :--- | :--- | :--- |
| **`--page-size` 支持** | 支持任意页大小（含 `16`、`32` 等小页） | 标准 2.x 二进制构建通常要求 `page_size % 256 == 0` |
| **Decode 内核特性** | 专用 Tensor-Core 分页 Decode 包装器，支持 GQA 融合 | 复用变长 Prefill/Decode 通用内核（`max_seqlen_q=1`） |
| **页表数据结构** | CSR 三元组（`kv_indptr`, `kv_indices`, `kv_last_page_len`），零填充 | 二维稠密矩阵 `block_table: (B, max_pages)` |
| **临时工作空间** | 需预分配一块连续字节缓冲（`--flashinfer-workspace-mb`，默认 128 MB） | 内部按需管理 |
| **CUDA Graph 适配** | 需按桶创建 `use_cuda_graph=True` 包装器并绑定固定缓冲区，`plan()` 在图外执行 | 所有输入张量地址固定后直接整图捕获与回放 |

### 3.3 模型层分页改造源码精析：`miniengine/model.py`

Milestone 2 对 `miniengine/model.py` 施加了四处高度精准的非侵入式增量改造（全部通过可选关键字参数向后兼容 Milestone 1 的 `baseline` / `batched` 路径）：

#### ① `FlashInferContext` 与 `RotaryEmbedding` 预分配去同步

在 Milestone 1 中，`RotaryEmbedding.forward()` 每次前向都会执行 `max_pos = int(position_ids.max().item()) + 1` 并按需翻倍扩容 `_cos`/`_sin`。这种 `.item()` 隐式 CPU↔GPU 同步与动态分配在 `torch.compile` 中会导致 Graph Break，在 CUDA Graph 捕获中更是直接报错。因此 Milestone 2 新增了启动期 `preallocate()` 与前向期纯 GPU 查表 `forward_indexed()`：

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

```python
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
```

#### ② `Attention.forward()` 双后端分页分支

在完成 `q_proj` / `k_proj` / `v_proj`、Qwen3 特有的逐头 `q_norm` / `k_norm` 以及 RoPE 旋转之后，若传入了 `kv_pool`，即进入打包零填充的分页分支。此时输入 `hidden` 形状固定为 `(1, T, hidden_size)`（其中 $T$ 在 Prefill 时为批内全部 Prompt 的总 token 数，在 Decode 时为批大小 $B$），先转置为 `(T, num_heads, head_dim)`，再按后端分发写入与注意力计算：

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

#### ③ `TransformerModel.forward()` 透传与 `CausalLM.forward()` 的 `logits_indices` 激活显存优化

在打包批量 Prefill 中，一次前向可能包含 $T = 8{,}192$ 个 Prompt token，但采样首字仅需要每条序列的**最后一个位置**（共 $N$ 个位置）。由于 Qwen3 词表高达 $V = 151{,}936$，若直接对全部 $T$ 个位置做 `lm_head` 投影，仅输出 logits 张量就会瞬间吃掉 $T \times V \times 2\text{ B} \approx 2.49\text{ GB}$ 显存！`CausalLM.forward()` 通过 `logits_indices` 在进入 `lm_head` 之前按索引收集末位隐藏态，彻底消除这一无谓显存峰值与线性投影算力浪费：

```python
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
```

```python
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
```

### 3.4 引擎层打包 Prefill、分页 Decode 与元数据构造（`miniengine/engine.py`）

`Engine` 内部使用 `_PagedState` 跟踪每条活跃请求的物理页表与当前有效 KV 长度，并在请求完成时通过 `free_paged_state()` 归还物理页。

```python
@dataclass
class _PagedState:
    """Per-request paged-mode bookkeeping, stored inside the engine."""

    page_table: list[int] = field(default_factory=list)
    cache_seq_len: int = 0
```

#### 分页状态管理与无填充打包批量 Prefill

```python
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
```

#### 双后端 Prefill 元数据构造

注意 `_fa_kwargs_prefill` 中的一个关键细节：`max_seqlen_q` 与 `max_seqlen_k` 被刻意锚定为常量 `self.max_position`，而不是每步传入动态 `max(seq_lens)`。由于 `flash_attn_varlen_func` 的真实边界由 `cu_seqlens_*` 决定、`max_seqlen_*` 仅用于确定 Grid 上界，将其固定为常量可避免 `torch.compile` 随着请求长度变化反复触发重追踪（Retrace）：

```python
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
```

#### 分页批量 Decode、双后端元数据与辅助函数

在 Decode 阶段，每步为批内每个请求先检查 `cache_seq_len + 1` 是否跨过当前页边界并按需追加分配物理页，随后优先尝试走 `graph_runner.run()`（若启用 CUDA Graph 且批大小与页数均在分桶覆盖范围内），否则无缝回退到 `_paged_decode_eager()`：

```python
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

### 3.5 调度器准入控制与生命周期闭环：`miniengine/scheduler.py`

分页模式下的调度迭代 `_step_paged()` 与 Milestone 1 的两阶段结构保持一致，但增加了三项决定性机制：① 基于 `pool.num_free` 的 FCFS 准入拦截（空闲页不足以装下队首 Prompt 时立即 `break`，避免超额接单）；② 将本轮所有新准入请求合并为单次 `paged_batched_prefill(to_prefill)`；③ 请求完成时通过 `_finish_request()` 调用 `engine.free_paged_state(req)` 立即归还全部物理页：

```python
    def _step_paged(self) -> list[Request]:
        """
        Paged-mode step — same shape as ``_step_batched`` but:

          - admission is gated by KV-pool page availability,
          - prefill is varlen-batched (one packed forward for all admissions),
          - decode is paged + flash_attn (with optional CUDA graph),
          - finishing a request frees its KV pages via
            ``engine.free_paged_state``.
        """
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

```python
    def _finish_request(self, req: Request, finished_list: list[Request]) -> None:
        """Mark a request as finished and free its resources."""
        req.status = RequestStatus.FINISHED
        req.kv_cache = None  # release GPU memory (baseline / batched modes)
        if self.mode == "paged":
            self.engine.free_paged_state(req)
        req.token_queue.put(TokenOutput(token_id=-1, token_text="", finished=True))
        finished_list.append(req)

        self.total_finished += 1
        self.total_generated_tokens += req.num_output_tokens
        logger.info(
            "Finished request %s  (output_len=%d, running=%d, waiting=%d)",
            req.request_id,
            req.num_output_tokens,
            len(self.running),
            len(self.waiting),
        )
```

> **边界条件提示**：在 Phase 1 循环检查 `pool.num_free` 时，由于尚未调用 `pool.allocate()`，若同一轮一次性准入多条 Prompt，需要累计扣除已预留页数（或依赖单步激活预算）；此外，Decode 阶段持续生成新 token 也会跨页申请新页。当多个长序列同时 Decode 耗尽空闲池时，基础分页引擎会触发池耗尽异常——这正是 [Milestone 3](../milestone3-chunked-radix/) 引入 Chunked Prefill 激活封顶与加分项抢占恢复（Retraction）的直接动机。

---

## 4. 第三部分 C：降低算子发射开销（Part C: Reducing Launch Overhead）

在现代 GPU 上，**高频调用大量微小算子本身就会成为核心性能瓶颈**——每发射一个极小的 CUDA Kernel，GPU 往往在几微秒内就执行完毕，随后不得不空转等待 CPU 通过 Python 解释器与 CUDA 驱动派发下一个算子；随着 GPU 算力持续攀升，这部分 CPU 侧发射开销（Launch Overhead）占端到端耗时的比例越来越大。对于单步包含 $K$ 个串行 Kernel 的 Decode 前向，墙钟耗时近似服从：

$$T_{\text{step}} \approx \sum_{k=1}^{K} \max\!\left(T_{\text{launch}, k},\; T_{\text{gpu}, k}\right)$$

在低至中等批大小（例如 $B \in [1, 16]$）下，每层 Transformer Block 包含 4 次 `RMSNorm`、4 次线性投影、RoPE、KV 写入、注意力、残差加法与 SwiGLU MLP，36 层合计发射超过 500 个独立小 Kernel。许多逐元素与归约算子的 GPU 执行时间 $T_{\text{gpu}, k}$ 仅为 $2\text{–}5\,\mu\text{s}$，远低于 PyTorch Eager 模式下 $10\text{–}25\,\mu\text{s}$ 的 CPU 发射延迟 $T_{\text{launch}, k}$，导致 GPU 严重处于「吃不饱」的 CPU-bound 状态。

消除小算子发射瓶颈的两大技术路线为：

- **算子融合**（Kernel Fusion，`torch.compile`）：将连续的小算子链编译合并为单个融合生成的 Triton/CUDA 内核——减少 Kernel 发射总数 $K$，并消除中间张量的显存读写往返；
- **执行上下文缓存**（Execution-context Caching，CUDA Graphs）：将一整段 GPU 操作序列预先录制为一张静态执行图，随后以**单次驱动发射**完成整图重放——几乎完全消除逐算子的 Python 调度与驱动发射延迟。

### 4.1 必选要求：`torch.compile` 子模块精准融合

#### 官方规范要求

寻找适合应用 `torch.compile` 的代码区域并展示可测量的加速比。必须注意，直接对**整张模型**（Whole Model）套用 `torch.compile` 往往**不会**带来收益——动态张量形状（变长批大小、持续增长的 KV 长度）以及 Python 层的条件分支会频繁触发重编译（Recompiles）或退化回 Eager 执行。应当挑选形状稳定、分支极少的子区域（例如单个 Transformer Block、MLP 模块、或融合 Norm/RoPE 路径等），并汇报对应的吞吐变化量。

**达标线**（Target）：相对纯 `paged` 基线，在**吞吐量与延迟上均实现至少 10% 的提升**。

#### 参考实现中的子模块编译策略（`miniengine/engine.py`）

`Engine.__init__()` 对每层的 5 个纯 PyTorch、零分支、无外部 C++ 扩展的子模块精确施加 `torch.compile(..., dynamic=True)`：

```python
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
```

选择这 5 个子模块而非整层 `TransformerBlock` 的底层工程逻辑非常清晰：

1. **4 处 `RMSNorm` 消除高占比小算子与 HBM 往返**：Qwen3 每层有 4 次 `RMSNorm`（`input_layernorm`、`post_attention_layernorm`、以及 QK-Norm 的 `q_norm` 和 `k_norm`），36 层共 144 次。Eager 模式下每次 `RMSNorm` 需先后发射 `to(fp32)` → `pow(2)` → `mean` → `+ eps` → `rsqrt` → `mul` → `to(dtype)` → `mul(weight)` 共 7–8 个微内核，TorchInductor 将其融合为**单个 Triton 归约内核**，36 层直接削减约 900+ 次 Kernel 发射。
2. **`MLP`（SwiGLU）融合激活乘法**：将 `F.silu(gate) * up` 融合为单次显存遍历，避免将 `gate` 和 `up` 的中间激活写回再读出。
3. **避开外部注意力扩展的 Graph Break**：`Attention.forward()` 内部调用第三方 CUDA 扩展 `flashinfer` / `flash_attn` 且携带动态变长元数据，将其留在编译区外即可保证 100% 零 Graph Break；同时开启 `dynamic=True` 使符号维度 $T$（打包 token 总数或批大小 $B$）泛化，无需为每个批大小反复重编译。

### 4.2 加分项：手动分桶 CUDA Graphs（Extra Credit: Manual CUDA Graphs）

#### 官方规范要求

CUDA Graphs 通常能比单独使用 `torch.compile` 带来更大幅度的加速，但它对被捕获区域施加了三条严格的不变量约束：

- **张量身份稳定**（Stable Tensor Identities）：每一步必须复用完全相同的输入张量对象，仅通过原地拷贝（`copy_`）将新数据写入其中；
- **捕获区内严禁 CPU↔GPU 同步**：不允许调用 `.item()`、不允许基于张量数值做 Python 控制流分支、不允许张量懒增长（Lazy Tensor Growth）；
- **每张图固定形状**（Fixed Shapes Per Graph）：通常为一组离散的分桶批大小（Bucket Batch Sizes）分别捕获一张图，运行时将实时批大小向上对齐到最接近的桶尺寸。

你需要实现一个 `CudaGraphRunner`，针对一组分桶批大小捕获分页解码（Paged Decode）前向图并在运行时回放。必须将**采样阶段保留在图外**（逐请求的 top-k / top-p 采样依赖 `multinomial` 与 `.item()`，会直接破坏图捕获）。与 `torch.compile` 叠加使用时，遵循固定顺序：**先编译模块 → 运行若干次预热前向让 TorchDynamo 收敛 → 再执行 CUDA Graph 捕获**。

**达标线**（Target）：相对 `paged + torch.compile`，在**吞吐量与延迟上均再实现至少 20% 的提升**。报告需给出实测加速比以及实现过程中的工程权衡。

#### 双后端初始化与 `CudaGraphRunner` 完整源码（`miniengine/engine.py`）

首先在 `Engine.__init__()` 中完成显存池分配、RoPE 预分配、FlashInfer 包装器构造、`torch.compile` 封装，最后按桶准备 FlashInfer 固定缓冲区包装器并调用 `CudaGraphRunner.capture_all()`：

```python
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
```

```python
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
```

以下完整保留 `CudaGraphRunner` 参考实现（`miniengine/engine.py` L828–1129）：

```python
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

#### `CudaGraphRunner` 六大核心工程细节

1. **跨桶共享私密显存池**（`torch.cuda.graph_pool_handle()`）：`capture_all()` 仅创建一个 `self._mempool` 并传给所有分桶的 `torch.cuda.graph(graph, pool=self._mempool)`。因为任意时刻只会回放一张图，各桶内部激活缓冲完全复用同一块物理显存，避免显存随分桶数量线性膨胀。
2. **三步预热与流同步**（`for _ in range(3)` + `torch.cuda.synchronize()`）：在进入捕获上下文之前先运行 3 次完整前向，使 TorchDynamo/Inductor 完成编译缓存、cuBLAS 完成句柄与工作区初始化，并让 PyTorch Caching Allocator 稳定下来。
3. **第 0 号暂存页与无竞争槽位偏移**：当实时批大小 $B < bs$ 时，剩余 $n_{\text{pad}} = bs - B$ 个虚拟槽位将废弃 K/V 分别写入 `SCRATCH_PAGE` 的 `0, 1, ..., n_pad - 1` 偏移处（`arange(n_pad)`）。互不重叠的写偏移既保护了真实请求的物理页，又消除了并发 GPU 线程在 `index_copy_` / `append_paged_kv_cache` 中对同一槽位的写竞争（注意：`n_pad` 应满足 $n_{\text{pad}} \le P_{\text{page}}$，当最大桶尺寸超过 `page_size` 时需取模或预留多页）。
4. **FlashInfer 两阶段捕获解耦**：`wrapper.plan()` 包含依赖请求页数的 CPU/GPU 调度准备逻辑，因此严格运行在**捕获区外**；由于构造包装器时传入了 `use_cuda_graph=True` 与固定设备缓冲区 `paged_kv_*_buffer`，每次回放前 `plan()` 都会将最新调度表写入相同的固定设备地址，随后 `graph.replay()` 内的 36 层 `wrapper.run()` 直接从这些恒定地址读取。捕获期按每请求占满 `max_pages` 页的最坏情形规划一次，确保内核发射网格大小足以覆盖所有合法回放。
5. **优雅降级门禁**（`can_handle(B, max_pages)`）：当并发请求数超出最大桶尺寸 `batch_sizes[-1]`，或某条超长序列的物理页数超出 `--cuda-graph-max-pages`（默认 `32`，在 `page_size=32` 时对应 `1024` tokens，长上下文评测时需相应调大 `--cuda-graph-max-pages`！）时，自动回退至 `_paged_decode_eager()`，绝不崩溃。
6. **图外采样与切片**：`g["graph"].replay()` 完成后仅切片返回前 $B$ 条真实请求的 `g["logits"][0, :B]`，随后的 `sample_token()` 在图外完成。

---

## 5. 运行命令与完整 CLI 参数规格（Running & CLI）

### 5.1 官方运行命令（`milestones/milestone2.md`）

```bash
# Milestone 1 baseline (for comparison)
python -m miniengine --model Qwen/Qwen3-8B --mode batched

# Milestone 2: paged + torch.compile
python -m miniengine --model Qwen/Qwen3-8B \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile

# Plus extra-credit CUDA graphs
python -m miniengine --model Qwen/Qwen3-8B \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile \
    --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32
```

### 5.2 必选与可选服务端 CLI 参数（Deliverables）

你的引擎必须支持以下必选命令行参数：

| 参数标志（Flag） | 说明（Description） |
| :--- | :--- |
| `--mode paged` | 选择分页引擎执行路径（在保留 Milestone 1 模式的基础上新增）。 |
| `--mem-fraction-static` | 预分配给静态张量（模型权重 + KV Cache 显存池）的 GPU 总显存比例。KV 池容量据此推导得出。 |
| `--page-size` | KV 显存池中每页容纳的 token 数量。 |
| `--torch-compile` | 在选定的模型子区域上启用 `torch.compile`。 |

可选参数（加分项 Extra Credit）：

| 参数标志（Flag） | 说明（Description） |
| :--- | :--- |
| `--cuda-graph` | 为分页解码路径启用手动 CUDA Graph 捕获。 |
| `--cuda-graph-batch-sizes` | 逗号分隔的分桶批大小列表，用于逐桶捕获（例如 `1,2,4,8,16,32`）。 |

### 5.3 完整启动入口源码：`miniengine/__main__.py`

参考实现的 `miniengine/__main__.py` 除上述规范必选与加分项参数外，还暴露了 `--attention-backend`、`--flashinfer-workspace-mb`、`--kv-pool-gb`、`--activation-reserve-gb`、`--max-position` 与 `--cuda-graph-max-pages` 等实用工程旋钮：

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

---

## 6. 评测基准、实验报告要求与性能归因（Report & Benchmarks）

### 6.1 官方实验报告交付要求（`milestones/milestone2.md`）

向 **Gradescope 提交一份 PDF 实验报告**。所有基准测试必须统一在 **NVIDIA L4 GPU** 上使用 **`Qwen/Qwen3-8B`** 运行，以确保不同提交之间的横向可比性。报告必须包含以下三类终端输出截图：

1. **精度回归门禁**（Accuracy）：在 MMLU 和/或 GSM8K 上运行 `bench_accuracy`，证明你的分页引擎（无论是否启用 `--torch-compile`）在统计噪声范围内与 Milestone 1 基线保持一致。
2. **吞吐与延迟基准**（Throughput）：至少针对以下四项配置运行 `bench_serving`：
   - Milestone 1 `batched`；
   - Milestone 2 `paged`（达标线：相对 `batched` **≥ 2× 吞吐量**）；
   - `paged + torch.compile`（达标线：相对 `paged` 吞吐与延迟均提升 **≥ 10%**）；
   - `paged + torch.compile + cuda-graph`（若完成加分项，达标线：相对 `paged + torch.compile` 吞吐与延迟均再提升 **≥ 20%**）。

   每张截图必须清晰展示 **TTFT p50/p99**、**TPOT p50/p99** 以及**生成吞吐量**（Generation Throughput）。
3. **页大小对比**（Page-size Comparison）：在两组不同的 `--page-size` 取值下（例如 `16` 与 `128`）运行 `bench_serving`，并附简短对比评论。

除截图外，报告还须系统阐述以下两部分技术剖析：

- **设计与实现**（Design and Implementation）：详述你在 KV 显存池上的设计决策（存储布局、空闲链表、页表表示）、Prefill 与 Decode 如何接入显存池、在何处应用了 `torch.compile`，以及（若完成加分项）如何组织 CUDA Graph 的分桶捕获与回放。
- **性能收益来源分析**（Source of Performance Benefit）：针对每一项优化，解释其**为什么**有效——具体消除了哪一类系统瓶颈（动态显存分配开销、Padding 算力浪费、小核函数发射开销等），并将机制解释与实测得到的指标数据逐一对应。

### 6.2 官方基准脚本调用参考（`README.md`）

两套基准脚本均向**正在运行中的 MiniEngine 服务**发送真实 HTTP 请求：

```bash
# 服务性能压测（默认从 WildChat-1M 采样：1024 in / 512 out，randomness 0.5，并发扫描 1→32）
python -m benchmark.bench_serving

# 自定义输入/输出长度与长度随机度
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5

# 指定并发级别与每档请求总数
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50

# 精度回归评测：MMLU（200 道选择题，输出短、速度快）
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200

# 精度回归评测：GSM8K（100 道数学应用题）
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# 按学科过滤 MMLU
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```

`bench_serving.py` 核心参数速查（输出涵盖各并发档位下的 TTFT p50/p99、Completion Latency p50/p99、TPOT p50/p99 与 Generation Throughput）：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--input-len` | `1024` | 目标输入长度（tokens），来自 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 并截断或填充至目标长度 |
| `--output-len` | `512` | 目标输出长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` 为全部请求严格使用目标长度；`0.0` 在 `[1, target]` 均匀采样；`0.5` 在 `[target/2, target]` 均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 扫描的并发级别列表 |
| `--num-requests` | `max(conc*2, 8)` | 每个并发级别发送的总请求数 |

### 6.3 性能收益归因速查矩阵（Mechanism → Bottleneck → Metric）

撰写实验报告的「性能收益来源分析」时，可将实测数据按以下因果链路逐项归因：

| 优化技术 | 消除的核心瓶颈 | 预期主要收益指标 | 关键工程权衡 |
| :--- | :--- | :--- | :--- |
| **预分配分页 KV 池** | 消除每步 `F.pad` + `torch.cat` 显存重分配、内存拷贝与外部碎片，锁死全局显存预算 | 显著降低高并发 TPOT、提高稳定最大并发度、消除并发 OOM | `--mem-fraction-static` 过高会压缩 Prefill 激活空间，过低则限制最大并发槽位 |
| **Packed Varlen Prefill + `logits_indices`** | 消除逐请求串行 Prefill 排队、Padding 矩阵乘废算与 `(1, T, V)` 巨型 logits 激活峰值 | 并发场景 TTFT p50/p99 骤降，整体吞吐与 Decode 协同跃升（≥ 2× 基线） | 极长 Prompt 高并发单步打包仍可能触发激活 OOM（留待 Milestone 3 Chunked Prefill 解决） |
| **`torch.compile`（MLP + 4×RMSNorm）** | 融合 36 层共 144 个 RMSNorm 与 SwiGLU 激活乘法，大幅减少小 Kernel 发射与 HBM 中间读写 | Decode TPOT 下降 ≥ 10%，生成吞吐提升 ≥ 10% | 仅编译形状稳定且无外部扩展的子模块；首次前向引入一次性编译预热延迟 |
| **手动分桶 CUDA Graphs（加分项）** | 将整轮 Decode 前向的数百次 Python/Driver Kernel 发射合并为单次 `graph.replay()` | 小/中批大小下 TPOT 再降 ≥ 20%，吞吐再升 ≥ 20% | 需预留 `SCRATCH_PAGE`、维持固定缓冲区、`--cuda-graph-max-pages` 限制图覆盖的最大上下文长度，且非桶整除批次存在少量 Padding 计算 |
| **`--page-size` 调节（如 16 vs 128）** | 在序列尾部内碎片浪费与页表元数据规模 / 跨页寻址频率间折中 | 原始 Decode 速度差异通常较小；长上下文高并发下小页可容纳更多并发请求，大页在给定 `max_pages` 下支持更长 CUDA Graph 上下文 | `flash_attn` 2.x 通常硬约束 `page_size % 256 == 0`，而 `flashinfer` 可自由测试 `16` / `32` / `128` |
