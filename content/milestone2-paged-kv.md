本里程碑要求将 Milestone 1 中的动态 KV Cache 替换为**预分配分页 KV 显存池（Pre-allocated Paged KV Memory Pool）**，并在其上集成 **PagedAttention**、无填充打包批量预填充（Packed Batched Prefill）、`torch.compile` 算子融合以及（加分项）手动 **CUDA Graphs** 捕获与回放，最终在 NVIDIA L4 GPU 与 `Qwen/Qwen3-8B` 上完成精度门禁与端到端吞吐/延迟评测。

## 目标（Objective）

正如许多同学在 Milestone 1 中观察到的那样，一个主要的性能瓶颈在于 **KV Cache 的动态分配与操作**——每一步 Decode 都会通过 `torch.cat` 不断扩张张量，从而造成显存碎片化、破坏指针稳定性（Pointer Stability），并限制系统能够稳定维持的批大小（Batch Size）。

在本里程碑中，你需要用**预分配分页 KV 显存池**取代动态缓存，并在此基础上构建引擎的其余部分。静态显存池能够为你提供：

- 可预测的、提前确定的显存预算（Predictable, up-front memory budgeting）；
- 整个运行生命周期内恒定不变的张量身份（Stable tensor identities）；
- 支撑 **PagedAttention**（通过逐请求页表读写 KV）以及 **CUDA Graph 捕获**（从根本上要求指针地址稳定）的底层基础设施。

在完成分页化之后，你将进一步叠加 `torch.compile` 来降低小算子发射开销（Launch Overhead），并实现（加分项）CUDA Graphs 以几乎完全消除这部分调度与发射开销。

---

## 第一部分 A：预分配分页 KV 显存池（Pre-allocated Paged KV Memory Pool）

除了每步解码的内存分配开销之外，Milestone 1 的批处理实现还极易在**高并发下发生 OOM（显存溢出）**——因为每个活跃请求都在不断扩增各自独立的 KV 张量，全局没有任何 KV 总用量上限。预先分配显存池能够在一开始就锁死 KV 预算，使系统容量严格受限于池大小，从而确保请求准入要么确定成功、要么确定被拒绝。

本里程碑唯一的起始骨架文件是 [`miniengine/kv_memory_pool.py`](https://github.com/stanford-mast/CS349D-miniengine/blob/main/miniengine/kv_memory_pool.py)，规范中仅给出方法签名。其余全部组件（`engine.py`、`model.py`、`scheduler.py` 等）需要你基于自己在 Milestone 1 的代码或官方提供的参考代码自行扩展。

你的显存池应当满足以下要求：

- 预分配逐层的 `K` 与 `V` 张量，能够容纳固定数量的**页（Pages）**，其中每一页存储某一层中连续 `page_size` 个 token 的 KV 状态；
- 维护一个空闲页列表（Free List），使请求能够随着 KV 增长按需申请页，并在请求完成时归还这些页；
- 暴露逐层视图（Per-layer View），供第二部分 B 通过逐请求**页表（Page Tables）**进行索引。

请将 `page_size` 设为**可调节的 CLI 命令行参数**（例如 `--page-size`，官方规范建议默认值为 `32`；注：在仓库配套代码 `miniengine/__main__.py` 中默认使用 `flashinfer` 后端且 `--page-size` 默认值设为 `256`，以兼容标准 `flash_attn` 2.x 二进制包对 `page_size % 256 == 0` 的约束，评测时请显式传入 `--page-size 32` 或对应对比值）。较小的页在每条序列尾部浪费的 KV 空间更少；较大的页则能保持页表规模更小。其对原始 Decode 速度本身的影响通常较小。

存储布局（Storage Layout）、空闲列表数据结构以及页表表示方式均由你自主设计决策。

### `miniengine/kv_memory_pool.py` 原始接口与参考实现（完整保留签名与 Docstring）

以下完整保留 `miniengine/kv_memory_pool.py` 的类定义、方法签名与原始英文 Docstring，并在代码段之后附上逐项中文技术注解：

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

#### `KVMemoryPool` 逐项中文注解

| 符号 / 接口 | 原始设计语义与工程要点（中文注解） |
| :--- | :--- |
| **存储布局（Storage layout）** | 每层维护两个张量 `K, V`，形状为 `(num_pages, page_size, num_kv_heads, head_dim)`，即**页主序（Page-major / NHD）**。选择该布局有两个直接原因：① `flash_attn_varlen_func`（及 `flash_attn_with_kvcache`）与 FlashInfer（`kv_layout="NHD"`）接收的 `block_table` 直接索引该形状张量，在内核边界无需任何 `reshape` 或 `transpose`；② `view(-1, num_kv_heads, head_dim)` 将前两维展平为全局槽位（Slot）空间，配合逐 token 的 `slot_mapping`（`page_idx * page_size + offset`）即可用 `index_copy_` 直接写入目标位置。 |
| `SCRATCH_PAGE = 0` | **第 0 号页保留作 CUDA Graph 填充暂存槽（Scratch Sink），永不分配给真实请求**。当 CUDA Graph 回放的实时批大小小于当前分桶容量时，多余虚拟槽位（Padding Slots）在互不相同的偏移处读写第 0 页，确保丢弃性的 K/V 写入永远不会覆写任何真实请求的上下文。 |
| `__init__(...)` | 至少需要 `num_pages >= 2`（1 页保留页 + 至少 1 页可用页）。初始化逐层全零 K/V 张量，并将空闲链表 `self._free` 初始化为 `list(range(1, num_pages))`。总字节数为 `2 * num_layers * num_pages * page_size * num_kv_heads * head_dim * elem`。 |
| `allocate(num_pages) -> list[int]` | 预留并弹出 `num_pages` 个物理页索引。若 `num_pages < 0` 抛出 `ValueError`；若 `num_pages == 0` 返回 `[]`；若当前空闲页数 `len(self._free) < num_pages`，抛出 `RuntimeError("KV pool exhausted: ...")`。 |
| `free(page_indices) -> None` | 将已完成请求的页索引列表归还回 `self._free` 空闲池；空列表直接返回。 |
| `pages_needed(seq_len) -> int` | 计算存储 `seq_len` 个 token 所需的页数：若 `seq_len <= 0` 返回 `0`，否则返回 `math.ceil(seq_len / self.page_size)`。 |
| `num_free` (`@property`) | 返回当前可分配的空闲页总数（已排除保留的第 0 号 `SCRATCH_PAGE`）。 |
| `kv_caches` (`@property`) | 返回逐层的 `(K, V)` 张量元组列表 `list(zip(self.k_caches, self.v_caches))`。注意力路径直接持有这些张量的引用并通过页表索引；张量形状与显存地址在池的整个生命周期内绝对稳定，构造后绝不重新分配、调整大小或替换张量对象。 |
| `from_budget(...)` (`@classmethod`) | 便捷构造器：根据给定的字节预算 `bytes_budget` 反推可容纳的最大 `num_pages`。首先计算单页在全层 K+V 下的字节数 `bytes_per_page = 2 * num_layers * num_kv_heads * page_size * head_dim * elem`，再取 `max(16, bytes_budget // bytes_per_page)`（强制至少保留 16 页以保证池基本可用）。 |

---

## 第二部分 B：PagedAttention 集成（PagedAttention Integration）

**PagedAttention** 是一种通过**页表（Page Tables）**而非逐请求连续 KV 张量来读写 KV 状态的注意力计算方式。它同时作用于 **Prefill 与 Decode 两个阶段**——两个阶段都不再分配新的 KV 显存，而是直接索引你在第一部分 A 中预分配好的显存池：

- **Prefill（预填充阶段）**：将 Prompt 中每个 token 新计算出的 K/V 写入该请求所获分配的物理页中；
- **Decode（解码阶段）**：每步将 1 个新生成 token 的 K/V 追加写入该请求当前（未满的）尾页中；注意力计算则通过页表聚集读取该请求的完整历史 KV。

来自 [`flash-attn`](https://github.com/Dao-AILab/flash-attention) 的 `flash_attn_varlen_func` 与 `flash_attn_with_kvcache` 已经原生支持页表（`block_table`）与槽位映射语义——你可以直接使用它们（或使用同仓库集成的 `flashinfer` 后端），也可以自行实现内核。无论采用哪种方式，注意力集成都是最容易出错的环节：正确性高度依赖于物理页是否严格按照内核所预期的偏移格式完成寻址。

**必须实现无填充打包批量 Prefill（Batched, Packed Prefill）。** 朴素的批量 Prefill 会将所有 Prompt 填充（Pad）到同一最大长度，从而在无意义的填充位上浪费大量矩阵乘法算力。启用分页机制后，应当将 $N$ 条 Prompt 展平拼接为一条连续打包序列（Packed Sequence），通过 `flash_attn_varlen_func`（或 FlashInfer 的 `BatchPrefillWithPagedKVCacheWrapper`）在**单次前向传播**内全部算完——零填充（No Padding）、零算力浪费。

**达标线（Target）：** 相对 Milestone 1 的 `batched` 基线，PagedAttention + 无填充打包批量 Prefill 应实现**至少 2× 吞吐量提升**，且在更高并发度下往往增益更大。请扫描不同的输入/输出长度与并发级别，并报告一组最能凸显该性能收益的配置结果。

---

## 第三部分 C：降低算子发射开销（Reducing Launch Overhead）

在现代 GPU 上，**高频调用大量微小算子本身就会成为性能瓶颈**——每发射一个极小的 CUDA Kernel，在 CPU 调度派发下一个算子的间隙里 GPU 就会处于空转等待状态；随着 GPU 算力越来越强，这部分开销占总耗时的比例会愈发显著。Decode 阶段受此影响尤为剧烈，因为每步每个 Kernel 承担的计算量微乎其微。消除该瓶颈的两大技术路径为：

- **算子融合（Kernel Fusion，`torch.compile`）**：将一连串小算子合并为单个生成式融合内核——减少 Kernel 发射次数，提高单次发射的算术计算量；
- **执行上下文缓存（Execution-context Caching，CUDA Graphs）**：将一整段 GPU 操作序列预先录制一次，随后通过单次发射完成整图重放——几乎完全消除逐算子的 Python 解释器开销与 CUDA 驱动调度开销。

### 必选要求：`torch.compile`

寻找适合应用 `torch.compile` 的代码区域，并给出可测量的加速比。请注意，直接对**整张模型（Whole Model）**做编译封装往往**无法**带来收益——动态变化的张量形状（变长批大小、不断增长的 KV 长度）以及 Python 层的条件分支会频繁触发重编译（Recompiles）或回退到 Eager 模式。请挑选形状稳定、分支极少的子区域（例如单个 Transformer Block、MLP 模块、或融合 Norm/RoPE 路径等；注：仓库参考实现 `engine.py` 对每层的 `layer.mlp`、`input_layernorm`、`post_attention_layernorm`、`self_attn.q_norm` 和 `self_attn.k_norm` 启用了 `torch.compile(..., dynamic=True)`），并汇报最终的吞吐变化量。

**达标线（Target）：** 相对纯 `paged` 基线，在**吞吐量与延迟上均实现 10% 以上的提升**。

### 加分项（Extra Credit）：手动 CUDA Graphs

相比单独使用 `torch.compile`，CUDA Graphs 通常能带来更大幅度的加速，但它对被捕获区域施加了极为严格的不变量约束：

- **张量身份稳定（Stable Tensor Identities）**：每一步必须复用完全相同的输入张量对象，仅通过原地拷贝将新数据写入其中；
- **捕获区内零 CPU↔GPU 同步**：严禁在捕获区内部调用 `.item()`、严禁基于张量数值做 Python 分支判断、严禁张量懒增长（Lazy Tensor Growth）；
- **每张图固定形状（Fixed Shapes Per Graph）**：通常按一组分桶批大小（Bucket Batch Size）分别录制一张图，运行时将实际批大小向上取整对齐到最接近的桶尺寸。

请构建一个 `CudaGraphRunner`，针对一组分桶批大小捕获分页解码（Paged Decode）前向图，并在运行时回放。请务必将采样阶段（Sampling）保留在**图外**（因为逐请求的 top-k/top-p 采样依赖 `multinomial` 与 `.item()`，会直接破坏图捕获）。与 `torch.compile` 叠加使用时：先完成模块编译，接着运行若干次预热前向（Warmup Forwards）让 TorchDynamo 状态收敛稳定，然后再执行图捕获。

**达标线（Target）：** 相对 `paged + torch.compile`，在**吞吐量与延迟上均再实现 20% 以上的提升**。请报告实测加速比以及你在实现过程中遇到的工程权衡。

---

## 运行命令（Running）

```bash
# Milestone 1 基线（用于性能与精度对照）
python -m miniengine --model Qwen/Qwen3-8B --mode batched

# Milestone 2 必选配置：Paged KV + torch.compile
python -m miniengine --model Qwen/Qwen3-8B \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile

# 叠加加分项：手动 CUDA Graphs
python -m miniengine --model Qwen/Qwen3-8B \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile \
    --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32
```

---

## 交付物（Deliverables）

### 必选服务端 CLI 参数

你的引擎必须支持以下命令行参数：

| 参数标志（Flag） | 说明（Description） |
| :--- | :--- |
| `--mode paged` | 选择分页引擎执行路径（在保留 Milestone 1 模式的基础上新增）。 |
| `--mem-fraction-static` | 预分配给静态张量（模型权重 + KV Cache 显存池）的 GPU 总显存比例。KV 池容量据此推导得出。 |
| `--page-size` | KV 显存池中每页容纳的 token 数量。 |
| `--torch-compile` | 在你选定的模型子区域上启用 `torch.compile`。 |

可选参数（加分项 Extra Credit）：

| 参数标志（Flag） | 说明（Description） |
| :--- | :--- |
| `--cuda-graph` | 为分页解码路径启用手动 CUDA Graph 捕获与回放。 |
| `--cuda-graph-batch-sizes` | 逗号分隔的分桶批大小列表，用于逐桶捕获（例如 `1,2,4,8,16,32`）。 |

### 实验报告（Report）

请向 **Gradescope 提交一份 PDF 实验报告**。所有基准测试统一在 **NVIDIA L4 GPU** 上使用 **`Qwen/Qwen3-8B`** 运行，以确保各份提交结果具有横向可比性。报告必须包含以下各项的终端输出截图：

1. **精度回归门禁（Accuracy）**：在 MMLU 和/或 GSM8K 上运行 `bench_accuracy`，证明你的分页引擎（无论是否开启 `--torch-compile`）在统计误差范围内与 Milestone 1 基线保持一致。
2. **吞吐与延迟基准（Throughput）**：至少针对以下配置运行 `bench_serving`：
   - Milestone 1 `batched`；
   - Milestone 2 `paged`（达标线：相对 `batched` ≥ 2× 吞吐）；
   - `paged + torch.compile`（达标线：相对 `paged` ≥ 10% 提升）；
   - `paged + torch.compile + cuda-graph`（若完成加分项，达标线：相对 `paged + torch.compile` ≥ 20% 提升）。

   每张截图必须清晰展示 **TTFT p50/p99**、**TPOT p50/p99** 以及**生成吞吐量（Generation Throughput）**。
3. **页大小对比（Page-size Comparison）**：在两组不同的 `--page-size` 取值下（例如 `16` 与 `128`）运行 `bench_serving`，并附一段简要对比分析。

此外，报告还需详细阐述以下两部分内容：

- **设计与实现（Design and Implementation）**：你在 KV 显存池上的设计选择（存储布局、空闲链表、页表表示）、Prefill 与 Decode 如何接入显存池、你在何处应用了 `torch.compile`，以及（若实现加分项）你如何组织 CUDA Graph 的分桶捕获与回放。
- **性能收益来源分析（Source of Performance Benefit）**：针对每一项优化，解释其**为什么**有效——它消除了哪一类系统瓶颈（显存分配开销、Padding 算力浪费、小核函数发射延迟等），并将机制剖析与你实测得到的性能数据建立对应关系。
