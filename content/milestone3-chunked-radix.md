本页对应 Stanford CS349D **Lecture 13（Programming Assignment Meeting 2）** 与 **MiniEngine Milestone 3** 官方实验规范，完整涵盖 `milestones/milestone3.md` 的全部技术要求、核心骨架 `miniengine/radix_cache.py` 的完整原始定义与不变量约束，以及基准脚本 `benchmark/bench_cache.py` 与观测接口 `/cache_stats` 的工作负载规范。

## 实验目标（Objective）

在 Milestone 2 分页引擎之上叠加两项正交优化：

1. **分块预填充（Chunked Prefill）**：限制单步 Prefill 前向传播的激活显存（activation memory）峰值占用，使长提示词（long prompts）与高并发（high concurrency）请求不会击穿注意力分数、MLP 中间张量等激活缓冲区而发生 OOM。
2. **Radix 前缀缓存（Radix Prefix Cache）**：消除共享 Token 前缀请求之间的冗余 Prefill 计算——适用于带检索上下文的 RAG、重发对话历史的多轮对话（multi-turn chat）、复用相同示例块的 Few-shot 评测等场景。

两项优化均构建于 Milestone 2 的分页 KV 显存池（paged KV pool）之上。**实施顺序：先实现 Part A（Chunked Prefill），再在其之上构建 Part B（Radix Prefix Cache）。**

---

## Part A：分块预填充（Chunked Prefill）

Milestone 2 的 Prefill 阶段会在一次打包变长（packed varlen）前向传播中处理所有已准入请求的完整提示词——单步的 Query Token 总数（per-step q-token total）可能飙升至数万个，由此生成的激活张量（activation tensors）体积会超出 GPU 剩余可用显存，直接引发 **CUDA OOM**。分块预填充通过一个可配置的预算上限对单步 q-token 数量封顶，从而使激活显存占用仅随**分块大小（chunk size）**扩展，而不再随**提示词总长度（prompt length）**扩展。

除了规避 OOM 之外，分块预填充还为你构建 Part B 所需的**显存压力兜底机制（memory-pressure backstop）**奠定基础：当并发长提示词无法以完整长度同时装入 KV 池时，调度器可以每次仅准入一个分块（one chunk at a time），并依靠缓存驱逐或已有请求完成来逐步回收物理页。

### 必选命令行参数（Required CLI）

| 参数标志 | 说明 |
| :--- | :--- |
| `--prefill-chunk-size N` | 单步 Prefill 的最大 Token 预算。设为 `0` 表示禁用分块（回退至 Milestone 2 单次全量路径）。 |

### 验收目标（Target）

- **OOM 规避（OOM avoidance）**：构造一组在你的 GPU 上使用 `--prefill-chunk-size 0` 会发生 OOM、而开启合理分块大小后可成功完赛的 `bench_serving` 测试配置（增大 `--input-len`、提高 `--concurrencies`，或两者兼有）。展示未分块运行时的故障现象（服务端日志出现 CUDA OOM，客户端返回 HTTP 5xx 或流式断连错误），以及启用分块后的成功结果。
- **无性能与精度回归（No regression）**：选择一组能**真正触发分块执行**的 chunk size 与 input length——例如 `--prefill-chunk-size 512` 搭配 `--input-len 4096`（每个请求约切分为 8 个 chunk）——确认分块路径与未分块基线在吞吐量（throughput）、TTFT p50/p99、TPOT（在并发度 `1 / 4 / 16` 下运行 `bench_serving`）以及模型精度（`bench_accuracy` MMLU）上均在噪声误差范围内持平。所选输入长度必须足够长以触发多块切分，但又必须足够短以确保未分块基线仍能装入显存（与一个直接 OOM 的基线对比毫无意义）。**在实验报告中，必须明确阐述你选择特定 `chunk_size` 与 `input_len` 的工程推理**：`chunk_size` 过小会为每个分块付出额外的 kernel 启动开销；`chunk_size` 过大则会丧失规避激活 OOM 的作用；`chunk_size`、`input_len`、`concurrency` 与 GPU 空闲激活显存之间的定量关系正是本实验要求刻画的核心，务必将这些权衡显式写清。

---

## Part B：Radix 前缀缓存（Radix Prefix Cache）

增加一个「Token 前缀 → KV 物理页」缓存，使提示词存在重叠前缀的请求可以直接复用已经算好的 KV 状态。包含核心数据结构不变量与方法存根的骨架代码位于 `miniengine/radix_cache.py`，你需要补全全部实现并将其接入 `engine.py`、`scheduler.py` 与 `kv_memory_pool.py`。

缓存实现必须满足以下四项硬性约束：

1. **按页粒度匹配（page granularity）**：受限于当前注意力内核的元数据格式，绝不允许共享半满的页（partial-page sharing）。
2. **同时匹配提示词与生成输出（prompt + generation）**：将请求生成的输出 Token 一并纳入缓存，从而使多轮对话能够直接命中上一轮模型生成的回复。
3. **与显存池空闲链表共存（coexist with the pool's free list）**：被缓存树持有的物理页**不属于**空闲页；当空闲页不足时，`KVMemoryPool.allocate` 应在抛出 OOM 之前先向前缀缓存请求驱逐 LRU 页面。
4. **锁定在途借用页（pin in-flight matches）**：对正在运行中的请求所借用的缓存页加引用计数锁，确保它们不会在请求执行期间被底层驱逐。

### 仓库已提供的脚手架（Provided Scaffolding）

代码库已内置以下基础设施与观测挂钩：

- **`/cache_stats` HTTP 端点**：暴露全局缓存命中率、查找次数、插入与驱逐页数等计数器（定义于 `miniengine/server.py`）。
- **`usage.cache_hit_tokens` 字段**：在每次 `/v1/chat/completions` 响应（流式末帧及非流式响应体）的 `usage` 字典中返回当前请求的页对齐前缀命中 Token 数。
- **`benchmark/bench_cache.py` 基准脚本**：提供 `shared` 与 `multiturn` 两种共享前缀评测工作负载。
- **`Request.cache_hit_tokens` 字段**：位于 `miniengine/core.py`，用于记录单请求的缓存命中 Token 统计。

你需要自行补全的部分包括：CLI 参数 `--disable-radix-cache`、`miniengine/radix_cache.py` 中的全部方法体，以及 Engine / Scheduler / KVMemoryPool 三层之间的完整打通。

### 必选命令行参数（Required CLI）

| 参数标志 | 说明 |
| :--- | :--- |
| `--disable-radix-cache` | 禁用前缀缓存（默认情况下前缀缓存处于开启状态）。 |

### `/cache_stats` 接口响应字段（来自 `miniengine/server.py`）

当 `engine.radix_cache` 尚未接入时，GET `/cache_stats` 返回 `{"enabled": False}`；接入后返回完整实时快照：

```json
{
  "enabled": true,
  "hit_rate": 0.0,
  "total_lookups": 0,
  "total_query_tokens": 0,
  "total_hit_tokens": 0,
  "total_inserted_pages": 0,
  "total_evicted_pages": 0,
  "num_cached_pages": 0,
  "pool_num_free": 0,
  "pool_num_evictable": 0
}
```

### 骨架源码与不变量：`miniengine/radix_cache.py`

以下为官方仓库提供的 `miniengine/radix_cache.py` 完整原始骨架，请严格遵循其中的数据结构不变量、`CacheMetrics` 埋点要求与 SGLang 风格的锁命名规范：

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

### 缓存基准脚本：`benchmark/bench_cache.py` 负载摘要

`benchmark/bench_cache.py` 通过向服务发送流式 `POST /v1/chat/completions` 请求并解析返回末帧里的 `usage.cache_hit_tokens` 来度量端到端缓存加速效果，内建两种工作负载：

1. **`shared` 工作负载**：构造 $K$ 个相互独立的问题组，每组共享一条合成长前缀（首部编码 `Group {group_id} context:` 确保跨组首页 Token 完全不同、避免跨组污染，后接重复填充句直至达到 `--shared-prefix-len`），组内包含 $N$ 个带有全局唯一 `Question {q_id}:` 前缀的问题尾部（长度由 `--question-len` 控制，`0` 表示仅使用约 5–10 Token 的短问句）。支持调参：`--num-groups`（默认 10）、`--questions-per-group`（默认 10）、`--shared-prefix-len`（默认 500）、`--question-len`（默认 0）、`--concurrency`（默认 8）、`--max-tokens`（默认 64）。请求按组顺序放入队列，输出总墙钟时间、请求吞吐、生成 tok/s、TTFT p50/p99、整句延迟 p50/p99、命中率及逐组明细（Per-group breakdown）。
2. **`multiturn` 工作负载**：模拟 $N$ 个并发会话（`--num-sessions`，默认 16），每个会话串行推进 $M$ 轮对话（`--turns-per-session`，默认 5）。每条会话使用编码了 `session_id` 的独立系统提示词（约 80–110 Token，防止跨会话串扰），第 $k$ 轮的 `messages` 列表会将前 $k-1$ 轮的用户消息与**模型真实生成的 `assistant` 回复文本**全部拼接进去，使累积前缀逐轮增长。脚本会在汇总统计后额外打印 **Per-turn breakdown**（第 0 轮至第 $M-1$ 轮的 `prompt_tok`、`hit_tok`、`hit_rate` 与 `TTFT_p50`）。

### 验收目标（Target）

使用 `bench_cache.py` 针对以下两类工作负载对比「开启缓存（默认）」与「关闭缓存（`--disable-radix-cache`）」的性能差异：

- **`shared` 工作负载**：$K$ 组 × $N$ 题，可调节 `--shared-prefix-len` 与 `--question-len`。**目标：在缓存应明显奏效的前缀长度下（如 `--shared-prefix-len 2000`），实现至少 2× 吞吐量提升以及至少 2× TTFT 降低。** 同时需对前缀长度进行扫描（sweep），证明加速比随前缀长度增加而增长。
- **`multiturn` 工作负载**：$N$ 个会话 × $M$ 轮。逐轮命中率应随轮次递增；`bench_cache` 输出的逐轮明细（per-turn breakdown）应体现出第 0 轮（turn 0）为 0%，随后轮次稳步上升。**目标：跨轮次聚合实现至少 50% 吞吐量提升以及至少 50% TTFT 降低。** 由于缓存前缀只能短路 Prefill 阶段的计算，因此多轮对话的整体吞吐收益受限于每个请求中「Prefill Token」相对于「新生成 Token」的占比——请合理选取 `--turns-per-session`（以及每轮生成长度 `--max-tokens`），使累积缓存前缀占比足够占优。
- **无性能回归（No regression）**：在 `bench_serving` 默认负载（WildChat 风格，前缀共享极低）下，开启缓存与 `--disable-radix-cache` 在 `conc = 1 / 4 / 16` 下的吞吐、TTFT 与 TPOT 表现均应在噪声范围内一致。

---

## 加分项：解码期抢占回退（Bonus: Retraction，高阶）

即便同时启用了 Chunked Prefill 与 Radix 前缀缓存，推理引擎在 **Decode（解码）阶段**依然可能发生 OOM。原因在于解码阶段的页面增长是增量且不可预测的——你无法预先知道一个请求最终会生成多少个 Token，而准入控制也不可能按最坏生成长度提前预留页面（否则会彻底摧毁并发度）。如果正在运行的请求持续生成且没有足够多的请求及时结束，KV 池最终会被耗尽；下一次解码步尝试分配新页时失败，请求随即崩溃。

**抢占回退（Retraction）**是解决这一问题的标准机制。当 KV 池无法满足下一解码步的页面分配需求时，调度器从当前活跃集合（active set）中挑选一名「牺牲者（victim）」，将其占用的全部 KV 物理页释放回显存池，并将该请求重新压回等待队列（waiting queue）。其余在途请求得以继续推进；被回退的请求将在显存容量恢复后被重新准入并重新执行 Prefill。选择**最晚到达（youngest）**或**剩余待完成工作量最大（largest-remaining-work）**的请求作为牺牲者，是一个合理的起始启发式策略。

要获取该项加分，需完成以下三项内容：

1. 构造一个在未实现 Retraction 时能够稳定触发引擎解码期 OOM 的测试工作负载。
2. 实现 Retraction 机制，并证明同一工作负载能够顺利全部完成。
3. 在报告中说明你的牺牲者选择策略（victim-selection policy）以及对各类边界情况的处理方式（例如：正处于半途中的 Chunked Prefill 请求、被借用并加锁的缓存前缀页等）。

报告中需附上**未实现前的失败基线**与**实现 Retraction 后的成功运行**两张终端截图。

---

## 运行命令（Running）

```bash
# Milestone-2 基线（用于性能对比）
python -m miniengine --model Qwen/Qwen3-8B --mode paged --mem-fraction-static 0.85 --page-size 32

# Milestone-3（Part A + Part B；Part B 默认开启）
python -m miniengine --model Qwen/Qwen3-8B --mode paged --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512
```

---

## 交付物清单（Deliverables）

### 必选服务端 CLI 参数

| 参数标志 | 说明 |
| :--- | :--- |
| `--prefill-chunk-size N` | 单步 Prefill 的 Token 预算上限（`0` 表示禁用分块）。 |
| `--disable-radix-cache` | 禁用前缀缓存（默认开启）。 |

### 实验报告（提交 PDF 至 Gradescope）

所有基准测试均需在 **NVIDIA L4 GPU** 上使用 **`Qwen/Qwen3-8B`** 运行，以确保不同提交之间的测量结果具有可比性。请为下列第 1–9 项附上终端截图并整理数据对比表格：

**Part A — 分块预填充（Chunked Prefill）**

1. 展示一组在 `--prefill-chunk-size 0` 下发生 OOM、而在分块配置下成功完成的 `bench_serving` 运行对比，同时呈现服务端错误日志与客户端最终状态。
2. 对比 `--prefill-chunk-size 0` 与分块配置下的 `bench_accuracy` MMLU 精度，确认准确率处于噪声波动范围内。
3. 在 `conc = 1 / 4 / 16` 并发下运行 `bench_serving` 默认负载，对比 `--prefill-chunk-size 0` 与分块配置下的 TTFT p50/p99、TPOT p50/p99 与生成吞吐量，确认无性能回归。

**Part B — Radix 前缀缓存（Radix Prefix Cache）**

4. 在固定配置下运行 `bench_cache.py --workload shared`（例如 10 组 × 10 题、`--shared-prefix-len 2000`、`--concurrency 4`），对比开启缓存与 `--disable-radix-cache`。汇报墙钟时间、吞吐量、TTFT p50/p99 与命中率。**必须达成至少 2× 吞吐提升与至少 2× TTFT 降低。**
5. 在开启缓存条件下，对 `bench_cache.py --workload shared` 扫描 `--shared-prefix-len` ∈ {200, 500, 2000, 4000}，展示加速比随前缀长度增大的扩展趋势。
6. 运行 `bench_cache.py --workload multiturn` 对比开启与关闭缓存，包含逐轮明细（per-turn breakdown）。**在足够长的多轮对话配置下，跨轮次聚合达成至少 50% 吞吐提升与至少 50% TTFT 降低。**
7. 在 `conc = 1 / 4 / 16` 并发下运行 `bench_serving` 默认负载，对比 `--disable-radix-cache` 与默认开启状态，确认结果在噪声范围内持平。

**Bonus — 解码期抢占回退（Retraction，选做）**

8. 默认设置（无 Retraction）下触发解码期 OOM 的工作负载运行截图。
9. 实现 Retraction 后同一工作负载顺利完赛的截图与设计说明。
