本精学指南结合 **Stanford CS349D Lecture 13（PA Meeting 2）** 与 **MiniEngine Milestone 3** 的真实代码路径（`engine.py`、`scheduler.py`、`kv_memory_pool.py`、`model.py`、`radix_cache.py`、`server.py`），逐层拆解 **Chunked Prefill 激活显存数学模型**、**页对齐 Radix Tree 与并发防驱逐状态机**，以及 **Decode Retraction 抢占回退的零泄漏页回收协议**。

## 1. 系统演化定位与核心瓶颈地图

在 Milestone 2 中，我们构建了静态预分配的 `KVMemoryPool` 与无填充打包预填充（Packed Varlen Prefill），消除了动态拷贝并跑通了 `torch.compile` / CUDA Graph。但在 **NVIDIA L4 (24 GB VRAM)** 上部署 **`Qwen/Qwen3-8B`** 时，M2 引擎仍暴露出三大阻塞生产化的系统级死穴：

1. **Prefill 激活显存爆炸与 Decode 停顿（Sarathi-Serve 问题）**：M2 在单步前向中将所有准入请求的完整提示词展平为 `(1, T)` 送入模型。长提示词与高并发叠加时，SwiGLU 中间层与 FP32 RMSNorm 临时张量瞬间突破 L4 仅剩的约 3.6 GB 激活余量导致 **CUDA OOM**；即便未 OOM，超长 Prefill 也会阻塞正在进行的 Decode 步数百毫秒。
2. **跨请求重叠前缀的重复算力浪费（SGLang RadixAttention 问题）**：在 RAG（长检索文档 + 不同提问）、Few-Shot（共享示例块）和多轮对话（每轮重传历史与上一轮回复）中，80%–95% 的前缀 Token 完全相同，M2 却对每个请求从零重算一遍 Prefill。
3. **Decode 阶段不可预测的渐进式 OOM**：请求在 Decode 阶段每跨过 32 个 Token 就会按需申请新页。当多个长生成请求并发推进、耗尽空闲页与可驱逐缓存页时，`KVMemoryPool.allocate(1)` 失败将直接杀死进程。

```text
                ┌─────────────────────────────────────────────────────────────┐
                │            Milestone 3 在 MiniEngine 中的协同闭环            │
                └─────────────────────────────────────────────────────────────┘
请求到达 ──▶ RadixCache.match_prefix(input_ids)
                │  命中页对齐前缀 [0, matched_tokens)
                ▼
         inc_lock_ref(last_node) ──▶ 锁定借用页，防止执行期被 LRU 驱逐
                │
                ▼
         Chunked Prefill 循环 (每次最多推进 --prefill-chunk-size 个未命中 Token)
                │  Chunk 1..k: 读取 [缓存前缀 + 已算分块] 的 KV，仅向新槽位写入并推进游标
                │  若池空闲页不足 ──▶ KVMemoryPool.allocate() 自动触发 radix_cache.evict()
                ▼
         Paged Batched Decode (每步 +1 token；若池+可驱逐页全耗尽 ──▶ Retraction 抢占回退)
                │
                ▼
请求完成 ──▶ dec_lock_ref(last_node) ──▶ insert_and_return(input_ids + output_ids, page_table)
                                              └── 释放冗余重复页 redundant_pages 回池
```

---

## 2. Part A 深度推导：Chunked Prefill 激活显存数学与跨块注意力机制

### 2.1 为什么未分块 Packed Prefill 会在 L4 上击穿显存？

先核定 `Qwen/Qwen3-8B` 在 **NVIDIA L4 (24 GB)** 上启用 `--mem-fraction-static 0.85 --page-size 32` 时的静态显存切分（对应 `engine.py` 中的 `_compute_kv_pool_bytes`）：

- **模型结构参数**：层数 $L = 36$，隐藏维 $H = 4096$，SwiGLU 中间维 $d_{\text{inter}} = 12288$，$H_q = 32$，$H_{kv} = 8$（GQA 4:1），$d_h = 128$，词表 $V = 151936$，精度 BF16（2 Bytes）。
- **静态权重与 KV 池**：8.19B 参数 BF16 权重占约 $16.4\text{ GB}$；`0.85 × 24 GB ≈ 20.4 GB` 扣除权重后留给 `KVMemoryPool` 约 $4.0\text{ GB}$。单 Token 全层 KV 体积为 $2 \times 36 \times 8 \times 128 \times 2 = 144\text{ KiB}$，`page_size=32` 时每页 $4.5\text{ MiB}$，全池约 $847$ 页（扣去 `SCRATCH_PAGE = 0` 后剩 **846 个可用页 ≈ 27,072 tokens**）。
- **激活显存红线**：24 GB 总显存减去 20.4 GB 静态分配，仅余 **~3.6 GB**，且其中还必须扣除 PyTorch CUDA 上下文、FlashInfer 工作区（默认 `128 MB`）与 CUDA 缓存分配器碎片，实际可供单步前向瞬时激活张量使用的安全余量通常只有 **~2.5–3.0 GB**。

现在考察 `miniengine/model.py` 在未分块（`--prefill-chunk-size 0`）时，一次打包 $T = \sum_{i} L_i$ 个 Token 的峰值瞬时激活占用：

<div class="formula-card" markdown="1">
<div class="box-label">Qwen3-8B 单步 Packed Prefill 峰值激活显存推导</div>

即使 FlashInfer / FlashAttention 内核将注意力本身的空间复杂度从 $O(H_q T^2)$ 压缩到 $O(T)$，Transformer 块内的线性投影、归一化与门控激活仍严格随 $T$ 线性膨胀：

1. **SwiGLU MLP 中间张量（`MLP.forward`）**：执行 `self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))` 时，在完成逐元素乘之前，`gate`、`up`、`F.silu(gate)` 与乘积结果四个形状为 $(T, d_{\text{inter}}) = (T, 12288)$ 的 BF16 张量必须同时存活：
   $$\text{Bytes}_{\text{MLP}}(T) = 4 \times T \times 12288 \times 2\text{ B} = 98{,}304\,T\text{ B} = 96\,T\text{ KiB}$$
2. **Attention 投影与 FP32 `RMSNorm`（`Attention.forward`）**：`q` 形状为 $(1, 32, T, 128)$（即 $T \times 4096$）。`q_norm(q)` 内部执行 `x.to(torch.float32)` 以避免 BF16 平方均值精度坍塌，瞬间分配 FP32 张量；叠加 `apply_rotary_emb` 中 `_rotate_half` 的切分拼接临时张量及 `q_v = q[0].transpose(0, 1).contiguous()`：
   $$\text{Bytes}_{\text{Attn-tmp}}(T) \approx (4 + 2 + 2) \times T \times 4096 \times 2\text{ B} \approx 64\,T\text{ KiB}$$
3. **残差流与隐藏状态**：`residual` 与 `hidden`（含 `input_layernorm` FP32 升维）再占约 $32\,T\text{ KiB}$。

当并发 16 个长度为 4096 的提示词同时打包前向（或单条超长上下文叠加多并发），总 Token 数 $T = 65{,}536$（注意：由于总 KV 池上限约 27K tokens，真实触发时通常是多条 4K–8K 提示词如 4 × 6000 = 24,000 tokens，或调大 `--mem-fraction-static` / 减少池配额后提高 $T$）：
- 仅当 $T = 32{,}768$ 时，上述瞬时激活已高达 $\approx (96 + 64 + 32)\text{ KiB} \times 32{,}768 \approx \mathbf{6.0\text{ GiB}}$（若 $T = 65{,}536$ 则翻倍至 **12.0 GiB**），远远击穿 L4 约 3.0 GB 的激活余量，直接触发 `torch.OutOfMemoryError: CUDA out of memory`！
- 启用 `--prefill-chunk-size 512` 将每步上界锁死在 $T \le C = 512$ 后，MLP 峰值从数 GB 骤降至 $96\text{ KiB} \times 512 = \mathbf{48\text{ MiB}}$，全步峰值激活控制在 **< 200 MB**，**彻底与 Prompt 总长 $L$ 及并发数解耦**。

</div>

### 2.2 跨块注意力与页表协作：Chunk 2 到底读取了哪些 KV 页？

实现 Chunked Prefill 绝不是把提示词简单切片后各自独立做 `prefill`——第 2 块（Chunk 2）的 Query 必须能够关注到 **已命中缓存的前缀 + 第 1 块（Chunk 1）+ 第 2 块自身** 的全部 Key/Value！

假设某请求有 $L = 1024$ 个提示词 Token，通过 RadixCache 命中了前 `matched_tokens = 256`（即 `page_size = 32` 下的前 8 个物理页 `P0..P7`），当前设置 `--prefill-chunk-size 512`：

```text
Prompt Token 范围:  [0 .......... 255] [256 ................. 767] [768 ........ 1023]
                    |<─ Radix 命中 ─>| |<─────── Chunk 1 ───────>| |<─── Chunk 2 ───>|
物理页分配时机:     借用树中 P0..P7     Chunk 1 前申请 P8..P23        Chunk 2 前申请 P24..P31
                    (已写入有效 KV)     (本步写入 512 个新 KV 槽)     (本步写入 256 个新 KV 槽)

──▶ 执行 Chunk 1 (offset=256, chunk_len=512):
    • input_ids    = req.input_ids[256 : 768]          (q_len = 512)
    • position_ids = [256, 257, ..., 767]              (绝不能从 0 开始！)
    • 写入位置     = slot 256 .. 767 (位于 P8 .. P23)
    • 注意力读取   = P0..P23 全部 768 个 KV (kv_len = 768 > q_len = 512)
    • 因果掩码     = 右下对齐 causal=True (query i 在全局位置 256+i，可见 keys 0..256+i)
    • 采样决策     = offset + chunk_len (768) < 1024 ──▶ 不进 logits_indices，不采样！

──▶ 执行 Chunk 2 (offset=768, chunk_len=256):
    • input_ids    = req.input_ids[768 : 1024]         (q_len = 256)
    • position_ids = [768, 769, ..., 1023]
    • 写入位置     = slot 768 .. 1023 (位于 P24 .. P31)
    • 注意力读取   = P0..P31 全部 1024 个 KV (kv_len = 1024 > q_len = 256)
    • 采样决策     = offset + chunk_len == 1024 ──▶ 末位入 logits_indices，采样首 Token！
```

<div class="callout" markdown="1">
<strong>工程实现关键：`FlashInfer` 与 `flash_attn_varlen_func` 的不对称 Q/K 元数据对齐</strong>

在 M2 的 `_fi_kwargs_prefill` 与 `_fa_kwargs_prefill` 中，`q_len` 与 `kv_len` 均等于 `len(r.input_ids)`，而在 M3 中必须严格区分 **`q_len = chunk_len`** 与 **`kv_len = prefill_offset + chunk_len`**：
1. **RoPE 坐标与 KV 写入坐标**：`position_ids` 与 FlashInfer `append_paged_kv_cache` 的 `positions` 参数都必须取全局偏移 `range(offset, offset + chunk_len)`，而非 `range(chunk_len)`；`flash_attn` 路径的 `slot_mapping` 同样按全局偏移 `pos` 计算 `page_table[pos // ps] * ps + pos % ps`。
2. **KV 读表范围**：`kv_indptr` / `kv_indices` / `kv_last_page_len`（及 `cu_seqlens_k` / `block_table`）必须描述从 `0` 到 `kv_len = offset + chunk_len` 的**完整已填充页前缀**，即使前 `offset` 个 Token 的 KV 并非本步写入。
3. **右下角因果对齐（Bottom-Right Causal Alignment）**：当 `causal=True` 且 $L_q < L_k$ 时，FlashInfer `BatchPrefillWithPagedKVCacheWrapper` 与 `flash_attn_varlen_func` 默认将 Query 矩阵的最后一行对齐 Key 矩阵的最后一行（即第 $i$ 个 Query 对齐全局第 $L_k - L_q + i = \text{offset} + i$ 个 Key），恰好与自回归前缀因果语义严丝合缝。
4. **调度器按 Chunk 预算切分**：调度器在同一 `step()` 内维护剩余预算 `budget = prefill_chunk_size`。若上一条处于半途 Prefill 的请求消耗了 300 预算，下一条等待请求可以紧接着切出 `min(remaining, budget - 300)` 个 Token 拼进**同一个 packed batch**，或者先优先推进尚未完成 Prefill 的在途请求（注意：**按块准入新页时只需 `pool.pages_needed(offset + chunk_len) - len(page_table)` 个增量页**，这正是文档所说的“显存压力兜底机制”）。

</div>

### 2.3 `--prefill-chunk-size` 的定量权衡分析

为什么报告要求明确论证 `chunk_size` 的选型逻辑？因为分块大小在两个相反方向上存在刚性代价：

| `chunk_size` 取值区间 | 激活显存峰值 | Kernel 启动与调度开销 | KV Cache 重复读取放大（Prefix Re-read） | 对并发 Decode 的 TPOT 影响 |
| :--- | :--- | :--- | :--- | :--- |
| **过小（如 `64` / `128`）** | 极低（< 50 MB） | 长序列被切分为 30–60 步，Python 元数据构造与 FlashInfer `plan()` 次数暴增 | **严重放大**：第 $k$ 块需重读前 $(k-1)C$ 个 KV；总 KV 读量从 $O(L)$ 恶化为 $\sum_{k=1}^{L/C} kC \approx \frac{L^2}{2C}$ | 步间切片极细，Decode 响应极平滑，但端到端 TTFT 显著劣化 |
| **甜点区（如 `512` / `1024`）** | 安全可控（~150–350 MB，远低于 L4 3 GB 红线） | 4K prompt 仅切 4–8 块，启动开销可忽略 | KV 重读倍率有限，与 M2 不分块吞吐、TTFT 持平（噪声内） | 单步时长可控，兼顾 TTFT 与高并发公平性 |
| **过大（如 `4096+` 或 `0`）** | 随高并发 $T$ 线性飙升至数 GB，触发 **CUDA OOM** | 最小 | 无重复读取（1 次算完） | 单步 Prefill 独占 GPU 数百毫秒，引发在途 Decode 严重卡顿（TPOT p99 飙升） |

---

## 3. Part B 深度解析：页对齐 Radix Tree 与并发防驱逐状态机

### 3.1 为什么必须强制“页对齐”？半页共享的硬件级灾难

在 SGLang 原始论文的抽象模型中，Radix Tree 的边可以是任意长度的 Token 序列。但在 `miniengine` 的 `KVMemoryPool`（以及 `FlashInfer` / `flash_attn` 分页内核）中，`radix_cache.py` 强制要求一条铁律：

$$\text{len}(\text{node.key}) \bmod \text{page\_size} == 0, \qquad \text{len}(\text{node.pages}) == \frac{\text{len}(\text{node.key})}{\text{page\_size}}$$

原因在于物理页的**显存布局与写入寻址机制**：
假设 `page_size = 32`，请求 A 的提示词长 50 个 Token，填满整页 `P5`（Token 0–31）和半页 `P9`（Token 32–49，剩余 12 个空槽位）。如果允许请求 B 共享半满的 `P9`：
1. **写写竞争与静默覆写（Silent Data Corruption）**：当请求 B 在第 50 个位置之后分叉出不同的文本，或进入 Decode 阶段追加新 Token 时，它在内核边界算出的写入槽位是 `slot = P9 * 32 + 50 % 32`。与此同时，请求 A 也在向同一个 `P9` 的第 18 号槽位写入它的生成 Token！两者的 `append_paged_kv_cache` / `index_copy_` 会直接在 HBM 上互相覆盖对方的 K/V 向量，模型输出瞬间崩坏却**没有任何异常抛出**。
2. **元数据与池回收语义冲突**：`KVMemoryPool.free()` 只能以整页为单位回收，`FlashInfer` 的 `kv_last_page_len` 也假定每条序列独占尾页的写入尾巴。因此，**匹配（`match_prefix`）与插入（`insert_and_return`）均只处理完整页块**：请求尾部不足 `page_size` 的余数（`len(tokens) % page_size`）永远保留在请求自己的私有页中重新计算（最多只重算 31 个 Token，代价微乎其微）。

### 3.2 页对齐节点分裂（Node Split）与引用计数锁（Lock Ref）图解

为实现 $O(\text{匹配页数})$ 的快速查找与零拷贝子树分裂，建议采用**按整页（`tuple(tokens[i : i + page_size])`）或首 Token 索引**的字典组织 `node.children`（由于节点边长恒为 `page_size` 的整数倍，每次比较至少匹配一整页，若在内部页边界分叉，则沿着整页对齐位置把节点一分为二）。

下面追踪一个完整的分裂与加锁场景（设 `page_size = 32`）：

```text
[状态 1] 请求 R1 完成（共 96 tokens，占物理页 [P5, P9, P12]），插入 RadixCache：
  root
   └── Node A: key=[t0..t63] (64 tok), pages=[P5, P9], ref_count=0, last_access=10.1
         (注：假设 R1 又与某早先请求共享或直接一整段 96 tok 形成单节点 [P5, P9, P12])
  设初始树中已有 Node A: key=[t0..t95], pages=[P5, P9, P12], ref_count=0, last_access=10.1

[状态 2] 请求 R2 到达，prompt 为 [t0..t63, t64'..t80']（与 R1 共享前 64 tokens = 2 页！）：
  1. match_prefix 发现 R2 在第 2 页末尾（offset=64）与 Node A 分叉！
  2. 为保护正在读取或即将借用前缀的指针一致性，匹配过程可先对节点或将 Node A 在 offset=64 处分裂：
     (注：若在 match_prefix 时分裂，或在 insert 时分裂——如果在 match_prefix 时即按 page 边界分裂，
      match_prefix 就能直接返回精确的 last_node = Node A1，使 inc_lock_ref 只锁前 2 页而无需锁住第 3 页 P12！)

  root
   └── Node A1: key=[t0..t63],  pages=[P5, P9], ref_count=1  ◀── R2 调用 inc_lock_ref(A1) 锁定！
         └── Node A2: key=[t64..t95], pages=[P12], ref_count=0, last_access=10.1  (叶子，可被 LRU 驱逐！)

[状态 3] 此时 KV 池空闲页耗尽，需要驱逐 1 页 (evict(1))：
  • 检查叶子节点：只有 Node A2 是叶子且 ref_count == 0 ──▶ 驱逐 Node A2，释放 P12 回 pool.free()！
  • 检查 Node A1：现在 A1 变成了叶子，但 A1.ref_count == 1 > 0 ──▶ 受 R2 保护，绝不驱逐！

[状态 4] 请求 R2 完成（生成了 40 tokens，总长 136 tokens，对齐前缀 128 tokens = 4 页 [P5, P9, P21, P22]）：
  1. R2 调用 dec_lock_ref(Node A1) ──▶ A1.ref_count 降为 0，并刷新 A1.last_access = now。
  2. R2 调用 insert_and_return(tokens[:128], page_table[:4])：
     • 前 64 tokens 命中 Node A1 ──▶ 树中已有 [P5, P9]（注意：P5, P9 本就是 R2 借来的页，不是重复新页！）。
     • 若有并发请求 R3 期间提前插入了同路径但用了物理页 [P30, P31]，则 R2 插入时会保留树中原页，
       将自己新算的多余物理页放进 redundant_pages 返回给调度器释放，防止页泄漏！
     • 剩余 [t64'..t127'] 创建新子节点 Node B: pages=[P21, P22], ref_count=0。
```

<div class="callout" markdown="1">
<strong>极其关键的工程细节：为什么 `match_prefix` 遇节点中部失配时应触发分裂，以及为什么借用页不能进 `redundant_pages`？</strong>

1. **在 `match_prefix` 阶段分裂节点（SGLang 标准做法）**：设节点边长为 4 页（128 tokens），新请求 R2 仅匹配前 2 页（64 tokens）。如果在 `match_prefix` 中顺手将节点分裂为「前 2 页父节点 A1 + 后 2 页子节点 A2」，`last_node` 就能精确指向 A1。这样 `inc_lock_ref(A1)` 只锁定 A1（和 root），**未命中的后 2 页子节点 A2 依然保持 `ref_count == 0`，随时可以被 LRU 驱逐**！如果不分裂而直接锁原节点，就会白白锁死 2 个根本没被借用的物理页。
2. **借用页 vs 重复新页的区分**：在调度器执行 `insert_and_return(aligned_tokens, req_pages)` 时，R2 的 `page_table` 中前 `matched_pages_count` 个页本来就是从树中借来的（即 `P5 == P5`）。只有当 **`tree_page != caller_page`**（说明并发请求在 R2 运行期间抢先插入了同一前缀的其他物理页，而 R2 自己当时未命中并新分配了页）时，才应把 `caller_page` 加入 `redundant_pages` 并调用 `pool.free()`。**绝不能把借来的原树页（`tree_page == caller_page`）当成冗余页释放，否则树和在途请求持有的物理页会被直接双释破坏！**

</div>

### 3.3 `KVMemoryPool.allocate()` 与 `evict()` 的驱逐闭环

在 Milestone 2 中，`KVMemoryPool` 拥有所有空闲页链表 `_free`；到了 Milestone 3，池中页面分为三类互不相交的集合：
1. **`SCRATCH_PAGE = 0`**：1 页，永不分配。
2. **空闲页（`pool._free`）**：立即可分配。
3. **在途请求独占页 + RadixCache 缓存页**：其中 RadixCache 中 `ref_count == 0` 的子树页面属于**可驱逐页（`num_evictable`）**。

因此，在 `KVMemoryPool.allocate(num_pages)` 中必须接入按需驱逐逻辑（注意避免循环导入，可在 `KVMemoryPool` 上保存可选回调或 `self.radix_cache` 引用）：
1. 若 `len(self._free) < num_pages`，先计算缺口 `deficit = num_pages - len(self._free)`。
2. 若绑定了 `radix_cache`，调用 `radix_cache.evict(deficit)`——`evict` 从最小堆（按 `last_access` 排序的所有**叶节点且 `ref_count == 0`**）逐个摘除节点并调用 `pool.free(node.pages)`；当某个父节点的所有子节点都被摘光且自身 `ref_count == 0` 且不是 `root` 时，**将该父节点压入堆中继续向上级联驱逐**，直至累计释放 $\ge \text{deficit}$ 页或堆空为止。
3. 驱逐完成后再次检查 `len(self._free) < num_pages`，若仍不足则抛出 `RuntimeError`（在实现了 Bonus Retraction 时，由调度器捕获该信号触发抢占回退）。

---

## 4. Bonus 深度解析：Decode Retraction 抢占回退协议

### 4.1 为什么开启了 Chunked Prefill + RadixCache 仍会 Decode OOM？

准入控制时，我们只能检查新请求**当前 Prompt 所需的页数**（或单个 Chunk 的增量页数）是否满足 `pool.num_free + radix_cache.num_evictable_pages() >= needed`。然而一个请求在 `Decode` 阶段可能生成 10 个 Token，也可能生成 2048 个 Token（增耗 64 页）。假设同时有 16 个请求在 `running` 集合中并发 Decode，起初池中还有余量，但随着它们逐一跨越 32-token 页边界触发 `s.page_table.extend(pool.allocate(1))`，所有空闲页与可驱逐缓存页最终都会被耗尽。

### 4.2 牺牲者选择策略（Victim Selection Policy）

当 `Decode`（或某个 `Chunked Prefill` 分块）因池耗尽无法分配新页时，需要在 `running` 队列中挑选牺牲者：

| 策略 | 挑选规则 | 优缺点与工程评价 |
| :--- | :--- | :--- |
| **FIFO（最老请求）** | 驱逐最早进入 `running` 的请求 | **最差**：老请求已消耗大量 Prefill 与 Decode 算力且最接近完成，回退它会导致最大算力浪费与极端的尾延迟饿死 |
| **LIFO / Youngest（最晚到达）** | 优先驱逐刚加入 `running` 的最新请求（特别是尚处于半途 Chunked Prefill 阶段、尚未产出首 Token 的请求） | **推荐默认策略**：① 损失的已计算步数最少；② 未产出首 Token 时重算无需重构历史输出；③ 天然符合后进先出抢占直觉 |
| **Largest Remaining Work** | 估算 `max_new_tokens - num_output_tokens` 最大者 | 在输出长度差异极大的负载上收益明显，但需注意防止同一请求被反复回退导致饥饿 |

### 4.3 零泄漏、零双释与输出一致性的回退状态机

抢占回退最容易写出的致命 Bug 是：**把借用的 RadixCache 前缀页也传给了 `pool.free()`，或者丢弃了已经流式发给客户端的 `output_ids`**。标准回退步骤必须严格遵循以下顺序：

1. **解除前缀锁，绝不释放借用页**：
   设牺牲者 `victim` 借用了 `matched_pages_count = victim.cache_hit_tokens // page_size` 个缓存页（对应 `state.cache_last_node`）。回退时必须调用 `radix_cache.dec_lock_ref(state.cache_last_node)` 解除锁定，然后**仅切片释放请求私有分配的后半段页面**：
   ```python
   private_pages = state.page_table[matched_pages_count:]
   pool.free(private_pages)
   ```
   借用的前 `matched_pages_count` 页仍由 RadixTree 合法持有——如果内存依然吃紧，后续 `pool.allocate()` 触发的 `evict()` 会自然地按 LRU 把它们安全释放，绝对不会发生双释（Double Free）或破坏其他正在共享同前缀的请求！
2. **保留已流式输出的上下文连续性**：
   如果 `victim` 已经向客户端流式发送了 $g \ge 1$ 个 Token（即 `len(victim.output_ids) == g`），当它稍后重新准入调度时，**必须将 `victim.input_ids + victim.output_ids` 作为完整提示词重新 Prefill**（并更新已处理游标，采样第 $g+1$ 个 Token），而不能从原始 `input_ids` 重新采样（否则客户端前半句与后半句语义断裂）。若 `victim` 尚处于 Chunked Prefill 半途（`len(output_ids) == 0`），只需重置其 `prefill_offset = 0`、`cache_hit_tokens = 0` 并清理 `_paged_state`。
3. **重入队列防抖**：将 `victim` 置回 `RequestStatus.WAITING` 并重新放入 `waiting` 队列（建议 `appendleft` 保证相对公平性，但在极端高压下可在 `step()` 准入前检查自由+可驱逐页至少留有安全余量，避免刚回退又立刻被同一批重准入引发 **Livelock 活锁抖动**）。

---

## 5. 实战推导与参考代码自测（含完整 `RadixCache` 核心逻辑）

{% details 自测练习 1：写出页对齐 `RadixCache` 的核心参考实现（`match_prefix`、节点分裂、`insert_and_return`、`evict`） %}

**参考实现与不变量剖析：**
为了清晰且无 Bug 地通过全部并发与驱逐边界测试，下面给出一套可直接嵌入 `miniengine/radix_cache.py` 骨架的参考实现（采用**每条边存储一个或多个完整页、以首页 Token 元组或单页块组织子节点**的简洁写法；此处展示以 `tuple(tokens[start : start + page_size])` 为边键键控或支持多页边分裂的通用 Radix 树逻辑）：

```python
import heapq
import time

class RadixCache:
    def __init__(self, pool: "KVMemoryPool") -> None:
        self.pool = pool
        self.page_size = pool.page_size
        self.root = RadixNode()
        self.metrics = CacheMetrics()
        self._num_cached_pages = 0

    @property
    def num_cached_pages(self) -> int:
        return self._num_cached_pages

    def num_evictable_pages(self) -> int:
        total = 0
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            if node.ref_count == 0:
                total += len(node.pages)
                stack.extend(node.children.values())
        return total

    def _split_node(self, node: RadixNode, split_tok: int) -> RadixNode:
        """在页对齐偏移 split_tok 处将 node 拆分为 [parent_prefix -> child_suffix]。"""
        assert 0 < split_tok < len(node.key)
        assert split_tok % self.page_size == 0
        split_pg = split_tok // self.page_size

        new_child = RadixNode()
        new_child.key = node.key[split_tok:]
        new_child.pages = node.pages[split_pg:]
        new_child.children = node.children
        new_child.ref_count = node.ref_count
        new_child.last_access = node.last_access
        new_child.parent = node
        for c in new_child.children.values():
            c.parent = new_child

        node.key = node.key[:split_tok]
        node.pages = node.pages[:split_pg]
        first_page_key = tuple(new_child.key[:self.page_size])
        node.children = {first_page_key: new_child}
        return node

    def _common_aligned_len(self, a: list[int], b: list[int], start_b: int) -> int:
        """返回从 page_size 粒度的最长公共前缀 Token 数。"""
        ps = self.page_size
        max_pages = min(len(a), len(b) - start_b) // ps
        matched_pages = 0
        for p in range(max_pages):
            off_a = p * ps
            off_b = start_b + p * ps
            if a[off_a : off_a + ps] != b[off_b : off_b + ps]:
                break
            matched_pages += 1
        return matched_pages * ps

    def match_prefix(self, tokens: list[int]) -> MatchResult:
        ps = self.page_size
        aligned_len = (len(tokens) // ps) * ps
        self.metrics.total_lookups += 1
        self.metrics.total_query_tokens += len(tokens)

        node = self.root
        node.last_access = time.monotonic()
        matched_pages: list[int] = []
        pos = 0

        while pos < aligned_len:
            edge_key = tuple(tokens[pos : pos + ps])
            child = node.children.get(edge_key)
            if child is None:
                break
            common = self._common_aligned_len(child.key, tokens, pos)
            if common < len(child.key):
                # 在节点中部失配：在 common 处分裂，确保 last_node 精确指向已匹配前缀
                child = self._split_node(child, common)
                matched_pages.extend(child.pages)
                pos += common
                node = child
                node.last_access = time.monotonic()
                break
            matched_pages.extend(child.pages)
            pos += common
            node = child
            node.last_access = time.monotonic()

        self.metrics.total_hit_tokens += pos
        return MatchResult(
            matched_pages=matched_pages,
            matched_tokens=pos,
            last_node=node,
        )

    def inc_lock_ref(self, node: RadixNode | None) -> None:
        while node is not None and node is not self.root:
            node.ref_count += 1
            node = node.parent

    def dec_lock_ref(self, node: RadixNode | None) -> None:
        now = time.monotonic()
        while node is not None and node is not self.root:
            assert node.ref_count > 0, "dec_lock_ref underflow!"
            node.ref_count -= 1
            node.last_access = now
            node = node.parent

    def insert_and_return(
        self, tokens: list[int], pages: list[int]
    ) -> tuple[RadixNode, list[int]]:
        ps = self.page_size
        n_pages = min(len(tokens) // ps, len(pages))
        aligned_len = n_pages * ps
        redundant_pages: list[int] = []

        node = self.root
        now = time.monotonic()
        node.last_access = now
        pos = 0

        while pos < aligned_len:
            edge_key = tuple(tokens[pos : pos + ps])
            child = node.children.get(edge_key)
            if child is None:
                new_node = RadixNode()
                new_node.parent = node
                new_node.key = list(tokens[pos:aligned_len])
                new_node.pages = list(pages[pos // ps : n_pages])
                new_node.last_access = now
                node.children[edge_key] = new_node
                added = len(new_node.pages)
                self._num_cached_pages += added
                self.metrics.total_inserted_pages += added
                return new_node, redundant_pages

            common = self._common_aligned_len(child.key, tokens, pos)
            if common < len(child.key):
                child = self._split_node(child, common)

            # 检查这段已存在的公共前缀页是否与 caller 传入的页号不同（并发重复计算）
            start_pg = pos // ps
            end_pg = (pos + common) // ps
            for tree_pg, caller_pg in zip(child.pages, pages[start_pg:end_pg]):
                if caller_pg != tree_pg:
                    redundant_pages.append(caller_pg)

            pos += common
            node = child
            node.last_access = now

        return node, redundant_pages

    def evict(self, n_pages_needed: int) -> int:
        if n_pages_needed <= 0:
            return 0
        # 最小堆：(last_access, tie_breaker_id, node)
        heap: list[tuple[float, int, RadixNode]] = []
        uid = 0

        def _collect_leaves(curr: RadixNode) -> None:
            nonlocal uid
            if not curr.children:
                if curr is not self.root and curr.ref_count == 0:
                    heapq.heappush(heap, (curr.last_access, uid, curr))
                    uid += 1
                return
            for c in curr.children.values():
                _collect_leaves(c)

        _collect_leaves(self.root)
        freed = 0
        while heap and freed < n_pages_needed:
            _ts, _id, leaf = heapq.heappop(heap)
            if leaf.children or leaf.ref_count > 0 or leaf.parent is None:
                continue
            parent = leaf.parent
            edge_key = tuple(leaf.key[:self.page_size])
            parent.children.pop(edge_key, None)

            if leaf.pages:
                self.pool.free(leaf.pages)
                n_freed = len(leaf.pages)
                freed += n_freed
                self._num_cached_pages -= n_freed
                self.metrics.total_evicted_pages += n_freed

            # 若父节点变为无子且未锁定叶子，级联入堆
            if parent is not self.root and not parent.children and parent.ref_count == 0:
                heapq.heappush(heap, (parent.last_access, uid, parent))
                uid += 1

        return freed

    def reset(self) -> None:
        all_pages: list[int] = []
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            all_pages.extend(node.pages)
            stack.extend(node.children.values())
        if all_pages:
            self.pool.free(all_pages)
        self.root = RadixNode()
        self._num_cached_pages = 0
```

**细节核查**：
- `insert_and_return` 中用 `caller_pg != tree_pg` 精确剥离“并发请求重复计算的新页面”与“单请求从缓存树借用的页面”，既防双释又防泄漏。
- 实际接入 `scheduler.py` 时，切记修复 M2 准入循环中未累加 `reserved_pages` 的隐患（同时准入多条请求时，第 $i$ 条的准入判断必须扣除前 $i-1$ 条已预留的页面需求）。

{% enddetails %}

{% details 自测练习 2：为什么 `bench_cache.py --workload multiturn` 想要稳定达成 +50% 吞吐与 +50% TTFT 收益，必须调大 `--turns-per-session` 并控制 `--max-tokens`？ %}

**定量分析：**
查看 `benchmark/bench_cache.py` 的核心逻辑（第 295–355 行与 455–493 行）：
1. **默认参数的限制**：`bench_cache.py` 默认 `--turns-per-session 5`、`--max-tokens 64`，第 0 轮系统提示词仅约 80–110 tokens，用户问题每轮约 10–15 tokens。到第 4 轮结束时，累计上下文只有约 $100 + 4 \times (15 + 64) \approx 416$ tokens。在如此短的序列上，每轮新生成 64 个自回归 Decode 步耗时约 $64 \times 18\text{ ms} \approx 1.15\text{ s}$，而重算 400 tokens 的 Prefill 在 L4 上只需几十毫秒，**Decode 耗时占绝对主导**，Prefill 加速几乎被淹没。
2. **提升累积前缀占比的数学条件**：设总生成 Token 耗时为 $T_D$，未开启缓存时全轮总 Prefill 耗时为 $T_P$。RadixCache 只加速 $T_P$，因此整段吞吐加速比为：
   $$\text{Speedup} = \frac{T_P + T_D}{(1 - \text{hit\_rate}) T_P + T_D}$$
   欲使总吞吐提升 $\ge 50\%$（即 $\text{Speedup} \ge 1.5$），必须让 $T_P$ 占据不可忽视的比重——即增大 `--turns-per-session`（如 `10`–`15` 轮，使第 $k$ 轮需要重复发送的历史呈 $O(M^2)$ 增长）并把 `--max-tokens` 控制在较短范围（如 `32`–`64`，文档第 458 行注释已明确提示：“Lower values shift the bench toward prefill-dominated”），同时保持并发会话总工作集不超过 L4 上 846 页（~27K tokens）的容量上限以避免 LRU 发生驱逐抖动。

{% enddetails %}

{% details 自测练习 3：追踪一次包含共享前缀借用与多轮生成的 Decode Retraction 过程，排查 3 个致命 Bug %}

**场景设定**：`page_size = 32`。请求 R 在准入时通过 `match_prefix` 命中了 512 tokens（借用 RadixCache 的 **16 个页**：`[P10..P25]`，`last_node = N`），接着用 Chunked Prefill 算完了末尾未命中的 100 个 Prompt Token（新申请了 **4 个私有页**：`[P80, P81, P82, P83]`，尾页填满 4 个槽位）。随后 R 进入 Decode，顺利生成了 30 个 Token（共占用第 20 页的 $4 + 30 = 34 > 32$ 槽位，因此跨页又新申请了 **1 个私有页** `P95`），并将这 30 个 Token 实时流式发给了客户端。在第 31 个 Decode Token 尝试跨页申请新页时，KV 池与可驱逐缓存页全部耗尽，触发 Retraction 并选中 R 为牺牲者。

**请排查以下 3 种错误实现分别会导致什么故障？**
1. **错误 A**：直接调用 `pool.free(state.page_table)` 释放全部 21 个页。
   - **后果**：前 16 个页 `[P10..P25]` 仍被 RadixNode `N` 及其祖先持有（甚至正被另一个并发请求 R2 借用读取！）。释放后新请求马上会分配到 `P10` 并覆写内容，造成**跨请求 KV 踩踏与后续双释（Double Free）**，在 `_free` 链表中出现重复页号！
   - **正解**：先调用 `radix_cache.dec_lock_ref(state.cache_last_node)` 解除锁，再仅释放私有页 `pool.free(state.page_table[16:])`（即只释放 5 个私有页 `[P80, P81, P82, P83, P95]`）。
2. **错误 B**：忘记调用 `dec_lock_ref(state.cache_last_node)`。
   - **后果**：节点 `N` 的 `ref_count` 永远无法归零。随着运行时间增长，树中积累大量永久不可驱逐的“僵尸页（Zombie Pages）”，池的有效可用容量不断萎缩，最终导致不可恢复的真 OOM。
3. **错误 C**：重置 R 重新入队等待时，没有保留 `R.output_ids`（或重新准入时只对 `R.input_ids` 做 Prefill）。
   - **后果**：客户端已经收到了前 30 个生成的 Token。如果重入后丢弃 `output_ids`，重新生成的内容可能与前 30 个 Token 语义不连贯（尤其非贪婪采样下必然分叉）；如果保留 `output_ids` 却只对 `input_ids` 做 Prefill，则后续 Decode 的 `position_ids` 与 KV 内容直接缺失这 30 个 Token 的历史上下文！
   - **正解**：重新准入时，将 `full_prompt = R.input_ids + R.output_ids` 送入 Radix 查找与 Chunked Prefill，算出完整 KV 后再从最后一个位置采样第 31 个 Token 接续流式输出。

{% enddetails %}
