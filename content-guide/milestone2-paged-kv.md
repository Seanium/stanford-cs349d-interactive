在 Milestone 1 中，迭代级连续批处理把 Decode 从串行 GEMV 推进到了并行 GEMM，但动态 `torch.cat` + `F.pad` 很快暴露出四大结构性死穴：**高频显存分配碎片、无全局容量上限导致的并发 OOM、每步变化张量地址对 CUDA Graph 的封死、以及串行/填充 Prefill 的算力浪费**。Milestone 2 通过**静态分页显存池（`KVMemoryPool`）+ PagedAttention + 无填充打包 Prefill + 选择性 `torch.compile` + 分桶 CUDA Graph**，一次性打通现代 LLM 推理引擎的内存底座与低开销执行平面。

---

## 学习地图：Milestone 2 在全栈演进中的位置

在开始推导公式与阅读代码前，先明确 Milestone 2 在 CS349D-MiniEngine 四大里程碑中的承上启下作用：

| 演进维度 | Milestone 1 (`batched`) | Milestone 2 (`paged` + `compile` + `cuda-graph`) | 后续里程碑铺垫 (M3 / M4) |
| :--- | :--- | :--- | :--- |
| **KV 存储模型** | 逐请求独立张量，每步 `F.pad` + `torch.cat` | **全局预分配 `KVMemoryPool`**，页主序 `(P, page_size, H_kv, D)`，地址永久固定 | M3 `RadixCache` 直接复用物理页号实现零拷贝前缀共享；M4 HiCache 做页粒度 D2H/H2D 升降级 |
| **Prefill 执行** | 逐条串行 `engine.prefill()` | **无填充打包批量前向 (`paged_batched_prefill`)**，N 条不等长 Prompt 展平为 `(1, T)` | M3 在打包前向上进一步施加 `--prefill-chunk-size` 预算封顶 |
| **Decode 注意力** | 拷贝填充至 `max_cache_len` + 浮点 `attention_mask` | **页表直接寻址**（`flashinfer` 或 `flash_attn_varlen_func`），零拷贝读取离散物理页 | M4 投机解码在验证期复用同一页表并行验证 $K+1$ 个 token |
| **算子发射路径** | 纯 PyTorch Eager 逐算子发射 | **选择性 `torch.compile`**（MLP + 5 类 RMSNorm）+ **分桶 `CudaGraphRunner`** | 消除小批大小下的 CPU Launch 墙，逼近 GPU 硬件带宽/算力极限 |

---

## L4 (24 GB) 上 Qwen3-8B 的精确显存预算推导

从 Milestone 2 开始，全班统一在 **NVIDIA L4 (24 GB VRAM)** 与 **`Qwen/Qwen3-8B`**（BF16 精度）上对标评测。在动手配置 `--mem-fraction-static` 与 `--page-size` 之前，必须先算清楚 24 GB 显存究竟能装下多少个 KV 页。

### 1. 模型结构与单 Token KV 体积

`Qwen/Qwen3-8B` 的关键架构超参数为：
- Transformer 层数：$L = 36$
- Query 注意力头数：$H_q = 32$，KV 注意力头数（GQA 4:1）：$H_{kv} = 8$
- 单头维度：$d_h = 128$（注意：`Qwen3` 系列显式指定 `head_dim=128`，不能用 `hidden_size // num_attention_heads` 替代）
- 数据类型：BF16，单元素占 $b_{\text{elem}} = 2\text{ B}$

每个 token 在**全部 36 层**中需要同时保存 Key 与 Value（因子 $2$），因此单 token 的 KV 显存占用为：

$$
\text{Bytes}_{\text{tok}} = 2 \times L \times H_{kv} \times d_h \times b_{\text{elem}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB}
$$

当 CLI 设置 `--page-size 32` 时，**单个物理页**在全部 36 层中占用的字节数（对应 `KVMemoryPool.from_budget` 中的 `bytes_per_page`）为：

$$
\text{Bytes}_{\text{page}}(P=32) = 32 \times 147{,}456\text{ B} = 4{,}718{,}592\text{ B} = 4.5\text{ MiB}
$$

### 2. `--mem-fraction-static 0.85` 下的页数与 Token 容量

在 `miniengine/engine.py` 中，`Engine.__init__` 先通过 `with torch.device("meta"):` 构建模型骨架并用 `load_weights()` 将权重直接加载到 GPU，随后调用 `_compute_kv_pool_bytes()` 计算剩余可用显存。其三级优先级为：
1. `--kv-pool-gb` 显式覆盖（最高优先级）；
2. `--mem-fraction-static`（官方评测参数）：`static_budget = int(total * mem_fraction_static)`，减去当前已占显存 `used = total - free`（此时恰好等于模型权重与 CUDA 上下文开销）；
3. 默认回退：`free - activation_reserve_gb * 1e9`。

代入 24 GB NVIDIA L4（按工程十进制 `1 GB = 10^9 B` 计，与 `engine.py` 中 `/ 1e9` 一致）与 `--mem-fraction-static 0.85`：

$$
\text{Static Budget} = 24 \times 10^9 \times 0.85 = 20.4 \times 10^9\text{ B} \quad (20.4\text{ GB})
$$

余下的 $24.0 - 20.4 = 3.6\text{ GB}$ 显存被严格预留给**前向激活张量（Packed Prefill 中间态）、FlashInfer 工作区（默认 `128 MB`）以及 CUDA Graph 捕获期私有工作缓冲池（`graph_pool_handle`）**。

`Qwen/Qwen3-8B` 拥有约 $8.19\text{B}$ 参数，BF16 权重占用 $\approx 16.4\text{ GB}$（含少量 CUDA 运行时上下文）。因此分配给 `KVMemoryPool` 的字节预算约为：

$$
\text{Bytes}_{\text{budget}} \approx 20.4\text{ GB} - 16.4\text{ GB} = 4.0\text{ GB} \quad (4.0 \times 10^9\text{ B})
$$

调用 `KVMemoryPool.from_budget()` 计算总物理页数：

$$
\text{num\_pages} = \left\lfloor \frac{4{,}000{,}000{,}000}{4{,}718{,}592} \right\rfloor = 847\text{ 页}
$$

扣除 `SCRATCH_PAGE = 0`（专用于 CUDA Graph 填充写入的保留页），实际可分配给真实请求的物理页数为：

$$
\text{usable\_pages} = 847 - 1 = 846\text{ 页}, \qquad \text{总 Token 容量} = 846 \times 32 = 27{,}072\text{ tokens}
$$

> **工程直觉**：一台 24 GB L4 显卡跑 `Qwen3-8B` 时，整个 KV Cache 池的总容量只有约 **2.7 万 tokens**！在 `--input-len 1024 --output-len 512` 的评测负载下（单请求峰值 1536 tokens = 48 页），池子最多只能同时容纳 $\lfloor 846 / 48 \rfloor = 17$ 条满长请求。这直接解释了为什么 Milestone 1 在 `concurrency=16` 或 `32` 时如果不加全局池上限极其容易 OOM，也为 Milestone 3 的 Chunked Prefill 埋下了伏笔。

### 3. `--page-size` 的内部碎片与页表权衡

| `page_size` | 单页体积（36 层） | 总可用页数（~4.0 GB） | 单请求平均尾部浪费（$\frac{P-1}{2}$ tokens） | 16 并发尾部总浪费 | 内核与页表特征 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`16`** | 2.25 MiB | 1,692 页（有效） | 7.5 tokens (1.05 MiB) | ~120 tokens (~16.9 MiB) | 碎片极小；页表长度翻倍，FlashInfer 解码读页索引变长 |
| **`32`** | 4.50 MiB | 846 页（有效） | 15.5 tokens (2.18 MiB) | ~248 tokens (~34.9 MiB) | **L4 官方推荐甜点**：碎片与页表元数据开销极度均衡 |
| **`128`** | 18.0 MiB | 210 页（有效） | 63.5 tokens (8.93 MiB) | ~1,016 tokens (~142.9 MiB) | 页表极小；但短序列并发下内部碎片急剧放大 |
| **`256`** | 36.0 MiB | 104 页（有效） | 127.5 tokens (17.9 MiB) | ~2,040 tokens (~286.9 MiB) | 兼容标准 `flash_attn` 2.x 二进制包的最小对齐粒度（`page_size % 256 == 0`） |

---

## 物理 KV 显存池、页表与槽位映射图解

### 1. Page-Major NHD 物理布局与逻辑页表映射

在 `miniengine/kv_memory_pool.py` 中，每一层的 K/V 缓存张量均按 **页主序（Page-Major / NHD）** 预分配：

$$
K_l, V_l \in \mathbb{R}^{\text{num\_pages} \times \text{page\_size} \times \text{num\_kv\_heads} \times \text{head\_dim}}
$$

该四维张量在 GPU 显存中自始至终保持同一虚地址。各请求不拥有独立 KV 张量，而是在 `engine._paged_state[req_id]` 中维护轻量级元数据 `_PagedState(page_table: list[int], cache_seq_len: int)`：

```text
逻辑请求视图 (_PagedState)                       物理显存池 KVMemoryPool (Per Layer l)
───────────────────────────                       ──────────────────────────────────────────────────
Req A (len=67, 需 ceil(67/32)=3 页)               shape = (num_pages, page_size=32, H_kv=8, D=128)
  page_table = [ 5, 12, 3 ]                       ┌────────────────────────────────────────────────┐
  logical page 0 (tok 0..31)   ──────────────┐    │ Page 0: SCRATCH_PAGE (Graph 填充槽，永不分配)     │
  logical page 1 (tok 32..63)  ──────────┐   │    ├────────────────────────────────────────────────┤
  logical page 2 (tok 64..66)  ──────┐   │   │    │ Page 1: [空闲]  ∈ self._free                   │
  (下步第 67 位写入 offset = 3)      │   │   │    │ Page 2: [空闲]  ∈ self._free                   │
                                     │   │   │    │ Page 3: [Req A 逻辑页2: tok 64,65,66 | 空 29 槽] │◀─┐
Req B (len=35, 需 ceil(35/32)=2 页)  │   │   └───▶│ Page 4: [空闲]  ∈ self._free                   │  │
  page_table = [ 8, 19 ]             │   │        │ Page 5: [Req A 逻辑页0: tok 0..31 满页]          │  │
  logical page 0 (tok 0..31)   ──────┼───┼───┐    │ ...                                            │  │
  logical page 1 (tok 32..34)  ──┐   │   └───┼───▶│ Page 12:[Req A 逻辑页1: tok 32..63 满页]         │  │
                                 │   └───────┼────┼────────────────────────────────────────────────┘  │
                                 │           └───▶│ Page 8: [Req B 逻辑页0: tok 0..31 满页]             │
                                 └───────────────▶│ Page 19:[Req B 逻辑页1: tok 32..34 | 空 29 槽]      │
                                                  └────────────────────────────────────────────────┘
```

### 2. 全局槽位映射公式（Slot Mapping）

为了在写入新计算出的 K/V 时绕开昂贵的双层循环索引，`model.py`（第 357–362 行）将池张量的前两维 `(num_pages, page_size)` 原地视图展平为全局一维槽位数组：

```python
k_pool.view(-1, self.num_kv_heads, self.head_dim).index_copy_(0, slot_mapping, k_v)
```

对于逻辑位置为 `pos`（$0 \le \text{pos} < \text{seq\_len}$）的任意 token，其在全局展平槽位空间中的唯一物理下标为：

$$
\text{block\_id} = \text{page\_table}\!\left[\left\lfloor \frac{\text{pos}}{\text{page\_size}} \right\rfloor\right], \qquad \text{offset} = \text{pos} \bmod \text{page\_size}
$$

$$
\text{slot} = \text{block\_id} \times \text{page\_size} + \text{offset}
$$

以上图 Req A 为例，当它在 Decode 阶段生成第 67 个 token（`pos = 67`, `page_size = 32`）时：
- `67 // 32 = 2` → 查 `page_table[2] = 3`；
- `67 % 32 = 3` → 物理页内偏移为 3；
- `slot = 3 * 32 + 3 = 99`。`index_copy_` 直接将 `(1, 8, 128)` 的新 K/V 向量精准写入全局第 99 号槽位。

---

## PagedAttention 与无填充打包预填充代码全路径剖析

MiniEngine 在 `engine.py` 与 `model.py` 中同时支持 **`flashinfer`（默认，支持任意 `--page-size`）** 与 **`flash_attn`（标准 2.x 构建要求 `page_size % 256 == 0`）** 两大 PagedAttention 后端。

### 1. 无填充打包批量 Prefill（`paged_batched_prefill`）

假设同一调度步内从 `waiting` 队列准入 3 条 Prompt，长度分别为 $L = [120, 45, 310]$：
1. **一次性展平打包（Zero Padding）**：`engine.py` 第 533–536 行将 3 条序列直接拼接为长度为 $T = 120 + 45 + 310 = 475$ 的一维序列 `input_ids`（形状 `(1, 475)`）和独立从 0 开始计数的 `position_ids`（`[0..119, 0..44, 0..309]`）。相比右填充至 `3 × 310 = 930`，直接省去 **49%** 的 QKV 投影、RoPE、MLP 矩阵乘算力。
2. **因果边界隔离（`cu_seqlens`）**：构造前缀和张量 `cu = [0, 120, 165, 475]`，告知 FlashAttention / FlashInfer 内核在 `[0, 120)`、`[120, 165)`、`[165, 475)` 三个区间内各自独立做因果自注意力，**绝不跨请求发生 Attention 串扰**。
3. **末位 `logits_indices` 裁剪**：`CausalLM.forward`（`model.py` 第 587–594 行）在送入 `lm_head`（权重形状 `(151936, 4096)`）之前，通过 `last_idx = (cu[1:] - 1).long() = [119, 164, 474]` 对 `hidden` 做 `index_select`，仅投影 3 个末尾 token 而非全部 475 个 token，避免长 Prompt 批量 Prefill 时 `logits` 张量（`T × 151936 × 2 B`）吃光激活显存。

### 2. 双后端元数据映射对照表

| 阶段 / 操作 | `flash_attn` 后端（`--attention-backend flash_attn`） | `flashinfer` 后端（默认，`--attention-backend flashinfer`） |
| :--- | :--- | :--- |
| **KV 写入方式** | 先算 1D `slot_mapping`，调用 `k_pool.view(-1, H_kv, D).index_copy_(0, slot_mapping, k_v)` | 传入每 token 的 `(batch_indices, positions)` 与 CSR 页表，调用 `append_paged_kv_cache(..., kv_layout="NHD")` |
| **页表表示格式** | 稠密二维整型矩阵 `block_table`（形状 `(B, max_pages)`，短行填 0/scratch） | 压缩稀疏行 **CSR 格式**：`kv_indptr (B+1,)`、`kv_indices (sum_pages,)`、`kv_last_page_len (B,)` |
| **长度元数据** | `cu_seqlens_q`、`cu_seqlens_k`、`max_seqlen_q`、`max_seqlen_k` | Prefill 用 `qo_indptr` + `causal=True`；Decode 仅传页表 CSR（隐含 `q_len=1`） |
| **调度规划位置** | 无独立规划步骤；每层直接调用 `flash_attn_varlen_func(...)` | 在 `engine.py` 每步前向**之前仅调用一次 `wrapper.plan(...)`**，结果打包进 `FlashInferContext` 跨 36 层复用，每层只调用 `fi_ctx.wrapper.run(...)` |

<div class="callout" markdown="1">
<strong>源码避坑指南：<code>scheduler.py</code> 中的同批准入页数超发陷阱与 <code>SCRATCH_PAGE = 0</code></strong><br/>
1. <strong>同批超发 Bug（<code>scheduler.py</code> 第 204 行）</strong>：检查源码 <code>_step_paged()</code> 的准入 <code>while</code> 循环：<br/>
<code>if pool.num_free &lt; pool.pages_needed(len(req.input_ids)): break</code><br/>
这段代码在循环内<strong>没有扣除本批前面已经加入 <code>to_prefill</code> 的请求所将要消耗的页数</strong>！当空闲页足够单条请求、却不足 <code>sum(pages_needed)</code> 时，进入 <code>paged_batched_prefill</code> 后调用 <code>pool.allocate()</code> 会直接抛出 <code>RuntimeError: KV pool exhausted</code>。工程修复只需在循环外维护累加器 <code>reserved_pages += need</code>，判断条件改为 <code>pool.num_free - reserved_pages &lt; need</code>。<br/>
2. <strong>为什么 <code>KVMemoryPool</code> 强制保留 <code>SCRATCH_PAGE = 0</code>？</strong>：如果 CUDA Graph 填充请求也指向真实页或共用第 0 槽，并行散射会覆写有效上下文；而将 <code>page 0</code> 永久排除在 <code>self._free</code> 之外，使任意填充写入都有安全“垃圾桶”。
</div>

---

## 为什么整模 `torch.compile` 会陷入重编译震荡？

在第三部分 C 中，许多同学第一反应是直接写 `self.model = torch.compile(self.model)`，实测往往不仅没有 10% 加速，反而比 Eager 更慢。原因在于 **TorchDynamo 的 Guard（守卫）机制与动态形状冲突**：

1. **Prefill 与 Decode 形状剧烈跳变**：Prefill 输入形状为 `(1, T_prefill)`（$T$ 每批都在变），Decode 输入形状为 `(1, B)`（$B$ 随请求进出不断变化），而各请求的 KV 长度 `cache_seq_len` 每一步都在 `+1`。若把整个 `CausalLM` 交给 Dynamo，每当 `seq_len` 或 `B` 打破 Guard，编译器就会触发 **Recompilation（重编译）**，甚至超过 `recompile_limit = 8` 后直接静默回退到 Eager 执行。
2. **隐式同步与不可追踪的 C++/CUDA 扩展**：若未启用 `RotaryEmbedding.forward_indexed()`，原版 `forward()` 里的 `int(position_ids.max().item()) + 1` 会强制产生 **Graph Break（图断裂）**；而 `flash_attn_varlen_func` 与 `flashinfer` 内部包含自定义 CUDA 扩展和 Host 侧 `plan()` 调度，Dynamo 无法穿透它们做跨注意力边界融合，反而把整张 36 层计算图切碎成上百个碎片子图。

### 正确的选择性编译策略（`engine.py` 第 205–220 行）

MiniEngine 选择对**无分支、算子密集、且适合 Triton 逐元素融合**的局部子模块施加逐层 `torch.compile(..., dynamic=True)`：

```python
for layer in self.model.model.layers:
    layer.mlp = torch.compile(layer.mlp, dynamic=True)
    layer.input_layernorm = torch.compile(layer.input_layernorm, dynamic=True)
    layer.post_attention_layernorm = torch.compile(layer.post_attention_layernorm, dynamic=True)
    layer.self_attn.q_norm = torch.compile(layer.self_attn.q_norm, dynamic=True)
    layer.self_attn.k_norm = torch.compile(layer.self_attn.k_norm, dynamic=True)
```

同时，在 FlashAttention 元数据构造函数（`_fa_kwargs_prefill` 与 `_fa_kwargs_decode`）中刻意将 `max_seqlen_k` 钉死为常量 `self.max_position`（而非 `max(cache_lens)`），防止注意力周边逻辑因最大长度变化而被重追踪。

**这一刀切下去融合了什么？**
- **`RMSNorm` 融合**：Eager 模式下，`x.to(float32) -> pow(2) -> mean -> + eps -> rsqrt -> to(bf16) -> * weight` 要发射 6–7 个微小的内存密集型 Kernel，反复读写 HBM；Inductor 将其融合为**单个 Triton Kernel**，中间全部留在片上寄存器/SRAM，显存读写次数从十余次降为 **1 读 1 写**。
- **`SwiGLU MLP` 融合**：把 `F.silu(gate) * up`（包含 sigmoid、乘法、再乘法）融合进单个算子，显著减少激活张量在 HBM 上的往返次数与 CPU Kernel 发射次数。

---

## 为什么手动 CUDA Graph 必须固定显存地址与分桶形状？

即使 `torch.compile` 融合了 MLP 与 RMSNorm，在低/中并发 Decode（例如 `B = 1..16`）下，CPU 仍需为 36 层逐一执行 Python 调度与发射约 300–400 次 CUDA Kernel。每次 `cudaLaunchKernel` 耗时约 **5–15 μs**，单步 Decode 的纯 CPU 发射开销高达 **2–5 ms**——而 L4 GPU 实际计算一个 Decode step 可能只需 1–2 ms，GPU 在大量时间里都在等待 CPU 喂下一条指令。

**CUDA Graph** 的本质是：**首次预热时由 CUDA 驱动记录下整张 36 层前向图中所有 GPU Kernel 的启动参数、网格维度以及它们所读写的显存虚拟指针；后续运行时只需 CPU 发射 1 次 `cudaGraphLaunch`，GPU 即可在内部零停顿连续执行完所有数百个 Kernel**。

正因为图在录制时把**设备虚拟地址（Device Pointer）**与**张量维度（Grid/Block Size）**硬编码进了硬件命令队列，所以 `CudaGraphRunner`（`engine.py` 第 828–1129 行）必须死守三大硬件不变量：

### 1. 静态固定地址缓冲区与分桶对齐

```text
运行时输入 (动态 Python 列表)            预分配静态缓冲区 (桶 bs = 8, 地址固定)         CUDA Graph 回放
────────────────────────────            ───────────────────────────────────         ──────────────────
requests (B = 5 条活跃请求)              g["input_ids"]     (1, 8)  [r0..r4 | 0,0,0]
  │                                     g["position_ids"]  (1, 8)  [p0..p4 | 0,0,0]
  ├─▶ 向上取整对齐桶 bs = 8               g["slot_mapping"]  (8,)    [s0..s4 | 0,1,2] ──▶ graph.replay()
  │                                       (n_pad=3 写入 SCRATCH_PAGE 偏移 0,1,2)          │
  └─▶ 原地 .copy_() 覆写缓冲             g["logits"]        (1, 8, vocab) ◀────────────────┘
      (绝不新建张量替换引用!)                  └─▶ 切片返回 g["logits"][0, :5] ──▶ 图外 sample_token()
```

- **分桶策略（Bucketing）**：在 `--cuda-graph-batch-sizes 1,2,4,8,16,32` 上分别为每个桶尺寸 `bs` 录制一张图，并通过 `self._mempool = torch.cuda.graph_pool_handle()` 让所有桶的图共享同一块 CUDA Graph 私有显存池，避免 6 张图重复占用激活显存。
- **回退兜底（`can_handle`）**：当 `B > batch_sizes[-1]` 或 `max_pages > cuda_graph_max_pages`（默认 `32` 页，即 `32 × 32 = 1024` tokens，长上下文需调大该参数）时，自动安全回退到 `_paged_decode_eager()`。

### 2. 无竞态（Race-Free）的 `SCRATCH_PAGE` 填充偏移

当实际批大小 $B = 5$ 落入桶 $\text{bs} = 8$ 时，多余的 `n_pad = bs - B = 3` 个虚拟请求需要填入合法的页表与写入槽位（因为硬件依然会对全部 8 个位置执行 K/V 散射写入和注意力计算）。
- 全部虚拟槽位都指向保留页 `SCRATCH_PAGE = 0`；
- **关键细节**：这 3 个虚拟请求的槽内写入偏移必须设为**互不相同的 `0, 1, 2`**（在 `_run_flash_attn` 中为 `self.scratch * self.page_size + torch.arange(n_pad)`；在 `_run_flashinfer` 中为 `positions.extend(range(n_pad))`）。否则，多个线程束在并行执行 `index_copy_` 或 `append_paged_kv_cache` 时会对同一显存地址产生**写竞争（Write Race）**（尽管写入垃圾页不影响真实请求，但保持零数据竞争可避免非法内存行为与调试工具报错）。

### 3. FlashInfer 图模式的两阶段协作与捕获区禁忌

使用默认 `flashinfer` 后端时，如何把动态变化的页表塞进静态 CUDA Graph？`engine.py` 采用了精妙的**图外规划 + 图内执行**解耦：
- **初始化阶段**：为每个桶 `bs` 预分配固定地址的索引张量 `kv_indptr`、`kv_indices`、`kv_last_page_len`、`positions`、`batch_indices`，并构造带 `use_cuda_graph=True` 的专属 `BatchDecodeWithPagedKVCacheWrapper`。
- **运行时每步 Decode**：
  1. **图外**：将本步页表数据原地 `.copy_()` 进 `bufs`，然后**在图外调用 `wrapper.plan(...)`**——`plan()` 会计算好负载均衡分割表并写入 `self._fi_workspace` 与上述固定地址缓冲区；
  2. **图内**：调用 `g["graph"].replay()`，图内的 `append_paged_kv_cache` 与 `wrapper.run()` 直接从那些被 `plan()` 更新过的固定物理地址读取最新调度信息！

<div class="callout" markdown="1">
<strong>Engineering Takeaway：叠加 <code>torch.compile</code> 与 <code>CUDA Graph</code> 的四大边界铁律</strong><br/>
1. <strong>先编译预热、再捕获</strong>：在 <code>_capture_flashinfer</code> / <code>_capture_flash_attn</code> 录制前必须运行至少 3 次预热前向（<code>for _ in range(3):</code>），确保 <code>torch.compile</code> 完成所有子模块的 Triton 编译并将输出缓冲稳定下来。<br/>
2. <strong>RoPE 必须走 <code>forward_indexed()</code></strong>：已在 <code>Engine.__init__</code> 阶段通过 <code>rotary_emb.preallocate(max_position)</code> 一次性铺满正余弦表；图内严禁出现任何 <code>.item()</code> 同步。<br/>
3. <strong>采样留在图外</strong>：<code>sampler.py</code> 中的温度缩放、Top-k/Top-p 与 <code>torch.multinomial().item()</code> 必须在 <code>graph.replay()</code> 返回 <code>logits[0, :B]</code> 之后执行。<br/>
4. <strong>固定 <code>max_seqlen_k = max_position</code></strong>：在 FlashAttention 变长元数据中钉死上限，避免随着 <code>cache_seq_len</code> 增长触发编译重追踪。
</div>

---

## 深度推导与排错实战练习

{% details 练习 1：KV 显存池容量核算与 `--page-size` 碎片量化分析 %}

**题目**：假设你在单张 **NVIDIA L4 (24 GB)** 上运行 **`Qwen/Qwen3-8B`**（$L=36, H_{kv}=8, d_h=128$, BF16 权重占 `16.4 GB`），设置 `--mem-fraction-static 0.85`。
1. 若分别采用 `--page-size 16`、`--page-size 32` 与 `--page-size 128`，各可获得多少**可用物理页**与**最大 Token 容量**？
2. 若当前服务稳定运行在并发度 `concurrency = 16`，所有请求均为 `1024 input + 512 output`（即最终长度 `1536` tokens，恰好能被 16/32/128 整除），但在某一瞬间 16 条请求恰好均匀处于 `[1024, 1535]` 的随机生成进度，请估算三种页大小下的**平均尾部内部碎片（tokens 与 MiB）**，以及池子能否同时容纳这 16 条满长度请求？

**解答与推导**：
1. **显存预算与可用页数**：
   - 可用 KV 字节预算：$\text{Bytes}_{\text{budget}} = 24 \times 10^9 \times 0.85 - 16.4 \times 10^9 = 4.0 \times 10^9\text{ B}$。
   - 单 token KV 占 $147{,}456\text{ B}$（$144\text{ KiB}$）。
   - `--page-size 16`：单页 $= 16 \times 147{,}456 = 2{,}359{,}296\text{ B}$（$2.25\text{ MiB}$）。总页数 $\lfloor 4\times 10^9 / 2{,}359{,}296 \rfloor = 1695$ 页，减去 `SCRATCH_PAGE=0` 得 **1,694 可用页**，容量 $= 1694 \times 16 = 27{,}104\text{ tokens}$。
   - `--page-size 32`：单页 $= 4{,}718{,}592\text{ B}$（$4.5\text{ MiB}$）。总页数 $847$ 页，减去保留页得 **846 可用页**，容量 $= 846 \times 32 = 27{,}072\text{ tokens}$。
   - `--page-size 128`：单页 $= 18{,}874{,}368\text{ B}$（$18\text{ MiB}$）。总页数 $211$ 页，减去保留页得 **210 可用页**，容量 $= 210 \times 128 = 26{,}880\text{ tokens}$。
2. **尾部内部碎片与 16 并发准入检验**：
   - 随机进度下每条请求尾页平均浪费 $\frac{P - 1}{2}$ 个槽位：
     - $P = 16$：平均每条浪费 $7.5$ tokens $\implies$ 16 条共浪费 $120$ tokens（$\approx 16.9\text{ MiB}$）。
     - $P = 32$：平均每条浪费 $15.5$ tokens $\implies$ 16 条共浪费 $248$ tokens（$\approx 34.9\text{ MiB}$）。
     - $P = 128$：平均每条浪费 $63.5$ tokens $\implies$ 16 条共浪费 $1{,}016$ tokens（$\approx 142.9\text{ MiB}$）。
   - **容量验证**：16 条满长请求总需求为 $16 \times 1536 = 24{,}576\text{ tokens}$。在三种页大小下，$24{,}576$ 均小于可用总容量（$26{,}880 \sim 27{,}104$），因此均可安全容纳；但若并发升至 20（需求 $30{,}720\text{ tokens}$），则必然触发准入等待（若未修 `scheduler.py` 第 204 行累加器则会直接抛 `KV pool exhausted`）。

{% enddetails %}

{% details 练习 2：FlashAttention `cu_seqlens_q` / `cu_seqlens_k` 与 `slot_mapping` 索引排错 %}

**题目**：一名同学在自己实现 `flash_attn_varlen_func` 分页解码时写了如下四行代码，结果模型在单请求下输出看似正常，但并发大于 1 时 MMLU 准确率从 72% 暴跌至 15%。请逐行定位其中隐藏的 **3 个索引 Bug**：

```python
# 错误代码片段（Paged Decode，批大小 B，页大小 ps）
cu_q = _cu_seqlens([1] * B, device)
cu_k = _cu_seqlens([s.cache_seq_len for s in states], device)        # Bug 1
slot_mapping = _to_long(
    [(s.page_table[-1]) * ps + (s.cache_seq_len - 1) % ps            # Bug 2
     for s in states], device
)
position_ids = _to_long([s.cache_seq_len - 1 for s in states], device).unsqueeze(0)  # Bug 3
```

**解答与排查**：
1. **Bug 1（`cu_seqlens_k` 漏算新写入的当前 token）**：在进入 Attention 之前，`index_copy_` 刚刚把当前正在解码的这个新 token 的 K/V 写入到了池中第 `s.cache_seq_len` 号逻辑位置，因此注意力需要读取的总 KV 长度是 **`s.cache_seq_len + 1`**（历史缓存 `0 .. cache_seq_len - 1` 加上当前新 token）。漏掉 `+ 1` 会导致新 token 无法Attend 到自己（且因 `causal=True` 对齐最右侧，整个 `cu_k` 区间错位，把末尾有效 token 截断或错映射到下一条请求）。正确写法：`[s.cache_seq_len + 1 for s in states]`。
2. **Bug 2（`slot_mapping` 使用 `cache_seq_len - 1` 覆写了上一个历史 token）**：`s.cache_seq_len` 是**已经完成计算并存入池中的 token 数量**（下标占用了 `0 .. s.cache_seq_len - 1`）。新 token 应当写入的逻辑下标正是 **`s.cache_seq_len`**！写成 `s.cache_seq_len - 1` 会直接把上一步刚刚生成的 K/V 覆盖擦除；而且当恰好跨页时（`s.cache_seq_len % ps == 0`），`s.page_table[-1]` 已经是新分配的空白页，却用 `(cache_seq_len - 1) % ps = ps - 1` 写到了新页的最后一格！正确写法：`s.page_table[s.cache_seq_len // ps] * ps + s.cache_seq_len % ps`（与 `engine.py` 第 715 行一致）。
3. **Bug 3（RoPE `position_ids` 偏移少 1）**：同理，历史第 $0 \dots \text{cache\_seq\_len}-1$ 个 token 已编码位置 $0 \dots \text{cache\_seq\_len}-1$，当前新 token 的绝对位置编码必须是 **`s.cache_seq_len`**，写成 `cache_seq_len - 1` 会让连续两个 token 拥有完全相同的旋转位置编码，严重破坏序列相对位置关系导致乱码。

{% enddetails %}

{% details 练习 3：CUDA Graph 捕获与回放正确性审计 %}

**题目**：检查以下简化版 `CudaGraphRunner` 实现是否存在导致**捕获失败、静默精度退化或显存竞争**的问题（共 4 处）：

```python
class BrokenCudaGraphRunner:
    def capture(self, bs: int):
        ids = torch.zeros(1, bs, dtype=torch.long, device="cuda")
        pos = torch.zeros(1, bs, dtype=torch.long, device="cuda")
        slot = torch.zeros(bs, dtype=torch.long, device="cuda")  # 全部填 0
        # ... 省略 cu, pt 初始化 ...
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits, _ = self.engine.model(ids, pos, kv_pool_caches=..., slot_mapping=slot, ...)
            next_tok = sample_token(logits[0, 0:1], ...)          # 问题 D
        self.graphs[bs] = (graph, ids, pos, slot, logits, next_tok)

    def run(self, requests, states):
        B = len(requests)
        bs = next(b for b in self.batch_sizes if b >= B)
        graph, ids, pos, slot, logits, _ = self.graphs[bs]
        ids = _to_long([r.output_ids[-1] for r in requests], "cuda").unsqueeze(0)  # 问题 A
        # ...
        graph.replay()
        return logits[0, :B]
```

**解答与审计**：
1. **问题 A（重绑定局部引用而非原地拷贝，打破地址不变量）**：`ids = _to_long(...)` 仅在 Python 层创建了一个全新的 GPU 张量并重新赋值给局部变量 `ids`，录制在 `graph` 里的 `embed_tokens` 内核读取的依然是捕获时那块全零旧显存地址！因此 `graph.replay()` 每次都在重复推理全零 `token_id = 0`，输出彻底错误。**修复**：必须使用 `g["input_ids"][0, :B].copy_(...)` 原地覆写捕获时绑定的张量。
2. **问题 B（缺少捕获前 Warmup 与共享 `graph_pool_handle`）**：代码中直接开启 `with torch.cuda.graph(graph):`，未执行预热前向（Warmup）。若叠加了 `torch.compile`，第一次进入前向会现场触发 Triton 编译与缓存分配，在捕获流中分配显存或执行非捕获允许的驱动 API 会直接报错崩溃；此外各桶未共享 `torch.cuda.graph_pool_handle()` 会造成多份中间激活显存冗余。
3. **问题 C（`slot = torch.zeros(bs)` 导致填充槽位写竞争）**：当 $B < \text{bs}$ 时，所有 `n_pad = bs - B` 个虚拟请求若全部写入 `slot = 0`（`SCRATCH_PAGE = 0` 的第 0 偏移），并行散射内核中多个 thread block 会同时对物理地址 `slot 0` 发起并发写，产生数据竞争（Write Race）。**修复**：按 `engine.py` 第 1050–1051 行，为第 $j$ 个填充槽分配独立偏移 `self.scratch * page_size + j`（前提：当桶大小不超过 `page_size` 时互不冲突；若 `bs > page_size` 应注意保护）。
4. **问题 D（将 `sample_token()` 放进捕获区）**：`sampler.py` 内部会调用 `torch.multinomial(...).item()` 执行 GPU→CPU 同步，CUDA Graph 捕获期**严格禁止**任何流同步操作，会直接触发 `cudaErrorStreamCaptureUnsupported`；同时温度、Top-k/Top-p 参数因请求而异，采样必须留在 `graph.replay()` 之后、图外执行。

{% enddetails %}
