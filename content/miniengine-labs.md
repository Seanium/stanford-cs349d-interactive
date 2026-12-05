---
title: Coursework：CS349D-MiniEngine 源码精读与四大里程碑实战
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">M1 · 静态批处理与连续批处理</div>
    <p>将单请求串行引擎改造为 <code>Orca</code> 风格迭代级连续批处理（<code>batched_decode</code> + <code>attention_mask</code>），在 <code>concurrency=16</code> 实现 5–7× 生成吞吐提升。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">M2 · PagedAttention 与编译/图加速</div>
    <p>构建静态预分配 <code>KVMemoryPool</code>，接入 FlashInfer / FlashAttention 变长无填充 Prefill，叠加 <code>torch.compile</code>（+10%）与 CUDA Graph（+20%）。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">M3 · 分块预填充与 Radix 前缀缓存</div>
    <p>以 <code>--prefill-chunk-size</code> 封顶激活显存防 OOM，实现 SGLang 风格页对齐 <code>RadixCache</code>（shared ≥2×、multiturn ≥50%），并支持解码期抢占回退。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">M4 · 生产级前沿特性三选一</div>
    <p>在 M3 引擎上端到端落地 Track 1 <strong>HiCache</strong>（GPU+CPU 分层池）、Track 2 <strong>投机解码</strong>（Qwen3-0.6B / EAGLE-3）或 Track 3 <strong>自定义量化研究提案</strong>。</p>
  </div>
</div>

**CS349D-MiniEngine** 占 Stanford CS349D（Spring 2026）总评成绩的 **50%**，灵感来自 `mini-sglang`，是刻意去除了 HuggingFace `transformers` 模型封装与复杂分布式胶水代码的极简 LLM 推理引擎。它把课堂上讨论的每一篇核心论文——Orca、vLLM (PagedAttention)、FlashInfer、Sarathi-Serve、SGLang (RadixAttention)、HiCache / Strata、Speculative Decoding / SpecInfer / EAGLE-3——全部映射为单机可测、可验证、可复现的真实代码演化路径。从 Milestone 2 开始，全班统一在 **NVIDIA L4 (24 GB VRAM)** 与 **`Qwen/Qwen3-8B`** 上对标吞吐、TTFT/TPOT 尾延迟与 MMLU/GSM8K 精度门禁。

---

## <span class="step-badge">Step 1</span> Starter Codebase 架构全图与评测框架

在动手修改任何一行代码之前，必须先建立对 `miniengine/` 九个核心模块的精确心智模型。整个引擎刻意保持 **HTTP 层极薄、Model 层纯 PyTorch、Scheduler 层为主要优化靶点** 的清晰边界：

```text
┌───────────────────┐  POST /v1/chat/completions  ┌──────────────────────────────┐
│  Benchmark / User │ ──────────────────────────▶ │  server.py (FastAPI + Uvicorn)│
│  (bench_serving,  │ ◀── SSE data: {...} / usage │  tokenize → Request → queue   │
│   bench_cache,    │                             └──────────────┬───────────────┘
│   bench_accuracy) │                                            │ add_request() (Lock)
└───────────────────┘                                            ▼
                                                  ┌──────────────────────────────┐
                                                  │ scheduler.py (Daemon Thread) │
                                                  │ waiting: deque | running: [] │
                                                  │ _loop() → step() ──▶ token_q │
                                                  └──────────────┬───────────────┘
                                                                 │ prefill / decode
                                                                 ▼
┌──────────────────────────────┐                  ┌──────────────────────────────┐
│ kv_memory_pool.py (M2+)      │◀────────────────▶│ engine.py (Engine +          │
│ K,V: (P, page_size, H_kv, D) │                  │   _PagedState + CudaGraph)   │
│ radix_cache.py (M3+)         │                  │ model.py (Pure PyTorch Qwen3)│
│ RadixNode + LRU + lock_ref   │                  │ sampler.py (Top-k/p/Greedy)  │
└──────────────────────────────┘                  └──────────────────────────────┘
```

### 九大核心模块职责速查

| 模块文件 | 核心类 / 函数 | 职责与演进定位 |
| :--- | :--- | :--- |
| `miniengine/__main__.py` | `parse_args()`, `main()` | CLI 入口：解析 `--mode`、`--page-size`、`--attention-backend`、`--mem-fraction-static`、`--torch-compile`、`--cuda-graph` 等参数，组装 `Engine`、`Scheduler` 并启动 `uvicorn`。 |
| `miniengine/core.py` | `RequestStatus`, `SamplingParams`, `Request`, `TokenOutput` | 贯穿全系统的不可变/状态数据结构：`Request` 追踪 `WAITING → RUNNING → FINISHED` 生命周期，持有 `token_queue: queue.Queue` 与 M3 统计字段 `cache_hit_tokens`。 |
| `miniengine/server.py` | `chat_completions()`, `_stream_response()`, `cache_stats()` | 极薄 OpenAI 兼容层：调用 `engine.tokenize_messages`，将 `Request` 投递给 `Scheduler`，通过 `loop.run_in_executor(None, req.token_queue.get)` 桥接后台线程阻塞队列与异步 SSE 流，并在尾部返回 `usage.cache_hit_tokens` 及暴露 `/cache_stats`。 |
| `miniengine/scheduler.py` | `Scheduler`, `_step_baseline()`, `_step_batched()`, `_step_paged()` | **四大里程碑的核心调度靶点**：独立守护线程每 5 ms 轮询 `waiting` / `running`，负责请求准入、Prefill/Decode 编排、chunk 预算切分、前缀缓存锁管理与完成态释放。 |
| `miniengine/engine.py` | `Engine`, `_PagedState`, `CudaGraphRunner` | 模型执行黑盒：封装 safetensors 加载、`_compute_kv_pool_bytes` 显存预算、FlashInfer/FlashAttention 元数据构造、`torch.compile` 子模块编译与 CUDA Graph 录制回放。 |
| `miniengine/model.py` | `ModelConfig`, `RMSNorm`, `RotaryEmbedding`, `Attention`, `MLP`, `CausalLM`, `FlashInferContext` | 纯 PyTorch 裸写 Qwen3（GQA + 逐头 QK-Norm + RoPE + SwiGLU），权重名与 HF checkpoint 严格一致，无 `transformers` 模型类黑盒。 |
| `miniengine/sampler.py` | `apply_repetition_penalty()`, `sample_token()` | GPU 端采样（贪婪、温度、Top-k、Top-p、重复惩罚），返回单个 Python `int`；因内部调用 `.item()` 同步，**严禁放入 CUDA Graph 捕获区**。 |
| `miniengine/kv_memory_pool.py` | `KVMemoryPool`, `from_budget()`, `allocate()`, `free()` | M2 静态分页显存池：按页主序预分配每层 K/V 张量，维护空闲页链表并保留 `SCRATCH_PAGE = 0` 作为 CUDA Graph 填充写入槽。 |
| `miniengine/radix_cache.py` | `CacheMetrics`, `RadixNode`, `MatchResult`, `RadixCache` | M3 前缀树骨架：定义页对齐匹配、`inc_lock_ref`/`dec_lock_ref` 引用计数锁、`insert_and_return` 分裂去重与 LRU 驱逐接口。 |

<div markdown="1" class="intuition-box">
<div class="box-label">源码精读：model.py 里 4 个极易被忽略的工程细节</div>

1. **零 CPU 拷贝加载（Meta Device + `assign=True`）**：`engine.py` 在 `with torch.device("meta"):` 下实例化 `CausalLM`，随后 `load_weights()` 用 `safetensors.torch.load_file(..., device=device)` 直接将分片权重载入 GPU 并调用 `model.load_state_dict(..., assign=True)`。因为 `RotaryEmbedding.inv_freq` 是非持久化 buffer（`persistent=False`），`assign=True` 后它仍停留在 `meta` 设备，代码在加载末尾显式重新物化了 `inv_freq`。
2. **FP32 方差 `RMSNorm` 与 Qwen3 逐头 QK-Norm**：`RMSNorm.forward` 先将输入转 `float32` 计算均方根再回转 `input_dtype`，避免 BF16 下 `x.pow(2).mean()` 精度坍塌；且 Qwen3 在 `q_proj`/`k_proj` 后、RoPE 前对每个 head 施加了独立 `q_norm` 与 `k_norm`。
3. **双路径 `RotaryEmbedding`**：非分页模式调用懒增长的 `forward(position_ids)`，其首行 `int(position_ids.max().item()) + 1` 会触发 GPU→CPU 隐式同步；分页模式则在初始化时执行 `preallocate(max_position)`，前向改用纯 GPU 查表的 `forward_indexed(position_ids)`，彻底消除同步与动态分配。
4. **Packed Prefill 阶段的 `logits_indices` 裁剪**：`CausalLM.forward` 在执行 `lm_head` 前按 `last_idx = (cu[1:] - 1).long()` 对 `hidden` 做 `index_select`，避免将整批数万个 prompt token 投影到 `vocab_size = 151936` 词表（仅单步就会额外吃掉数 GB 显存）。

</div>

### 三套基准测试与正确性门禁

所有里程碑均针对**已启动的 MiniEngine HTTP 服务**运行三套标准化脚本：

1. **服务吞吐与尾延迟 (`benchmark/bench_serving.py`)**：从 `allenai/WildChat-1M` 采样真实用户 Prompt，按 `--input-len`（默认 1024）、`--output-len`（默认 512）和 `--randomness`（`1.0` 定长、`0.5` 均匀采样 $[0.5L, L]$、`0.0` 采样 $[1, L]$）构造请求。支持**闭环并发扫描**（`--concurrencies 1,2,4,8,16,32`，固定异步 worker 池）与**开环泊松到达**（`--request-rate` / `--request-rates`，按指数分布间隔发压，真实暴露排队延迟与过载崩溃）。输出每档的 `TTFT p50/p99`、`Compl p50/p99`、`TPOT p50/p99`、`GenTok/s` 与成功计数。
2. **缓存命中率基准 (`benchmark/bench_cache.py`)**：直接解析 SSE 终帧里的 `usage.cache_hit_tokens`，提供两大合成工作负载：`shared`（$K$ 组独立长前缀 $\times N$ 个唯一问题尾，可调 `--shared-prefix-len` 与 `--question-len`）与 `multiturn`（$N$ 个并发会话 $\times M$ 轮对话，每轮把上一轮真实 `assistant` 回复拼回上下文，输出逐轮 `hit_rate` 与 `TTFT_p50` 曲线）。
3. **精度回归门禁 (`benchmark/bench_accuracy.py`)**：以 `temperature=0` 贪婪解码评测 `cais/mmlu`（默认 200 题，`max_tokens=32`）与 `openai/gsm8k`（默认 100 题，`max_tokens=512`），验证所有批处理、分页、分块、缓存与投机解码优化不引入任何数值或逻辑退化。

---

## <span class="step-badge">Step 2</span> Milestone 1：静态批处理与连续批处理（Orca）

### 核心瓶颈：为什么 Baseline 的 GPU 几乎全程空转？

在 `scheduler.py` 的 `_step_baseline()` 中，调度器每次从 `waiting` 取出**单个请求**，执行 `prefill`，随后在 `while` 循环里逐 token 调用 `decode_step` 直到结束。Decode 阶段批大小 $B=1$ 时，每个线性层（`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate/up/down_proj`）退化为 **GEMV（矩阵-向量乘）**：每从 HBM 读取整个权重量 $W$（BF16 占 $2|W|$ 字节），仅执行 $2|W|$ 次 FLOPs，算术强度为常数 $I \approx 1\text{ FLOP/Byte}$。

<div markdown="1" class="formula-card">
<div class="box-label">批大小与算术强度（Arithmetic Intensity）模型</div>

设模型参数量为 $N$，批大小为 $B$，BF16 精度下读取一次权重需搬运 $2N$ 字节，执行 $2BN$ 次 FLOPs（忽略相对较小的激活读写）：

$$I(B) = \frac{\text{FLOPs}}{\text{Bytes}_{\text{weight}} + \text{Bytes}_{\text{KV}}} \approx \frac{2BN}{2N + 2B \cdot S_{\text{kv}} \cdot L \cdot 2 H_{kv} d_h}$$

当 $B \ll B_{\text{ridge}}$（L4 的 BF16 Tensor Core 峰值约 $121\text{ TFLOPS}$，显存带宽 $300\text{ GB/s}$，屋顶线拐点 $B_{\text{ridge}} \approx 400$）时，权重读取开销完全主导步时。将 $B$ 从 $1$ 扩大到 $16$，总权重搬运量**几乎不变**，却能并行推进 16 条序列的线性层计算，将 GEMV 转化为 GEMM，在 `concurrency=16` 时直接带来 **5–7×** 生成吞吐提升（受限于动态 KV padding 与拷贝开销，未达线性 16×）。

</div>

### Part A：右填充 Batched Decode 与注意力掩码机制

Milestone 1 不引入内存池，仍使用 PyTorch 默认 CUDA 分配器的 per-request 连续 KV 张量，因此不同请求在同一步内的历史 KV 长度 `cache_lens = [100, 200, 150]` 互不相同。`engine.py` 中的 `batched_decode()` 采用**右填充 + 尾部追加 + 区间掩码**机制：

1. **右填充堆叠**：每层将各请求 KV 在序列维（dim=2）末尾补零至 `max_cache_len = 200`，拼成 `(B, num_kv_heads, max_cache_len, head_dim)`。
2. **逐请求精确 RoPE**：`position_ids = [[cl] for cl in cache_lens]`（取每个请求**真实**历史长度而非 `max_cache_len`）。旧缓存中的 K 早已在生成时编码了正确旋转位置，填充槽位会被掩码屏蔽。
3. **缝隙注意力掩码**：`Attention.forward` 将新 token 的 K/V 追加到 `max_cache_len` 之后，拼接后总 KV 长度为 `max_cache_len + 1`。于是请求 $i$ 的有效历史位于 $[0, \text{cl}_i)$，新 token 位于 `max_cache_len`，**无效填充区夹在中间 $[\text{cl}_i, \text{max\_cache\_len})$**。因此构造形状 `(B, 1, 1, max_cache_len + 1)` 的浮点掩码：
   ```python
   attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")
   ```
   并在 `Attention.forward` 中透传给 `F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)`（取代 `is_causal` 路径）。
4. **剔除填充还原 KV**：前向返回的 `new_kv_caches` 中间夹着 padding，必须对每层每请求切片重拼：
   ```python
   k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
   ```

### Part B：从静态批处理升级到迭代级连续批处理（Orca）

静态批处理必须等整批 `max_running` 条请求**全部完成**才能接纳下一批，短请求完成后槽位空置，新请求被迫干等。`_step_batched()` 实现了 **Orca（OSDI 2022）** 的迭代级调度：

- **Phase 1（准入与逐条 Prefill）**：只要 `len(self.running) + len(to_prefill) < self.max_running`，立刻从 `waiting` 取出新请求，逐条执行 `engine.prefill(req)`，输出首 token；若未达到停止条件，**立刻加入 `self.running`**。
- **Phase 2（全量 Batched Decode）**：在**同一 `step()` 内**，对所有 `self.running`（含 Phase 1 刚完成 Prefill 的新请求）执行一次 `batched_decode`。任一请求命中 EOS 或 `max_new_tokens` 后立即从 `running` 剔除，下一迭代马上由等待队列补位。

<div class="compare-grid">
  <div class="compare-card">
    <h4>M1 验收指标（Qwen3-4B-Instruct-2507）</h4>
    <p>执行 <code>bench_serving --input-len 512 --output-len 256 --concurrencies 1,4,8,16</code>：<code>conc=16</code> 生成吞吐需达 baseline 的 <strong>5–7×</strong>，高并发完成延迟 p50 显著下降，TTFT p50 不劣于 baseline。</p>
  </div>
  <div class="compare-card">
    <h4>M1 暴露出的四大结构性死穴</h4>
    <p>① 每步 <code>F.pad</code> + <code>torch.cat</code> 引发严重 CUDA 分配器碎片与拷贝开销；② 张量地址每步变化，彻底阻断 CUDA Graph；③ 无全局显存上限，高并发必然 OOM；④ Prefill 仍串行逐条执行。</p>
  </div>
</div>

---

## <span class="step-badge">Step 3</span> Milestone 2：PagedAttention、静态 KV 池与编译/图加速

从 Milestone 2 起，基准硬件固定为 **NVIDIA L4 (24 GB)**，基准模型升级为 **`Qwen/Qwen3-8B`**。这让显存预算与启动开销成为决定生死的一等约束。

<div markdown="1" class="formula-card">
<div class="box-label">NVIDIA L4 (24 GB) 上 Qwen3-8B 的精确 KV 显存预算推导</div>

`Qwen/Qwen3-8B` 结构参数：$L = 36$ 层，$H_q = 32$，$H_{kv} = 8$（GQA 4:1），$d_h = 128$，BF16（$2\text{ B}$）。单 token 的全层 KV 占用为：

$$\text{Bytes}_{\text{tok}} = 2 \times L \times H_{kv} \times d_h \times 2 = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB}$$

当 `--page-size 32` 时，单页体积 $\text{Bytes}_{\text{page}} = 32 \times 144\text{ KiB} = 4.5\text{ MiB}$（$4{,}718{,}592\text{ B}$）。在 24 GB L4 上启用 `--mem-fraction-static 0.85`：
- **静态总额度**：$24 \times 0.85 \approx 20.4\text{ GB}$（余下 $\approx 3.6\text{ GB}$ 留给前向激活、FlashInfer 128 MB 工作区与 CUDA Graph 内存池）。
- **权重占用**：8.19B 参数 BF16 权重 $\approx 16.4\text{ GB}$。
- **可用 KV 池**：$20.4 - 16.4 \approx 4.0\text{ GB}$，折合 $\lfloor 4.0 \times 10^9 / 4{,}718{,}592 \rfloor \approx 847$ 页（扣去 1 个 scratch 页剩 846 页），全机总容量仅约 **$27{,}072$ tokens**！这解释了为何 M1 动态分配极易 OOM，也为 M3 分块预填充与 M4 HiCache 命中率悬崖埋下了伏笔。

</div>

### Part A：静态分页池 `KVMemoryPool`（`miniengine/kv_memory_pool.py`）

`KVMemoryPool` 在引擎初始化时一次性分配好全部 `num_layers` 层 K/V 张量，整个服务生命周期内**零重新分配、指针绝对恒定**：

- **页主序 NHD 布局**：每层 `k_caches[l]` 与 `v_caches[l]` 形状严格为 `(num_pages, page_size, num_kv_heads, head_dim)`。该布局同时带来两大零拷贝红利：① 与 `flashinfer`（`kv_layout="NHD"`）和 `flash_attn_varlen_func` 的 `block_table` 原生对齐，内核边界无需任何 `transpose`；② 通过 `view(-1, num_kv_heads, head_dim)` 直接展平为全局槽位空间，单 token 写入地址退化为线性公式 `slot = page_idx * page_size + offset`。
- **预算解析优先级（`_compute_kv_pool_bytes`）**：`--kv-pool-gb` 显式覆盖 > `--mem-fraction-static`（`int(total * fraction) - (total - free)`，权重已加载故 `total - free` 精确捕获已用显存）> 回退 `free - activation_reserve_gb`。
- **`SCRATCH_PAGE = 0` 保留页**：空闲链表 `_free` 从 `range(1, num_pages)` 初始化，0 号页永不分配给真实请求，专供 CUDA Graph 填充槽位写入垃圾 K/V，保证不会污染任何有效请求上下文。

### Part B：PagedAttention 与 Packed Varlen Batched Prefill

Paged 模式在 `engine.py` 中用 `_PagedState(page_table: list[int], cache_seq_len: int)` 跟踪每条请求的页表与有效长度，使 `core.Request` 保持模式无关。M2 强制要求**无填充打包批量 Prefill（Packed Varlen Prefill）**：将 `to_prefill` 中的 $N$ 条不等长 prompt 展平为 `(1, T)` 的一维 packed 张量（$T = \sum_i L_i$），配合 `cu_seqlens` 一次前向全部算完，**零 padding 算力浪费**，并通过 `logits_indices = (cu[1:] - 1).long()` 仅对每条序列末尾位置计算 `lm_head`。

<div class="compare-grid">
  <div class="compare-card">
    <h4>FlashInfer 后端（<code>--attention-backend flashinfer</code>，默认）</h4>
    <p>支持任意 <code>--page-size</code>（如 16、32），小页大幅降低序列尾部内部碎片。写入调用 <code>append_paged_kv_cache</code>（输入 <code>batch_indices</code>、<code>positions</code> 与 CSR 格式 <code>kv_indptr</code>/<code>kv_indices</code>/<code>kv_last_page_len</code>），计算前在 <code>engine.py</code> 统一执行一次 <code>wrapper.plan()</code>（跨 36 层复用 <code>FlashInferContext</code>），每层直接 <code>wrapper.run()</code>。</p>
  </div>
  <div class="compare-card">
    <h4>FlashAttention Varlen 后端（<code>--attention-backend flash_attn</code>）</h4>
    <p>写入通过 <code>k_pool.view(-1, H_kv, D).index_copy_(0, slot_mapping, k_v)</code> 散射，计算调用 <code>flash_attn_varlen_func(..., causal=True, block_table=block_table)</code>。注意标准 FlashAttention 2.x 二进制构建通常要求 <code>page_size % 256 == 0</code>，大页虽缩减页表体积但会增加短序列尾部碎片。</p>
  </div>
</div>

**Part B 验收目标**：`paged` 相对 M1 `batched` 实现 **≥ 2× 生成吞吐提升**，并在报告中对比两种 `--page-size`（如 `16` vs `128`）的尾部碎片与吞吐权衡。

### Part C：消除小算子启动开销（`torch.compile` + CUDA Graphs）

分页消除了内存拷贝后，Decode 阶段（尤其低并发下）的瓶颈转移到 **CPU Python 调度与大量微小 CUDA kernel 的发射延迟（Launch Overhead）**。M2 通过两级递进加速消除该开销：

1. **必选：`--torch-compile`（目标：较 `paged` 吞吐与延迟均提升 ≥ 10%）**
   - **反模式警告**：直接 `torch.compile(self.model)` 通常适得其反——跨步变长的 KV 形状、自定义 FlashInfer/FlashAttention 算子与 Python 条件分支会反复触发 Dynamo graph break 与重编译。
   - **正确粒度**：`engine.py` 仅对形状规整、无分支的算子链做逐层编译（`dynamic=True`）：`layer.mlp`（融合 `gate/up` + `SiLU` + 逐元素乘 + `down`）、`input_layernorm`、`post_attention_layernorm`、`q_norm` 与 `k_norm`；同时在 FlashAttention 元数据中将 `max_seqlen_k` 钉死为常量 `self.max_position`，防止序列长度每步加 1 触发重追踪。
2. **加分项：手动 CUDA Graph（`--cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32`，目标：较 `paged + torch.compile` 再提升 ≥ 20%）**
   - **三大铁律**：① **张量地址稳定**——录制时绑定预分配静态缓冲区，回放前用 `.copy_()` 原地覆写内容；② **零 CPU↔GPU 同步**——捕获区内禁用 `.item()`、`RotaryEmbedding` 必须走 `forward_indexed`、`sampler.py` 必须留在图外；③ **分桶固定形状**——按 `batch_sizes` 录制多张图（共享 `torch.cuda.graph_pool_handle()` 复用显存），运行时将真实批大小 $B$ 向上取整至最近桶 `bs`。
   - **无竞态 Scratch 填充**：多余的 `n_pad = bs - B` 个虚拟请求全部指向 `SCRATCH_PAGE = 0`，但它们的写入偏移必须设为**互不相同的 `0, 1, ..., n_pad - 1`**，防止并行散射 kernel 对同一槽位发生写竞争（Write Race）。
   - **FlashInfer 图模式协作**：为每个桶独立构建 `BatchDecodeWithPagedKVCacheWrapper(..., use_cuda_graph=True)` 并绑定固定地址的 `kv_indptr/indices/last_page_len` 缓冲；每步先在**图外**原地拷贝元数据并调用 `wrapper.plan()` 更新 workspace 调度表，再执行 `graph.replay()` 一次性发射整张 36 层计算图。

---

## <span class="step-badge">Step 4</span> Milestone 3：分块预填充（Chunked Prefill）与 Radix 前缀缓存

### Part A：分块预填充（`--prefill-chunk-size N`）

Milestone 2 的 Packed Varlen Prefill 虽消除了 padding，但当一批新到达的长提示（例如并发 16 × 4096 tokens = 65,536 q-tokens）在单步打包前向时，中间激活张量（SwiGLU 的 `gate`/`up` 形状 `(T, 12288)` 加上残差、QKV 与注意力中间态）瞬间膨胀至数 GB，击穿 L4 上仅剩的 ~3.6 GB 激活余量导致 **CUDA OOM**。同时，超长 Prefill 独占 GPU 数百毫秒，直接冻结所有正在 Decode 的请求，制造 **Sarathi-Serve（OSDI 2024）** 所剖析的“生成停顿（Generation Stall）”。

Chunked Prefill 引入 `--prefill-chunk-size N`（典型值 `512`，`0` 禁用）对单步 Prefill token 总数封顶：

<div markdown="1" class="formula-card">
<div class="box-label">激活显存封顶与多块跨步不变量</div>

设单步 token 预算为 $C = \text{prefill\_chunk\_size}$，则 MLP 峰值中间激活严格受限于 $O(C \cdot d_{\text{inter}})$，**与 Prompt 总长 $L_{\text{in}}$ 和并发数解耦**。对每条处于分块预填充的请求 $r$，维护进度游标 `prefill_offset`（初始为缓存命中长度 `matched_tokens`）：

1. **切片与位置编码**：本步取切片 `chunk_ids = r.input_ids[offset : offset + c]`，其 RoPE 位置必须是绝对坐标 `offset .. offset + c - 1`（绝不能从 0 重置）。
2. **不对称 Q/K 因果注意力**：Query 长度为 $c$，但 Key/Value 必须覆盖完整历史前缀加当前块，即 `kv_len = offset + c`，并在 `causal=True` 下对齐右下角因果对角线（FlashInfer `BatchPrefillWithPagedKVCacheWrapper` 与 `flash_attn_varlen_func` 均原生支持 `q_len < k_len` 的右下对齐因果掩码）。
3. **末块才采样**：仅当 `offset + c == len(r.input_ids)` 时，将该请求的末位索引纳入 `logits_indices`、采样首 token 并转入 Decode 集合；中间块只写 KV 不采样。

</div>

**Part A 验收与权衡分析**：① 在 L4 上构造 `--prefill-chunk-size 0` 触发 CUDA OOM（服务端报 OOM 日志 + 客户端 HTTP 5xx/断流）而分块配置成功完赛的对比实验；② 在分块真正触发但不 OOM 的配置下（如 `--prefill-chunk-size 512` 配 `--input-len 4096`，约 8 块/请求），验证 `bench_serving`（conc 1/4/16）与 MMLU 精度均无显著回归。报告必须量化分析 **`chunk_size` 过小（核发射开销放大、KV 重复读取增加）与过大（激活 OOM 风险与 Decode TPOT 抖动上升）** 之间的最优甜点。

### Part B：Radix 前缀缓存（`miniengine/radix_cache.py`）

RAG 检索段落、System Prompt、Few-Shot 示例与多轮对话历史中存在海量共享前缀。`miniengine/radix_cache.py` 给出了 SGLang **RadixAttention** 的完整骨架，核心约束与算法要点如下：

- **强不变量——严格页对齐**：所有存入树的 `RadixNode` 必须满足 `len(node.key) % page_size == 0` 且 `len(node.pages) == len(node.key) // page_size`。严禁共享半满的尾页——否则两条后缀分叉的请求在向同一物理页追加新 token 时会互相覆写槽位导致静默数据损坏。
- **前缀匹配（`match_prefix(tokens)`）**：将查询 token 序列按 `page_size` 截断为完整页块，沿根节点逐页匹配最长公共前缀，返回 `MatchResult(matched_pages, matched_tokens, last_node)`，并同步更新 `CacheMetrics`（`total_lookups`、`total_query_tokens`、`total_hit_tokens`），自动点亮 `/cache_stats` 与 `usage.cache_hit_tokens`。
- **并发防驱逐锁（`inc_lock_ref` / `dec_lock_ref`）**：一旦请求借用了前缀树的页，必须立刻调用 `inc_lock_ref(last_node)` 沿 `parent` 指针一路递增至根节点的 `ref_count`，保证该请求在 Prefill/Decode 期间所借物理页**绝不会被 LRU 驱逐**；请求完成（或异常终止/被抢占）时调用 `dec_lock_ref` 沿路递减并刷新 `last_access = time.monotonic()`。
- **插入、分裂与去重（`insert_and_return(tokens, pages)`）**：请求完成时将完整序列 `input_ids + output_ids` 的页对齐前缀插入树中（**必须包含生成输出**，否则多轮对话无法命中上一轮 assistant 回复！）。若某节点边与插入序列在页边界处部分匹配，需将节点分裂为“公共前缀父节点 + 原后缀子节点 + 新后缀子节点”。若部分前缀页已被并发请求提前插入，保留树中原页并将调用方持有的重复物理页作为 `redundant_pages` 返回给调用方释放回 `KVMemoryPool`，防止物理页泄漏！
- **按需驱逐闭环（`evict(n_pages_needed)`）**：修改 `KVMemoryPool.allocate()`，当空闲链表不足时先触发 `radix_cache.evict(deficit)`。驱逐只从**当前无子节点且 `ref_count == 0` 的叶子节点**中按 `last_access` 最小堆/排序逐个摘除（摘除后若父节点变为无子且未锁定，可继续向上级联回收），将释放页归还 `pool.free()` 并累计 `total_evicted_pages`。

**Part B 验收目标**：① `bench_cache.py --workload shared`（如 10 组 × 10 题、`--shared-prefix-len 2000`、`--concurrency 4`）较 `--disable-radix-cache` 达到 **≥ 2× 吞吐提升与 ≥ 2× TTFT 降低**，并扫描前缀长度 `{200, 500, 2000, 4000}` 验证收益随前缀单调递增；② `multiturn` 负载呈现 turn 0 命中率 0% 随后逐轮攀升，整体达到 **≥ 50% 吞吐与 ≥ 50% TTFT 收益**；③ WildChat 默认低共享负载下（conc 1/4/16）无性能回归。

### Bonus：解码期抢占回退（Retraction）

即便同时启用 Chunked Prefill 与 RadixCache，Decode 阶段仍可能 OOM——因为单条请求最终生成的 token 数事先未知，若大量在途请求同时跨页增长耗尽全部空闲页与可驱逐缓存页，`allocate(1)` 必将失败。**Retraction（抢占回退）** 的标准实现：捕获分配不足信号后，从 `running` 挑选牺牲者（如最晚到达 / 剩余生成量最大的请求），**先 `dec_lock_ref` 解除其前缀锁、仅释放其独占页**（切忌双释缓存共享页！），若其正处于半途 Chunked Prefill 则重置 `prefill_offset`，随后压回 `waiting` 队首等待池容量恢复后重新 Prefill。

---

## <span class="step-badge">Step 5</span> Milestone 4：前沿系统特性三选一（全赛道深度解析）

Milestone 4 要求在完整的 **Milestone 3 默认引擎**之上（严禁关掉 Chunked Prefill 或 RadixCache 走捷径），端到端实现并量化验证以下三大赛道之一。

### Track 1：HiCache 分层 KV 缓存（GPU HBM + CPU 锁页 DRAM）

在 L4 (24 GB) 上，Qwen3-8B 的 GPU KV 池仅能容纳约 27K tokens。一旦多轮会话数与轮次增长，总工作集超过 HBM 池容量，LRU 会陷入循环驱逐（Thrashing）——刚被驱逐的早期会话下一轮马上又被访问，导致多轮命中率出现**断崖式坍塌（GPU-only Cliff）**。

**架构设计（`HiRadixTree`，`--cpu-cache-size-gb 32` + 可选 `--hicache-overlap`）**：
1. **CPU 锁页内存池（Pinned Host Pool）**：启动时按 `--cpu-cache-size-gb` 预分配每层 `(num_cpu_pages, page_size, num_kv_heads, head_dim)` 的 `pin_memory=True` 主机张量（**必须锁页**，否则 `cudaMemcpyAsync` 会隐式退化为阻塞同步拷贝）。
2. **节点层级状态与升降级状态机**：每个 `RadixNode` 标记驻留层级（`GPU` 或 `CPU`）。
   - **D2H 降级（Demote）**：GPU 池触发驱逐时，不再直接丢弃未锁定叶节点的 KV，而是向 CPU 池申请槽位，发起 D2H 拷贝，将节点重指向 CPU 页号后归还 GPU 页。若 CPU 池也满，则在 CPU 层按 LRU 彻底丢弃。
   - **H2D 升级（Promote）**：`match_prefix` 命中 CPU 驻留前缀时，向 GPU 池申请新页，发起 H2D 拷贝将数据重载回 GPU，更新节点指针、释放旧 CPU 槽位，并以与 M3 相同的 `inc_lock_ref` 锁住该节点，防止重载的页在请求 Prefill 前又被挤回 CPU。
3. **异步流重叠（`--hicache-overlap`）**：建立独立 `copy_stream = torch.cuda.Stream()`，在 `copy_stream` 上以 `non_blocking=True` 拷贝升降级页，并通过 `cudaEvent.record()` / `default_stream.wait_event()` 精确同步，将 PCIe 传输延迟隐藏在当前批次的模型前向计算背后。

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

**Track 1 满分与加分标准**：在 `bench_cache.py --workload multiturn` 上，① 复现关闭 HiCache 时的 GPU 命中率悬崖（例如 turn 1 ≥ 70% 骤降至末轮 < 20%）；② 开启 HiCache（CPU 池 ≥ 10× GPU 池）后全轮次命中率维持高位不坍塌；③ 端到端无 OOM、无死锁、无 token 错乱。**Bonus**：实测证明 `--hicache-overlap` 的传输隐藏比例（如 Nsight Timeline），或在某一多轮配置下取得 **> 20% 吞吐或 TTFT 端到端净收益**。

### Track 2：投机解码（Speculative Decoding）

低并发 Decode 受限于目标模型（`Qwen/Qwen3-8B`）权重访存带宽，单步只产 1 个 token，GPU 算力严重闲置。基于 **Leviathan et al. (2022)**，Track 2 引入同词表小模型 **`Qwen/Qwen3-0.6B`** 作为草稿模型（`--speculative-draft-model Qwen/Qwen3-0.6B --speculative-num-draft-tokens K`）：

1. **草稿展开（Draft $K$ tokens）**：维护草稿模型独立的轻量 KV 缓存（连续或小分页池），串行运行 $K$ 步小模型生成候选序列 $\tilde{x}_1, \dots, \tilde{x}_K$ 并保留草稿概率分布 $q_1, \dots, q_K$。
2. **单次并行验证（Verify $K+1$ positions）**：将上一步已确认的末位 token 连同 $K$ 个草稿 token 共 $K+1$ 个输入打包送入 `Qwen3-8B` 执行**一次前向**，利用目标模型低并发下的算力冗余，以近乎单步 Decode 的时间一次性算出 $K+1$ 个位置的真实分布 $p_1, \dots, p_{K+1}$。
3. **无损接收与 KV 回滚**：
   - **贪婪模式（`temperature == 0`）**：逐位比对 $\tilde{x}_j \stackrel{?}{=} \arg\max p_j$，输出必须与非投机路径**逐 token 完全一致**。
   - **随机采样（`temperature > 0`）**：以概率 $\min\bigl(1, p_j(\tilde{x}_j)/q_j(\tilde{x}_j)\bigr)$ 接受 $\tilde{x}_j$；首次拒绝时从残差分布 $\text{norm}\bigl(\max(0, p_j - q_j)\bigr)$ 采样修正 token；若 $K$ 个全部接受，则额外从 $p_{K+1}$ 采样第 $K+1$ 个奖励 token。
   - **严格回滚**：设最终接受 $a \in [0, K]$ 个草稿 token（本轮共推进 $a+1$ 个 token），必须将**目标模型的 `cache_seq_len`（及多分配的页）与草稿模型 KV 同步截断回滚**至有效长度。

<div markdown="1" class="formula-card">
<div class="box-label">期望接受长度与目标模型前向缩减率</div>

设草稿单 token 期望接受率为 $\alpha$，每次草稿步数为 $K$，单步草稿与目标验证耗时比为 $c = T_{\text{draft}} / T_{\text{target}}$，则每轮验证的期望产出 token 数（Mean Accept Length）与净加速比为：

$$\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad \text{TargetForwards/Token} = \frac{1}{\mathbb{E}[\tau]}, \qquad \text{Speedup} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K \cdot c + 1)}$$

</div>

<div class="interactive-widget" data-widget="cs349d-spec-lab"></div>

**Track 2 满分与加分标准**：① MMLU 精度与非投机基线误差在 **±1 pp** 以内；② `bench_serving` `conc=1` 下**平均接受长度 > 2.0** 并给出随 $K$ 变化的扫描曲线；③ 实测统计每 token 目标模型前向次数显著低于 1.0（逼近 $1/\mathbb{E}[\tau]$）。**Bonus（三选一）**：(a) **SpecInfer 树状并行验证**（构造 top-k 候选树 + 自定义树拓扑注意力掩码，证明在相近验证代价下接受长度高于线性草稿）；(b) 接入现成 **EAGLE-3 草稿头**（`AngelSlim/Qwen3-8B_eagle3`，直接消费目标模型末层隐状态而非运行独立小模型）；(c) 在自选 `bench_serving` `conc=1` 配置上取得 **≥ 20% TPOT 端到端降低**。

### Track 3：自定义系统研究提案（Quantitative Triple 门禁）

Track 3 面向调度算法（SLO 感知优先级、缓存感知准入、多租户公平性、短任务优先）、算子/量化（KV Cache FP8/INT8 量化、定制 Triton kernel）、受限结构化解码（FSM）或 Multi-LoRA 服务等开放方向。为了防止“造稻草人优化”，评分强制要求交付 **量化三元组（Quantitative Triple）**：

1. **场景重要性实证**：基于真实 trace、公开数据集或生产论文量化证明目标瓶颈值得做系统级改造（例如“某生产 trace 中 30% 请求 prompt > 8K 且贡献了 70% 的 TTFT p99”）。
2. **目标场景硬收益**：相对 Milestone 3 默认引擎，在目标负载的吞吐或延迟（p50/p99）上实现 **≥ 20%** 显著提升。
3. **非目标场景回归分析**：在可能受损的对抗负载及 `bench_serving` 默认 WildChat 负载上实测回归幅度，证明副作用微小且可接受（如 < 5% 或噪声范围内）。

### 四大里程碑 L4 标准启动命令与交付矩阵

```bash
# M1 基线 vs 连续批处理（Qwen3-4B / Qwen3-8B）
python -m miniengine --model Qwen/Qwen3-8B --mode batched

# M2 分页 KV + torch.compile + Extra-Credit CUDA Graph
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 --torch-compile \
    --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32

# M3 分块预填充 + Radix 前缀缓存（默认开启，可用 --disable-radix-cache 对照）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512

# M4 Track 1 — HiCache 分层 KV 缓存（32 GiB CPU 锁页池 + 异步流重叠）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512 \
    --cpu-cache-size-gb 32 --hicache-overlap

# M4 Track 2 — 投机解码（Qwen3-0.6B 草稿模型，K=5）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B --speculative-num-draft-tokens 5
```

| 里程碑 | 必选 CLI 标志 | 核心达标线（L4 + Qwen3-8B） | 加分项（Extra Credit / Bonus） |
| :--- | :--- | :--- | :--- |
| **M1** | `--mode batched` | `conc=16` 吞吐较 baseline 提升 **5–7×**（Qwen3-4B） | — |
| **M2** | `--mode paged`, `--mem-fraction-static`, `--page-size`, `--torch-compile` | `paged` ≥ **2×** M1 吞吐；`+compile` ≥ **+10%**；双 `--page-size` 对比；MMLU/GSM8K 无回归 | `--cuda-graph` 较 `paged+compile` 再提速 **≥ 20%** |
| **M3** | `--prefill-chunk-size`, `--disable-radix-cache` | 复现 unchunked OOM 与 chunked 完赛；`shared` ≥ **2×** 吞吐与 TTFT、`multiturn` ≥ **50%**；WildChat 无回归 | 解码期抢占回退（**Retraction**）消除 Decode OOM |
| **M4** | Track 1: `--cpu-cache-size-gb`<br>Track 2: `--speculative-draft-model`, `--speculative-num-draft-tokens`<br>Track 3: 自定义一致风格 CLI | T1：复现 GPU 命中率悬崖并恢复高位<br>T2：MMLU ±1 pp、接受长度 **> 2.0**、前向/token 下降<br>T3：场景论证 + 目标 **≥ 20%** + 非目标回归分析 | T1：`--hicache-overlap` 隐藏证明或端到端 > 20%<br>T2：Tree 验证 / `AngelSlim/Qwen3-8B_eagle3` / ≥ 20% TPOT 降低 |

---

## <span class="step-badge">Step 6</span> 端到端排错手册与实战思考题

跨 M1–M4 开发中最耗时的并非算法本身，而是**不会立即报错、但悄悄破坏输出质量或在高并发下偶发崩溃的隐蔽系统 Bug**。以下五类高频陷阱均直接对应 `miniengine/` 的真实代码路径：

<div markdown="1" class="takeaway">
<strong>MiniEngine M1–M4 五大高频隐蔽 Bug 排查清单</strong>

1. **批准入页数超发（`scheduler.py` 第 204 行真实隐患）**：starter 代码在 `_step_paged` 的 `while` 准入循环中检查 `if pool.num_free < pool.pages_needed(len(req.input_ids)): break`，却没有减去同批先前已加入 `to_prefill` 请求即将消耗的页数！当多条等待请求同时入队且剩余页数恰好够单条、不够总和时，`paged_batched_prefill` 内部 `pool.allocate` 会直接抛出 `RuntimeError: KV pool exhausted`。修复方法：在循环内维护 `reserved_pages` 累加器。
2. **RoPE `position_ids` 与 `cu_seqlens_k` 偏移错位**：① M1 中误用 `max_cache_len` 而非各请求真实 `cl` 会让短序列生成乱码；② M3 分块预填充或前缀命中时，未把 `offset`（含 `matched_tokens`）加到 `position_ids`，或 FlashInfer `append_paged_kv_cache` 的 `positions` 与 `kv_last_page_len` 少算 1，会导致 MMLU 精度暴跌。排查手段：单请求贪婪解码下逐层比对 `baseline` 与新路径的 `logits` 最大绝对误差（BF16 下应 $\le 10^{-2}$）。
3. **RadixCache `ref_count` 泄漏与半页覆写**：客户端断连、请求在 Prefill 阶段直接命中 EOS、或触发 Retraction 时若漏调 `dec_lock_ref`，会导致树中出现永久不可驱逐的“僵尸页”，跑久了必然 OOM；若未按 `page_size` 向下取整截断而共享了尾页，并发请求将直接踩踏彼此的 KV 槽位。
4. **投机解码 KV 回滚 Off-by-One 与全接受边界**：当 $K$ 个草稿全部被接受时，目标模型实际产出了 $K+1$ 个新 token（$K$ 个草稿 + 1 个 bonus token），此时草稿模型的 KV 长度落后目标模型 1–2 个位置，下一轮草稿前必须把漏掉的已接受 token 补喂进草稿模型；反之若在第 $a < K$ 位拒绝，除了回退 `cache_seq_len`，还必须释放目标请求因本次投机验证跨页而**多分配的物理页**，否则会缓慢泄漏页面。
5. **CUDA Graph 捕获期静默退化与 L4 显存红线**：确认捕获区内绝无 `RotaryEmbedding.forward()`（改 `forward_indexed`）、无 `sample_token()`、无动态 `torch.tensor(...)` 分配；确认 `n_pad` 填充槽位写入 `SCRATCH_PAGE` 的**不同偏移**；在 24 GB L4 上 `--mem-fraction-static` 建议设 `0.80–0.85`，若同时开启 `--cuda-graph`（多桶工作缓冲）与 FlashInfer 128 MB 工作区，过高比例会挤爆激活空间导致首轮 Prefill OOM。

</div>

### 实战思考与调试挑战

{% details 实战思考题 1：为什么 M1 批处理中 `attention_mask` 掩盖的是 `[cl, max_cache_len)` 而不是 `[cl + 1, max_cache_len + 1)`？ %}

**解析：**
审视 `engine.py` 第 446–474 行与 `model.py` 第 378–380 行的执行顺序即可定位真相：
1. 在进入 `self.model()` 之前，`batched_decode` 已将所有请求的历史 KV 右填充至统一长度 `max_cache_len`，此时请求 $i$ 的有效历史位于 $[0, \text{cl}_i)$，填充的零向量位于 $[\text{cl}_i, \text{max\_cache\_len})$。
2. 进入 `Attention.forward` 后，新生成的单 token 对应的 `k, v`（长度为 1）通过 `torch.cat([kv_cache[0], k], dim=2)` 被**追加在填充区之后**，也就是索引 `max_cache_len` 处！
3. 因此拼接后总长度为 `max_cache_len + 1`，其中索引 `max_cache_len` 是刚刚算出的有效当前 token，绝不能被掩盖；夹在中间的 $[\text{cl}_i, \text{max\_cache\_len})$ 才是必须置为 $-\infty$ 的 padding 缝隙。同理，前向结束后也必须把 `[:, :, :cl, :]` 与 `[:, :, -1:, :]` 拼回以剔除中间空洞。

{% enddetails %}

{% details 实战思考题 2：在 NVIDIA L4 (24 GB) 上运行 Qwen3-8B（`--mem-fraction-static 0.85 --page-size 32`），如何计算触发 M4 Track 1 “GPU-only 命中率悬崖”所需的最小多轮负载规模？ %}

**解析：**
1. **计算 GPU KV 池总容量**：前文已推导 Qwen3-8B 单 token KV 为 $144\text{ KiB}$，`page_size=32` 时每页 $4.5\text{ MiB}$。L4 24 GB 上 `--mem-fraction-static 0.85` 扣除 ~16.4 GB 权重后余约 $4.0\text{ GB}$ KV 池，总计约 $846$ 可用页 $\approx 27{,}072$ tokens。
2. **推导悬崖触发条件**：设 `bench_cache.py --workload multiturn` 配置 $S$ 个并发活跃会话、每轮新增 token（用户输入 + 助手回复）平均为 $\Delta L$（例如 `--max-tokens 128` 加上提问与模板约 $\Delta L \approx 160$ tokens，首轮系统提示 ~100 tokens）。到第 $t$ 轮时，全机需要同时驻留以供下一轮命中的总工作集约为 $W(t) \approx S \cdot (100 + t \cdot \Delta L)$。
3. **构造明确悬崖**：当且仅当工作集跨越 HBM 池容量 $C_{\text{GPU}} \approx 27\text{K}$ 时，LRU 会在会话 $s$ 的第 $t$ 轮到来前将其第 $t-1$ 轮的缓存页驱逐，导致命中率断崖下跌。若取 `S = 32`（`--num-sessions 32 --concurrency 32`），第 1 轮总工作集仅 $32 \times 260 \approx 8.3\text{K} \ll 27\text{K}$（turn 1 命中率 ≥ 70%）；到第 6 轮时工作集膨胀至 $32 \times 1060 \approx 33.9\text{K} > 27\text{K}$，LRU 开始循环换出最老会话，末轮命中率骤降至 < 20%。此时启用 `--cpu-cache-size-gb 32`（约 7,100 页 $\approx 227\text{K}$ tokens，接近 GPU 池 8–10×），全轮次工作集完全落入 CPU 层，命中率即可恢复至高位。

{% enddetails %}

{% details 实战思考题 3：在 Milestone 3 中实现 `RadixCache.insert_and_return(tokens, pages)` 时，为什么并发请求必须返回 `redundant_pages` 而不是直接覆盖树中已有节点的 `pages`？ %}

**解析：**
假设请求 A 和请求 B 几乎同时到达且共享相同的 2048-token 前缀（64 页），此时树为空，因此 A 和 B 均未命中缓存，各自向 `KVMemoryPool` 申请了 64 个物理页并独立完成 Prefill。
1. 请求 A 先结束，将 64 个物理页插入 RadixTree；随后新来的请求 C 命中了这 64 页并调用 `inc_lock_ref` 锁住了该节点，此时请求 C 正在 GPU 上通过这 64 个物理页号执行注意力计算。
2. 如果请求 B 结束插入时**直接用 B 的物理页号覆盖树中节点并释放旧页**，就会把请求 C 正在读取的物理页提前归还给空闲链表，一旦被新请求分配覆写，请求 C 的注意力计算立刻崩溃或产出乱码！
3. 正确做法是：**保留树中已存在的权威页号（保持与在途锁定请求 C 一致）**，把请求 B 手里内容等价但多余的 64 个物理页收集到 `redundant_pages` 列表返回给调用方，由调用方安全 `pool.free(redundant_pages)`。

{% enddetails %}

{% details 实战思考题 4：在 Track 2 投机解码中，假设 Qwen3-0.6B 对 Qwen3-8B 的单步接受率 $\alpha = 0.75$，单步延迟比 $c = T_{\text{draft}} / T_{\text{target}} = 0.10$。对比 $K=3, 5, 8$ 时的理论净加速比，并说明为什么当并发从 `conc=1` 升到 `conc=16` 时投机解码反而可能变慢？ %}

**解析：**
1. **定量计算最优 $K$**：利用 $\text{Speedup}(K) = \frac{1 - \alpha^{K+1}}{(1-\alpha)(Kc+1)}$：
   - $K=3$：$\mathbb{E}[\tau] = \frac{1 - 0.75^4}{0.25} = 2.734$，单轮相对耗时 $3 \times 0.10 + 1 = 1.30$，净加速 $= 2.734 / 1.30 = \mathbf{2.10\times}$。
   - $K=5$：$\mathbb{E}[\tau] = \frac{1 - 0.75^6}{0.25} = 3.288$，单轮相对耗时 $5 \times 0.10 + 1 = 1.50$，净加速 $= 3.288 / 1.50 = \mathbf{2.19\times}$（甜点区，目标前向/token 仅 $0.304$）。
   - $K=8$：$\mathbb{E}[\tau] = \frac{1 - 0.75^9}{0.25} = 3.700$，单轮相对耗时 $8 \times 0.10 + 1 = 1.80$，净加速 $= 3.700 / 1.80 = \mathbf{2.06\times}$（长链接受概率呈指数衰减，边际收益低于草稿串行开销）。
2. **高并发反转机理**：上述公式隐含一个关键前提——目标模型验证 $K+1$ 个 token 的耗时 $T_{\text{verify}}(B, K+1)$ 与单 token 解码耗时 $T_{\text{target}}(B, 1)$ 近似相等。在 `conc=1` 时，批大小仅从 $1$ 变为 $K+1=6 \ll B_{\text{ridge}}$，目标前向仍处于内存带宽瓶颈区，额外 $K$ 个验证 token 几乎免费。但当 `conc=16` 且 $K=5$ 时，验证步的总 token 数暴涨至 $16 \times 6 = 96$，线性层与注意力 KV 读写开始向计算受限区逼近，$T_{\text{verify}}(16, 6)$ 显著大于 $T_{\text{target}}(16, 1)$；叠加草稿模型显存挤占 KV 池容量及被拒绝 token 的无效算力浪费，高并发下投机解码的净吞吐收益会迅速缩水甚至反转。

{% enddetails %}
