本精学指南对应 **Stanford CS349D（Spring 2026）Lecture 13（Programming Assignment Meeting 2）** 与 **CS349D-MiniEngine Milestone 3** 官方实验规范，立足 `miniengine/` 全栈源码（`core.py`、`model.py`、`engine.py`、`kv_memory_pool.py`、`scheduler.py`、`server.py`、`radix_cache.py`、`__main__.py`）与评测套件（`bench_serving.py`、`bench_accuracy.py`、`bench_cache.py`）。在 [Milestone 2](../milestone2-paged-kv/) 构建的静态分页 KV 池底座之上，本里程碑按严格依赖顺序叠加两项正交优化——**Part A：分块预填充（Chunked Prefill）** 与 **Part B：Radix 前缀缓存（Radix Prefix Cache）**，并进一步攻克 **Bonus：解码期抢占回退（Decode Retraction）**，将理论课程中的 Sarathi-Serve（[Lecture 06](../lec06-disaggregation/)）与 SGLang RadixAttention（[Lecture 03](../lec03-serving-engines/)、[Lecture 08](../lec08-sglang-guest/)）转化为可在 NVIDIA L4 上跑满指标的生产级代码。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Part 1 · 系统演进与 L4 显存账本</div>
    <p>精确核算 <code>Qwen/Qwen3-8B</code> 在 L4（24 GB）与 <code>--mem-fraction-static 0.85</code> 下的 846 页 KV 池边界与 ~3.0 GB 动态激活红线。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Part 2 · Chunked Prefill 第一性原理</div>
    <p>逐算子推导激活峰控公式、L4 Roofline 临界分块 <code>C* ≈ 403</code> 选型证明，以及 FlashInfer / FlashAttention 不对称 Q/K 跨块元数据对齐。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Part 3 · 页对齐 Radix Tree 与并发状态机</div>
    <p>剖析半页共享的 HBM 写写覆写灾难、<code>match_prefix</code> 页边界分裂、<code>inc/dec_lock_ref</code> 防驱逐锁、<code>KVMemoryPool.allocate</code> 级联 LRU 驱逐与吞吐加速闭式律。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Part 4–5 · Retraction 协议与完整验收</div>
    <p>拆解 Decode 期渐进式 OOM 根因、牺牲者选择策略、零双释零泄漏状态机，以及 9 项 Gradescope 报告交付与参考实现自测。</p>
  </div>
</div>

---

## <span class="step-badge">Part 1</span> 系统定位、代码底座与 NVIDIA L4 显存红线

### 1.1 Milestone 2 分页引擎的三项结构性死穴

在 [Milestone 2](../milestone2-paged-kv/) 中，`MiniEngine` 通过预分配的 `KVMemoryPool` 与无填充打包预填充（`paged_batched_prefill`）消除了动态拷贝并打通了 `torch.compile` 与 `CudaGraphRunner`。但在 **NVIDIA L4（24 GB GDDR6，300 GB/s，121 TFLOPS BF16）** 上部署 **`Qwen/Qwen3-8B`** 时，M2 架构仍存在三个无法靠分页本身解决的系统级瓶颈：

| 瓶颈维度 | Milestone 2 现行路径与根因 | 线上故障现象 | Milestone 3 解决原语 |
| :--- | :--- | :--- | :--- |
| **Prefill 激活显存峰值** | `paged_batched_prefill` 将所有准入请求的完整 Prompt 拼成 `(1, T)` 一次前向，瞬时激活随 $T = \sum_i L_i$ 线性暴涨 | 长 Prompt 或高并发下击穿 ~3 GB 激活余量，服务端抛 **CUDA OOM**、客户端收 HTTP 5xx；未 OOM 时长 Prefill 亦阻塞在途 Decode 造成 TPOT 毛刺 | **Part A：Chunked Prefill**（`--prefill-chunk-size N`），将单步 q-token 锁死在预算 $C$ 内，并作为 Part B 的增量准入显存兜底 |
| **跨请求重叠前缀重算** | 每条新请求从 `cache_seq_len = 0` 重新计算完整 Prompt 的 KV，忽略 RAG 文档、Few-shot 示例块与多轮对话历史的高度重叠 | 80%–95% 的前缀 Token 在不同请求或轮次间被反复执行 $O(L + L^2)$ Prefill，吞吐与 TTFT 严重受限 | **Part B：Radix Prefix Cache**（`radix_cache.py`，默认开启、`--disable-radix-cache` 关闭），页粒度零拷贝复用 Prompt 与生成输出的 KV |
| **Decode 渐进式池耗尽** | 准入阶段只检查 Prompt 所需页数，无法预知每条请求最终生成多少 Token；运行期每跨过 32-token 页边界按需调用 `pool.allocate(1)` | 多条长生成请求并发推进耗尽空闲页与可驱逐缓存页，`allocate` 抛出 `RuntimeError` 直接杀死请求或进程 | **Bonus：Decode Retraction**，池耗尽时按策略抢占牺牲者、安全释放其私有页并保留已流式输出，待容量恢复后重新准入 |

### 1.2 MiniEngine 端到端数据流与 Milestone 3 协同闭环

对照 `README.md` 与 `miniengine/` 全模块代码，请求沿 `Client → FastAPI Server → Scheduler 后台线程 → Engine (CausalLM + KVMemoryPool + RadixCache)` 流转。Milestone 3 的实施顺序严格为 **先实现 Part A，再在其上叠加 Part B**，完整闭环如下：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                 MiniEngine Milestone 3 全链路协同闭环                         │
└──────────────────────────────────────────────────────────────────────────────┘
Client POST /v1/chat/completions
  │
  ▼  server.py: tokenize_messages() → Request(input_ids, cache_hit_tokens=0)
Scheduler.waiting (FCFS deque)
  │
  ▼  [Part B] RadixCache.match_prefix(req.input_ids)
  │     ├─ 命中页对齐前缀 [0, matched_tokens) ──▶ 记录 req.cache_hit_tokens
  │     └─ inc_lock_ref(last_node)            ──▶ 锁定根到 last_node 路径，防 LRU 驱逐
  │
  ▼  [Part A] Chunked Prefill 循环（每步总 q-token ≤ --prefill-chunk-size）
  │     ├─ 仅按需申请当前分块增量页：pages_needed(offset + chunk) - len(page_table)
  │     ├─ 若 pool._free 不足 ──▶ KVMemoryPool.allocate() 自动触发 radix_cache.evict()
  │     ├─ 注意力读 [0, offset + chunk)，写入 [offset, offset + chunk)
  │     └─ 仅当 offset + chunk == len(input_ids) 时送入 logits_indices 采样首 Token
  │
  ▼  Paged Batched Decode（每步每请求 +1 token，命中分桶 CUDA Graph 或 Eager）
  │     └─ [Bonus] 若 allocate(1) 经 evict() 后仍失败 ──▶ Retraction 抢占回退
  │
  ▼  请求结束 (_finish_request)
        ├─ dec_lock_ref(last_node)            ──▶ 释放前缀锁并刷新 last_access
        ├─ insert_and_return(input_ids + output_ids, page_table)
        │     └─ 仅将树中已存在且物理页号不同的 redundant_pages 归还 pool.free()
        └─ SSE 末帧 / JSON 响应返回 usage.cache_hit_tokens；/cache_stats 实时汇总
```

### 1.3 精确核定 `Qwen/Qwen3-8B` 在 NVIDIA L4 上的静态显存切分

在 `miniengine/engine.py` 的 `Engine.__init__` 中，系统先在 `meta` 设备构建 `CausalLM(config)` 并用 `load_weights()` 将 safetensors 直接加载至 GPU，随后由 `_compute_kv_pool_bytes()` 按三级优先级解析 KV 池字节预算（`--kv-pool-gb` 优先，其次 `--mem-fraction-static`，最后回退至 `free - activation_reserve_gb`），再交由 `KVMemoryPool.from_budget()` 切分物理页。

<div class="formula-card">

<div class="box-label">基准显存账本 · Qwen/Qwen3-8B @ NVIDIA L4 (24 GB)，`--mem-fraction-static 0.85 --page-size 32`</div>

1. **模型架构超参数**（BF16 精度，单元素 $b = 2\text{ B}$）：
   - 层数 $L = 36$，隐藏维 $H = 4096$，SwiGLU 中间维 $d_{\text{inter}} = 12288$；
   - Query 头数 $H_q = 32$，KV 头数 $H_{\text{kv}} = 8$（GQA 分组比 $4:1$），单头维 $d_h = 128$，词表 $V = 151{,}936$。

2. **单 Token 与单页 KV 字节数**（对应 `KVMemoryPool.from_budget` 第 175–177 行）：
   $$m_{\text{KV}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = \mathbf{144\text{ KiB}}$$
   $$\text{Bytes}_{\text{page}}(P = 32) = 32 \times 147{,}456\text{ B} = 4{,}718{,}592\text{ B} = \mathbf{4.5\text{ MiB}}$$

3. **静态 KV 池容量与可用页数**（与 `engine.py` 按十进制 $1\text{ GB} = 10^9\text{ B}$ 口径一致）：
   - 静态总配额：$24.0\text{ GB} \times 0.85 = 20.4\text{ GB}$；
   - `Qwen/Qwen3-8B` 约 $8.19\text{B}$ 参数，BF16 权重及基础 CUDA 上下文占 `used = total - free ≈ 16.4 GB`；
   - 分配给 `KVMemoryPool` 的字节预算：$\text{Bytes}_{\text{budget}} = 20.4 - 16.4 = \mathbf{4.0\text{ GB}}$；
   - 物理页总数：
     $$N_{\text{pages}} = \left\lfloor \frac{4.0 \times 10^9}{4{,}718{,}592} \right\rfloor = 847\text{ 页}$$
   - 扣除 `KVMemoryPool.SCRATCH_PAGE = 0`（专用于 CUDA Graph 填充写入的保留页），实际可用池容量为：
     $$N_{\text{usable}} = 847 - 1 = \mathbf{846\text{ 页}}, \qquad C_{\text{tokens}} = 846 \times 32 = \mathbf{27{,}072\text{ tokens}}$$

4. **动态激活显存红线**：
   - $24.0\text{ GB} - 20.4\text{ GB} = \mathbf{3.6\text{ GB}}$ 为全部非静态显存余量；
   - 扣除 FlashInfer 工作区（`--flashinfer-workspace-mb 128`，即 $128\text{ MB}$）、CUDA Graph 捕获池与 PyTorch 缓存分配器碎片后，可供单步前向瞬时激活使用的安全上限仅约 **$2.5\text{–}3.0\text{ GB}$**。

</div>

---

## <span class="step-badge">Part 2</span> Part A：Chunked Prefill 数学推导与跨块内核实现

### 2.1 逐算子推导：为什么未分块 Packed Prefill 会直接击穿 L4 显存？

在 Milestone 2 中，`engine.py` 的 `paged_batched_prefill` 将所有准入请求拼成单个打包张量 `input_ids`（形状 `(1, T)`，其中 $T = \sum_{i=1}^{B} L_i$）送入 `CausalLM.forward`。即便 FlashInfer 与 FlashAttention 通过分块 Online Softmax 将注意力分数矩阵的空间复杂度从 $O(H_q T^2)$ 压至 $O(T)$，逐层检查 `miniengine/model.py` 即可发现，**Transformer 块内的线性投影、FP32 RMSNorm 与 SwiGLU 中间激活仍严格随 $T$ 线性膨胀**。

<div class="formula-card">

<div class="box-label">推导 1 · `miniengine/model.py` 单步 Packed Prefill 峰值激活显存与 OOM 阈值</div>

考察 `TransformerBlock.forward` 在处理打包长度 $T$（`bsz = 1, seq_len = T`）时同时存活的瞬时张量（`Qwen3-8B`，$H = 4096, d_{\text{inter}} = 12288, H_q = 32, d_h = 128$，BF16 $b = 2\text{ B}$）：

1. **SwiGLU MLP 峰值（`MLP.forward` 第 422 行）**：
   执行 `self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))` 时，Python 在求值乘法运算符 `*` 之前必须同时持有 `gate_proj(x)`、`F.silu(...)`、`up_proj(x)` 及乘积输出共 **4 个**形状为 $(1, T, d_{\text{inter}})$ 的 BF16 张量：
   $$\text{Bytes}_{\text{MLP}}(T) = 4 \times T \times 12{,}288 \times 2\text{ B} = 98{,}304\,T\text{ B} = \mathbf{96\,T\text{ KiB}}$$

2. **Attention 投影、FP32 QK-Norm 与 RoPE 临时拷贝（`Attention.forward` 第 299–330 行）**：
   - `q` 占 $T \times 4096 \times 2\text{ B} = 8\,T\text{ KiB}$；`k` 与 `v` 各占 $T \times 1024 \times 2\text{ B} = 2\,T\text{ KiB}$；
   - `RMSNorm.forward`（第 108 行）为防 BF16 平方均值精度坍塌，强制执行 `x = x.to(torch.float32)`，`q_norm(q)` 瞬间分配 FP32 张量及平方中间态，占 $2 \times T \times 4096 \times 4\text{ B} = 32\,T\text{ KiB}$；
   - `apply_rotary_emb` 内的 `_rotate_half(x)` 切分拼接以及 `q_v = q[0].transpose(0, 1).contiguous()` 再分配约 $20\,T\text{ KiB}$ 临时缓冲：
   $$\text{Bytes}_{\text{Attn-tmp}}(T) \approx \mathbf{64\,T\text{ KiB}}$$

3. **残差流与 Pre-Norm FP32 升维（`TransformerBlock.forward` 第 449–459 行）**：
   `residual` 与 `hidden` 各占 $8\,T\text{ KiB}$，`input_layernorm` / `post_attention_layernorm` 的 FP32 转换再占 $16\,T\text{ KiB}$：
   $$\text{Bytes}_{\text{resid}}(T) \approx \mathbf{32\,T\text{ KiB}}$$

4. **LM Head 显存豁免验证（`CausalLM.forward` 第 587–593 行）**：
   由于 `engine.py` 传入了 `logits_indices = (cu[1:] - 1).long()`，模型在 `lm_head` 之前先用 `hidden[0].index_select(0, logits_indices)` 仅抽取每条序列的末位隐状态，避免了实例化形状为 $(1, T, 151936)$ 的巨型 Logits 张量（否则单这一步就要额外吞掉 $296.75\,T\text{ KiB}$，在 $T = 32768$ 时高达 $9.7\text{ GiB}$）。

**合计单步峰值瞬时激活占用**：
$$\text{Bytes}_{\text{act}}^{\text{peak}}(T) \approx (96 + 64 + 32)\,T\text{ KiB} = \mathbf{192\,T\text{ KiB}} \approx 0.1875\,T\text{ MiB}$$

由此立即得到 **NVIDIA L4（可用激活余量 $M_{\text{act}} \approx 2.5\text{–}3.0\text{ GiB}$）的临界 OOM 打包 Token 数**：
$$T_{\text{OOM}} = \frac{M_{\text{act}}}{192\text{ KiB}} \approx \frac{2.5\text{–}3.0 \times 1024^2\text{ KiB}}{192\text{ KiB}} \approx \mathbf{13{,}650\text{–}16{,}384\text{ tokens}}$$

- 当未分块（`--prefill-chunk-size 0`）且同时准入如 4 条 4096-token 或 8 条 2048-token 以上提示词（$T \ge 16{,}384$，峰值激活 $\ge 3.0\text{ GiB}$；若 $T = 24{,}576$ 则达 $4.5\text{ GiB}$），PyTorch CUDA 分配器瞬间崩溃抛出 `torch.OutOfMemoryError`；
- 启用 `--prefill-chunk-size 512` 锁死 $T \le C = 512$ 后，MLP 峰值跌至 $48\text{ MiB}$，整步瞬时激活仅 **$96\text{ MiB}$**（含碎片与工作区 $< 220\text{ MiB}$），**彻底与 Prompt 长度 $L$ 及并发度 $B$ 解耦**。

</div>

### 2.2 Roofline 第一性原理：严格证明 `--prefill-chunk-size` 的甜点区选型

`milestone3.md` 明确要求在报告中给出选择 `chunk_size` 与 `input_len` 的工程推理。仅定性说“太小启动开销大、太大 OOM”远远不够——借助 GPU Roofline 模型与跨块 KV 重读方程，可以精确算出 NVIDIA L4 上 `chunk_size` 的理论下界与上界。

<div class="formula-card">

<div class="box-label">推导 2 · 分块大小 $C$ 的双重下界（L4 Roofline 拐点）与 KV 重读放大律</div>

设单条 Prompt 长度为 $L$，按分块预算 $C$ 切分为 $K = \lceil L / C \rceil$ 个连续块（第 $k$ 块包含 $C$ 个新 Query Token，上下文总 KV 长度为 $kC$）：

1. **线性层权重重读与 Roofline 拐点约束（决定 $C$ 的硬下界）**：
   每一次分块前向都必须将全部 $P$ 个模型参数（BF16 下 $2P$ 字节）从 GDDR6 完整读入片上计算单元一次，同时执行 $2 P C$ 次浮点运算。因此单块线性层的算术强度恰好等于分块大小 $C$：
   $$I_{\text{chunk}}(C) = \frac{2 P C}{2 P} = C\text{ FLOPs/Byte}$$
   核对 **NVIDIA L4** 硬件算术强度拐点（Ridge Point）：
   $$I_{\text{ridge}}^{\text{L4}} = \frac{F_{\text{peak}}^{\text{L4}}}{B_{\text{mem}}^{\text{L4}}} = \frac{121 \times 10^{12}\text{ FLOP/s}}{300 \times 10^{9}\text{ B/s}} \approx \mathbf{403.3\text{ FLOPs/Byte}}$$
   - **当 $C < 403$**（例如 $C = 64$ 或 $128$）：Prefill 被迫从计算受限区**跌落回显存带宽受限区**！单条 4096-token Prompt 被切成 32–64 块，每块都要重读一遍 $16.4\text{ GB}$ 权重（总权重流量高达 $0.5\text{–}1.0\text{ TB}$），叠加数十次 Python 元数据构建与 FlashInfer `plan()` 发射，TTFT 与总吞吐急剧劣化。
   - **当 $C \ge 512 > 403.3$**：每一块均稳居 Tensor Core 计算受限区，权重读取耗时被矩阵乘算力完全掩盖，且 $K$ 次前向的总计算量 $\sum_{k=1}^K 2PC = 2PL$ 与未分块完全相等！

2. **跨块 Attention KV 重复读取放大（Prefix Re-read Amplification）**：
   第 $k$ 块在计算 Attention 时，必须从池中重读前 $k-1$ 块及本块共 $kC$ 个 Token 的 KV。全 Prompt 累计从显存读取的 KV 总字节数为：
   $$\text{Bytes}_{\text{KV-read}}(L, C) = m_{\text{KV}} \sum_{k=1}^{K} k C = m_{\text{KV}} C \cdot \frac{K(K+1)}{2} \approx \frac{m_{\text{KV}} L^2}{2 C} + \frac{m_{\text{KV}} L}{2}$$
   对比 L4 上单块权重读量 $2P \approx 16.4\text{ GB}$：当 $L = 4096, C = 512$（$K = 8$）时，累计 KV 读量为 $144\text{ KiB} \times 512 \times 36 \approx 2.65\text{ GiB}$，在 300 GB/s 带宽下仅占 ~8.8 ms，相对 4096-token Prefill 总算力耗时（$\frac{2 \times 8.19\text{B} \times 4096}{121\text{T}} \approx 554\text{ ms}$）占比不足 $2\%$。

3. **综合选型区间**：
   $$\underbrace{I_{\text{ridge}}^{\text{L4}} \approx 403}_{\text{保持计算受限下界}} \;<\; C^* \;<\; \underbrace{\frac{M_{\text{act}}^{\text{safe}}}{192\text{ KiB}}}_{\text{单步安全激活上界}}$$
   **结论**：在 NVIDIA L4 + `Qwen/Qwen3-8B` 上，**$C = 512$ 或 $1024$ 是严密推导出的甜点区**——既高于 L4 的 403.3 Roofline 拐点实现无回归吞吐，又将峰值激活压制在 $100\text{–}200\text{ MiB}$ 内彻底杜绝 OOM，并使每步 Prefill 切片时长短到足以避免阻塞并发 Decode。

</div>

下表汇总不同 `chunk_size` 区间的定量表现，可直接作为报告分析框架：

| `--prefill-chunk-size` | L4 算术强度状态 | 激活显存峰值 | 4K Prompt 分块数 $K$ | 累计 KV 重读量（$L=4096$） | 吞吐 / TTFT / TPOT 表现 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`64` / `128`**（过小） | 严重带宽受限（$C \ll 403$） | ~12–24 MiB | 64 / 32 | 19.2 / 9.7 GiB | 权重重读与 `plan()` 开销剧增，TTFT 与吞吐显著回归 |
| **`512` / `1024`**（甜点区） | 计算受限（$C > 403$） | ~96–192 MiB | 8 / 4 | 2.65 / 1.47 GiB | **无回归**：吞吐、TTFT 与未分块基线持平，且完全防 OOM |
| **`4096+` 或 `0`**（过大/关闭） | 计算受限，无分块 | 高并发 $T \ge 16\text{K}$ 时 $\ge 3\text{ GiB}$ | 1 | 0.59 GiB（单次） | 长输入高并发直接触发 **CUDA OOM**；长步阻塞在途 Decode 推高 TPOT p99 |

### 2.3 跨块注意力与不对称 Q/K 元数据精确对齐

实现 Chunked Prefill 绝不是对切片各自独立做前向——**第 $k$ 块的 Query 必须能够关注到「Radix 命中前缀 + 前 $k-1$ 块 + 第 $k$ 块自身」的全部 KV**。下面以一条 $L = 1024$ 的 Prompt（Radix 命中前 $256$ tokens = 8 页 `P0..P7`，设置 `--prefill-chunk-size 512`，`page_size = 32`）为例，追踪完整坐标映射：

```text
全局 Token 区间:   [0 .......... 255]  [256 ................ 767]  [768 ........ 1023]
                   |◀── Radix 命中 ──▶|  |◀─────── Chunk 1 ───────▶|  |◀─── Chunk 2 ───▶|
物理页分配动作:     借用 P0..P7 (已锁)    增量申请 P8..P23 (16 页)     增量申请 P24..P31 (8 页)

▶ Step 1 · Chunk 1 (offset = 256, chunk_len = 512, kv_len = 768):
  • input_ids      = req.input_ids[256 : 768]              (q_len = 512)
  • position_ids   = [256, 257, ..., 767]                  (全局坐标，严禁归零!)
  • KV 写入坐标    = slot 256 .. 767 (落入 P8 .. P23)
  • Attention 读表 = P0 .. P23 全长 768 个 KV              (kv_len = 768 > q_len = 512)
  • 因果掩码语义   = 右下角对齐 (query i 位于全局 256+i，可见 keys 0 .. 256+i)
  • 采样与状态更新 = 768 < 1024 → 不进 logits_indices，不采样；s.cache_seq_len = 768

▶ Step 2 · Chunk 2 (offset = 768, chunk_len = 256, kv_len = 1024):
  • input_ids      = req.input_ids[768 : 1024]             (q_len = 256)
  • position_ids   = [768, 769, ..., 1023]
  • KV 写入坐标    = slot 768 .. 1023 (落入 P24 .. P31)
  • Attention 读表 = P0 .. P31 全长 1024 个 KV             (kv_len = 1024 > q_len = 256)
  • 采样与状态更新 = 1024 == 1024 → 末位入 logits_indices，采样首 Token；进入 running 队列!
```

<div class="intuition-box">

<div class="box-label">源码改造清单 · 从 M2 对称 Prefill 到 M3 不对称 Chunked Prefill</div>

对比 `miniengine/engine.py` 现有代码（第 520–647 行），Part A 需精确重构以下 5 处不变量：

1. **区分 `q_len` 与 `kv_len`**：在 M2 中每个请求满足 `q_len == kv_len == len(r.input_ids)`。在 M3 中，对每个参与本步分块的请求 $i$，令 `offset_i = s.cache_seq_len`（初始为 `matched_tokens`），`q_len_i = chunk_len_i`，则 **`kv_len_i = offset_i + q_len_i`**。
2. **增量页分配（显存压力兜底）**：每次分块前仅按 `need = pool.pages_needed(kv_len_i) - len(s.page_table)` 增量申请新页并 `extend` 至 `s.page_table`，而非一次索要完整 Prompt 页数。这使多个长 Prompt 能够在有限池内交替推进，并配合 Part B 的 LRU 驱逐和已完结请求释放逐步回收页面。
3. **FlashInfer 后端（`_fi_kwargs_prefill`）不对称构造**：
   - `qo_indptr = _to_int32_cumsum(q_lens, device)`（基于 **Query 块长** `q_lens`）；
   - `batch_indices = [b for b, qn in enumerate(q_lens) for _ in range(qn)]`，`positions = [off + p for off, qn in zip(offsets, q_lens) for p in range(qn)]`（`append_paged_kv_cache` 必须按**全局位置偏移**写入新 KV）；
   - `page_counts = [pool.pages_needed(kvl) for kvl in kv_lens]`，`kv_indices` 取每个请求 `s.page_table[:pc]`，`kv_last_page_len = [((kvl - 1) % ps) + 1 for kvl in kv_lens]`（基于 **总 KV 长度** `kv_lens`）；
   - `wrapper.plan(..., causal=True)` 在 $L_q < L_k$ 时自动采用**右下角因果对齐（Bottom-Right Causal Alignment）**，第 $j$ 个 Query 精准关注 $0 \dots (L_k - L_q + j) = 0 \dots (\text{offset} + j)$。
4. **FlashAttention 后端（`_fa_kwargs_prefill`）不对称构造**：
   - `cu_seqlens_q = _cu_seqlens(q_lens, device)`，但 **`cu_seqlens_k = _cu_seqlens(kv_lens, device)`**（不再复用同一个 `cu`！）；
   - `slot_mapping` 按全局位置 `pos ∈ range(offset, offset + q_len)` 计算 `page_table[pos // ps] * ps + pos % ps`；`flash_attn_varlen_func(..., causal=True)` 同样默认右下角因果对齐。
5. **选择性 `logits_indices` 与调度器预算切分**：
   - 仅当某请求在本步完成最后一个分块（`offset_i + q_len_i == len(req.input_ids)`）时，才将其末位打包下标 `cu_q[i+1] - 1` 加入 `logits_indices` 并执行 `sample_token`；若本步所有请求均为中间分块，可跳过 `lm_head`（`logits_indices` 为空）直接返回！
   - **附带修复 M2 调度器隐性 Bug**：观察 `scheduler.py` 第 199–206 行，M2 的准入循环检查 `pool.num_free < pool.pages_needed(...)` 时**未累加本轮已准入请求的预留页数 `reserved_pages`**，并发准入多条请求可能超发导致 `allocate` 报错。M3 调度器中必须维护 `avail = pool.num_free + evictable_pages - reserved_pages` 与单步剩余令牌预算 `budget = prefill_chunk_size`。

</div>

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

<div class="intuition-box">

<div class="box-label">Hands-On Guide · 对照内核差异理解 MiniEngine 双后端</div>

在上方交互图谱中切换 **FlashInfer** 与 **FlashAttention-4** 标签页：
- 点击 **FlashInfer**：观察其如何通过统一 Block-Sparse 元数据（`qo_indptr` + `kv_indptr/kv_indices/kv_last_page_len`）同时表达变长 Ragged Prefill、Paged KV 以及小页（`page_size = 16 / 32`）与共享前缀树，这正是 `miniengine` 将 `--attention-backend` 默认设为 `flashinfer` 且在 L4 选用 `--page-size 32` 的底层原因（而标准 `flash_attn` 2.x 二进制包要求 `page_size % 256 == 0`，在小序列下碎片过大）。
- 顺带点击 **Marconi**：对比纯 Transformer KV 页可任意按页切片复用（Part B RadixCache）与 Mamba/SSM 线性状态原地覆写不可切片的本质差异（[Lecture 11](../lec11-hybrid-llms/)）。

</div>

### 2.4 Part A 验收目标与实验设计规范

根据 `milestones/milestone3.md`，Part A 需在 L4 + `Qwen/Qwen3-8B` 上完成三项验证：

1. **CLI 标志**：新增 `--prefill-chunk-size N`（`N = 0` 表示禁用分块，走 Milestone 2 单次全量打包路径）。
2. **OOM 规避实证**：构造一组在 `--prefill-chunk-size 0` 下触发 CUDA OOM（例如增大 `--input-len 4096` 或 `6144` 并提高 `--concurrencies 8` / `16`，使单步打包 $T > T_{\text{OOM}} \approx 16{,}000$）、而启用 `--prefill-chunk-size 512` 后完整跑通的 `bench_serving` 配置；同时截取服务端 `CUDA out of memory` 异常日志、客户端 HTTP 5xx / 流式断连报错，以及分块成功输出的对照截图。
3. **无回归验证（吞吐、延迟与精度）**：选择**真正触发多分块且未分块基线尚不 OOM** 的配置（例如 `--prefill-chunk-size 512` 搭配 `--input-len 4096`，每请求切约 8 块；以及默认 WildChat 负载 `1024 in / 512 out`），在并发度 `1 / 4 / 16` 下对比 `--prefill-chunk-size 0` 与 `512` 的吞吐量、TTFT p50/p99、TPOT p50/p99，并运行 `bench_accuracy --dataset mmlu` 验证准确率在噪声误差范围内完全一致。

---

## <span class="step-badge">Part 3</span> Part B：页对齐 Radix Prefix Cache 与并发防驱逐状态机

### 3.1 四项核心架构约束与“页对齐”硬件铁律

`miniengine/radix_cache.py` 给出了官方骨架，Part B 要求实现「Token 前缀 → 物理 KV 页」映射并满足四项不可违背的约束：

1. **强制页粒度对齐（Page-Granular Matching）**：绝不允许半页共享；
2. **同时缓存 Prompt 与生成输出（Prompt + Generation）**：请求完成后将 `input_ids + output_ids` 的完整页对齐前缀写回缓存树，使多轮对话的下一轮能够直接命中上一轮的助手回复；
3. **与空闲池协同驱逐（Eviction-on-Allocate）**：缓存树持有的物理页不在 `pool._free` 中；`KVMemoryPool.allocate()` 在空闲页不足时先触发 `radix_cache.evict()`，仅在驱逐后仍不足时才抛出 `RuntimeError`；
4. **锁定在途借用页（Pin In-Flight Matches）**：通过 `inc_lock_ref` / `dec_lock_ref` 保护运行期请求借用的整条路径，杜绝执行中被 LRU 驱逐。

为什么 `radix_cache.py` 强制要求每个 `RadixNode` 满足以下不变量？

$$\text{len}(\text{node.key}) \bmod \text{page\_size} == 0, \qquad \text{len}(\text{node.pages}) == \frac{\text{len}(\text{node.key})}{\text{page\_size}}$$

从 HBM 物理寻址与写操作语义可以一眼看穿**半页共享的硬件级灾难**：
设 `page_size = 32`，请求 A 的 Prompt 长 50 tokens，填满整页 `P5`（Token 0–31）和半满尾页 `P9`（Token 32–49，剩余 12 个空槽）。若允许请求 B 共享半满的 `P9`：
- **静默写写覆写（Silent HBM Data Corruption）**：当请求 B 在位置 50 之后分叉出不同提问或进入 Decode 追加新 Token 时，它在内核中计算出的写入槽位是 `slot = P9 * 32 + 50 % 32 = P9 * 32 + 18`。与此同时，请求 A 在 Decode 首步同样向 `P9` 的第 18 号槽位写入它的生成 Token！两路并发的 `append_paged_kv_cache` / `index_copy_` 会直接在 HBM 物理地址上互相覆盖 K/V 向量，模型输出瞬间乱码，却**不会抛出任何 CUDA 报错**。
- **页回收与内核元数据冲突**：`KVMemoryPool.free()` 只能以整页粒度回收，FlashInfer 的 `kv_last_page_len` 也要求每条运行中序列独占自身尾页的可写尾巴。

因此，`match_prefix` 与 `insert_and_return` 均只操作整页倍数 $\lfloor L / P \rfloor P$。请求尾部不足一整页的余数（至多 $P - 1 = 31$ 个 Token）永远留在请求自己的私有尾页中重算，换取 100% 写入安全与零拷贝共享。

### 3.2 页边界节点分裂、锁传播与并发重复页消歧

在 `RadixNode` 中，子节点字典 `children` 以**首完整页的 Token 元组 `tuple(key[:page_size])`** 为键（因为所有节点边长均为 `page_size` 的正整数倍，任何公共前缀比较都以整页为原子步长）。追踪以下包含 **分裂 → 加锁 → 局部驱逐 → 并发插入消歧** 的完整状态机（设 `page_size = 32`）：

```text
[状态 1 · 初始树] 请求 R1 完成（96 tokens = 3 页 [P5, P9, P12]），已插入树中：
  root
   └── Node A: key=[t0..t95] (3 页), pages=[P5, P9, P12], ref_count=0, last_access=10.1

[状态 2 · 节点中部失配触发分裂] 请求 R2 到达，Prompt 为 [t0..t63, u64..u80]（命中前 64 tok = 2 页）：
  1. match_prefix 发现 R2 与 Node A 的公共页对齐前缀 common = 64 < len(Node A.key) = 96。
  2. 立即在 offset = 64 处执行 _split_node(Node A, 64)，拆成父节点 A1（2 页）+ 子节点 A2（1 页）！
  3. match_prefix 返回 MatchResult(matched_pages=[P5, P9], matched_tokens=64, last_node=A1)。
  4. 调度器调用 inc_lock_ref(A1) 沿 parent 指针向上递增 ref_count：

  root
   └── Node A1: key=[t0..t63],  pages=[P5, P9], ref_count=1  ◀── R2 锁定（不可驱逐）
         └── Node A2: key=[t64..t95], pages=[P12], ref_count=0, last_access=10.1  ◀── 未命中尾部，仍可驱逐！

[状态 3 · 池空闲页耗尽，触发 evict(1)]
  • 最小堆仅收集「叶子且 ref_count == 0」节点：Node A2 入堆，弹出后摘除并 pool.free([P12])。
  • 检查父节点 A1：虽已成为新叶子，但 A1.ref_count == 1 > 0 ──▶ 严禁入堆，R2 的借用页绝对安全！

[状态 4 · R2 完成（总长 136 tok，对齐 128 tok = 4 页，page_table = [P5, P9, P21, P22, P23]）]
  1. 调度器先调用 dec_lock_ref(A1)：A1.ref_count 降回 0，同时刷新路径上所有节点的 last_access = now。
  2. 调用 insert_and_return(full_tokens[:128], page_table[:4])：
     • 前 2 页匹配 Node A1：对比 tree_pg 与 caller_pg，均为 [P5, P9]（相等 → 这是借用页，非冗余页！）。
     • 若此前有并发请求 R3 在冷启动期同时算了 [u64..u127] 并抢先插入了 [P30, P31]，则此处检测到
       caller_pg (P21, P22) != tree_pg (P30, P31) → 保留树中原页 [P30, P31]，将 [P21, P22] 收入 redundant_pages！
     • 若无并发冲突，则新建子节点 Node B(key=[u64..u127], pages=[P21, P22], ref_count=0)。
  3. 调度器释放：pool.free(redundant_pages) + 释放未对齐的私有尾页 pool.free(page_table[4:])（即 P23）！
```

<div class="callout">

<strong>避坑指南 · 三个最容易导致生产级崩溃的工程细节</strong>

1. **为什么必须在 `match_prefix` 阶段就分裂节点（SGLang 标准设计）？**
   若不在 `match_prefix` 中分裂而直接锁定原 3 页节点 `Node A`，则未命中的第 3 页 `P12` 也会被迫继承 `ref_count = 1`，导致大量根本没被借用的尾部页白白锁死不可驱逐，在 L4 仅 846 页的紧张池容量下迅速引发假 OOM。分裂后仅锁精准前缀 `A1`，尾节点 `A2` 立即可被 LRU 回收。
2. **绝不能把借用页塞进 `redundant_pages` 释放！**
   只有当某页在树中已有对应前缀且 **`caller_pg != tree_pg`**（并发冷启动请求重复计算了同一前缀，各自分配了不同物理页）时，才应将 `caller_pg` 放入 `redundant_pages` 交由调度器归还池中。若 `caller_pg == tree_pg`，说明该页正是请求起初从树中借来的，归还它会直接造成 **Double Free 与跨请求数据破坏**。
3. **别忘了释放请求末端的未对齐尾页，并同步暴露 `pool.num_evictable`！**
   - 当请求结束时，`page_table` 总长度为 `ceil(L_total / ps)`，而 `insert_and_return` 只接管前 `n_aligned = L_total // ps` 个完整页。如果 `L_total % ps != 0`，最后一个半满私有页 `page_table[n_aligned:]` **未被插入树中**，必须显式调用 `pool.free(page_table[n_aligned:])`，否则每结束一条非对齐请求就永久泄漏 1 页！
   - 核对 `miniengine/server.py` 第 90 行：`/cache_stats` 端点会读取 `getattr(pool, "num_evictable", 0)`。因此在 `KVMemoryPool` 中应实现 `@property def num_evictable(self) -> int`，直接转发 `self.radix_cache.num_evictable_pages() if self.radix_cache else 0`，确保观测指标全部点亮。

</div>

### 3.3 `KVMemoryPool` 与 `RadixCache.evict()` 的物理页守恒与级联驱逐

引入 RadixCache 后，`KVMemoryPool` 中全部 $N_{\text{pages}}$ 个物理页在任意时刻必须严格满足**零泄漏、零重叠的集合划分不变量**：

$$N_{\text{pages}} = \underbrace{1}_{\text{SCRATCH\_PAGE}} + \underbrace{|\texttt{pool.\_free}|}_{\text{立即可分配}} + \underbrace{N_{\text{inflight\_priv}}}_{\text{在途请求私有页}} + \underbrace{N_{\text{cached\_locked}}}_{\text{树中 } \texttt{ref\_count}>0} + \underbrace{N_{\text{cached\_evictable}}}_{\text{树中 } \texttt{ref\_count}=0}$$

- **按需驱逐接入点**：在 `KVMemoryPool.allocate(num_pages)` 中，当 `len(self._free) < num_pages` 时计算缺口 `deficit = num_pages - len(self._free)`；若已挂载 `self.radix_cache`，先执行 `self.radix_cache.evict(deficit)` 将最久未用的页面还入 `_free`，随后再复核 `len(self._free) < num_pages`，仍不足才抛出 `RuntimeError`。
- **最小堆级联 LRU 驱逐算法**：`evict(n_pages_needed)` 使用按 `(last_access, tie_breaker, node)` 排序的最小堆，初始收集所有**无子节点且 `ref_count == 0` 且非 `root`** 的叶节点。每弹出一个叶节点：
  1. 从 `parent.children` 摘除该节点；
  2. 调用 `pool.free(leaf.pages)` 归还物理页，并递减 `_num_cached_pages`、累加 `metrics.total_evicted_pages`；
  3. **向上级联**：若 `parent` 失去该子节点后满足 `parent is not root and not parent.children and parent.ref_count == 0`，立即将 `parent` 压入最小堆参与后续驱逐，直至累计释放 $\ge n_{\text{pages\_needed}}$ 页或堆空为止。
- **为什么 `dec_lock_ref` 必须沿途刷新 `last_access`？** 因为若一个热点前缀曾被长请求锁定，在解锁时将其整条路径的 `last_access` 更新为当前 `time.monotonic()`，可防止刚被高频复用过的前缀因为旧时间戳被 LRU 误杀。

### 3.4 `bench_cache.py` 加速比的定量数学模型（`shared` 与 `multiturn`）

为了透彻理解 `milestone3.md` 中的两项性能硬指标（`shared` 吞吐与 TTFT $\ge 2\times$ 提升；`multiturn` 吞吐与 TTFT $\ge 50\%$ 提升），下面直接对 `benchmark/bench_cache.py` 的真实工作负载推导闭式加速律。

<div class="formula-card">

<div class="box-label">推导 3 · RadixCache 端到端吞吐加速律（Prefill-Decode 阿姆达尔边界）与多轮 $O(M^2)$ 增长律</div>

记关闭缓存时整个工作负载的累计 Prefill 耗时为 $T_P$、累计 Decode 耗时为 $T_D$，Prefill 时间占比 $\alpha = \dfrac{T_P}{T_P + T_D}$；开启缓存后平均 Token 命中率为 $h \in [0, 1)$。由于 RadixCache 仅消除命中前缀的 Prefill 计算，不影响 Decode 耗时 $T_D$，系统端到端吞吐加速比为：

$$S_{\text{throughput}} = \frac{T_P + T_D}{(1 - h) T_P + T_D} = \frac{1}{1 - \alpha h}$$

展开两类官方工作负载的命中率 $h$ 与占比 $\alpha$：

1. **`shared` 工作负载（$K$ 组 $\times$ $N$ 问，共享前缀 $L_p$，独立尾问 $L_q$，页大小 $P = 32$）**：
   - 页对齐可命中前缀长为 $\tilde{L}_p = \lfloor L_p / P \rfloor P$。在并发度 $C$ 下，每组最先并发抵达的 $c_{\text{cold}} \in [1, \min(C, N)]$ 条请求会冷启动未命中，其余 $N - c_{\text{cold}}$ 条请求命中全前缀：
     $$h_{\text{shared}} = \frac{(N - c_{\text{cold}})\,\tilde{L}_p}{N (L_p + L_q)}$$
   - 代入推荐配置（$K = 10, N = 10, L_p = 2000, L_q = 10, P = 32$，预热后单冷启动 $c_{\text{cold}} = 1$）：$\tilde{L}_p = 1984$，$h_{\text{shared}} = \frac{9 \times 1984}{10 \times 2010} \approx \mathbf{88.8\%}$；即便在 `--concurrency 4` 下有 2–3 条同组冷启动并发，命中率仍可达 $69\%\text{–}79\%$。
   - **TTFT 降幅**：命中请求的未命中后缀仅剩 $(L_p - \tilde{L}_p) + L_q \approx 26$ tokens（vs 未开启时的 $2010$ tokens），单请求 Prefill 计算量骤降 $> 50\times$，考虑排队与框架调度开销后仍轻松突破 **$\ge 2\times$（实测常达 $3\times\text{–}8\times$）TTFT 降幅**。
   - **吞吐 $\ge 2\times$ 充要条件**：令 $S_{\text{throughput}} \ge 2 \iff \alpha h \ge 0.5$。当 $L_p = 2000$ 且 `--max-tokens 64` 时，Prefill 占比 $\alpha \approx 0.70\text{–}0.80$，配合 $h \approx 0.75\text{–}0.88$，$\alpha h \approx 0.55\text{–}0.70 \Rightarrow S_{\text{throughput}} \approx 2.2\times\text{–}3.3\times$；而扫描 `--shared-prefix-len` $\in \{200, 500, 2000, 4000\}$ 时，$\alpha$ 与 $h$ 同步单调攀升，加速比呈严格递增曲线。

2. **`multiturn` 工作负载（$S$ 个独立会话 $\times$ $M$ 轮，系统提示词 $L_0 \approx 100$，每轮用户提问 $L_u \approx 15$ + 模型生成 $L_a$）**：
   - 第 $t$ 轮（$t = 0, 1, \dots, M-1$）的输入长度为 $L_t = L_0 + L_u + t(L_u + L_a)$。第 0 轮必冷启动（$h_0 = 0\%$）；第 $t \ge 1$ 轮直接命中前 $t-1$ 轮累计历史（含上一轮助手回复！），单轮命中率随 $t$ 严格爬升：
     $$h_t \approx \frac{\lfloor (L_0 + t(L_u + L_a)) / P \rfloor P}{L_0 + L_u + t(L_u + L_a)} \xrightarrow{t \text{ 增大}} 1 - \frac{L_u}{L_t}$$
   - **为什么必须拉长轮数 $M$ 并控制 `--max-tokens`？** 对全部 $M$ 轮求和，总 Prefill Token 数为：
     $$\sum_{t=0}^{M-1} L_t = M(L_0 + L_u) + \frac{M(M-1)}{2}(L_u + L_a) = \Theta(M^2)$$
     而总生成 Decode Token 数为 $M L_a = \Theta(M)$。因此 Prefill/Decode 比例 $T_P / T_D$ 随轮数 $M$ **线性放大**！在默认 `M = 5, max_tokens = 64` 下总上下文过短，Decode 占据主导导致 $\alpha$ 偏低；调大 `--turns-per-session`（如 `10–15`）并控制 `--max-tokens`（如 `32–64`）即可将 $\alpha$ 推过临界值，稳稳达成 **$\ge 50\%$ 吞吐提升（$S \ge 1.5\times$）与 $\ge 50\%$ TTFT 降低**。
   - **容量天花板校验**：并发活跃会话的工作集总长度必须满足 $C_{\text{sess}} \cdot L_{M-1} < 27{,}072$ tokens（L4 846 可用页），否则并发会话之间互相驱逐历史页，触发多轮 LRU 悬崖坍塌。

</div>

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

<div class="intuition-box">

<div class="box-label">Hands-On Guide · 从 M3 HBM RadixCache 延伸至 M4 HiCache 分层容量边界</div>

在上方交互面板中扫描上下文长度 $L$（`4 K → 32 K → 128 K`）：
- **观察零拷贝 HBM 命中的本质价值**：随着共享前缀从 `4 K` 增长到 `32 K`，重算耗时因 $O(L^2)$ 注意力项急剧膨胀，而 M3 的 HBM RadixCache 命中后**跳过全部重算且传输时间为 0 ms**（仅复制物理页号列表）。
- **直视单卡 HBM 容量墙**：在 L4 上总 KV 池仅能驻留约 `27 K` tokens；一旦多轮或 RAG 活跃前缀超出此阈值，单层 HBM RadixTree 将发生频繁 LRU 驱逐——这正是 [Milestone 4 Track 1 (HiCache)](../milestone4-advanced/) 与 [Lecture 09](../lec09-context-management/) 将淘汰页进一步下沉到 CPU DRAM（PCIe 拉取仍远快于重算）的直接工程动因。

</div>

### 3.5 Part B 官方脚手架与接口契约核对

仓库已在以下文件中预置了观测脚手架，接线时必须保证字段名完全对齐：

| 文件位置 | 已有脚手架 | 学生需要补全的接线动作 |
| :--- | :--- | :--- |
| `miniengine/core.py` | `Request.cache_hit_tokens: int = 0` | 调度器在 `match_prefix` 命中后写入 `req.cache_hit_tokens = result.matched_tokens` |
| `miniengine/server.py` | `GET /cache_stats` 与 `usage.cache_hit_tokens` | 在 `Engine` 上暴露 `self.radix_cache`（禁用时设为 `None`），在 `KVMemoryPool` 上暴露 `num_evictable` 属性 |
| `miniengine/radix_cache.py` | `CacheMetrics`、`RadixNode`、`MatchResult`、`RadixCache` 存根 | 补全全部 `TODO` 方法并实时维护 `CacheMetrics` 五项计数器 |
| `miniengine/__main__.py` | Milestone 2 CLI 参数 | 新增 `--prefill-chunk-size`（默认 `0` 或按需设置）与 `--disable-radix-cache`（`action="store_true"`，默认开启缓存） |
| `benchmark/bench_cache.py` | `shared` / `multiturn` 双工作负载与分组/分轮报表 | 运行 cache-on vs `--disable-radix-cache` 对比并记录全套指标 |

---

## <span class="step-badge">Part 4</span> Bonus：Decode-Time Retraction（抢占回退协议）

### 4.1 为什么开启 Chunked Prefill + RadixCache 仍会发生 Decode OOM？

准入控制时，调度器只能检查待准入请求**当前 Prompt 或单个 Chunk** 所需的增量页数。但 Decode 阶段的页面增长是**运行时动态且不可预测的**：
- 一条请求可能在生成 12 个 Token 后遇到 `<|im_end|>` 结束，也可能一口气生成 2048 个 Token（额外消耗 64 页）；
- 若准入阶段为每条请求保守预留 `max_new_tokens` 的最坏情况页数，并发度会被瞬间压垮（在 L4 846 页池上，1024+2048 = 96 页/请求，并发上限直接跌至 8 条）；
- 因此现代推理引擎均采用**乐观准入（Optimistic Admission）+ 运行期抢占（Preemption / Retraction）**。当多条并发 Decode 请求同时跨过 32-token 页边界，调用 `pool.allocate(1)` 经 `radix_cache.evict()` 仍无法凑齐 1 页时，必须启动 **Retraction** 避免进程崩溃。

### 4.2 牺牲者选择策略（Victim Selection Policy）

当 `paged_batched_decode`（或半途 Chunked Prefill）捕获到 KV 池耗尽信号时，调度器从活跃集合中选择牺牲者，释放其页面直至缺口被填平：

| 策略 | 选择准则 | 算力浪费与尾延迟特性 | 推荐场景 |
| :--- | :--- | :--- | :--- |
| **FIFO（最老请求）** | 抢占最早进入 `running` 的请求 | **最差**：老请求已投入最多 Prefill/Decode 算力且距完成仅一步之遥，抢占它浪费最大并制造极端长尾 | 严禁用于默认策略 |
| **LIFO / Youngest（最晚加入）** | 优先抢占尚在半途 Chunked Prefill（0 生成 Token）的请求，其次选最新进入 `running` 的请求 | **推荐默认策略**：① 损失的已算步数最少；② 0 输出请求无需拼接历史重算；③ 天然抑制新到达请求挤垮在途老请求 | 通用在线服务、L4 紧张显存池首选 |
| **Largest Remaining Work** | 估算 `max_new_tokens - num_output_tokens` 最大者 | 在短/长生成混合负载下可让短请求尽快释放整批页，但需配合抢占次数上限防止长请求无限饥饿 | 输出长度高度异质负载 |

### 4.3 零泄漏、零双释、输出一致的五步回退状态机

Decode Retraction 与 RadixCache 交互时极易触发隐蔽的内存破坏。严密的状态机必须按以下严格顺序执行：

1. **先解除前缀锁，严禁释放借用页**：
   设牺牲者 `victim` 借用了 `matched_pages = victim.cache_hit_tokens // page_size` 个缓存页，对应锁节点 `state.cache_last_node`。必须**先调用 `radix_cache.dec_lock_ref(state.cache_last_node)`**，随后**仅释放请求私有分配的后半段页面**：
   ```python
   private_pages = state.page_table[matched_pages:]
   pool.free(private_pages)
   ```
   前 `matched_pages` 个页仍由 RadixTree 合法托管；若内存缺口仍未填满，随后调用的 `pool.allocate()` 会自动经由 `radix_cache.evict()` 以 LRU 安全回收无锁缓存页，彻底杜绝双释（Double Free）或踩踏同前缀并发请求。
2. **清理引擎内部页表状态**：从 `engine._paged_state` 弹出 `victim.request_id`，防止脏状态残留。
3. **保留已流式输出的上下文连续性**：
   - **情形 A（已产出 $g \ge 1$ 个 Token，即 `len(victim.output_ids) > 0`）**：客户端已经通过 SSE 收到了这 $g$ 个 Token！重新准入时，绝对不能丢弃 `output_ids` 重新从 `input_ids` 采样，而必须将 **`effective_prompt = victim.input_ids + victim.output_ids`** 整体作为待 Prefill 序列（甚至还能顺便命中 RadixCache 前缀！），重建全部 KV 后从末位采样第 $g + 1$ 个 Token 无缝接续流式输出，同时保持 `num_output_tokens` 计数不变以准确遵守 `max_new_tokens`。
   - **情形 B（尚处于半途 Chunked Prefill，`len(victim.output_ids) == 0`）**：直接重置其 `prefill_offset = 0`、`cache_hit_tokens = 0` 即可，无客户端输出一致性包袱。
4. **放回等待队列并抑制活锁抖动（Anti-Thrashing）**：
   将 `victim.status` 重置为 `RequestStatus.WAITING` 并用 `self.waiting.appendleft(victim)` 插回队首以保障公平性。**关键防抖措施**：若本步刚发生过 Retraction，必须在当前步（乃至空闲+可驱逐页恢复到安全水位如 $\ge \text{safety\_margin}$ 页之前）**暂停准入新请求**，否则下一步刚释放出来的页面又立刻被重入的 `victim` 吃光并再次触发 Retraction，陷入死循环活锁（Livelock）。
5. **复现与验证**：构造高并发长生成负载（如调低 `--kv-pool-gb` 或在默认 `--mem-fraction-static 0.85` 下运行 `bench_serving --input-len 512 --output-len 1024 --randomness 1.0 --concurrencies 24` 且 `--max-running 32`），使总峰值 Token $24 \times 1536 = 36{,}864 > 27{,}072$（846 页），即可在无 Retraction 时 100% 复现 Decode 期 `KV pool exhausted`，并在启用 Retraction 后稳定 100% 完赛。

---

## <span class="step-badge">Part 5</span> 官方启动命令与 9 项 Gradescope 验收清单

### 5.1 标准启动命令（NVIDIA L4 + `Qwen/Qwen3-8B`）

```bash
# Milestone 2 基线（用于 Part A 与 Part B 对照）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32

# Milestone 3 完整模式（Part A 分块 512 + Part B RadixCache 默认开启）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512

# Milestone 3 仅关闭前缀缓存（Part B 对照基线）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512 \
  --disable-radix-cache
```

### 5.2 Gradescope PDF 报告交付逐项核对表

所有基准须统一在 **NVIDIA L4** 与 **`Qwen/Qwen3-8B`** 上运行，附终端截图与量化汇总表：

| 序号 | 所属模块 | 评测命令与对照配置 | 核心通过门槛与报告必写要点 |
| :---: | :--- | :--- | :--- |
| **1** | Part A | `bench_serving` 高输入/高并发 OOM 配置：`--prefill-chunk-size 0` vs `512` | 展示未分块的服务端 CUDA OOM 日志 + 客户端 HTTP 5xx/断连，以及分块后的成功完赛 |
| **2** | Part A | `bench_accuracy --dataset mmlu`：`--prefill-chunk-size 0` vs `512` | MMLU 准确率在噪声范围内一致，证明跨块 `position_ids` 与因果掩码无精度回归 |
| **3** | Part A | `bench_serving`（含触发多分块的长输入与默认负载）在 conc `1 / 4 / 16`：`0` vs `512` | 吞吐、TTFT p50/p99、TPOT p50/p99 持平；**显式论证 `chunk_size` 与 `input_len` 选型**（Roofline 403 拐点 vs 3 GB 激活红线） |
| **4** | Part B | `bench_cache.py --workload shared` 固定配置（如 `10×10`，`--shared-prefix-len 2000 --concurrency 4`）：cache-on vs `--disable-radix-cache` | 汇报 Wall time、吞吐、TTFT p50/p99 与命中率；**吞吐提升 $\ge 2\times$ 且 TTFT 降低 $\ge 2\times$** |
| **5** | Part B | `bench_cache.py --workload shared` 扫描 `--shared-prefix-len` $\in \{200, 500, 2000, 4000\}$（cache-on） | 证明加速比随共享前缀长度单调放大 |
| **6** | Part B | `bench_cache.py --workload multiturn`（cache-on vs off），含逐轮明细表 | Turn 0 命中率 0% 且逐轮递增；长会话配置下**整体吞吐提升 $\ge 50\%$ 且 TTFT 降低 $\ge 50\%$** |
| **7** | Part B | `bench_serving` 默认 WildChat 负载（低前缀共享），conc `1 / 4 / 16`：默认 vs `--disable-radix-cache` | 吞吐、TTFT、TPOT 均在噪声范围内无回归，证明前缀树查插与 LRU 开销可忽略 |
| **8** | Bonus | Decode 期 OOM 触发负载（无 Retraction） | 截取无 Retraction 时的 `KV pool exhausted` 失败现场 |
| **9** | Bonus | 相同负载（启用 Retraction） | 展示成功完赛截图，并详述牺牲者选择策略及半途分块、锁定缓存页等边界处理设计 |

<div class="takeaway">

**Milestone 3 核心系统洞见**：Chunked Prefill 与 Radix Prefix Cache 并非孤立补丁，而是共同围绕**固定容量分页池**（`KVMemoryPool`）构建的两大控制平面——前者通过限制单步 $q$-token 预算（在 L4 上取 $C \in [512, 1024]$，严格高于 403.3 的 Roofline 拐点且远低于 3 GB 激活红线）封死了前向激活峰值并实现增量准入；后者通过页对齐前缀树、节点分裂锁与按需 LRU 驱逐消除了 $O(L + L^2)$ 重复计算；叠加 Decode Retraction 后，引擎在物理显存紧约束下获得了完整的过载自愈能力。

</div>

---

## <span class="step-badge">Exercises</span> 实战参考实现与工程排错自测

{% details 自测练习 1：完整实现页对齐 `RadixCache`（含分裂、锁计数、并发重复页消歧与级联 LRU 驱逐） %}

以下参考实现可直接填入 `miniengine/radix_cache.py` 骨架，完整满足页对齐不变量、`CacheMetrics` 统计埋点、节点中部失配分裂与级联 LRU 驱逐：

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
        first_page_key = tuple(new_child.key[: self.page_size])
        node.children = {first_page_key: new_child}
        return node

    def _common_aligned_len(self, a: list[int], b: list[int], start_b: int) -> int:
        """按 page_size 粒度返回最长公共前缀 Token 数。"""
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
        now = time.monotonic()
        node.last_access = now
        matched_pages: list[int] = []
        pos = 0

        while pos < aligned_len:
            edge_key = tuple(tokens[pos : pos + ps])
            child = node.children.get(edge_key)
            if child is None:
                break
            common = self._common_aligned_len(child.key, tokens, pos)
            if common < len(child.key):
                # 中部页边界失配：立刻分裂，保证后续 inc_lock_ref 只锁命中前缀
                child = self._split_node(child, common)
                matched_pages.extend(child.pages)
                pos += common
                node = child
                node.last_access = now
                break
            matched_pages.extend(child.pages)
            pos += common
            node = child
            node.last_access = now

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

            # 仅当并发请求重复分配了不同物理页 (caller_pg != tree_pg) 时才判为冗余页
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
            edge_key = tuple(leaf.key[: self.page_size])
            parent.children.pop(edge_key, None)

            if leaf.pages:
                self.pool.free(leaf.pages)
                n_freed = len(leaf.pages)
                freed += n_freed
                self._num_cached_pages -= n_freed
                self.metrics.total_evicted_pages += n_freed

            # 父节点变为无子且无锁叶节点时，级联入堆继续向上驱逐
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

**接入检查清单**：
- `KVMemoryPool.__init__` 增加可选 `self.radix_cache = None`；`allocate(n)` 在不足时先调 `self.radix_cache.evict(n - len(self._free))`；暴露 `@property def num_evictable(self) -> int` 供 `/cache_stats` 使用。
- `Engine.free_paged_state` 拆分为「正常完结回写（`dec_lock_ref` → `insert_and_return` → 释放 `redundant_pages` 与未对齐尾页）」和「抢占释放私有页（`dec_lock_ref` → 仅释放 `page_table[matched_pages:]`）」两条清晰路径。

{% enddetails %}

{% details 自测练习 2：定量计算 `bench_cache.py --workload multiturn` 的参数配置，如何在 L4 上稳定达标 +50% 吞吐且不触发 LRU 抖动？ %}

**问题**：查看 `benchmark/bench_cache.py`，默认参数为 `--num-sessions 16 --turns-per-session 5 --concurrency 8 --max-tokens 64`。为什么直接跑默认参数往往达不到「整体吞吐提升 $\ge 50\%$」？应如何推导既达标又不超出 L4 容量上限的参数？

**定量推导**：
1. **默认参数瓶颈核算**：
   - `session_system_prompt` 约 $L_0 \approx 100$ tokens，每轮用户提问 $L_u \approx 15$ tokens，回复上限 $L_a = 64$ tokens（每轮增长 $\Delta \approx 79$ tokens）。
   - 第 0 至第 4 轮的 Prompt 长度依次约为 `115, 194, 273, 352, 431` tokens，5 轮累计仅 $1{,}365$ 个 Prompt Token，而累计 Decode 生成 $5 \times 64 = 320$ 个 Token。
   - 在 L4（300 GB/s）上，8 并发 Decode 单步耗时约 $18\text{–}22\text{ ms}$，320 步耗时约 $6.0\text{ s}$；而总计 $1{,}365$ tokens 的 Prefill 耗时仅约 $0.2\text{ s}$。Prefill 占比 $\alpha < 5\%$，即便命中率 100%，总吞吐上限也仅为 $1 / (1 - 0.05) = 1.05\times$！
2. **调参求解 $\alpha h \ge 1/3$（即 $S \ge 1.5\times$）**：
   - 增大 `--turns-per-session` 至 $M = 16\text{–}20$，同时适当收紧 `--max-tokens` 至 `32`（`bench_cache.py` 第 458 行明确提示：“Lower values shift the bench toward prefill-dominated”），或增加轮数使单会话末轮长度达到 $L_{M-1} \approx 1200\text{–}1800$ tokens：
     - 此时单会话总 Prompt Token 数 $\sum_{t=0}^{M-1} L_t \approx 12{,}000\text{–}18{,}000$ tokens，而总生成仅 $M \times 32 \approx 512\text{–}640$ tokens；
     - 在低/中并发（如 `--concurrency 4` 或 `8`）下，$T_P$ 占比大幅跃升至 $45\%\text{–}60\%$，配合后程超过 $85\%$ 的平均缓存命中率 $h$，$\alpha h \approx 0.40\text{–}0.50 \Rightarrow S \approx \mathbf{1.67\times\text{–}2.0\times}$，同时 TTFT p50 降幅轻松超过 **65%**。
3. **验证 L4 工作集容量红线**：
   - L4 可用池容量为 $846 \times 32 = 27{,}072$ tokens。
   - 当 `--concurrency 8` 且单会话末轮峰值 $L_{M-1} \approx 1{,}600$ tokens 时，全部 8 条并发活跃会话的常驻总工作集仅 $8 \times 1{,}600 = 12{,}800\text{ tokens} \approx 47\%$ 池容量，**完全不会发生并发会话间的 LRU 驱逐抖动**，保证逐轮命中率曲线从 Turn 0 的 `0.0%` 单调平滑爬升至 `90%+`。

{% enddetails %}

{% details 自测练习 3：逐字段验算半命中请求在 Chunk 2 的 FlashInfer 与 FlashAttention 元数据 %}

**场景**：`page_size = 32`，batch 中同时打包了两条正在执行 Chunked Prefill 的请求：
- **Req 0**：Prompt 总长 $1000$，Radix 命中 $128$ tokens（借用 4 页 `[P2, P3, P4, P5]`），已完成 Chunk 1（$512$ tokens，写入 16 页 `[P10..P25]`，故当前 `offset = 640`）。本步执行最后一个分块 Chunk 2：`chunk_len = 360`，完成后总 KV 长 `kv_len = 1000`，需增量申请 $\lceil 1000/32 \rceil - 20 = 32 - 20 = 12$ 页 `[P30..P41]`。
- **Req 1**：Prompt 总长 $900$，无缓存命中（`offset = 0`）。本步分配剩余预算 `chunk_len = 152`（因为 `512 - 360 = 152`），完成后 `kv_len = 152`，需申请 $\lceil 152/32 \rceil = 5$ 页 `[P50..P54]`。

**请核对本步前向传给模型与注意力内核的 7 个关键张量值**：
1. 打包总长度 $T = 360 + 152 = 512$（精准卡死在 `--prefill-chunk-size 512` 预算上）。
2. `position_ids`：`[640, 641, ..., 999, 0, 1, ..., 151]`（两段各自从自身 `offset` 起算）。
3. `logits_indices`：`[359]`（**只有 Req 0 完成全部 1000 个 Prompt Token，仅抽取 Req 0 末位隐状态采样首 Token**；Req 1 尚余 $748$ 个未算 Token，绝不入 `logits_indices`！）。
4. FlashInfer `qo_indptr`：`[0, 360, 512]`；`batch_indices`：`[0]*360 + [1]*152`；`positions` 与 `position_ids` 完全一致。
5. FlashInfer `kv_indptr`：`[0, 32, 37]`（Req 0 共 32 页，Req 1 共 5 页）；`kv_indices`：`[P2..P5, P10..P25, P30..P41, P50..P54]`；`kv_last_page_len`：`[(1000-1)%32+1, (152-1)%32+1] = [8, 24]`。
6. FlashAttention `cu_seqlens_q`：`[0, 360, 512]`；`cu_seqlens_k`：`[0, 1000, 1152]`（二者严格不等！）。
7. 状态更新：前向结束后，Req 0 的 `cache_seq_len = 1000` 并采样首 Token 进入 `running`；Req 1 的 `cache_seq_len = 152`，留驻半途 Prefill 队列等待下一轮继续推进 `[152, 664)`。

{% enddetails %}

{% details 自测练习 4：排查一次 Decode Retraction 中的三大致命内存与一致性故障 %}

**场景**：`page_size = 32`。请求 R 命中 512 tokens（借用 RadixCache 16 页 `[P10..P25]`，锁节点 `N`），随后通过 Chunked Prefill 算完尾部 100 个 Prompt Token（新申请 4 个私有页 `[P80..P83]`，尾页填 4 槽），再在 Decode 阶段生成 30 个 Token 并实时流式发给客户端（共跨过 1 次页边界新申请私有页 `P95`）。第 31 步 Decode 申请新页时池耗尽触发 Retraction，选中 R 为牺牲者。

**排查以下 3 种错误实现的故障后果与正解**：
1. **错误 A：直接 `pool.free(state.page_table)` 释放全部 21 页**。
   - **故障**：前 16 页 `[P10..P25]` 仍归 RadixNode `N` 及其祖先所有（且可能正被其他并发请求读取）。释放后这些页被重新分配并覆写，立刻引发**跨请求 KV 污染与 `_free` 链表双释（Double Free）**。
   - **正解**：先 `radix_cache.dec_lock_ref(N)`，再仅切片释放私有页 `pool.free(state.page_table[16:])`（即 `[P80, P81, P82, P83, P95]` 共 5 页）。
2. **错误 B：忘记调用 `dec_lock_ref(N)`**。
   - **故障**：节点 `N` 及其祖先的 `ref_count` 永久无法归零，形成不可驱逐的“僵尸页（Zombie Pages）”，池有效容量随运行持续萎缩直至不可恢复的真 OOM。
3. **错误 C：重入等待队列时清空 `R.output_ids`，或重准入时只对 `R.input_ids` 做 Prefill**。
   - **故障**：客户端已经收到前 30 个生成 Token。清空 `output_ids` 会使后半段文本与已输出的前 30 个 Token 语义断裂；保留 `output_ids` 却只 Prefill `input_ids` 则导致后续 Decode 的 `position_ids` 与 KV 缺失这 30 个 Token 的历史。
   - **正解**：保留 `R.output_ids`，重准入时对完整序列 `R.input_ids + R.output_ids` 执行 Radix 查找与 Chunked Prefill，重建完整 KV 后再从末位采样第 31 个 Token 接续推送。

{% enddetails %}
