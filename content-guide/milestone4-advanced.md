本指南对应 **Stanford CS349D（Spring 2026）Milestone 4** 官方实验规范与 **Lecture 19 期末项目展示**，围绕 `miniengine/` 全栈实现（`core.py`、`model.py`、`engine.py`、`kv_memory_pool.py`、`radix_cache.py`、`scheduler.py`、`sampler.py`、`__main__.py`）与评测基准（`bench_serving.py`、`bench_cache.py`、`bench_accuracy.py`）展开。在 [Milestone 1](../milestone1-batching/) 至 [Milestone 3](../milestone3-chunked-radix/) 完成连续批处理、静态分页 KV 池、`torch.compile` + CUDA Graphs、分块预填充与 Radix 前缀缓存之后，Milestone 4 要求选择以下三条工业级前沿赛道之一，完成从系统设计、代码落地到定量评估的端到端交付。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Track 1 · HiCache 分层 KV 缓存</div>
    <p>突破 L4 上 27,072 tokens 的 HBM 容量墙：用锁页 CPU DRAM 承接 GPU 驱逐页，借助独立 CUDA Stream 异步重叠 D2H/H2D 传输，消除多轮命中率悬崖。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Track 2 · 投机解码</div>
    <p>突破低并发单 token 解码的显存带宽墙：用 <code>Qwen3-0.6B</code> 串行草拟 $K$ 步，由 <code>Qwen3-8B</code> 单次前向并行验证 $K+1$ 位，守住无损拒绝采样与 KV 回滚不变量。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Track 3 · 自主系统提案</div>
    <p>瞄准真实可量化瓶颈（调度、算子、批处理、量化、受限解码、多 LoRA 等），交付「定量动机 + 目标场景 ≥20% 收益 + 非目标回归审计」硬门禁三元组。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">交付审计与 Lecture 19 展示</div>
    <p>统一在 NVIDIA L4 与 <code>Qwen/Qwen3-8B</code> 基线上完成页守恒断言、NSight 异步流剖析与跨页投机压测，按严格因果闭环组织 Gradescope 报告与展示。</p>
  </div>
</div>

---

## <span class="step-badge">Part 1</span> 基线铁律、L4 硬件边界与三赛道总览

### 1.1 Milestone 3 默认基线约束与代码底座

Milestone 4 明确要求：**所有赛道必须直接叠加在完整的 Milestone 3 默认引擎之上**（静态分页 KV 池 + 分块预填充 `--prefill-chunk-size` + 默认启用的 `RadixCache`）。不得为简化实现而关闭分块预填充或前缀缓存——全部对照基线均为 **Milestone 3 默认配置**。

先从 `miniengine/` 现有模块切面锁定扩展接口：

| 模块文件 | 现有核心职责 | Milestone 4 扩展锚点 |
| :--- | :--- | :--- |
| `miniengine/__main__.py` | 解析 CLI 参数，构造 `Engine` 与 `Scheduler` 并启动 FastAPI | 新增 `--cpu-cache-size-gb` / `--hicache-overlap`（Track 1）、`--speculative-draft-model` / `--speculative-num-draft-tokens`（Track 2）或自定义规范标志（Track 3） |
| `miniengine/core.py` | 定义 `Request`、`SamplingParams`、`TokenOutput` 与 `cache_hit_tokens` | 扩展投机统计计数（接受长度、目标前向数）或调度优先级/租户元数据 |
| `miniengine/kv_memory_pool.py` | 静态预分配页主序 `(num_pages, page_size, num_kv_heads, head_dim)` GPU 池，保留 `SCRATCH_PAGE = 0` | 旁路构造对称布局的锁页 `CPUKVMemoryPool`（Track 1），或在验证回滚时即时 `free()` 多余物理页（Track 2） |
| `miniengine/radix_cache.py` | 页对齐 `RadixNode`、`match_prefix`、`inc_lock_ref` / `dec_lock_ref`、`insert_and_return`、`evict` | 演进为 GPU+CPU 双层 `HiRadixTree`（Track 1），或结合前缀亲和调度（Track 3） |
| `miniengine/model.py` | 纯 PyTorch `CausalLM`（GQA + QK-Norm + RoPE + SwiGLU），支持 `FlashInferContext` 与 `flash_attn_varlen_func` | 为 EAGLE-3 透出最后一层隐状态，或为树状验证提供自定义掩码注意力分支（Track 2 Bonus） |
| `miniengine/engine.py` | 权重加载、`_compute_kv_pool_bytes`、`_PagedState`、`paged_batched_prefill`、`paged_batched_decode`、`CudaGraphRunner` | 承载双模型加载顺序、独立验证前向 `paged_verify_step`（Track 2）或异步传输流事件同步（Track 1） |
| `miniengine/sampler.py` | `repetition_penalty` → `temperature` → `top_k` → `top_p` → `softmax` / `argmax` | 抽离共享概率分布变换函数，确保草稿分布 $q$ 与目标分布 $p$ 经过完全一致的过滤流水线（Track 2） |
| `miniengine/scheduler.py` | 后台线程 `step()` 循环：准入预填充 → 批量解码 → 退休回收 | 接入 HiCache 延迟释放轮询（Track 1）、Decode 投机状态机（Track 2）或定制优先级/公平性调度器（Track 3） |

### 1.2 NVIDIA L4 硬件账本与两堵硬物理墙

在课程统一平台 **NVIDIA L4**（24 GB GDDR6，显存带宽 $B_{\text{mem}} = 300\text{ GB/s}$，BF16 峰值算力 $F_{\text{peak}} = 121\text{ TFLOPS}$）与 **`Qwen/Qwen3-8B`** 下，`Engine._compute_kv_pool_bytes` 与 `KVMemoryPool.from_budget` 直接决定了两条 M1–M3 无法逾越的物理上限。

<div class="formula-card">

<div class="box-label">基准硬件账本 · Qwen/Qwen3-8B @ NVIDIA L4，<code>--mem-fraction-static 0.85 --page-size 32</code></div>

1. **模型结构超参数**（BF16 精度，单元素 $b = 2\text{ B}$）：
   - 层数 $L_{\text{layers}} = 36$，隐藏维 $H = 4096$，SwiGLU 中间维 $d_{\text{inter}} = 12288$；
   - Query 头数 $H_q = 32$，KV 头数 $H_{\text{kv}} = 8$（GQA 分组比 $4:1$），单头维 $d_h = 128$，词表 $V = 151{,}936$，总参数量 $N_{\text{param}} \approx 8.19 \times 10^9$。

2. **单 Token 与单页 KV 显存体积**（对应 `KVMemoryPool.from_budget` 第 175 行）：
   $$m_{\text{KV}} = 2 \cdot L_{\text{layers}} \cdot H_{\text{kv}} \cdot d_h \cdot b = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = \mathbf{144\text{ KiB/token}}$$
   $$\text{Bytes}_{\text{page}}(P = 32) = 32 \times 147{,}456\text{ B} = 4{,}718{,}592\text{ B} = \mathbf{4.5\text{ MiB/page}}$$

3. **静态 GPU KV 池可用容量**（按 `engine.py` 中十进制 $1\text{ GB} = 10^9\text{ B}$ 口径计算）：
   - 静态预算上限：$24.0\text{ GB} \times 0.85 = 20.4\text{ GB}$；
   - 权重加载完成后 `used = total - free ≈ 16.4 GB`（BF16 权重 $\approx 16.38\text{ GB}$ + CUDA 上下文）；
   - 分配给 `KVMemoryPool` 的字节预算：$\text{Bytes}_{\text{budget}} = 20.4 - 16.4 = \mathbf{4.0\text{ GB}}$；
   - 总页数与扣除保留槽 `KVMemoryPool.SCRATCH_PAGE = 0`（专供 CUDA Graph 填充写入）后的有效容量：
     $$N_{\text{pages}} = \left\lfloor \frac{4.0 \times 10^9}{4{,}718{,}592} \right\rfloor = 847\text{ 页} \implies N_{\text{usable}} = \mathbf{846\text{ 页}}, \qquad C_{\text{tokens}} = 846 \times 32 = \mathbf{27{,}072\text{ tokens}}$$

4. **L4 屋顶线算术强度拐点（Ridge Point）**：
   $$I_{\text{ridge}}^{\text{L4}} = \frac{F_{\text{peak}}^{\text{L4}}}{B_{\text{mem}}^{\text{L4}}} = \frac{121 \times 10^{12}\text{ FLOP/s}}{300 \times 10^{9}\text{ B/s}} \approx \mathbf{403.3\text{ FLOPs/Byte}}$$

</div>

<div class="intuition-box">

<div class="box-label">第一性原理 · 两堵物理墙如何直接催生 Track 1 与 Track 2</div>

- **容量墙（Capacity Wall → Track 1 HiCache）**：单张 L4 仅能静态缓存 $27{,}072$ tokens。面对深度多轮对话、高并发会话或大语料 RAG，一旦活跃工作集超过该上限，纯 HBM `RadixCache` 就会陷入循环驱逐（LRU Thrashing），命中率发生断崖式坍塌。
- **带宽墙（Bandwidth Wall → Track 2 Speculative Decoding）**：在 `conc=1` 的自回归 Decode 中，每生成 1 个 token 必须全量搬运 $2 N_{\text{param}} \approx 16.4\text{ GB}$ 权重，而仅执行 $2 N_{\text{param}} \approx 16.4\text{ GFLOPs}$ 乘加运算，算术强度 $I = \frac{2 N_{\text{param}}}{2 N_{\text{param}}} = 1\text{ FLOP/Byte} \ll 403.3$。Tensor Core 利用率不足 $0.25\%$，每步延迟被硬锁在 $\approx 16.4 / 300 \approx 54.7\text{ ms}$ 的显存读取下界上。

</div>

### 1.3 三条赛道验收标准速查

| 赛道 | 主题与核心参考 | 针对瓶颈 | 满分底线（Full-Credit Bar） | 加分项（Bonus） |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1** | **HiCache**：GPU + CPU 分层 Radix KV 缓存（[SGLang HiCache](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/)） | HBM 容量墙（27K tokens） | 在 `bench_cache --workload multiturn` 上复现纯 GPU 命中率悬崖（如第 1 轮 $\ge 70\%$、末轮 $< 20\%$）；启用 $\ge 10\times$ CPU 池后全轮次命中率维持高位；端到端零错误跑通 | 实现 `--hicache-overlap`（独立流异步重叠）并给出实证；或实现 $>20\%$ 端到端吞吐 / TTFT 净提升 |
| **Track 2** | **投机解码**：小草稿模型 + 大目标模型并行验证（[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)） | 低并发 Decode 带宽墙（$I \approx 1$） | MMLU 准确率在基线 $\pm 1\text{ pp}$ 内且贪婪逐 token 一致；`conc=1` 下平均接受长度 $\ge 2.0$ 并给出不同 $K$ 扫描；实测每 token 目标前向次数 $\approx 1/\mathbb{E}[\tau] \ll 1.0$ | 三选一：(a) 树状验证提升接受长度；(b) 接入 EAGLE-3 头（`AngelSlim/Qwen3-8B_eagle3`）；(c) `conc=1` 下 TPOT 净降幅 $\ge 20\%$ |
| **Track 3** | **自主提案**：调度 / 内核 / 批处理 / 量化 / 受限解码 / 多 LoRA 等 | 任意可量化引擎瓶颈 | 三元组齐备：(1) 场景重要性定量论据；(2) 目标场景吞吐或延迟（p50/p99）提升 $\ge 20\%$；(3) 非目标场景及默认 `bench_serving` 回归分析 | 无单独加分栏（底线标准本身更高，按系统深度与分析严谨度评定） |

---

## <span class="step-badge">Part 2</span> Track 1：HiCache 分层 KV 缓存（GPU + CPU）

关于分层缓存的集群级演进（RDMA / NVMe / Mooncake）可对照 [Lecture 09 · 上下文管理](../lec09-context-management/)；Milestone 4 聚焦单机 **GPU + CPU 两层架构**的完整落地。

### 2.1 第一性原理推导：PCIe H2D 重载 vs GPU 从头重算

CPU 内存容量通常比同机 GPU HBM 大 $10\text{–}100\times$，但分层缓存是否划算取决于一个硬物理不等式：**通过 PCIe 将命中前缀的 KV 从主机 DRAM 搬回 GPU 的耗时，必须显著小于在 GPU 上重算该前缀 Prefill 的耗时**。

<div class="formula-card">

<div class="box-label">推导 1 · PCIe H2D 传输延迟与 GPU Prefill 重算延迟的解析对比</div>

设命中前缀长度为 $L$ tokens，目标模型为 `Qwen/Qwen3-8B`（$N_{\text{param}} = 8.19 \times 10^9$，$L_{\text{layers}} = 36$，$H_q = 32$，$H_{\text{kv}} = 8$，$d_h = 128$，BF16 $b = 2\text{ B}$）：

1. **KV 搬运体积与 PCIe H2D 延迟**（严格线性 $O(L)$）：
   $$V_{\text{KV}}(L) = L \cdot m_{\text{KV}} = 147{,}456 \cdot L\text{ B} \approx 1.475 \times 10^{-4} \cdot L\text{ GB}$$
   设实测锁页 PCIe 有效吞吐为 $B_{\text{PCIe}}$（PCIe Gen4 x16 约 $24\text{–}26\text{ GB/s}$，PCIe Gen5 x16 约 $50\text{ GB/s}$），则重载延迟为：
   $$T_{\text{H2D}}(L) = \frac{V_{\text{KV}}(L)}{B_{\text{PCIe}}} = \frac{1.475 \times 10^{-4} \cdot L}{B_{\text{PCIe}}}\text{ s}$$

2. **从头 Prefill 重算 FLOPs 与耗时**（由线性项 $O(L)$ 与因果注意力项 $O(L^2)$ 构成）：
   - **全部线性投影与 SwiGLU MLP**：每个参数对每个 token 执行 1 次乘加（2 FLOPs），贡献 $2 N_{\text{param}} L$；
   - **因果自注意力**：每层每个 Query 头需计算 $QK^T$ 与 $PV$ 两次矩阵乘，因下三角因果掩码仅保留 $\frac{L^2}{2}$ 个有效配对，每次长度 $d_h$ 的内积消耗 $2 d_h$ FLOPs：
     $$\text{FLOPs}_{\text{attn}}^{\text{causal}}(L) = L_{\text{layers}} \cdot H_q \cdot 2 \cdot \left(\frac{L^2}{2} \cdot 2 d_h\right) = 2 L_{\text{layers}} H_q d_h L^2$$
     代入参数得 $2 \times 36 \times 32 \times 128 \cdot L^2 = 2.949 \times 10^5 \cdot L^2\text{ FLOPs}$；
   - **总计算量与 L4 耗时**（设 GPU 有效计算吞吐为 $F_{\text{eff}}$，L4 实际可达 $65\text{–}85\text{ TFLOPS}$）：
     $$\text{FLOPs}_{\text{prefill}}(L) = 1.638 \times 10^{10}\,L + 2.949 \times 10^{5}\,L^2, \qquad T_{\text{recomp}}(L) = \frac{\text{FLOPs}_{\text{prefill}}(L)}{F_{\text{eff}}}$$

3. **重载相对重算的理论加速比**：
   $$\frac{T_{\text{recomp}}(L)}{T_{\text{H2D}}(L)} = \frac{B_{\text{PCIe}}}{F_{\text{eff}} \cdot m_{\text{KV}}} \bigl(2 N_{\text{param}} + 2 L_{\text{layers}} H_q d_h L\bigr)$$
   以 $L = 8{,}192$ tokens、PCIe Gen4（$25\text{ GB/s}$）和 L4（$F_{\text{eff}} = 75\text{ TFLOPS}$）代入核算：
   - **搬运体积与耗时**：$V_{\text{KV}}(8192) = 1.208\text{ GB}$（$1.125\text{ GiB}$），$T_{\text{H2D}} = 1.208 / 25 \approx \mathbf{48.3\text{ ms}}$（Gen5 $50\text{ GB/s}$ 下仅 **$24.2\text{ ms}$**）；
   - **L4 从头重算**：线性项 $134.2\text{ TFLOPs}$ + 注意力项 $19.8\text{ TFLOPs}$ = $154.0\text{ TFLOPs}$，耗时 $154.0 / 75 \approx \mathbf{2{,}053\text{ ms}}$；
   - **加速比**：在 $L \to 0$ 的线性极限下比值已达 $\approx \mathbf{37\times}$；当 $L = 8{,}192$ 时放大至 **$\approx 42.5\times$**，且随 $L$ 增加因 $O(L^2)$ 项继续线性扩大。

</div>

通过下方交互模型观察不同上下文长度与量化压缩倍率下的存储层级延迟跨越：
- **实验 A（验证 $O(L^2)$ 剪刀差）**：保持压缩倍率 `1× (BF16 原生)`，将 `命中上下文长度 L` 从 `4 K` 拉至 `128 K`，观察 `CPU DRAM (PCIe5)` 保持严格线性增长，而 `H100 从头重算` 因二次注意力项迅速暴涨至秒级。
- **实验 B（验证带宽压缩正交性）**：将 `L` 固定在 `64 K`，把 `CacheGen / 量化压缩倍率` 从 `1×` 调至 `4×`，观察 PCIe、RDMA 与 SSD 传输延迟同比例缩减而重算耗时不变——表明 KV 压缩与分层缓存可在延迟维度直接叠加。

<div data-widget="cs349d-hicache-tier"></div>

### 2.2 `HiRadixTree` 两层设计与五项核心契约

在 `miniengine/radix_cache.py` 中直接扩展（或新建 `miniengine/hicache.py`）构建 `HiRadixTree`，需严格落实规范中的五项机制：

1. **节点层级追踪与预分配锁页 CPU 池（`CPUKVMemoryPool`）**
   - 每个 `RadixNode` 记录当前驻留层级 `tier: Literal["GPU", "CPU"]` 与对应页号列表（严禁同一节点同时持有非空 GPU 页与 CPU 页导致重复记账）。
   - 启动时按 `--cpu-cache-size-gb N`（`N == 0` 时退化为 M3 纯 GPU 缓存）一次性预分配锁页主机池，每层一对张量 `k_caches[layer]`、`v_caches[layer]`，形状与 GPU 池严格对称：
     `(num_cpu_pages, page_size, num_kv_heads, head_dim)`，参数 `device="cpu", pin_memory=True`。
   - 对 `Qwen/Qwen3-8B`（$4.5\text{ MiB/page}$），每 $1\text{ GiB}$ CPU 池可容纳 $\lfloor 1024 / 4.5 \rfloor = 227$ 页（$7{,}264$ tokens）；例如 `--cpu-cache-size-gb 42` 约提供 $9{,}557$ 页（$\approx 305{,}800$ tokens，超过 L4 4.0 GB GPU 池的 $11\times$）。

2. **GPU 驱逐降级（Demote：GPU → CPU）**
   - 当 GPU `KVMemoryPool.allocate(n)` 缺页触发 `evict(deficit)` 时，不再直接释放并丢弃最老的未锁定 GPU 节点，而是：
     1. 检查 CPU 池空闲页是否足够容纳该节点；若不足，先触发 CPU 层 LRU 淘汰（见第 4 条）；
     2. 从 CPU 池分配等量 `cpu_pages`，发起 **D2H 拷贝**将全 36 层 KV 从 `gpu_pages` 迁入 `cpu_pages`；
     3. 更新节点为 `tier = "CPU"` 并指向 `cpu_pages`；
     4. **确认 D2H 拷贝完成后**，将原 `gpu_pages` 归还 GPU 池空闲链表。
   - **拓扑不变量（Tier Monotonicity）**：降级到 CPU 的节点**仍保留在 Radix 树中**，仅在其被 CPU 层彻底淘汰时才执行 `parent.children.pop(...)`。每次 GPU 驱逐只应选取「不存在 GPU 子节点且 `ref_count == 0`」的 GPU 边界节点，保证全部 GPU 节点始终构成包含根节点的连通上子树。

3. **CPU 命中升级（Promote：CPU → GPU）**
   - 当 `match_prefix(tokens)` 沿树匹配到 `tier == "CPU"` 节点时：
     1. 汇总路径上所有 CPU 节点及总需 GPU 页数 `n_promote`；
     2. **先对该路径执行 `inc_lock_ref` 锁定**（防自驱逐与并发重入），再向 GPU 池申请 `n_promote` 页（缺页时仅可驱逐其它无关冷 GPU 边界节点）；
     3. 发起 **H2D 拷贝**将 `cpu_pages` 载入新分配的 `gpu_pages`；
     4. 将对应节点切回 `tier = "GPU"`、绑定 `gpu_pages`，待 H2D 完成后释放旧 `cpu_pages` 回 CPU 池；
     5. 向调度器返回完整的 GPU `matched_pages`，后续 Chunked Prefill 与 Decode 路径与普通 GPU 命中完全一致。

4. **CPU 层溢出淘汰（CPU LRU Eviction）**
   - 当 CPU 池空间不足以接收新降级节点时，从 CPU 层的未锁定叶子节点（无子节点且 `ref_count == 0`）中按 `last_access` 弹出最老节点，彻底移出 Radix 树并回收其 `cpu_pages`。

5. **并发锁定与双层生命周期状态机**

```text
                       [新请求 match_prefix(tokens)]
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼ (命中路径全在 GPU)                              ▼ (命中路径含 CPU 节点)
   直接返回 gpu_pages                                1. inc_lock_ref(last_node) 先锁全路径防自驱逐
   inc_lock_ref(last_node)                          2. 向 GPU Pool 申请 n_promote 页 (仅可驱逐无关冷页)
                                                    3. copy_stream 提交异步 H2D: cpu_pages ──▶ new_gpu_pages
                                                    4. record(h2d_event); compute_stream.wait_event(h2d_event)
                                                    5. 切换 node.tier="GPU"; (h2d_event, cpu_pages) 挂入延迟释放队列
            │                                               │
            └───────────────────────┬───────────────────────┘
                                    ▼
              GPU Pool 缺页触发 hi_radix.evict(deficit)
                                    │
      选取 GPU 连通边界上「无 GPU 子节点」且 ref_count == 0 的最老节点
                                    │
          ┌─────────────────────────┴─────────────────────────┐
          ▼ (CPU Pool 空页充足)                                 ▼ (CPU Pool 已满)
   1. 向 CPU Pool 申请 cpu_pages                         先在 CPU 层按 LRU 彻底逐出最老叶子
   2. copy_stream.wait_event(compute_done)               (从树中移除并归还 cpu_pages)
   3. 异步 D2H: gpu_pages ──▶ cpu_pages                  再执行左路 D2H 降级
   4. node.tier="CPU", node.gpu_pages=[]
   5. 将 (d2h_event, gpu_pages) 挂入 pending_d2h_frees
      → 仅在 d2h_event.query() == True 时归还 GPU Pool!
```

### 2.3 底层 CUDA 硬件机制：锁页内存、双流同步与零数据竞争

实现 `--cpu-cache-size-gb` 与加分项 `--hicache-overlap` 时，以下三项底层 CUDA 行为直接决定正确性与实测吞吐：

1. **为什么非锁页主机内存（Pageable Host Memory）会让异步重叠彻底失效？**
   GPU 的 PCIe DMA 控制器只能直接寻址固定物理页帧。普通 `torch.empty(..., device="cpu")` 分配的虚拟页可被操作系统随时换出或迁移物理地址。一旦对非锁页张量调用 `copy_(..., non_blocking=True)`，CUDA 驱动被迫在后台退化为两步同步拷贝：**CPU 先同步将数据复制到驱动私有锁页中转区（Pinned Bounce Buffer），再启动 DMA 并阻塞调用线程直至完成**。这不仅使 `--hicache-overlap` 完全退化为串行阻塞，还会因多一次主机内存拷贝令有效 PCIe 带宽骤降 $40\%\text{–}50\%$。

2. **双流事件栅栏与「延迟释放队列（Deferred Free Queue）」防静默数据损坏**
   - **H2D 依赖同步**：在独立 `copy_stream` 提交 H2D 拷贝并执行 `h2d_event.record(copy_stream)`；主计算流在运行依赖该前缀的 `paged_batched_prefill` 之前执行 `compute_stream.wait_event(h2d_event)`。该栅栏完全在 GPU 硬件命令队列侧生效，**不阻塞 Python 主线程**。
   - **D2H 延迟回收 GPU 页**：降级前 `copy_stream` 需先等待计算流写完目标页（`copy_stream.wait_event(compute_done)`），再提交异步 D2H 并记录 `d2h_event`。**在 `d2h_event` 完成前绝不能把原 `gpu_pages` 放回 `KVMemoryPool._free`!** 否则下一轮 `append_paged_kv_cache` / `index_copy_` 会立刻覆写正在被 DMA 读出的物理页，导致 CPU 池中混入损坏 KV。正确做法是维护 `pending_d2h_frees: deque[tuple[torch.cuda.Event, list[int]]]`，在每次 `scheduler.step()` 开头及 `allocate()` 缺页时轮询 `ev.query()` 回收已完结批次；仅在急需空页且队列非空时对队首执行定点 `ev.synchronize()`。
   - **H2D 延迟回收 CPU 页**：同理，异步 H2D 提交后将旧 `cpu_pages` 绑定 `h2d_event` 挂入 `pending_h2d_cpu_frees`，待 DMA 读毕后再归还 CPU 空闲链表，杜绝新 D2H 覆盖尚未读完的 CPU 槽位。

3. **合并碎拷贝，避免小传输发射开销吞噬 PCIe 带宽**
   `Qwen/Qwen3-8B` 拥有 $36 \times 2 = 72$ 个独立层张量。若对 50 个离散物理页逐层逐页调用 `copy_()`，单次升级会发射 $72 \times 50 = 3{,}600$ 次仅 $64\text{ KiB}$ 的小传输，Python 调度与 CUDA Launch 开销会远超传输本身。工程上可采用 GPU 侧高速 `index_select`（300 GB/s 仅耗时 $<1\text{ ms}$）将分散页打包进连续 staging buffer，再以 **1 次大块 `cudaMemcpyAsync`** 完成整批页的 D2H/H2D 传输，直接逼近 PCIe 带宽上限。

### 2.4 CLI 规格与 `bench_cache --workload multiturn` 悬崖精算

| CLI 参数 | 语义与默认行为 |
| :--- | :--- |
| `--cpu-cache-size-gb N` | CPU KV 池容量（GiB）。设为 `0` 时关闭 HiCache（回退为纯 GPU RadixCache）。 |
| `--hicache-overlap` *(可选)* | 启用独立 CUDA Stream 异步重叠 D2H/H2D。默认关闭——建议先以阻塞拷贝验证功能正确性，再开启冲击性能加分。 |

```bash
# Track 1 — HiCache 启动命令（官方示例）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32
```

结合 `benchmark/bench_cache.py` 源码（第 283–347 行），可以精确算出触发纯 GPU 命中率悬崖的 `--num-sessions` / `--turns-per-session` 参数区间：

<div class="formula-card">

<div class="box-label">推导 2 · <code>bench_cache.py --workload multiturn</code> 跨过 L4 容量墙的精算</div>

查阅 `bench_cache.py` 的 `multiturn` 负载构造逻辑：
- 每条会话独立系统提示 `session_system_prompt(sid)`（嵌入 `sid` 防止跨会话误命中）长约 $L_0 \approx 100$ tokens；
- 每轮追加一条 `USER_TURNS` 提问（约 $L_u \approx 15$ tokens）、上轮模型回复（受 `--max-tokens` 约束为 $L_a$ tokens）以及 chat template 角色标记（约 $10$ tokens），故单会话每轮增量 $\Delta L \approx L_u + L_a + 10$；
- 设会话并发数为 $C_{\text{conc}}$，第 $t$ 轮（$t = 0, 1, \dots, M-1$）全机同时活跃的前缀工作集总量为：
  $$W(t) \approx C_{\text{conc}} \cdot \bigl(L_0 + t \cdot \Delta L + L_u\bigr)$$

**典型悬崖复现配置**：`--num-sessions 32 --concurrency 32 --turns-per-session 8 --max-tokens 128`（$\Delta L \approx 153$ tokens）：
- **Turn 0（冷启动）**：所有会话首次写入，命中率 `0.0%`；此时总工作集 $W(0) \approx 32 \times 253 \approx 8.1\text{K} \ll 27.1\text{K}$，全部留在 HBM；
- **Turn 1（早期高命中）**：32 条会话的 Turn 0 历史均驻留 GPU，命中率跃升至 **$\ge 75\%$**（清晰满足「早期轮次 $\ge 70\%$」）；
- **Turn 6–7（越过 27.1K 容量墙）**：工作集膨胀至 $W(6) \approx 33.1\text{K} > 27.1\text{K}$、$W(7) \approx 38.0\text{K} \gg 27.1\text{K}$。先到达的会话分配增量页时会按 LRU 逐出尚未轮到的活跃会话前缀，触发持续颠簸，**末轮命中率急坠至 $< 20\%$**；
- **开启 HiCache 恢复**：要求 CPU 池容量 $\ge 10\times$ GPU 池。若 GPU 池为 $4.0\text{ GB}$（`--mem-fraction-static 0.85`），可配 `--cpu-cache-size-gb 42`（约 $45\text{ GB} > 11\times$ GPU 池）；若主机内存偏紧，可将 `--mem-fraction-static` 设为 `0.80`（GPU 池缩至 $\approx 2.8\text{ GB}$）配合 `--cpu-cache-size-gb 32` 同样严格满足 $\ge 10\times$，全 8 轮工作集完整落在 CPU 池内，末轮命中率恢复至 **$80\%\text{–}90\%+$**。

</div>

<div class="takeaway">

**Track 1 评分与调优要点**：
1. 满分底线要求在 `Qwen/Qwen3-8B`/L4 上清晰给出**纯 GPU 悬崖**与 **HiCache 恢复**的逐轮命中率对照表，注明 GPU 池配置（`--mem-fraction-static`），并保证端到端零 OOM、零挂起与 token 级正确性。吞吐与 TTFT 须如实记录，但不强制满分必须超越纯 GPU 基线。
2. 冲击两项加分时：先用 NSight Systems 证实 `--hicache-overlap` 的 DMA 与 SM 计算通道真实重叠（测出 promote-time-hidden 占比）；再选用更短 `--max-tokens`（提高 Prefill 占比）或更深多轮会话，在至少一组 `multiturn` 配置下实现 $>20\%$ 的端到端吞吐或 TTFT 净胜。

</div>

---

## <span class="step-badge">Part 3</span> Track 2：投机解码（Speculative Decoding）

投机解码的完整算法谱系可对照 [Lecture 07 · 投机解码](../lec07-speculative-decoding/)；本节从数学推导、无损采样证明到 MiniEngine 逐槽位 KV 回滚给出可直接编码的工程规格。

### 3.1 算术强度原理、期望接受长度与加速比完整推导

在低并发（`conc=1`）解码下，单步前向受 GDDR6 权重搬运限制（$I = 1 \ll 403.3$）。投机解码用轻量草稿模型（`Qwen/Qwen3-0.6B`）串行预测 $K$ 个候选 token，再将其与上一个已确认 token 拼成长度 $K+1$ 的小批次交给目标模型（`Qwen/Qwen3-8B`）一次并行验证：
- **权重访存量恒定**：目标模型依然只需读取 1 遍 $16.4\text{ GB}$ 权重；
- **算术强度提升 $(K+1)\times$**：单请求下 $I = K + 1$。只要 $B(K+1) \ll I_{\text{ridge}}^{\text{L4}} \approx 403$（例如 $B=1, K=5 \implies I=6$），目标验证步仍深度位于内存带宽受限区，因此**一次验证 $K+1$ 个位置的延迟几乎等同于单 token 解码**：$T_{\text{verify}}(1, K+1) \approx T_{\text{target}}(1, 1)$。

<div class="formula-card">

<div class="box-label">推导 3 · 期望接受长度 $\mathbb{E}[\tau]$、目标前向缩减比与最优草稿步数 $K^*$</div>

设草稿模型生成的每个候选 token 独立通过目标验证的平均接受概率为 $\alpha \in (0, 1)$，每轮草稿步数为 $K \ge 1$。记单轮推进的有效 token 数为随机变量 $\tau \in \{1, 2, \dots, K+1\}$（即使第 1 个草稿即失配，目标模型在第 0 位仍产出 1 个纠正 token，故 $\tau \ge 1$；若全部 $K$ 个草稿均通过，目标模型在第 $K$ 位还产出 1 个 Bonus token，故 $\tau = K+1$）：

1. **概率质量函数**：
   $$P(\tau = i+1) = \begin{cases} \alpha^i (1 - \alpha), & i = 0, 1, \dots, K-1 \quad (\text{前 } i \text{ 个接受，第 } i+1 \text{ 个被拒并纠正}) \\ \alpha^K, & i = K \quad (\text{全部 } K \text{ 个草稿接受 + 1 个 Bonus token}) \end{cases}$$

2. **错位相减展开期望接受长度**（完整中间步）：
   $$\mathbb{E}[\tau] = \sum_{i=0}^{K-1} (i+1)\alpha^i(1-\alpha) + (K+1)\alpha^K$$
   将因子 $(1-\alpha)$ 展开拆为两项求和：
   $$\begin{aligned}
   \mathbb{E}[\tau] &= \sum_{i=0}^{K-1} (i+1)\alpha^i - \sum_{i=0}^{K-1} (i+1)\alpha^{i+1} + (K+1)\alpha^K \\
   &= \bigl(1 + 2\alpha + 3\alpha^2 + \dots + K\alpha^{K-1}\bigr) - \bigl(\alpha + 2\alpha^2 + \dots + (K-1)\alpha^{K-1} + K\alpha^K\bigr) + (K+1)\alpha^K \\
   &= 1 + \alpha + \alpha^2 + \dots + \alpha^{K-1} + \alpha^K \\
   &= \mathbf{\frac{1 - \alpha^{K+1}}{1 - \alpha}}
   \end{aligned}$$
   极限校核：$\alpha \to 1$ 时 $\mathbb{E}[\tau] \to K+1$；$K \to \infty$ 时收敛至几何级数上限 $\frac{1}{1-\alpha}$。

3. **每生成 Token 的目标前向次数（Target Forwards / Token）**：
   每轮消耗恰好 1 次目标模型前向，平均产出 $\mathbb{E}[\tau]$ 个 token：
   $$\text{TargetForwards/Token} = \frac{1}{\mathbb{E}[\tau]} = \frac{1 - \alpha}{1 - \alpha^{K+1}}$$
   满足满分底线 $\mathbb{E}[\tau] \ge 2.0$ 时，在 $K=5$ 下仅需 $\alpha \gtrsim \mathbf{0.51}$；若 $\alpha = 0.75, K = 5$，则 $\mathbb{E}[\tau] \approx 3.29$，目标前向次数降至 $0.304$ 次/token（节省 $69.6\%$ 目标前向）。

4. **端到端墙钟加速比与最优草稿步数 $K^*$**：
   记单步草稿与单步目标解码的耗时比为 $c = \frac{T_{\text{draft}}}{T_{\text{target}}}$，一般并发下目标验证相对单 token 解码的耗时倍率为 $\beta(B, K) = \frac{T_{\text{verify}}(B, K+1)}{T_{\text{target}}(B, 1)}$（在 `conc=1` 且 $K \le 8$ 时 $\beta \approx 1$）。单轮耗时为 $(Kc + \beta)T_{\text{target}}$，故墙钟加速比为：
   $$S(K) = \frac{\mathbb{E}[\tau] \cdot T_{\text{target}}}{(K c + \beta) T_{\text{target}}} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K c + \beta)} \xrightarrow{\beta \approx 1} \mathbf{\frac{1 - \alpha^{K+1}}{(1 - \alpha)(K c + 1)}}$$
   将 $K$ 增至 $K+1$ 时，分子边际增量 $\Delta\mathbb{E}[\tau] = \alpha^{K+1}$ 按指数衰减，分母增量 $c$ 为常数。仅当边际产出率高于当前平均加速比时增大 $K$ 才净赚：
   $$\frac{\alpha^{K+1}}{c} > S(K) \iff \alpha^{K+1} > c \cdot \frac{1 - \alpha^{K+1}}{(1-\alpha)(Kc + 1)}$$
   故 $S(K)$ 呈典型**倒 U 形曲线**，存在唯一甜点 $K^*$。

</div>

使用下方交互计算器验证临界区与负优化边界：
- **实验 A（锁定 $\mathbb{E}[\tau] = 2.0$ 验收线与甜点 $K^*$）**：设 `草稿步数 γ (K)` 为 `5`、`草稿/目标耗时比 c` 为 `0.08`（接近 `0.6B / 8B ≈ 0.075`），缓慢拖动 `单 Token 接受率 α`，观察 `α ≈ 0.52` 处越过 `2.0` 期望产出线；当 `α = 0.80` 时净加速比达 `2.10×`，而理论最优步数 `γ* = 7` 而非上限 `12`。
- **实验 B（观测“过犹不及”退化区）**：将 `c` 上调至 `0.24`（对应草稿模型未优化或并发上升导致相对开销放大），观察 `α = 0.60, γ = 10` 时净加速比跌破 `1.00×`（负优化），且理论最优 `γ*` 左移至 `2`–`3`。

<div data-widget="cs349d-spec-lab"></div>

### 3.2 正确性证明：贪婪逐 Token 一致与修正拒绝采样

Track 2 对两种采样模式给出明确正确性标准：

1. **贪婪采样（`temperature == 0`）**：
   目标模型对 `[x_last, d_1, ..., d_K]` 做一次因果前向，得到位置 $0..K$ 的目标 argmax 序列 $x_0^*, x_1^*, \dots, x_K^*$。顺序比对 $d_{j+1} \stackrel{?}{=} x_j^*$（$j = 0, \dots, K-1$），保留最长匹配前缀 $d_1..d_a$，在首个失配位 $a < K$ 替换为 $x_a^*$ 并丢弃后续候选（全匹配 $a = K$ 时追加 Bonus token $x_K^*$）。因因果掩码保证位置 $j$ 仅依赖前缀 $0..j$，输出流与非投机路径**逐 token 完全一致**。

2. **随机采样（`temperature > 0`）**：
   草稿与目标两侧必须经过完全一致的 `miniengine/sampler.py` 变换链（`repetition_penalty` → `temperature` → `top_k` → `top_p` → `softmax`），分别生成规范化概率分布 $q_j(\cdot)$ 与 $p_j(\cdot)$。**切忌将未经 `top_k`/`top_p` 截断的裸 `softmax` 传入拒绝采样**，否则会破坏无偏性。

<div class="formula-card">

<div class="box-label">推导 4 · 修正拒绝采样（Modified Rejection Sampling）零偏差证明</div>

考察任意单个验证位置（省去位置下标 $j$），草稿按分布 $q$ 采样得候选 token $\tilde{x}$：
- **接受判定**：采样 $u \sim \text{Uniform}(0, 1)$，若 $u \le \min\!\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$，则接受并输出 $\tilde{x}$；
- **拒绝重采样**：否则从残差分布 $p'(x) = \frac{\max(0, p(x) - q(x))}{Z}$ 中重采样输出，其中 $Z = \sum_y \max(0, p(y) - q(y))$。

**第一步：证明总拒绝概率严格等于归一化常数 $Z$**。
任意候选被接受的总概率为：
$$\beta_{\text{acc}} = \sum_y q(y) \min\!\left(1, \frac{p(y)}{q(y)}\right) = \sum_y \min(q(y), p(y))$$
利用恒等式 $p(y) - \min(p(y), q(y)) = \max(0, p(y) - q(y))$ 对全词表求和：
$$P(\text{reject}) = 1 - \beta_{\text{acc}} = \sum_y p(y) - \sum_y \min(p(y), q(y)) = \sum_y \max(0, p(y) - q(y)) = Z$$

**第二步：验证任意词表元素 $x$ 的最终输出分布**。
由全概率公式：
$$P(\text{output} = x) = P(\tilde{x} = x \text{ 且被接受}) + P(\text{reject}) \cdot p'(x) = \min(q(x), p(x)) + Z \cdot \frac{\max(0, p(x) - q(x))}{Z}$$
若 $Z = 0$ 则 $p \equiv q$，拒绝概率为 $0$，命题显然成立；对 $Z > 0$ 约去 $Z$ 后分两种情形展开：
- **情形 1（$p(x) \ge q(x)$）**：$\min(q(x), p(x)) = q(x)$，$\max(0, p(x) - q(x)) = p(x) - q(x)$，相加得 $q(x) + p(x) - q(x) = \mathbf{p(x)}$；
- **情形 2（$p(x) < q(x)$）**：$\min(q(x), p(x)) = p(x)$，$\max(0, p(x) - q(x)) = 0$，相加得 $p(x) + 0 = \mathbf{p(x)}$。

**结论**：在每一步验证中，输出分布严格等于目标分布 $p$，实现**数学零损**。

</div>

### 3.3 MiniEngine 双模型工程接入与 KV 回滚状态机

1. **双模型显存预算与加载顺序陷阱**
   - 目标模型 `Qwen/Qwen3-8B`（BF16 $\approx 16.4\text{ GB}$）与草稿模型 [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)（28 层、$H_{\text{kv}}=8, d_h=128$、BF16 $\approx 1.2\text{ GB}$）共享完全相同的 Tokenizer 与词表（$V = 151{,}936$）。
   - **关键加载顺序**：在 `Engine.__init__` 中**必须先同时加载目标模型与草稿模型权重，再调用 `_compute_kv_pool_bytes()` 核算静态 KV 池预算**！因为 `_compute_kv_pool_bytes()` 用 `used = total - free` 扣减已分配显存；若先建目标 KV 池再加载 0.6B 草稿权重，会直接挤掉预留给前向激活的 ~3.6 GB 显存导致 OOM。正确顺序下，目标 KV 池自动从 $4.0\text{ GB}$ 平滑收缩至 $\approx 2.8\text{ GB}$（约 $590$ 可用页）。
   - **草稿 KV 选型**：`Qwen3-0.6B` 单 token KV 仅占 $2 \times 28 \times 8 \times 128 \times 2 = 112\text{ KiB}$，可采用简单的独立连续张量（每请求预留或拼接，回滚直接切片 `k[:, :, :new_len, :]`），或小型专用 `KVMemoryPool`。

2. **复用现有 Paged Attention 后端执行 `q_len = K + 1` 验证**
   - `miniengine/engine.py` 中的 `paged_batched_decode` 与 `CudaGraphRunner` 硬编码了单请求 `q_len = 1`；
   - 而目标验证步对每条请求传入 **`q_len = K + 1`** 个查询 token，同时关注历史与新增共 `kv_len = S + K + 1` 个 KV 槽位——**这与 Milestone 3 Chunked Prefill 的不对称增量前向在内核接口上完全一致**。
   - 因此只需在 `Engine` 新增 `paged_verify_step`，直接复用 `BatchPrefillWithPagedKVCacheWrapper`（FlashInfer）或 `flash_attn_varlen_func(..., causal=True)`（FlashAttention），且**不传仅截取末位的 `logits_indices`**，即可一次取回全部 $K+1$ 个位置的完整 logits。

3. **逐拍状态追踪：目标物理页回收与全接受 Off-by-One 陷阱**
   遵循 `engine.py` 中 `_PagedState` 的核心不变量：`cache_seq_len = S` 表示**已写入目标 KV 池的 token 数量**（占槽位 `0 .. S-1`），而 `req.output_ids[-1]` 是刚生成、尚未写入 KV 池的末位已确认 token $x_{\text{last}}$（绝对位置为 $S$）。以 $K = 4$ 为例：

```text
验证前初始状态:
  Target KV 已写槽位: 0 .. S-1  (cache_seq_len = S)
  Draft  KV 已写槽位: 0 .. S-1  (draft_cache_len = S)
  待消费的末位已确认 token: x_last (RoPE 位置 = S)

Phase 1 · Draft 串行展开 (K = 4 步，4 次小模型前向):
  step 0: 喂入 x_last (pos = S  ) → 写 Draft KV[S  ], 记录 q_0, 采样 d_1
  step 1: 喂入 d_1    (pos = S+1) → 写 Draft KV[S+1], 记录 q_1, 采样 d_2
  step 2: 喂入 d_2    (pos = S+2) → 写 Draft KV[S+2], 记录 q_2, 采样 d_3
  step 3: 喂入 d_3    (pos = S+3) → 写 Draft KV[S+3], 记录 q_3, 采样 d_4
  => Draft KV 长度 = S + 4 (槽位 0 .. S+3，注意 d_4 尚未送入 Draft!)
  => 送入目标验证的序列 = [x_last, d_1, d_2, d_3, d_4] (共 K+1 = 5 个 token)

Phase 2 · Target 单次并行验证 (q_len = 5, kv_len = S + 5):
  1. 预扩目标页表: need = pool.pages_needed(S + 5)
     若 need > len(page_table): page_table.extend(pool.allocate(need - len(page_table)))
  2. 传入 input_ids = [x_last, d_1, d_2, d_3, d_4], position_ids = [S, S+1, S+2, S+3, S+4]
     Target 写入槽位 S .. S+4，输出 5 组目标分布 p_0 .. p_4 (分别预测 pos S+1 .. S+5)

Phase 3 · 接受判定与双端精确回滚:
  ┌─ 情形 A: 部分接受 a ∈ {0, 1, 2, 3} (即 a < K)
  │   - d_1..d_a 接受；第 a+1 个草稿被拒，从 p_a (或残差 p'_a) 采得纠正 token c_{a+1}
  │   - 本轮流式产出 a + 1 个 token: [d_1, ..., d_a, c_{a+1}]
  │   - Target 有效 KV 保留 0 .. S+a，新 cache_seq_len = S + a + 1
  │   - ★ 立即退还 Target 多余物理页:
  │       keep = pool.pages_needed(S + a + 1)
  │       if len(page_table) > keep: pool.free(page_table[keep:]); del page_table[keep:]
  │   - Draft KV 截断至 S + a + 1 (槽位 0 .. S+a)，下轮从 c_{a+1} (pos = S+a+1) 起步
  │
  └─ 情形 B: 全部接受 a = K = 4 (d_1..d_4 全对，另从 p_4 采得 Bonus token b_5)
      - 本轮流式产出 K + 1 = 5 个 token: [d_1, d_2, d_3, d_4, b_5]
      - Target 槽位 0 .. S+4 全部有效，新 cache_seq_len = S + 5 (无需退页)
      - ★ Off-by-One 陷阱: Draft KV 当前仅覆盖 0 .. S+3，缺少 pos = S+4 的 d_4!
      - 正确同步: 下轮 Draft 展开前先补喂 d_4 (pos = S+4) 更新 Draft KV[S+4]
        (或将 [d_4, b_5] 打包为长度 2 的一次 Draft 前向)，再继续草拟新 K 步
```

> **与 Chunked Prefill / RadixCache 的交互边界**：投机路径**仅在 Decode 阶段触发**。Prompt 阶段照常由目标模型执行 Chunked Prefill 并复用 RadixCache；首 token 产出进入 Decode 前，为草稿模型执行一次轻量 Prompt 预填充以对齐初始 Draft KV 长度。请求结束调用 `_finish_request` 时，目标侧按原逻辑将已确认序列 `input_ids + output_ids` 写回 RadixCache，草稿侧直接释放其轻量 KV 即可。

### 3.4 CLI 规格、评测目标与三项 Bonus 路线

| CLI 参数 | 语义与推荐值 |
| :--- | :--- |
| `--speculative-draft-model NAME` | 草稿模型 HuggingFace ID（官方指定 `Qwen/Qwen3-0.6B`）。留空时关闭投机解码。 |
| `--speculative-num-draft-tokens K` | 每轮验证前草拟的候选 token 数（典型值 `3`–`7`）。 |

```bash
# Track 2 — 投机解码启动命令（官方示例）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

**满分三项硬性验收**（评测套件：`bench_serving` 默认 WildChat 负载 + `bench_accuracy` MMLU）：
1. **正确性验证**：MMLU 准确率相对非投机 `Qwen/Qwen3-8B` 基线误差在 **$\pm 1\text{ pp}$** 内；贪婪模式下输出与非投机路径逐 token 一致；
2. **平均接受长度 $> 2.0$**：在 `bench_serving` `conc=1` 下报告全局平均接受长度（底线 $\ge 2.0$），并扫描多个 $K$ 值（如 $K \in \{1, 3, 5, 7\}$）对比平均接受长度 $\mathbb{E}[\tau]$ 与 TPOT 随 $K$ 的演化曲线；
3. **目标前向数显著下降**：埋点统计并报告 `target_forwards / generated_tokens`（非投机严格为 `1.0`，投机解码下应满足 $\approx 1 / \mathbb{E}[\tau] \ll 1.0$）。

**三选一加分路线对比**：

| Bonus 路线 | 核心实现机制 | 关键工程权衡 |
| :--- | :--- | :--- |
| **(a) Tree 树状验证** | 每步草稿展开 Top-$k$ 分支构成深度 $d$、总节点数 $M$ 的候选树；将树拓扑展平为一维序列并附带**树祖先因果掩码**，在一次目标前向中并行验证全部分支并接受最长合法根到叶路径 | 须使用支持自定义掩码（`custom_mask`）的注意力后端或分块 SDPA；节点数 $M$ 过大会推高 L4 验证耗时，需实证对比树验证的接受长度净收益是否覆盖验证代价 |
| **(b) EAGLE-3 草稿头** | 加载与目标模型匹配的公开预训练头 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)（[arXiv:2503.01840](https://arxiv.org/abs/2503.01840)）替代独立 0.6B 模型，以目标模型最后一层隐状态为条件预测草稿 | 需修改 `CausalLM.forward` 返回目标隐状态，并在每轮验证后精准切出被接受位置对应的真实隐状态喂回 EAGLE-3 头；单步草稿耗时比 $c$ 极小且分布贴合度高，便于与 0.6B 基线同台对比 |
| **(c) $\ge 20\%$ TPOT 净降幅** | 在自选 `bench_serving` 配置下于 `conc=1` 实现实测 TPOT 相对 M3 基线降低 $\ge 20\%$ | 需同步压缩草稿开销 $c$（如对 0.6B 草稿启用 `torch.compile` 或静态 CUDA Graph、消除循环内 `.item()` 主机同步），并定量解释所选 $K^*$ 为何是该配置甜点 |

---

## <span class="step-badge">Part 4</span> Track 3：自主系统提案（Open-Ended Proposal）

Track 3 面向希望深挖特定系统瓶颈的开放探索，官方列出的典型方向包括：
- **调度与准入**：SLO 感知优先级调度、Prefill/Decode 分离调度、多租户公平性（Fairness）、长输出优先、前缀缓存亲和准入（Prefix-Cache-Aware Admission）；
- **显存与量化**：KV Cache 在线量化（FP8/INT8）、权重低比特量化、注意力新变体；
- **解码与服务特性**：结构化输出 / 受限解码（Constrained Decoding）、基于缓存状态的请求级重试、Multi-LoRA 联合服务、自定义内核或差异化批处理策略。

### 4.1 强制交付三元组与 CLI 规范

CLI 参数命名须与现有风格保持一致（如 `--<thing>`、`--disable-<thing>`、`--<thing>-size N`），并在报告中逐项记录。所有 Track 3 提交必须同时通过以下三道硬门禁：

<div class="intuition-box">

<div class="box-label">Track 3 强制验收三元组</div>

1. **定量论证目标场景的重要性（拒绝稻草人问题）**：必须基于真实 Trace、论文数据或实测负载证明瓶颈具有普遍性与高成本，例如 *「在某生产 Trace 中，30% 的请求 Prompt 超过 8K tokens，贡献了 70% 的 TTFT p99」*，而非笼统宣称「有时会有长 Prompt」。
2. **明确的目标性能收益（$\ge 20\%$）**：相对 **Milestone 3 默认引擎**，在事先声明的目标指标（吞吐、p50 延迟或 p99 延迟之一）上取得 $\ge 20\%$ 实测净提升。
3. **非目标场景回归审计**：在优化可能损害的对抗场景及默认 `bench_serving` 负载上完整复测，证明回归代价微小可控（如 *「目标负载提速 30%，非目标负载仅退化 4%，落在运行噪声范围内」*）。

</div>

### 4.2 四类代表性自主提案工程蓝图

| 提案方向 | 核心修改模块 | 关键系统机制 | 目标收益场景 | 必查回归审计项 |
| :--- | :--- | :--- | :--- | :--- |
| **前缀亲和 + 老化防饥饿调度** | `scheduler.py`、`radix_cache.py` | 按 Radix 命中长度重排 `waiting` 队列（类似 LPM），并叠加等待时长老化项（Aging）约束最大等待时间 | 多组共享前缀高并发混合负载（减少反复驱逐并压低 TTFT） | 无共享随机 Prompt（默认 WildChat）的调度排序开销与尾延迟 p99 |
| **SLO 感知分级抢占调度** | `scheduler.py` | 区分交互短请求与后台长请求，利用 Chunked Prefill 分块预算与优先队列消除长 Prompt 队头阻塞（HOL Blocking） | 长短混合到达负载的短请求 TTFT p99（常获 $40\%+$ 降幅） | 长请求完成时间 p99 的退化幅度与 Aging 上界 |
| **FP8 / INT8 在线 KV 量化** | `kv_memory_pool.py`、`model.py`、`engine.py` | 将 KV 池存储改为 `float8_e4m3fn` 或 `int8` + per-head/per-page 缩放因子，L4 静态容量翻倍（27K → ~54K tokens）并减半 Decode KV 读带宽 | 高并发长上下文吞吐（减少 Retraction / 提高最大并发度） | MMLU / GSM8K 精度退化（严守 $\pm 1\text{ pp}$）与短序列量化开销 |
| **FSM 受限结构化解码 + Jump-Forward** | `sampler.py`、`engine.py` | 预编译 JSON Schema / 正则状态机，向量化 Bitmask 屏蔽非法 token；遇唯一确定转移链时执行多 token 跳跃前向 | Agent 工具调用与严格 JSON 生成（削减有效 Decode 步数与语法错误率） | 自由文本请求零性能退化，以及 CPU 掩码构建是否引入流气泡 |

---

## <span class="step-badge">Part 5</span> 报告交付规范、排错铁律与 Lecture 19 展示

### 5.1 Gradescope PDF 报告硬要求

全部实验须在 **NVIDIA L4 GPU** 上以 **`Qwen/Qwen3-8B`** 为目标服务模型运行（Track 2 草稿统一采用 **`Qwen/Qwen3-0.6B`**），提交附带终端截图与规范数值表的 **PDF 报告至 Gradescope**。无论选择哪条赛道，报告须完整包含四部分：

1. **系统设计（Design）**：明确列出改动的文件与接口，并阐明依赖的系统不变量（HiCache 的锁页内存 + 独立流延迟释放、投机解码的词表一致性与 KV 位置对齐、Track 3 的调度/内核契约）。
2. **正确性验证（Correctness）**：给出未破坏引擎语义的实证。MMLU $\pm 1\text{ pp}$ 是通用底线；适用场景（如贪婪投机解码）应补充逐 token 一致性冒烟测试。
3. **定量评测（Quantitative Evaluation）**：完整呈现各赛道目标表（Track 1 逐轮命中率对照表、Track 2 扫 $K$ 接受长度与目标前向数、Track 3 场景重要性/$\ge 20\%$ 收益/非目标回归三元组）。
4. **失败复盘（What Didn't Work, and Why）**：课程在该阶段最看重的部分——如实展示未达预期的尝试（例如树验证耗时抵消接受长度提升、异步流出现隐式同步气泡、调度策略导致某负载显著退化），并结合 Profiler 数据剖析根因。

### 5.2 跨 M1–M4 高阶排错四大铁律

<div class="callout">

**MiniEngine 高阶特性调试与核验清单**

1. **数值等价与 MMLU 防线**：启用新特性后，先用单请求 `temperature=0` 跑 20 条提示与 M3 基线逐字比对；若出现首尾分歧，在 `engine.py` 逐位置核对 `logits` 与基线的最大绝对误差（BF16 下通常应 $\le 10^{-2}$），再运行 `python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200` 守住 $\pm 1\text{ pp}$ 红线。
2. **全层级物理页守恒断言**：在 `scheduler.py` 空闲间隙与 `reset()` 前加入严格守恒检查，第一时间捕获僵尸页（Zombie Pages）或双重释放（Double Free）：
   $$\text{pool.num\_free} + N_{\text{gpu}}^{\text{tree}} + \sum_{r \in \text{running}} \bigl|\text{private\_pages}(r)\bigr| + \bigl|\text{pending\_d2h\_pages}\bigr| \equiv \text{pool.num\_pages} - 1$$
   （共享借用的前缀页只计入 $N_{\text{gpu}}^{\text{tree}}$ 一次，不与 `running` 重复计数；系统全空闲时树中所有节点必满足 `node.ref_count == 0`。）
3. **NSight Systems 异步流核验（Track 1 `--hicache-overlap`）**：运行 `nsys profile -o hicache_trace --trace=cuda,nvtx ...` 抓取时间线。若主机侧频现 `cudaStreamSynchronize`，或 `CUDA memcpy HtoD/DtoH` 标注为 `Pageable` 且与 `Compute` 串行排成单列，说明遗漏了 `pin_memory=True` 或误触 `.item()` 等隐式全流同步；真实重叠应表现为 DMA 引擎通道与 SM 计算通道在时间轴上上下并行对齐。
4. **小页跨边界投机压测（Track 2）**：强制配置 `--page-size 16`，从 `cache_seq_len = 14` 发起 $K = 5$ 验证（必然跨越页边界 16），分别构造全拒绝（$a=0$，检验多余新页 `pool.free` 是否即时执行）、中途拒绝（$0<a<K$）与全接受（$a=K$，检验 Draft 是否补算第 $K$ 位 KV），断言每步结束后 `len(state.page_table) == pool.pages_needed(state.cache_seq_len)` 恒成立。

</div>

### 5.3 Lecture 19（Project Presentations）五页因果闭环结构

期末展示建议以 5 页紧密因果链呈现技术工作：
- **Slide 1（Motivation & Bottleneck）**：用单张 Roofline 或多轮工作集曲线锚定物理瓶颈（L4 27K 容量墙 / `conc=1` $I=1$ 带宽墙 / Trace 实证）。
- **Slide 2（Architecture & Invariants）**：标明 `miniengine/` 精确改动模块与 2–3 条核心内存/并发不变量。
- **Slide 3（Primary Quantitative Win）**：直出主结果图表（Track 1 逐轮悬崖恢复、Track 2 扫 $K$ 曲线与目标前向比、Track 3 目标负载 $\ge 20\%$ 收益）。
- **Slide 4（Correctness & Regression Audit）**：给出 MMLU $\pm 1\text{ pp}$、Greedy 逐 token 一致性与非目标负载回归表。
- **Slide 5（What Didn't Work & Profiler Evidence）**：放一张 NSight 时间线截图或一次负优化实验数据，直指底层瓶颈与调优闭环。

---

## <span class="step-badge">Part 6</span> 深度推导与工程实战自测

{% details 自测题 1（Track 1 HiCache）：核算 L4 上 8K 前缀从锁页 CPU DRAM 重载与从头 Prefill 的延迟差，并解释为何非锁页内存会摧毁异步重叠？ %}

**解析**：
1. **定量核算（`Qwen/Qwen3-8B` @ NVIDIA L4，$L = 8{,}192$ tokens）**：
   - **KV 搬运体积**：单 token 全 36 层 BF16 KV 为 $147{,}456\text{ B} = 144\text{ KiB}$，总体积：
     $$V_{\text{KV}} = 8{,}192 \times 147{,}456\text{ B} = 1{,}207{,}959{,}552\text{ B} \approx \mathbf{1.208\text{ GB}}\; (1.125\text{ GiB})$$
   - **PCIe H2D 耗时**：在 PCIe Gen4 x16 有效吞吐 $25\text{ GB/s}$ 下，搬运耗时为 $1.208 / 25 \approx \mathbf{48.3\text{ ms}}$（PCIe Gen5 x16 $50\text{ GB/s}$ 下约 **$24.2\text{ ms}$**）。
   - **从头 Prefill 重算耗时**：线性层 $2 \times 8.19 \times 10^9 \times 8{,}192 \approx 134.2\text{ TFLOPs}$，因果自注意力 $2 \times 36 \times 32 \times 128 \times 8{,}192^2 \approx 19.8\text{ TFLOPs}$，总计 $154.0\text{ TFLOPs}$。即便 L4 跑到 $80\text{ TFLOPS}$ 有效吞吐，仍需 $154.0 / 80 \approx \mathbf{1{,}925\text{ ms}}$。因此 H2D 重载比从头重算快 **$\approx 40\times$**（Gen5 下 **$\approx 80\times$**）。
2. **非锁页内存破坏重叠的底层根因**：
   GPU DMA 引擎直接按固定物理页帧地址读写主机内存。普通可分页主机内存可能被 OS 随时换出或迁移物理页框，CUDA 驱动禁止直接对其发射异步 DMA。对非锁页张量调用 `copy_(..., non_blocking=True)` 时，驱动会**阻塞当前主机线程**，先由 CPU 把数据同步拷入私有锁页中转缓冲（Bounce Buffer），再发射 DMA 并等待整块传输完毕后才返回——结果不仅重叠完全消失，还多付出一次主机内存带宽拷贝。

{% enddetails %}

{% details 自测题 2（Track 2 投机解码）：逐槽位追踪 `page_size=16`、初始 `cache_seq_len=14`、$K=4$ 在 $a=0$、$a=2$、$a=4$ 三种情形下 Target 页表与 Draft KV 的状态 %}

**解析**：
验证前状态：`cache_seq_len = 14`，`page_table = [p0]`（已占槽位 `0..13`，空槽 `14..15`），末位已确认 token $x_{\text{last}}$ 对应绝对位置 `14`。

1. **Draft 展开与 Target 预扩容**：
   - Draft 依次消费 $x_{\text{last}}, d_1, d_2, d_3$（位置 `14, 15, 16, 17`），Draft KV 长度变为 `18`（槽位 `0..17`），输出候选 `[d_1, d_2, d_3, d_4]`；
   - Target 验证 `[x_last, d_1, d_2, d_3, d_4]` 共 5 个位置（`14..18`），临时总长 $14 + 5 = 19$，需页数 $\lceil 19/16 \rceil = 2$。申请新页 `p1` 使 `page_table = [p0, p1]`，将 5 个 KV 写入 `p0[14..15]` 与 `p1[0..2]`。
2. **情形 A（全拒绝 $a = 0$，$d_1$ 被拒并替换为 $c_1$）**：
   - 本轮推进 $1$ 个新 token（$c_1$），Target 有效 KV 仅保留 `0..14`（含 $x_{\text{last}}$），新 `cache_seq_len = 15`；
   - 所需页数 $\lceil 15/16 \rceil = 1 < 2$，**必须立即执行 `pool.free([p1])` 并将 `page_table` 缩回 `[p0]`**，否则发生永久物理页泄漏；
   - Draft KV 截断至 `15`（槽位 `0..14`），下轮从位置 `15` 喂入 $c_1$。
3. **情形 B（部分接受 $a = 2$，$d_1, d_2$ 接受，$d_3$ 被拒并替换为 $c_3$）**：
   - 本轮推进 $3$ 个新 token（$d_1, d_2, c_3$），Target 有效 KV 保留 `0..16`（$x_{\text{last}}, d_1, d_2$），新 `cache_seq_len = 17`；
   - 所需页数 $\lceil 17/16 \rceil = 2$，保留 `[p0, p1]`（`p1[0]` 存 $d_2$，作废槽 `p1[1..2]` 将在下轮自动覆写）；
   - Draft KV 截断至 `17`（槽位 `0..16`），下轮从位置 `17` 喂入 $c_3$。
4. **情形 C（全接受 $a = 4$，额外采得 Bonus token $b_5$）**：
   - 本轮推进 $5$ 个新 token（$d_1..d_4, b_5$），Target 槽位 `0..18` 全部有效，新 `cache_seq_len = 19`，保留 `[p0, p1]`；
   - **关键同步**：Draft KV 当前仅算到位置 `17`（缺失位置 `18` 的 $d_4$）。下轮草稿展开前，必须先补喂 $d_4$（位置 `18`）更新 Draft KV，或将 `[d_4, b_5]` 打包成长度 2 的一次前向喂入草稿模型，确保双方 KV 严格对齐于 `19` 后再输出新一轮草稿。

{% enddetails %}

{% details 自测题 3（高并发耦合分析）：为何 `conc=16` 下开启 $K=5$ 投机解码容易净降速？以及 HiCache 升级时若先申请 GPU 页再调用 `inc_lock_ref` 会引发什么系统故障？ %}

**解析**：
1. **高并发投机解码吞吐反转的定量根因**：
   - 当 $B = 16, K = 5$ 时，单次验证步的打包 Query 达 $B(K+1) = 96$。受 L4 有效带宽、共享内存与寄存器压力影响，验证相对单步解码的耗时倍率 $\beta(16, 5) = T_{\text{verify}}(16, 6) / T_{\text{target}}(16, 1)$ 明显偏离 $1.0$（常升至 $1.5\text{–}2.5$）；同时草稿模型串行跑 5 步批处理延迟 $K c$ 与 KV 维护成本成倍放大，且被拒候选浪费了本可用于服务更多并发请求的算力与带宽；
   - 此外，`Qwen3-0.6B` 权重及其 KV 占用超过 $1.2\text{ GB}$ 显存，进一步压缩 L4 上目标模型的可用 KV 页数。因此生产引擎通常按批大小动态门控（如仅在 $B \le 4$ 时开启投机解码）。
2. **HiCache 升级顺序倒置引发的活锁与页踩踏**：
   - 设请求 $R_1$ 命中 CPU 节点 $N$（含 100 页），若先调 `pool.allocate(100)` 再调 `inc_lock_ref(N)`：
     1. 申请期间 GPU 空闲页耗尽触发 `evict()`；若 $N$ 的部分祖先或自身刚被其它请求释放且尚未上锁，LRU 可能将本路径刚升入的页重新踢回 CPU，陷入「边升边逐」的**活锁（Livelock）**；
     2. 若两条并发请求同时命中同一 CPU 节点 $N$ 且缺乏调度器锁下的升级占位，双方会各自申请一份 GPU 页并提交两份冗余 H2D，后完成的节点指针覆写会把先完成请求正在读取的物理页打成悬空页，引发页泄漏或脏读。
   - **唯一安全协议**：在调度器互斥锁保护下先执行 `inc_lock_ref` 锁定目标路径并标记升级中状态 $\to$ 向 GPU 池申请新页（仅可驱逐其它无关冷节点） $\to$ 在 `copy_stream` 提交异步 H2D 并记录事件 $\to$ 切换节点层级并延迟释放旧 CPU 页。

{% enddetails %}
