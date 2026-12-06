[Milestone 1](../milestone1-batching/) 用迭代级连续批处理把 Decode 线性层从访存受限的 GEMV 推向了 GEMM，但每步动态 `F.pad` + `torch.cat` 随即暴露出四项结构性瓶颈：**逐迭代显存拷贝碎片、无全局 KV 容量上限引发的高并发 OOM、每步漂移的张量设备地址对 CUDA Graph 的封死，以及串行或右填充 Prefill 的算力空转**。本精学指南对应 **CS349D-MiniEngine Milestone 2**（承接 [Lecture 03](../lec03-serving-engines/) 分页理论与 [Lecture 10](../lec10-efficient-attention/) 注意力内核），围绕官方源码 `kv_memory_pool.py`、`engine.py`、`model.py`、`scheduler.py` 与 `__main__.py`，从显存预算推导、页表与槽位寻址、双后端 PagedAttention、选择性 `torch.compile` 到手动分桶 CUDA Graph，完整拆解现代 LLM 推理引擎的内存底座与低开销执行平面。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. L4 显存账本与页大小权衡</div>
    <p>精确推导 L4 (24 GB) 运行 <code>Qwen3-8B</code> 的单 Token / 单页体积、三级预算优先级、846 可用页上限，以及 $\mathbb{E}[W]=(P-1)/2$ 内部碎片模型。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. NHD 分页池与槽位映射</div>
    <p>剖析 <code>KVMemoryPool</code> 页主序四维布局、<code>SCRATCH_PAGE = 0</code> 保留页语义、全局一维 <code>slot_mapping</code> 公式与 <code>_PagedState</code> 状态隔离。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. 打包 Prefill 与双后端注意力</div>
    <p>推导无填充变长打包与 <code>logits_indices</code> 显存节省，逐行对照 <code>flash_attn</code> 稠密块表与 <code>flashinfer</code> CSR 两阶段规划路径。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 编译融合与分桶 CUDA Graph</div>
    <p>从 CPU 发射墙量化 <code>torch.compile</code> 选择性融合收益，拆解 <code>CudaGraphRunner</code> 三大硬件不变量、无竞态填充偏移及两处源码陷阱。</p>
  </div>
</div>

---

## 一、Milestone 2 在 MiniEngine 全栈演进中的定位

Milestone 2 并不只是一次局部加速，而是把引擎的 KV 状态管理从“逐请求动态张量”切换到“全局静态页池”，为后续所有高级调度原语奠定地址稳定与页级可共享的基础设施：

| 演进维度 | [Milestone 1](../milestone1-batching/)（`batched`） | Milestone 2（`paged` + `compile` + `cuda-graph`） | 后续里程碑铺垫（[M3](../milestone3-chunked-radix/) / [M4](../milestone4-advanced/)） |
| :--- | :--- | :--- | :--- |
| **KV 存储模型** | 逐请求独立张量，每步 `F.pad` + `torch.cat` 拷贝扩容 | 全局预分配 **KVMemoryPool**，页主序 `(P, page_size, H_kv, D)`，设备指针终身固定 | M3 `RadixCache` 直接复用物理页号实现零拷贝前缀共享；M4 HiCache 按页粒度做 D2H / H2D 升降级 |
| **容量与准入控制** | 仅靠 `--max-running` 限流，无全局 KV 显存上限，高并发易 OOM | 启动期锁死静态显存池，`pool.num_free` 提供确定性准入边界 | M3 叠加 Decode 阶段页耗尽抢占恢复（Retraction） |
| **Prefill 执行** | 准入期逐条串行 `engine.prefill()` | 无填充打包批量前向 `paged_batched_prefill()`，N 条不等长 Prompt 展平为 `(1, T)` | M3 在打包前引入 `--prefill-chunk-size` 激活峰控预算 |
| **Decode 注意力** | 右填充至 `max_cache_len` + 浮点 `attention_mask` | 页表直接寻址（`flashinfer` 或 `flash_attn_varlen_func`），零拷贝读取离散物理页 | M4 投机解码在验证期复用同一页表并行验证 $K+1$ 个 Token |
| **算子发射路径** | 纯 PyTorch Eager 逐算子发射 | 逐层选择性 `torch.compile`（MLP + 4 类 RMSNorm）+ 分桶 `CudaGraphRunner` | 击穿小算子发射与 HBM 往返墙，逼近 L4 硬件带宽/算力上限 |

---

## 二、NVIDIA L4 (24 GB) 上 Qwen3-8B 的精确显存预算与碎片推导

从 Milestone 2 起，全部官方基准测试统一在 **NVIDIA L4 (24 GB GDDR6, 300 GB/s)** 与 **`Qwen/Qwen3-8B`** 上执行。在编写 `KVMemoryPool` 与调整 `--mem-fraction-static`、`--page-size` 之前，必须先从模型结构与内存分配优先级建立精确的字节级账本。

### 2.1 模型结构、单 Token 与单页 KV 体积

`miniengine/model.py` 中的 `ModelConfig.from_pretrained()` 直接读取 HuggingFace `config.json`。对于 **`Qwen/Qwen3-8B`**（BF16 精度），核心维度参数为：

- Transformer 层数：$L = 36$
- Query 注意力头数：$H_q = 32$，KV 注意力头数（GQA $4:1$）：$H_{\text{kv}} = 8$
- 显式单头维度：$d_h = 128$（注意：`ModelConfig` 显式读取 `hf.head_dim`，不可用 `hidden_size // num_attention_heads` 替代；例如 Qwen3-4B 的 `hidden_size = 2560, H_q = 32` 若相除得 $80$，而真实 `head_dim = 128`）
- 词表大小：$V = 151{,}936$，隐藏维度：$d_{\text{model}} = 4096$
- 元素字节数：BF16 / FP16 下 $b_{\text{elem}} = 2\text{ B}$

<div class="formula-card">

<div class="box-label">公式推导 1 · 单 Token KV 体积、单页字节数与 L4 物理页容量上限</div>

**1. 单 Token 全层 KV 显存占用**：每个 Token 在全部 $L$ 层均需同时保存 Key 与 Value（系数 $2$）：

$$
\text{Bytes}_{\text{tok}} = 2 \times L \times H_{\text{kv}} \times d_h \times b_{\text{elem}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB}
$$

**2. 单物理页全层字节数**（对应 `KVMemoryPool.from_budget()` 中的 `bytes_per_page`）：设每页容纳 $P = \text{page\_size}$ 个 Token，则：

$$
\text{Bytes}_{\text{page}}(P) = P \times \text{Bytes}_{\text{tok}} = 2 \cdot L \cdot H_{\text{kv}} \cdot P \cdot d_h \cdot b_{\text{elem}}
$$

当 $P = 32$ 时：

$$
\text{Bytes}_{\text{page}}(32) = 32 \times 147{,}456\text{ B} = 4{,}718{,}592\text{ B} = 4.5\text{ MiB}
$$

**3. `Engine._compute_kv_pool_bytes()` 三级预算优先级**（`engine.py` 第 286–330 行）：

在 `Engine.__init__()` 中，系统先通过 `with torch.device("meta"): self.model = CausalLM(config)` 在元设备构建骨架，再由 `load_weights(..., assign=True)` 将 safetensors 分片直接加载到 GPU（避免 CPU FP32 副本峰值内存，加载后单独物化非持久化缓冲区 `RotaryEmbedding.inv_freq`）。此时调用 `free, total = torch.cuda.mem_get_info()`，令 `used = total - free` 作为权重与 CUDA 运行时上下文的实测占用，按三级优先级确定 KV 池字节预算：

1. `--kv-pool-gb` 显式指定（最高优先级）：$\text{Bytes}_{\text{budget}} = \lfloor \text{kv\_pool\_gb} \times 10^9 \rfloor$；
2. `--mem-fraction-static`（Milestone 2 官方评测参数）：
   $$\text{Bytes}_{\text{budget}} = \max\!\big(0,\; \lfloor \text{total} \times f_{\text{static}} \rfloor - \text{used}\big)$$
3. 默认回退：$\text{Bytes}_{\text{budget}} = \max\!\big(10^9,\; \lfloor \text{free} - \text{activation\_reserve\_gb} \times 10^9 \rfloor\big)$（默认保留 `4.0 GB`）。

**4. 代入 NVIDIA L4 (24 GB) 与 `--mem-fraction-static 0.85`**（按 `engine.py` 十进制 $1\text{ GB} = 10^9\text{ B}$ 口径）：

$$
\text{Static Budget} = 24 \times 10^9 \times 0.85 = 20.4 \times 10^9\text{ B}\quad (20.4\text{ GB})
$$

余下的 $24.0 - 20.4 = 3.6\text{ GB}$ 显存被硬性留给**打包 Prefill 激活张量、FlashInfer 工作区（默认 `128 MB`）以及 CUDA Graph 私有工作缓冲池（`graph_pool_handle`）**。`Qwen/Qwen3-8B` 约 $8.19\text{B}$ 参数在 BF16 下连同 CUDA 上下文占 $\text{used} \approx 16.4\text{ GB}$，因此 KV 池可用字节预算与总页数（`from_budget` 施加下限 $16$ 页）为：

$$
\text{Bytes}_{\text{budget}} \approx 20.4\text{ GB} - 16.4\text{ GB} = 4.0 \times 10^9\text{ B}
$$

$$
\text{num\_pages} = \max\!\left(16,\; \left\lfloor \frac{4{,}000{,}000{,}000}{4{,}718{,}592} \right\rfloor\right) = 847\text{ 页}
$$

扣除永不分配的保留页 `SCRATCH_PAGE = 0`，实际可供真实请求分配的页数与总 Token 容量为：

$$
\text{usable\_pages} = 847 - 1 = \mathbf{846}\text{ 页}, \qquad C_{\text{tok}} = 846 \times 32 = \mathbf{27{,}072}\text{ tokens}
$$

</div>

<div class="intuition-box">

<div class="box-label">系统边界推演 · 27,072 Tokens 容量墙与高并发 OOM 根因</div>

在 `bench_serving` 默认负载（`--input-len 1024 --output-len 512`）下，单条满长请求峰值占用 $1024 + 512 = 1536\text{ tokens} = 48$ 页（$P = 32$）。因此单张 24 GB L4 运行 `Qwen3-8B` 时，整个 KV 池最多只能同时容纳：

$$
B_{\max}^{\text{full}} = \left\lfloor \frac{846}{48} \right\rfloor = \mathbf{17}\text{ 条满长并发请求}
$$

这从第一性原理直接解释了两大现象：其一，Milestone 1 在 `concurrency = 32` 下若缺乏全局 KV 预算上限必然触发 OOM；其二，即便开启了 Milestone 2 静态池，当并发需求超过 $17$ 条满长请求时，准入控流（以及 [Milestone 3](../milestone3-chunked-radix/) 的 Retraction 抢占机制）成为保持服务不崩溃的硬前提。

</div>

### 2.2 页大小 `--page-size` 的内部碎片与页表权衡

因为分页消除了物理连续要求，**外部碎片归零**，唯一的显存空间损耗来自每条序列最后一个未写满物理页的**尾部内部碎片**（Tail Internal Fragmentation）。

<div class="formula-card">

<div class="box-label">公式推导 2 · 尾部内部碎片期望与最坏界</div>

设请求当前长度为 $S \ge 1$，页大小为 $P$，则分配页数为 $m = \lceil S / P \rceil$，尾页有效槽位数为 $u = ((S - 1) \bmod P) + 1 \in \{1, 2, \dots, P\}$，空置浪费槽位数为：

$$
W(S) = mP - S = P - u \in \{0, 1, \dots, P - 1\}
$$

若并发请求的瞬时长度对 $P$ 取模近似均匀分布，则单请求期望浪费槽位数为：

$$
\mathbb{E}[W] = \frac{1}{P} \sum_{w=0}^{P-1} w = \frac{1}{P} \cdot \frac{(P - 1) P}{2} = \frac{P - 1}{2}\text{ tokens}
$$

对于并发批大小 $B$，全系统期望尾部浪费为 $B \cdot \frac{P - 1}{2}$ tokens，最坏浪费上界为 $B(P - 1)$ tokens；而每条长度为 $S$ 的序列在页表中占用的整型表项数为 $\lceil S / P \rceil$。页大小 $P$ 本质上是在**尾部内部碎片 $O(B \cdot P)$** 与**页表体积及内核读页寻址开销 $O(B \cdot S / P)$** 之间做折中。

</div>

下表量化了 L4 (`Qwen3-8B`, $\text{Bytes}_{\text{budget}} \approx 4.0\text{ GB}$) 下四种典型 `--page-size` 的资源剖面：

| `page_size` ($P$) | 单页体积（36 层） | 总页数 / 可用页数 | 总 Token 容量 | 1536-tok 页表项数 | 单请求期望浪费 $\frac{P-1}{2}$ | 16 并发期望总浪费 | 后端兼容性与工程特性 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`16`** | $2.25\text{ MiB}$ | $1{,}695$ / $1{,}694$ | $27{,}104$ | $96$ 项 | $7.5\text{ tok}$ ($1.05\text{ MiB}$) | $120\text{ tok}$ ($16.9\text{ MiB}$) | 碎片最小；页表长度翻倍，仅 `flashinfer` 原生支持 |
| **`32`** | $4.50\text{ MiB}$ | $847$ / $846$ | $27{,}072$ | $48$ 项 | $15.5\text{ tok}$ ($2.18\text{ MiB}$) | $248\text{ tok}$ ($34.9\text{ MiB}$) | **官方推荐甜点**：碎片低于总池 $0.9\%$，且完美满足 CUDA Graph 填充偏移安全条件 |
| **`128`** | $18.0\text{ MiB}$ | $211$ / $210$ | $26{,}880$ | $12$ 项 | $63.5\text{ tok}$ ($8.93\text{ MiB}$) | $1{,}016\text{ tok}$ ($142.9\text{ MiB}$) | 页表极小；短序列高并发下尾部碎片占比显著上升 |
| **`256`** | $36.0\text{ MiB}$ | $105$ / $104$ | $26{,}624$ | $6$ 项 | $127.5\text{ tok}$ ($17.9\text{ MiB}$) | $2{,}040\text{ tok}$ ($286.9\text{ MiB}$) | 兼容标准 `flash_attn` 2.x 二进制包的最小对齐粒度（`page_size % 256 == 0`）；`__main__.py` 默认值 |

> **CLI 默认值对齐提示**：`milestone2.md` 规范建议 `--page-size 32`，而仓库参考代码 `miniengine/__main__.py` 默认值设置为 `--page-size 256`、`--attention-backend flashinfer`、`--dtype float16`（以兼容 `flash_attn` 2.x）。在 L4 上跑 `Qwen3-8B` 官方评测时，务必显式传入 `--page-size 32` 与 `--mem-fraction-static 0.85`（以及按需指定 `--dtype bfloat16`）。

---

## 三、Part A：静态分页显存池 `KVMemoryPool` 与槽位寻址

### 3.1 Page-Major NHD 物理布局与 `KVMemoryPool` 接口契约

在 `miniengine/kv_memory_pool.py` 中，每一层 $l \in \{0, \dots, L-1\}$ 预分配一对全生命周期地址恒定的四维张量（**页主序 / NHD 布局**）：

$$
K_l,\; V_l \in \mathbb{R}^{\text{num\_pages} \times \text{page\_size} \times H_{\text{kv}} \times d_h}
$$

选择 **Page-Major NHD** 而非 `(num_pages, H_kv, page_size, d_h)`（HND）有两个直接硬件与接口原因：

1. **零转置对接注意力内核**：`flash_attn_varlen_func`（`block_table` 模式）与 `flashinfer`（`kv_layout="NHD"`）均原生接受 `(num_pages, page_size, num_kv_heads, head_dim)` 布局，在内核边界无需任何 `transpose` 或 `contiguous` 拷贝。
2. **一维展平零开销散射写入**：`k_pool.view(-1, num_kv_heads, head_dim)` 不触发任何数据拷贝，直接将前两维 `(num_pages, page_size)` 视图展平为连续的一维全局槽位数组 `[0, num_pages * page_size)`，单次 `index_copy_(0, slot_mapping, k_v)` 即可将整批 Token 的新 K/V 散射写入各自物理槽位。

| 符号 / 方法 | `kv_memory_pool.py` 核心行为与不变量 |
| :--- | :--- |
| `SCRATCH_PAGE = 0` | **第 0 号页永久保留作 CUDA Graph 填充垃圾桶**，启动时被排除在 `self._free` 之外，绝不分配给真实请求。 |
| `__init__(...)` | 校验 `num_pages >= 2`（至少 1 页保留 + 1 页可用）；逐层创建 `torch.zeros((num_pages, page_size, H_kv, d_h))`；初始化 `self._free = list(range(1, num_pages))`。 |
| `allocate(num_pages)` | 校验 `num_pages >= 0`；若 `num_pages == 0` 返回 `[]`；若 `len(self._free) < num_pages` 抛出 `RuntimeError("KV pool exhausted")`；否则弹出前 `num_pages` 个页号返回。 |
| `free(page_indices)` | 将已完成请求持有的物理页号列表通过 `self._free.extend(page_indices)` 归还空闲池。 |
| `pages_needed(seq_len)` | 当 `seq_len <= 0` 返回 `0`，否则返回 `math.ceil(seq_len / self.page_size)`。 |
| `num_free` / `kv_caches` | `num_free` 返回可用空闲页数（不含 Page 0）；`kv_caches` 返回 `list(zip(self.k_caches, self.v_caches))`，底层张量对象与虚拟地址全程永不变更。 |
| `from_budget(...)` | 类方法工厂：计算 `bytes_per_page`，令 `num_pages = max(16, bytes_budget // bytes_per_page)` 构造池实例。 |

### 3.2 模式无关的状态隔离与全局槽位映射图解

为了让 `miniengine/core.py` 中的公共数据结构 `Request` 在 `baseline`、`batched` 与 `paged` 三种模式下保持完全兼容，`engine.py` 没有在 `Request` 上塞入页表字段，而是在引擎内部维护 `self._paged_state: dict[str, _PagedState]`，每条活跃请求仅对应一条极轻量的簿记记录：

```python
@dataclass
class _PagedState:
    page_table: list[int] = field(default_factory=list)  # 逻辑页号 -> 物理页号
    cache_seq_len: int = 0                               # 已写入 KV 池的真实 Token 数
```

当请求结束时，调度器 `_finish_request()` 调用 `engine.free_paged_state(req)` 弹出 `_PagedState` 并将 `s.page_table` 全部归还 `KVMemoryPool`。

```text
逻辑请求视图 (Engine._paged_state)                物理显存池 KVMemoryPool (Per Layer l)
─────────────────────────────────                ──────────────────────────────────────────────────
Req A (cache_seq_len = 67, 需 ceil(67/32)=3 页)   shape = (num_pages, page_size=32, H_kv=8, D=128)
  page_table = [ 5, 12, 3 ]                      ┌────────────────────────────────────────────────┐
  logical page 0 (tok  0..31) ──────────────┐    │ Page 0: SCRATCH_PAGE (Graph 填充槽，永不分配)     │
  logical page 1 (tok 32..63) ──────────┐   │    ├────────────────────────────────────────────────┤
  logical page 2 (tok 64..66) ──────┐   │   │    │ Page 1: [空闲]  ∈ self._free                   │
  (下步写入 pos=67 → offset=3)      │   │   │    │ Page 2: [空闲]  ∈ self._free                   │
                                    │   │   │    │ Page 3: [Req A 逻辑页2: tok 64..66 | 空 29 槽]  │◀─┐
Req B (cache_seq_len = 35, 需 2 页)  │   │   └───▶│ Page 4: [空闲]  ∈ self._free                   │  │
  page_table = [ 8, 19 ]            │   │        │ Page 5: [Req A 逻辑页0: tok  0..31 满页]        │  │
  logical page 0 (tok  0..31) ──────┼───┼───┐    │ ...                                            │  │
  logical page 1 (tok 32..34) ──┐   │   └───┼───▶│ Page 12:[Req A 逻辑页1: tok 32..63 满页]       │  │
                                │   └───────┼────┼────────────────────────────────────────────────┘  │
                                │           └───▶│ Page 8: [Req B 逻辑页0: tok  0..31 满页]          │
                                └───────────────▶│ Page 19:[Req B 逻辑页1: tok 32..34 | 空 29 槽]  │
                                                 └────────────────────────────────────────────────┘
```

<div class="formula-card">

<div class="box-label">核心映射 · 全局一维槽位下标（Slot Mapping）</div>

对于处于逻辑位置 $\text{pos} \in [0, \text{seq\_len})$ 的任意 Token，其逻辑页号、物理页号、页内偏移与全局展平槽位下标由整除与取模唯一确定：

$$
\text{logical\_page} = \left\lfloor \frac{\text{pos}}{P} \right\rfloor, \qquad
\text{physical\_page} = \text{page\_table}[\text{logical\_page}], \qquad
\text{offset} = \text{pos} \bmod P
$$

$$
\text{slot} = \text{physical\_page} \times P + \text{offset}
$$

**步进验算**：上图中 Req A 在 `cache_seq_len = 67` 时进入下一轮 Decode（`P = 32`）。首先检查 `pages_needed(67 + 1) = 3 <= len([5, 12, 3])`，无需扩页；新 Token 的逻辑位置为 $\text{pos} = 67$（历史 Token 占 `0..66`），于是 $\lfloor 67 / 32 \rfloor = 2 \implies \text{physical\_page} = \text{page\_table}[2] = 3$，$\text{offset} = 67 \bmod 32 = 3$，$\text{slot} = 3 \times 32 + 3 = 99$。`model.py` 第 357 行直接通过 `k_pool.view(-1, 8, 128).index_copy_(0, slot_mapping, k_v)` 将新向量写入第 99 号全局槽位。当推进到 `cache_seq_len = 96` 时，`pages_needed(97) = 4 > 3`，`paged_batched_decode()` 立即调用 `pool.allocate(1)` 追加第 4 页再执行前向。

</div>

---

## 四、Part B：无填充打包 Prefill 与双后端 PagedAttention 剖析

### 4.1 无填充打包 Prefill（`paged_batched_prefill`）与 `logits_indices` 显存裁剪

在 Milestone 1 中，新准入的 $N$ 条 Prompt 必须逐条串行调用 `engine.prefill()`；若采用朴素批量右填充，则所有序列被迫对齐到 $L_{\max} = \max_i L_i$，产生大量无效矩阵乘法。Milestone 2 的 `paged_batched_prefill()`（`engine.py` 第 520–557 行）通过三步彻底消除浪费：

1. **展平打包（Zero Padding）**：将 $N$ 条不等长序列直接拼接为一维打包张量 `input_ids`（形状 `(1, T)`，其中 $T = \sum_{i=1}^N L_i$），各请求的 `position_ids` 各自独立从 `0` 递增到 $L_i - 1$。
2. **因果边界隔离**：用前缀和张量 `cu_seqlens = [0, L_1, L_1+L_2, ..., T]`（或 FlashInfer 的 `qo_indptr`）界定每条请求的起止范围，内核仅在各区间内部施加因果掩码，杜绝跨请求 Attention 串扰。
3. **末位 `logits_indices` 投影裁剪**（`model.py` 第 587–594 行）：Prefill 只需为每条请求的**最后一个位置**采样首个输出 Token，因此在进入庞大的 `lm_head`（权重形状 $151{,}936 \times 4096$）之前，先按 `last_idx = (cu[1:] - 1).long()` 对隐藏状态执行 `hidden[0].index_select(0, logits_indices).unsqueeze(0)`，将输出维度从 `(1, T, V)` 压缩为 `(1, N, V)`。

<div class="formula-card">

<div class="box-label">公式推导 3 · 打包 Prefill 算力节省率与 `logits_indices` 激活显存压缩比</div>

**1. 相对右填充批量 Prefill 的算力节省**：设批内 $N$ 条 Prompt 长度为 $L_1, \dots, L_N$，均值 $\bar{L} = T / N$，最大值 $L_{\max} = \max_i L_i$。线性层与 MLP 的计算量与输入 Token 总数成正比，因此右填充方案浪费的算力比例为：

$$
\eta_{\text{pad\_waste}} = 1 - \frac{\sum_{i=1}^{N} L_i}{N \cdot L_{\max}} = 1 - \frac{\bar{L}}{L_{\max}}
$$

- 在 `bench_serving --randomness 0.5`（长度均匀采样自 $[L/2, L]$）下，$\mathbb{E}[\bar{L}] = 0.75 L$，大批量下 $L_{\max} \to L$，打包执行直接省去约 **$25\%$** 的无效线性层计算；
- 当出现长短混排（如 $L = [120, 45, 310]$，$T = 475$ vs $3 \times 310 = 930$）时，算力节省高达 $1 - 475 / 930 = \mathbf{48.9\%}$。

**2. `logits_indices` 裁剪的峰值激活显存收益**：对 `Qwen3-8B`（$V = 151{,}936$, BF16），若对全部 $T$ 个 Token 物化完整 `logits` 张量，瞬时显存占用为：

$$
M_{\text{logits}}^{\text{full}} = T \times V \times 2\text{ B} \xlongequal{T=4096} 4096 \times 151{,}936 \times 2\text{ B} \approx \mathbf{1.24\text{ GB}}
$$

在 L4 仅剩 $3.6\text{ GB}$ 动态激活预留的紧凑预算下，全量物化极易引发 Prefill OOM；而启用 `logits_indices` 后（设 $N = 8$ 条请求），`logits` 体积暴降至：

$$
M_{\text{logits}}^{\text{indexed}} = N \times V \times 2\text{ B} \xlongequal{N=8} 8 \times 151{,}936 \times 2\text{ B} \approx \mathbf{2.43\text{ MB}} \quad (\text{压缩 } \mathbf{512\times})
$$

</div>

### 4.2 双注意力后端对比：`flash_attn` vs. `flashinfer`

MiniEngine 在 `engine.py` 与 `model.py` 中同时封装了 `flashinfer`（默认）与 `flash_attn` 两套分页注意力后端。两者的核心分歧在于**页表数据结构（稠密二维矩阵 vs. CSR 压缩稀疏行）**以及**内核调度规划时机（逐层现场计算 vs. 每步一次 `plan()` 跨 36 层复用）**：

| 对比维度 | `flash_attn` 后端（`--attention-backend flash_attn`） | `flashinfer` 后端（默认，`--attention-backend flashinfer`） |
| :--- | :--- | :--- |
| **页大小限制** | 标准 `flash_attn` 2.x 预编译包要求 `page_size % 256 == 0` | **支持任意页大小**（如 `16`、`32`、`64`），同时提供 Tensor Core 优化的 Decode 内核 |
| **KV 写入原语** | 先构造 1D `slot_mapping`，每层调用 `k_pool.view(-1, H_kv, D).index_copy_(0, slot_mapping, k_v)` | 每层传入 `(batch_indices, positions)` 与 CSR 页表，调用融合内核 `append_paged_kv_cache(..., kv_layout="NHD")` |
| **页表数据结构** | 稠密二维矩阵 `block_table`，形状 `(B, max_pages)`（短行末尾补 `0`） | 压缩稀疏行 **CSR** 三元组：`kv_indptr (B+1,)`、`kv_indices (sum_pages,)`、`kv_last_page_len (B,)` |
| **长度元数据** | `cu_seqlens_q`、`cu_seqlens_k`、`max_seqlen_q`、`max_seqlen_k` | Prefill 传 `qo_indptr` + `causal=True`；Decode 仅传 CSR 页表（隐含 `q_len = 1`） |
| **调度规划位置** | 无独立规划步；36 层每层直接调用 `flash_attn_varlen_func(...)` | 在 `engine.py` 每步前向**之前仅调用一次 `wrapper.plan(...)`**，结果打包进 `FlashInferContext` 跨 36 层共享，每层仅调用 `fi_ctx.wrapper.run(q_v, (k_pool, v_pool))` |
| **额外显存开销** | 无额外常驻工作区 | 预分配一块共享工作区 `self._fi_workspace`（默认 `128 MB`，由 `--flashinfer-workspace-mb` 控制） |

> **关键边界公式——`kv_last_page_len` 为什么必须写成 `((n - 1) % ps) + 1`？**
> 在 `engine.py` 第 619 行与第 756 行中，序列长度为 $n > 0$ 时尾页有效长度写为 `((n - 1) % ps) + 1` 而非 `n % ps`。因为当 $n$ 恰好是页大小 $P$ 的整数倍（例如 $n = 32, P = 32$）时，最后一页是**满页**（含 32 个有效 Token）而非 0 个 Token；若错写成 `n % ps = 0`，FlashInfer 会直接忽略整张尾页的全部 32 个 Token，导致上下文截断与精度崩溃。

在下方交互图谱中切换 **FlashInfer** 与 **FlashAttention-4** 等前沿内核卡片，直观对照 FlashInfer 如何用统一的 Block-Sparse / CSR 抽象同时覆盖 Paged KV、Ragged Prefill 与负载均衡调度（详见 [Lecture 10](../lec10-efficient-attention/)）：

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

### 4.3 源码深度审计：`scheduler.py` 的同批页数超发陷阱

翻开 `miniengine/scheduler.py` 第 197–207 行的 `_step_paged()` 准入循环，可以看到一段极易在压力测试下引爆的边界缺陷：

```python
with self._lock:
    to_prefill: list[Request] = []
    while (
        self.waiting
        and len(self.running) + len(to_prefill) < self.max_running
    ):
        req = self.waiting[0]
        if pool.num_free < pool.pages_needed(len(req.input_ids)):  # 未扣除本批已预留页数！
            break
        to_prefill.append(self.waiting.popleft())
```

<div class="intuition-box">

<div class="box-label">源码避坑 · 同批超发（Over-Admission）与 Decode 扩页 OOM 的双重风险</div>

1. **同批准入累加器缺失**：上述 `while` 循环逐条检查 `pool.num_free < pool.pages_needed(len(req.input_ids))`，却没有在循环内扣减前面已经加入 `to_prefill` 的请求即将消耗的页数（真实 `pool.allocate()` 要等到循环结束进入 `paged_batched_prefill()` 后才执行）。只要剩余空闲页满足单条请求却小于 $\sum_{r \in \text{to\_prefill}} \text{pages\_needed}(r)$，紧接着就会抛出 `RuntimeError: KV pool exhausted`。工程修复只需引入累加器 `reserved_pages`：
   ```python
   reserved_pages = 0
   while self.waiting and len(self.running) + len(to_prefill) < self.max_running:
       need = pool.pages_needed(len(self.waiting[0].input_ids))
       if pool.num_free - reserved_pages < need:
           break
       reserved_pages += need
       to_prefill.append(self.waiting.popleft())
   ```
2. **Decode 跨页动态扩页风险**：即使 Prefill 阶段按上述方式严格控流，已进入 `running` 集合的多条请求在随后的 Decode 迭代中仍会不断跨越页边界（`paged_batched_decode()` 第 661–663 行）。若池子在 Prefill 时被填得过满且未为 `running` 预留足够增长余量，后续某步 Decode 跨页调用 `pool.allocate(1)` 时依然可能池满。彻底解决这一问题正是 [Milestone 3](../milestone3-chunked-radix/) 引入 **Retraction（抢占与重排队）** 的直接动因。

</div>

**Part B 性能达标线**：PagedAttention + 无填充打包批量 Prefill 需在 `bench_serving` 上实现相对 Milestone 1 `batched` **$\ge 2\times$ 吞吐量提升**（在高并发与变长输入下收益尤为显著）。

---

## 五、Part C：击穿 CPU 发射墙——选择性 `torch.compile` 与手动分桶 CUDA Graph

消除动态 KV 拷贝与 Padding 浪费后，Decode 阶段的下一个瓶颈转移到了 **Python 调度与小算子发射开销（Kernel Launch Overhead）** 以及**未融合逐元素算子的冗余 HBM 往返**。

<div class="formula-card">

<div class="box-label">第一性原理估算 · 为什么 36 层 Eager Decode 会被小算子发射与未融合访存拖慢？</div>

以 `Qwen/Qwen3-8B`（$L = 36$ 层，BF16 权重 $\approx 16.4\text{ GB}$）在 NVIDIA L4（GDDR6 带宽 $B_{\text{mem}} = 300\text{ GB/s}$）上执行单步低并发 Decode 为例：

1. **纯权重搬运硬件下界**：
   $$T_{\text{weight\_io}} = \frac{16.4\text{ GB}}{300\text{ GB/s}} \approx 54.7\text{ ms}$$
2. **未融合小算子数量爆炸**：检查 `miniengine/model.py` 的单个 `TransformerBlock`，每层包含：
   - 4 个 `RMSNorm`（`input_layernorm`、`post_attention_layernorm`、`self_attn.q_norm`、`self_attn.k_norm`），每个在 Eager 模式下拆为 `to(fp32) → pow(2) → mean → + eps → rsqrt → * → to(bf16) → * weight` 共 **7–8 个微小 Kernel**（合计每层 ~30 个 Kernel，**36 层超 1,000 个 Kernel**）；
   - 2 处 `apply_rotary_emb`（含 `transpose`、`chunk`、`cat`、两次逐元素乘与一次加法）、SwiGLU 中的 `F.silu(gate) * up`、残差加法与多次 `view/contiguous`，再加上 QKV/O/MLP 线性投影与 Attention 内核。
   - 整步前向的 CPU 侧 Python 调度 + `cudaLaunchKernel` 总数超过 **$1{,}400$ 次**。按每次 Dispatch（Python 栈帧 + ATen 分发 + CUDA 驱动提交）约 $8$–$15\;\mu\text{s}$ 计，单步仅 CPU 侧发射与同步间隙就吞掉 **$11$–$21\text{ ms}$**，外加数百次本可留在片上寄存器里的中间激活 HBM 往返——在 L4 上足以占据总步时的 **$20\%$–$35\%$**（在带宽更高的 H100 上甚至反超 GPU 计算本身）。

</div>

### 5.1 为什么整模 `torch.compile` 会反向退化，而选择性编译有效？

直接对整张模型调用 `self.model = torch.compile(self.model)` 在动态服务引擎中往往适得其反，根源在于 **TorchDynamo 的 Guard 机制与图断裂（Graph Break）**：

1. **动态形状触发重编译震荡**：Prefill 的 `(1, T_prefill)`、Decode 的 `(1, B)` 以及每步递增的 `cache_seq_len` 会不断击穿静态形参 Guard，触发反复重编译（Recompilation），超过默认 `recompile_limit = 8` 后直接静默回退到 Eager 模式，白白付出编译期停顿。
2. **隐式同步与 C++/CUDA 扩展断裂**：若误走非分页路径的 `RotaryEmbedding.forward()`，其内部的 `int(position_ids.max().item()) + 1` 会强制引入 CPU↔GPU 同步并打断计算图；而 `flash_attn_varlen_func` 与 `flashinfer` 内部包含自定义 CUDA 扩展和 Host 侧 `plan()` 调度，Dynamo 无法跨注意力边界融合，反而把整张 36 层计算图切碎成上百段碎片子图。

**MiniEngine 的正确切刀（`engine.py` 第 205–220 行）**：仅对**无 Python 控制流分支、纯逐元素/规约密集、最适合 Triton 融合**的 5 类逐层子模块启用 `dynamic=True`：

```python
for layer in self.model.model.layers:
    layer.mlp = torch.compile(layer.mlp, dynamic=True)
    layer.input_layernorm = torch.compile(layer.input_layernorm, dynamic=True)
    layer.post_attention_layernorm = torch.compile(layer.post_attention_layernorm, dynamic=True)
    layer.self_attn.q_norm = torch.compile(layer.self_attn.q_norm, dynamic=True)
    layer.self_attn.k_norm = torch.compile(layer.self_attn.k_norm, dynamic=True)
```

同时，在 `_fa_kwargs_prefill` 与 `_fa_kwargs_decode` 中刻意将 `max_seqlen_k` 钉死为常量 `self.max_position`（而非随步增长的 `max(cache_lens)`），避免外围逻辑因标量变化触发重追踪。

**这一选择性编译精确融合了两处热区**：
- **4 类 `RMSNorm` 融合**：Inductor 将 7–8 个碎片算子编译为**单个 Triton Kernel**，方差计算、开方倒数与权重缩放全部在片上寄存器/SRAM 完成，全模型瞬间削减约 **900+ 次 Kernel 发射**，并将每处 Norm 的 HBM 读写压缩为 **1 读 1 写**。
- **`SwiGLU MLP` 融合**：把 `F.silu(gate) * up` 融合为单个逐元素 Triton 内核，省去 `silu(gate)` 完整中间激活写回 HBM 再读回的往返开销。

**`torch.compile` 达标线**：相对纯 `paged` 基线，在**吞吐量与延迟上均实现 $\ge 10\%$ 提升**。

### 5.2 加分项：手动分桶 CUDA Graph（`CudaGraphRunner`）

即使经过选择性 `torch.compile`，36 层前向仍剩余数百次 Kernel 发射与 Python 循环开销。**CUDA Graph** 在预热期将整张 36 层 Decode 前向中全部 GPU Kernel 的启动配置、网格维度与设备虚拟指针一次性录制进驱动命令队列；运行时 CPU 只需发射 **1 次 `cudaGraphLaunch`（`graph.replay()`）**，GPU 即可在内部零间隙连续执行完所有数百个内核。

因为录制结果硬编码了**设备虚拟地址（Device Pointer）**与**张量形状（Grid/Block Size）**，`CudaGraphRunner`（`engine.py` 第 828–1129 行）必须严格维护三大硬件不变量：

```text
运行时动态输入 (Python 列表)             预分配固定地址缓冲区 (桶 bs = 8)             CUDA Graph 回放
────────────────────────────            ───────────────────────────────────          ─────────────────
requests (B = 5 条活跃请求)              g["input_ids"]     (1, 8)  [r0..r4 | 0,0,0]
  │                                     g["position_ids"]  (1, 8)  [p0..p4 | 0,0,0]
  ├─▶ 向上对齐至最小桶 bs = 8             g["slot_mapping"]  (8,)    [s0..s4 | 0,1,2] ──▶ graph.replay()
  │                                       (n_pad=3 写入 SCRATCH_PAGE 偏移 0,1,2)            │
  └─▶ 原地 .copy_() / .zero_() 覆写      g["logits"]        (1, 8, vocab) ◀──────────────────┘
      (绝不重新绑定新张量引用！)               └─▶ 切片返回 g["logits"][0, :5] ──▶ 图外 sample_token()
```

#### 三大硬件不变量与实现细节

1. **张量身份与显存池稳定**：
   - 每个分桶 `bs`（默认 `--cuda-graph-batch-sizes 1,2,4,8,16,32`）各自预分配固定输入张量，运行时仅用 `.copy_()`、`.zero_()`、`.fill_()` 原地覆写内容，绝不重新赋值替换张量引用。
   - 捕获全部 6 个桶时共享同一块 `self._mempool = torch.cuda.graph_pool_handle()`（`engine.py` 第 871、910、984 行），使各桶图复用同一片中间激活显存池，避免 6 倍激活显存浪费。
   - 越界安全兜底：`can_handle(B, max_pages)` 要求 `B <= batch_sizes[-1]` 且 `max_pages <= cuda_graph_max_pages`，超出任一阈值即透明回退到 `_paged_decode_eager()`。
2. **捕获区内绝对零 CPU↔GPU 同步**：
   - `Engine.__init__()` 在初始化阶段调用 `rotary_emb.preallocate(max_position)`，分页前向统一走无 `.item()` 同步的 `forward_indexed()`。
   - `sampler.py` 中的 `sample_token()` 包含每请求差异化的 `repetition_penalty`、Top-k/Top-p 及触发同步的 `.argmax().item()` / `torch.multinomial().item()`，必须严格留在 `graph.replay()` 之后、图外执行。
   - 与 `torch.compile` 叠加时，**先编译、再跑 3 次 Warmup 前向 + `torch.cuda.synchronize()`、最后捕获**（`engine.py` 第 904–912、978–986 行），确保 Triton 编译与缓存分配在捕获前全部收敛。
3. **双后端如何把动态页表塞进静态图**：
   - **`flash_attn` 路径**：捕获固定形状 `(bs, max_pages)` 的 `block_table` 与 `(bs + 1,)` 的 `cu`；运行时图外原地更新 `g["slot_mapping"]`、`g["cu"]`、`g["page_table"]`，随后直接 `replay()`。
   - **`flashinfer` 路径（图外规划 + 图内执行两阶段解耦）**：初始化时为每个桶 `bs` 创建带 `use_cuda_graph=True` 的专属 `BatchDecodeWithPagedKVCacheWrapper`，将固定地址的 `kv_indptr`、`kv_indices`、`kv_last_page_len` 绑定给该 wrapper，并在捕获期以最坏情况（每请求占满 `max_pages` 个 `SCRATCH_PAGE`）完成一次 `plan()` + 3 次预热 + 图录制。运行时每步 Decode：
     1. **图外**：将本步实时 CSR 页表 `.copy_()` 进 `bufs`，并在图外调用 `wrapper.plan(...)`——`plan()` 会把最新的分块负载均衡调度表写入固定地址的 `self._fi_workspace` 与绑定缓冲区；
     2. **图内**：`g["graph"].replay()` 中的 `append_paged_kv_cache` 与 `wrapper.run()` 直接从这些地址不变的缓冲区读取本步最新调度信息！

<div class="intuition-box">

<div class="box-label">高阶源码审计 · `CudaGraphRunner` 中的两处隐蔽边界条件</div>

1. **无竞态填充偏移的数学前置约束（`n_pad < page_size`）**：
   当实际批大小 $B < \text{bs}$ 时，多出的 $n_{\text{pad}} = \text{bs} - B$ 个虚拟槽位必须写入 `SCRATCH_PAGE = 0` 上**互不相同的页内偏移** `0, 1, ..., n_pad - 1`（`engine.py` 第 1050 行 `self.scratch * self.page_size + torch.arange(n_pad)` 与第 1094 行 `positions.extend(range(n_pad))`），以防并行散射线程束对同一地址产生写竞争（Write Race）。但请注意其隐含约束：

   $$
   \max_{\text{相邻桶 }(b_{k-1}, b_k)} (b_k - b_{k-1} - 1) \;<\; \text{page\_size}
   $$

   对于默认桶 `[1, 2, 4, 8, 16, 32]`，最大填充数出现在 $B = 17, \text{bs} = 32$ 时，即 $n_{\text{pad}} = 15$，因此 `page_size >= 16` 是安全底线；若人为把 `--page-size` 设小到 `8` 或拉大桶间距使 $n_{\text{pad}} \ge \text{page\_size}$，则 `0 * page_size + offset` 会**溢出第 0 号保留页并覆写第 1 号真实用户页的 KV 缓存**！

2. **`--cuda-graph-max-pages` 默认值为 `32` 导致长序列静默回退**：
   查看 `miniengine/__main__.py` 第 137 行与 `engine.py` 第 82 行：`--cuda-graph-max-pages` 默认为 **`32`**。当使用官方推荐的 `--page-size 32` 时，CUDA Graph 支持的单请求最大上下文长度为 $32 \times 32 = 1024\text{ tokens}$。在默认 `bench_serving --input-len 1024 --output-len 512`（峰值 $1536\text{ tokens} = 48$ 页）评测中，**每条请求只要生成第 1 个输出 Token 就会超出 32 页上限**，触发 `can_handle(B, max_pages=33) == False`，整批 Decode 静默退化回 Eager 执行！因此评测 `--page-size 32 --cuda-graph` 时，务必显式调大 `--cuda-graph-max-pages 64`（或更大）以覆盖完整 `input_len + output_len`。

</div>

**CUDA Graph 达标线**：相对 `paged + torch.compile`，在**吞吐量与延迟上均再实现 $\ge 20\%$ 提升**。

---

## 六、运行命令、CLI 参数清单与评测交付规范

### 6.1 标准启动与基准评测命令

```bash
# 1. Milestone 1 基线（对照精度与吞吐基准）
python -m miniengine --model Qwen/Qwen3-8B --dtype bfloat16 --mode batched

# 2. Milestone 2 必选配置：Paged KV + torch.compile
python -m miniengine --model Qwen/Qwen3-8B --dtype bfloat16 \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile

# 3. 叠加加分项：手动分桶 CUDA Graphs（注意为 1024+512 负载放宽 --cuda-graph-max-pages）
python -m miniengine --model Qwen/Qwen3-8B --dtype bfloat16 \
    --mode paged --mem-fraction-static 0.85 \
    --page-size 32 --torch-compile \
    --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32 \
    --cuda-graph-max-pages 64

# 4. 精度门禁基准（验证 paged 与 paged + torch.compile 相对 M1 无退化）
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# 5. 吞吐与延迟基准（默认 1024 in / 512 out, randomness=0.5, conc=1..32）
python -m benchmark.bench_serving --concurrencies 1,2,4,8,16,32
```

### 6.2 完整 CLI 参数对照表

| 参数标志 | 要求等级 | 参考代码默认值 | 工程语义与配置要点 |
| :--- | :---: | :---: | :--- |
| `--mode paged` | 必选 | `paged` | 启用静态分页 KV 池 + 打包 Prefill + PagedAttention Decode 路径 |
| `--mem-fraction-static` | 必选 | `None` | 静态张量（模型权重 + KV 池）占 GPU 总显存比例；L4 跑 Qwen3-8B 建议 `0.85` |
| `--page-size` | 必选 | `256`（评测用 `32`） | 每页 Token 数；`flashinfer` 支持任意页大小，`flash_attn` 2.x 要求 `% 256 == 0` |
| `--torch-compile` | 必选 | `False` | 逐层对 `mlp`、`input/post_attention_layernorm`、`q_norm`、`k_norm` 开启 `dynamic=True` 编译 |
| `--cuda-graph` | 加分项 | `False` | 启用 `CudaGraphRunner` 分桶捕获与回放（强依赖 `--mode paged`） |
| `--cuda-graph-batch-sizes` | 加分项 | `1,2,4,8,16,32` | 逗号分隔的 CUDA Graph 分桶批大小列表 |
| `--cuda-graph-max-pages` | 引擎扩展 | `32` | 单请求捕获图页表上限；小页大小长上下文场景务必调大（如 `64` / `128`） |
| `--attention-backend` | 引擎扩展 | `flashinfer` | 选择 `flashinfer`（默认）或 `flash_attn` 分页注意力内核 |
| `--flashinfer-workspace-mb` | 引擎扩展 | `128` | FlashInfer `BatchPrefill/Decode` 共享工作区字节数（MB） |
| `--kv-pool-gb` / `--activation-reserve-gb` | 引擎扩展 | `None` / `4.0` | 显式覆盖 KV 池大小 / 未设静态比例时的回退激活预留显存 |
| `--max-position` | 引擎扩展 | `16384` | 预分配 RoPE 正余弦表上限及 FlashAttention 钉死的 `max_seqlen_k` |

### 6.3 Gradescope PDF 报告与达标线清单

所有评测结果须统一在 **NVIDIA L4 GPU + `Qwen/Qwen3-8B`** 上采集并附完整终端截图：

1. **精度回归门禁（Accuracy）**：在 MMLU（`--num-samples 200`）和/或 GSM8K（`--num-samples 100`）上运行 `bench_accuracy`，证明 `paged` 与 `paged + torch.compile` 在统计噪声范围内与 Milestone 1 `batched` 一致。
2. **四档阶梯吞吐与延迟基准（Throughput & Latency）**：每张 `bench_serving` 截图须完整呈现 **TTFT p50/p99**、**TPOT p50/p99** 与 **Generation Throughput (tok/s)**：
   - Milestone 1 `batched` 基线；
   - Milestone 2 `paged`（达标线：**$\ge 2\times$ 吞吐** 相对 `batched`）；
   - `paged + torch.compile`（达标线：**$\ge 10\%$ 吞吐与延迟双提升** 相对 `paged`）；
   - `paged + torch.compile + cuda-graph`（加分项达标线：**$\ge 20\%$ 吞吐与延迟双提升** 相对 `paged + torch.compile`）。
3. **页大小对照实验（Page-size Comparison）**：在两组不同 `--page-size`（如 `16` vs. `128`）下运行 `bench_serving` 并分析碎片、页表体积与解码速度权衡。
4. **书面剖析两板块**：① **设计与实现**（存储布局、空闲链表、页表格式、Prefill/Decode 接入、编译切分点、CUDA Graph 结构）；② **性能收益来源归因**（逐项把实测 TTFT / TPOT / 吞吐数字映射回所消除的物理瓶颈）。

<div class="takeaway">

**Milestone 2 核心工程结论**：静态预分配 `KVMemoryPool` 并非单纯为了省去 `torch.cat` 拷贝，它同时交付了三项解锁现代推理引擎的底层原语——**确定性的显存容量边界**、**可被 `flashinfer` / `flash_attn` 零拷贝寻址的 NHD 离散页池**，以及**全生命周期恒定的设备虚拟指针**。只有建立在指针稳定性之上，选择性 `torch.compile` 与分桶 `CudaGraphRunner` 才能安全叠加，把自回归 Decode 推向 GPU 硬件带宽与算力的真实极限。

</div>

---

## 七、深度推导与源码排错实战练习

{% details 练习 1：L4 + Qwen3-8B 显存池容量核算与 `--page-size` 碎片量化 %}

**题目**：在单张 **NVIDIA L4 (24 GB)** 上部署 **`Qwen/Qwen3-8B`**（$L=36, H_{\text{kv}}=8, d_h=128$, BF16 权重及 CUDA 上下文占 `16.4 GB`），设置 `--mem-fraction-static 0.85`。
1. 分别采用 `--page-size 16`、`32`、`128` 与 `256` 时，各可获得多少**可用物理页**与**最大 Token 容量**？
2. 当 `concurrency = 16` 且每条请求最终长度为 `1024 + 512 = 1536` tokens，在稳态随机生成进度下估算四种页大小的**期望尾部内部碎片（tokens 与 MiB）**，并判断并发升至 `20` 时是否能全量并发容纳？

**解答与推导**：
1. **显存预算与可用页数**：
   - 静态预算 $= 24 \times 10^9 \times 0.85 = 20.4 \times 10^9\text{ B}$，扣除 `16.4 GB` 得 $\text{Bytes}_{\text{budget}} = 4.0 \times 10^9\text{ B}$。
   - 单 Token KV $= 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB}$。
   - $P = 16$：单页 $= 2{,}359{,}296\text{ B}$ ($2.25\text{ MiB}$)，总页 $\lfloor 4\times 10^9 / 2{,}359{,}296 \rfloor = 1{,}695$，扣除 `SCRATCH_PAGE = 0` 得 **$1{,}694$ 可用页**，容量 $= 27{,}104\text{ tokens}$。
   - $P = 32$：单页 $= 4{,}718{,}592\text{ B}$ ($4.50\text{ MiB}$)，总页 $847$，**$846$ 可用页**，容量 $= 27{,}072\text{ tokens}$。
   - $P = 128$：单页 $= 18{,}874{,}368\text{ B}$ ($18.0\text{ MiB}$)，总页 $211$，**$210$ 可用页**，容量 $= 26{,}880\text{ tokens}$。
   - $P = 256$：单页 $= 37{,}748{,}736\text{ B}$ ($36.0\text{ MiB}$)，总页 $105$，**$104$ 可用页**，容量 $= 26{,}624\text{ tokens}$。
2. **期望尾部碎片与并发上限**：
   - 代入 $\mathbb{E}[W_{\text{total}}] = B \cdot \frac{P-1}{2}$（$B = 16$）：
     - $P = 16$：$16 \times 7.5 = 120\text{ tok}$（$16.9\text{ MiB}$）；
     - $P = 32$：$16 \times 15.5 = 248\text{ tok}$（$34.9\text{ MiB}$）；
     - $P = 128$：$16 \times 63.5 = 1{,}016\text{ tok}$（$142.9\text{ MiB}$）；
     - $P = 256$：$16 \times 127.5 = 2{,}040\text{ tok}$（$286.9\text{ MiB}$）。
   - **并发验算**：16 条满长请求共需 $16 \times 1536 = 24{,}576\text{ tokens}$，在四种页大小下均小于可用总容量（$26{,}624 \sim 27{,}104$），可安全并发；若并发增至 20（需 $30{,}720\text{ tokens}$），则必然超出 KV 池硬上限，必须通过准入控流排队（若未修复 `scheduler.py` 第 204 行的 `reserved_pages` 累加器则会直接抛出 `KV pool exhausted`）。

{% enddetails %}

{% details 练习 2：双后端 PagedAttention 索引排错（4 处隐蔽 Bug） %}

**题目**：下面是一段混写 `flash_attn` 与 `flashinfer` 分页解码元数据的错误代码片段。单请求短序列下看似能吐字，但在长序列或高并发下 MMLU 准确率断崖式下跌。请逐行找出全部 **4 个索引 Bug**：

```python
# 错误片段 A：flash_attn 分页解码元数据
cu_q = _cu_seqlens([1] * B, device)
cu_k = _cu_seqlens([s.cache_seq_len for s in states], device)        # Bug 1
slot_mapping = _to_long(
    [s.page_table[-1] * ps + (s.cache_seq_len - 1) % ps              # Bug 2
     for s in states], device
)
position_ids = _to_long([s.cache_seq_len - 1 for s in states], device).unsqueeze(0)  # Bug 3

# 错误片段 B：flashinfer 尾页长度计算（new_lens = [s.cache_seq_len + 1 for s in states]）
kv_last_page_len = torch.tensor([n % ps for n in new_lens], dtype=torch.int32, device=device)  # Bug 4
```

**解答与排查**：
1. **Bug 1（`cu_seqlens_k` 漏算当前新 Token）**：`index_copy_` 在进入注意力内核前已将本步新 Token 写入逻辑位置 `s.cache_seq_len`，因此 Attention 需要覆盖的总 KV 长度是 **`s.cache_seq_len + 1`**（历史 `0 .. cache_seq_len - 1` 加上当前自身）。少加 1 会让新 Token 无法 Attend 到自己，且在 `causal=True` 右对齐语义下造成整个区间错位。正确：`[s.cache_seq_len + 1 for s in states]`。
2. **Bug 2（`slot_mapping` 用 `cache_seq_len - 1` 覆写历史 Token 且跨页错位）**：`s.cache_seq_len` 表示已存入池中的 Token 数（占用下标 `0 .. cache_seq_len - 1`），新 Token 必须写入逻辑位置 **`s.cache_seq_len`**。写成 `cache_seq_len - 1` 会覆写上一步的 K/V；更糟的是当刚跨入新页（`cache_seq_len % ps == 0`）时，`s.page_table[-1]` 已是空白新页，`(cache_seq_len - 1) % ps = ps - 1` 会把新 Token 写进空白页最后一格！正确：`s.page_table[s.cache_seq_len // ps] * ps + s.cache_seq_len % ps`。
3. **Bug 3（RoPE `position_ids` 偏移少 1）**：历史 Token 已编码位置 `0 .. cache_seq_len - 1`，当前新 Token 的绝对位置必须是 **`s.cache_seq_len`**；少 1 会导致相邻两个 Token 共享相同旋转相位，破坏序列位置关系。
4. **Bug 4（FlashInfer `kv_last_page_len` 在满页时归零）**：当 `new_len` 恰好是页大小 `ps` 的整数倍（如 $n = 32, \text{ps} = 32$）时，`n % ps == 0`，FlashInfer 会误判最后一页有效长度为 0，整整丢弃最近的 `ps` 个历史 Token。正确写法为 **`((n - 1) % ps) + 1`**（对应 `engine.py` 第 619、756 行）。

{% enddetails %}

{% details 练习 3：`CudaGraphRunner` 捕获与回放 5 处缺陷审计 %}

**题目**：审阅以下简化版 `CudaGraphRunner`，指出其中导致**捕获崩溃、输出全错、数据竞争或性能静默回退**的 **5 处工程缺陷**：

```python
class BrokenCudaGraphRunner:
    def __init__(self, engine, batch_sizes=[1, 2, 4, 8, 16, 32], max_pages=32):
        self.engine, self.batch_sizes, self.max_pages = engine, batch_sizes, max_pages
        self.graphs = {}

    def capture(self, bs: int):
        ids = torch.zeros(1, bs, dtype=torch.long, device="cuda")
        pos = torch.zeros(1, bs, dtype=torch.long, device="cuda")
        slot = torch.zeros(bs, dtype=torch.long, device="cuda")  # 缺陷 C
        # ... 省略 cu, pt 初始化 ...
        graph = torch.cuda.CUDAGraph()                           # 缺陷 B
        with torch.cuda.graph(graph):
            logits, _ = self.engine.model(ids, pos, kv_pool_caches=..., slot_mapping=slot, ...)
            next_tok = sample_token(logits[0, 0:1], ...)         # 缺陷 D
        self.graphs[bs] = (graph, ids, pos, slot, logits, next_tok)

    def run(self, requests, states):
        B = len(requests)
        bs = next(b for b in self.batch_sizes if b >= B)
        graph, ids, pos, slot, logits, _ = self.graphs[bs]
        ids = _to_long([r.output_ids[-1] for r in requests], "cuda").unsqueeze(0)  # 缺陷 A
        # ...
        graph.replay()
        return logits[0, :B]
```

**解答与审计**：
1. **缺陷 A（局部重绑定破坏地址不变性）**：`ids = _to_long(...)` 新建了另一块 GPU 张量并重绑定了 Python 局部变量 `ids`，而录制在 `graph` 内的 `embed_tokens` 内核读取的仍是捕获期那块全零旧显存地址，导致 `replay()` 永远在重复推理全零 `token_id`。修复：必须原地写入 `g["input_ids"][0, :B].copy_(...)`。
2. **缺陷 B（缺少 Warmup 前向与共享 `graph_pool_handle`）**：未先运行 3 次预热前向 + `torch.cuda.synchronize()` 即直接捕获；一旦叠加 `torch.compile`，捕获流内现场触发 Triton 编译与缓存分配会直接报错。同时未给所有桶传入共享 `pool=torch.cuda.graph_pool_handle()`，导致 6 个桶各自冗余持有中间激活显存。
3. **缺陷 C（`slot = 0` 写竞争与 `n_pad < page_size` 边界）**：所有填充槽位同时写入 `slot = 0` 会引发多线程束写竞争（Write Race）；修复应为 `self.scratch * page_size + torch.arange(n_pad)`，并确保最大桶间差 $n_{\text{pad}} < \text{page\_size}$（否则溢出至第 1 号真实页）。
4. **缺陷 D（将 `sample_token()` 放进捕获区）**：`sampler.py` 内部调用 `.item()` 同步 GPU→CPU，违反 CUDA Graph 零同步铁律，直接抛出 `cudaErrorStreamCaptureUnsupported`，且采样参数因请求而异，必须放在 `replay()` 之后、图外执行。
5. **缺陷 E（`max_pages = 32` 在 `--page-size 32` + `1024/512` 基准下静默回退）**：`32 × 32 = 1024` tokens，只要单请求在 1024 输入后生成第 1 个 Token（1025 tokens = 33 页），`can_handle(B, max_pages)` 就会返回 `False`，整个 Decode 静默回退到 Eager，导致 `cuda-graph` 实测加速比接近 0%。评测时必须调大 `--cuda-graph-max-pages 64`（或以上）。

{% enddetails %}

{% details 练习 4：Gradescope 实验报告性能归因速查框架 %}

撰写报告的 **Source of Performance Benefit** 时，建议将每一级配置跃升的实测指标与底层物理机制一一对应：

| 跃升阶段 | 重点观察指标变化 | 对应的硬件与系统第一性原理归因 |
| :--- | :--- | :--- |
| **`batched` → `paged`**（目标 $\ge 2\times$ 吞吐） | 高并发（`conc=8/16/32`）下 TTFT 大幅下降、TPOT 下降、并发不再 OOM | ① 消除每步 `F.pad` + `torch.cat` 带来的 $O(B \cdot L_{\max})$ 显存反复分配与拷贝；② 无填充打包 Prefill 省去 $25\%$–$50\%$ 无效 GEMM，直接拉低 TTFT；③ `logits_indices` 压缩 Prefill 激活峰值，静态池锁死容量上限防止 OOM |
| **`paged` → `paged + torch.compile`**（目标 $\ge 10\%$ 吞吐 & 延迟） | 全并发区间 TPOT 同步下降，中小并发改善最明显 | 逐层 4 处 `RMSNorm` 与 `SwiGLU` 融合为单个 Triton 内核，全模型削减约 900+ 次微小 Kernel 发射并消除中间激活 HBM 往返读写 |
| **`+ compile` → `+ cuda-graph`**（目标 $\ge 20\%$ 吞吐 & 延迟） | 低/中并发（`conc=1..16`）TPOT 陡降，生成吞吐显著跃升 | 将 36 层残余数百次 Python 调度与 `cudaLaunchKernel` 压缩为单次 `cudaGraphLaunch`，彻底消除 CPU 发射间隙与驱动调度抖动；注意确认 `--cuda-graph-max-pages` 未触发静默回退 |
| **`page_size = 16` vs. `128`** | 原始 TPOT 差异极小，极端高并发下小页可维持更高有效并发 | 碎片按 $\frac{P-1}{2}$ 线性缩放（$16 \to 7.5$ tok vs. $128 \to 63.5$ tok）；Decode 内核本身受限于全层权重 + KV 带宽，对页表长度轻微变化不敏感 |

{% enddetails %}
