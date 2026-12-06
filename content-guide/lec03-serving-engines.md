在 Lecture 2 中，我们通过张量并行（TP）、数据并行（DP）和序列并行（SP）解决了“如何把千亿参数模型塞进多卡并压榨集群算力”的问题。但一旦回到**单机或单个 TP 副本内部**，决定推理系统能否维持高并发批处理（从而逃离 Decode 显存带宽墙）的真正主战场，立刻聚焦于 **KV Cache 显存管理**与**请求间/程序内的计算复用**。本精学指南从操作系统与 GPU 微架构第一性原理出发，逐层拆解 **PagedAttention / vLLM** 与 **SGLang** 的内部机制，并直接映射到 **CS349D-MiniEngine Milestone 2 & 3** 的真实源码实现。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">OS 分页映射与硬件约束</div>
    <p>对比 x86 硬件 MMU（4KB/2MB）与 PagedAttention 软件块表（B=16），解释为何 GPU 硬件分页无法直接取代软件页表。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">碎片界与抢占拐点数学</div>
    <p>推导 $B/2$ 尾块期望浪费率 vs 页表元数据与 Warp 合并访存权衡，以及 Swapping 与 Recomputation 的 PCIe/算力拐点。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">RadixTree 状态机与 Jump-Forward</div>
    <p>手推基数树边分裂、锁页引用计数、LRU 叶子驱逐全过程，以及 Compressed FSM 跳过确定性 JSON 骨架的步数压缩。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">MiniEngine M2 / M3 源码直连</div>
    <p>精析 <code>kv_memory_pool.py</code> 的 <code>SCRATCH_PAGE=0</code> 与 CUDA Graph 指针稳定性，及 <code>radix_cache.py</code> 四大不变量与常见 Bug。</p>
  </div>
</div>

---

## 一、OS 虚拟内存 vs. PagedAttention：硬件与系统层面的深层剖析

### 1.1 为什么“连续预分配”是高并发推理的头号杀手？

在自回归推理中，模型权重是只读常量，而每个活跃请求每生成一个 Token，都会在全部 $L$ 层追加一份新 KV 向量。假设在 80 GB H100 上部署 FP16 的 LLaMA-3 8B（或 13B）模型：权重占据 16–26 GB，留给动态 KV Cache 的 HBM 约为 45–50 GB。

如果沿用早期系统（FasterTransformer / Orca）的**连续张量预分配**方案，为每个请求按 `max_seq_len = 2048` 预先分配整段连续缓冲区，就会在物理显存上同时制造三类浪费：
1. **保留槽位（Reserved Slots）**：请求正在生成第 50 个 Token，却把第 51–2048 号槽位全程锁死；
2. **内部碎片（Internal Fragmentation）**：请求在第 400 个 Token 遇到 `<EOS>` 结束，第 401–2048 号槽位从未写入过任何数据便直接释放；
3. **外部碎片（External Fragmentation）**：即使采用按输入长或分桶的变长连续分配，不同请求释放后留下的 300-token、700-token 离散空洞无法合并服务一个新来的 1024-token 请求。

vLLM 对真实 ShareGPT / Alpaca 轨迹的剖析证实：传统连续方案仅有 **$20.4\%$–$38.2\%$** 的 KV 显存存有真实 Token 状态，高达 **$61.8\%$–$79.6\%$** 的宝贵 HBM 在空转中浪费——直接把本可达到 30–40 的并发 Batch Size 压低至个位数，使 Decode 阶段陷入极度严重的显存带宽受限（Memory-Bandwidth Bound）状态。

### 1.2 硬件图解：OS 硬件页表 vs. PagedAttention 软件块表

PagedAttention 的本质，是在 **GPU HBM 软件池**之上复刻了一套操作系统的分页虚拟内存子系统。下方的结构对比揭示了两者在地址翻译路径与粒度上的精确对应关系：

```text
【传统 OS 虚拟内存 (CPU / 硬件 MMU)】
  虚拟地址 (VA) = [ 虚拟页号 VPN (36-bit) | 页内偏移 Offset (12-bit, 4KB页) ]
                         │
                         ▼  (CR3 -> 多级页表 / TLB 硬件查表)
  物理地址 (PA) = [ 物理页框号 PFN         | 页内偏移 Offset (完全不变)     ]
                         │
                         ▼
  DRAM 物理页框池:  [ Frame #7 ] [ Frame #1 ] [ Frame #3 ]  (物理离散、进程内连续)

──────────────────────────────────────────────────────────────────────────────

【PagedAttention (GPU / 软件 Block Table + 自定义 CUDA 内核)】
  逻辑 Token 位置 idx  ──▶  logical_block_id = idx // B ,  offset = idx % B
                                    │
                                    ▼  (Per-Request Block Table: [7, 1, 3])
  物理 KV 块号 (PFN)   =  block_table[logical_block_id]
                                    │
                                    ▼  (slot_mapping = PFN * B + offset)
  GPU HBM 物理池:  Page 0 (Scratch) | Page 1 (Tok 4..7) | Page 3 (Tok 8..) | Page 7 (Tok 0..3)
```

<div class="callout" markdown="1">
<strong>工程直觉 · 为什么不能直接用 GPU 硬件 MMU（<code>cuMemMap</code>）替代软件 Block Table？</strong><br/>
现代 NVIDIA GPU 确实提供了虚拟内存管理驱动 API（<code>cuMemAddressReserve</code> / <code>cuMemCreate</code> / <code>cuMemMap</code>），允许将分散的物理显存页映射到连续虚拟地址空间（Lecture 18 的 <em>Prism / kvcached</em> 即借助了这一机制）。但对于单请求的细粒度 KV 分页而言，直接依赖 GPU 硬件 MMU 面临两大硬伤：<br/>
1. <strong>物理页粒度过于粗糙</strong>：CUDA 驱动级物理内存分配的最小粒度为 <strong>2 MB</strong>。对于 GQA 模型（如 Qwen3-8B 单 Token 全层 KV 为 144 KB），一个 2 MB 硬件页在 <code>page_size=16</code> 仅能装满 2.25 MB（约 15 个 Token）尚可勉强对齐单层拆分；若按<strong>单层分配</strong>，1 层 16 个 Token 的 KV 仅 4 KB，用 2 MB 硬件页映射会产生超过 99% 的灾难性内部碎片！<br/>
2. <strong>跨请求 Copy-on-Write 与调度频次</strong>：动态更新硬件 MMU 页表必须经过内核态驱动 IOCTL 系统调用与 GPU TLB 刷新（耗时数十至数百微秒），无法在微秒级连续批处理循环中为成百上千条分支高频执行 CoW 或重映射；而<strong>软件整型 Block Table</strong> 只是一小块驻留在 GPU 显存中的 <code>int32[batch, max_blocks]</code> 张量，读写均在用户态零系统调用完成。
</div>

---

## 二、PagedAttention 定量推导：碎片界、块大小权衡与抢占拐点

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 1 · 分页尾块期望浪费率 vs. 块表元数据开销</div>

设模型每层单 Token 的 KV 字节数为 $c_{\text{layer}} = 2 H_{\text{kv}} d_h b_{\text{kv}}$，总层数为 $L$，单 Token 全层 KV 体积 $c_{\text{kv}} = L \cdot c_{\text{layer}}$。分页块大小为 $B$ 个 Token，请求实际总长度为随机变量 $S$（均值 $\mathbb{E}[S] = \bar{S}$），允许最大长度为 $S_{\max}$。

**1. 连续预分配的期望浪费率**（不计外部碎片 $\epsilon_{\text{ext}}$ 时）：

$$W_{\text{contig}} = 1 - \frac{\bar{S}}{S_{\max}} + \epsilon_{\text{ext}}$$

当 $S_{\max} = 2048$、$\bar{S} = 512$ 时，仅静态尾部留空就浪费 $75\%$。

**2. PagedAttention 的三类浪费拆解**：
- **外部碎片 $= 0$**：所有物理页框尺寸完全相同，空闲队列中的任意一页均可直接分配给任意请求；
- **保留槽位 $= 0$**：只有当当前尾块写满第 $B$ 个槽位、且模型预测出第 $B+1$ 个 Token 时，才从空闲列表申请下一页；
- **尾块内部碎片**：设序列长度 $S \ge 1$，占用物理块数 $M = \lceil S / B \rceil$，最后一个物理块内未填充的闲置槽位数为：

$$U(S) = M B - S = (B - 1) - \big((S - 1) \bmod B\big) \in \{0, 1, \dots, B - 1\}$$

当 $S$ 跨过多个块大小周期且余数近似均匀分布时，期望尾块浪费槽位数为 $\mathbb{E}[U] = \frac{B - 1}{2} \approx \frac{B}{2}$。因此**KV 数据区浪费率**为：

$$W_{\text{data}}(B) = \frac{\mathbb{E}[U]}{\bar{S} + \mathbb{E}[U]} = \frac{B - 1}{2\bar{S} + B - 1} \approx \frac{B}{2\bar{S}}$$

以 $B = 16, \bar{S} = 400$ 为例，$W_{\text{data}} = \frac{15}{815} \approx \mathbf{1.84\%}$；即使 $\bar{S} = 256$，$W_{\text{data}} \approx 2.85\%$，稳定压低在 $4\%$ 以内。

**3. 块表元数据与内存合并（Memory Coalescing）下界约束**：
- **块表元数据体积**：每条请求需在显存维护长度为 $M_{\max} = \lceil S_{\max} / B \rceil$ 的 `int32`（4 字节）页表，即使在 $B=16, S_{\max}=32768$ 下，每请求页表也仅为 $2048 \times 4\text{ B} = 8\text{ KB}$，相对于数 GB 的 KV 池完全可以忽略（$< 0.01\%$）。
- **为什么不能把 $B$ 设成 $1$ 来彻底消灭尾块浪费？** 问题不在页表大小，而在 **GPU 访存事务粒度与 Tensor Core Tile 尺寸**：
  1. GPU 全局显存（HBM）的 L2 缓存行与合并访存事务粒度为 **128 字节（128 B）**；若采用 `bfloat16`（2 B），$d_h = 128$ 时单个 Token 单个 KV 头的向量是 $256\text{ B}$，但若以块为单位加载进 Shared Memory 做 FlashAttention/PagedAttention 矩阵分块乘（如 MMA Tile 要求沿序列维一次加载 $16$ 或 $32$ 行），$B < 16$ 会导致每个物理块加载不满一个 Tensor Core Tile，迫使 Kernel 多次循环跳跃寻址（Pointer Chasing），算力与带宽利用率断崖下跌；
  2. 相反，若 $B \ge 128$，虽然单个块的连续性极佳，但对于 $\bar{S}=400$ 的短文本，$W_{\text{data}}$ 升至 $\approx 13.7\%$，且会粗化 RadixTree 前缀匹配对齐粒度。因此工业界几乎一致锁定 **$B \in \{16, 32, 64\}$**。
</div>

### 2.1 写时复制（Copy-on-Write）与引用计数完整状态追踪

当一个 Prompt 需要并行采样 $n=2$ 条回答（Branch A 与 Branch B），且块大小 $B = 4$、Prompt 长度为 $7$ 个 Token 时，PagedAttention 物理块的引用计数 `ref_count` 演进如下：

```text
[阶段 1：Prefill 完成 (Prompt = t0..t6, 共 7 Tokens)]
  Branch A BlockTable: [ P7 (full), P1 (t4,t5,t6, _) ]   ──┐
  Branch B BlockTable: [ P7 (full), P1 (t4,t5,t6, _) ]   ──┼──▶ P7.ref=2, P1.ref=2
                                                         (零拷贝共享全部 Prompt KV)

[阶段 2：Decode 第 1 步 — Branch A 生成 t7_A，试图写入 P1 的第 4 槽位]
  检测到 P1.ref == 2 (> 1, 不可直接覆写！) -> 触发块级 Copy-on-Write:
    1. 分配新物理块 P3，在 GPU 内核内 Fused Copy: P1[0..2] -> P3[0..2]
    2. P1.ref 减 1 -> P1.ref = 1 ;  P3.ref = 1
    3. Branch A 更新 BlockTable[1] = P3，并将 t7_A 写入 P3[3]
  此时物理状态:
    Branch A: [ P7, P3(t4,t5,t6,t7_A) ]   (P7.ref=2)
    Branch B: [ P7, P1(t4,t5,t6, _  ) ]   (P1.ref=1)

[阶段 3：Decode 第 1 步 — Branch B 生成 t7_B，试图写入 P1 的第 4 槽位]
  检测到 P1.ref == 1 (独占！无需 CoW 拷贝) -> 原地写入 P1[3] = t7_B！
  此时物理状态:
    Branch A: [ P7, P3(t4..t6, t7_A) ]   (P7 仍以 ref=2 只读共享!)
    Branch B: [ P7, P1(t4..t6, t7_B) ]
```

### 2.2 显存耗尽抢占：Swapping vs. Recomputation 延迟拐点推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 2 · Swapping（换出/换回）vs. Recomputation（重算）时间解析模型</div>

假设某受害请求在被抢占时已累积长度 $S$ 个 Token（对应 $M = \lceil S / B \rceil$ 个物理块），全层 KV 总字节数为 $V_{\text{kv}}(S) = S \cdot c_{\text{kv}}$。设 GPU 单卡到 Host DRAM 的有效 PCIe 吞吐带宽为 $B_{\text{PCIe}}$，单次小块 DMA 传输启动开销（如果非聚合拷贝）为 $\tau_{\text{dma}}$；而将该长度为 $S$ 的序列重新执行一次 Prefill 时，GPU 有效算力为 $F_{\text{eff}}$，每 Token 前向浮点计算量为 $2P$（加上约 $4 L d S$ 的注意力项）。

1. **Swapping 总恢复开销**（需经过“换出 D2H + 换回 H2D”两次 PCIe 传输）：

$$T_{\text{swap}}(S, B) \approx 2 \left( \frac{S \cdot c_{\text{kv}}}{B_{\text{PCIe}}(B)} + \text{overhead}(M) \right)$$

其中关键隐含项是 **$B_{\text{PCIe}}(B)$ 强烈依赖单次 DMA 拷贝的连续块大小**：当 $B$ 较小时（如 $B=4$ 或 $8$，每层单块仅几 KB 至几十 KB），即便聚合批拷贝，PCIe 驱动协议开销与 TLB 散射仍使有效带宽大幅低于峰值；仅当 $B \ge 64$ 或采用 Strata（Lecture 9）的 GPU 辅助聚合拷贝缓冲区时才能打满 $B_{\text{PCIe}}^{\max}$（如 PCIe Gen4 ×16 约 $25\text{ GB/s}$，Gen5 约 $50\text{ GB/s}$）。

2. **Recomputation 总恢复开销**（释放在飞页，重新入队执行一次批量 Prefill）：

$$T_{\text{recomp}}(S) \approx \frac{2 P \cdot S + 2 L d S^2}{F_{\text{eff}}} + \frac{P \cdot b_w}{B_{\text{HBM}}}$$

其中权重读取分摊项 $\frac{P b_w}{B_{\text{HBM}}}$ 在高并发批量重算下被多条请求分摊（若已有其他请求在同一 Prefill/Chunked Batch 中，甚至接近免费搭车）。

3. **比较两者临界点**：以 7B/8B 模型（$P = 8\times 10^9, c_{\text{kv}} = 144\text{ KB/tok}$）在单卡 L4/A100（$F_{\text{eff}} \approx 150\text{ TFLOPS}$ on A100，$B_{\text{PCIe}} \approx 20\text{ GB/s}$）上恢复一条 $S = 2048$ 的序列为例：
   - **Swap 双向传输字节**：$2 \times 2048 \times 144\text{ KB} \approx 590\text{ MB}$，理想纯传输耗时约 $29.5\text{ ms}$（若小块未充分聚合，实际常达 $60\text{–}150\text{ ms}$）；
   - **Recompute 计算量**：$2 \times 8\times 10^9 \times 2048 \approx 3.28\times 10^{13}\text{ FLOPs}$，在 $150\text{ TFLOPS}$ 下耗时约 **$218\text{ ms}$**（但在 L4 约 $60\text{ TFLOPS}$ 有效算力下则超过 $500\text{ ms}$）。
   - **结论**：当序列较短（$S < 1024$）或块大小 $B$ 很小导致 PCIe 退化时，**Recomputation 更快且无需占用主机内存**；当序列很长（$S \ge 4096$）且主机 DRAM 充裕、块合并传输充分时，**Swapping 优势显现**。
</div>

---

## 三、SGLang 核心机制推演：RadixTree 演进与 Jump-Forward 解码

### 3.1 RadixAttention 树结构状态变迁手推（匹配、分裂、锁页与 LRU 驱逐）

为了彻底吃透 SGLang 的前端复用与后端内存回收机制，我们按时间步跟踪一棵容量有限（假设总物理池共 **10 页**，每页存 `page_size = 4` 个 Token）的 RadixTree 状态演化：

```text
假设符号约定: [Token片段] -> (物理页列表 | ref_count, last_access=t)

[Step 1] 请求 R1 到达: Prompt+Gen = [Sys(8 toks), Q1(4 toks), A1(4 toks)] (共16 tokens = 4页)
  树为空 -> 分配 4 页 (P1,P2,P3,P4), 计算全部 Prefill+Decode.
  R1 完成后不释放页，插入树中 (ref_count=0):
    (Root)
       └── [Sys(8), Q1(4), A1(4)] -> (P1, P2, P3, P4 | ref=0, t=1)
  当前池状态: 已缓存 4 页 | 空闲页 6 页

[Step 2] 请求 R2 到达: Prompt = [Sys(8), Q2(4)] (准备开始 Decode)
  1. match_prefix 沿 Root 匹配到公共前缀 [Sys(8)] (命中 2 页: P1, P2)!
  2. 发生边分裂 (Edge Split): 原节点在偏移 8 处拆分为父节点与子节点:
     (Root)
        └── [Sys(8)] -> (P1, P2 | ref=1, t=2)   <-- R2 调用 inc_lock_ref 锁定父节点!
               └── [Q1(4), A1(4)] -> (P3, P4 | ref=0, t=1)
  3. R2 仅需为后缀 Q2(4) 分配 1 页 (P5) 执行后缀 Prefill, Decode 再生 1 页 (P6).
  当前池状态: 缓存树占 4 页 (P1..P4) + R2 在飞独占 2 页 (P5, P6) | 空闲页 4 页

[Step 3] R2 仍在 Decode 锁定 [Sys(8)] (ref=1) 时，新请求 R3 到达需要 5 页空闲物理块！
  1. 池空闲仅剩 4 页 < 5 页 -> 触发 pool.allocate(5) 回调 cache.evict(1)！
  2. 检查当前所有 ref == 0 的叶子节点:
     - 节点 [Sys(8)] ref=1 (被 R2 锁定，不可淘汰！)
     - 叶子 [Q1(4), A1(4)] ref=0, t=1 (未锁定！可淘汰!)
  3. LRU 淘汰叶子 [Q1(4), A1(4)]，释放 P3, P4 回池空闲列表 (释放 2 页 >= 1 页).
  4. 驱逐后树结构:
     (Root)
        └── [Sys(8)] -> (P1, P2 | ref=1, t=2)
  当前空闲页: 4 + 2 = 6 页 -> 成功满足 R3 的 5 页分配！
```

### 3.2 缓存感知调度（Cache-Aware Scheduling）：为何 FCFS 会摧毁前缀命中率？

假设 GPU 缓存池只能容纳 1 个系统前缀（比如 $A$ 或 $B$）。等待队列中按到达顺序排着 `[Req_A1, Req_B1, Req_A2, Req_B2]`：
- **FCFS 调度轨迹**：执行 `A1`（缓存 $A$）→ 执行 `B1`（显存不够，驱逐 $A$，缓存 $B$）→ 执行 `A2`（驱逐 $B$，重算 $A$）→ 执行 `B2`（驱逐 $A$，重算 $B$）。**命中率 $= 0\%$**，这就是典型的**缓存颠簸（Cache Thrashing）**。
- **Cache-Aware 调度轨迹**：当 `A1` 正在/刚运行在树上时，调度器计算等待队列中所有请求对当前 RadixTree 的 `matched_tokens`：`A2` 匹配长度 $= |A| > 0$，而 `B1, B2` 匹配长度 $= 0$。调度器优先提拔 `A2` 紧随 `A1` 执行（命中率 $100\%$），待 $A$ 簇请求全部消化后再切换至 $B$ 簇连续消化 `B1, B2`！在生产调度器中，通常会为等待时间过长的冷前缀请求叠加一个**饥饿老化阈值（Aging / Starvation Cap）**，防止某大簇持续涌入导致冷门请求无限期阻塞。

### 3.3 压缩有限状态机（Compressed FSM）Jump-Forward 图解与步数压缩

考虑要求模型严格输出如下 JSON Schema 的任务：`{"name": "<string>", "role": "<enum: admin|user>", "id": <int>}`。

```text
【普通逐 Token 掩码解码 (Outlines 等)】 — 需要逐字符/Token 串行跑 Forward:
  Step 1: mask->'{'  Step 2: mask->'"'  Step 3: mask->'name'  Step 4: mask->'": "'
  Step 5..8: 自由生成 Alice (4步)
  Step 9: mask->'", "' Step 10: mask->'role' Step 11: mask->'": "'
  Step 12: 选择 admin/user (1步)
  Step 13: mask->'", "' Step 14: mask->'id' Step 15: mask->'": '
  Step 16..17: 自由生成 42 (2步)   Step 18: mask->'}'
  ──▶ 总计 ~18 次串行前向传播 (其中 >60% 都是毫无悬念的固定语法骨架！)

【SGLang Compressed FSM (Jump-Forward)】 — 合并奇异转移链（出度=1）:
  [Jump 1] 一次性 Prefill 注入 `{"name": "`
     │
     ▼
  [Free Decode] 自由采样 `Alice` (停在 `"` 处)
     │
     ▼
  [Jump 2] 一次性 Prefill 注入 `", "role": "`
     │
     ▼
  [Choice Decode] 在 {admin, user} 间采样 `admin`
     │
     ▼
  [Jump 3] 一次性 Prefill 注入 `", "id": `
     │
     ▼
  [Free Decode] 自由采样 `42` (遇到 `}` 结束)
  ──▶ 大量确定性语法步合并为 3 次批量前缀追加，Decode 前向步数骤降 40%~50%！
```

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 3 · Compressed FSM 前向步数缩减比例与 BPE 边界对齐处理</div>

设结构化输出总长度为 $L_{\text{out}}$ 个 Token，其中占比 $\rho \in (0, 1)$ 的 Token 落在出度严格为 $1$ 的确定性语法骨架中，平均每条压缩后的奇异跳转边包含 $m$ 个 Token。每次 Jump-Forward 将 $m$ 个串行 Decode 步压缩为 **1 次轻量单步追加前向**，则总前向步数由 $L_{\text{out}}$ 缩减为：

$$N_{\text{steps}}^{\text{FSM}} = (1 - \rho) L_{\text{out}} + \frac{\rho}{m} L_{\text{out}} = \left(1 - \rho \left(1 - \frac{1}{m}\right)\right) L_{\text{out}}$$

当 Schema 字段密集时（例如 $\rho = 0.55, m = 5$），$N_{\text{steps}}^{\text{FSM}} = 0.56\, L_{\text{out}}$，直接消除 **$44\%$ 的内存带宽受限前向步**。

**不可忽视的工程细节——BPE 分词边界重对齐（Re-tokenization）**：
假设模型自由生成部分输出了字符串 `Alice`，接下来固定骨架是 `", "role": "`。如果模型在自由生成阶段恰好将结尾引号吞进了一个合并 Token（如 `Alice"` 作为单一 Token），或者跳转字符中的双引号与后续空格在标准分词器下本应粘连为 `",`：
- 若直接硬拼接独立分词的 Token ID 序列，会导致输入给 Transformer 的 Token ID 串并非原始文本的标准 BPE 分词结果，破坏模型对概率分布的校准；
- SGLang 在执行 Jump-Forward 前，会检查“前序尾 Token 与待注入跳转字符串”的拼接边界是否产生跨边界合并：若检测到可能越界合并（Tokenization Boundary Misalignment），则**回退最后一个受影响的尾部字符/Token，与跳转字符串合并后重新执行一次标准 Tokenizer 编码**，再连同新的后缀一起推进计算 KV。
</div>

---

## 四、CS349D-MiniEngine Milestone 2 & 3 源码工程直连

Lecture 3 的两篇论文直接对应课程官方实验仓库 `CS349D-miniengine` 的 **Milestone 2** 与 **Milestone 3**。对照 `upstream/miniengine/miniengine/` 下的真实代码结构，以下是你必须吃透的架构映射与核心设计不变量：

### 4.1 Milestone 2：`miniengine/kv_memory_pool.py` 的三大工程约束

在 Milestone 2 中，你将 Milestone 1 中每步调用 `torch.cat` 动态增长的 KV Cache 替换为预分配固定显存池 `KVMemoryPool`（默认 `--page-size 32`，`--mem-fraction-static 0.85`）：

1. **页主序张量形状（Page-Major Layout）与 CUDA Graph 指针不变性**：
   源码第 81–87 行为每一层预分配了形状完全恒定的张量：
   ```python
   shape = (num_pages, page_size, num_kv_heads, head_dim)
   self.k_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
   self.v_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
   ```
   这一排布绝非随意选择：（1）它与 `flash_attn_varlen_func` 及 `flash_attn_with_kvcache` 的 `block_table` 原生接口完全契合，算子边界**零 `reshape` / 零 `transpose`**；（2）池对象在生命周期内永不扩容或重分配，满足 **CUDA Graph 捕获对底层显存虚拟地址指针必须永恒不变的刚性前提**。
2. **扁平化槽位直写（`slot_mapping`）**：
   将前两维展平 `view(-1, num_kv_heads, head_dim)` 后，逻辑位置通过 `slot_idx = page_idx * page_size + offset` 直接映射至全局行索引，通过 `index_copy_` 一步完成新计算 K/V 的原地写入。
3. **`SCRATCH_PAGE = 0` 保留页机制**：
   `KVMemoryPool.__init__` 明确只将 `range(1, num_pages)` 放入空闲列表 `self._free`，第 0 页 `SCRATCH_PAGE = 0` 永久保留给 CUDA Graph 的桶填充（Padding）槽位做垃圾写入汇聚点（Sink）。

<div class="callout" markdown="1">
<strong>工程避坑 · 为什么 <code>SCRATCH_PAGE = 0</code> 对 CUDA Graph 至关重要？</strong><br/>
CUDA Graph 只能按离散桶大小（例如 <code>--cuda-graph-batch-sizes 1,2,4,8,16,32</code>）预先录制静态计算图。当线上实际活跃 Decode 请求数为 <code>11</code> 时，引擎必须把张量补齐到 <code>B=16</code> 并回放 <code>B=16</code> 的录制图——此时多出来的 5 个 Padding 槽位依然会完整执行 Attention 前面的投影与 <code>index_copy_</code> 写 KV 池操作！<br/>
如果把 Padding 槽位的 <code>slot_mapping</code> 设为 <code>0</code> 而第 0 页恰好借给了某条真实请求，<strong>Padding 产生的垃圾 K/V 就会悄无声息地覆盖该真实请求第 0 页的历史 KV 状态</strong>，导致长文本生成突然胡言乱语却不报任何 CUDA 错误！将第 0 页永久隔离为 <code>SCRATCH_PAGE = 0</code>（且为不同的 Padding 槽位分配第 0 页内不同的 offset）是生产级引擎保障 CUDA Graph 正确性的经典防御模式。
</div>

### 4.2 Milestone 3：`miniengine/radix_cache.py` 四大不变量与常见 Bug 排查

在 Milestone 3 中，你需要在 `KVMemoryPool` 之上实现 SGLang 风格的 `RadixCache` 以及防激活显存 OOM 的 `--prefill-chunk-size`（Chunked Prefill）。源码骨架中隐藏着四个必须严格维护的数据结构不变量：

1. **严格页对齐匹配（Page-Aligned Matching）**：
   `RadixNode` 强制要求每条边上的 `len(key)` 必须是 `page_size` 的整数倍，且 `len(pages) == len(key) // page_size`。`match_prefix` 绝对不能返回半页命中（例如 `page_size=32` 匹配了 45 个 Token 时，只能截断返回 32 个 Token 和 1 页），否则当前请求向该半满尾页追加第 46 个 Token 时会与原缓存或并发请求产生写冲突且破坏 FlashAttention 分页元数据。
2. **锁页引用计数（`inc_lock_ref` / `dec_lock_ref`）**：
   `RadixNode.ref_count` 统计“当前子树中被在飞请求锁定的路径数”。请求通过 `match_prefix` 拿到 `last_node` 后进入运行态，必须立即调用 `inc_lock_ref(last_node)` 沿 `parent` 指针一路向上到 `root` 全部 `+1`；当请求完成（或中途取消/被 Retraction 抢占）并将全部页面插入/归还后，调用 `dec_lock_ref(last_node)` 一路向上 `-1` 并同步刷新沿途节点的 `last_access = time.monotonic()`。
3. **分配期按需驱逐（Eviction-on-Allocate）与页账本守恒**：
   被插入 `RadixCache` 的物理页**绝对不能同时存在于 `KVMemoryPool._free` 中**，全局每时每刻必须满足守恒式：

   $$\text{num\_pages} - 1 = |\text{\_free}| + |\text{in\_flight\_private\_pages}| + \text{num\_cached\_pages}$$

   只有当 `KVMemoryPool.allocate(n)` 发现 `len(self._free) < n` 时，才触发回调 `cache.evict(n - len(self._free))`，从 `ref_count == 0` 的叶子节点按 `last_access` 从旧到新回收物理页并放回 `_free`。
4. **Chunked Prefill 与 Decode OOM 抢占（Retraction）的交互**：
   即使有了 Chunked Prefill 控制住单步激活峰控内存，高并发 Decode 持续生长依然可能让**所有在飞请求把树上全部节点锁死（`num_evictable_pages() == 0`）**且空闲页归零。此时实现 Bonus **Retraction** 时必须选取受害者（例如最新加入或剩余计算最少的请求），将其**尚未归树的新生成私有 KV 页**释放回 `_free`，对已锁定共享路径调用 `dec_lock_ref`（切不可直接释放共享页！），把已生成 Token 拼接回 `prompt_tokens` 并重置 `num_prefilled_tokens = 0` 重新入队。

{% details Milestone 2 & 3 源码实战深度拆解：参考实现要点与五大高频 Bug 陷阱 %}

在独立实现 `kv_memory_pool.py`（M2）与 `radix_cache.py`（M3）时，工程上最容易踩中以下五个隐蔽 Bug：

1. **Bug 1：节点边分裂（Node Split）时忘记同步切分 `pages` 与继承 `ref_count` / `children`**
   - 当插入或匹配必须在某节点 `child` 的第 $k$ 个页边界（即 `split_idx = k * page_size`）拆分为父节点 `new_mid` 与子节点 `child` 时：
     - `new_mid.key = child.key[:split_idx]`，`new_mid.pages = child.pages[:k]`；
     - `child.key = child.key[split_idx:]`，`child.pages = child.pages[k:]`；
     - **致命细节**：`new_mid.ref_count` 必须直接继承原 `child.ref_count`（因为原本锁定 `child` 或其后代的所有在飞请求，现在也必然经过 `new_mid`！），且 `new_mid.last_access = child.last_access`，再把 `new_mid` 插入原 `parent.children` 替代 `child`，并将 `child.parent = new_mid`。
2. **Bug 2：并发插入同一前缀导致重复页泄露（`redundant_pages` 未归还池）**
   - 当两个请求 $R_1, R_2$ 在几乎同一时刻都未命中某长前缀而各自计算完相同 KV 页并先后调用 `insert_and_return(tokens, pages)` 时，后到达的 $R_2$ 会发现对应前缀节点已经在树上。此时**绝不能用 $R_2$ 的新页覆盖树上已有页（否则会破坏正在被锁定引用的旧页映射）**，而必须保留树上已有页、把 $R_2$ 多余分配的物理页收集进 `redundant_pages` 返回给调用方立即调用 `pool.free(redundant_pages)`，否则造成永久显存泄漏！
3. **Bug 3：非整页尾部 Token 的处理策略错误**
   - 假设某请求完成时总长度为 $100$ 个 Token（`page_size = 32`），共占用 4 个物理页（前 3 页共 96 Token 满页，第 4 页仅填充 4 个 Token）。
   - 如果直接把全部 100 Token 和 4 页插进 `RadixCache` 却违反了页对齐约束，后续另一个前 96 Token 相同但第 97 个 Token 不同的请求在复用或分裂第 4 页时会发生语义错乱。正确做法是：**只将前 `aligned_len = (len(tokens) // page_size) * page_size` 个整页（96 Token / 3 页）插入 `RadixCache`**，把未写满的尾页（第 4 页）直接 `pool.free([tail_page])` 归还空闲池（或仅在完整对齐块粒度入树）。
4. **Bug 4：驱逐时错误删除仍处于锁定状态的父节点，或未触发级联叶子回收**
   - 由于 `ref_count` 维护的是“子树内被锁定的路径数”，只要某节点的 `ref_count == 0`，其整个子树必然没有任何在飞请求锁定。但驱逐必须**自底向上从叶子开始**：若直接用最小堆按 `last_access` 弹出节点，必须确保只把**当前无子节点的叶子**放入可淘汰堆；当一个叶子被淘汰并从 `parent.children` 移除后，若 `len(parent.children) == 0` 且 `parent is not root` 且 `parent.ref_count == 0`，必须立即将 `parent` 推入候选堆，否则父节点会永远变成孤儿僵尸占用显存。
5. **Bug 5：Retraction 或请求异常中止时漏掉 `dec_lock_ref`**
   - 任何从 `match_prefix` 拿到 `last_node` 并执行过 `inc_lock_ref` 的请求，无论它是正常完成、客户端断连取消、还是在 Decode 阶段被 Retraction 抢占，**所有退出路径都必须成对执行一次 `dec_lock_ref`**。一旦漏掉一次，`ref_count` 将永久 $\ge 1$，该前缀路径所占用的数十个物理页将在服务器生命周期内彻底不可淘汰，最终引发缓慢的可用显存枯竭。

{% enddetails %}

---

## 五、深度推导与自测思考题

{% details 思考题 1：PagedAttention 显存预算精算、页大小权衡与 `SCRATCH_PAGE = 0` 故障分析 %}
**题目**：在单张 24 GB NVIDIA L4 GPU（CS349D-MiniEngine 官方评测显卡）上运行 BF16 精度的 `Qwen/Qwen3-8B`（权重约占 $16.0\text{ GB}$，设置 `--mem-fraction-static 0.85`，已知模型结构 $L = 36, H_{\text{kv}} = 8, d_h = 128$）。

1. 计算单个 Token 的全层 KV Cache 字节数，以及 `KVMemoryPool` 在减去模型权重后可用的静态 KV 预算字节数（假设 `--mem-fraction-static 0.85` 包含权重与静态 KV 池）。
2. 分别计算 `--page-size 16` 与 `--page-size 64` 时的总页数 `num_pages` 与实际可用页数（扣除 `SCRATCH_PAGE = 0`）。
3. 若实际线上对话平均总长度为 $\bar{S} = 320$ 个 Token，分别计算上述两种页大小下的期望尾块浪费率、单请求平均实际占槽数与 L4 单卡理论最大并发请求数。如果去掉 `SCRATCH_PAGE = 0` 直接把第 0 页也放入 `_free`，在启用 `--cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16` 时会发生什么具体故障？

**参考解析**：

1. **单 Token KV 体积与池预算**：
   - 单 Token 全层 KV 字节数：

   $$c_{\text{kv}} = 2 \times L \times H_{\text{kv}} \times d_h \times 2\text{ B} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB}$$

   - L4 总显存 $24\text{ GB} = 24 \times 1024^3\text{ B} \approx 25.77\text{ GB}$（以 GiB 计为 $24\text{ GiB}$），静态分配总上限为 $24 \times 0.85 = 20.4\text{ GiB}$。减去权重 $16.0\text{ GiB}$ 后，留给 KV 池的预算为：

   $$\text{Budget}_{\text{KV}} = 4.4\text{ GiB} = 4.4 \times 1024 \times 1024\text{ KiB} \approx 4{,}613{,}734\text{ KiB}$$

   - 池总计可容纳 Token 槽位上限：$\lfloor 4{,}613{,}734 / 144 \rfloor = 32{,}039\text{ tokens}$。

2. **总页数与可用页数**：
   - `page_size = 16`：总页数 `num_pages` $= \lfloor 32{,}039 / 16 \rfloor = 2{,}002$ 页；扣除 `SCRATCH_PAGE = 0` 后**可用页数为 $2{,}001$ 页**（可存 $32{,}016$ Token）。
   - `page_size = 64`：总页数 `num_pages` $= \lfloor 32{,}039 / 64 \rfloor = 500$ 页；扣除 `SCRATCH_PAGE = 0` 后**可用页数为 $499$ 页**（可存 $31{,}936$ Token）。

3. **碎片率、最大并发与 `SCRATCH_PAGE = 0` 故障机理**：
   - **`page_size = 16`**：期望尾块浪费 $\mathbb{E}[U] = (16-1)/2 = 7.5$ Token，浪费率 $W_{16} = \frac{7.5}{320 + 7.5} = \mathbf{2.29\%}$；每请求平均占 $327.5$ 槽位，最大并发 $\approx \lfloor 32{,}016 / 327.5 \rfloor = \mathbf{97}$ **并发请求**。
   - **`page_size = 64`**：期望尾块浪费 $\mathbb{E}[U] = (64-1)/2 = 31.5$ Token，浪费率 $W_{64} = \frac{31.5}{320 + 31.5} = \mathbf{8.96\%}$；每请求平均占 $351.5$ 槽位，最大并发 $\approx \lfloor 31{,}936 / 351.5 \rfloor = \mathbf{90}$ **并发请求**（并发上限直降 $7.2\%$，且 RadixCache 的前缀匹配只能按 64 的倍数截断）。
   - **取消 `SCRATCH_PAGE = 0` 的故障**：在按桶回放（如实际活跃批大小 $b=9$，向上对齐回放 `B=16` 的 CUDA Graph）时，多出的 $7$ 个 Padding 槽位仍会执行写 KV 内核。若将它们的 `slot_mapping` 指向未保留的页 `0`，而此时页 `0` 已被分配给某个正常请求 $R_{\text{victim}}$，这 $7$ 个无效线程会直接用垃圾浮点向量覆写 $R_{\text{victim}}$ 第 0 页里的真实历史 K/V 状态，导致静默精度灾难。
{% enddetails %}

{% details 思考题 2：vLLM 抢占策略拐点——小块 Swapping 为何会败给 Recomputation？ %}
**题目**：某集群使用单卡 A100（80 GB，PCIe Gen4 ×16 双向实测极限带宽 $B_{\text{PCIe}}^{\max} = 24\text{ GB/s}$，FP16 有效算力 $F_{\text{eff}} = 160\text{ TFLOPS}$）部署 FP16 精度、无 GQA 的 **LLaMA-13B**（参数量 $P = 13\times 10^9$，$L = 40, d = 5120$）。假设某时刻显存池耗尽，调度器需要抢占一条当前总长 $S = 1024$ Token 的请求并稍后恢复它。

1. 计算该请求全部 KV Cache 的字节大小。
2. 假设在 `block_size = 4` 下，由于非连续小块在 CPU-GPU 间每次只传输 1 层的一个物理块导致驱动与散射开销极高，实测有效 PCIe 带宽退化至仅 $B_{\text{PCIe}}(4) = 2.5\text{ GB/s}$；而在聚合优化的 `block_size = 64` 下可达到 $20\text{ GB/s}$。分别计算两种块大小下执行一次完整的“换出 + 换回（Swapping）”耗时。
3. 估算对该 $S = 1024$ 序列执行一次 Recomputation（单请求独立重新 Prefill，忽略单请求极低批大小的权重读摊薄与不计他卡，计入单卡 $1.5\text{ TB/s}$ 有效 HBM 读取 26 GB 权重的固定延迟）所需的总延迟，并判断 `block_size = 4` 与 `block_size = 64` 下各自的胜出策略。

**参考解析**：

1. **LLaMA-13B 单请求 KV 体积**（$S = 1024$）：
   - 单 Token 全层 KV：$c_{\text{kv}} = 2 \times 40 \times 5120 \times 2\text{ B} = 819{,}200\text{ B} = 800\text{ KiB}$（约 $0.819\text{ MB}$）。
   - $S = 1024$ 总 KV 体积：$V_{\text{kv}} = 1024 \times 819{,}200\text{ B} = 838{,}860{,}800\text{ B} \approx \mathbf{0.839\text{ GB}}$。

2. **Swapping 双向传输延迟**：
   - Total D2H + H2D 传输量 $= 2 \times 0.839\text{ GB} = 1.678\text{ GB}$。
   - **`block_size = 4`（$B_{\text{PCIe}} = 2.5\text{ GB/s}$）**：$T_{\text{swap}}(4) = \frac{1.678}{2.5} \approx \mathbf{671\text{ ms}}$。
   - **`block_size = 64`（$B_{\text{PCIe}} = 20\text{ GB/s}$）**：$T_{\text{swap}}(64) = \frac{1.678}{20} \approx \mathbf{84\text{ ms}}$。

3. **Recomputation 恢复延迟与胜出策略对比**：
   - 计算量：$2 \times 13\times 10^9 \times 1024 \approx 2.66\times 10^{13}\text{ FLOPs}$，在 $160\text{ TFLOPS}$ 下计算时间约 $2.66\times 10^{13} / 1.6\times 10^{14} \approx 166\text{ ms}$（若权重读取 $26\text{ GB} / 1500\text{ GB/s} \approx 17.3\text{ ms}$ 与计算部分重叠，单请求重算总耗时约 **$170\text{–}183\text{ ms}$**；若和当步其他请求合并进同一个 Batch 搭便车重算，权重开销趋于 $0$，重算增量耗时更低）。
   - **决策拐点**：在 `block_size = 4` 时，Swapping（$671\text{ ms}$）远慢于 Recomputation（~$180\text{ ms}$），**Recomputation 胜出近 $3.7\times$**；而当块增大到 `block_size = 64` 打满 PCIe 带宽时，Swapping（$84\text{ ms}$）反超 Recomputation 约 $2.1\times$。这与 vLLM SOSP '23 论文图 16 的实测曲线趋势完全吻合。
{% enddetails %}

{% details 思考题 3：SGLang `RadixCache` 账本推演与 Compressed FSM 步数压缩测算 %}
**题目**：考虑同时结合了 `RadixCache`（`page_size = 16`）与 `Compressed FSM` 的服务引擎。

1. 设 `KVMemoryPool` 共有 $100$ 个可用页（已排除 `SCRATCH_PAGE = 0`）。当前树中仅有一条已完成序列 `[A(32 tokens), B(48 tokens)]`（已入树但 `ref_count = 0`，`last_access = 10`）。随后并发到达两个请求：
   - $R_1$ 前缀匹配 `[A(32)]` 后分裂出新分支 `C(32 tokens)`，并处于 Decode 阶段锁定该路径；
   - $R_2$ 也匹配 `[A(32)]`，然后新分配 `D(16 tokens)` 并继续生成。
   列出此时树的拓扑结构、各节点 `ref_count`、池内剩余空闲页数以及 `num_evictable_pages()`；若此时一个新请求 $R_3$ 到达且申请 $92$ 页，系统能否满足？若 $R_3$ 申请 $95$ 页，需要触发什么机制？
2. 某结构化抽取接口要求模型输出固定 JSON Schema：`{"entity": "<str>", "type": "<PER|ORG|LOC>", "confidence": 0.<2digits>}`。假设完整输出总共包含 $28$ 个 Token，其中确定性 JSON 语法骨架（键名、引号、冒号、逗号、前缀 `0.`、末尾 `}`）共占 $18$ 个 Token，分布在 $4$ 条压缩奇异跳转边中。估算启用 Compressed FSM 后相比普通逐 Token 掩码解码的步数压缩率。

**参考解析**：

1. **`RadixCache` 树结构、引用计数与页账本推演**：
   - 初始序列 `[A(32), B(48)]` 占用 $32/16 + 48/16 = 2 + 3 = 5$ 页（`P1..P5`）。
   - $R_1$ 与 $R_2$ 到达后，在 `A(32)` 处发生边分裂，各自携带私有在飞页：
     - 父节点 `A(32)`：占 $2$ 页（`P1, P2`），由于同时被 $R_1$ 和 $R_2$ 通过 `inc_lock_ref` 锁定，**`ref_count = 2`**；
     - 子叶子 `B(48)`（挂在 `A` 下）：占 $3$ 页（`P3, P4, P5`），无在飞请求锁定，**`ref_count = 0`**；
     - $R_1$ 私有在飞页（分支 `C(32)`）：占用 $2$ 页（尚未完成并归树，属于 `in_flight_private_pages`）；
     - $R_2$ 私有在飞页（分支 `D(16)`）：占用 $1$ 页（尚未归树）。
   - **池账本核算**：总可用页 $= 100$。树持有 $5$ 页，在飞私有持有 $2 + 1 = 3$ 页，故池中剩余 `_free = 100 - 5 - 3 = 92` **页**；树中仅叶子 `B(48)` 未锁定，故 **`num_evictable_pages() = 3`** 页（`A(32)` 因 `ref_count = 2` 不可驱逐）。
   - **容量响应**：
     - 若 $R_3$ 申请 $92$ 页：直接从 `_free` 分配，**无需驱逐即可满足**（`_free` 归零）；
     - 若 $R_3$ 申请 $95$ 页：`_free` 缺口 $3$ 页，触发 `pool.allocate(95)` 回调 `cache.evict(3)`，刚好淘汰未锁定叶子 `B(48)` 释放 $3$ 页（`92 + 3 = 95`），成功满足；若 $R_3$ 申请 $96$ 页或 $R_1/R_2$ 进一步增长，由于 `num_evictable_pages() == 0`，系统必须拒绝准入（排队等待）或对 $R_1/R_2$ 触发 **Retraction**。

2. **Compressed FSM 步数压缩率测算**：
   - 总输出长度 $L_{\text{out}} = 28$，确定性语法骨架 Token 数 $18$（占比 $\rho = 18/28 \approx 64.3\%$），自由采样/选择 Token 数 $28 - 18 = 10$；
   - $4$ 条压缩奇异跳转边平均长度 $m = 18 / 4 = 4.5$ Token，每条边只需 $1$ 次 Jump-Forward 追加前向（共 $4$ 步）；
   - 压缩后总前向步数：

   $$N_{\text{steps}}^{\text{FSM}} = (28 - 18) + 4 = 14\text{ 步}$$

   - 步数压缩率为 $1 - \frac{14}{28} = \mathbf{50\%}$（前向传播次数直接减半，且跳过的全是最慢的串行 Decode 步）。
{% enddetails %}
