在 [Lecture 02](../lec02-parallelism/) 中，张量并行（TP）、数据并行（DP）与序列并行（SP）解决了“如何将大模型切分到多卡并平衡通信开销”的问题。回到**单节点或单个 TP 副本内部**，决定推理系统能否维持高并发批处理（从而逃离 Decode 显存带宽墙）与避免重复计算的核心在于两件事：**KV Cache 显存管理**与**跨请求/程序级计算复用**。本精学指南对应 Stanford CS349D Spring 2026 第 3 讲（Mon Apr 6: *Serving Engines*），从操作系统与 GPU 微架构第一性原理出发，系统拆解两篇必读基石论文 **PagedAttention / vLLM**（SOSP 2023，`arXiv:2309.06180`）与 **SGLang**（NeurIPS 2024，`arXiv:2312.07104`），并直接映射到 **CS349D-MiniEngine** 的 [Milestone 2](../milestone2-paged-kv/) 与 [Milestone 3](../milestone3-chunked-radix/) 真实源码。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">OS 分页映射与硬件约束</div>
    <p>对比 CPU 硬件 MMU（4 KB / 2 MB）与 PagedAttention 软件块表（B = 16），阐明为何 GPU 硬件页表无法直接取代软件块表。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">碎片界、CoW 与抢占拐点</div>
    <p>完整推导 $B/2$ 尾块期望浪费率、块大小与 Tensor Core Tile 约束，以及 Swapping 与 Recomputation 的 PCIe/算力临界点。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">RadixTree 与 Jump-Forward</div>
    <p>手推基数树边分裂、引用计数锁页与 LRU 叶子驱逐，结合 Compressed FSM 步数压缩公式与 BPE 分词边界重对齐。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">MiniEngine M2 / M3 源码直连</div>
    <p>精析 <code>kv_memory_pool.py</code> 的 <code>SCRATCH_PAGE = 0</code> 与 CUDA Graph 指针不变性，及 <code>radix_cache.py</code> 四大不变量与五大 Bug。</p>
  </div>
</div>

---

## 一、PagedAttention 与 vLLM：KV Cache 显存虚拟化

**文献出处**：Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica (UC Berkeley), *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, `arXiv:2309.06180`.

### 1.1 自回归 Decode 显存墙与连续预分配的三重浪费

大模型自回归推理将每次请求拆为高并行度、计算受限的 **Prefill**（一次性处理全部输入提示词）与逐 Token 生成、受限于单步权重搬运带宽的 **Decode**。在 Decode 阶段，要提高 GPU 利用率与吞吐，核心手段是**尽可能增大并发批大小**（Batch Size），把读取数十 GB 权重的 HBM 带宽开销分摊给更多请求。

然而，每个活跃请求每生成一个 Token，都会在全部 $L$ 层追加一份 Key 与 Value 缓存（KV Cache），其显存占用具有两大棘手特征：

1. **体量庞大且随上下文线性膨胀**：以无 GQA 的 FP16 精度 LLaMA-13B / OPT-13B（$L = 40, d = 5120, b_{\text{kv}} = 2\text{ B}$）为例，模型权重本身占约 $26\text{ GB}$；而单条长度为 $2048$ 的请求其全层 KV Cache 体积为：
   $$V_{\text{kv}} = 2 \times L \times d \times b_{\text{kv}} \times S = 2 \times 40 \times 5120 \times 2\text{ B} \times 2048 = 1{,}677{,}721{,}600\text{ B} \approx 1.68\text{ GB}$$
   在 40 GB A100 上，扣除权重后仅剩约 $14\text{ GB}$ 动态显存，若按最大长度预留，连 8 条并发都难以维持；即便在 80 GB H100 上部署 FP16 的 8B–13B 模型（权重占 $16$–$26\text{ GB}$，留给 KV 池约 $45$–$50\text{ GB}$），粗放管理同样会迅速耗尽 HBM。
2. **最终长度不可预知**：输出在何时生成 `<EOS>` 取决于语义采样，分配器在请求到达时无法获知精确显存需求。

vLLM 之前的代表性引擎（**FasterTransformer**、**Orca**）直接依赖 PyTorch / TensorFlow 的连续张量抽象，要求单条请求的 KV Cache 必须驻留在**物理连续的 GPU 显存块**内。由于无法低成本地随生成步数动态扩容拷贝，系统不得不按模型上限 `max_seq_len`（如 $2048$）静态预分配整段缓冲区。Kwon 等人在 ShareGPT 与 Alpaca 真实在线轨迹上的细粒度剖析表明：**传统连续方案仅有 $20.4\%$–$38.2\%$ 的 KV 显存存有真实 Token 状态，高达 $61.8\%$–$79.6\%$ 的 HBM 被结构性浪费**，直接把原本可达 $30$–$40$ 的并发批大小压低至个位数。

| 浪费类型 | 产生机理 | 对并发批大小的影响 |
| :--- | :--- | :--- |
| **保留槽位**（Reserved Slots） | 请求正在生成第 $50$ 个 Token，但第 $51$–$2048$ 号连续槽位已在整个生命周期内被锁死 | 即使后续只需极少槽位，也无法临时借给其他并发请求 |
| **内部碎片**（Internal Fragmentation） | 请求在第 $400$ 个 Token 提前遇到 `<EOS>` 退出，第 $401$–$2048$ 号槽位从未写入过数据即被销毁 | 在平均总长远小于上限的真实负载（如均值 $400$–$750$ vs 上限 $2048$）中，静态留空直接吞掉半数以上 HBM |
| **外部碎片**（External Fragmentation） | 即使改用按输入长或分桶的变长连续分配，不同请求释放后留下的 $300$-token、$700$-token 空洞不相邻 | 剩余总显存充足，却因缺乏单个足够大的连续区间而无法接纳新的 $1024$-token 请求 |

此外，在 **Parallel Sampling**（并行采样）与 **Beam Search**（束搜索）等多分支解码中，连续张量要求为每条分支复制一份完整的历史 KV Cache，进一步放大显存冗余。

### 1.2 OS 硬件分页 vs. PagedAttention 软件块表

PagedAttention 将操作系统的**虚拟内存分页**映射到 GPU HBM 显存池之上，把“连续的逻辑序列视图”与“离散的物理显存块”彻底解耦。

```text
【传统 OS 虚拟内存 (CPU / 硬件 MMU)】
  虚拟地址 (VA) = [ 虚拟页号 VPN (36-bit) | 页内偏移 Offset (12-bit, 4KB 页) ]
                         │
                         ▼  (CR3 -> 多级页表 / TLB 硬件查表)
  物理地址 (PA) = [ 物理页框号 PFN         | 页内偏移 Offset (完全不变)      ]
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

该虚拟化层由三个核心数据结构构成：

1. **逻辑 KV 块**（Logical KV Blocks）：每条序列在逻辑上按固定容量 $B$ 个 Token（vLLM 默认 $B = 16$）顺次编号为块 $0, 1, 2, \dots$，仅最后一个逻辑块允许未写满。
2. **物理 KV 块**（Physical KV Blocks）：引擎启动时在 HBM 预分配全局统一池，切分为大量等大物理块框，由全局 **Block Manager** 维护空闲列表，物理块之间无需相邻。
3. **块表**（Block Table）：每条活跃请求维护一张轻量整型映射表，记录第 $i$ 个逻辑块对应的物理块号 `physical_block_idx` 与已写有效 Token 数 `num_filled`（非尾块恒为 $B$）。

**按需分配运行轨迹**（以 $B = 4$、输入 Prompt 为 $7$ 个 Token 为例）：
- **Prefill 完成**：Block Manager 仅分配 $2$ 个物理块（例如块 `7` 与块 `1`），逻辑块 `0` 映射至块 `7`（存 Token `0..3`，`num_filled = 4`），逻辑块 `1` 映射至块 `1`（存 Token `4..6`，`num_filled = 3`，留 $1$ 个空槽）。
- **Decode 第 1 步**（生成第 $8$ 个 Token）：逻辑块 `1` 尚有空槽，直接原地写入物理块 `1` 的第 $4$ 槽位，`num_filled` 变为 $4$，零新块分配。
- **Decode 第 2 步**（生成第 $9$ 个 Token）：逻辑块 `1` 已满，Block Manager 从空闲列表按需弹出物理块 `3` 映射为逻辑块 `2`，写入其第 $1$ 槽位。

<div class="intuition-box">

<div class="box-label">微架构追问 · 为什么不能直接用 GPU 硬件 MMU（cuMemMap）替代软件 Block Table？</div>

现代 NVIDIA GPU 确实提供了驱动级虚拟内存 API（`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`），可将离散物理页映射为连续虚拟地址（[Lecture 18](../lec18-multitenancy/) 的 *Prism / kvcached* 正是借此在多租户间做粗粒度显存气球调度）。但将其用于单请求的细粒度 KV 分页存在两项硬性约束：

1. **硬件物理页粒度过粗**：CUDA 驱动最小物理分配粒度为 **2 MB**。以 GQA 模型 Qwen3-8B 为例，单 Token 全层（36 层）KV 仅 $144\text{ KiB}$，若按**单层独立分配**，1 层 16 个 Token 的 KV 仅 $4\text{ KiB}$——映射到 2 MB 硬件页上将产生超过 **$99\%$ 的灾难性内部碎片**；即便跨全层合并，2 MB 也仅能对齐约 14 个 Token，极难灵活适配不同模型尺寸。
2. **高频重映射的系统调用与 TLB 代价**：修改 GPU 硬件 MMU 页表必须陷入内核态驱动 IOCTL 并触发 GPU TLB 刷新（单次耗时数十至数百微秒），完全无法承受连续批处理中每毫秒成百上千次按需分配与 Copy-on-Write 重映射；而**软件 Block Table** 只是驻留在显存中的 `int32[batch, max_blocks]` 张量，更新在用户态零系统调用完成。

</div>

### 1.3 PagedAttention 分块注意力公式与在线归约推导

传统 Self-Attention 假定历史 Key 矩阵 $K \in \mathbb{R}^{i \times d_h}$ 与 Value 矩阵 $V \in \mathbb{R}^{i \times d_h}$ 连续存储。在 PagedAttention 中，当前 Query 向量 $q_i \in \mathbb{R}^{1 \times d_h}$ 面对的是分散在 $M = \lceil i / B \rceil$ 个物理块中的键值切片：第 $j$ 个逻辑块经块表查址 $\pi(j) = \text{block\_table}[j]$ 对应物理块 $K_{\pi(j)}, V_{\pi(j)} \in \mathbb{R}^{B \times d_h}$（行向量记为 $k_{j,\tau}, v_{j,\tau}$，$\tau \in \{1,\dots,B\}$，尾块超出 $i$ 的槽位以 $-\infty$ 掩码屏蔽）。

<div class="formula-card">

<div class="box-label">公式推导 · 从连续 Self-Attention 到 PagedAttention 分块在线归约</div>

**1. 连续注意力展开为按块求和**：将长度为 $i$ 的序列按步长 $B$ 分组，第 $j$ 块内的原始缩放点积得分向量为：

$$s_{ij} = \frac{q_i K_{\pi(j)}^T}{\sqrt{d_h}} \in \mathbb{R}^{1 \times B}, \qquad s_{ij,\tau} = \frac{q_i k_{j,\tau}^T}{\sqrt{d_h}}$$

整条序列的归一化分母拆分为 $M$ 个物理块的指数和之和：

$$Z_i = \sum_{t=1}^{M} \sum_{\tau=1}^{B} \exp(s_{it,\tau}) = \sum_{t=1}^{M} \exp(s_{it}) \mathbf{1}_B$$

由此得到第 $j$ 块的归一化注意力权重行向量 $A_{ij} \in \mathbb{R}^{1 \times B}$ 与最终输出向量 $o_i \in \mathbb{R}^{1 \times d_h}$：

$$A_{ij} = \frac{\exp(s_{ij})}{Z_i} = \frac{\exp\!\left(q_i K_{\pi(j)}^T / \sqrt{d_h}\right)}{\sum_{t=1}^{M} \sum_{\tau=1}^{B} \exp\!\left(q_i k_{t,\tau}^T / \sqrt{d_h}\right)}, \qquad o_i = \sum_{j=1}^{M} A_{ij} V_{\pi(j)} = \sum_{j=1}^{M} \sum_{\tau=1}^{B} A_{ij,\tau}\, v_{j,\tau}$$

**2. 片上数值稳定在线归约**（Online Softmax）：CUDA Kernel 不必先把 $M$ 个散落物理块拷贝拼接成连续张量，也不必两次遍历 HBM。每个 Warp / Thread Block 直接按 $\pi(j) = \text{block\_table}[j]$ 跳转到离散物理块，维护局部最大值 $m_j = \max_\tau s_{ij,\tau}$、局部指数和 $\ell_j = \sum_\tau \exp(s_{ij,\tau} - m_j)$ 与局部未归一化输出 $\tilde{o}_j = \sum_\tau \exp(s_{ij,\tau} - m_j) v_{j,\tau}$；最后在共享内存内跨块合并全局最大值 $m = \max_j m_j$：

$$o_i = \frac{\sum_{j=1}^{M} e^{m_j - m}\,\tilde{o}_j}{\sum_{j=1}^{M} e^{m_j - m}\,\ell_j}$$

从而在 **单次 HBM 离散遍历** 中产出与连续注意力数学完全等价的结果。

</div>

---

## 二、PagedAttention 定量推导：碎片界、CoW 共享、抢占拐点与内核优化

### 2.1 尾块内部碎片界、页表开销与块大小 $B$ 的硬件权衡

<div class="formula-card">

<div class="box-label">核心推导 1 · 分页尾块期望浪费率 vs. 元数据开销与访存下界</div>

设每层单 Token KV 字节数为 $c_{\text{layer}} = 2 H_{\text{kv}} d_h b_{\text{kv}}$，总层数 $L$，单 Token 全层 KV 体积 $c_{\text{kv}} = L \cdot c_{\text{layer}}$。分页块大小为 $B$ 个 Token，请求实际总长度为随机变量 $S$（均值 $\mathbb{E}[S] = \bar{S}$），允许最大长度为 $S_{\max}$。

**1. 连续预分配的期望浪费率**（含外部碎片率 $\epsilon_{\text{ext}}$）：

$$W_{\text{contig}} = 1 - \frac{\bar{S}}{S_{\max}} + \epsilon_{\text{ext}}$$

当 $S_{\max} = 2048$、$\bar{S} = 512$ 时，仅静态尾部留空就浪费 $1 - 512/2048 = 75\%$。

**2. PagedAttention 三类浪费精确分解**：
- **外部碎片 $= 0$**：所有物理页框尺寸完全一致，空闲列表中任意一页均可直接分配给任意请求；
- **保留槽位 $= 0$**：仅当尾块写满第 $B$ 个槽位且生成第 $B+1$ 个 Token 时才申请新块；
- **尾块内部碎片**：对任意序列长度 $S \ge 1$，占用物理块数 $M = \lceil S / B \rceil$，最后一块中未填充的闲置槽位数为：

$$U(S) = M B - S = \left\lceil \frac{S}{B} \right\rceil B - S = (B - 1) - \big((S - 1) \bmod B\big) \in \{0, 1, \dots, B - 1\}$$

当 $S$ 的分布跨越多个块周期、余数 $r = (S - 1) \bmod B$ 在 $\{0, 1, \dots, B-1\}$ 上近似均匀分布时，期望尾块浪费槽位数为：

$$\mathbb{E}[U] = \frac{1}{B} \sum_{r=0}^{B-1} r = \frac{1}{B} \cdot \frac{(B - 1) B}{2} = \frac{B - 1}{2} \approx \frac{B}{2}$$

因此，**KV 数据区期望浪费率**为：

$$W_{\text{data}}(B) = \frac{\mathbb{E}[U]}{\bar{S} + \mathbb{E}[U]} = \frac{(B - 1)/2}{\bar{S} + (B - 1)/2} = \frac{B - 1}{2\bar{S} + B - 1} \approx \frac{B}{2\bar{S}}$$

代入典型线上参数：$B = 16, \bar{S} = 400$ 时，$W_{\text{data}} = \frac{15}{815} \approx \mathbf{1.84\%}$；即便短文本 $\bar{S} = 256$，$W_{\text{data}} = \frac{15}{527} \approx \mathbf{2.85\%}$，稳定压低在 $4\%$ 以内。

**3. 页表元数据体量与 $B$ 的上下界硬件约束**：
- **页表元数据可忽略**：每条请求需维护长度为 $M_{\max} = \lceil S_{\max} / B \rceil$ 的 `int32`（4 B）块表。即使在 $B = 16, S_{\max} = 32768$ 下，单请求块表仅占 $2048 \times 4\text{ B} = 8\text{ KB}$，相对数 GB 的 KV 池不足 $0.01\%$。
- **为何不能把 $B$ 设为 $1$ 来彻底消灭尾块浪费？** 制约因素不在页表大小，而在 **GPU 访存合并事务粒度与 Tensor Core Tile 尺寸**：
  1. HBM 的 L2 缓存行与全局合并访存事务粒度为 **128 B**；同时 FlashAttention / Tensor Core MMA 指令沿序列维通常要求以 $16$ 或 $32$ 行为一个 Tile 加载至 Shared Memory。若 $B < 16$，每个物理块装不满一个计算 Tile，Kernel 不得不在循环内频繁查块表跳跃寻址（Pointer Chasing），导致算力与带宽利用率断崖式下滑；
  2. 反之，若 $B \ge 128$，虽然单块内部连续性极佳，但在 $\bar{S} = 400$ 时尾块浪费率飙升至 $W_{\text{data}} = \frac{127}{927} \approx \mathbf{13.7\%}$，且会粗化前缀缓存的块对齐粒度。因此生产引擎普遍锁定 **$B \in \{16, 32, 64\}$**。

</div>

### 2.2 跨序列共享与块级 Copy-on-Write（`ref_count`）

通过 Block Table 间接寻址，多条逻辑序列可以将各自逻辑块指向**同一组物理块**。vLLM 在每个物理块元数据上维护引用计数 `ref_count`，实现零拷贝跨序列共享与块级 **Copy-on-Write**（写时复制）。

下面完整追踪 Parallel Sampling（$n = 2$ 条分支 `Branch A` / `Branch B`，块大小 $B = 4$，输入 Prompt 长度 $7$ 个 Token）的引用计数演进：

```text
[阶段 1：Prefill 完成 (Prompt = t0..t6, 共 7 Tokens)]
  Branch A BlockTable: [ P7 (full), P1 (t4,t5,t6, _) ]   ──┐
  Branch B BlockTable: [ P7 (full), P1 (t4,t5,t6, _) ]   ──┼──▶ P7.ref = 2, P1.ref = 2
                                                         (零拷贝共享全部 Prompt KV)

[阶段 2：Decode 第 1 步 — Branch A 生成 t7_A，试图写入 P1 第 4 槽位]
  检测到 P1.ref == 2 (> 1，禁止原地覆写！) -> 触发块级 Copy-on-Write:
    1. 分配新物理块 P3，GPU 内核执行 Fused Copy: P1[0..2] -> P3[0..2]
    2. P1.ref 减 1 -> P1.ref = 1 ;  P3.ref = 1
    3. Branch A 更新 BlockTable[1] = P3，写入 P3[3] = t7_A
  此时物理状态:
    Branch A: [ P7, P3(t4,t5,t6,t7_A) ]   (P7.ref = 2)
    Branch B: [ P7, P1(t4,t5,t6, _  ) ]   (P1.ref = 1)

[阶段 3：Decode 第 1 步 — Branch B 生成 t7_B，试图写入 P1 第 4 槽位]
  检测到 P1.ref == 1 (独占！无需 CoW 拷贝) -> 直接原地写入 P1[3] = t7_B！
  此时物理状态:
    Branch A: [ P7, P3(t4..t6, t7_A) ]   (P7 仍以 ref = 2 只读共享)
    Branch B: [ P7, P1(t4..t6, t7_B) ]
```

不同复杂解码模式下的 CoW 共享收益如下表所示：

| 解码模式 | 共享拓扑与释放机制 | 实证显存与吞吐收益 |
| :--- | :--- | :--- |
| **Parallel Sampling**（并行采样） | $k$ 条采样分支初始共享全部 Prompt 物理块（`ref_count = k`）；满尾块直接各自申请新块，未满尾块触发单次 CoW | 消除 $k - 1$ 份完整 Prompt KV 副本 |
| **Beam Search**（束搜索） | 束宽 $B_{\text{beam}}$ 的各候选路径不仅共享 Prompt，还共享历史解码步的共同祖先块；淘汰分支递减 `ref_count`，归零即刻回收入池 | 彻底消除传统引擎每步重排 Beam 时高达 GB 级的连续张量拷贝；显存节省达 **$37.6\%$–$55.2\%$**，吞吐提升 **$2.3\times$–$4.8\times$** |
| **Shared Prefix**（共享系统前缀） | 将统一长系统提示词或 Few-shot 示例预先冻结为只读物理块，跨独立请求直接映射共享 | 跳过重复前缀 Prefill 并压缩静态前缀显存占用 |

### 2.3 显存耗尽抢占：All-or-Nothing 调度与 Swapping vs. Recomputation 拐点

按需分页虽消除了预留浪费，但在高并发 Decode 阶段，所有活跃序列持续增长仍可能瞬间抽干全局物理块池。此时调度器必须触发**抢占**（Preemption）以腾出物理块：

- **FCFS 常规调度 + 后进先抢占**：正常准入按先来先服务防止饥饿；显存枯竭时反向驱逐最新到达的请求，保护即将完成的老请求尽快释放整条序列的全部物理块。
- **Sequence Group 全有或全无原子抢占**（All-or-Nothing）：对 Parallel Sampling 或 Beam Search 这类内部共享物理块的请求组，必须将整组所有分支**同时抢占、同时恢复**。若仅抢占单条分支，其共享物理块仍被同组其余分支锁定（`ref_count > 0`），实际无法回收预期显存。

释放 GPU 物理块后，vLLM 提供两种恢复策略：**Swapping**（将物理块经 PCIe 异步换出至 Host DRAM，容量恢复后再换回）与 **Recomputation**（直接丢弃物理块，将已生成 Token 拼接回原始 Prompt 末尾重新入队，恢复时执行一次高并行批量 Prefill）。

<div class="formula-card">

<div class="box-label">核心推导 2 · Swapping vs. Recomputation 延迟解析模型与临界拐点</div>

设受害请求被抢占时总长为 $S$ 个 Token（占 $M = \lceil S / B \rceil$ 个物理块），全层 KV 总字节数 $V_{\text{kv}}(S) = S \cdot c_{\text{kv}}$。设单卡与 Host DRAM 间在块大小 $B$ 下的实测有效 PCIe 带宽为 $B_{\text{PCIe}}(B)$，单次恢复时 GPU 有效算力为 $F_{\text{eff}}$，HBM 有效带宽为 $B_{\text{HBM}}$，模型参数量 $P$，权重字节宽 $b_w$。

**1. Swapping 总恢复耗时**（需经历“换出 D2H + 换回 H2D”两次双向 PCIe 传输）：

$$T_{\text{swap}}(S, B) \approx 2 \left( \frac{S \cdot c_{\text{kv}}}{B_{\text{PCIe}}(B)} + \text{overhead}(M) \right)$$

核心制约项在于 **$B_{\text{PCIe}}(B)$ 强烈依赖单次 DMA 拷贝的连续字节大小**：当 $B$ 很小（如 $B = 4$ 或 $8$）时，每层单块仅几 KB 至几十 KB，PCIe 驱动协议头、页表散射与频繁启动开销会令有效带宽骤降至峰值的 $10\%$–$20\%$；仅当 $B \ge 64$ 或采用 [Lecture 09](../lec09-context-management/) 中 *Strata* 的 GPU 辅助聚合拷贝缓冲区时，才接近打满硬件带宽（PCIe Gen4 ×16 约 $25\text{ GB/s}$，Gen5 ×16 约 $50\text{ GB/s}$）。

**2. Recomputation 总恢复耗时**（重新批量 Prefill 长度为 $S$ 的序列）：

$$T_{\text{recomp}}(S) \approx \frac{2 P \cdot S + 2 L d S^2}{F_{\text{eff}}} + \frac{P \cdot b_w}{B_{\text{HBM}}}$$

其中 $2 P S$ 为全部线性投影 FLOPs，$2 L d S^2$ 为因果下三角掩码下的 Attention 有效 FLOPs；权重读取项 $\frac{P b_w}{B_{\text{HBM}}}$ 在高并发批量重算（或搭车并入 Chunked Prefill 批次）时被同批其他请求分摊，增量开销趋近于零。

**3. 临界拐点代入测算**：以 8B 模型（$P = 8\times 10^9, c_{\text{kv}} = 144\text{ KiB/tok}$）恢复 $S = 2048$ 序列为例，设 A100 有效算力 $F_{\text{eff}} = 150\text{ TFLOPS}$、有效 PCIe 带宽 $B_{\text{PCIe}} = 20\text{ GB/s}$：
- **Swap 双向传输量**：$2 \times 2048 \times 144\text{ KiB} \approx 590\text{ MiB} \approx 618\text{ MB}$；满带宽理想纯传输耗时约 $\mathbf{29.5\text{ ms}}$（若小块未充分聚合，实际常达 $60$–$150\text{ ms}$）；
- **Recompute 计算量**：线性项 $2 \times 8\times 10^9 \times 2048 = 3.28\times 10^{13}\text{ FLOPs}$；在 A100 $150\text{ TFLOPS}$ 下耗时约 **$\mathbf{218\text{ ms}}$**，在 L4 约 $60\text{ TFLOPS}$ 下则超过 **$\mathbf{500\text{ ms}}$**。

**工程判据**：
- **短序列（$S < 1024$）或小块尺寸（$B < 16$）**：PCIe 有效带宽退化严重，**Recomputation 显著更快**且零 Host DRAM 占用；
- **长序列（$S \ge 4096$）且大块聚合（$B \ge 64$）、主机内存充裕**：Recomputation 受 $O(S^2)$ 注意力项与大算力消耗拖累，**Swapping 优势迅速放大**。

</div>

使用下方交互计算器，固定压缩倍率为 `1× (BF16)` 并从 `4 K` 向 `128 K` 拖动上下文长度 $L$，观察 **CPU DRAM（PCIe Gen5 满带宽）单向拉取耗时**与 **H100 从头重算耗时**如何随 $L^2$ 项迅速拉开差距；再调高压缩倍率体会 [Lecture 09](../lec09-context-management/) 的分级压缩缓存如何进一步压低换入门槛：

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

### 2.4 分布式 TP 控制面、三大 CUDA 内核优化与 SOSP '23 实证数据

#### 中心化控制、分布式执行的 TP 协同

在多卡张量并行（如 OPT-66B / OPT-175B）下，Attention 按头切分到各 GPU Worker，每张卡仅保存属于自己注意力头的 KV 切片。由于同一步所有 Worker 执行完全相同的请求批次，各卡上**相同的物理块号始终对应相同的逻辑 Token 区间**。vLLM 因此采用**单控制面 + 多分布式执行引擎**：中心化 Scheduler 与 Block Manager 维护唯一的全局 Block Table，每步仅向各 Worker 广播极小的整型元数据（请求 ID、块表映射与写入槽位），各卡本地 Cache Engine 独立读写 HBM，**全程零跨卡 KV 同步通信**。

#### 面向非连续物理块的三大 GPU 内核优化

为压低软件块表间接寻址带来的算子损耗，vLLM 实施了三项底层 CUDA 优化：
1. **融合 Reshape 与块写入**（Fused Reshape and Block Write）：将新生成的 K/V 投影重排与按 `slot_mapping` 散射写入物理块合并为单个 Kernel，避免额外一轮全局显存读写往返。
2. **并行读块与 128-bit 合并访存**（Memory Coalescing）：同一 Thread Block 内的不同 Warp 并行读取不同物理块，而单个 Warp 内相邻线程沿 `head_dim` 连续维度对齐访问；通过矢量友好布局 `(num_blocks, num_kv_heads, head_dim // x, block_size, x)` 保证合并访存事务。
3. **融合块级拷贝**（Fused Block Copy）：触发 CoW 或多块迁移时，将多个非连续小块拷贝指令打包进单个 CUDA Kernel 一次性发射，消除循环调用 `cudaMemcpyAsync` 的 Host 启动开销。

即便如此，在极小批微基准测试中，由于每次访存需先查 Block Table 寻址并承受分块归约寄存器压力，vLLM 原生 PagedAttention 内核相比高度调优的连续 FasterTransformer 内核仍有约 **$20\%$–$26\%$ 的单算子延迟税**——但分页释放出的 **$2\times$–$5\times$ 并发批大小红利**在端到端吞吐上完全掩盖了这一算子开销。

#### SOSP '23 核心实证结果（A100 40 GB / 80 GB，OPT-13B/66B/175B & LLaMA-13B）

| 评估维度 | 对比基线与负载 | 核心实测数据 |
| :--- | :--- | :--- |
| **常规采样吞吐**（Basic Sampling） | ShareGPT / Alpaca，同等 Normalized Latency SLA | 比 Orca (Oracle) 提升 **$1.7\times$–$2.7\times$**；比 Orca (Max) 与 FasterTransformer 提升 **$2\times$–$4\times$**（ShareGPT 长尾方差场景峰值达 **$22\times$**） |
| **有效并发批大小** | OPT-13B 线上请求流 | FasterTransformer 仅 **$1.4$–$2.2$**，Orca (Max) 约 **$4$–$8$**，vLLM 拉升至 **$30$–$40+$** |
| **复杂多分支解码** | Parallel Sampling (`n = 4, 6`) & Beam Search | CoW 额外节省 **$37.6\%$–$55.2\%$** KV 显存，吞吐比 Orca 提升 **$2.3\times$–$4.8\times$** |
| **块大小消融** | 扫描 $B \in \{8, 16, 32, 64, 128\}$ | **$B = 16$ 与 $B = 32$** 在所有数据集上取得碎片率与 GPU Warp 并行度的全局最优平衡 |

---

## 三、SGLang：结构化语言模型程序与 RadixAttention / Compressed FSM 协同设计

**文献出处**：Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng (UC Berkeley / Stanford), *SGLang: Efficient Execution of Structured Language Model Programs*, NeurIPS 2024, `arXiv:2312.07104`.

### 3.1 无状态 HTTP 边界的两大瓶颈与前端嵌入式 DSL

现代 LLM 应用已从孤立单轮问答演进为包含控制流、并行分支、状态复用与严格语法约束的**语言模型程序**（Language Model Programs, LMPs），涵盖 Agent 工具调用、RAG、Tree-of-Thought、Self-Consistency 投票与 JSON Schema 结构化抽取。传统架构将编排框架（LangChain / Guidance / AutoGen）与推理后端（vLLM / TensorRT-LLM）硬性割裂在**无状态 HTTP 请求边界**两侧，导致两大结构性浪费：

1. **大面积冗余前缀重算**：多轮对话递增历史、Few-shot 固定示例、RAG 共享检索文档及 Agent 并行分支的公共前缀，在请求结束后即被释放，后续调用被迫反复执行昂贵的 $O(L^2)$ Prefill。
2. **受限解码的确定性 Token 空转**：传统掩码解码（Outlines / Guidance）每步构造 Logit Mask 保证语法合法，但面对内容完全确定的 JSON 骨架（如 `{"summary": "`、`", "confidence": `），仍需逐 Token 串行搬运数十 GB 权重执行前向传播。

SGLang 通过**前端嵌入式 Python DSL 与后端 Runtime 协同设计**打通这一边界。程序使用 `@sgl.function` 声明，核心语言原语与后端映射如下：

| 原语 / 语法 | 语义功能 | 后端运行时映射 |
| :--- | :--- | :--- |
| `s += "..."` | 向当前状态追加静态提示或变量 | 标记为潜在共享前缀节点并纳入基数树索引 |
| `s += sgl.gen("var", max_tokens=..., regex=...)` | 触发自回归生成，可选停止词与正则/JSON 约束 | 含正则/Schema 约束时编译并绑定 Compressed FSM |
| `s += sgl.select("choice", choices=[...])` | 计算候选集合在当前上下文下的条件对数概率并择优 | 共享公共前缀，末步并行打分 |
| `forks = s.fork(n)` | 将当前程序状态逻辑分叉为 $n$ 条并行执行流 | 零拷贝共享 RadixTree 中全部已算物理 KV 页 |
| `sgl.image(img)` / `sgl.video(...)` | 注入多模态视觉输入 | 统一纳入前缀树与异步批处理流水线 |

#### 解释器–运行时流式流水线与闭源 API 投机执行

- **流式异步执行**（Interpreter-Runtime Pipelining）：同步 Python 解释器在等待第一个 `gen` 返回时会阻塞后续语句提交。SGLang 采用类似 Future 的异步代理（`StreamExecutor`）：前端线程高速推进并把所有 `gen`、`select`、`fork` 非阻塞提交给后台 Runtime 构成异步计算图，仅当用户代码显式读取结果字符串（如 `state["answer"]` 或用于原生 Python `if/else`）时才在该读取点轻量同步。多分支程序的所有分支在读取前即全部进入后端批次，最大化并发度并隐藏解释器开销。
- **面向闭源 API 的投机执行**（API Speculative Execution）：驱动无法访问内部 KV 与 Logits 的闭源 API（如 GPT-4）时，多字段模板原本需要多次高延迟 HTTP 往返。SGLang 在首次调用允许模型越过当前字段继续多生成一段文本，前端解释器检查超前输出是否匹配后续固定提示模板——命中则直接截取填充，省去整次网络往返与重复输入 Token 计费。

### 3.2 RadixAttention：基数树状态演化与缓存感知调度

SGLang 抛弃“请求结束即释放物理页”的范式，在 PagedAttention 物理池之上构建了一棵全局**压缩基数树**（Radix Tree）：
- **边**（Edge）：标注一段**变长 Token 序列**（压缩公共链路，消除普通 Trie 的深层指针跳跃）；
- **节点**（Node）：持有该边 Token 对应的物理 KV 页列表，以及用于防驱逐锁定的 `ref_count` 与用于 LRU 淘汰的 `last_access` 时间戳。

#### 三步状态演化手推（总物理池 $10$ 页，`page_size = 4`）

```text
符号约定: [Token片段] -> (物理页列表 | ref_count, last_access = t)

[Step 1] 请求 R1 到达: Prompt + Gen = [Sys(8 toks), Q1(4 toks), A1(4 toks)] (16 tokens = 4 页)
  树为空 -> 分配 4 页 (P1, P2, P3, P4)，执行完整 Prefill + Decode。
  R1 完成后不释放物理页，保留并插入树中 (ref_count = 0):
    (Root)
       └── [Sys(8), Q1(4), A1(4)] -> (P1, P2, P3, P4 | ref = 0, t = 1)
  池账本: 树缓存 4 页 | 空闲 6 页

[Step 2] 请求 R2 到达: Prompt = [Sys(8), Q2(4)] (准备进入 Decode)
  1. match_prefix 沿 Root 匹配公共前缀 [Sys(8)] (命中 2 页: P1, P2)
  2. 触发边分裂 (Edge Split): 在偏移 8 处将原节点拆分为父子节点:
     (Root)
        └── [Sys(8)] -> (P1, P2 | ref = 1, t = 2)    <-- R2 调用 inc_lock_ref 锁定父节点！
               └── [Q1(4), A1(4)] -> (P3, P4 | ref = 0, t = 1)
  3. R2 仅需为未命中后缀 Q2(4) 分配 1 页 (P5) 做后缀 Prefill，Decode 再生 1 页 (P6)。
  池账本: 树缓存 4 页 (P1..P4) + R2 在飞私有 2 页 (P5, P6) | 空闲 4 页

[Step 3] R2 仍在 Decode (锁定 [Sys(8)], ref = 1) 时，新请求 R3 到达需要 5 页空闲块！
  1. 空闲仅 4 页 < 5 页 -> pool.allocate(5) 回调 cache.evict(1)
  2. 扫描所有 ref == 0 的叶子节点:
     - [Sys(8)] ref = 1 (被 R2 锁定，禁止淘汰！)
     - 叶子 [Q1(4), A1(4)] ref = 0, t = 1 (未锁定，LRU 最旧，选中淘汰)
  3. 摘除该叶子并释放 P3, P4 回空闲列表 (释放 2 页 >= 1 页):
     (Root)
        └── [Sys(8)] -> (P1, P2 | ref = 1, t = 2)
  池账本: 空闲 4 + 2 = 6 页 -> 成功满足 R3 的 5 页分配！
```

当被淘汰叶子的父节点因此失去所有子节点且自身 `ref_count == 0` 时，该父节点会立刻成为新叶子并递归纳入下一轮 LRU 淘汰候选队列。

#### 缓存感知调度（Cache-Aware Scheduling）对抗缓存颠簸

设 GPU 缓存池仅够同时驻留 1 份长系统前缀（$A$ 或 $B$），等待队列按到达顺序排着 `[Req_A1, Req_B1, Req_A2, Req_B2]`：
- **传统 FCFS 调度**：依次执行 `A1`（缓存 $A$）→ `B1`（驱逐 $A$，缓存 $B$）→ `A2`（驱逐 $B$，重算 $A$）→ `B2`（驱逐 $A$，重算 $B$）。**命中率 $= 0\%$**，即典型的**缓存颠簸**（Cache Thrashing）。
- **Cache-Aware 调度**：调度器在每轮计算等待队列所有请求在当前 RadixTree 上的最长匹配长度 `matched_tokens`，按匹配长度降序优先调度。`A1` 执行后，`A2` 匹配长度为 $|A| > 0$ 而 `B1, B2` 为 $0$，于是调度器提拔 `A2` 紧随 `A1` 执行（$A$ 簇命中率 **$100\%$**），待 $A$ 簇消化完毕后再连续处理 `B1, B2`。在生产部署中，通常叠加**饥饿老化阈值**（Aging / Starvation Cap），确保冷门前缀请求在等待超时后强制晋升，在单机局部性近似保证与公平性之间取得平衡。

### 3.3 压缩有限状态机（Compressed FSM）与 Jump-Forward 步数推导

对 JSON Schema、正则表达式或 CFG 受限解码，传统方案（如 Outlines）提前将语法编译为有限状态机（FSM），每步 Decode 查询当前状态合法 Token 集合并置非法 Logits 为 $-\infty$。SGLang 指出，结构化输出中存在大量**出度严格为 $1$ 的确定性状态链**（**奇异转移链**，Singular Transition Chains），其后继字符与模型概率分布无关。

SGLang 在编译期将连续的单一转移边压缩合并为一条多字符**跳转边**（Jump-Forward Edge）。以 JSON Schema `{"name": "<string>", "role": "<enum: admin|user>", "id": <int>}` 为例：

```text
【传统逐 Token 掩码解码 (Outlines)】 — 逐字符/Token 串行执行 Forward:
  Step 1:'{' -> Step 2:'"' -> Step 3:'name' -> Step 4:'": "'
  Step 5..8: 自由生成 Alice (4 步)
  Step 9:'", "' -> Step 10:'role' -> Step 11:'": "' -> Step 12: 选择 admin (1 步)
  Step 13:'", "' -> Step 14:'id' -> Step 15:'": ' -> Step 16..17: 自由生成 42 (2 步) -> Step 18:'}'
  ──▶ 总计 ~18 次串行前向传播（> 60% 消耗在毫无悬念的固定语法骨架上）

【SGLang Compressed FSM (Jump-Forward)】 — 合并出度 = 1 的奇异转移链:
  [Jump 1] 一次性 Prefill 追加 `{"name": "`
     ▼
  [Free Decode] 自由采样 `Alice`（遇 `"` 停）
     ▼
  [Jump 2] 一次性 Prefill 追加 `", "role": "`
     ▼
  [Choice Decode] 在 {admin, user} 间采样 `admin`
     ▼
  [Jump 3] 一次性 Prefill 追加 `", "id": `
     ▼
  [Free Decode] 自由采样 `42`（遇 `}` 结束）
  ──▶ 确定性语法链合并为 3 次批量追加前向，串行 Decode 步数骤降 40%–50%！
```

<div class="formula-card">

<div class="box-label">核心推导 3 · Compressed FSM 前向步数缩减比例</div>

设完整结构化输出共 $L_{\text{out}}$ 个 Token，其中占比 $\rho \in (0, 1)$ 的 Token 位于出度恒为 $1$ 的确定性语法骨架中，其余占比 $1 - \rho$ 为自由生成或分支选择 Token。设压缩后每条奇异跳转边平均包含 $m \ge 1$ 个 Token：

1. 自由生成与多分支选择仍需逐 Token 解码，占 $(1 - \rho) L_{\text{out}}$ 步；
2. 确定性骨架共 $\rho L_{\text{out}}$ 个 Token，被压缩为 $\frac{\rho L_{\text{out}}}{m}$ 条跳转边，每条边由 $m$ 次串行 Decode 压缩为 **1 次批量追加前向**（一次性补齐对应 KV Cache）；
3. 合并两项得总前向步数与净缩减率：

$$N_{\text{steps}}^{\text{FSM}} = (1 - \rho) L_{\text{out}} + \frac{\rho}{m} L_{\text{out}} = \left(1 - \rho \left(1 - \frac{1}{m}\right)\right) L_{\text{out}}$$

$$\text{步数缩减率} = 1 - \frac{N_{\text{steps}}^{\text{FSM}}}{L_{\text{out}}} = \rho \left(1 - \frac{1}{m}\right)$$

当 Schema 字段较密时（例如 $\rho = 0.55, m = 5$），$N_{\text{steps}}^{\text{FSM}} = (1 - 0.55 \times 0.8) L_{\text{out}} = 0.56\, L_{\text{out}}$，直接消除 **$44\%$ 的内存带宽受限前向步**。

</div>

<div class="intuition-box">

<div class="box-label">工程细节 · BPE / SentencePiece 分词边界重对齐（Re-tokenization）</div>

在子词分词器下，模型自然生成的 Token 边界常跨过语法分隔符与文本内容粘连——例如模型可能将自由文本结尾与双引号合并为单个 Token `Alice"`，或者将标点与空格合并为 `", `。若 Jump-Forward 简单地把独立分词后的跳转串直接拼接到前序 Token ID 序列后，得到的 Token ID 串会偏离原始文本的标准 BPE 分词结果，破坏条件概率分布并引发输出退化。

SGLang 在执行跳转前会检测**前序尾部 Token 与待注入跳转字符串之间是否存在跨边界子词合并**（Tokenization Boundary Misalignment）：一旦命中边界粘连风险，运行时回退受影响的末尾字符/Token，将其与待注入跳转字符串拼合后重新调用标准 Tokenizer 编码，再一并追加前向计算 KV，从而在零精度损失前提下完成跳步。

</div>

### 3.4 NeurIPS '24 核心实证评估结果

在 LLaMA-7B / 70B、Mixtral-8x7B（MoE）与 LLaVA-v1.5-7B（多模态）上，覆盖 MMLU 5-shot、HellaSwag、Tree-of-Thought 24 点、并行文档摘要、JSON Schema 解码、多轮对话、RAG 与 ReAct Agent 基准，SGLang 对比 vLLM (v0.2)、Guidance、LMQL 与 Outlines 的实测结论如下：

| 评估维度 | 关键对比结果 | 性能来源 |
| :--- | :--- | :--- |
| **复合 LMP 端到端吞吐** | 相比 vLLM (v0.2) 与 Guidance 提升 **$1.5\times$–$6.4\times$** | RadixAttention 消除重复 Prefill + 异步流式前端释放多分支批并发 |
| **结构化 JSON 解码** | 相比 Outlines / vLLM+FSM 跳过 **$30\%$–$50\%$** 前向步，提速 **$1.6\times$–$2.3\times$** | Compressed FSM Jump-Forward 合并奇异转移链，准确率与无损基线一致 |
| **Cache-Aware 调度消融** | 混合前缀负载下命中率从 **$< 20\%$** 跃升至 **$75\%$–$95\%+$**，完成时间缩短 **$> 2\times$** | 按最长匹配前缀聚簇消除缓存颠簸，辅以防饿死老化机制 |
| **运行时 CPU 开销** | 高并发 LLaMA-70B 下树操作开销占总推理时间 **$< 1\%$** | 压缩基数树边匹配复杂度低，树共享节省的 HBM 进一步放大批大小 |

---

## 四、双引擎技术范式对照与课程体系演进脉络

| 对比维度 | PagedAttention / vLLM (`arXiv:2309.06180`) | SGLang (`arXiv:2312.07104`) |
| :--- | :--- | :--- |
| **核心范式** | **OS 虚拟内存分页**：将变长 KV Cache 抽象为固定尺寸非连续物理块 | **前端语言与运行时协同设计**：将多步、有状态、受约束的 LMP 提升为一等执行对象 |
| **瞄准的系统瓶颈** | 连续预分配造成的内部碎片、保留槽位与外部碎片（$61.8\%$–$79.6\%$ 显存浪费） | 无状态边界引发的跨轮/跨分支 Prefill 重算，以及受限解码的确定性语法空转 |
| **KV 共享与复用** | 请求组内显式拓扑共享（Parallel Sampling / Beam Search）+ 块级 Copy-on-Write | **RadixAttention** 全局压缩基数树，统一跨请求与跨分支复用，配合引用计数锁页与 LRU 驱逐 |
| **调度与解码优化** | FCFS + Sequence Group All-or-Nothing 抢占（Swapping vs Recomputation） | **Cache-Aware Scheduling**（抗颠簸聚簇）+ **Compressed FSM**（Jump-Forward）+ 异步流式前端 |
| **标志性实测收益** | 显存浪费 **$< 4\%$**，吞吐提升 **$2\times$–$4\times$**（峰值 $22\times$） | 端到端吞吐最高提升 **$6.4\times$**，JSON 解码提速 **$1.6\times$–$2.3\times$** |

<div class="takeaway">

**系统架构收敛结论**：vLLM 与 SGLang 并非互斥竞争品，而是现代推理栈上下耦合的两层基石——**PagedAttention 解决了“单卡 HBM 如何装下更多并发请求”的容量利用率问题，RadixAttention 与 Compressed FSM 解决了“跨请求与结构化输出如何少做无用计算”的算力与带宽复用问题**。今天的主流生产引擎（vLLM V1 与 SGLang）均已同时吸收分页池、自动前缀树与语法跳步编译。

</div>

### 课程全栈演进桥梁

- **承上（多卡并行）**：[Lecture 02](../lec02-parallelism/) 解决了多卡 TP / DP / SP 切分；本讲单机引擎机制直接运行在每个 TP 副本内部。
- **批处理与 PD 分离**：[Lecture 05](../lec05-batching/) 回溯 Orca 迭代级调度与 Clipper 自适应批；[Lecture 06](../lec06-disaggregation/)（DistServe / Sarathi-Serve / NVIDIA Dynamo）进一步剖析混合批内 Prefill 阻塞 Decode 的干扰问题，引入 Chunked Prefill 与 Prefill–Decode 分离。
- **生产级演进、分层缓存与高效内核**：[Lecture 08](../lec08-sglang-guest/)（Ying Sheng / RadixArk）详解 SGLang 的零开销异步重叠调度器与 DP Attention + EP；[Lecture 09](../lec09-context-management/)（Mooncake / CacheGen / Strata）解决 RadixTree 超出单卡 HBM 向 DRAM/SSD 扩展时的分层 I/O 碎片；[Lecture 10](../lec10-efficient-attention/)（FlashAttention 1–4 / FlashInfer）提供面向 Paged KV 与共享前缀树的模板化高性能融合内核；[Lecture 18](../lec18-multitenancy/)（LithOS / Prism `kvcached`）则将显存虚拟化推广至多租户共享池。

---

## 五、CS349D-MiniEngine Milestone 2 & 3 源码工程直连

Lecture 3 两篇论文直接对应课程实战仓库 `CS349D-miniengine` 的 [Milestone 2](../milestone2-paged-kv/) 与 [Milestone 3](../milestone3-chunked-radix/)。对照 `miniengine/` 真实源码，以下核心约束与不变量决定了实现能否在 L4 GPU 评测中稳定过关。

### 5.1 Milestone 2：`miniengine/kv_memory_pool.py` 的三大工程约束

Milestone 2 将 Milestone 1 中每步调用 `torch.cat` 动态拼接的 KV Cache 替换为固定预分配显存池 `KVMemoryPool`（推荐启动配置：`--mode paged --mem-fraction-static 0.85 --page-size 32 --attention-backend flashinfer --torch-compile --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32`；注：默认后端 `flashinfer` 支持任意页大小包括 `16`/`32`，而标准 `flash_attn` 2.x 后端通常要求 `page_size % 256 == 0`，故 CLI 默认参数为 `256`）。

1. **页主序布局（Page-Major Layout）与 CUDA Graph 指针不变性**：
   `KVMemoryPool.__init__` 为每一层一次性预分配形状恒定的张量：
   ```python
   shape = (num_pages, page_size, num_kv_heads, head_dim)
   self.k_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
   self.v_caches = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
   ```
   该排布满足两项硬约束：（1）与 `flashinfer` 以及 `flash_attn_varlen_func` / `flash_attn_with_kvcache` 的 `block_table` 接口原生对齐，算子边界**零 `reshape`、零 `transpose`**；（2）池对象在整个生命周期内永不扩容或重分配，满足 **CUDA Graph 捕获对底层显存虚拟地址必须永恒不变的刚性前提**。
2. **扁平化槽位直写**（`slot_mapping`）：将前两维展平 `view(-1, num_kv_heads, head_dim)` 后，每个 Token 通过 `slot_idx = page_idx * page_size + offset` 直接定位全局槽位，经 `index_copy_` 一步完成新 K/V 原地写入。
3. **`SCRATCH_PAGE = 0` 保留页**：构造函数仅将 `list(range(1, num_pages))` 放入空闲列表 `self._free`，第 0 页永久保留不向外分配，专作 CUDA Graph 桶填充槽位的垃圾写入汇聚点（Sink）。

<div class="intuition-box">

<div class="box-label">工程避坑 · 为什么去掉 SCRATCH_PAGE = 0 会触发 CUDA Graph 静默精度灾难？</div>

CUDA Graph 只能按离散桶大小（如 `1, 2, 4, 8, 16, 32`）静态录制计算图。当线上实际活跃 Decode 请求数为 `11` 时，引擎必须把输入补齐到 `B = 16` 并回放 `B = 16` 的录制图——此时多出的 `5` 个 Padding 槽位依然会完整执行 Attention 前的投影与 `index_copy_` 写 KV 池操作！

若将 Padding 槽位的 `slot_mapping` 指向页 `0`，而页 `0` 恰好已分配给某条真实请求，这 `5` 个无效槽位产生的垃圾 K/V 向量就会**静默覆写该真实请求第 0 页的历史 KV 状态**——不报任何 CUDA 异常，却让长文本输出突然胡言乱语。将第 0 页永久隔离为 `SCRATCH_PAGE = 0`（并让各 Padding 槽位写入第 0 页内不同偏移），是生产引擎保障 CUDA Graph 正确性的标准防御模式。

</div>

### 5.2 Milestone 3：`miniengine/radix_cache.py` 四大不变量与 Chunked Prefill / Retraction

Milestone 3 在 `KVMemoryPool` 之上叠加两项正交优化：**Part A Chunked Prefill**（`--prefill-chunk-size N` 封顶单步 Prefill Token 预算，使激活显存随 chunk 大小而非超长 prompt 线性增长，杜绝大并发长输入 OOM）与 **Part B Radix Prefix Cache**（支持 `--disable-radix-cache` 对照，`bench_cache.py` 要求 `shared` 负载吞吐与 TTFT 至少 **$2\times$** 改进，`multiturn` 负载跨轮汇总至少 **$50\%$** 改进）。实现 `radix_cache.py` 时必须严守四大不变量：

1. **严格页对齐匹配**（Page-Aligned Matching）：`RadixNode` 强制要求 `len(key) % page_size == 0` 且 `len(pages) == len(key) // page_size`。`match_prefix` 绝不能返回半页命中（如 `page_size = 32` 匹配了 45 个 Token 时，只能截断返回 32 个 Token 与 1 页），否则当前请求向半满尾页追加第 46 个 Token 会与原缓存或并发请求产生写冲突并破坏分页注意力元数据。
2. **锁页引用计数**（`inc_lock_ref` / `dec_lock_ref`）：`RadixNode.ref_count` 记录“当前子树中被在飞请求锁定的路径数”。请求经 `match_prefix` 拿到 `last_node` 进入运行态时，立即沿 `parent` 指针向上直至 `root` 全部 `+1`；退出（完成、取消或被 Retraction 抢占）时沿路 `-1` 并刷新 `last_access = time.monotonic()`。
3. **分配期按需驱逐与页账本守恒**：树持有的物理页**绝不能同时存在于 `KVMemoryPool._free` 中**，全局每时每刻必须满足守恒式：
   $$\text{num\_pages} - 1 = |\text{\_free}| + |\text{in\_flight\_private\_pages}| + \text{num\_cached\_pages}$$
   仅当 `KVMemoryPool.allocate(n)` 发现 `len(self._free) < n` 时，才回调 `cache.evict(n - len(self._free))`，从 `ref_count == 0` 的未锁定叶子节点按 `last_access` 从旧到新回收物理页归还 `_free`。
4. **Chunked Prefill 与 Decode OOM 抢占（Bonus Retraction）**：即使启用了 Chunked Prefill 控制激活峰值，高并发 Decode 持续生长仍可能令所有树节点全部被锁（`num_evictable_pages() == 0`）且空闲页归零。实现 **Retraction** 时需选取受害请求（如最新到达或剩余工作量最大的请求），**只释放其尚未归树的私有 KV 页回 `_free`**，对已借用的共享前缀路径调用 `dec_lock_ref`（切忌直接释放共享页！），把已生成 Token 拼接回 `prompt_tokens` 并重置 `num_prefilled_tokens = 0` 重新放回等待队列。

{% details Milestone 2 & 3 源码实战深度拆解：五大高频 Bug 陷阱与排查清单 %}

实现 `kv_memory_pool.py`（M2）与 `radix_cache.py`（M3）时，以下五个隐蔽 Bug 出现频率最高：

1. **Bug 1：节点边分裂（Node Split）遗漏同步切分 `pages` 或继承 `ref_count`**
   - 当插入或匹配需在节点 `child` 的第 $k$ 个页边界（`split_idx = k * page_size`）拆分为父节点 `new_mid` 与子节点 `child` 时：
     - `new_mid.key = child.key[:split_idx]`，`new_mid.pages = child.pages[:k]`；
     - `child.key = child.key[split_idx:]`，`child.pages = child.pages[k:]`；
     - **致命细节**：`new_mid.ref_count` 必须直接继承原 `child.ref_count`（此前锁定 `child` 或其后代的所有在飞请求现在必然经过 `new_mid`），且 `new_mid.last_access = child.last_access`，再将 `new_mid` 挂回原 `parent.children` 替代 `child` 并置 `child.parent = new_mid`。
2. **Bug 2：并发插入同一前缀导致重复物理页永久泄漏（`redundant_pages` 未释放）**
   - 当请求 $R_1, R_2$ 几乎同时未命中某长前缀、各自算完相同 KV 页并先后调用 `insert_and_return(tokens, pages)` 时，后到达的 $R_2$ 会发现前缀节点已在树中。**绝不能用 $R_2$ 的新页覆盖树上旧页**（旧页可能正被其他在飞请求锁定），必须保留树上已有页，将 $R_2$ 多余的页收集进 `redundant_pages` 返回给调用方并立刻执行 `pool.free(redundant_pages)`。
3. **Bug 3：非整页尾部 Token 直接入树破坏页对齐不变量**
   - 若请求完成时总长 $100$ Token（`page_size = 32`），共占 4 页（前 3 页满 96 Token，第 4 页仅 4 Token）。若把全部 100 Token 与 4 页直接入树，后续前 96 Token 相同但第 97 个 Token 不同的请求复用或分裂第 4 页时会发生语义错乱。正确做法：**仅将前 `aligned_len = (len(tokens) // page_size) * page_size` 个整页（96 Token / 3 页）插入 `RadixCache`**，未写满尾页直接 `pool.free([tail_page])` 归还空闲池。
4. **Bug 4：驱逐时误删锁定父节点，或遗漏级联叶子入堆造成僵尸页**
   - 驱逐必须**自底向上从叶子开始**：用最小堆按 `last_access` 维护当前所有 `len(node.children) == 0` 且 `node.ref_count == 0` 的非根叶子；每淘汰一个叶子并将其从 `parent.children` 移除后，若 `len(parent.children) == 0` 且 `parent is not root` 且 `parent.ref_count == 0`，必须立即将 `parent` 压入候选堆，否则父节点将成为永久不可回收的孤儿节点。
5. **Bug 5：Retraction 或客户端断连取消时漏调 `dec_lock_ref`**
   - 凡经 `match_prefix` 获取 `last_node` 并执行过 `inc_lock_ref` 的请求，无论正常完成、HTTP 断连取消还是 Decode 阶段被 Retraction 抢占，**全部退出路径必须成对调用一次 `dec_lock_ref`**。漏调一次就会令该路径 `ref_count` 永久 $\ge 1$，造成不可逆的慢性显存泄漏。

{% enddetails %}

---

## 六、深度推导与工程自测题

{% details 思考题 1：L4 单卡 PagedAttention 显存预算精算、页大小权衡与 SCRATCH_PAGE = 0 故障分析 %}

**题目**：在单张 24 GiB NVIDIA L4 GPU（CS349D-MiniEngine 官方评测卡）上运行 BF16 精度 `Qwen/Qwen3-8B`（权重占 $16.0\text{ GiB}$，设置 `--mem-fraction-static 0.85`，模型参数 $L = 36, H_{\text{kv}} = 8, d_h = 128$）。

1. 计算单个 Token 的全层 KV Cache 字节数，以及 `KVMemoryPool` 减去权重后的静态 KV 预算与总槽位上限（`--mem-fraction-static 0.85` 涵盖权重与静态 KV 池）。
2. 分别计算 `--page-size 16` 与 `--page-size 64` 时的总页数 `num_pages` 与实际可用页数（扣除 `SCRATCH_PAGE = 0`）。
3. 若线上对话平均总长为 $\bar{S} = 320$ Token，分别计算两种页大小下的期望尾块浪费率、单请求平均实际占槽数与单卡理论最大并发请求数。若取消 `SCRATCH_PAGE = 0` 将第 0 页也放入 `_free`，启用 `--cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16` 会出现何种具体故障？

**参考解析**：

1. **单 Token KV 体积与池预算**：
   - 单 Token 全层 KV 字节数：
     $$c_{\text{kv}} = 2 \times L \times H_{\text{kv}} \times d_h \times 2\text{ B} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB}$$
   - L4 静态显存上限为 $24\text{ GiB} \times 0.85 = 20.4\text{ GiB}$，扣除权重 $16.0\text{ GiB}$ 后，KV 池预算为：
     $$\text{Budget}_{\text{KV}} = 4.4\text{ GiB} = 4.4 \times 1024 \times 1024\text{ KiB} \approx 4{,}613{,}734\text{ KiB}$$
   - 理论可容纳总 Token 槽位上限：$\lfloor 4{,}613{,}734 / 144 \rfloor = 32{,}039\text{ tokens}$。

2. **总页数与可用页数**：
   - `page_size = 16`：`num_pages` $= \lfloor 32{,}039 / 16 \rfloor = 2{,}002$ 页；扣除 `SCRATCH_PAGE = 0` 后**可用 $2{,}001$ 页**（可存 $32{,}016$ Token）。
   - `page_size = 64`：`num_pages` $= \lfloor 32{,}039 / 64 \rfloor = 500$ 页；扣除 `SCRATCH_PAGE = 0` 后**可用 $499$ 页**（可存 $31{,}936$ Token）。

3. **碎片率、最大并发与故障机理**：
   - **`page_size = 16`**：$\mathbb{E}[U] = (16 - 1)/2 = 7.5$ Token，浪费率 $W_{16} = \frac{7.5}{320 + 7.5} = \mathbf{2.29\%}$；每请求平均占 $327.5$ 槽，理论最大并发 $\lfloor 32{,}016 / 327.5 \rfloor = \mathbf{97}$ **并发请求**。
   - **`page_size = 64`**：$\mathbb{E}[U] = (64 - 1)/2 = 31.5$ Token，浪费率 $W_{64} = \frac{31.5}{320 + 31.5} = \mathbf{8.96\%}$；每请求平均占 $351.5$ 槽，理论最大并发 $\lfloor 31{,}936 / 351.5 \rfloor = \mathbf{90}$ **并发请求**（并发上限下降 $7.2\%$，且 RadixCache 匹配对齐粒度变粗为 64 Token）。
   - **取消 `SCRATCH_PAGE = 0` 的故障**：当实际活跃批大小 $b = 9$ 时，引擎向上对齐回放 `B = 16` 的 CUDA Graph，多出的 $7$ 个 Padding 槽位仍会执行写 KV 内核。若其 `slot_mapping` 指向已借给正常请求 $R_{\text{victim}}$ 的第 0 页，这 $7$ 个无效线程将直接用垃圾浮点数据覆写 $R_{\text{victim}}$ 的真实历史 K/V，造成无报错的静默输出崩溃。

{% enddetails %}

{% details 思考题 2：vLLM 抢占策略拐点——小块 Swapping 为何会败给 Recomputation？ %}

**题目**：在单卡 A100（80 GB，PCIe Gen4 ×16 双向实测极限带宽 $B_{\text{PCIe}}^{\max} = 24\text{ GB/s}$，FP16 有效算力 $F_{\text{eff}} = 160\text{ TFLOPS}$，有效 HBM 带宽 $1.5\text{ TB/s}$）上部署 FP16 精度、无 GQA 的 **LLaMA-13B**（$P = 13\times 10^9, L = 40, d = 5120$）。显存耗尽时调度器需抢占一条当前总长 $S = 1024$ Token 的请求并稍后恢复。

1. 计算该请求全部 KV Cache 的字节体积。
2. 设 `block_size = 4` 下由于小块分散拷贝导致有效 PCIe 带宽退化为 $B_{\text{PCIe}}(4) = 2.5\text{ GB/s}$，而聚合优化的 `block_size = 64` 下达到 $B_{\text{PCIe}}(64) = 20\text{ GB/s}$。分别计算两种块大小下执行一次完整 Swapping（换出 + 换回）的耗时。
3. 估算对该 $S = 1024$ 序列执行一次 Recomputation（单请求独立重新 Prefill，计入读取 $26\text{ GB}$ 权重的 HBM 延迟）的总耗时，并判断两种块大小下各自的胜出策略。

**参考解析**：

1. **LLaMA-13B 单请求 KV 体积**（$S = 1024$）：
   - 单 Token 全层 KV：$c_{\text{kv}} = 2 \times 40 \times 5120 \times 2\text{ B} = 819{,}200\text{ B} = 800\text{ KiB}$。
   - $S = 1024$ 总 KV 体积：$V_{\text{kv}} = 1024 \times 819{,}200\text{ B} = 838{,}860{,}800\text{ B} \approx \mathbf{0.839\text{ GB}}$。

2. **Swapping 双向传输延迟**：
   - D2H + H2D 总传输字节量 $= 2 \times 0.839\text{ GB} = 1.678\text{ GB}$。
   - **`block_size = 4`**（$2.5\text{ GB/s}$）：$T_{\text{swap}}(4) = \frac{1.678}{2.5} \approx \mathbf{671\text{ ms}}$。
   - **`block_size = 64`**（$20\text{ GB/s}$）：$T_{\text{swap}}(64) = \frac{1.678}{20} \approx \mathbf{84\text{ ms}}$。

3. **Recomputation 恢复延迟与决策拐点**：
   - 线性计算量：$2 \times 13\times 10^9 \times 1024 = 2.662\times 10^{13}\text{ FLOPs}$（因果 Attention 项 $2 \times 40 \times 5120 \times 1024^2 \approx 4.29\times 10^{11}\text{ FLOPs}$，占比不足 $1.6\%$）。
   - 在 $160\text{ TFLOPS}$ 下纯计算耗时 $\approx \frac{2.705\times 10^{13}}{1.6\times 10^{14}} \approx 169\text{ ms}$；读取 $26\text{ GB}$ 权重耗时 $26 / 1500 \approx 17.3\text{ ms}$（与计算部分重叠，单请求总计约 **$170$–$186\text{ ms}$**；若与其他请求合批重算，权重开销分摊后更低）。
   - **胜出结论**：在 `block_size = 4` 下，Swapping（$671\text{ ms}$）远慢于 Recomputation（约 $180\text{ ms}$），**Recomputation 胜出近 $3.7\times$**；而 `block_size = 64` 打满 PCIe 带宽后，Swapping（$84\text{ ms}$）反超 Recomputation 约 **$2.1\times$**，与 vLLM SOSP '23 论文图 16 实测趋势完全吻合。

{% enddetails %}

{% details 思考题 3：SGLang RadixCache 账本推演与 Compressed FSM 步数压缩测算 %}

**题目**：考虑结合 `RadixCache`（`page_size = 16`）与 `Compressed FSM` 的服务引擎。

1. 设 `KVMemoryPool` 共有 $100$ 个可用页（已扣除 `SCRATCH_PAGE = 0`）。当前树中仅存一条已完成序列 `[A(32 tokens), B(48 tokens)]`（`ref_count = 0`，`last_access = 10`）。随后并发到达两个请求：
   - $R_1$ 前缀匹配 `[A(32)]` 后分叉生成 `C(32 tokens)`，处于 Decode 阶段锁定该路径；
   - $R_2$ 同样匹配 `[A(32)]`，新分配 `D(16 tokens)` 并继续生成。
   给出此时树的拓扑结构、各节点 `ref_count`、池剩余空闲页数以及 `num_evictable_pages()`；若此时新请求 $R_3$ 到达并申请 $92$ 页，系统能否满足？若申请 $95$ 页或 $96$ 页，分别触发何种机制？
2. 某结构化抽取接口要求输出固定 JSON Schema：`{"entity": "<str>", "type": "<PER|ORG|LOC>", "confidence": 0.<2digits>}`。设完整输出共 $28$ 个 Token，其中确定性语法骨架（键名、引号、冒号、逗号、前缀 `0.`、末尾 `}`）共占 $18$ 个 Token，分布在 $4$ 条压缩奇异跳转边中。计算启用 Compressed FSM 后的总前向步数与步数压缩率。

**参考解析**：

1. **`RadixCache` 拓扑、引用计数与页账本推演**：
   - 初始序列 `[A(32), B(48)]` 共占 $32/16 + 48/16 = 2 + 3 = 5$ 页（`P1..P5`）。
   - $R_1, R_2$ 到达后在 `A(32)` 处发生边分裂，拓扑与账本如下：
     - 父节点 `A(32)`：占 $2$ 页（`P1, P2`），同时被 $R_1, R_2$ 调用 `inc_lock_ref` 锁定，**`ref_count = 2`**；
     - 子叶子 `B(48)`（挂在 `A` 下）：占 $3$ 页（`P3, P4, P5`），无在飞请求锁定，**`ref_count = 0`**；
     - $R_1$ 在飞私有页 `C(32)`：占 $2$ 页（尚未归树）；
     - $R_2$ 在飞私有页 `D(16)`：占 $1$ 页（尚未归树）。
   - **账本核对**：树缓存 $5$ 页，在飞私有 $2 + 1 = 3$ 页，故池空闲 `_free = 100 - 5 - 3 = 92` **页**；树中仅叶子 `B(48)` 未锁定，故 **`num_evictable_pages() = 3`** 页。
   - **容量响应**：
     - $R_3$ 申请 $92$ 页：直接从 `_free` 分配，**无需驱逐**（`_free` 归零）；
     - $R_3$ 申请 $95$ 页：`_free` 缺口 $3$ 页，`pool.allocate(95)` 回调 `cache.evict(3)` 淘汰叶子 `B(48)` 释放 $3$ 页（$92 + 3 = 95$），成功满足；
     - $R_3$ 申请 $96$ 页：即使驱逐 `B(48)` 仍差 $1$ 页且 `num_evictable_pages() == 0`，系统必须**拒绝准入让 $R_3$ 排队等待**（若是在飞请求 $R_1 / R_2$ 继续增长耗尽空闲页，则触发 **Retraction**）。

2. **Compressed FSM 步数压缩率测算**：
   - $L_{\text{out}} = 28$，确定性语法骨架 Token 数 $18$（$\rho = 18 / 28 \approx 64.3\%$），自由/选择 Token 数 $28 - 18 = 10$；
   - $4$ 条压缩奇异跳转边平均每边 $m = 18 / 4 = 4.5$ Token，每条边压缩为 $1$ 次 Jump-Forward 批量追加前向（共 $4$ 步）；
   - 总前向步数：
     $$N_{\text{steps}}^{\text{FSM}} = (28 - 18) + 4 = 14\text{ 步}$$
   - 步数压缩率 $= 1 - \frac{14}{28} = \mathbf{50\%}$，直接砍掉一半串行显存带宽受限的前向传播。

{% enddetails %}
