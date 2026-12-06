---
title: Lecture 05 精学指南：Roofline 瓶颈、Clipper 控制论与 Orca 迭代级调度
---

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">1. 硬件第一性原理</div>

Decode 阶段线性层算术强度 $I_{\text{linear}}(B) \approx B$，在 GPU Roofline 拐点 $B^* \approx 280\text{–}300$ 之前，增加批大小 $B$ 几乎不增加权重读取耗时，使吞吐近似线性扩展。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">2. Clipper 控制论 (NSDI '17)</div>

面向无状态预测模型的 **AIMD 自适应批上限**、**Delayed Batching** 时间窗、LRU 预测缓存、**Anytime Prediction** 慢节点截断与多臂老虎机模型选择。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">3. Orca 架构革命 (OSDI '22)</div>

将调度下沉至单步迭代（**Iteration-Level Scheduling**），配合 **Selective Batching**（展平 $[\sum L_i, d]$ 共享 GEMM + `Split/Merge` 隔离 Attention），实现最高 **36.9×** 吞吐跃升。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">4. Milestone 1 实战落地</div>

直接驱动 `CS349D-MiniEngine` Milestone 1：在 `engine.py` 实现 `batched_decode` 右填充掩码，在 `scheduler.py` 改写 `_step_batched()` 实现连续批处理。
</div>
</div>

---

## <span class="step-badge">Step 1</span> Context & Learning Map：L05 在全栈系统中的核心位置

在 Stanford CS349D 的 **模块 I（L01–L06）** 演进主线中，Lecture 02 解决了“单请求多卡如何切分（TP / PP / SP）”，Lecture 03 解决了“变长 KV Cache 物理显存如何零碎片管理（PagedAttention / RadixAttention）”，而 **Lecture 05（Batching）** 回答的是推理引擎最核心的**时间维度调度问题**：

> **在GPU算力与HBM带宽极度失衡、用户请求到达时间与输出长度高度随机的条件下，运行时调度器应当如何组织计算批次，才能同时最大化硬件吞吐并死守延迟 SLO？**

本讲的两篇必读论文构成了一条严密的因果演进链：
- **Clipper（NSDI 2017）** 确立了“**SLO 约束下的闭环自适应批处理**”范式，但它的控制律建立在“单步无状态前向传播”前提上；
- **Orca（OSDI 2022）** 揭示了该前提在自回归 Transformer 上的彻底崩塌，通过“**迭代级调度 + 选择性批处理**”奠定了现代一切 LLM 引擎（vLLM、SGLang、TensorRT-LLM、MiniEngine）的调度骨架；
- **向后衔接**：Orca 遗留的“混合完整 Prefill 造成 Decode 停顿”问题直接引出 **Lecture 06（Sarathi-Serve Chunked Prefill 与 DistServe / Dynamo PD 物理分离）**，而它的工程最小闭环就是你将亲手实现的 **Milestone 1（`milestone1-batching/`）**。

---

## <span class="step-badge">Step 2</span> 硬件级数学推导：Roofline 拐点 $B^* \approx 280\text{–}300$ 与静态批处理气泡

### 2.1 为什么 Decoder-Only Linear 层在 $B^* \approx 280\text{–}300$ 前近似线性扩展？

以 **NVIDIA H100 SXM**（BF16 Tensor Core 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）运行一个参数量为 $P$、采用 BF16（$b_w = 2\text{ Bytes/param}$）存储权重的稠密 Decoder-Only Transformer（如 Llama / Qwen3 系列）为例。

在 **Decode 阶段**，每条活跃请求每步仅输入 $1$ 个新生成的 token，当批大小为 $B$ 时，该步送入所有线性层（`QKV` 投影、`O` 投影以及 `MLP` 的 `gate/up/down` 投影）的输入矩阵形状等效为 $[B,\; d_{\text{model}}]$：

1. **线性层总浮点计算量（FLOPs）**：
   每个权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 对 $B$ 个 token 执行一次矩阵乘 $X W$，产生 $2 \cdot B \cdot d_{\text{in}} d_{\text{out}}$ 次浮点运算（乘加各算 1 FLOP）。对全模型线性参数量 $P_{\text{lin}} \approx P$ 求和：

   $$\text{FLOPs}_{\text{linear}}(B) \approx 2 \cdot P \cdot B$$

2. **线性层总 HBM 访存量（Bytes）**：
   无论批大小 $B$ 是 $1$ 还是 $256$，只要批内激活矩阵远小于权重矩阵，权重只需从 HBM **读取一次**即可在片上 SRAM/寄存器中与整个 $B$ 行输入复用，访存量几乎恒定为：

   $$\text{Bytes}_{\text{weight}} = 2 \cdot P\text{ Bytes}$$

   （激活读写量 $O(B \cdot n_{\text{layers}} \cdot d_{\text{model}})$ 相对权重 $O(P)$ 低 2–3 个数量级，通常可忽略。）

3. **线性层算术强度与步时 Roofline 公式**：
   将两者相除，线性层的算术强度（Arithmetic Intensity）恰好等于批大小 $B$：

   $$I_{\text{linear}}(B) = \frac{\text{FLOPs}_{\text{linear}}(B)}{\text{Bytes}_{\text{weight}}} \approx \frac{2 P B}{2 P} = B\text{ FLOPs/Byte}$$

   对照 H100 SXM 的硬件屋顶线拐点（Ridge Point）：

   $$B^* = I_{\text{ridge}}^{\text{H100}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} = \frac{989 \times 10^{12}\text{ FLOPs/s}}{3.35 \times 10^{12}\text{ Bytes/s}} \approx \mathbf{295.2}\text{ FLOPs/Byte} \in [280, 300]$$

   根据 Roofline 模型，线性层的单步执行时间满足：

   $$T_{\text{linear}}(B) \approx \max\!\left(\frac{2P}{B_{\text{HBM}}},\; \frac{2PB}{F_{\text{peak}}}\right)$$

   - **当 $1 \le B < B^*$（访存带宽受限区）**：分母 $\frac{2P}{B_{\text{HBM}}}$ 为**与 $B$ 无关的常数**！将 $B$ 从 $1$ 扩大到 $128$ 时，线性层耗时几乎不变，而每步产出的 token 数扩大了 $128\times$，因此系统解码吞吐 $\Theta(B) = \frac{B}{T_{\text{linear}}(B)}$ **随着 $B$ 近似线性增长**；
   - **当 $B \ge B^* \approx 295$（计算受限区）**：$T_{\text{linear}}(B)$ 转为随 $B$ 线性增长，吞吐 $\Theta(B) \to \frac{F_{\text{peak}}}{2P}$ 彻底饱和，继续盲目扩大 $B$ 只会拉长单步延迟 TPOT 而不再带来算力收益。

<div markdown="1" class="formula-card">
<div class="box-label">高阶修正 · 长上下文下 Attention KV Cache 访存如何拉低实际拐点</div>

上述推导仅针对线性层；若计入 Attention 阶段每条请求需从 HBM 读取平均长度为 $\bar{L}$ 的历史 KV Cache（单 token 全层 KV 字节数为 $s_{\text{kv}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}}$），则整步前向的联合算术强度变为：

$$I_{\text{step}}(B, \bar{L}) \approx \frac{2 P B + 4 n_{\text{layers}} H_q d_h B \bar{L}}{2 P + B \cdot \bar{L} \cdot s_{\text{kv}}}$$

由于不同请求的 KV Cache **互不共享**，KV 读取量 $B \cdot \bar{L} \cdot s_{\text{kv}}$ 随 $B$ 线性膨胀（而 Attention 算术强度在 GQA 分组数 $g = H_q / H_{kv}$ 下有硬上限 $\approx 2 g\text{ FLOPs/Byte} \ll 295$）。当上下文长度与并发大到 $B \cdot \bar{L} \cdot s_{\text{kv}} \gtrsim 2P$ 时，GPU 带宽重新被 Attention KV 访存主导，线性层不再是唯一瓶颈。这正是为什么 **Orca 必须将线性层（可跨请求共享权重复用）与 Attention（跨请求不可复用）解耦拆开执行** 的硬件根源！
</div>

### 2.2 静态请求批处理（Naive Request Batching）的气泡浪费率推导

在传统请求级静态批处理中，调度器一次接纳 $B$ 条请求并锁定槽位直到**整批全部结束**。设第 $i$ 条请求的输出序列长度为 $L_i$，则该批必须持续运行 $L_{\max} = \max_{1 \le i \le B} L_i$ 步，消耗的总槽位-步数为 $B \cdot L_{\max}$，而实际产出的有效 token 总量为 $\sum_{i=1}^{B} L_i$，因此单批气泡浪费率为：

$$\text{Waste}_{\text{static}}(B) = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}, \qquad \mathbb{E}\!\left[\text{Waste}_{\text{static}}(B)\right] \approx 1 - \frac{\mathbb{E}[L]}{\mathbb{E}[\max_{1 \le i \le B} L_i]}$$

我们可以定量考察两种典型分布下的严重程度：
1. **均匀分布 $L_i \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}[1, L_{\text{cap}}]$**：
   此时 $\mathbb{E}[L] = \frac{L_{\text{cap}} + 1}{2} \approx \frac{1}{2}L_{\text{cap}}$，而最大顺序统计量的期望为 $\mathbb{E}[\max_i L_i] \approx \frac{B}{B+1} L_{\text{cap}}$，代入得：

   $$\mathbb{E}\!\left[\text{Waste}_{\text{static}}(B)\right] \approx 1 - \frac{B + 1}{2B} \xrightarrow{B \to \infty} \mathbf{50\%}$$

   即使在没有任何极端长尾的最均匀场景下，大并发静态批处理也天然白白浪费掉 **接近一半** 的显存带宽与计算槽位。
2. **生产真实重尾 / 双峰分布**：
   线上对话与代码生成往往混杂大量 30–80 token 的简短问答与少量 1024+ token 的长篇生成。只要一个 $B=16$ 或 $B=32$ 的批次中混入 **1 条** 长输出请求，整批的 $\max_i L_i$ 就会被瞬间拉高到长尾端，导致 $\mathbb{E}[L] / \mathbb{E}[\max L_i]$ 跌破 $0.15\text{–}0.25$，即 **75%–85% 的计算槽位在执行无效填充空转**！

---

## <span class="step-badge">Step 3</span> 图解对比：Static Request Batching vs Orca Iteration-Level Selective Batching

下面的时间线与算子数据流图直观对比了静态请求批处理与 Orca 的迭代级选择性批处理。假设系统最大并发槽位为 $3$，初始队列有 $R_1$（需生成 2 tokens）、$R_2$（需生成 5 tokens）、$R_3$（需生成 3 tokens），且在 $t=2$ 时刻有新请求 $R_4$（Prompt 含 4 tokens，需生成 2 tokens）到达。

```text
================================================================================
(A) Static Request-Level Batching (如 Triton + FasterTransformer)
================================================================================
Slot \ Iter │  t=1   │  t=2   │  t=3   │  t=4   │  t=5   │  t=6   │  t=7   │
────────────┼────────┼────────┼────────┼────────┼────────┼────────┼────────┤
Slot 0      │  R1_1  │ R1_EOS │ [BUBBLE│ [BUBBLE│ [BUBBLE│ R4_P.. │  R4_1  │
Slot 1      │  R2_1  │  R2_2  │  R2_3  │  R2_4  │ R2_EOS │  idle  │  idle  │
Slot 2      │  R3_1  │  R3_2  │ R3_EOS │ [BUBBLE│ [BUBBLE│  idle  │  idle  │
────────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
  痛点 1 (Early-Finish Bubble): R1(t=2)、R3(t=3) 结束后槽位被 [BUBBLE] 锁死到 t=5
  痛点 2 (Late-Join HoL Blocking): R4 在 t=2 到达，被迫干等至 t=6 才开始 Prefill!

================================================================================
(B) Orca Iteration-Level + Selective Batching
================================================================================
Slot \ Iter │  t=1   │  t=2   │  t=3 (R4 立即插入!) │  t=4   │  t=5   │
────────────┼────────┼────────┼──────────────────────┼────────┼────────┤
Slot 0      │  R1_1  │ R1_EOS │ R4_P(4tok) -> R4_1   │ R4_EOS │  ...   │
Slot 1      │  R2_1  │  R2_2  │        R2_3          │  R2_4  │ R2_EOS │
Slot 2      │  R3_1  │  R3_2  │       R3_EOS         │  [新请求立即补位] │
────────────┴────────┴────────┴──────────────────────┴────────┴────────┘

  [放大看 t=3 单次迭代内部的 Selective Batching 张量流]:
    输入拼接 (Flatten/Pack, 无任何 Padding!):
      R4 (Prefill, 4 tokens) ──┐
      R2 (Decode,  1 token)  ──┼──▶ X_flat: [4+1+1, d] = [6, d]
      R3 (Decode,  1 token)  ──┘
                                       │
                                       ▼  (1) Token-Wise 共享大 GEMM
                         [ LayerNorm + QKV Linear ] ──▶ Q,K,V: [6, d]
                                       │
                                       ▼  (2) Split 边界 (按 [4, 1, 1] 切分)
               ┌───────────────────────┼───────────────────────┐
               ▼                       ▼                       ▼
       Attn(R4: 4×4 Causal)    Attn(R2: 1×L2 KV)       Attn(R3: 1×L3 KV)
       写入 R4 4-tok KV        追加并读取 R2 KV         追加并读取 R3 KV
               │                       │                       │
               └───────────────────────┼───────────────────────┘
                                       ▼  (3) Merge 边界
                               [6, d] 紧凑输出张量
                                       │
                                       ▼  (4) Token-Wise 共享大 GEMM
                     [ Out Linear + LayerNorm + MLP ] ──▶ [6, d]
```

<div class="callout" markdown="1">
**工程洞察 · Selective Batching 如何兼顾 Tensor Parallelism 与现代融合内核的演进**

在 Orca 的分布式扩展中，展平张量 $[N_{\text{tok}}, d_{\text{model}}]$ 的维度结构天然兼容 Megatron-LM 式**张量并行（TP）**：所有 Rank 对展平后的 token 维 $N_{\text{tok}}$ 同步执行相同的列切分与 `AllReduce`，仅在 `Split` 后的 Attention 阶段各自按已切分的注意力头处理所属请求的 KV Cache。需要指出的是，Orca 原论文中 `Split` 与 `Merge` 隐含着物理切片拷贝与逐请求启动 Attention kernel 的开销；在并发 $B = 256$ 时会产生明显的 CPU kernel launch 瓶颈。现代引擎（如 `FlashAttention varlen` 与 `FlashInfer`，见 Lecture 10）通过传入累积偏移数组 `cu_seqlens` 与分页表 `block_table`，直接在单一融合 CUDA kernel 内部完成变长注意力计算，彻底消除了物理 `Split` / `Merge` 张量拷贝。
</div>

---

## <span class="step-badge">Step 4</span> Clipper AIMD 控制动力学 vs LLM 排队稳定性

### 4.1 Clipper AIMD 锯齿收敛与 Delayed Batching

Clipper 在面对固定输入形状的前馈网络（CNN / MLP / 集成树）时，执行耗时满足极稳定的仿射线性模型：$T_{\text{exec}}(b) \approx \alpha b + \beta$。在给定 SLO 预算 $T_{\text{SLO}}$ 与安全裕量 $T_{\text{margin}}$ 后，理论最优安全批上限为：

$$b^* = \left\lfloor \frac{T_{\text{SLO}} - T_{\text{margin}} - \beta}{\alpha} \right\rfloor$$

AIMD 控制器无需事先知道硬件参数 $(\alpha, \beta)$，其状态轨迹呈经典**锯齿形稳态振荡（Sawtooth Limit Cycle）**：
1. 当 $b_{\max} < b^*$ 时，每次迭代平稳加 1（$b_{\max} \leftarrow b_{\max} + 1$），以线性斜率攀升逼近 $b^*$；
2. 当越过 $b^*$ 或遭遇瞬时 OS/GC 延迟抖动使测量延迟超过 $T_{\text{SLO}} - T_{\text{margin}}$ 时，立即乘性减（如 $b_{\max} \leftarrow \lfloor 0.9 \, b_{\max} \rfloor$），在一个控制周期内把队列拉回低延迟安全域；
3. 当到达率不足以立刻填满 $b_{\max}$ 时，**Delayed Batching** 根据最老请求的到达时间计算剩余松弛窗口 $T_{\text{slack}} = T_{\text{SLO}} - T_{\text{exec}}(b) - \Delta_{\text{net}}$，仅在该极短窗口内等待后续请求汇聚，从而在低负载下防止凑批饥饿超时。

### 4.2 为什么 LLM 推理排队稳定性会击垮 Clipper AIMD？

将系统建模为排队系统（到达率 $\lambda$ req/s，集群总有效服务率 $\mu$ req/s），任何在线推理系统维持稳态的必要条件是：

$$\rho = \frac{\lambda}{\mu} < 1, \qquad N_{\text{active}} = \lambda \cdot \mathbb{E}[T_{\text{req}}] \quad (\text{Little's Law})$$

进一步考察 $M/G/1$ 队列的 **Pollaczek-Khinchine 期望排队等待时间公式**：

$$\mathbb{E}[W_q] = \frac{\lambda \cdot \mathbb{E}[S^2]}{2(1 - \rho)} = \frac{\rho}{1 - \rho} \cdot \frac{1 + C_S^2}{2} \cdot \mathbb{E}[S], \qquad C_S^2 = \frac{\text{Var}(S)}{(\mathbb{E}[S])^2}$$

其中 $S$ 为单次服务/批次调度占用时间，$C_S^2$ 为服务时间的平方变异系数。这一公式揭示了在 LLM 推理中直接套用 Clipper 式的静态/AIMD 请求级批处理的两大崩溃机理：

1. **非平稳执行耗时引发 AIMD 振荡坍塌**：
   在有状态 LLM 中，单步耗时不再只取决于批大小 $b$，而是取决于批内所有请求的历史 KV 总长度与是否包含 Prefill：

   $$T_{\text{iter}}\!\left(b, \{L_i\}, \mathcal{P}\right) \approx \beta + \alpha_{\text{lin}} \sum_{i \in \mathcal{P}} L_{\text{in},i} + \alpha_{\text{kv}} \sum_{i=1}^{b} L_{\text{ctx},i}$$

   即使在固定的批大小 $b$ 下，随着 Decode 推进，$\sum L_{\text{ctx},i}$ 不断攀升，或者某一步新插进来一条长 Prefill（$\sum L_{\text{in},i}$ 骤增），都会使 $T_{\text{iter}}$ 突然超时，触发 AIMD 误判硬件过载并大幅乘性削减 $b_{\max}$；而削减 $b_{\max}$ 又立刻导致 GPU 跌回访存受限低吞吐区，造成服务率 $\mu$ 暴跌。
2. **重尾方差 $C_S^2 \gg 1$ 放大 $M/G/1$ 排队雪崩**：
   在请求级批处理下，整批服务时间 $S \propto \max_{1 \le i \le b} L_i$ 不仅均值被拉大（降低了有效服务率 $\mu$，把 $\rho = \lambda / \mu$ 推向 $1$），而且极端长序列制造了巨大的服务时间方差 $C_S^2$。当到达率 $\lambda$ 稍有波动逼近系统极限时，Pollaczek-Khinchine 分母 $(1 - \rho) \to 0$ 与分子 $(1 + C_S^2)$ 叠加，导致 TTFT 排队延迟呈指数级爆炸。而 **Orca 迭代级连续批处理**通过消除无效占位显著提升了真实 $\mu$（压低 $\rho$），并把单次调度粒度解耦为均匀的 token 步，大幅压低了长短请求间的队头阻塞。

---

## <span class="step-badge">Step 5</span> 课程实战衔接：`CS349D-MiniEngine` Milestone 1 源码剖析

在 `upstream/miniengine/` 中，**Milestone 1 (`milestone1-batching/`)** 直接要求你将极简串行调度器改造成 Orca 风格连续批处理引擎，修改集中在三个核心文件：

### 5.1 Part A：`engine.py` 与 `model.py` 的 Right-Padded `batched_decode`

Milestone 1 暂未引入 `KVMemoryPool`（Milestone 2 才加入），各请求仍持有 PyTorch 默认分配器管理的独立连续 `kv_cache`（形状为 `(1, num_kv_heads, cache_len, head_dim)`）。当一批请求（如 `cache_lens = [100, 200, 150]`）同时执行一步 Decode 时，`engine.py` 的 `batched_decode(requests)` 采用如下精确张量对齐协议：

```text
请求 0 (cl=100): [  Valid KV (0..99)  ][   PAD (100..199)   ][New Tok @ 200]
请求 1 (cl=200): [           Valid KV (0..199)              ][New Tok @ 200]
请求 2 (cl=150): [     Valid KV (0..149)    ][ PAD (150..199)][New Tok @ 200]
                    ▲                            ▲                  ▲
         合法历史 [0, cl)             mask = -inf [cl, 200)     新 Token @ 200
```

1. **输入与真实 RoPE 位置编码**：
   - 将各请求最新生成的 token 堆叠为 `input_ids`：`(B, 1)`；
   - 将各请求**真实历史长度**构造为 `position_ids = [[cl] for cl in cache_lens]`（如 `[[100], [200], [150]]`），**绝不能填 `max_cache_len`**，因为旧缓存的 K 早已带上了正确位置编码，新 token 必须严格编码在自己的真实序号 `cl` 上。
2. **右填充与缝隙注意力掩码（Gap Attention Mask）**：
   - 用 `F.pad(k, (0, 0, 0, max_cache_len - cl))` 将每层 K/V 补齐到 `max_cache_len = 200` 并拼接成 `(B, num_kv_heads, 200, head_dim)`；
   - 注意进入 `Attention.forward` 后，新 token 的 K/V 会被 `torch.cat` 到末尾（总长变为 `max_cache_len + 1 = 201`），从而把无效填充区夹在中间 `[cl, max_cache_len)`！因此构造形状 `(B, 1, 1, max_cache_len + 1)` 的全零浮点掩码，并对每条请求将中间区间赋值：
     ```python
     attention_mask[i, 0, 0, cl:max_cache_len] = float("-inf")
     ```
   - 在 `miniengine/model.py` 中将 `attention_mask` 从 `CausalLM` 一路透传至 `Attention.forward`，当 `attention_mask is not None` 时调用 `F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)`（取代原来的 `is_causal=True`）。
3. **剔除中间填充还原 KV**：
   - 前向返回的 `new_kv_caches` 中间仍夹着无效填充区，必须对每条请求提取有效前缀与末尾新 token 重新拼接：
     ```python
     k_new = torch.cat([k_full[:, :, :cl, :], k_full[:, :, -1:, :]], dim=2)
     v_new = torch.cat([v_full[:, :, :cl, :], v_full[:, :, -1:, :]], dim=2)
     ```

### 5.2 Part B：`scheduler.py` 的 `_step_batched()` 迭代级调度闭环

重写 `Scheduler._step_batched()` 实现真正的 Orca 式连续批处理：
- **Phase 1（准入与逐条 Prefill）**：只要 `len(self.running) + len(to_prefill) < self.max_running`，立刻从 `waiting` 队列头部取出新请求，逐条执行 `self.engine.prefill(req)` 产出第 1 个 token；若首 token 尚未触发结束条件，**在同一步内立刻追加到 `self.running`**；
- **Phase 2（联合 Batched Decode 与即时回收）**：对全部 `self.running`（含 Phase 1 刚完成 Prefill 的新请求）统一调用一次 `self.engine.batched_decode(self.running)`，每条请求生成 1 个新 token；紧接着在遍历结束后立即将已完成请求移出 `self.running`，释放的槽位在下一轮 `step()` 即可立刻接纳新请求。

{% details Milestone 1 常见工程 Bug 排错清单（5 大高频陷阱） %}
1. **`position_ids` 误传 `max_cache_len`**：若所有请求共用 `max_cache_len` 作为位置 ID，短序列新生成的 token 会拿到跳跃的 RoPE 旋转角度（例如实际第 100 位却按第 200 位旋转），导致语义立刻崩坏、`bench_accuracy.py`（MMLU/GSM8K）大幅掉点。
2. **`attention_mask` 长度或切片越界**：拼接新 token 后的总 KV 长度为 `max_cache_len + 1`。若忘记 `+ 1`，`scaled_dot_product_attention` 会报错维度不匹配；若误把 `cl:` 全段（包含下标 `max_cache_len` 的新 token 自己）都置为 `-inf`，或者全行全为 `-inf`，Softmax 会产生 `NaN`。
3. **前向后未剔除中间 Padding**：若直接把 `k_full` 存回 `req.kv_cache`，下一次迭代该请求的 `cache_lens[i]` 会虚增为 `max_cache_len + 1`，导致每步位置错乱且垃圾数据永久混入后续历史。
4. **首 token 即停止符的边界漏判**：在 Phase 1 刚做完 `prefill(req)` 后，如果生成的第一个 token 就是停止符或 `max_new_tokens == 1`，必须当场调用 `_finish_request()` 而**不能**塞入 Phase 2 的 `self.running` 再多解码 1 步。
5. **与完整 Orca 的差异认知**：Milestone 1 的 `batched_decode` 在 `Qwen/Qwen3-4B-Instruct-2507` 上并发 16 时即可取得 **5–7×** 吞吐提升，但仍存在两个刻意保留的局限——（a）每步 `F.pad` + `torch.cat` 产生大量显存复制与碎片，将在 **Milestone 2** 用 `KVMemoryPool` 消除；（b）Phase 1 的 `prefill` 仍是逐条同步执行，当长 Prompt 进入时仍会阻塞 Phase 2 的 Decode 批次，将在 **Milestone 3** 用 `Chunked Prefill` 解决。
{% enddetails %}

<div class="callout" markdown="1">
**系统演进全景对照 · 从 Clipper 到 Orca 再到现代推理栈**

- **Clipper** 教会系统界：**不要静态硬编码 batch size**，应当围绕延迟 SLO 构造反馈控制环路（AIMD + Delayed Batching），并用缓存与 Anytime 截断保护长尾；
- **Orca** 教会 LLM 引擎界：**不要把自回归请求绑死在请求级生命周期里**，应当把调度粒度拆到单步迭代（Continuous Batching），并顺应算子依赖做 Selective Batching；
- 当你在 Milestone 1 观察到 `Phase 1` 长 Prefill 阻塞 `Phase 2` Decode 的现象时，就已经站在了 **Lecture 06（Sarathi-Serve 与 DistServe/Dynamo PD 分离）** 的大门口。
</div>

---

## <span class="step-badge">Step 6</span> 深度定量与系统设计自测题

{% details 自测题 1：H100 上 Decode Linear 层 Ridge Point 推导与 KV Cache 退化临界点分析 %}
**题目**：在 **NVIDIA H100 SXM**（BF16 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）上部署 **Llama-3 70B**（总参数 $P = 70 \times 10^9$，层数 $n_{\text{layers}} = 80$，GQA KV 头数 $n_{\text{kv\_heads}} = 8$，查询头数 $H_q = 64$，头维度 $d_{\text{head}} = 128$，BF16 存储 $b_{\text{elem}} = 2\text{ B}$）。忽略卡间通信开销，试求：
1. 纯看线性层权重访存与计算时，算术强度达到硬件拐点所需的临界批大小 $B^*$ 是多少？若某步批大小从 $B = 1$ 增至 $B = 128$，仅考虑线性层时的理论吞吐提升倍率是多少？
2. 计算该模型单 token 的全层 KV Cache 体积 $s_{\text{kv}}$；若所有请求处于平均历史长度 $\bar{L} = 4096$ 的 Decode 阶段，在批大小 $B = 256$ 时，每步迭代中**KV Cache 读取总量**与**模型权重读取总量**之比是多少？此时系统是受限于权重读取、KV 读取还是 Tensor Core 算力？

**参考解答**：
1. **线性层 Ridge Point 与吞吐倍率**：
   H100 的硬件算术强度拐点为：

   $$B^* = I_{\text{ridge}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295.2}$$

   因为 $B = 128 < B^* \approx 295.2$，在 $B \in [1, 128]$ 区间内线性层完全处于 HBM 带宽受限平直区，权重访存时间 $T_{\text{linear}} \approx \frac{2P}{B_{\text{HBM}}} = \frac{140\text{ GB}}{3.35\text{ TB/s}} \approx 41.8\text{ ms}$ 几乎保持不变，因此仅考虑线性层时理论吞吐提升倍率为 **$128\times$**（实际引擎会略低，因存在内核启动、激活读写与 Attention 耗时）。
2. **长上下文 KV Cache 访存对比**：
   单 token 的 KV 字节数为：

   $$s_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ Bytes} = 320\text{ KiB/token}$$

   当 $B = 256$、$\bar{L} = 4096$ 时：
   - 权重读取量：$\text{Bytes}_{\text{weight}} = 2 \times 70 \times 10^9 = \mathbf{140\text{ GB}}$；
   - KV Cache 读取量：$\text{Bytes}_{\text{KV}} = 256 \times 4096 \times 327{,}680\text{ B} \approx \mathbf{343.6\text{ GB}}$。

   两者之比为 $\frac{343.6}{140} \approx \mathbf{2.45 : 1}$！此时 KV Cache 带宽需求已是权重读取量的 **2.45 倍**。总步时中光显存读写就需 $(140 + 343.6) / 3350 \approx 144.4\text{ ms}$，而全步计算量仅 $2 \cdot 70\times 10^9 \cdot 256 + 4 \cdot 80 \cdot 64 \cdot 128 \cdot 256 \cdot 4096 \approx 38.6\text{ TFLOPs}$（在 989 TFLOPS 下仅需 $\approx 39.0\text{ ms}$）。因此，长上下文高并发下整步其实**由 Attention KV Cache 显存带宽主导受限**，而非算力受限！
{% enddetails %}

{% details 自测题 2：静态批处理气泡浪费率与 $M/G/1$ 排队崩溃定量对比 %}
**题目**：某在线对话服务以静态批大小 $B = 32$ 打包处理请求，已知用户输出长度 $L_i$ 独立同分布：90% 为短问答（$L = 50$ tokens），10% 为长代码生成（$L = 1000$ tokens）。假设每轮全批 Decode 步耗时恒定为 $T_{\text{step}} = 25\text{ ms}$，忽略 Prefill 耗时与批间切换间隙。试求：
1. 静态批处理下，单个批次的期望执行步数 $\mathbb{E}[\max_{1 \le i \le 32} L_i]$、期望槽位利用率 $\eta_{\text{static}}$ 与有效解码吞吐率 $\mu_{\text{static}}$（单位：tokens/s 及 requests/s）；
2. 若切换为 Orca 迭代级连续批处理（维持并发槽位数 $B = 32$ 且队满饱和），有效解码吞吐率 $\mu_{\text{orca}}$（tokens/s 及 requests/s）及其相对静态批处理的加速比是多少？
3. 若外部请求以泊松到达率 $\lambda = 3.0\text{ req/s}$ 涌入，分别检验静态批处理与 Orca 连续批处理的稳定性条件（$\rho = \lambda / \mu < 1$）会呈现何种截然不同的排队命运？

**参考解答**：
1. **静态批处理期望步数、利用率与吞吐**：
   32 条请求全部为短问答的概率为 $p_{\text{all-short}} = 0.9^{32} \approx 0.03434$（约 3.43%），因此至少有 1 条长请求的概率为 $1 - 0.9^{32} \approx 0.96566$。
   单批期望执行步数：

   $$\mathbb{E}[\max L_i] = 50 \times 0.03434 + 1000 \times 0.96566 \approx 1.72 + 965.66 = \mathbf{967.38\text{ steps}}$$

   单条请求期望有效输出长度：

   $$\mathbb{E}[L] = 0.9 \times 50 + 0.1 \times 1000 = 45 + 100 = \mathbf{145\text{ tokens}}$$

   有效槽位利用率：

   $$\eta_{\text{static}} = \frac{145}{967.38} \approx \mathbf{14.99\%} \quad (\text{浪费率高达 } \mathbf{85.01\%}!)$$

   单批耗时为 $967.38 \times 0.025\text{ s} \approx 24.18\text{ s}$，产出 $32 \times 145 = 4640$ 个有效 token、完成 $32$ 条请求，故：

   $$\mu_{\text{static}}^{\text{tok}} = \frac{4640}{24.18} \approx \mathbf{191.9\text{ tok/s}}, \qquad \mu_{\text{static}}^{\text{req}} = \frac{32}{24.18} \approx \mathbf{1.323\text{ req/s}}$$

2. **Orca 连续批处理吞吐与加速比**：
   每轮 25 ms 推进 32 个**全部有效**的 token 槽位，因此：

   $$\mu_{\text{orca}}^{\text{tok}} = \frac{32}{0.025\text{ s}} = \mathbf{1280\text{ tok/s}}, \qquad \mu_{\text{orca}}^{\text{req}} = \frac{1280}{145} \approx \mathbf{8.828\text{ req/s}}$$

   加速比为 $\frac{1280}{191.9} = \frac{967.38}{145} \approx \mathbf{6.67\times}$！
3. **稳定性条件检验（$\lambda = 3.0\text{ req/s}$）**：
   - **静态批处理**：负载率 $\rho_{\text{static}} = \frac{3.0}{1.323} \approx \mathbf{2.27 > 1}$，严重违反稳态条件 $\lambda < \mu$！等待队列会无限增长直至系统超时崩盘（OOM 或全量 SLO 违约）。
   - **Orca 连续批处理**：负载率 $\rho_{\text{orca}} = \frac{3.0}{8.828} \approx \mathbf{0.340 < 1}$，队列保持在极低稳态深度，同时消除了晚到达队头阻塞，新请求在下一个 25 ms 步即可立即接纳开始运行。
{% enddetails %}

{% details 自测题 3：Orca Selective Batching 张量布局、Clipper AIMD 轨迹与 Milestone 1 开销测算 %}
**题目**：某次迭代中，Orca 引擎同时运行 4 条请求：$R_1$ 为刚准入的 Prefill 请求（Prompt 长度 $L_{\text{in},1} = 512$），$R_2, R_3, R_4$ 为正在 Decode 的请求，当前各自历史 KV 长度分别为 $100, 200, 150$。模型隐藏维 $d_{\text{model}} = 3584$（对应 Qwen3-4B/8B 量级），KV 头数 $H_{kv} = 8$，头维 $d_h = 128$，共 $L = 36$ 层，BF16 精度。试回答：
1. 在 **Orca Selective Batching** 下，进入该轮 `QKV` 线性投影与 `MLP` 时的二维展平输入张量 $X_{\text{flat}}$ 形状是多少？`Split` 后四条请求分别执行 Attention 时的 $Q_i$ 与全历史 $K_i$ 形状（忽略层数和头维折叠细节，写出 `[seq_q, seq_kv]` 逻辑维度）各是多少？
2. 若仅考虑其中的 3 条 Decode 请求 $[R_2, R_3, R_4]$ 在 **MiniEngine Milestone 1 (`batched_decode`)** 中运行：构造的 `position_ids` 具体数值是什么？`attention_mask` 的张量形状与每行被置为 `-inf` 的索引区间分别是什么？由于右填充到最大长度 $200$，本次 Decode 相比无填充浪费了多少个历史 token 槽位的 KV 填充与注意力读取（按占比估算）？
3. 假定把 Clipper 的 AIMD 控制器（$\delta = 1,\; \gamma = 0.5,\; T_{\text{SLO}} - T_{\text{margin}} = 35\text{ ms}$）强行套用到某个单层线性耗时模型 $T(b) = 15 + 0.5 b\text{ ms}$ 上，当前处于稳定态。当突发 1 条 Prefill 导致单步骤增至 $120\text{ ms}$ 时，AIMD 会把 $b_{\max}$ 瞬间削减多少？这说明了什么控制论缺陷？

**参考解答**：
1. **Orca Selective Batching 张量维度**：
   - 展平总 token 数为 $N_{\text{tok}} = 512 + 1 + 1 + 1 = \mathbf{515}$，因此进入共享 `QKV` / `MLP` 的展平张量形状为 **`[515, 3584]`**；
   - 经 `Split` 切分后，各请求独立执行 Attention 的逻辑形状为：
     - $R_1$（Prefill）：$Q_1$ 为 `[512]`，$K_1$ 为 `[512]`（512×512 因果自注意力）；
     - $R_2$（Decode）：$Q_2$ 为 `[1]`，$K_2$ 为 `[101]`（含新追加的第 101 个 token）；
     - $R_3$（Decode）：$Q_3$ 为 `[1]`，$K_3$ 为 `[201]`；
     - $R_4$（Decode）：$Q_4$ 为 `[1]`，$K_4$ 为 `[151]`。
2. **MiniEngine Milestone 1 (`batched_decode`) 精确状态**：
   - `position_ids` 必须为每条请求的真实当前历史长度：**`[[100], [200], [150]]`**；
   - `attention_mask` 形状为 **`(3, 1, 1, 201)`**；
     - 第 0 行（$R_2$）：索引 `[100:200]` 置为 `float("-inf")`，保留 `[0..99]` 与 `200`；
     - 第 1 行（$R_3$）：全 `0.0`（无填充区间 `[200:200]` 为空）；
     - 第 2 行（$R_4$）：索引 `[150:200]` 置为 `float("-inf")`，保留 `[0..149]` 与 `200`。
   - 填充开销估算：实际有效历史长度为 $100 + 200 + 150 = 450$ tokens，填充后张量覆盖 $3 \times 200 = 600$ 个槽位，额外产生 $150$ 个无效填充槽位（占填充后 KV 读取与 `F.pad` 拷贝量的 **$150 / 600 = 25\%$**）。
3. **Clipper AIMD 遇混批 Prefill 的控制坍塌**：
   在无 Prefill 扰动时，稳态最大批上限为 $b^* = (35 - 15)/0.5 = 40$。当某轮插入 1 条 Prefill 导致该轮实测耗时达到 $120\text{ ms} > 35\text{ ms}$ 时，AIMD 触发乘性减（$\gamma = 0.5$），瞬间将 $b_{\max}$ 从 $40$ 暴砍至 **$20$**（若连续两轮出现 Prefill 则暴跌至 $10 \to 5$），需要整整 $20$ 轮（加性增每次 $+1$）才能缓慢爬回。这定量印证了：面对包含异步 Prefill 与动态长度异质性的非平稳工作负载，基于单轮总延时的黑盒 AIMD 反馈环必然产生剧烈锯齿崩溃，必须由引擎内部的**迭代级 Token 预算与阶段拆分（Chunked Prefill / PD Disaggregation）**来治理。
{% enddetails %}
