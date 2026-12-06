在 Stanford CS349D（Spring 2026）推理系统技术栈中，[Lecture 10](../lec10-efficient-attention/)（FlashAttention 1–4 与 FlashInfer）将标准 $O(L^2)$ 稠密注意力在 GPU SRAM/TMEM 与 Tensor Core 上的执行效率推至硬件物理极限；**Lecture 11：Hybrid LLMs**（Mon May 4，Christos Kozyrakis 主讲；同期截止 [Milestone 2](../milestone2-paged-kv/)）则进一步向上重构序列建模的**数学状态表示**。当上下文窗口扩展至 128K–1M tokens，且长思维链（Long CoT）强化学习与多步 Agentic 轨迹同时推高计算与显存压力时，改变模型内部状态的数据结构会连锁重塑整个推理引擎的显存账本、前缀缓存不变式与片上访存路径。

本交互精学版覆盖本讲全部三篇核心文献——选读基础 **[Mamba](https://arxiv.org/abs/2312.00752)**（Gu & Dao, 2023）、必读论文一 **[Marconi](https://mlsys.org/virtual/2025/poster/3260)**（Pan et al., MLSys 2025 Outstanding Paper Honorable Mention）与必读论文二 **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)**（DeepSeek-AI, Dec 2025）——从硬件 Roofline 第一性原理出发，补全 ZOH 离散化、并行结合律扫描、SSM 不可逆奇异性、Marconi 最优检查点间距、MLA 矩阵吸收与 DSA 加速比交叉点的全部数学推导，并将 **Standard GQA**、**DeepSeek MLA+DSA** 与 **Hybrid 3:1 / 7:1** 纳入同一套定量坐标系定标。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">选读基石 · Mamba 选择性状态机</div>
    <p>以输入依赖的 $\Delta_t, B_t, C_t$ 打破 LTI 内容失明限制，靠 SRAM 融合并行扫描将 Decode 状态压为常数 $O(1)$；但固定容量有损压缩导致长程精确召回短板，催生 Hybrid LLM。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">必读 1 · Marconi 混合前缀缓存</div>
    <p>SSM 原地覆写破坏逐 token 可切片性；以三级命中分类学、复用概率预测与 <code>FLOPs/Byte</code> 效用准入驱逐，最高实现 34.4× 命中率跃升与 71.1% TTFT 降低。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">必读 2 · DeepSeek-V3.2 MLA+DSA</div>
    <p>在 MLA 每 token 576 维共享潜向量之上叠加 FP8 ReLU Lightning Indexer 与 Top-$k$ 选择，保住 100% 可切片性与精确召回，同时将主计算压降至 $O(L \cdot k)$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">系统主线 · 状态形态决定引擎边界</div>
    <p>围绕每 Token 字节数、检查点体积、Decode HBM 带宽与算术强度，统一量化 GQA、MLA+DSA 与 3:1 / 7:1 Hybrid 的工程选型边界。</p>
  </div>
</div>

---

## 一、硬件第一性原理：长上下文双重物理墙与两条突围路线

### 1.1 纯稠密 Transformer 在超长上下文下的两堵物理墙

即便底层已经部署 FlashAttention-4（在 Blackwell B200 上实现 $1{,}613\text{ TFLOPS}$、$71\%$ 峰值利用率）与 FlashInfer 分页调度，标准稠密 Transformer 在 128K–1M 长上下文下依然受困于两堵无法靠纯算子优化消除的物理墙：

<div class="formula-card">

<div class="box-label">核心推导 1 · Prefill 二次算力交叉点与 Decode GQA 算术强度锁死</div>

设模型总层数为 $N_L$、隐藏维度为 $d$、查询头数 $H_q$、KV 头数 $H_{kv}$（GQA 分组比 $G = H_q / H_{kv}$）、头维度 $d_h = d / H_q$、激活与 KV 字节精度为 $b$（BF16 时 $b = 2\text{ B}$）。

1. **Prefill 阶段：注意力 $O(L^2)$ 何时反超线性投影与 FFN？**
   在长度为 $L$ 的因果 Prefill 中，单层线性投影与 SwiGLU FFN（设中间维 $d_{\text{ff}} \approx \frac{8}{3} d$）总计算量随 $L$ 线性增长：
   $$\text{FLOPs}_{\text{lin+ffn}}^{\text{layer}}(L) \approx 2 L \cdot \bigl(4 d^2 + 3 d \cdot d_{\text{ff}}\bigr) \approx 24 L d^2$$
   而因果自注意力核心矩阵乘（$QK^\top$ 与 $PV$，含下三角掩码 $1/2$ 因子）计算量随 $L$ 二次增长：
   $$\text{FLOPs}_{\text{attn}}^{\text{layer}}(L) = 2 \cdot \frac{1}{2} L^2 d + 2 \cdot \frac{1}{2} L^2 d = 2 L^2 d$$
   令两项相等，得到注意力耗时反超线性层的**二次主导临界长度**：
   $$2 L_{\text{quad}}^2 d = 24 L_{\text{quad}} d^2 \implies L_{\text{quad}} = 12 d$$
   当 $d = 4096$–$8192$ 时，$L_{\text{quad}} \approx 49\text{K}$–$98\text{K}$ tokens。一旦上下文跨入 128K–1M 区间，序列长度翻倍会导致注意力计算量翻 4 倍，Prefill 延迟被 $O(L^2)$ 彻底主导。

2. **Decode 阶段：每步 $O(L)$ HBM 带宽墙与算术强度硬上限**
   自回归每生成 1 个 token，单层必须从 HBM 读取前文全部 $L$ 个 token 的 K 与 V 张量，计算量与访存字节数分别为：
   $$\text{FLOPs}_{\text{attn}}^{\text{decode}} = 4 H_q d_h L, \qquad \text{Bytes}_{\text{attn}}^{\text{decode}} = 2 H_{kv} d_h b L$$
   两者相除，序列长度 $L$ 精确消去，Decode 注意力的算术强度被锁死在常数上限：
   $$\text{AI}_{\text{GQA}}^{\text{decode}} = \frac{4 H_q d_h L}{2 H_{kv} d_h b L} = \frac{2 G}{b}$$
   在 BF16（$b = 2$）下，GQA-8（$G = 8$）的算术强度恒为 **$8\text{ FLOPs/Byte}$**，远低于 NVIDIA H100 SXM 的硬件计算脊点（$\sim 295\text{ FLOPs/Byte}$）与 L4 的脊点（$\sim 403\text{ FLOPs/Byte}$）。更致命的是，单条请求 KV Cache 按 $O(L)$ 线性膨胀，直接挤压显存允许的最大并发批大小 $B_{\max} \propto 1 / L$，形成容量与带宽双重绞杀。

</div>

### 1.2 两条正交的系统级演进路径

为击穿上述双重物理墙，2025–2026 年大模型与推理系统分化出两条架构哲学截然不同的路线：

<div class="compare-grid">
  <div class="compare-card">
    <h4>路线 A · 状态压缩混合化（Hybrid Attention + SSM/DeltaNet）</h4>
    <p><strong>核心思路</strong>：将 $75\%$（<code>3:1</code>）至 $87.5\%$（<code>7:1</code>）的 Transformer 层替换为线性时间 SSM（Mamba）或线性注意力（Gated DeltaNet），用固定尺寸 $O(1)$ 循环状态消除大部分 KV 增长，仅保留少量全局注意力层兜底精确检索。</p>
    <p><strong>系统代价</strong>：循环状态原地覆写，彻底破坏 KV Cache 的无损追加与逐 token 可切片不变式，必须引入 <strong>Marconi</strong> 混合检查点缓存系统挽救前缀复用。</p>
  </div>
  <div class="compare-card">
    <h4>路线 B · 低秩潜向量 + 原生稀疏化（DeepSeek MLA + DSA）</h4>
    <p><strong>核心思路</strong>：坚持全层注意力以保留无损记忆与 100% 逐 token 可切片性；先用 <strong>MLA</strong> 把单 token KV 压缩至全头共享的 576 维潜向量，再叠加 FP8 <strong>Lightning Indexer</strong> 与细粒度 <strong>Top-$k$</strong> 选择器，将主计算降至 $O(L \cdot k)$。</p>
    <p><strong>系统代价</strong>：索引器仍保留小常数项 $O(\alpha L^2)$，且在超长上下文 $L \ge 1\text{M}$ 时需向分层索引演进。</p>
  </div>
</div>

### 1.3 交互对照：从 L10 内核优化到 L11 状态重构

下面的交互图谱把 [Lecture 10](../lec10-efficient-attention/) 的稠密注意力内核与 Lecture 11 的两大核心系统放进同一张演进坐标中。建议依次点击四个标签（`FlashAttention-4` $\to$ `FlashInfer` $\to$ `DeepSeek-V3.2 DSA` $\to$ `Marconi (MLSys 25)`），重点观察系统瓶颈如何从 **硬件指令吞吐（Blackwell SFU）** 与 **分页内核调度（BSR）**，迁移到 **稀疏潜向量检索（MLA + ReLU Indexer）** 与 **有状态循环前缀缓存（Checkpoint Utility）**。

<div data-widget="cs349d-attn-matrix"></div>

---

## 二、选读基石：Mamba（S6）与 Hybrid LLM 的兴起

**文献信息**：*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*（Albert Gu, Tri Dao, December 2023, [`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)）。

### 2.1 传统 LTI SSM 的“内容失明”瓶颈

早期的亚二次方序列架构（线性注意力、门控卷积、结构化状态空间模型 S4）虽具备 $O(L)$ 训练复杂度与 $O(1)$ 推理状态，但在语言建模与复杂推理上长期落后于 Transformer。Gu 与 Dao 指出，症结在于经典 SSM 的**线性时不变性**（Linear Time-Invariant, LTI）：连续参数 $(A, B, C)$ 与离散步长 $\Delta$ 在整个序列上恒定，不随输入 $x_t$ 改变。

虽然 LTI 允许模型等价为全局卷积 $y = x * \bar{K}$（卷积核 $\bar{K} = (C\bar{B}, C\bar{A}\bar{B}, \dots, C\bar{A}^{L-1}\bar{B})$）并用 FFT 在 $O(L \log L)$ 内并行训练，但固定的位置卷积核剥夺了模型**基于内容进行推理**（Content-Based Reasoning）的能力：

1. **选择性复制**（Selective Copying）失效：当关键信号以随机间距埋藏在噪声 token 之间时，LTI 卷积核只能按固定相对距离加权，无法区分当前 token 是必须长期锁存的有效信息还是应直接过滤的噪声。
2. **归纳头**（Induction Heads）受限：面对 `[A][B] ... [A] -> ?` 这类上下文条件检索任务，LTI 系统无法根据当前 token 内容动态重置或路由隐状态边界。

### 2.2 零阶保持（ZOH）离散化推导与 S6 选择性门控

连续时间状态空间方程将输入信号 $x(t) \in \mathbb{R}$ 通过 $N$ 维隐状态 $h(t) \in \mathbb{R}^N$ 映射至输出 $y(t) \in \mathbb{R}$：

$$h'(t) = A h(t) + B x(t), \qquad y(t) = C h(t)$$

其中在 Mamba 的实对角参数化（S4D）下，$A \in \mathbb{R}^{N \times N}$ 为负实对角矩阵，$B \in \mathbb{R}^{N \times 1}$，$C \in \mathbb{R}^{1 \times N}$。要作用于 $D$ 个独立通道的离散词元序列，必须借助正步长 $\Delta > 0$ 执行**零阶保持**（Zero-Order Hold, ZOH）离散化。

<div class="formula-card">

<div class="box-label">核心推导 2 · 连续 ODE 到零阶保持（ZOH）离散方程的完整推导</div>

假设在单个离散采样区间 $t \in [t_{k-1}, t_k]$（长度 $\Delta = t_k - t_{k-1}$）内，输入信号保持常值 $x(t) \equiv x_k$。将微分方程 $h'(t) - A h(t) = B x_k$ 两边左乘积分因子 $e^{-At}$：

$$\frac{d}{dt}\bigl(e^{-At} h(t)\bigr) = e^{-At} h'(t) - e^{-At} A h(t) = e^{-At} B x_k$$

在区间 $[t_{k-1}, t_k]$ 上对 $t$ 积分：

$$e^{-A t_k} h(t_k) - e^{-A t_{k-1}} h(t_{k-1}) = \left(\int_{t_{k-1}}^{t_k} e^{-A \tau}\, d\tau\right) B x_k$$

两边同左乘 $e^{A t_k}$，令变量替换 $u = t_k - \tau \in [0, \Delta]$，得：

$$h(t_k) = e^{\Delta A} h(t_{k-1}) + \left(\int_{0}^{\Delta} e^{A u}\, du\right) B x_k$$

当 $A$ 可逆（对角元严格为负时恒可逆）时，计算矩阵指数定积分 $\int_0^{\Delta} e^{Au}\, du = A^{-1}(e^{\Delta A} - I)$，记 $h_k = h(t_k)$，即得精确 ZOH 离散递推参数：

$$\bar{A} = \exp(\Delta A), \qquad \bar{B} = A^{-1}\bigl(\exp(\Delta A) - I\bigr) B = (\Delta A)^{-1}\bigl(\exp(\Delta A) - I\bigr) \cdot \Delta B$$

对矩阵指数作泰勒展开 $\exp(\Delta A) = I + \Delta A + \frac{1}{2}(\Delta A)^2 + \cdots$，代入 $\bar{B}$：

$$\bar{B} = (\Delta A)^{-1}\!\left(\Delta A + \frac{1}{2}(\Delta A)^2 + \cdots\right) \Delta B = \left(I + \frac{1}{2}\Delta A + \cdots\right)\Delta B \approx \Delta B$$

Mamba 在 S6 层中采用精确指数 $\bar{A}_t = \exp(\Delta_t A)$ 与一阶欧拉近似 $\bar{B}_t = \Delta_t B_t$，既保留了稳定性又大幅降低了片上计算开销。

</div>

为打破 LTI 限制，Mamba 提出**选择性扫描层**（Selective Scan / S6），使 $\Delta_t, B_t, C_t$ 全部成为当前输入 $x_t \in \mathbb{R}^{B \times L \times D}$ 的函数：

$$s_B(x_t) = \text{Linear}_N(x_t), \quad s_C(x_t) = \text{Linear}_N(x_t), \quad s_\Delta(x_t) = \text{Broadcast}_D\bigl(\text{Linear}_1(x_t)\bigr), \quad \Delta_t = \text{softplus}\bigl(\text{Parameter} + s_\Delta(x_t)\bigr)$$

每个时间步 $t = 1, \dots, L$ 在形状固定为 $D \times N$ 的隐状态矩阵 $h_t \in \mathbb{R}^{D \times N}$ 上执行时变递推：

$$\bar{A}_t = \exp(\Delta_t A), \qquad \bar{B}_t = \Delta_t B_t, \qquad h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

**输入选择性的动力学本质**：
- **重置与强写入（$\Delta_t \to \infty$）**：由于 $A$ 为负对角矩阵，衰减因子 $\bar{A}_t = \exp(\Delta_t A) \to 0$，旧历史被迅速清空，同时 $\bar{B}_t x_t$ 将当前关键 token 写入隐状态 $h_t$。
- **遗忘屏蔽与透传（$\Delta_t \to 0$）**：$\bar{A}_t \to I$ 且 $\bar{B}_t \to 0$，隐状态几乎无损保持 $h_t \approx h_{t-1}$，自动忽略当前填充噪声 token。

### 2.3 硬件感知并行扫描（Hardware-Aware Parallel Scan）

时变参数 $(\Delta_t, B_t, C_t)$ 令 FFT 卷积失效。若在 GPU 上朴素展开递推并将扩展后的隐状态 $(B, L, D, N)$ 写入 HBM，访存流量会比紧凑输入 $(B, L, D)$ 暴增 **$N$ 倍**（典型 $N = 16$ 时流量放大 16 倍），立刻撞上 HBM 带宽墙。Mamba 的硬件感知算法由三项片上原语协同完成：

1. **片上 SRAM 融合离散化与状态展开**：仅从 HBM 载入紧凑张量 $(\Delta, A, B, C, x)$（体量 $O(BLD + BLDN_{\text{proj}})$），在 SRAM/寄存器中实时计算 $\bar{A}_t$ 与 $\bar{B}_t x_t$，绝不将 $(B, L, D, N)$ 扩展张量写回 HBM。
2. **工作高效并行结合律前缀扫描**：利用线性仿射递推的代数结合律，在 SRAM 内以 $O(\log L)$ 并行深度与 $O(L)$ 总工作量完成跨时间步归约，长序列则跨分块传递块首尾边界状态，并在同一融合内核内完成 $y_t = C_t h_t$ 后再写回 HBM。
3. **反向传播重算**：仿照 FlashAttention 思路，前向不保存 $(B, L, D, N)$ 中间状态，反向时在 SRAM 中重新加载输入并重算隐状态梯度，将训练显存压缩至与高度优化 Transformer 同级。

<div class="formula-card">

<div class="box-label">核心推导 3 · 线性时变递推仿射算子的结合律证明（Parallel Scan 基础）</div>

令第 $t$ 步递推记为二元组 $e_t = (a_t, b_t) = (\bar{A}_t,\, \bar{B}_t x_t)$，定义二元组合算子 $\circ$：

$$(a_2, b_2) \circ (a_1, b_1) \triangleq (a_2 a_1,\; a_2 b_1 + b_2)$$

对任意连续三步 $e_1 = (a_1, b_1)$、$e_2 = (a_2, b_2)$、$e_3 = (a_3, b_3)$ 验证结合律：

- **右结合**：
  $$e_3 \circ (e_2 \circ e_1) = (a_3, b_3) \circ (a_2 a_1,\; a_2 b_1 + b_2) = \bigl(a_3 a_2 a_1,\; a_3(a_2 b_1 + b_2) + b_3\bigr) = \bigl(a_3 a_2 a_1,\; a_3 a_2 b_1 + a_3 b_2 + b_3\bigr)$$
- **左结合**：
  $$(e_3 \circ e_2) \circ e_1 = (a_3 a_2,\; a_3 b_2 + b_3) \circ (a_1, b_1) = \bigl(a_3 a_2 a_1,\; (a_3 a_2) b_1 + (a_3 b_2 + b_3)\bigr)$$

两者严格相等！由数学归纳法可知，前缀积 $e_t \circ e_{t-1} \circ \cdots \circ e_1 = (\tilde{a}_t, \tilde{b}_t)$ 的第二分量即精确等于初始状态 $h_0 = 0$ 时的隐状态 $h_t = \tilde{b}_t$。因此可用 Blelloch 并行前缀树（Up-Sweep + Down-Sweep）将 $L$ 步串行依赖压缩为 $2\lceil \log_2 L \rceil$ 级并行归约。

</div>

宏观架构上，Mamba 将早期 H3 块与门控 MLP（SwiGLU）合二为一，构造同构 **Mamba 块**（线性扩展投影 $\to$ 短一维因果卷积 `Conv1D` $\to$ `SiLU` $\to$ `S6` 选择性扫描 $\to$ 门控乘积与输出投影），不再保留独立的 Attention 或 MLP 子层。后续 **Mamba-2** 进一步证明了结构化状态空间对偶性（Structured State Space Duality, SSD），将块内半可分矩阵递推转化为可直接压榨 GPU Tensor Core 的分块矩阵乘法（GEMM）。

### 2.4 推理收益、容量瓶颈与 Hybrid LLM 谱系

在推理侧，Mamba 的 Prefill 计算量为线性 $O(L \cdot D N)$，Decode 每步仅原地更新固定大小的 `Conv1D` 缓冲与 $h_t \in \mathbb{R}^{D \times N}$，状态显存与单步 HBM 带宽均为常数 $O(1)$：
- **实测吞吐**：推理吞吐较同规模 Transformer 最高提升 **5×**；
- **语言建模缩放**：真实长序列可扩展至百万 token 级别，**Mamba-3B** 在预训练困惑度与下游零样本评估上超越同规模 Transformer，并追平参数量 2× 于自身的 Transformer。

但信息论容量边界决定了纯 SSM 的固有短板：把任意长历史压缩进有限维矩阵 $h_t \in \mathbb{R}^{D \times N}$ 必然是**有损压缩**。在 Needle-in-a-Haystack、Passkey Retrieval、Phonebook 精确键值查询与长文档多跳复制等需要随机精确寻址的任务上，纯 Mamba 会因状态容量饱和而明显退化；而 Transformer 的 KV Cache 以 $O(L)$ 空间换取了无损随机访问记忆。

这一互补关系催生了 2024–2026 年主流的 **Hybrid LLM** 架构家族：

| 代表模型 | 混合层配比 / 结构形态 | 线性/循环层类型 | 设计目标与系统特征 |
| :--- | :--- | :--- | :--- |
| **Jamba** | `7:1`（7 层 Mamba + 1 层全注意力，辅以 MoE） | Mamba (S6) | KV Cache 缩减 **8×**，用 $12.5\%$ 注意力层保住长程精确召回 |
| **Zamba / Zamba2** | 共享全局注意力骨干 + Mamba 块交替 | Mamba / Mamba-2 | 多位置复用共享权重注意力层，兼顾参数效率与检索精度 |
| **Samba** | Mamba + 滑动窗口注意力（SWA）+ MLP | Mamba (S6) | 用固定窗口注意力补强局部精确匹配，保持整体线性复杂度 |
| **Bamba / Hymba** | 混合 Mamba-2 与 GQA / 头级并行融合 | Mamba-2 (SSD) | 同一层内或层间并行融合 SSM 与注意力头，平滑精度与吞吐 |
| **Qwen3-Next** | `3:1`（3 层 Gated DeltaNet + 1 层全注意力） | Gated DeltaNet | KV Cache 缩减 **4×**，Delta 规则强化在线键值覆写与联想记忆 |

---

## 三、必读论文一：Marconi —— 混合架构前缀缓存系统（MLSys 2025）

**文献信息**：*Marconi: Prefix Caching for the Era of Hybrid LLMs*（Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, Ravi Netravali, MLSys 2025, **Outstanding Paper Award Honorable Mention**, [`mlsys.org/virtual/2025/poster/3260`](https://mlsys.org/virtual/2025/poster/3260)）。

### 3.1 核心系统困境：为什么 RadixAttention 在 Hybrid LLM 中失灵？

在多轮对话、System Prompt 模板、RAG 文档问答与 Agentic 工具调用中，大量请求共享长前缀。SGLang 的 RadixAttention（[Lecture 03](../lec03-serving-engines/) / [Milestone 3](../milestone3-chunked-radix/)）与 vLLM 的 Automatic Prefix Caching（APC）之所以能高效复用前缀，依赖一条隐含的架构不变式——**纯 Transformer 的 KV Cache 是严格追加（Append-Only）且逐 Token 可切片（Token-Sliceable）的**：

$$K_{1:t'} = K_{1:L}[1:t'], \qquad V_{1:t'} = V_{1:L}[1:t'] \qquad (\forall\, t' \le L)$$

只要缓存了长度 $L$ 的 KV，任何在 $t' < L$ 处分叉的新请求都能零计算代价地截取前 $t'$ 个 token 的物理页继续后缀 Prefill。**但 Hybrid LLM 中的 SSM/Mamba 与 DeltaNet 层彻底击碎了这一不变式。** 当模型处理完序列 $[1, L]$ 时，SSM 隐状态 $h_L$ 是原地覆写（In-Place Mutation）后的最终结果，中间状态 $h_{t'}$ 已被永久覆盖。

能否通过数学逆运算从 $h_L$ 倒推出 $h_{t'}$？下面给出严格的不可能性证明。

<div class="formula-card">

<div class="box-label">严格证明 · SSM 状态转移矩阵的不可逆奇异性与激活缺失壁垒</div>

将选择性递推 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$ 从任意中间分叉点 $t'$ 递推展开至序列末尾 $L$：

$$h_L = \underbrace{\left(\prod_{j=t'+1}^{L} \bar{A}_j\right)}_{\Phi(L,\, t')} h_{t'} + \sum_{k=t'+1}^{L} \underbrace{\left(\prod_{j=k+1}^{L} \bar{A}_j\right)}_{\Phi(L,\, k)} \bar{B}_k x_k$$

若试图从 $h_L$ 反向恢复 $h_{t'}$，必须减去后缀激励和项并左乘累积转移矩阵的逆 $\Phi(L, t')^{-1}$：

$$h_{t'} = \Phi(L, t')^{-1} \left[ h_L - \sum_{k=t'+1}^{L} \Phi(L, k) \bar{B}_k x_k \right]$$

该逆运算在数值物理与系统存储两个层面被同时锁死：

1. **Hurwitz 稳定性引发的指数病态奇异性**（Numerical Singularity）：为确保系统有界，连续状态对角矩阵严格负定（$A_{ii} = -\lambda_i < 0$），故每步离散因子 $\bar{A}_{j,ii} = \exp(-\Delta_j \lambda_i) \in (0, 1)$。只要后缀 $[t'+1, L]$ 内出现若干触发遗忘或话题切换的较大步长 $\Delta_j$，对应通道的累积传递增益即呈指数坍缩：
   $$\Phi_{ii}(L, t') = \exp\!\left(-\lambda_i \sum_{j=t'+1}^{L} \Delta_j\right) \xrightarrow{\sum \Delta_j \gg 1/\lambda_i} 0$$
   矩阵条件数 $\kappa(\Phi)$ 随之指数爆炸。在有限精度浮点算术（BF16 机器精度 $\epsilon_{\text{mach}} \approx 2^{-7}$，FP16 为 $2^{-10}$）下，来自 $h_{t'}$ 的历史信号早已跌入舍入噪声基底之下（信息熵不可逆耗散）；左乘 $\Phi(L, t')^{-1}$ 只会把微小浮点舍入误差指数放大为无意义的溢出噪声。
2. **中间层激活与卷积窗的不可得性**（Missing Activations）：计算 $\bar{A}_j(x_j)$、$\bar{B}_j(x_j)$ 与 `Conv1D` 滑窗缓冲均依赖每层的瞬时输入隐状态 $x_j$（$j \in [t'+1, L]$），而推理引擎在原始 Prefill 完成后为释放显存已即时回收全部中间激活张量。

**结论（Q.E.D.）**：SSM 隐状态演化属于**数值有损的不可逆半群演化**（Lossy Irreversible Semigroup Evolution）。若未在位置 $t'$ 显式物化检查点 $h_{t'}$，系统无法切片或回滚得到 $h_{t'}$，只能回退到最近的前置检查点 $c_k < t'$ 并重新前向递推 $(t' - c_k)$ 步。

</div>

由此，朴素前缀缓存在 Hybrid LLM 上陷入两难绝境：
- **单末尾状态模式（命中率灾难）**：仅在请求结束位置 $L_c$ 保存一份 SSM 状态，后续请求只要在 $p < L_c$ 处出现哪怕 1 个 token 的分叉（例如模板后接不同用户提问、时间戳差异），SSM 层就无法复用，被迫从 token 0 全量重算。
- **密集逐页检查点模式（显存爆炸与缓存抖动）**：强行按 KV 页粒度保存 SSM 状态快照，瞬间摧毁 Hybrid 架构的显存优势。

<div class="callout">

**工程陷阱警示 · 为什么“每 16 tokens 顺手存一份 Mamba 状态”会导致显存雪崩？**

考察一个 64 层 `7:1` 混合模型（$N_A = 8$ 层 GQA-8，$N_M = 56$ 层 Mamba；单层 KV 为 $4\text{ KB/tok}$，单层 Mamba 状态快照 $S_M = 512\text{ KB}$）：
- 16 个 tokens 的全部 Attention KV 仅占 $16 \times (8 \times 4\text{ KB}) = \mathbf{512\text{ KB}}$；
- 而仅仅**一份**全模型 Mamba 状态检查点就需要 $56 \times 512\text{ KB} = \mathbf{28\text{ MB}}$——体积是 16 token KV 的 **56 倍**！

若每 16 tokens 落盘一次检查点，等效每 token 显存将从 $32\text{ KB}$ 暴涨至 $1.78\text{ MB/tok}$（比最原始的稠密 MHA 还高出一个数量级），迅速挤爆 HBM 并诱发高频 LRU 缓存抖动（Cache Thrashing）。

</div>

### 3.2 Marconi 的三大核心机制与数学优化模型

Marconi 将“**在何处物化 SSM 检查点**”与“**显存受限时优先保留哪些节点**”统一建模为受 HBM 预算约束的计算收益最大化问题，由三大机制协同运转：

#### 机制 1：混合重叠与三级命中分类学（Hybrid Overlap & Hit Taxonomy）

设 Radix 前缀树中某分支总长为 $L_c$，Attention 层保留全部连续 KV 页，SSM 层仅在离散检查点集 $\mathcal{C} = \{c_1, c_2, \dots, c_K\}$（$0 < c_1 < \cdots < c_K \le L_c$）物化了循环状态。当新请求与该分支共享长度为 $p$ 的最长公共前缀时，严格划分为三种命中语义：

| 命中类型 | 数学判定条件 | Attention KV 复用情况 | SSM 状态处理与重算代价 |
| :--- | :--- | :--- | :--- |
| **精确检查点命中**（Exact Checkpoint Hit） | $p \in \mathcal{C}$ | 直接复用 $[1, p]$ | 直接加载 $h_p$，**零重算（$0$ FLOPs）** |
| **次优回退命中**（Suboptimal / Rollback Hit） | $c_k < p < c_{k+1}$ | 虽有 $[1, p]$ KV，但需驱动 SSM 推进 | 回退加载 $h_{c_k}$，被迫重新前向递推区间 $[c_k+1, p]$ 共 $(p - c_k)$ tokens |
| **前置检查点缺失未命中**（Pre-Checkpoint Miss） | $p < c_1$ | 无合法前置 SSM 状态配合 | 无法复用，被迫从 token 0 全量重算 $p$ tokens |

#### 机制 2：最优检查点间距理论与复用可能性预测（Reuse-Likelihood Forecasting）

为了量化“多存检查点消耗 HBM”与“少存检查点增大回退重算”之间的精确平衡，下面导出 Marconi 检查点密度的闭式理论解及真实非均匀流量下的效用准入准则。

<div class="formula-card">

<div class="box-label">核心推导 4 · Marconi 最优检查点间距 $K^*$ 与 `FLOPs saved per byte` 效用函数</div>

**第一部分：均匀分叉下的最优检查点密度**

设一段长度为 $L$ 的共享前缀，单 token 全模型 Prefill 算力代价为 $c_{\text{tok}}$，单层 Attention 每 token KV 占用 $s_A$，单层 SSM 状态快照占用 $S_M$。若在长度 $L$ 上均匀放置 $K$ 个检查点（间距 $\Delta = L / K$），总混合显存占用为：

$$M(L, K) = N_A s_A L + K \cdot N_M S_M$$

假设新请求分叉点 $p \sim \text{Uniform}(0, L)$。发生次优回退命中时，SSM 必须回退至 $\lfloor p / \Delta \rfloor \Delta$，期望被迫重算的 token 数为 $\mathbb{E}[p \bmod \Delta] = \frac{\Delta}{2} = \frac{L}{2K}$。引入拉格朗日乘子 $\lambda > 0$（代表每字节 HBM 的算力等价影子价格），构造联合代价函数：

$$J(K) = c_{\text{tok}} \cdot \frac{L}{2K} + \lambda \bigl(N_A s_A L + K N_M S_M\bigr)$$

对 $K$ 求一阶与二阶导数：

$$\frac{dJ}{dK} = -\frac{c_{\text{tok}} L}{2K^2} + \lambda N_M S_M = 0, \qquad \frac{d^2 J}{dK^2} = \frac{c_{\text{tok}} L}{K^3} > 0$$

目标函数严格凸，解得唯一全局最优检查点数 $K^*$ 与最优检查点间距 $\Delta^*$：

$$K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}}, \qquad \Delta^* = \frac{L}{K^*} = \sqrt{\frac{2 \lambda L N_M S_M}{c_{\text{tok}}}}$$

**两条核心标度律**：
- $K^* \propto \sqrt{L}$ 而非 $O(L)$：前缀越长，单段间距 $\Delta^*$ 也应按 $\sqrt{L}$ 适度放宽，防止长文档耗尽全局检查点槽位；
- SSM 状态体量 $N_M S_M$ 越大或集群 HBM 越紧缺（$\lambda$ 越高），检查点间距 $\Delta^*$ 应越稀疏。

**第二部分：真实非均匀流量的计算/显存比效用函数**

生产流量的分叉点并非均匀分布，而是高度聚集于结构边界（System Prompt 末尾、RAG 文档块边界、多轮对话的 User/Assistant 轮次结束符）。Marconi 在线追踪前缀树的分叉拓扑统计与边界信号，为候选位置 $L$ 预测未来复用概率 $P_{\text{reuse}}(L)$。

设候选检查点距离最近前置父检查点的跨度为 $\delta L = L - L_{\text{parent}}$：
- 命中该检查点相对回退至父节点所**额外节省的算力**：$C_{\text{save}}(\delta L) = c_{\text{tok}} \cdot \delta L$；
- 保存该段混合前缀与 SSM 检查点的**边际显存足迹**：$M_{\text{delta}}(\delta L) = N_A s_A\,\delta L + N_M S_M$。

两者相除即得 Marconi 的核心**计算/显存比效用**（Compute-to-Footprint Utility）：

$$U(L) = \frac{P_{\text{reuse}}(L) \cdot c_{\text{tok}}\,\delta L}{N_A s_A\,\delta L + N_M S_M}$$

结合时间局部性（Recency），Marconi 为 Radix 树中每个节点 $n$ 计算统一优先级：

$$\text{Priority}(n) = \text{Recency}(n) + \gamma \cdot \underbrace{\frac{P_{\text{reuse}}(n) \cdot \text{FLOPs\_Saved}(n)}{\text{Footprint}(n)}}_{\text{FLOPs saved per byte}}$$

当跨度 $\delta L \to 0$ 时，分母被固定常量 $N_M S_M$ 锁死，效用 $U(L) \propto \delta L \to 0$——浅跨度碎片检查点在准入阶段即被直接拒绝。

</div>

#### 机制 3：选择性准入与 FLOP 感知混合 Radix 驱逐

传统纯 Transformer 引擎默认使用 **LRU** 驱逐，因为每个 KV 页的“每字节显存成本”与“每字节节省的 Prefill FLOPs”几乎同质。在 Hybrid LLM 中，由于固定 $N_M S_M$ 的存在，不同节点的 `FLOPs saved per byte` 相差可达几个数量级。

Marconi 对缓存生命周期执行双重改造：
1. **效用引导准入**（Utility-Guided Admission）：仅当候选检查点的 `FLOPs saved per byte` 超过动态阈值时才物化落盘，避免高体积低收益的尾段状态污染缓存池。
2. **解耦式混合驱逐**（FLOP-Aware Decoupled Eviction）：当 HBM 告急时，优先淘汰低效用叶子或**单独剥离某个过密中间节点的 SSM 检查点**——被剥离节点的后续分支不会整条失效，而是优雅降级为回退到更早的祖先检查点，仅付出少量局部重算，从而守住高收益主干状态。

### 3.3 系统数据流图：Marconi Hybrid Radix 检查点缓存

```text
================================================================================
              Marconi Hybrid Radix Checkpoint Cache (Attention + SSM)
================================================================================

  [Root] ──(Tokens 1..2048: System Prompt)──▶ [Node A]  KV Pages: [P1..P128]
                                               │        SSM Ckpt:  ★ h_2048 (Saved!)
                                               │
            ┌──────────────────────────────────┴────────────────────────────────┐
            ▼ (Tokens 2049..4096: RAG Doc #1)                                   ▼ (新请求分叉)
        [Node B]  KV Pages: [P129..P256]                                  Query Prefix = 2600 tokens
         │        SSM Ckpt:  ★ h_4096 (Saved!)                            (共享 1..2048 + RAG 前 552 词)
         │
         ├──▶ 情况 1: 新请求前缀 p = 2048 (Exact Checkpoint Hit @ Node A)
         │      └─▶ 直接复用 KV[1..2048] + 加载 ★ h_2048 ──▶ 重算量 = 0 FLOPs
         │
         ├──▶ 情况 2: 新请求前缀 p = 2600 (Suboptimal Rollback Hit: 2048 < p < 4096)
         │      ├─▶ 禁止从 Node B 的 h_4096 回滚 (矩阵奇异病态 + 中间激活已释放)
         │      └─▶ 回退至 Node A ★ h_2048 ──▶ 局部重算区间 [2049..2600] (552 tokens)
         │
         └──▶ 情况 3: 新请求前缀 p = 300 < c_1 (Pre-Checkpoint Miss)
                └─▶ 无前置合法 SSM 检查点 ──▶ 从 Token 0 全量重算

  [Admission & Eviction Gate]:
    碎片节点 δL=64  (P=0.8) ──▶ 固定 28MB 状态严重稀释 FLOPs/Byte ──▶ [REJECT / 优先剥离]
    主干节点 δL=2048(P=0.4) ──▶ 极高 FLOPs/Byte 效用 ──▶ [ADMIT & PIN in HBM]
================================================================================
```

### 3.4 实测收益与工程边界

在涵盖多轮对话、共享系统模板、长文档 QA 与 Agent 工具调用等真实负载，以及 **Jamba**、**Zamba / Zamba2** 等主流 Hybrid 模型的端到端评测中：
- **Token 命中率跃升**：相比沿用纯 Transformer 逻辑的朴素前缀缓存，最高提升 **34.4×**；
- **首字延迟压降**：端到端 **TTFT 最高降低 71.1%**（最多缩短 **617 ms**）；
- **无规律流量的优雅退化**：当输入前缀完全随机、缺乏时间局部性或结构边界时，复用预测器给出低 $P_{\text{reuse}}$，准入控制器自动转入保守策略，防止无效检查点占用宝贵 HBM。

---

## 四、必读论文二：DeepSeek-V3.2 —— MLA 之上的原生细粒度稀疏注意力 DSA

**文献信息**：*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*（DeepSeek-AI: Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue 等, December 2025, [`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)）。

### 4.1 从 MLA 矩阵吸收推导到 $O(L^2)$ 计算瓶颈

与引入循环状态的 Hybrid 路线不同，DeepSeek-V3.2 坚守纯注意力架构，以完整保留无损长程召回与 100% 逐 token 可切片前缀缓存。其显存底座来自 DeepSeek-V2/V3 确立的**多头潜在注意力**（Multi-head Latent Attention, MLA）。

MLA 不为各 KV 头单独存储高维 Key/Value，而是将输入隐状态 $h_t$ 下投影为单个低维联合压缩潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（典型 $d_c = 512$），再拼接一段全头共享的**解耦 RoPE 键向量**（Decoupled RoPE Key）$k_t^R \in \mathbb{R}^{d_h^R}$（典型 $d_h^R = 64$）：

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{512}, \qquad k_t^R = \text{RoPE}\!\left(W^{KR} h_t\right) \in \mathbb{R}^{64}$$

每层每个 token 仅需在 KV Cache 中缓存 **$512 + 64 = 576$ 维**向量（BF16 下仅 $1{,}152\text{ B/tok/层}$，FP8 下仅 $576\text{ B/tok/层}$）。在推理期，通过**矩阵吸收**（Matrix Absorption），MLA 无需在 HBM 中反解压出多头 $K, V$，而是数学严格等价于一个超高分组比的 MQA。

<div class="formula-card">

<div class="box-label">核心推导 5 · MLA 矩阵吸收（Matrix Absorption）与解耦 RoPE 的必要性</div>

设第 $i$ 个查询头（$i = 1, \dots, H_q$，DeepSeek-V3/V3.2 中 $H_q = 128$）的内容查询向量为 $q_{t,i}^C = W_i^{UQ} c_t^Q$、位置查询向量为 $q_{t,i}^R = \text{RoPE}(W_i^{QR} c_t^Q)$；历史位置 $s$ 的内容键与值本应由上投影矩阵重构为 $k_{s,i}^C = W_i^{UK} c_s^{KV}$、$v_{s,i}^C = W_i^{UV} c_s^{KV}$。

1. **吸收键上投影矩阵 $W_i^{UK}$**：
   考察内容部分的注意力点积：
   $$\bigl(q_{t,i}^C\bigr)^\top k_{s,i}^C = \bigl(W_i^{UQ} c_t^Q\bigr)^\top \bigl(W_i^{UK} c_s^{KV}\bigr) = \bigl(c_t^Q\bigr)^\top \bigl(W_i^{UQ}\bigr)^\top W_i^{UK} c_s^{KV} = \underbrace{\Bigl(\bigl(W_i^{UK}\bigr)^\top W_i^{UQ} c_t^Q\Bigr)^\top}_{\tilde{q}_{t,i}^C \in \mathbb{R}^{d_c}} c_s^{KV}$$
   将静态权重 $\bigl(W_i^{UK}\bigr)^\top$ 直接并入查询侧计算 $\tilde{q}_{t,i}^C$ 后，全部 $H_q = 128$ 个查询头只需直接与 HBM 中**同一份共享潜向量** $c_s^{KV}$ 做点积！
   - **为何必须解耦 RoPE？** 若对 $q_{t,i}^C$ 和 $k_{s,i}^C$ 直接施加旋转位置编码矩阵 $R_{t-s}$，内积变为 $(W_i^{UQ} c_t^Q)^\top R_{t-s} (W_i^{UK} c_s^{KV})$，依赖相对距离的 $R_{t-s}$ 夹在两权重矩阵之间，阻断了离线静态融合。将 RoPE 剥离到独立的 64 维共享键 $k_s^R$ 上，内容主干即可完成无损矩阵吸收。

2. **吸收值上投影矩阵 $W_i^{UV}$**：
   设第 $i$ 头的注意力权重为 $\alpha_{t,s}^{(i)}$，输出投影矩阵为 $W_i^O$：
   $$o_t = \sum_{i=1}^{H_q} W_i^O \left(\sum_{s \le t} \alpha_{t,s}^{(i)}\, W_i^{UV} c_s^{KV}\right) = \sum_{i=1}^{H_q} \underbrace{\bigl(W_i^O W_i^{UV}\bigr)}_{\tilde{W}_i^{OV}} \left(\sum_{s \le t} \alpha_{t,s}^{(i)}\, c_s^{KV}\right)$$
   先在 512 维潜空间直接对 $c_s^{KV}$ 加权求和，再于输出阶段乘以融合权重 $\tilde{W}_i^{OV}$，彻底避免了显存中物化 $H_q$ 份高维 $V$ 张量。

</div>

然而，MLA 本身仍是**全稠密注意力**：当上下文迈向 128K 以上，并在大规模 RL 思维链展开与多轮 Agent 轨迹中反复调用时，$O(L^2)$ Prefill 计算与 Decode 全序列扫描重新成为瓶颈。

### 4.2 DeepSeek Sparse Attention（DSA）系统架构与硬件协同

DeepSeek-V3.2 在 MLA 之上叠加了原生、硬件友好的细粒度稀疏机制 **DSA**，由两个轻量级组件串联构成：

#### 1. 闪电索引器（Lightning Indexer）

对当前查询位置 $t$ 与任意因果前置位置 $s \le t$，索引器计算标量相关性得分 $I_{t,s}$：

$$I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}^{I} \cdot \text{ReLU}\!\left(q_{t,j}^{I} \cdot k_s^{I}\right)$$

- **结构设计**：索引查询向量 $q_{t,j}^I \in \mathbb{R}^{d_I}$（$j = 1, \dots, H_I$）与各头标量权重 $w_{t,j}^I \in \mathbb{R}$ 由当前隐状态 $h_t$ 线性投影得到；索引键 $k_s^I \in \mathbb{R}^{d_I}$ 由历史隐状态 $h_s$ 生成，且**在全部 $H_I$ 个索引头之间共享**（类 MQA 布局）。
- **FP8 + ReLU 的极简硬件协同**：索引器点积全部以 **FP8** 精度在 Tensor Core（结合定制 DeepGEMM / FlashMLA 内核）上执行，算力吞吐相对 BF16 翻倍；用 **ReLU** 替代 Softmax 彻底消除全局归约与指数运算，并天然提供非负可加相关性门控。

#### 2. 细粒度 Top-$k$ 选择器与 MLA 深度耦合

基于索引得分 $\{I_{t,s}\}$，选择器为每个查询位置 $t$ 精确挑出得分最高的 $k$ 个历史 token（DeepSeek-V3.2 典型配置 `index_topk` $= 2048$）：

$$\mathcal{S}_t = \left\{ s \;\middle|\; I_{t,s} \in \text{Top-}k\bigl(\{I_{t,1}, \dots, I_{t,t}\}\bigr) \right\}$$

主 MLA 注意力仅从 HBM 稀疏提取集合 $\mathcal{S}_t$ 对应的 $k$ 个 576 维潜向量完成精确计算：

$$u_t = \text{Attn}\!\left(h_t,\; \bigl\{ c_s^{KV},\, k_s^R \;\big|\; s \in \mathcal{S}_t \bigr\}\right)$$

主注意力的核心复杂度由 $O(L^2)$ 锐降至 **$O(L \cdot k)$**；Decode 阶段主 MLA 的 HBM 潜向量读取量被严格封顶在 **$O(k)$ 常数级**。

<div class="intuition-box">

<div class="box-label">Hardware-Software Co-Design · 为什么 DSA 必须绑定 `FP8 + ReLU + MLA`？</div>

将 [Lecture 10](../lec10-efficient-attention/)（FlashAttention-4）与 Lecture 11 串联，可以看到 DeepSeek-V3.2 精准踩中了当代 GPU 微架构的两大物理特性：

1. **绕开 Blackwell SFU `exp2` 吞吐墙**：在 B200 上 Tensor Core 算力翻倍而 SFU 指数单元停滞，成为稠密 Softmax 的新瓶颈。Lightning Indexer 要对全长 $L$ 扫完所有 $(t, s)$ 对，若采用 Softmax 会直接把 SFU 打满；改用 `ReLU` 后，打分阶段纯由 **FP8 Tensor Core + 轻量向量 ALU** 吞吐，完全不触发 SFU 竞争。
2. **消除细粒度 Token 级稀疏的随机访存碎片**：传统 Token 级稀疏注意力在 GQA 下往往叫好不叫座——若每个 KV 槽位仅服务 $G = 4$–$8$ 个查询头，离散 Gather 后的算术强度极低，反而沦为随机读带宽灾难。但在 **MLA 矩阵吸收态**下，从 HBM 离散 Gather 出的每一个 576 维潜向量槽位都能**一次性喂饱全部 $H_q = 128$ 个查询头**，无需退化为损失孤立关键 token 精度的粗粒度块稀疏，也能把 Sparse Gather 稳稳拉回高效率 Compute-Bound 区间。

</div>

### 4.3 执行流水线图与理论加速比推导

```text
================================================================================
          DeepSeek-V3.2 DSA (MLA 576-dim Latent + FP8 Lightning Indexer)
================================================================================

  HBM KV Pool (100% 逐 Token 可切片，无缝兼容 PagedAttention / RadixAttention)
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ Token s=1..L :  [ c_s^KV (512d) | k_s^R (64d) ] (576d Latent) + k_s^I (FP8)│
  └──────────────────────────┬──────────────────────────────┬─────────────────┘
                             │                              │
                             │ (2) 稀疏 Gather 仅 k=2048    │ (1) 全序列轻量扫描
                             │     个高分历史潜向量          │     (FP8 低带宽)
                             │                              ▼
  Current Token h_t ──▶ [Index Proj] ──▶ q_{t,j}^I, w_{t,j}^I (FP8 Tensor Core)
                             │                              │
                             │                              ▼
                             │              I_{t,s} = Σ_j w_{t,j}^I · ReLU(q_{t,j}^I · k_s^I)
                             │              (零 Softmax / 零 SFU exp2 竞争)
                             │                              │
                             │                              ▼
                             │              [Top-k Selector] ──▶ 索引集 S_t (|S_t| = 2048)
                             │                              │
                             ▼                              ▼
                      [Sparse MLA Gather] ◀─────── 间址加载 {c_s^KV, k_s^R | s ∈ S_t}
                             │
                             ▼ (MQA 吸收态: 1 份 576d 槽位共享给全部 H_q=128 查询头)
                   [Absorbed BF16 Tensor Core MMA] ──▶ 精确输出 u_t (主计算 O(L·k))
================================================================================
```

<div class="formula-card">

<div class="box-label">核心推导 6 · DSA 成本系数 $\alpha$、加速比公式与索引器 $O(L^2)$ 交叉点</div>

设吸收态主 MLA 等效查询头数为 $H_q$、单头 QK/PV 等效维度和为 $D_{\text{main}}$（BF16 执行）；Lightning Indexer 配置 $H_I$ 个头、维度 $d_I$，FP8 相对 BF16 的有效 Tensor Core 吞吐倍率为 $\eta_{\text{FP8}}$（通常 $\eta_{\text{FP8}} \approx 2$），Top-$k$ 固定为 $k$。

在因果 Prefill（$L > k$）中，以 BF16 等效算力周期衡量：
- **稠密主注意力**：$T_{\text{dense}}(L) \propto \frac{1}{2} L^2 H_q D_{\text{main}}$；
- **DSA 总耗时**（全序列索引打分 + Top-$k$ 主注意力）：
  $$T_{\text{DSA}}(L) \propto \frac{1}{2} L^2 \cdot \frac{H_I d_I}{\eta_{\text{FP8}}} + L k H_q D_{\text{main}}$$

定义索引器相对稠密主注意力的**等效计算成本系数** $\alpha$：

$$\alpha \triangleq \frac{H_I d_I}{\eta_{\text{FP8}} \cdot H_q D_{\text{main}}}$$

代入比值得 DSA 核心注意力理论加速比：

$$\text{Speedup}(L) = \frac{T_{\text{dense}}(L)}{T_{\text{DSA}}(L)} = \frac{\frac{1}{2} L^2 H_q D_{\text{main}}}{\frac{1}{2} \alpha L^2 H_q D_{\text{main}} + L k H_q D_{\text{main}}} = \frac{1}{\alpha + \dfrac{2k}{L}}$$

令索引器耗时等于稀疏主注意力耗时（$\alpha = 2k / L_{\text{cross}}$），得**索引器反超临界长度**与**渐近加速天花板**：

$$L_{\text{cross}} = \frac{2k}{\alpha}, \qquad \lim_{L \to \infty} \text{Speedup}(L) = \frac{1}{\alpha}$$

当上下文长度在 $k \ll L \le L_{\text{cross}}$ 区间（典型 32K–128K）时，$O(L \cdot k)$ 与小常数 $\alpha$ 带来数倍至十倍级加速；而当上下文迈向百万级 $L \gg L_{\text{cross}}$ 时，索引器自身的 $\alpha L^2$ 项重新成为瓶颈，预示下一代稀疏注意力需引入分层块初筛或近似树索引。

</div>

### 4.4 两阶段继续训练协议：稠密蒸馏热身 $\to$ 稀疏联合演化

直接对随机初始化的路由网络施加硬 Top-$k$ 截断极易引发梯度断流与长程能力崩塌。DeepSeek-V3.2 从成熟稠密 MLA 检查点（DeepSeek-V3.1-Terminus）出发，执行严谨的两阶段继续训练（Continued Training）：

1. **Stage 1：稠密热身阶段（Dense Warm-up via KL Distillation，约 2.1B tokens）**
   - 保持主注意力完全稠密并**冻结主干全部参数**，仅训练新增的 Lightning Indexer；
   - 将主 MLA 在全部 $H_q$ 个查询头上的真实注意力权重沿头维求和并作 $L_1$ 归一化，构造目标分布 $p_{t,:}$，以 KL 散度监督索引器对齐全局关注模式：
     $$\mathcal{L}_I = \sum_t D_{\text{KL}}\!\left(p_{t,:} \;\middle\|\; \text{softmax}\bigl(I_{t,:}\bigr)\right)$$
2. **Stage 2：稀疏继续训练阶段（Sparse Continued Training，约 943.7B tokens）**
   - 启用硬 Top-$k$（$k = 2048$）稀疏掩码并**解冻主干模型全部参数**，在长上下文语料上继续训练，随后接入大规模可扩展强化学习（Scalable RL）与大规模 Agentic 任务合成流水线；
   - **梯度隔离（Stop-Gradient）**：反向传播中切断索引器输入与主干计算图之间的梯度回传——主干模型仅受语言建模/RL 损失驱动，而索引器仅在被选中的稀疏集合 $\mathcal{S}_t$ 上以 KL 散度持续追踪主注意力的稀疏权重分布：
     $$\mathcal{L}_I^{\text{sparse}} = \sum_t D_{\text{KL}}\!\left(p_{t,\mathcal{S}_t} \;\middle\|\; \text{softmax}\bigl(I_{t,\mathcal{S}_t}\bigr)\right)$$

### 4.5 实测性能与推理生态红利

- **前沿推理与竞赛级精度**：DeepSeek-V3.2 在大幅削减长上下文算力的同时综合能力比肩 **GPT-5**；高算力版本 **DeepSeek-V3.2-Speciale** 超越 GPT-5 并追平 Gemini-3.0-Pro，在 **2025 年国际数学奥林匹克（IMO）** 与 **2025 年国际信息学奥林匹克（IOI）** 上双双夺得**金牌**。
- **零摩擦系统生态兼容**：每个 token 依然追加存储独立的 $(c_s^{KV}, k_s^R)$ 与 $k_s^I$，**完整保留 100% 逐 token 可切片性**，可直接复用 PagedAttention、RadixAttention 与 [Lecture 09](../lec09-context-management/) 分层缓存体系，彻底规避了 Hybrid SSM 的不可逆状态检查点难题。

---

## 五、统一系统坐标系：GQA vs DeepSeek MLA+DSA vs Hybrid (3:1 / 7:1)

为支持生产环境架构选型，下面在同一 64 层基线模型（$N_L = 64$，BF16 主计算 $b = 2\text{ B}$，FP8 索引 $b_I = 1\text{ B}$）下，建立三类架构的统一数学账本。

<div class="formula-card">

<div class="box-label">核心推导 7 · 三大架构的每 Token 显存、检查点体积与 Decode 带宽统一方程</div>

1. **Standard GQA**（$H_q = 64, H_{kv} = 8, d_h = 128$）：
   $$m_{\text{tok}}^{\text{GQA}} = N_L \cdot (2 H_{kv} d_h b) = 64 \times 4\text{ KB} = \mathbf{256\text{ KB/tok}}, \qquad M_{\text{GQA}}(128\text{K}) = \mathbf{32.00\text{ GB}}$$
   Decode 单步读取全量 $32.00\text{ GB}$，算术强度 $\text{AI}_{\text{GQA}} = 2G/b = \mathbf{8\text{ FLOPs/Byte}}$。

2. **DeepSeek MLA + DSA**（$d_c + d_h^R = 576$，BF16 存储；$d_I = 128$，FP8 存储；$k = 2048$）：
   $$m_{\text{tok}}^{\text{MLA+DSA}} = N_L \cdot \bigl((d_c + d_h^R)\, b + d_I b_I\bigr) = 64 \times (1{,}152 + 128)\text{ B} = \mathbf{80\text{ KB/tok}}, \qquad M_{\text{MLA+DSA}}(128\text{K}) = \mathbf{10.00\text{ GB}}$$
   （若潜向量亦采用 FP8 存储，单层单 token 降至 $704\text{ B}$，全模型仅 **$44\text{ KB/tok}$**。）
   Decode 单步 HBM 历史读取被拆为全序列 FP8 索引扫描（$128\text{K} \times 64 \times 128\text{ B} = 1.00\text{ GB}$）与稀疏主 MLA 读取（$2048 \times 64 \times 1{,}152\text{ B} = 144\text{ MB} \approx 0.141\text{ GB}$），合计 **$1.141\text{ GB/step}$**，相比 GQA 缩减 **$28.0\times$**！且 Sparse Gather 阶段全部 $H_q = 128$ 头共享同一 576 维潜向量，算术强度远高于 GQA。

3. **Hybrid Attention + Mamba / DeltaNet**（$N_L = N_A + N_M$，全注意力占比 $r = N_A / N_L$，$s_A = 4\text{ KB/tok/层}$，$S_M = 512\text{ KB/层}$，保存 $K$ 个检查点）：
   $$M_{\text{Hybrid}}(L, K) = L \cdot (N_A s_A) + K \cdot (N_M S_M)$$
   - **Hybrid 3:1**（如 Qwen3-Next，$N_A = 16, N_M = 48$）：线性 KV 仅 **$64\text{ KB/tok}$**；但每份检查点占 $48 \times 512\text{ KB} = \mathbf{24\text{ MB}}$（等价于 384 tokens 的注意力 KV）；$L = 128\text{K}, K = 1$ 时总占 **$8.02\text{ GB}$**。
   - **Hybrid 7:1**（如 Jamba，$N_A = 8, N_M = 56$）：线性 KV 锐减至 **$32\text{ KB/tok}$**（相对 GQA 缩减 **8×**）；但每份检查点高达 $56 \times 512\text{ KB} = \mathbf{28\text{ MB}}$（等价于 896 tokens 的注意力 KV）；$L = 128\text{K}, K = 1$ 时总占 **$4.03\text{ GB}$**。

</div>

### 5.1 三大范式全维度横向定标

| 对比维度 | Standard GQA（$H_{kv}=8$） | DeepSeek MLA + DSA（$k=2048$） | Hybrid 3:1（如 Qwen3-Next） | Hybrid 7:1（如 Jamba） |
| :--- | :--- | :--- | :--- | :--- |
| **每 Token 线性显存** | $256\text{ KB/tok}$ | $80\text{ KB/tok}$（BF16 KV + FP8 Idx） | $64\text{ KB/tok}$ | $32\text{ KB/tok}$ |
| **固定循环检查点体积** | $0$ | $0$ | $\sim 24\text{ MB / 检查点}$ | $\sim 28\text{ MB / 检查点}$ |
| **$L=128\text{K}$ 单请求总显存（$K=1$）** | $32.00\text{ GB}$ | $10.00\text{ GB}$ | $8.02\text{ GB}$ | $4.03\text{ GB}$ |
| **Prefill 核心计算复杂度** | $O(L^2)$ | 主计算 $O(L \cdot k)$ + 极小 $O(\alpha L^2)$ | $25\%\, O(L^2) + 75\%\, O(L)$ | $12.5\%\, O(L^2) + 87.5\%\, O(L)$ |
| **Decode 单步 HBM 历史读量** | $O(L)$（$32.0\text{ GB}$） | 主 KV $O(k)$ + 索引 $O(L d_I)$（$1.14\text{ GB}$） | $25\%\, O(L) + 75\%\, O(1)$ | $12.5\%\, O(L) + 87.5\%\, O(1)$ |
| **前缀缓存可切片性** | 100% 逐 token 可切片 | 100% 逐 token 可切片 | **SSM 层不可切片**（需 Marconi） | **SSM 层不可切片**（需 Marconi） |
| **精确 Needle / Copy 召回** | 无损精确 | 近乎无损（取决于 Top-$k$ 召回） | 靠 16 层全局注意力兜底 | 靠 8 层全局注意力兜底 |

### 5.2 Lecture 11 核心文献全景对照

| 论文 / 系统 | 课程定位 | 核心机制 | 状态表示形态 | 关键实测指标与边界 |
| :--- | :--- | :--- | :--- | :--- |
| **[Mamba](https://arxiv.org/abs/2312.00752)** (`2312.00752`) | 选读基石 | S6 输入选择性 + SRAM 融合并行结合律扫描 | 固定尺寸 $h_t \in \mathbb{R}^{D \times N}$ + `Conv1D` 缓冲 | 推理吞吐 **5×**；Mamba-3B 追平 6B Transformer；有损压缩限制精确复制 |
| **[Marconi](https://mlsys.org/virtual/2025/poster/3260)** (`MLSys 2025`) | 必读 1 | 三级命中分类 + 复用预测 + `FLOPs/Byte` 准入与解耦驱逐 | 连续 Attention KV 页 + 离散 SSM 检查点集 $\{c_k\}$ | Token 命中率最高 **34.4×**，TTFT 最高降 **71.1%**（-617 ms）；依赖复用局部性 |
| **[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)** (`2512.02556`) | 必读 2 | MLA 576 维潜向量 + FP8 ReLU Lightning Indexer + Top-$k$ 两阶段蒸馏 | 每 token 576 维压缩潜向量 + 紧凑 FP8 索引键 $k_t^I$ | 100% 可切片；Speciale 获 2025 IMO/IOI 金牌；$L \ge 1\text{M}$ 现索引器 $O(\alpha L^2)$ 尾部 |

> **与后续课程衔接**：解决了序列长度维度的状态与计算瓶颈后，[Lecture 12：Mixture of Experts](../lec12-moe-serving/) 将把视角转向参数量与稀疏激活维度——探讨 DeepSeek 等超大 MoE 模型在 Attention 与 Expert FFN 间的异构算力/访存解耦（MegaScale-Infer、Helix Parallelism 与 FlashMoE）。

---

## 六、实战自测与定量推导练习（含完整解析）

{% details 练习 1：GQA vs DeepSeek MLA+DSA vs Hybrid (7:1) 全模型显存账本与 Decode 带宽对比 %}
**题目**：考察一个 64 层（$N_L = 64$）大模型在上下文长度 $L = 131{,}072$（128K）下运行自回归 Decode（Batch Size $= 1$，BF16 主计算 $b = 2\text{ B}$）：
- **配置 A（Standard GQA）**：$H_q = 64, H_{kv} = 8, d_h = 128$。
- **配置 B（DeepSeek MLA + DSA）**：每层每 token 存储 $576$ 维压缩 KV 潜向量（BF16）与 $d_I = 128$ 维 FP8 索引键（$b_I = 1\text{ B}$）；DSA 固定选取 `index_topk` $= 2048$。
- **配置 C（Hybrid 7:1 Attention+Mamba）**：$N_A = 8$ 层 GQA（同配置 A 参数），$N_M = 56$ 层 Mamba（每层状态快照 $S_M = 512\text{ KB}$），保存 $K = 4$ 个离散前缀检查点。

**问题**：
1. 计算三种配置在 $L = 128\text{K}$ 下的单请求总缓存显存占用（单位 GB，精确到小数点后两位）。
2. 在单步 Decode（$q = 1$）中，忽略 Top-$k$ 排序本身的寄存器开销，计算配置 A 与配置 B 从 HBM 读取历史上下文状态的总数据量以及配置 B 相对配置 A 的 HBM 读带宽缩减倍率。

**参考解答**：
1. **单请求总缓存显存占用**：
   - **配置 A（GQA）**：单层单 token 占 $2 \times 8 \times 128 \times 2 = 4\text{ KB}$，全模型 $64 \times 4\text{ KB} = 256\text{ KB/tok}$：
     $$M_{\text{GQA}} = 131{,}072 \times 256\text{ KB} = 33{,}554{,}432\text{ KB} = \mathbf{32.00\text{ GB}}$$
   - **配置 B（MLA + DSA）**：单层单 token 占 $576 \times 2 + 128 \times 1 = 1{,}280\text{ B} = 1.25\text{ KB}$，全模型 $64 \times 1.25\text{ KB} = 80\text{ KB/tok}$：
     $$M_{\text{MLA+DSA}} = 131{,}072 \times 80\text{ KB} = 10{,}485{,}760\text{ KB} = \mathbf{10.00\text{ GB}}$$
     （其中 BF16 潜向量占 $9.00\text{ GB}$，FP8 索引键占 $1.00\text{ GB}$。）
   - **配置 C（Hybrid 7:1, $K = 4$）**：8 层 Attention 线性增量 $8 \times 4\text{ KB} = 32\text{ KB/tok}$；每份 Mamba 检查点 $56 \times 512\text{ KB} = 28\text{ MB}$：
     $$M_{\text{Hybrid}} = 131{,}072 \times 32\text{ KB} + 4 \times 28\text{ MB} = 4.00\text{ GB} + 0.109\text{ GB} \approx \mathbf{4.11\text{ GB}}$$

2. **单步 Decode HBM 历史读取量对比**：
   - **配置 A（GQA）**：完整扫描全部 128K 历史 KV，读取量 $= \mathbf{32.00\text{ GB/step}}$。
   - **配置 B（MLA + DSA）**：
     - 全序列 FP8 索引键扫描：$131{,}072 \times 64 \times 128\text{ B} = \mathbf{1.00\text{ GB}}$；
     - 主 MLA 稀疏 Gather 仅读取 $k = 2048$ 个 576 维 BF16 潜向量：$2048 \times 64 \times 1{,}152\text{ B} = 144\text{ MB} \approx \mathbf{0.141\text{ GB}}$；
     - 合计读取量 $= 1.00 + 0.141 = \mathbf{1.141\text{ GB/step}}$。
   - **HBM 读带宽缩减倍率**：$32.00 / 1.141 \approx \mathbf{28.0\times}$。
{% enddetails %}

{% details 练习 2：Marconi 混合检查点最优间距 $K^*$ 与 `FLOPs saved per byte` 准入驱逐决策 %}
**题目**：某 Hybrid 3:1 模型共 32 层（$N_A = 8$ 层 Attention，$N_M = 24$ 层 DeltaNet/SSM）。单层 Attention 每 token KV 占用 $s_A = 4\text{ KB}$，单层循环状态快照 $S_M = 1\text{ MB}$。系统正在服务一条长 $L = 16{,}384$ tokens 的文档前缀。设单 token 全模型 Prefill 算力代价归一化为 $c_{\text{tok}} = 1\text{ unit/tok}$，当前 HBM 影子价格 $\lambda = 2^{-10}\text{ unit/KB}$。

**问题**：
1. 求全模型单份 SSM 状态检查点体积 $N_M S_M$，并计算最优检查点数 $K^*$ 与最优间距 $\Delta^*$。
2. 前缀树中存在两个候选可缓存节点：
   - 节点 X：距父检查点 $\delta L_X = 256$ tokens，预测复用概率 $P_{\text{reuse}}(X) = 0.90$；
   - 节点 Y：距父检查点 $\delta L_Y = 4096$ tokens，预测复用概率 $P_{\text{reuse}}(Y) = 0.45$。
   计算两者的 `FLOPs saved per byte` 效用值 $U(X)$ 与 $U(Y)$（单位 $\text{unit/MB}$）。当 HBM 仅够保留一个节点时，Marconi 应准入哪一个？

**参考解答**：
1. 全模型单份 SSM 检查点体积：
   $$N_M S_M = 24 \times 1\text{ MB} = \mathbf{24\text{ MB}} = 24{,}576\text{ KB}$$
   计算 $\lambda N_M S_M = 2^{-10} \times 24{,}576 = 24\text{ units}$，代入闭式解：
   $$K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}} = \sqrt{\frac{1 \times 16{,}384}{2 \times 24}} = \sqrt{341.33} \approx \mathbf{18.48}$$
   取整后约放置 **$18$ 个检查点**，最优间距 $\Delta^* = 16{,}384 / 18 \approx \mathbf{910\text{ tokens}}$。

2. Attention 线性显存增量为 $N_A s_A = 8 \times 4\text{ KB} = 32\text{ KB/tok} = \frac{1}{32}\text{ MB/tok}$。代入 $U = \frac{P_{\text{reuse}} \cdot c_{\text{tok}} \delta L}{N_A s_A \delta L + N_M S_M}$（分母统一以 MB 计）：
   - **节点 X**（$\delta L_X = 256, P = 0.90$）：Attention 增量 $= 256 / 32 = 8\text{ MB}$，总边际显存 $= 8 + 24 = 32\text{ MB}$：
     $$U(X) = \frac{0.90 \times 256}{32} = \mathbf{7.20\text{ unit/MB}}$$
   - **节点 Y**（$\delta L_Y = 4096, P = 0.45$）：Attention 增量 $= 4096 / 32 = 128\text{ MB}$，总边际显存 $= 128 + 24 = 152\text{ MB}$：
     $$U(Y) = \frac{0.45 \times 4096}{152} \approx \mathbf{12.13\text{ unit/MB}}$$

   **工程结论**：虽然节点 X 复用概率是节点 Y 的 2 倍，但过短跨度使 24 MB 固定 SSM 快照成为主导分母，拉低单位字节收益；节点 Y 的 `FLOPs saved per byte` 高出 **68.5%**，Marconi 应准入节点 Y 并拒绝/优先剥离碎片节点 X。
{% enddetails %}

{% details 练习 3：DeepSeek-V3.2 DSA 成本系数 $\alpha$、加速比与索引器 $O(L^2)$ 盈亏平衡点 %}
**题目**：在 DeepSeek-V3.2 的 DSA 模块中，主 MLA 吸收态等效查询头数 $H_q = 128$，单头 QK/PV 等效维度和 $D_{\text{main}} = 256$（BF16）。FP8 Lightning Indexer 配置 $H_I = 64$ 头、维度 $d_I = 64$（FP8 相对 BF16 吞吐倍率 $\eta_{\text{FP8}} = 2$），Top-$k$ 固定为 $k = 2048$。

**问题**：
1. 计算索引器等效计算成本系数 $\alpha$，以及 $L = 32{,}768$（32K）与 $L = 131{,}072$（128K）时核心注意力阶段的理论加速比。
2. 当上下文超过多少 token 时，Lightning Indexer 自身的 $O(L^2)$ 计算耗时将反超 $O(L \cdot k)$ 稀疏主注意力？此时的渐近最大加速比天花板是多少？

**参考解答**：
1. 成本系数 $\alpha$：
   $$\alpha = \frac{H_I d_I}{\eta_{\text{FP8}} \cdot H_q D_{\text{main}}} = \frac{64 \times 64}{2 \times 128 \times 256} = \frac{4096}{65{,}536} = \frac{1}{16} = \mathbf{0.0625}$$
   代入 $\text{Speedup}(L) = \dfrac{1}{\alpha + 2k/L}$：
   - $L = 32{,}768$（32K）：$2k/L = 4096 / 32{,}768 = 0.125$，理论加速比 $= \dfrac{1}{0.0625 + 0.125} \approx \mathbf{5.33\times}$。
   - $L = 131{,}072$（128K）：$2k/L = 4096 / 131{,}072 = 0.03125$，理论加速比 $= \dfrac{1}{0.0625 + 0.03125} \approx \mathbf{10.67\times}$。

2. 令 $\alpha = 2k / L_{\text{cross}}$ 求临界交叉长度：
   $$L_{\text{cross}} = \frac{2k}{\alpha} = \frac{4096}{0.0625} = \mathbf{65{,}536\text{ tokens (64K)}}$$
   （若进一步精简索引通道使 $\alpha = 1/32$，交叉点推迟至 128K。）当 $L \to \infty$ 时，$2k/L \to 0$，加速比收敛于渐近天花板 $1/\alpha = \mathbf{16\times}$。
{% enddetails %}

{% details 练习 4：系统排错与架构诊断——Hybrid 前缀缓存与 MLA 吸收边界 %}
**问题**：
1. 某团队将 SGLang RadixAttention 直接套用在 `3:1` Hybrid（Gated DeltaNet + Full Attention）模型上，仅在每条请求末尾保存循环状态，结果在线上 RAG 多轮场景中观察到“Attention KV 命中率 82%，但整体 TTFT 几乎没有下降”。请从状态依赖关系解释根因，并指出需要改造的三个关键模块。
2. 为什么 DeepSeek MLA 不能对压缩潜向量 $c_s^{KV}$ 直接施加标准 RoPE 后再执行矩阵吸收？如果强行在推理期不采用矩阵吸收而是实时反解压 $K_s = W^{UK} c_s^{KV}, V_s = W^{UV} c_s^{KV}$，对 DSA 的细粒度 Token 级稀疏 Gather 会产生什么硬件后果？

**参考解答**：
1. **Hybrid 前缀缓存“假命中”根因**：
   - RAG 模板后半段或用户提问通常在 $p < L_c$ 处分叉。尽管 Radix 树匹配到了前 $p$ 个 token 的 Attention KV 页，但循环层（DeltaNet/Mamba）仅在 $L_c$ 处存有终态 $h_{L_c}$，且因转移矩阵奇异与中间激活已释放而无法回滚至 $h_p$；
   - 由于循环层与 Attention 层沿网络深度交替串联，第 $\ell$ 层循环层缺失 $h_p^{(\ell)}$ 意味着无法输出第 $\ell$ 层隐藏激活，下游所有层（包括 Attention 层）全部被迫从 token 0（或最近前置检查点）重新 Prefill，导致高 KV 匹配率完全无法转化为 TTFT 收益。
   - **改造三模块（Marconi 路径）**：(a) Radix 树节点元数据扩展为混合结构，记录离散检查点集合与三级命中判定；(b) 引入复用概率预测器，在 System Prompt / RAG 文档块边界选择性物化中间循环状态；(c) 将纯 LRU 驱逐替换为 `FLOPs saved per byte` 准入与解耦式检查点剥离机制。
2. **RoPE 解耦与反解压退化后果**：
   - 标准 RoPE 对查询和键施加位置相关的旋转矩阵 $R_t^\top R_s = R_{s-t}$，落在 $(W_i^{UQ} c_t^Q)^\top R_{s-t} (W_i^{UK} c_s^{KV})$ 中间；因 $R_{s-t}$ 随相对距离变化且不与权重矩阵交换，无法把 $W_i^{UK}$ 离线静态吸收进查询投影。因此 MLA 将位置敏感性剥离到独立的 64 维解耦共享键 $k_s^R$ 上。
   - 若放弃矩阵吸收而在 Gather 后反解压出全部 $H_q = 128$ 份高维 $K, V$，一方面每 token 临时显存/片上容量暴增一个数量级，另一方面每个头独立计算不再共享同一份 576 维读取，在 $B$ 较小的 Decode 稀疏 Gather 阶段会彻底丧失 MQA 级算术强度优势，退化为严重的带宽受限随机访存。
{% enddetails %}

<div class="takeaway">

**Lecture 11 系统设计总结**：没有任何序列状态表示能免费兼得全部系统特性。**Mamba / Hybrid SSM** 用 $O(1)$ 原地覆写状态换取了极致的解码显存与吞吐，却打破了 KV Cache 的无损可切片不变式，迫使缓存引擎必须如 **Marconi** 一般引入复用预测与 `FLOPs saved per byte` 效用管理；**DeepSeek-V3.2** 则验证了另一条正交路径——先用 **MLA** 将 KV 压缩为全头共享的 576 维潜向量并靠矩阵吸收拉高算术强度，再叠加 **FP8 ReLU Lightning Indexer** 与细粒度 Top-$k$ 选择，在不牺牲 100% 逐 token 可切片性与长程精确召回的前提下，将核心注意力计算压入 $O(L \cdot k)$ 区间。

</div>
