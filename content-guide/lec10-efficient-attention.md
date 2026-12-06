在 AI 推理基础设施的技术栈中，**Lecture 10**（Wed Apr 29: *Efficient Attention*）位于硬件物理极限与上层调度系统的交汇点：一旦底层注意力内核将 $O(N^2)$ 中间矩阵写入 HBM，或在变长异构批处理下触发严重的 SM 负载失衡，上层的连续批处理、PD 分离（[Lecture 06](../lec06-disaggregation/)）与上下文缓存（[Lecture 09](../lec09-context-management/)）都将失去底层吞吐支撑。本精学指南对应 Stanford CS349D Spring 2026 第 10 讲，从 GPU 存储层级与计算单元配比的第一性原理出发，系统拆解两篇必读论文——**FlashAttention**（NeurIPS 2022，`arXiv:2205.14135`）与 **FlashInfer**（MLSys 2025 Best Paper，`arXiv:2501.01005`），以及两篇选读前沿论文——**FlashAttention-3**（NeurIPS 2024，`arXiv:2407.08608`）与 **FlashAttention-4**（March 2026，`arXiv:2603.05451`），完整补全 Online Softmax、反向 Softmax Jacobian、Blackwell SFU 周期比与 Cascade 带宽收益的中间数学推导，并直接映射至 `CS349D-MiniEngine` [Milestone 2](../milestone2-paged-kv/) 的 FlashInfer 集成源码。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. IO 感知基石（FlashAttention &amp; FA2）</div>
    <p>击穿 $O(N^2)$ HBM 带宽墙：SRAM 分块融合、Online Softmax 归纳不变式、反向重算 Jacobian 与 FA2 寄存器常驻累加器。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. Hopper 异步流水（FA3 · <code>sm_90</code>）</div>
    <p>解决 FA2 在 H100 仅 35% 利用率困境：TMA/WGMMA Warp 专业化、双 Warpgroup Ping-Pong 掩盖 SFU 与 FP8 Hadamard 非相干量化。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. Blackwell 非对称缩放（FA4 · <code>sm_100</code>）</div>
    <p>破解 TC 翻倍而 SFU 停滞的 2× 指数墙：全异步 <code>tcgen05</code>、FMA 多项式仿真 <code>exp2</code>、条件重缩放、TMEM + 2-CTA 与 CuTe-DSL。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 统一推理内核（FlashInfer）</div>
    <p>以 Block-Sparse Row（BSR）统合 Paged/Ragged/Radix 共享前缀树，<code>plan()</code>/<code>run()</code> 解耦兼顾负载均衡与 CUDA Graph，直驱 MiniEngine M2。</p>
  </div>
</div>

### 本讲四篇核心文献演进全景

| 论文 | 课程定位 | 目标 GPU 微架构 | 主导硬件/系统矛盾 | 核心机制与实测突破 |
| :--- | :--- | :--- | :--- | :--- |
| **FlashAttention** (`arXiv:2205.14135`) | **必读（Required）** | Ampere (A100, `sm_80`) | $O(N^2)$ 中间矩阵读写被锁死在 HBM 带宽墙 | SRAM 分块 + Online Softmax + 反向重算 + Block-Sparse；HBM IO 降至 $\Theta(N^2 d^2 / M)$，GPT-2 训练 3× 加速 |
| **FlashInfer** (`arXiv:2501.01005`) | **必读（Required）** | Ampere / Hopper / Blackwell | 异构 KV 布局（Paged / Ragged / 前缀树）、变长 SM 失衡与 CUDA Graph 冲突 | 统一 BSR 抽象 + Cascade 分解 + `plan()`/`run()` 持久化调度 + JIT 模板；ITL 降 29–69%，长上下文降 28–30% |
| **FlashAttention-3** (`arXiv:2407.08608`) | **选读（Optional）** | Hopper (H100, `sm_90`) | 同步执行导致 FA2 在 H100 上利用率仅 ~35% | TMA + WGMMA Warp 专业化 + Warpgroup Ping-Pong + FP8 Hadamard 量化；FP16 达 740 TFLOPS（75%），FP8 逼近 1.2 PFLOPS |
| **FlashAttention-4** (`arXiv:2603.05451`) | **选读（Optional）** | Blackwell (B200 / GB200, `sm_100`) | **非对称硬件缩放**：BF16 Tensor Core 翻倍，SFU `exp2` 与 SMEM 带宽停滞 | 全异步 `tcgen05` UMMA + FMA 多项式 `exp2` + 条件重缩放 + TMEM / 2-CTA + Python CuTe-DSL；B200 达 1,613 TFLOPS（71%） |

---

## 一、硬件第一性原理：GPU 存储层级与标准注意力的 HBM 带宽墙

自注意力算子的优化史本质上是**算子计算流对 GPU 硬件瓶颈迁移的持续追踪**。理解四代演进之前，必须先建立三代主流 GPU 的片外带宽、片上存储与算术单元配比基准。

### 1.1 三代数据中心 GPU 的关键微架构参数对照

| 硬件维度 | NVIDIA A100 SXM (`sm_80`) | NVIDIA H100 SXM5 (`sm_90`) | NVIDIA B200 (`sm_100`) | 瓶颈演化含义 |
| :--- | :--- | :--- | :--- | :--- |
| **HBM 容量 / 带宽** | 40–80 GB / 1.5–2.0 TB/s | 80 GB HBM3 / 3.35 TB/s | 192 GB HBM3e / ~8.0 TB/s | 片外带宽增长远慢于 Tensor Core 算力 |
| **片上 SRAM / TMEM** | ~192 KB SMEM/SM（~19 TB/s 聚合） | 228 KB SMEM/SM + TMA 硬件搬运 | 228 KB SMEM/SM + **256 KB TMEM/SM** | 片上带宽比 HBM 高约一个数量级 |
| **BF16/FP16 Tensor Core 峰值** | 312 TFLOPS | 989 TFLOPS（4,096 FLOPs/cycle/SM） | ~2,250 TFLOPS（**8,192 FLOPs/cycle/SM**） | Blackwell 单 SM 矩阵算力直接翻倍 |
| **FP8 Tensor Core 峰值** | 不支持 | 1,979 TFLOPS | ~4,500 TFLOPS | 低精度放大量化离群点敏感度 |
| **SFU `exp2` 吞吐** | 16 ops/cycle/SM | 16 ops/cycle/SM | **仍约 16 ops/cycle/SM** | **非对称缩放**：指数单元未随 TC 翻倍 |
| **BF16 Roofline 拐点 $I_{\text{ridge}}$** | ~156 FLOPs/Byte | ~295 FLOPs/Byte | ~281 FLOPs/Byte | 低于拐点的逐元素/归约算子被死锁在访存墙 |

### 1.2 标准注意力的 HBM IO 账本与无 IO 感知近似方法的失效

给定单个注意力头的输入矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$（序列长度 $N$，头维度 $d$，单元素字节数 $b$），标准缩放点积注意力按三步计算：

$$S = \frac{1}{\sqrt{d}} Q K^\top \in \mathbb{R}^{N \times N}, \qquad P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

<div class="formula-card">

<div class="box-label">定量拆解 · 未融合标准注意力的 HBM 访存量与算术强度坍塌</div>

在 PyTorch 等未融合（Unfused）执行路径中，每一步均启动独立 CUDA Kernel 并经由片外 HBM 交换中间张量：

1. **Kernel 1（$S = QK^\top / \sqrt{d}$）**：读取 $Q, K$（$2Nd$ 元素），写出 $S$（$N^2$ 元素）；计算量 $2 N^2 d$ FLOPs。
2. **Kernel 2（Mask + Softmax + Dropout）**：从 HBM 读取 $S$（$N^2$ 元素），写回归一化概率矩阵 $P$（$N^2$ 元素；若 Mask、Softmax、Dropout 分离则读写多达 $4N^2 \sim 6N^2$ 元素）；有效浮点运算仅约 $5 N^2$ FLOPs。
3. **Kernel 3（$O = PV$）**：读取 $P$（$N^2$ 元素）与 $V$（$Nd$ 元素），写出 $O$（$Nd$ 元素）；计算量 $2 N^2 d$ FLOPs。

合计前向 HBM 读写元素量至少为 $4 N d + 4 N^2 = \Theta(Nd + N^2)$（字节数 $b(4Nd + 4N^2)$）。考察 **Kernel 2（Softmax）** 的算术强度：

$$I_{\text{softmax}} = \frac{5 N^2\text{ FLOPs}}{2 b N^2\text{ Bytes}} = \frac{2.5}{b}\text{ FLOPs/Byte} \xrightarrow{b = 2\text{ (BF16)}} \mathbf{1.25\text{ FLOPs/Byte}} \ll I_{\text{ridge}}^{\text{A100}} = 156$$

即使合并全部三个 Kernel 估算整体算术强度，当长序列满足 $N \gg d$ 时：

$$I_{\text{standard-attn}} = \frac{4 N^2 d + 5 N^2}{b(4 N d + 4 N^2)} \xrightarrow{N \gg d} \frac{d}{b}$$

当 $d = 64,\; b = 2$ 时，整体算术强度天花板被压死在 **$32\text{ FLOPs/Byte}$**，远低于 A100 的 $156$ 与 H100 的 $295$。Tensor Core 绝大部分周期都在空等 $N \times N$ 矩阵在 HBM 与 SM 之间往返。

</div>

<div class="intuition-box">

**第一性原理结论 · 为什么早期 FLOPs 近似注意力常常跑不赢标准实现？**

Linformer、Performer、Reformer 等早期近似方法聚焦于把理论计算复杂度从 $O(N^2 d)$ 压低到 $O(N d^2)$ 或 $O(N \log N)$，却忽略了 GPU 性能由 **算力 + 片外 IO** 双约束决定。只要近似算法引入额外的投影矩阵读写、随机哈希查表（非合并访存）或无法融合的中间张量物化，其 HBM 访存延迟反而会淹没省下的 FLOPs，导致墙钟时间（Wall-Clock Time）无加速甚至变慢。真正的破局点是 **IO 感知（IO-Awareness）**：精确控制每个字节在慢速 HBM 与高速片上 SRAM 之间的跨层迁移次数。

</div>

---

## 二、必读论文一：FlashAttention 与 FA1 → FA2 算子演进（NeurIPS 2022）

**文献出处**：Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022, [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)。

FlashAttention 在保持**精确数学输出**（零近似误差）的前提下，依靠三项紧耦合机制彻底消除对 $N \times N$ 矩阵的 HBM 物化：**片上 SRAM 分块融合**、**Online Softmax 单遍递推**以及**反向传播激活重算**。

### 2.1 SRAM 分块融合与块尺寸容量约束

设单 SM 可供注意力算子使用的片上 SRAM 容量为 $M$（以元素个数计，满足 $M \ge 4d$）。将 $Q, O$ 沿序列维划分为 $T_r = \lceil N / B_r \rceil$ 个行块（每块 $B_r \times d$），将 $K, V$ 划分为 $T_c = \lceil N / B_c \rceil$ 个列块（每块 $B_c \times d$）。分块尺寸由片上并发驻留容量约束直接导出：

$$B_c = \left\lceil \frac{M}{4 d} \right\rceil, \qquad B_r = \min\!\left(\left\lceil \frac{M}{4 d} \right\rceil,\; d\right)$$

**容量核算**：内层计算窗口需在 SRAM 中同时驻留 4 份特征块（$Q_i, O_i \in \mathbb{R}^{B_r \times d}$，$K_j, V_j \in \mathbb{R}^{B_c \times d}$）以及局部分数/概率块 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$。由于 $B_r \le B_c$ 且 $B_r \le d$，片上总元素占用满足：

$$2 B_r d + 2 B_c d + B_r B_c \le 2 B_c d + 2 B_c d + d B_c = 5 B_c d = \Theta(M)$$

在单一融合内核中，$S_{ij} = Q_i K_j^\top / \sqrt{d}$、因果掩码、逐行 Softmax、Dropout 与 $O_i$ 累加全部锁在 SRAM 内完成，**全程零次向 HBM 写出 $S_{ij}$ 或 $P_{ij}$**。

### 2.2 Online Softmax 单遍递推的数学归纳法严格证明

标准安全 Softmax（Safe Softmax）需要两遍扫描整行分数 $x \in \mathbb{R}^N$：第一遍求全局最大值 $m^* = \max_k x_k$ 防止指数上溢，第二遍计算指数和 $\ell^* = \sum_k e^{x_k - m^*}$ 与输出 $O^* = \frac{1}{\ell^*} \sum_k e^{x_k - m^*} V[k,:]$。当 $K, V$ 按列块 $j = 1, \dots, T_c$ 分批流式载入 SRAM 时，后续分块尚未可见。FlashAttention 基于 Milakov & Gimelshein（2018）的在线规约思想，仅维护两个 $O(N)$ 行统计量 $(m_i, \ell_i)$ 实现严格单遍精确计算。

<div class="formula-card">

<div class="box-label">严格推导 · Online Softmax 分块单遍不变式与结合律合并证明</div>

考察单行 Query 对应的注意力分数向量 $x = [x^{(1)}, x^{(2)}, \dots, x^{(T_c)}] \in \mathbb{R}^N$（每块 $x^{(j)} \in \mathbb{R}^{B_c}$）与对应值块 $V_1, \dots, V_{T_c} \in \mathbb{R}^{B_c \times d}$。我们在处理完前 $j$ 个分块后维护状态三元组 $(m^{(j)}, \ell^{(j)}, O^{(j)})$，要求对任意 $j \in \{1, \dots, T_c\}$ 严格满足如下**循环不变式**：

1. $m^{(j)} = \max_{1 \le t \le j} \max_{1 \le k \le B_c} x_k^{(t)}$（前 $j$ 块精确最大值）；
2. $\ell^{(j)} = \sum_{t=1}^{j} \sum_{k=1}^{B_c} e^{x_k^{(t)} - m^{(j)}}$（以 $m^{(j)}$ 为基准的精确指数和）；
3. $O^{(j)} = \frac{1}{\ell^{(j)}} \sum_{t=1}^{j} \sum_{k=1}^{B_c} e^{x_k^{(t)} - m^{(j)}} V_t[k,:]$（截断至前 $j$ 块的精确注意力输出）。

**基例（$j = 1$）**：载入第 1 块，令 $m^{(1)} = \max_k x_k^{(1)}$，$\tilde{P}^{(1)} = e^{x^{(1)} - m^{(1)}}$，$\ell^{(1)} = \sum_k \tilde{P}_k^{(1)}$，$O^{(1)} = \frac{1}{\ell^{(1)}} \tilde{P}^{(1)} V_1$。三条不变式显然成立。

**归纳步（$j - 1 \to j$）**：假设不变式对 $j - 1$ 成立。载入第 $j$ 块后，在片上计算局部统计量：

$$m_{\text{loc}}^{(j)} = \max_k x_k^{(j)}, \qquad \tilde{P}^{(j)} = e^{x^{(j)} - m_{\text{loc}}^{(j)}}, \qquad \tilde{\ell}^{(j)} = \sum_k \tilde{P}_k^{(j)}$$

更新全局最大值 $m^{(j)} = \max\!\left(m^{(j-1)},\, m_{\text{loc}}^{(j)}\right)$。定义两个重缩放系数 $\alpha = e^{m^{(j-1)} - m^{(j)}}$ 与 $\beta = e^{m_{\text{loc}}^{(j)} - m^{(j)}}$。因为 $m^{(j)} \ge m^{(j-1)}$ 且 $m^{(j)} \ge m_{\text{loc}}^{(j)}$，恒有 $\alpha, \beta \in (0, 1]$，**指数永不为正，绝对不会发生浮点上溢**。将前 $j$ 块分母按前 $j-1$ 块与第 $j$ 块拆项：

$$\begin{aligned}
\ell^{(j)} &= \sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j)}} + \sum_k e^{x_k^{(j)} - m^{(j)}} \\
&= e^{m^{(j-1)} - m^{(j)}} \underbrace{\sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j-1)}}}_{\ell^{(j-1)}} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \underbrace{\sum_k e^{x_k^{(j)} - m_{\text{loc}}^{(j)}}}_{\tilde{\ell}^{(j)}} \\
&= \alpha\, \ell^{(j-1)} + \beta\, \tilde{\ell}^{(j)}
\end{aligned}$$

同理展开前 $j$ 块的未归一化输出分子 $\ell^{(j)} O^{(j)}$：

$$\begin{aligned}
\ell^{(j)} O^{(j)} &= \sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j)}} V_t[k,:] + \sum_k e^{x_k^{(j)} - m^{(j)}} V_j[k,:] \\
&= e^{m^{(j-1)} - m^{(j)}} \left(\ell^{(j-1)} O^{(j-1)}\right) + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \left(\tilde{P}^{(j)} V_j\right)
\end{aligned}$$

两边同除以 $\ell^{(j)}$，即得矩阵分块形式的精确递推公式：

$$O_i^{\text{new}} = \operatorname{diag}(\ell_i^{\text{new}})^{-1} \left( \operatorname{diag}(\ell_i^{\text{old}})\, e^{m_i^{\text{old}} - m_i^{\text{new}}}\, O_i^{\text{old}} + e^{m_{ij} - m_i^{\text{new}}}\, \tilde{P}_{ij} V_j \right)$$

当迭代到达 $j = T_c$ 时，必有 $m^{(T_c)} = m^*$、$\ell^{(T_c)} = \ell^*$，故 **$O^{(T_c)} \equiv O^*$ 在实数域上严格恒等**。

**推论（结合律与跨 CTA 并行归约）**：上述递推满足结合律——将第 $j$ 块替换为任意独立子区间 $B$ 的统计三元组 $(m^{(B)}, \ell^{(B)}, O^{(B)})$，与子区间 $A$ 的 $(m^{(A)}, \ell^{(A)}, O^{(A)})$ 合并：

$$m = \max\!\left(m^{(A)}, m^{(B)}\right), \qquad O = \frac{e^{m^{(A)} - m}\ell^{(A)} O^{(A)} + e^{m^{(B)} - m}\ell^{(B)} O^{(B)}}{e^{m^{(A)} - m}\ell^{(A)} + e^{m^{(B)} - m}\ell^{(B)}}$$

若改用标量 Log-Sum-Exp 统计量 $L^{(A)} = m^{(A)} + \ln \ell^{(A)}$ 与 $L^{(B)} = m^{(B)} + \ln \ell^{(B)}$（令 $L = \ln(e^{L^{(A)}} + e^{L^{(B)}})$），合并权重简化为 $w_A = \sigma(L^{(A)} - L^{(B)})$ 与 $w_B = 1 - w_A$（$\sigma$ 为 Sigmoid）。这正是 **Split-KV（FlashDecoding）** 与 **FlashInfer Cascade Attention** 跨线程块精确合并的统一数学底座。

</div>

### 2.3 反向传播重算与 Softmax Jacobian 梯度严格推导

训练前向阶段若保存 $S, P$ 供反向求导，激活显存仍高达 $O(N^2)$。FlashAttention 在 HBM 中**仅保存输出 $O \in \mathbb{R}^{N \times d}$、每行标量 Log-Sum-Exp 统计量 $L = m + \ln \ell \in \mathbb{R}^N$**（以及重放 Dropout 掩码所需的 PRNG Seed），将激活显存从 $O(N^2)$ 压缩至 $O(N)$。反向传播收到上游梯度 $dO \in \mathbb{R}^{N \times d}$ 时，在 SRAM 内逐块重算 $S_{ij} = \frac{1}{\sqrt{d}} Q_i K_j^\top$，并直接通过 $P_{ij} = \exp(S_{ij} - L_i)$ 恢复精确归一化概率（因为 $\exp(S_{ij} - m_i - \ln \ell_i) = e^{S_{ij} - m_i} / \ell_i$，无需重做行归约）。

<div class="formula-card">

<div class="box-label">补全推导 · 从 Softmax Jacobian 导出 $D_i = \operatorname{rowsum}(dO_i \odot O_i)$</div>

设损失函数为 $\mathcal{L}$，已知上游梯度 $dO = \frac{\partial \mathcal{L}}{\partial O} \in \mathbb{R}^{N \times d}$。由前向关系 $O = P V$，根据矩阵微积分链式法则立得：

$$dV = P^\top dO, \qquad dP = dO\, V^\top$$

关键难点在于由 $dP$ 反推 $dS$（跨越逐行 $\operatorname{softmax}$）。固定第 $i$ 行，记行向量 $p_i = \operatorname{softmax}(s_i)$，其 Jacobian 矩阵元素为：

$$\frac{\partial P_{ik}}{\partial S_{ij}} = P_{ij}\left(\delta_{jk} - P_{ik}\right)$$

其中 $\delta_{jk}$ 为 Kronecker 符号（$j=k$ 时为 $1$，否则为 $0$）。按链式法则对列指标 $k$ 求和：

$$\begin{aligned}
dS_{ij} &= \sum_{k=1}^{N} dP_{ik} \frac{\partial P_{ik}}{\partial S_{ij}} \\
&= \sum_{k=1}^{N} dP_{ik}\, P_{ij}(\delta_{jk} - P_{ik}) \\
&= P_{ij} \left( dP_{ij} - \sum_{k=1}^{N} P_{ik}\, dP_{ik} \right)
\end{aligned}$$

注意到括号中的标量项 $D_i \triangleq \sum_{k=1}^{N} P_{ik} dP_{ik}$ 若直接按定义计算，似乎需要完整的整行 $P_{i,:}$ 和 $dP_{i,:}$。将其中的 $dP_{ik} = \sum_{r=1}^{d} dO_{ir} V_{kr}$ 代入并交换求和次序：

$$\begin{aligned}
D_i &= \sum_{k=1}^{N} P_{ik} \left(\sum_{r=1}^{d} dO_{ir} V_{kr}\right) \\
&= \sum_{r=1}^{d} dO_{ir} \underbrace{\left(\sum_{k=1}^{N} P_{ik} V_{kr}\right)}_{O_{ir}} \\
&= \sum_{r=1}^{d} dO_{ir}\, O_{ir} = \operatorname{rowsum}\!\left(dO \odot O\right)_i
\end{aligned}$$

这一代数恒等式极其关键：**$D_i$ 完全独立于 $P$ 与 $S$**！因此可在反向内核启动前或分块内直接以 $O(Nd)$ 代价算好全部 $D_i$，随后在分块循环中无依赖地完成全部局部梯度更新：

$$dV_j \mathrel{+}= P_{ij}^\top dO_i, \qquad dP_{ij} = dO_i V_j^\top, \qquad dS_{ij} = P_{ij} \odot (dP_{ij} - D_i)$$

$$dQ_i \mathrel{+}= \frac{1}{\sqrt{d}}\, dS_{ij} K_j, \qquad dK_j \mathrel{+}= \frac{1}{\sqrt{d}}\, dS_{ij}^\top Q_i$$

</div>

从 Roofline 视角看，反向重算虽然多做了一次 $Q_i K_j^\top$ 的 Tensor Core 矩阵乘，却省掉了读取与写出 $O(N^2)$ 矩阵的昂贵 HBM 流量——本质上是**用富余的 Tensor Core 算力槽位去置换最稀缺的 HBM 带宽与显存容量**，因此不仅显存占用从 $O(N^2)$ 降至 $O(N)$，端到端反向墙钟时间反而显著缩短。

### 2.4 HBM IO 复杂度证明、下界最优性与 FA1 vs FA2 循环反转

<div class="formula-card">

<div class="box-label">定理证明 · FlashAttention 的 $\Theta(N^2 d^2 / M)$ HBM IO 复杂度与最优性下界</div>

**上界证明**：在 FA1（外层遍历 $K_j, V_j$，内层遍历 $Q_i, O_i$）的调度下：

1. 外层循环共执行 $T_c = \lceil N / B_c \rceil$ 步，整个过程中 $K, V \in \mathbb{R}^{N \times d}$ 的每一块仅从 HBM 读入 SRAM 一次，总访存量为 $2Nd = \Theta(Nd)$；
2. 每次外层循环内部，内层循环遍历全部 $T_r = \lceil N / B_r \rceil$ 个行块，读取 $Q_i$、读回并写回 $O_i$（以及 $O(B_r)$ 的统计量），单次外层迭代的 HBM 访存量为 $\Theta(Nd)$；
3. 合并两项并代入分块尺寸 $B_c = \Theta(M / d)$：

$$\text{IO}_{\text{FA}} = \Theta\!\left(Nd + T_c \cdot Nd\right) = \Theta\!\left(\frac{N}{B_c} \cdot Nd\right) = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

**典型数量级检验**：取 $d = 64$、片上可用 SRAM $M = 100\text{ KiB} = 51{,}200$ 个 FP16 元素，则缩减因子为：

$$\frac{d^2}{M} = \frac{4096}{51200} = \mathbf{0.08} \ll 1$$

相比标准注意力的 $\Theta(N^2)$，HBM 读写量直接下降一个数量级以上。

**下界最优性（Red-Blue Pebble Game）**：论文将 GPU 的两级存储抽象为红蓝鹅卵石博弈（红色代表有限容量 $M$ 的片上 SRAM，蓝色代表无限容量的片外 HBM），证明对于任意在 SRAM 内执行精确注意力的算法，只要 $M \in [\Omega(d^2), O(Nd)]$，其 HBM 访存次数必受下界 $\Omega(N^2 d^2 / M)$ 约束。因此 FlashAttention 在渐近意义上**达到信息论 IO 最优**。

</div>

**FA1 到 FA2 的关键重构：内外循环顺序反转**

虽然 FA1 达到了渐近最优，但在常数因子与硬件并行度上存在显著浪费。**FlashAttention-2** 通过反转内外循环并重构累加器存储，将实测吞吐进一步推高约 **2×**：

| 对比维度 | FlashAttention-1（外层 $K,V$，内层 $Q$） | FlashAttention-2（外层 $Q$，内层 $K,V$） |
| :--- | :--- | :--- |
| **累加器 $O_i$ 生命周期** | 每次外层步结束后必须写回 HBM，下一轮再读回 | 全程常驻片上高速**寄存器**，整个内循环零 HBM 读写 |
| **归一化时机** | 每次内层步均乘以 $\operatorname{diag}(\ell_i^{\text{new}})^{-1}$ 做除法 | 维护未归一化累加器 $\tilde{O}_i$，仅在扫描完所有 $K_j, V_j$ 后**末尾统一除一次 $\ell_i$** |
| **HBM 写流量（$O$ 矩阵）** | 约 $T_c \cdot Nd$ 次读 + $T_c \cdot Nd$ 次写（写放大 $T_c\times$） | 仅写入 $1 \times Nd$（$Q$ 也仅读 $1$ 次；$K,V$ 只读流式扫描 $T_r$ 次） |
| **序列维并行与 Warp 切分** | 长序列单头只能靠外层/单块串行，且 Warp 切分 $K$ 需 SMEM 归约 $O$ | 沿 $T_r$ 个 $Q_i$ 块天然无依赖并行；Warp 切分 $Q$（Split-Q），完全消除 Warp 间 SMEM 通信 |

### 2.5 Block-Sparse FlashAttention 与 NeurIPS 2022 实测结果

在分块框架下，只需引入块级稀疏掩码 $\tilde{M} \in \{0, 1\}^{T_r \times T_c}$（非零块占比 $s \in (0, 1]$）并在循环中直接跳过 $\tilde{M}_{ij} = 0$ 的零块，即可得到 **Block-Sparse FlashAttention**，其 HBM IO 复杂度按稀疏度线性缩减：

$$\text{IO}_{\text{BlockSparse-FA}} = \Theta\!\left(s \cdot \frac{N^2 d^2}{M}\right)$$

| 基准任务（NeurIPS 2022） | 序列长度 | 对比基线 | 实测收益 |
| :--- | :--- | :--- | :--- |
| **BERT-large 端到端训练** | 512 | MLPerf 1.1 训练世界纪录 | 端到端墙钟时间提速 **15%** |
| **GPT-2 端到端训练** | 1K（扩展至更长上下文） | HuggingFace / Megatron-LM | **3×** 训练加速；长上下文使困惑度（Perplexity）改善 **0.7** |
| **Long-Range Arena（LRA）** | 1K–4K | 标准注意力与近似基线 | **2.4×** 加速；长文档分类准确率提升 **6.4 个百分点** |
| **Path-X / Path-256 极限长序列** | **16K / 64K** | 此前所有标准 Transformer 均随机猜测 | 首次突破随机门槛：**61.4%**（16K）与 **63.1%**（64K） |

**遗留的工程瓶颈**：FA1/FA2 解决了 Ampere 架构的 HBM 带宽墙，却留下两道尚未解决的难题：（1）在 Hopper 与 Blackwell 上，同步搬运与非矩阵乘单元（SFU）的停顿让新一代 Tensor Core 严重空转（引出 **FA3 / FA4**）；（2）在生产级自回归推理中，Decode 阶段每请求 $N_q = 1$ 导致沿 $Q$ 切分时大批 SM 闲置，且面临 Paged KV、前缀树与 CUDA Graph 兼容难题（引出 **FlashInfer**）。

---

## 三、选读论文一与二：FA3（Hopper）→ FA4（Blackwell）微架构瓶颈转移

从 Ampere（`sm_80`）到 Hopper（`sm_90`）再到 Blackwell（`sm_100`），GPU 硬件的演进并非所有功能单元等比缩放。注意力内核的主导瓶颈发生了清晰的**三阶段转移**：

<div class="compare-grid">
  <div class="compare-card">
    <h4>FA1 / FA2 · Ampere (<code>sm_80</code>)</h4>
    <p><strong>主导瓶颈</strong>：片外 HBM 带宽墙（$O(N^2)$ 物化）。<br><strong>核心原语</strong>：<code>cp.async</code> + 同步 <code>mma</code>。<br><strong>破局手段</strong>：SRAM 分块 + Online Softmax + FA2 寄存器常驻 $\tilde{O}_i$。</p>
  </div>
  <div class="compare-card">
    <h4>FA3 · Hopper (<code>sm_90</code>)</h4>
    <p><strong>主导瓶颈</strong>：同步气泡使 FA2 在 H100 利用率仅 <strong>35%</strong>。<br><strong>核心原语</strong>：TMA + <code>wgmma</code> + <code>setmaxnreg</code>。<br><strong>破局手段</strong>：Warp 专业化 + WG0/WG1 Ping-Pong + FP8 Hadamard。</p>
  </div>
  <div class="compare-card">
    <h4>FA4 · Blackwell (<code>sm_100</code>)</h4>
    <p><strong>主导瓶颈</strong>：<strong>非对称缩放</strong>（TC 翻倍，SFU/SMEM 停滞）。<br><strong>核心原语</strong>：<code>tcgen05</code> (UMMA) + TMEM + 2-CTA。<br><strong>破局手段</strong>：FMA 多项式 <code>exp2</code> + 条件重缩放 + Python CuTe-DSL。</p>
  </div>
</div>

### 3.1 FlashAttention-3（Hopper `sm_90`，NeurIPS 2024）：异步流水与 FP8 非相干量化

**文献出处**：Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, NeurIPS 2024, [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)。

#### 性能诊断：为何 FA2 在 H100 上仅跑出 35% 算力？

将 FA2 直接部署在 H100 SXM5（FP16 峰值 ~989 TFLOPS）上时，实测算力仅约 **350 TFLOPS（35% 利用率）**。根因在于同步执行模型与 Hopper 异步硬件原语严重错配：

1. 所有 Warp 同步串行执行“加载分块 $\to$ `mma` 矩阵乘 $\to$ SFU Softmax 归约”，在执行低吞吐的 SFU `exp2` 与共享内存规约期间，庞大昂贵的 Tensor Core 彻底停转产生算力气泡（Bubble）；
2. 未能利用 Hopper 新增的硬件异步拷贝引擎 **TMA（Tensor Memory Accelerator）** 与以 128 线程（4 个 Warp）协同异步发射的 **WGMMA（Warpgroup MMA）**。

#### 三大核心技术

1. **Warp 专业化（Warp Specialization）与寄存器重分配**：将单个 CTA 内的 Warpgroup 划分为两类专职角色：
   - **Producer Warpgroup**：仅负责地址计算与发射 TMA 异步描述符，将后续 $(K_j, V_j)$ 分块流式搬入共享内存（SMEM）的**多级环形缓冲区**，通过硬件异步事务屏障（`mbarrier`）通知消费者。因为不执行矩阵乘与 Softmax，它通过 `setmaxnreg` 指令将富余寄存器动态让渡给消费者；
   - **Consumer Warpgroup**：获得更大寄存器配额以承载大 Tile 与双缓冲累加器，专门异步发射 `wgmma` 完成 $QK^\top$ 与 $PV$ 矩阵乘，彻底重叠访存延迟与算术执行。
2. **Inter-Warpgroup Ping-Pong 与 Intra-Warpgroup 细粒度重叠**：在同一 CTA 内启动两个 Consumer Warpgroup（WG0 与 WG1），通过命名屏障（Named Barriers）强制二者错相进入硬件单元——当 WG0 占据 Tensor Core 突击 `wgmma` 时，WG1 正在 SFU 执行前一轮分块的 `exp2` 与行规约；下一相位角色互换。块内同时叠加 **Intra-Warpgroup WGMMA-Softmax 重叠**（让上一组的 $PV$ GEMM 与下一组的 Softmax 并行），将 Tensor Core 占空比推至极限。
3. **FP8 分块量化与非相干处理（Block Quantization & Incoherent Processing）**：Hopper FP8（E4M3）峰值高达 1,979 TFLOPS，但 E4M3 仅有 3 位尾数（最大表示值 448），LLM 注意力激活中常见的通道级离群点（Outliers）会拉爆整张量缩放因子 $\text{scale} = \max(|X|)/448$，导致其余正常通道集体下溢为零。

<div class="formula-card">

<div class="box-label">数学机理 · FP8 分块量化与 Walsh-Hadamard 非相干处理的无损降噪</div>

FA3 将两项机制组合应用于 FP8 量化路径：

1. **分块量化（Block Quantization）**：在每个 $(B_r \times d)$ 或 $(B_c \times d)$ SRAM 分块加载边界独立计算局部缩放因子，防止远端 Token 的极端离群点污染当前分块的量化分辨率。
2. **非相干处理（Hadamard 正交旋转）**：在量化为 FP8 前，对 $Q, K$ 右乘随机正交矩阵 $H = D \cdot H_d$（$D$ 为随机 $\pm 1$ 对角符号矩阵，$H_d$ 为归一化 Walsh-Hadamard 矩阵，满足 $H H^\top = I$，可借蝶形网络以 $O(d \log d)$ 快速计算）：

$$Q' = Q H, \qquad K' = K H \implies Q' K'^\top = Q (H H^\top) K^\top = Q K^\top$$

内积在数学上**严格零失真**。而对于任意集中于单一维度的尖锐离群向量 $x = [C, 0, \dots, 0]^\top$（$\|x\|_\infty = C$），经 $H$ 变换后每个分量的绝对值均摊为：

$$\|H x\|_\infty = \frac{C}{\sqrt{d}}$$

在 $d = 128$ 时，极端峰值被均匀扩散并压低超过 **$11\times$**，分块内元素分布逼近各向同性高斯分布，从而把 E4M3 量化数值误差实测降低 **2.6×**。

</div>

**H100 SXM5 实测性能**：FP16 较 FA2 加速 **1.5–2.0×**，达到 **740 TFLOPS（75% 峰值利用率）**；FP8 实测算力逼近 **1.2 PFLOPS（1,200 TFLOPS）**，且数值误差较基线 FP8 注意力降低 **2.6×**。

---

### 3.2 FlashAttention-4（Blackwell `sm_100`，March 2026）：破解非对称硬件缩放

**文献出处**：Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*, March 2026, [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)。

当集群迁移至 **NVIDIA Blackwell（B200 / GB200, `sm_100`）** 时，GPU 首次遭遇剧烈的**非对称硬件缩放（Asymmetric Hardware Scaling）**：单 SM 的 BF16 Tensor Core 算力翻倍至 `8,192 FLOPs/cycle`（整卡峰值 ~2.25 PFLOPS），而负责指数运算的 **SFU（`MUFU.EX2`，~16 ops/cycle/SM）**、共享内存带宽与标量 ALU 基本原地踏步。

#### 定量推导：为何 Blackwell 会突然爆发 2× SFU 指数墙？

<div class="formula-card">

<div class="box-label">核心推导 · Hopper vs Blackwell 的 SFU-to-TC 周期瓶颈比 $\rho_{\text{SFU/TC}}$</div>

考察前向传播单个分块 $(B_r, B_c, d)$ 的内循环计算窗口：

- **Tensor Core 总工作量**：$S_{ij} = Q_i K_j^\top$（$2 B_r B_c d$ FLOPs）与 $\tilde{O}_i \mathrel{+}= \tilde{P}_{ij} V_j$（$2 B_r B_c d$ FLOPs），合计 **$4 B_r B_c d$ FLOPs**。
- **SFU 最低工作量**：对 $S_{ij}$ 的全部 $B_r B_c$ 个元素执行硬件指数指令 `MUFU.EX2`（利用 $e^x = 2^{x \log_2 e}$），需 **$B_r B_c$ 次 SFU 操作**（尚未计入行 `max` 规约与重缩放乘法）。

设单 SM 的 BF16 Tensor Core 峰值吞吐为 $T_{\text{TC}}$（FLOPs/cycle/SM），SFU 吞吐为 $T_{\text{SFU}}$（ops/cycle/SM），两者理想执行周期为：

$$t_{\text{TC}} = \frac{4 B_r B_c d}{T_{\text{TC}}}, \qquad t_{\text{SFU}} = \frac{B_r B_c}{T_{\text{SFU}}}$$

定义 **SFU-to-TC 周期瓶颈比** $\rho_{\text{SFU/TC}}$（分块尺寸 $B_r B_c$ 在分子分母中精确消去，瓶颈完全由硬件配比与头维度 $d$ 决定）：

$$\rho_{\text{SFU/TC}} = \frac{t_{\text{SFU}}}{t_{\text{TC}}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$$

代入 H100（$T_{\text{TC}} = 4096,\; T_{\text{SFU}} = 16$）与 B200（$T_{\text{TC}} = 8192,\; T_{\text{SFU}} = 16$）：

- **Hopper H100（$d = 128$）**：$\rho_{\text{SFU/TC}}^{\text{H100}}(128) = \frac{4096}{4 \times 128 \times 16} = \mathbf{0.50}$。SFU 仅占 Tensor Core 周期的 **50%**，因此 FA3 用双 Warpgroup Ping-Pong 即可将 SFU 完全掩盖在 `wgmma` 之后。
- **Blackwell B200（$d = 128$）**：$\rho_{\text{SFU/TC}}^{\text{B200}}(128) = \frac{8192}{4 \times 128 \times 16} = \mathbf{1.00}$。纯 `exp2` 一项即 **100% 塞满** 整个 Tensor Core 窗口，任何规约、重缩放或发射气泡都会立刻把 Tensor Core 拖入等待。
- **Blackwell B200（$d = 64$）**：$\rho_{\text{SFU/TC}}^{\text{B200}}(64) = \frac{8192}{4 \times 64 \times 16} = \mathbf{2.00}$。**SFU 耗时是 Tensor Core 的 2 倍！** 即使数据搬运零延迟，只要所有 `exp2` 都走硬件 SFU，Tensor Core 的理论利用率硬上限也被直接腰斩至 **50%**。

</div>

#### 四大协同创新技术

1. **全异步 `tcgen05`（UMMA）流水线与超大 Tile**：Blackwell 第五代 Tensor Core 指令 `tcgen05.mma`（UMMA）支持**单线程（Single-Thread）异步发射**，由硬件状态机全权驱动而不锁定整个 Warpgroup，FA4 据此重构了更深的多级异步流水线并放大 Tile 尺寸，充分摊销控制流开销。
2. **软件仿真 FMA 多项式 `exp2` 与条件 Softmax 重缩放**：针对拥堵的硬件 SFU 与大量空闲的通用 FP32 FMA（融合乘加）单元，FA4 实施了跨算术单元的负载均衡与冗余消除：

<div class="formula-card">

<div class="box-label">底层数学 · FMA 多项式仿真 `exp2` 与条件重缩放的精确性证明</div>

**（1）IEEE-754 位级重构的 FMA 多项式 `exp2`**：将注意力缩放与自然底数转换合并为 $y = x \cdot \frac{\log_2 e}{\sqrt{d}}$，拆分为整数部分与小数部分：

$$y = n + f, \qquad n = \lfloor y \rfloor \in \mathbb{Z}, \qquad f = y - n \in [0, 1)$$

于是 $2^y = 2^n \cdot 2^f$。在光滑区间 $[0, 1)$ 上，用 3–4 阶极小极大（Minimax）多项式按秦九韶（Horner）展开逼近 $2^f$：

$$p(f) = c_0 + f\!\left(c_1 + f\!\left(c_2 + c_3 f\right)\right)$$

仅需 3 条 FP32 `FFMA` 指令即可达到接近单精度的逼近精度；随后将整数 $n$ 左移 23 位直接加到 IEEE-754 单精度浮点数的指数域（相当于乘以 $2^n$），即可得到 $2^y$。设分流比例为 $\beta$ 的元素走 FMA 路径、$(1-\beta)$ 走硬件 `MUFU.EX2`，只要满足：

$$(1 - \beta)\,\rho_{\text{SFU/TC}} \le 1 \implies \beta \ge 1 - \frac{1}{\rho_{\text{SFU/TC}}}$$

硬件 SFU 就不再成为关键路径瓶颈（如 B200 $d=64$ 时只需 $\beta \ge 50\%$）。

**（2）条件 Softmax 重缩放（Conditional Rescaling）**：标准 Online Softmax 在每载入一个新分块 $(K_j, V_j)$ 时，只要 $m_{ij} > m_i^{\text{old}}$ 哪怕微小波动，就会对整个 $B_r \times d$ 累加器 $\tilde{O}_i$ 执行逐元素乘法重缩放，消耗海量 FMA 与寄存器带宽。FA4 设定正阈值 $\tau > 0$，维护参考基准 $m_i^{\text{ref}}$：
- **当 $m_{ij} - m_i^{\text{ref}} \le \tau$ 时**：**保持 $m_i^{\text{ref}}$ 不变，完全跳过 $\tilde{O}_i$ 重缩放**，直接以旧基准累加 $\tilde{\ell}_i \mathrel{+}= \sum_k e^{x_k^{(j)} - m_i^{\text{ref}}}$ 与 $\tilde{O}_i \mathrel{+}= \sum_k e^{x_k^{(j)} - m_i^{\text{ref}}} V_j[k,:]$；
- **仅当 $m_{ij} - m_i^{\text{ref}} > \tau$ 时**：才更新 $m_i^{\text{ref}} \leftarrow m_{ij}$ 并触发一次重缩放。

**为什么这在数学上依然精确且无溢出？** 因为当前块所有元素的偏移指数满足 $x_k^{(j)} - m_i^{\text{ref}} \le m_{ij} - m_i^{\text{ref}} \le \tau$，在 FP32 中只要 $\tau$ 取合理常数（如 $e^\tau$ 远低于 FP32 最大值 $\approx 3.4 \times 10^{38}$），绝对不会上溢；同时分子 $\tilde{O}_i$ 与分母 $\tilde{\ell}_i$ 始终共享**同一个基准 $m_i^{\text{ref}}$**，末尾执行 $\tilde{O}_i / \tilde{\ell}_i$ 时公共因子 $e^{-m_i^{\text{ref}}}$ 精确相消！

</div>

3. **Blackwell TMEM 常驻与协同 2-CTA MMA 模式**：Blackwell 每 SM 新增 **256 KB 专用 Tensor Memory（TMEM）**。FA4 将 $S_{ij}$ 与 $O_i$ 累加器直接常驻 TMEM，既彻底解放通用寄存器文件，又绕过 SMEM 带宽瓶颈；在反向传播中，启用 **2-CTA Cooperative Mode** 让集群内相邻两个 CTA 协同执行单条 `tcgen05` 指令并共享各自 SMEM 操作数，直接将操作数 SMEM 流量减半，并显著削减跨 CTA 对全局 $dQ$ 的 `atomicAdd` 原子加写竞争。
4. **纯 Python CuTe-DSL 工程化**：告别编译耗时数十分钟的 C++ / CUTLASS 模板元编程，FA4 全部使用嵌入 Python 的 **CuTe-DSL** 编写，在保留对 TMEM、`tcgen05`、TMA 与寄存器布局指令级控制的同时，将内核编译速度提升 **20–30×**。

#### FA3 vs FA4 片上流水线对比

```text
[FA3 · Hopper sm_90：双 Warpgroup Ping-Pong 掩盖 50% SFU]
  Producer WG (低寄存器):  [ TMA Load K0,V0 ] ──▶ [ TMA Load K1,V1 ] ──▶ [ TMA Load K2,V2 ]
  Consumer WG0 (Tensor):   [   WGMMA QK0 + PV0   ]   [  SFU exp2  ]   [   WGMMA QK2 + PV2   ]
  Consumer WG1 (Tensor):      [  SFU exp2  ]   [   WGMMA QK1 + PV1   ]   [  SFU exp2  ]
                                              ▲ Ping-Pong 消除 TC 气泡 (740 TFLOPS / 75%)

[FA4 · Blackwell sm_100：UMMA + TMEM + FMA 仿真 exp2 打破 2x SFU 墙]
  TMA Producer           :  [ Async TMA -> SMEM (更大 Tile) ]
  Single-Thread UMMA     :  [ tcgen05 QK^T -> TMEM ] ──▶ [ tcgen05 PV -> TMEM (全异步满载) ]
  Softmax / Rescale      :  ├─ 硬件 SFU (MUFU.EX2): 计算 (1-β) 比例的 exp2
                            ├─ FP32 FMA 多项式仿真: 计算 β 比例的 exp2 (n 位移 + p(f) FFMA)
                            └─ 条件重缩放: 仅当 m_ij - m_ref > τ 时触发 O 乘法校正
  Backward (2-CTA Mode)  :  [ CTA_0 + CTA_1 协同 tcgen05 ] ──▶ SMEM 减半 & 压低 dQ atomicAdd 竞争
```

**B200（`sm_100`, BF16）实测性能**：实测算力高达 **1,613 TFLOPS（占峰值 71%）**，较高度优化的闭源库 **cuDNN 9.13 快 1.3×**，较编译器方案 **Triton 快 2.7×**，且编译速度提升 **20–30×**。

---

## 四、必读论文二：FlashInfer — 生产级推理服务的统一可定制注意力引擎（MLSys 2025 Best Paper）

**文献出处**：Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang 等, *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*, MLSys 2025 Best Paper, [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)。

### 4.1 生产级在线推理引擎的三重系统难题

FlashAttention 系列围绕规整的稠密张量设计，而进入 SGLang、vLLM（[Lecture 03](../lec03-serving-engines/)）、MLC-Engine 与本课程的 `CS349D-MiniEngine` 后，注意力内核必须同时面对三类生产级难题：

1. **KV Cache 存储布局高度异构**：
   - **Ragged / Packed Prefill**：批次内不同长度的提示词拼接为一维紧凑扁平张量，以累积偏移 `qo_indptr` 划界；
   - **Paged KV Cache**：KV 按页大小 $P$（如 16 或 32 tokens）离散分配，通过间接页表 `kv_indices` 寻址；
   - **共享前缀树（Radix Tree / SGLang）与多分支并行采样（SpecInfer）**：多个请求共享系统提示词、RAG 文档或投机验证树祖先，重复读取物理页将白白浪费数倍 HBM 带宽；
   - **混合批处理（Chunked Prefill + Decode）**：同一迭代同时包含 $q > 1$ 的预填充块与 $q = 1$ 的解码请求。为每种组合单独手写 CUDA 内核会引发组合爆炸。
2. **极度变长序列的 SM 负载失衡（Wave Quantization & Straggler）**：同一批次内若混入 64 token 短对话与 64K token 长文档，按“每请求固定 CTA 数”调度会让处理短请求的 SM 迅速空转，少数处理 64K KV 的 SM 拖垮整步尾延迟。
3. **动态调度与 CUDA Graph 静态图约束的根本冲突**：Decode 单步内核极短，必须用 CUDA Graph 消除 Python 与内核发射开销；但 CUDA Graph 要求每次重放时的 **Grid 维度、Kernel 函数指针与输入缓冲区显存地址恒定不变**，与连续批处理每步动态变化的序列长度和 Split-KV 切分数直接冲突。

### 4.2 统一 Block-Sparse Row（BSR）抽象、布局权衡与 Cascade Attention

FlashInfer 的核心洞察是：**Paged KV Cache、Ragged Tensor、因果掩码、滑动窗口掩码、投机解码树掩码乃至 Radix Tree 多级共享前缀，全部可统一表达为块稀疏行（Block-Sparse Row, BSR）格式的稀疏注意力矩阵**。

- **页表即 BSR 索引**：将批次拼接为全局逻辑矩阵时，Query 维由 `qo_indptr` 切分，KV 维以物理页大小 $P$ 为块宽，而引擎天然维护的 `kv_indptr`（每请求累积页数前缀和）、`kv_indices`（扁平物理页号）与 `kv_last_page_len`（尾页有效 token 数）**直接就是 BSR 行指针与列索引**，无需任何格式转换。
- **`NHD` vs `HND` 页内布局权衡**：

| 物理页池张量形状 | 内存连续维度 | 写入优势（`append_paged_kv_cache`） | 读取优势（Attention Kernel） | 典型选型 |
| :--- | :--- | :--- | :--- | :--- |
| **`NHD`**：`(num_pages, page_size, H_kv, d)` | 同一 Token 的所有 KV 头连续 | 与模型投影输出 `(T, H_kv, d)` 形状直接对齐，单次合并写 | 同一头跨 Token 访存存在跨步 | `CS349D-MiniEngine` 默认采用 |
| **`HND`**：`(num_pages, H_kv, page_size, d)` | 同一 KV 头内连续 $P$ 个 Token 连续 | 写入新 Token 需按头跨步散列 | Tensor Core 单头向量化连续加载最优 | 极长上下文吞吐敏感场景 |

- **可组合格式与 Cascade Attention**：面对多级共享前缀树（例如：系统提示词 $\to$ RAG 知识库 $\to$ 私有对话后缀），FlashInfer 将复杂树状注意力矩阵分解为**多个独立的 BSR 层级**——共享前缀层把全部 $B$ 个请求的 Query 打包成矩阵，对共享 KV 仅从 HBM 读取一次；私有后缀层各自独立扫描；最后利用第 2.2 节导出的精确 LSE 结合律合并多层输出。

<div class="formula-card">

<div class="box-label">定量模型 · FlashInfer Cascade Attention 的 HBM 带宽缩减与算术强度跃迁</div>

设并发批次含 $B$ 个解码请求，共享长为 $L_p$ 的公共前缀，各自拥有长为 $L_s$ 的私有后缀；模型有 $H_q$ 个 Query 头、$H_{kv}$ 个 KV 头（GQA 分组比 $G = H_q / H_{kv}$）、头维度 $d$、元素字节数 $b$。

1. **独立 Paged Decode 基线**：每个请求独立读取完整 $(L_p + L_s)$ KV，单层总 HBM 读字节数与算术强度分别为：

$$V_{\text{base}} = 2 B (L_p + L_s) H_{kv} d b, \qquad I_{\text{base}} = \frac{4 H_q d (L_p + L_s)}{2 H_{kv} d b (L_p + L_s)} = \frac{2 G}{b}$$

以 Qwen3-4B（$G = 4,\; b = 2$）为例，$I_{\text{base}} = \mathbf{4\text{ FLOPs/Byte}}$，被死锁在访存墙上。

2. **Cascade 两级分解 + LSE 归约**：
   - **Level 1（共享前缀 BSR）**：将 $B$ 条请求的 Query 合并为 $(B \cdot G) \times d$ 矩阵，对共享前缀 $(K_p, V_p)$ 仅读取 **1 次**，输出 $(O^{(1)}, L^{(1)})$，算术强度放大 $B$ 倍：

   $$I_{\text{cascade}}^{(1)} = \frac{4 B H_q d L_p}{2 H_{kv} d b L_p} = \frac{2 B G}{b}$$

   - **Level 2（私有后缀 BSR）**：各请求独立读取私有后缀 $(K_{s,r}, V_{s,r})$，输出 $(O^{(2)}, L^{(2)})$；
   - **精确合并**：按 LSE 结合律 $m = \max(m^{(1)}, m^{(2)})$ 合并得到严格无损输出。

3. **总 HBM 读流量缩减倍率**：

$$\text{Reduction} = \frac{2 B (L_p + L_s) H_{kv} d b}{2 (L_p + B L_s) H_{kv} d b} = \frac{B(L_p + L_s)}{L_p + B L_s}$$

代入 $B = 64,\; L_p = 8192,\; L_s = 512$：$\text{Reduction} = \frac{64 \times 8704}{8192 + 32768} = \mathbf{13.6\times}$，同时 Level 1 算术强度从 $4$ 跃升至 $256\text{ FLOPs/Byte}$，成功把共享前缀计算从 Memory-Bound 推进 Compute-Bound。

</div>

### 4.3 `plan()` / `run()` 两阶段解耦、负载均衡调度与 JIT 模板

```text
生产级混合批次输入 (Ragged Queries + Radix Tree 共享前缀 + Paged KV Pool)
  ├─ Req 0: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S0 ] (长 64K)
  ├─ Req 1: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S1 ] (长 128)
  └─ Req 2: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S2 ] (长 256)
                │
                ▼  每步前向开始前，CPU 侧执行 1 次 wrapper.plan(...)（跨全部 L 层摊销）
  ┌──────────────────────────────────────────────────────────────────────┐
  │ 1. BSR 抽象与 Composable Formats 分层：                              │
  │    - Level 1 (共享前缀 BSR): B 个 Query 打包为 (B*G, d), 只读 1 次 P0│
  │    - Level 2 (私有后缀 BSR): 各自经 kv_indptr/kv_indices 索引私有页  │
  │ 2. Load-Balanced Split-KV 装箱：                                     │
  │    - 长序列 Req 0 拆为多个均匀 Tile 工作单元，与短序列均衡映射到恒定  │
  │      数量的 Persistent CTA 工作队列                                  │
  │    - 调度元数据写入构造期绑定的固定地址静态 GPU Workspace Buffer     │
  └──────────────────────────────────────────────────────────────────────┘
                │
                ▼  Layer 0 .. L-1 依次执行（Eager 或 CUDA Graph Replay 内）
  ┌──────────────────────────────────────────────────────────────────────┐
  │ append_paged_kv_cache(..., kv_layout="NHD")                          │
  │ ──▶ wrapper.run(q_v, (k_pool, v_pool))                               │
  │     ├─ 恒定 Grid/Block 启动 Persistent CTA 消费静态工作队列          │
  │     └─ 跨 CTA LSE Merge 内核精确归约 Split-KV 与 Cascade 多级输出    │
  └──────────────────────────────────────────────────────────────────────┘
```

<div class="callout">

**工程铁律 · 为什么 `plan()` 绝对不能放进 CUDA Graph 录制区间？**

CUDA Graph 录制的是固定 GPU 虚拟内存地址与固定 Grid/Block 启动维度的核函数序列，严禁图内出现动态显存分配、动态 Grid 变化或主机-设备同步。连续批处理每步的序列长度与 Split-KV 切分数都在动态变化，因此必须在图重放**之前**由主机端执行一次 `wrapper.plan(...)`，将最新任务队列原地写入构造期绑定的静态缓冲区；随后图内的 `wrapper.run(...)` 始终以恒定 Grid 启动持久化 CTA，从固定指针读取最新调度表，从而在动态变长服务下实现 **100% CUDA Graph 兼容**。

</div>

**可定制模板与按需 JIT 编译**：现代模型在注意力变体上高度分化（不同 GQA 组比 $G$、RoPE 融合、ALiBi 偏置、Gemma-2 Logit Soft-Capping `tanh` 截断、Sliding Window 滑动窗口、FP8/INT4 KV 实时反量化、自定义树掩码等）。预编译（AOT）所有正交组合会导致 `.so` 体积膨胀至数 GB 且编译数小时。FlashInfer 将内核抽象为参数化 CUDA 模板，允许通过 `LogitsTransform` / `MaskFunctor` 等函数子在 Score 与 Softmax 之间零分支开销地注入定制逻辑，并在运行时仅针对当前模型的实际组合执行 **Just-In-Time（JIT）编译**并缓存二进制。

**MLSys 2025 实测收益**：相比编译器生成的注意力后端，将 Token 间延迟（ITL）降低 **29–69%**；长上下文推理延迟降低 **28–30%**；并行生成 / 多分支采样端到端提速 **13–17%**，已成为 **SGLang、vLLM V1 与 MLC-Engine** 的核心注意力引擎。

### 4.4 交互图谱：2025–2026 注意力内核与混合架构技术坐标

下面卡片将本讲核心的 **FlashAttention-4**（硬件微架构层）与 **FlashInfer**（服务引擎内核层），与下一讲 [Lecture 11](../lec11-hybrid-llms/) 将深入的 **DeepSeek-V3.2 DSA**（细粒度稀疏算法层）和 **Marconi**（混合 SSM 状态缓存层）放在同一坐标系下对照。点击四个按钮切换方案，重点观察：**目标硬件/架构维度不同时，瓶颈如何从片上 SFU、异构 KV 布局一路转向稀疏索引选择与不可切片的循环状态**。

<div data-widget="cs349d-attn-matrix"></div>

---

## 五、直连课程实战：`CS349D-MiniEngine` Milestone 2 源码解剖

在课程官方仓库 `upstream-miniengine`（详见 [Milestone 2 实战页面](../milestone2-paged-kv/)）中，分页注意力默认后端即采用 FlashInfer（`--attention-backend flashinfer`，默认页池布局 `kv_layout="NHD"`）。`miniengine/engine.py` 与 `miniengine/model.py` 给出了教科书级的生产集成实现：

### 5.1 Eager 模式与 CUDA Graph 模式双路径拆解

1. **引擎初始化（`PagedEngine.__init__`，`engine.py`）**：
   - 预分配共享工作区张量 `self._fi_workspace`（默认 `flashinfer_workspace_mb=128`），分别实例化 `BatchPrefillWithPagedKVCacheWrapper` 与 `BatchDecodeWithPagedKVCacheWrapper`；
   - 若启用 `--cuda-graph`，则为每个批量大小桶（`1, 2, 4, 8, 16, 32`）预分配固定地址的静态元数据字典 `self._fi_graph_buffers[bs]`（包含 `kv_indptr`、`kv_indices`、`kv_last_page_len`、`positions`、`batch_indices`），并以 `use_cuda_graph=True` 绑定构建桶专属的 `self._fi_graph_wrappers[bs]`。
2. **Eager 逐层执行（`_fi_kwargs_decode` + `model.py`）**：
   - 在模型前向开始前，`_fi_kwargs_decode` 计算追加新 token 后的长度 `new_lens = [s.cache_seq_len + 1 for s in states]`，构建 CSR/BSR 索引张量 `kv_indptr`、`kv_indices` 与尾页有效长度 `kv_last_page_len = [((n - 1) % ps) + 1 for n in new_lens]`；
   - 调用一次 `self._fi_decode_wrapper.plan(...)` 生成跨 36 层共享的负载均衡调度表，打包为 `FlashInferContext`（`model.py` 第 35 行）传给 `model.forward`；
   - 在 `model.py` 的每一层注意力完成 RoPE 后，先调用 `flashinfer.append_paged_kv_cache(k_v, v_v, ..., kv_layout="NHD")` 将新 K/V 散列写入全局静态页池，随即执行 `out = fi_ctx.wrapper.run(q_v, (k_pool, v_pool))`。
3. **CUDA Graph 捕获与重放（`PagedGraphRunner._capture_flashinfer` & `_run_flashinfer`）**：
   - **捕获期（`_capture_flashinfer`）**：用最坏情况（每个槽位占满 `max_pages` 个 `self.scratch` 页）在图外执行一次 `wrapper.plan(...)`，并赋予 `bufs["positions"] = torch.arange(bs)` 保证各槽位写入 `scratch` 页内的不同偏移；预热 3 次后将完整 36 层的 `append_paged_kv_cache` + `wrapper.run` 录制为 `torch.cuda.CUDAGraph()`。
   - **重放期（`_run_flashinfer`）**：每步 Decode 将 $B$ 条真实请求页表与 $n_{\text{pad}} = bs - B$ 条填充槽位（指向 `self.scratch` 且 `positions.extend(range(n_pad))`）原地 `.copy_()` 写入 `bufs`，在图外调用 `wrapper.plan(...)` 刷新内部调度队列，最后直接 `g["graph"].replay()`——彻底消除 36 层 Python 与内核发射开销。

### 5.2 高效注意力内核工程选型决策表

| 场景与硬件约束 | 推荐内核 / 技术组合 | 核心系统依据 |
| :--- | :--- | :--- |
| **Ampere（A100 / L4）长序列训练与规整 Prefill** | **FlashAttention-2**（外层 $Q$ + 寄存器常驻 $\tilde{O}_i$） | 消除 $O(N^2)$ HBM 物化并压低 $O$ 写流量 $T_c\times$，接近 `sm_80` 算力上限 |
| **Hopper（H100）高吞吐 Prefill / 训练 / FP8 推理** | **FlashAttention-3**（TMA + WGMMA Ping-Pong + Hadamard FP8） | 释放异步原语将利用率从 35% 推至 75%（740 TFLOPS），FP8 降噪 2.6× |
| **Blackwell（B200 / GB200）极限吞吐训练与 Prefill** | **FlashAttention-4**（`tcgen05` + FMA `exp2` + TMEM + 2-CTA） | 破解 $\rho_{\text{SFU/TC}} \ge 1$ 的非对称缩放墙，达 1,613 TFLOPS（71%） |
| **生产在线服务（Paged KV + 共享前缀 + CUDA Graph）** | **FlashInfer**（BSR + Cascade + `plan()`/`run()` + JIT） | 统一异构布局、消除变长 SM 失衡、100% 兼容 CUDA Graph 且复用前缀 |

<div class="takeaway">

**架构师核心检查表**：排查推理系统的注意力层瓶颈时，按自底向上的三层顺序定位：（1）**片外 IO 层**：是否发生 $O(N^2)$ 物化或共享前缀的 $B\times$ 重复 HBM 读取（分别用 FlashAttention 分块与 FlashInfer Cascade 根除）？（2）**片上流水层**：Tensor Core 停顿是由同步访存气泡导致（Hopper 需 TMA/WGMMA Warp 专业化），还是被停滞的 SFU `exp2` 拖垮（Blackwell 需 FMA 多项式分流与条件重缩放）？（3）**服务调度层**：动态变长批次是否触发 Wave Quantization 或破坏 CUDA Graph 静态地址不变式（需用 `plan()`/`run()` 图外规划 + 持久化 CTA + `scratch` 互异槽位保护）？

</div>

---

## 六、深度推导与工程自测题

{% details 练习 1：Blackwell FA4 的 SFU 周期瓶颈比、FMA 卸载下界与条件重缩放精确性 %}

**题目**：假设在 NVIDIA B200（`sm_100`）GPU 上，单 SM 的 BF16 Tensor Core 峰值吞吐为 $T_{\text{TC}} = 8192\text{ FLOPs/cycle}$，硬件 SFU `MUFU.EX2` 吞吐为 $T_{\text{SFU}} = 16\text{ ops/cycle}$。

1. 分别计算头维度 $d = 128$ 与 $d = 64$ 时，若所有 `exp2` 均由硬件 SFU 执行，对应的周期瓶颈比 $\rho_{\text{SFU/TC}}$ 及 Tensor Core 理论利用率硬上限。
2. 当 $d = 64$ 时，采用 FA4 的 FMA 多项式仿真技术将比例 $\beta$ 的 `exp2` 分流至 FP32 FMA 单元并行执行，求使剩余硬件 SFU 不再拖慢 Tensor Core 的最小卸载比例 $\beta_{\min}$。
3. 证明 FA4 的**条件 Softmax 重缩放**（仅当 $m_{ij} - m_i^{\text{ref}} > \tau$ 时更新 $m_i^{\text{ref}}$ 并缩放 $\tilde{O}_i$）在实数算术下输出严格恒等于标准 Softmax，且不会在跳过重缩放时触发指数上溢。

**参考解答**：

1. 代入 $\rho_{\text{SFU/TC}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$：
   - **$d = 128$**：$\rho_{\text{SFU/TC}} = \frac{8192}{4 \times 128 \times 16} = \mathbf{1.00}$。仅纯 `exp2` 已 100% 占满 Tensor Core 窗口，计入行 `max`、重缩放与发射气泡后，TC 利用率必然显著跌破 100%。
   - **$d = 64$**：$\rho_{\text{SFU/TC}} = \frac{8192}{4 \times 64 \times 16} = \mathbf{2.00}$。硬件 SFU 耗时是 Tensor Core 的 **2 倍**，单个分块总周期下界为 $t_{\text{SFU}} = 2 t_{\text{TC}}$，Tensor Core 理论利用率硬上限被直接腰斩至 **50%**。
2. 分流比例 $\beta$ 至 FMA 单元后，硬件 SFU 仅处理 $(1 - \beta)$ 比例元素，耗时为 $(1 - \beta) t_{\text{SFU}}$。要求其不超过 Tensor Core 窗口 $t_{\text{TC}}$：

   $$(1 - \beta) \cdot \rho_{\text{SFU/TC}}(64) \le 1 \implies (1 - \beta) \cdot 2 \le 1 \implies \beta \ge \mathbf{50\%}$$

   因此 $d = 64$ 下至少需将 **50% 以上** 的 `exp2` 卸载至 FMA 路径（并辅以条件重缩放释放 FMA 吞吐）。
3. **精确性与防溢出证明**：设全部 $T_c$ 块扫描完毕时的最终基准值为 $m_i^{\text{final}}$。在任意块 $j$ 处，若未触发重缩放，其分子与分母均乘以统一基准 $e^{-m_i^{\text{ref}}}$；后续某步触发重缩放将基准更新为 $m_i^{\text{new}}$ 时，历史分子 $\tilde{O}_i$ 与分母 $\tilde{\ell}_i$ 会同步乘以 $e^{m_i^{\text{ref}} - m_i^{\text{new}}}$。归纳可知扫描结束时：

   $$\tilde{\ell}_i = \sum_{j,k} e^{x_k^{(j)} - m_i^{\text{final}}}, \qquad \tilde{O}_i = \sum_{j,k} e^{x_k^{(j)} - m_i^{\text{final}}} V_j[k,:]$$

   相除时公共因子 $e^{-m_i^{\text{final}}}$ 严格消去，$\tilde{O}_i / \tilde{\ell}_i \equiv O^*$。防溢出性：跳过重缩放的条件保证当前块任意元素满足 $x_k^{(j)} - m_i^{\text{ref}} \le m_{ij} - m_i^{\text{ref}} \le \tau$，故 $\exp(x_k^{(j)} - m_i^{\text{ref}}) \le e^\tau$ 有严格上界，只要取适当常数 $\tau$ 即永不溢出 FP32。

{% enddetails %}

{% details 练习 2：Online Softmax 数值验算与 FA1 vs FA2 的精确 HBM 流量拆解 %}

**题目**：设单行 Query 的注意力分数分两块到达（每块 $B_c = 2$）：第一块 $x^{(1)} = [1.0, 3.0]$，值向量（标量简化）$V_1 = [2.0, 4.0]^\top$；第二块 $x^{(2)} = [4.0, 2.0]$，值向量 $V_2 = [10.0, 6.0]^\top$（计算中取 $e^{-1} \approx 0.367879,\; e^{-2} \approx 0.135335,\; e^{-3} \approx 0.049787$）。

1. 按 Online Softmax 递推公式逐步计算 $(m^{(1)}, \ell^{(1)}, O^{(1)})$ 与 $(m^{(2)}, \ell^{(2)}, O^{(2)})$，并与全局一次性 Softmax 对比验证。
2. 给定序列长度 $N = 8192$、头维度 $d = 128$、分块 $B_r = B_c = 64$（$T_r = T_c = 128$）、BF16（$2\text{ B/elem}$），完整对比 FA1（外层 $K,V$）与 FA2（外层 $Q$）在单个头上的 $Q, K, V, O$ 各自 HBM 读写流量，说明 FA2 的核心收益来源。

**参考解答**：

1. **Online Softmax 逐步验证**：
   - **第 1 步**：$m^{(1)} = \max(1.0, 3.0) = 3.0$，$\tilde{P}^{(1)} = [e^{-2}, e^0] = [0.135335, 1.000000]$，$\ell^{(1)} = 1.135335$，未归一化输出 $\tilde{O}^{(1)} = 0.135335 \times 2.0 + 1.0 \times 4.0 = 4.270670$，故：

     $$O^{(1)} = \frac{4.270670}{1.135335} \approx \mathbf{3.7616}$$

   - **第 2 步**：局部统计量 $m_{\text{loc}}^{(2)} = 4.0$，$\tilde{P}^{(2)} = [1.000000, 0.135335]$，$\tilde{\ell}^{(2)} = 1.135335$，$\tilde{P}^{(2)} V_2 = 10.0 + 0.135335 \times 6.0 = 10.812010$。更新 $m^{(2)} = \max(3.0, 4.0) = 4.0$，$\alpha = e^{-1} = 0.367879$，$\beta = 1.0$：

     $$\ell^{(2)} = 0.367879 \times 1.135335 + 1.135335 = 0.417666 + 1.135335 = \mathbf{1.553001}$$

     $$O^{(2)} = \frac{0.367879 \times 4.270670 + 10.812010}{1.553001} = \frac{1.571090 + 10.812010}{1.553001} = \frac{12.383100}{1.553001} \approx \mathbf{7.9737}$$

   - **全局一次性验算**：以 $m^* = 4.0$ 计算 $[e^{-3}, e^{-1}, e^0, e^{-2}] = [0.049787, 0.367879, 1.000000, 0.135335]$，分母和 $= 1.553001$，分子加权和 $= 0.049787\times 2 + 0.367879\times 4 + 10 + 0.135335\times 6 = 12.383104$，比值 $= \mathbf{7.9737}$，与单遍递推完全一致。
2. **FA1 vs FA2 精确 HBM 流量拆解**：单头单个矩阵（$Q, K, V, O$ 之一）体积为 $8192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MiB}}$。
   - **FA1（外层 $K,V$，内层 $Q$）**：$K, V$ 各读 1 次（共 $4\text{ MiB}$）；$Q$ 读 $T_c = 128$ 次（$256\text{ MiB}$）；$O$ 在每个外层步写回并在下一步读回，共约 $128$ 次写 + $127$ 次读（**$510\text{ MiB}$**，含 **$256\text{ MiB}$ 写流量**）；合计约 **$770\text{ MiB/head}$**。
   - **FA2（外层 $Q$，内层 $K,V$）**：$Q$ 仅读 1 次（$2\text{ MiB}$）；$O$ 全程常驻片上寄存器仅在末尾写 1 次（**$2\text{ MiB}$**）；$K, V$ 只读流式扫描 $T_r = 128$ 次（$512\text{ MiB}$）；合计 **$516\text{ MiB/head}$**。
   - **收益归因**：FA2 不仅把总 HBM 流量降低约 $33\%$，更将最昂贵的 **$O$ 矩阵 HBM 写流量锐减 $128\times$**（$O$ 总读写量降 $255\times$），同时消除了内层反复除法重缩放，且外层沿 $Q$ 并行让 Warp 间无需通过 SMEM 归约 $O_i$。

{% enddetails %}

{% details 练习 3：FlashInfer Cascade Attention 带宽收益与 MiniEngine M2 CUDA Graph 不变式 %}

**题目**：在 `CS349D-MiniEngine` 上部署 Qwen3-4B 模型（$H_q = 32,\; H_{kv} = 8,\; d = 128$，BF16 $b = 2\text{ B}$，共 $L = 36$ 层）。当前并发批次 $B = 32$，全部请求共享长度 $L_p = 4096$ tokens 的工具调用系统提示词，各自拥有 $L_s = 256$ tokens 的私有对话历史。

1. 对比独立 Paged Decode 与 FlashInfer Cascade Attention，计算单步 Decode 全模型（36 层）的 KV Cache 总 HBM 读取量（GiB），以及共享前缀阶段的算术强度跃迁。
2. 结合 `upstream-miniengine/miniengine/engine.py` 的 `_capture_flashinfer` 与 `_run_flashinfer` 源码，解释为什么在固定桶大小 `bs` 下，余下的 `n_pad = bs - B` 个 Padding 槽位虽然都指向同一个 `self.scratch` 页，却必须分配互不相同的 `positions`（`range(n_pad)`）？

**参考解答**：

1. **HBM 读流量与算术强度定量对比**：
   - 单层单 token 的 K+V 字节数：$2 \times H_{kv} \times d \times b = 2 \times 8 \times 128 \times 2 = 4096\text{ B} = 4\text{ KiB}$；36 层合计 $36 \times 4\text{ KiB} = 144\text{ KiB/token}$。
   - **独立 Paged Decode 基线**：总读取 token 引用数为 $B(L_p + L_s) = 32 \times (4096 + 256) = 139{,}264$ tokens，36 层总 HBM 读流量为：

     $$139{,}264 \times 144\text{ KiB} = 20{,}054{,}016\text{ KiB} = \mathbf{19.125\text{ GiB}}$$

     因 GQA 组比 $G = H_q / H_{kv} = 4$，算术强度锁定在 $I_{\text{base}} = 2G/b = \mathbf{4\text{ FLOPs/Byte}}$。
   - **FlashInfer Cascade Attention**：共享前缀 $L_p$ 仅读 1 次，总读取 token 数为 $L_p + B L_s = 4096 + 32 \times 256 = 12{,}288$ tokens，36 层总 HBM 读流量骤降至：

     $$12{,}288 \times 144\text{ KiB} = 1{,}769{,}472\text{ KiB} = \mathbf{1.6875\text{ GiB}}$$

     HBM 带宽压力直降 **$11.33\times$**；同时 Level 1 将 $B = 32$ 条请求的 Query 打包共享同一前缀 KV，算术强度放大 $32\times$ 跃升至 $\mathbf{128\text{ FLOPs/Byte}}$。
2. **CUDA Graph `scratch` 页并发写冲突分析**：在已录制的批量桶 `bs` CUDA Graph 内，当实际请求数 $B < bs$ 时，图重放依然会对全部 `bs` 个槽位执行 `append_paged_kv_cache`。余下的 `n_pad = bs - B` 个填充槽位在 `kv_indices` 中均映射到同一物理页 `self.scratch`（页号相同）。如果将它们的 `positions` 全部填为 `0`，多个 GPU 线程块在执行 `append_paged_kv_cache` 时就会并发向 `self.scratch` 页的**同一个偏移位置**发起无同步写操作，构成未定义的写写数据竞争（Data Race）。在 `_run_flashinfer` 中采用 `positions.extend(range(n_pad))` 为每个填充槽位指派页内互异偏移，既保证写入无竞争，又确保不污染任何真实请求的物理 KV 页。

{% enddetails %}
