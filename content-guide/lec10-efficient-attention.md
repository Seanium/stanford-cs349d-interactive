在 AI 推理基础设施的完整技术栈中，**Lecture 10（Efficient Attention）** 处于“硬件算力与显存物理极限”同“在线服务引擎调度”直接交锋的核心枢纽位置：如果注意力内核仍将 $O(N^2)$ 中间矩阵写入 HBM，或者在长尾变长批处理下引发严重的 SM 空转，那么上层的连续批处理、PD 分离与前缀缓存都将丧失底层算力支撑。本精学版带你从第一性原理推演 **Online Softmax 数学不变式**、追踪 **FA1 $\to$ FA2 $\to$ FA3 $\to$ FA4** 四代微架构瓶颈的转移（尤其是 Blackwell 上 Tensor Core 翻倍反超 SFU 导致的指数单元瓶颈），并用数据流图与实战代码彻底打通 **FlashInfer** 到 [CS349D-MiniEngine Milestone 2](../milestone2-paged-kv/) 的最后一公里。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. IO 感知基石（FlashAttention）</div>
    <p>打破 $O(N^2)$ HBM 带宽墙：用 SRAM 分块、Online Softmax 单遍不变式与反向重算将 HBM IO 压降至 $\Theta(N^2 d^2 / M)$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. Hopper 异步流水（FA3）</div>
    <p>打破 35% 利用率瓶颈：Producer TMA + Consumer WGMMA 专业化、双 Warpgroup Ping-Pong 隐藏 SFU 与 FP8 Hadamard 降噪。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. Blackwell 非对称缩放（FA4）</div>
    <p>TC 翻倍至 ~2.25 PFLOPS 而 SFU 停滞：用 FMA 多项式仿真 <code>exp2</code>、条件重缩放、TMEM 与 2-CTA 消除 MUFU 阻塞。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 统一推理内核（FlashInfer）</div>
    <p>以 Block-Sparse Row（BSR）统合 Paged/Ragged/Radix 前缀树，<code>plan()</code>/<code>run()</code> 兼顾负载均衡与 CUDA Graph，直驱 MiniEngine M2。</p>
  </div>
</div>

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

---

## <span class="step-badge">Step 1</span> Online Softmax 数学不变式与 HBM IO 最优性证明

### 1.1 为什么分块不能直接算 Softmax？

给定一行注意力分数向量 $x = [x^{(1)}, x^{(2)}, \dots, x^{(T_c)}] \in \mathbb{R}^{N}$（已按列块 $B_c$ 切分为 $T_c$ 段，每段 $x^{(j)} \in \mathbb{R}^{B_c}$）以及对应的值矩阵分块 $V_1, \dots, V_{T_c} \in \mathbb{R}^{B_c \times d}$，全局精确注意力的该行输出为：

$$O^* = \frac{\sum_{j=1}^{T_c} \sum_{k=1}^{B_c} e^{x_k^{(j)} - m^*}\, V_{j}[k,:]}{\sum_{j=1}^{T_c} \sum_{k=1}^{B_c} e^{x_k^{(j)} - m^*}}, \qquad m^* = \max_{1 \le j \le T_c} \max_{1 \le k \le B_c} x_k^{(j)}$$

由于全局最大值 $m^*$ 与全局归一化分母 $\ell^* = \sum_{j,k} e^{x_k^{(j)} - m^*}$ 依赖尚未读入 SRAM 的后续分块，单遍分块扫描看似无法完成归一化。FlashAttention 借助 **Online Softmax 数学不变式** 彻底消除了两遍扫描需求。

<div markdown="1" class="formula-card">
<div class="box-label">严格推导 · Online Softmax 分块单遍递推的数学归纳法证明</div>

设处理完前 $j$ 个 $(K, V)$ 分块后，我们维护三个状态变量 $(m^{(j)}, \ell^{(j)}, O^{(j)})$，并要求在任意前缀步 $j \in \{1, \dots, T_c\}$ 均满足如下**循环不变式（Loop Invariant）**：

1. $m^{(j)} = \max_{1 \le t \le j} m_{\text{loc}}^{(t)}$，即前 $j$ 块内的精确局部最大值；
2. $\ell^{(j)} = \sum_{t=1}^{j} \sum_{k=1}^{B_c} e^{x_k^{(t)} - m^{(j)}}$，即以当前最大值 $m^{(j)}$ 为基准的精确指数和；
3. $O^{(j)} = \frac{1}{\ell^{(j)}} \sum_{t=1}^{j} \sum_{k=1}^{B_c} e^{x_k^{(t)} - m^{(j)}} V_t[k,:]$，即截断至前 $j$ 块的**精确注意力输出**。

**基例（$j = 1$）**：载入第 1 块，令 $m^{(1)} = \max_k x_k^{(1)}$，$\tilde{P}^{(1)} = e^{x^{(1)} - m^{(1)}}$，$\ell^{(1)} = \sum_k \tilde{P}_k^{(1)}$，$O^{(1)} = \frac{1}{\ell^{(1)}} \tilde{P}^{(1)} V_1$，三条不变式显然成立。

**归纳步（$j-1 \to j$）**：假设不变式对 $j-1$ 成立。载入第 $j$ 块并计算局部统计量 $m_{\text{loc}}^{(j)} = \max_k x_k^{(j)}$、$\tilde{P}^{(j)} = e^{x^{(j)} - m_{\text{loc}}^{(j)}}$、$\tilde{\ell}^{(j)} = \sum_k \tilde{P}_k^{(j)}$。令新最大值为：

$$m^{(j)} = \max\!\left(m^{(j-1)},\, m_{\text{loc}}^{(j)}\right)$$

将前 $j-1$ 块的指数基准从 $m^{(j-1)}$ 平移到 $m^{(j)}$，只需将原有指数和与未归一化分子同时乘以重缩放因子 $\alpha = e^{m^{(j-1)} - m^{(j)}} \le 1$（保证指数永远非正、绝对不会上溢！），并将第 $j$ 块基准从 $m_{\text{loc}}^{(j)}$ 平移到 $m^{(j)}$（乘以 $\beta = e^{m_{\text{loc}}^{(j)} - m^{(j)}} \le 1$）：

$$\begin{aligned}
\ell^{(j)} &= \sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j)}} + \sum_k e^{x_k^{(j)} - m^{(j)}} \\
&= e^{m^{(j-1)} - m^{(j)}} \underbrace{\sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j-1)}}}_{\ell^{(j-1)}} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \underbrace{\sum_k e^{x_k^{(j)} - m_{\text{loc}}^{(j)}}}_{\tilde{\ell}^{(j)}} \\
&= e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \tilde{\ell}^{(j)}
\end{aligned}$$

同理，展开前 $j$ 块的输出分子 $\ell^{(j)} O^{(j)}$：

$$\begin{aligned}
\ell^{(j)} O^{(j)} &= \sum_{t=1}^{j-1} \sum_k e^{x_k^{(t)} - m^{(j)}} V_t[k,:] + \sum_k e^{x_k^{(j)} - m^{(j)}} V_j[k,:] \\
&= e^{m^{(j-1)} - m^{(j)}} \left(\ell^{(j-1)} O^{(j-1)}\right) + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \left(\tilde{P}^{(j)} V_j\right)
\end{aligned}$$

两边同除以 $\ell^{(j)}$，即得精确递推式：

$$O^{(j)} = \frac{1}{\ell^{(j)}} \left( e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} O^{(j-1)} + e^{m_{\text{loc}}^{(j)} - m^{(j)}} \tilde{P}^{(j)} V_j \right)$$

当迭代推进至 $j = T_c$ 时，必有 $m^{(T_c)} = m^*$、$\ell^{(T_c)} = \ell^*$，从而 **$O^{(T_c)} \equiv O^*$ 严格成立**。更进一步，将上述证明中的“单块 $(m_{\text{loc}}^{(j)}, \tilde{\ell}^{(j)}, \tilde{P}^{(j)} V_j)$”替换为任意两个独立子区间各自算完的统计三元组 $(m^{(A)}, \ell^{(A)}, O^{(A)})$ 与 $(m^{(B)}, \ell^{(B)}, O^{(B)})$，即可直接导出 **Split-KV（FlashDecoding）** 与 **FlashInfer Cascade Attention** 的结合律合并公式：

$$m = \max(m^{(A)}, m^{(B)}), \qquad O = \frac{e^{m^{(A)} - m}\ell^{(A)} O^{(A)} + e^{m^{(B)} - m}\ell^{(B)} O^{(B)}}{e^{m^{(A)} - m}\ell^{(A)} + e^{m^{(B)} - m}\ell^{(B)}}$$

</div>

### 1.2 FA1 vs FA2：内外循环顺序对 HBM 写流量的决定性影响

理解 FA1 到 FA2 的演进，关键在于观察**累加器 $O_i$ 的生命周期落在哪一层循环**：

- **FA1（外层遍历 $K_j, V_j$，内层遍历 $Q_i$）**：每次切换 $K_j, V_j$ 时，内层都要依次滑过全部 $T_r$ 个 $Q_i$ 块，不得不把每个 $O_i$ 写回 HBM 并在下一个 $j$ 步重新读回——总共产生 $\Theta(N^2 d^2 / M)$ 级别的 $Q, O$ 往返 HBM 流量。
- **FA2（外层遍历 $Q_i$，内层遍历 $K_j, V_j$）**：每个线程块锁定一个固定的 $Q_i$ 块，$O_i$ 全程常驻于极高速的片上**寄存器（未归一化累加器 $\tilde{O}_i$，仅在所有 $K_j, V_j$ 扫完后于末尾一次性除以 $\ell_i$）**，不再发生任何中间 $O_i$ 的 HBM 读写！这使得每个 $Q_i$ 仅读 1 次、$O_i$ 仅写 1 次，同时大幅减少了重缩放除法指令数量。

<div class="callout" markdown="1">
**工程启示 · 反向重算为何“多算 FLOPs 却更省时间”？**
根据 Roofline 模型，A100 FP16 Tensor Core 算力高达 312 TFLOPS，而 HBM2e 带宽仅 ~2.0 TB/s，硬件拐点（Ridge Point）为 **156 FLOPs/Byte**。标准注意力缓存并读取 $N \times N$ 矩阵 $P$ 的算术强度极低，被死死按在访存斜坡上；FlashAttention 反向传播宁愿多花一次 $Q_i K_j^\top$ 的廉价 Tensor Core 重算（换取 0 次 $O(N^2)$ HBM 访存），本质是用富余的 Tensor Core 算力槽位去置换最稀缺的 HBM 带宽与显存容量。
</div>

---

## <span class="step-badge">Step 2</span> FA1 $\to$ FA3 $\to$ FA4：四代微架构瓶颈转移与 Blackwell SFU 危机

GPU 架构每两年一次的演进并非所有硬件单元按同比例放大。下表与推导揭示了一个反直觉的系统事实：**注意力的瓶颈已从片外 HBM 带宽墙（Ampere），转移到同步调度气泡（Hopper），最终在 Blackwell 上演变为片上 SFU `exp2` 吞吐墙**。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>FA1 / FA2 · Ampere (`sm_80`)</h4>
    <p><strong>主导瓶颈</strong>：HBM 带宽墙（$O(N^2)$ 物化）。<br><strong>关键原语</strong>：<code>cp.async</code> + 同步 <code>mma</code>。<br><strong>解药</strong>：SRAM 分块 + Online Softmax + FA2 寄存器常驻 $O_i$。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>FA3 · Hopper (`sm_90`)</h4>
    <p><strong>主导瓶颈</strong>：同步阻塞导致 H100 利用率仅 35%。<br><strong>关键原语</strong>：TMA + <code>wgmma</code> + <code>setmaxnreg</code>。<br><strong>解药</strong>：Warp 专业化 + WG0/WG1 Ping-Pong + FP8 Hadamard。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>FA4 · Blackwell (`sm_100`)</h4>
    <p><strong>主导瓶颈</strong>：<strong>非对称缩放</strong>（TC 翻倍，SFU/SMEM 停滞）。<br><strong>关键原语</strong>：<code>tcgen05</code> (UMMA) + TMEM + 2-CTA。<br><strong>解药</strong>：FMA 多项式 <code>exp2</code> + 条件重缩放 + CuTe-DSL。</p>
  </div>
</div>

### 2.1 定量推导：为什么 Blackwell 会突然爆发 SFU `exp2` 瓶颈？

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · Hopper vs Blackwell 的 SFU-to-TC 周期瓶颈比 $\rho_{\text{SFU/TC}}$</div>

考察前向传播单个注意力分块 $(B_r, B_c, d)$ 的内循环计算窗口：
1. **Tensor Core 工作量**：包含两次矩阵乘 $S_{ij} = Q_i K_j^\top$（$2 B_r B_c d$ FLOPs）与 $\tilde{O}_i \mathrel{+}= \tilde{P}_{ij} V_j$（$2 B_r B_c d$ FLOPs），总计 **$4 B_r B_c d$ FLOPs**。
2. **SFU 工作量**：对矩阵块 $S_{ij}$ 的全部 $B_r B_c$ 个元素执行底层硬件指数指令 `MUFU.EX2`（即通过 $e^x = 2^{x \log_2 e}$ 计算 `exp2`），共需 **$B_r B_c$ 次 SFU 操作**（尚未计入行 `max` 规约、缩放与条件重缩放乘法）。

设单 SM 的 BF16 Tensor Core 峰值吞吐为 $T_{\text{TC}}$（FLOPs/cycle/SM），SFU `exp2` 峰值吞吐为 $T_{\text{SFU}}$（ops/cycle/SM），则理想执行周期分别为：

$$t_{\text{TC}} = \frac{4 B_r B_c d}{T_{\text{TC}}}, \qquad t_{\text{SFU}} = \frac{B_r B_c}{T_{\text{SFU}}}$$

两者比值定义 **SFU-to-TC 周期瓶颈比** $\rho_{\text{SFU/TC}}$（注意分块尺寸 $B_r B_c$ 在分子分母中精确消去，该比值完全由硬件微架构比例与头维度 $d$ 决定）：

$$\rho_{\text{SFU/TC}} = \frac{t_{\text{SFU}}}{t_{\text{TC}}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$$

代入 NVIDIA Hopper（H100）与 Blackwell（B200，BF16 峰值 ~2.25 PFLOPS）的典型单 SM 硬件规格（$T_{\text{SFU}} = 16\text{ ops/cycle/SM}$；H100 `wgmma` $T_{\text{TC}}^{\text{H100}} = 4096\text{ FLOPs/cycle/SM}$；B200 `tcgen05.mma` 翻倍至 $T_{\text{TC}}^{\text{B200}} = 8192\text{ FLOPs/cycle/SM}$）：

- **Hopper (H100, $d = 128$)**：
  $$\rho_{\text{SFU/TC}}^{\text{H100}}(d=128) = \frac{4096}{4 \times 128 \times 16} = \mathbf{0.50}$$
  SFU 仅占用 Tensor Core 周期的 **50%**！因此 FA3 只需让两个 Consumer Warpgroup 做 Ping-Pong 交错，即可把 SFU 完美隐藏在 `wgmma` 的阴影下。
- **Blackwell (B200, $d = 128$)**：
  $$\rho_{\text{SFU/TC}}^{\text{B200}}(d=128) = \frac{8192}{4 \times 128 \times 16} = \mathbf{1.00}$$
  仅纯 `exp2` 一项就已经 **100% 占满** 整个 Tensor Core 时间窗口，没有任何空余周期留给指令发射气泡、归约或缩放！
- **Blackwell (B200, $d = 64$)**：
  $$\rho_{\text{SFU/TC}}^{\text{B200}}(d=64) = \frac{8192}{4 \times 64 \times 16} = \mathbf{2.00}$$
  **Tensor Core 比 SFU 快了整整 2 倍！** 即使实现零延迟数据搬运，若全量 `exp2` 依赖硬件 SFU，Tensor Core 至少有 **50%** 的时间在干等 MUFU 流水线排空。

</div>

### 2.2 FA3（Hopper）与 FA4（Blackwell）片上流水线结构对比

```text
[FA3 · Hopper sm_90：双 Warpgroup Ping-Pong 掩盖 50% SFU]
  Producer WG (低寄存器):  [ TMA Load K0,V0 ] ──▶ [ TMA Load K1,V1 ] ──▶ [ TMA Load K2,V2 ]
  Consumer WG0 (Tensor):   [   WGMMA QK0 + PV0   ]   [  SFU exp2  ]   [   WGMMA QK2 + PV2   ]
  Consumer WG1 (Tensor):      [  SFU exp2  ]   [   WGMMA QK1 + PV1   ]   [  SFU exp2  ]
                                              ▲ Ping-Pong 消除 TC 空泡 (740 TFLOPS / 75%)

[FA4 · Blackwell sm_100：UMMA + TMEM + FMA 软件仿真 exp2 打破 2x SFU 墙]
  TMA Producer           :  [ Async TMA -> SMEM (更大 Tile) ]
  Single-Thread UMMA     :  [ tcgen05 QK^T -> TMEM ] ──▶ [ tcgen05 PV -> TMEM (异步全满载) ]
  Softmax / Rescale      :  ├─ 硬件 SFU (MUFU.EX2): 计算 (1-β) 比例的 exp2
                            └─ FP32 FMA 多项式仿真: 计算 β 比例的 exp2 (n 位移 + p(f) FFMA)
                            └─ 条件重缩放: 仅当 m_ij - m_old > τ 时触发 O 乘法校正
  Backward (2-CTA Mode)  :  [ CTA_0 + CTA_1 协同 tcgen05 ] ──▶ SMEM 减半 & 减少 dQ atomicAdd 竞争
```

### 2.3 FA3 FP8 Hadamard 非相干处理 + FA4 FMA 软件仿真 `exp2`

1. **FA3 的 FP8 正交扩散机理**：E4M3 格式仅有 3 位尾数，当某几个隐藏通道出现大幅值离群点（Outlier）时，整块的缩放因子 $\text{scale} = \max(|X|) / 448$ 会被单一离群点拉大数倍，导致其余正常值全部退化为零（量化下溢）。FA3 在量化前执行快速 Walsh-Hadamard 变换 $Q' = Q H, K' = K H$（其中 $H$ 由随机对角符号阵与规范 Hadamard 阵组成，$H H^\top = I$），一方面数学上保持注意力点积 $Q'K'^\top = QK^\top$ **零失真**，另一方面把尖锐离群能量均匀打散至全部 $d$ 个坐标轴，使分块量化误差直降 **2.6×**。
2. **FA4 的 FMA 多项式 `exp2` 机理**：对缩放后输入 $y = x \cdot \frac{\log_2 e}{\sqrt{d}}$ 做拆分 $y = n + f$（整数 $n = \lfloor y \rfloor$，小数 $f \in [0, 1)$）。`2^f` 在区间 $[0, 1)$ 上极为光滑，可用 3–4 阶极小极大（Minimax）多项式 $p(f) = c_0 + f(c_1 + f(c_2 + c_3 f))$ 通过短短几条 FP32 `FFMA` 指令高精度逼近；再将 $n$ 左移 23 位直接加到 IEEE-754 浮点数的指数域，即得 $2^n \cdot p(f)$。这相当于用空闲的 CUDA Core FMA 吞吐为硬件 SFU 扩容了一倍以上，最终在 B200 BF16 上跑出 **1,613 TFLOPS（71% 峰值，1.3× cuDNN 9.13，2.7× Triton）**。

---

## <span class="step-badge">Step 3</span> FlashInfer 数据流拆解与 CS349D-MiniEngine Milestone 2 实战

FlashAttention 解决的是“单次稠密矩阵注意力的片上 IO”，而 **FlashInfer** 解决的是“**生产级推理服务引擎中千变万化的异构批处理调度**”。

### 3.1 统一 BSR 抽象、Cascade Attention 与 `plan()`/`run()` 数据流

```text
生产级混合批次输入 (Ragged Queries + Radix Tree 共享前缀 + Paged KV Pool)
  ├─ Req 0: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S0 ] (长 64K)
  ├─ Req 1: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S1 ] (长 128)
  └─ Req 2: [ 系统提示词 P0 (共享) ] ──▶ [ 私有后缀 S2 ] (长 256)
                │
                ▼  CPU 侧前向开始前执行一次 wrapper.plan(...)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. BSR 抽象与 Composable Formats：                                  │
  │    - Level 1 (共享前缀 BSR): 把 B 个 Query 打包为 (B*G, d), 只读 1 次 P0│
  │    - Level 2 (私有后缀 BSR): 各自通过 kv_indptr/kv_indices 索引私有页 │
  │ 2. Load-Balanced Split-KV 装箱：                                    │
  │    - 长序列 Req 0 拆为多个 Tile 工作单元, 与短序列均衡分配给固定数量 CTA│
  │    - 调度元数据写入预分配静态 GPU Buffer (支持 CUDA Graph 重放!)      │
  └─────────────────────────────────────────────────────────────────────┘
                │
                ▼  模型全部 L 层依次执行 (Eager 或 CUDA Graph Replay 内)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Layer 0..35: append_paged_kv_cache(..., kv_layout="NHD")            │
  │              ──▶ wrapper.run(q_v, (k_pool, v_pool))                 │
  │                  ├─ Persistent CTA 消费静态队列完成局部注意力        │
  │                  └─ LSE Merge 内核精确合并 Cascade 多级 / Split-KV 结果│
  └─────────────────────────────────────────────────────────────────────┘
```

<div class="callout" markdown="1">
**工程陷阱提示 · 为什么 `plan()` 绝不能放进 CUDA Graph 录制区间？**
CUDA Graph 录制的是固定 GPU 虚拟内存地址与固定 Grid/Block 启动维度的算子序列，禁止在图内发生动态设备内存分配、动态 Grid 尺寸改变或主机-设备同步。在连续批处理中，每一步各请求的序列长度和 Split-KV 切分数都会变化，因此必须在图重放**之前**由主机端执行 `wrapper.plan(...)`，将新调度表原地拷贝进构造期绑定的静态缓冲区；随后图内的 `wrapper.run(...)` 始终以恒定 Grid 维度启动持久化 CTA，并从固定指针读取最新任务队列。
</div>

### 3.2 直连 CS349D-MiniEngine Milestone 2 源码剖析

在 [Milestone 2 实战页面](../milestone2-paged-kv/) 中，`upstream-miniengine/miniengine/engine.py` 与 `model.py` 给出了 FlashInfer 在真实推理引擎中的教科书级集成范式（默认 `--attention-backend flashinfer`）：

1. **非 CUDA Graph 模式（`PagedEngine._fi_kwargs_prefill` / `_fi_kwargs_decode`）**：
   - 在每步模型前向开始前，`engine.py` 根据各请求的逻辑页表构建 CSR/BSR 索引张量：`kv_indptr`（每请求累积页数前缀和，长度 `B+1`）、`kv_indices`（所有请求的物理页号拼接）、`kv_last_page_len`（尾页有效 token 数 `(n - 1) % page_size + 1`），以及 Prefill 所需的 `qo_indptr`。
   - 调用 `self._fi_prefill_wrapper.plan(...)` 或 `self._fi_decode_wrapper.plan(...)` 生成负载均衡调度元数据，并将上下文打包为 `FlashInferContext`（定义于 `model.py` 第 35 行）传入 `model.forward`。
   - 在 `model.py` 的每一层注意力中，先通过 `flashinfer.append_paged_kv_cache(k_v, v_v, batch_indices=fi_ctx.batch_indices, positions=fi_ctx.positions, paged_kv_cache=(k_pool, v_pool), ..., kv_layout="NHD")` 将新生成的 K/V 散列写入全局静态物理页池，随即执行 `out = fi_ctx.wrapper.run(q_v, (k_pool, v_pool))`。
2. **CUDA Graph 捕获与重放模式（`PagedGraphRunner._capture_flashinfer` / `_run_flashinfer`）**：
   - **初始化阶段**：在 `engine.py` 为每个批量大小桶（`1, 2, 4, 8, 16, 32`）预分配固定地址的静态 GPU 缓冲区 `e._fi_graph_buffers[bs]`，并以 `use_cuda_graph=True` 绑定构建 `BatchDecodeWithPagedKVCacheWrapper`。
   - **捕获阶段（`_capture_flashinfer`）**：先用每个请求占满 `max_pages` 个 `scratch` 页的最坏情况（注意用不同的 `positions` 槽位避免填充页写入竞争）在图外运行一次 `wrapper.plan(...)`，再将包含 36 层 `append_paged_kv_cache` 与 `wrapper.run` 的模型前向录制为 `torch.cuda.CUDAGraph()`。
   - **重放阶段（`_run_flashinfer`）**：每步 Decode 仅把实际请求的页表（以及剩余 `bs - B` 个 padding 槽位指向 `self.scratch` 页）原地 `.copy_()` 写入 `bufs`，在图外调用一次 `wrapper.plan(...)` 刷新内部工作区状态，然后直接执行 `g["graph"].replay()`——彻底消除 36 层 Python 与 CUDA Launch 开销，相比 `paged + torch.compile` 再提速 20% 以上。

---

## <span class="step-badge">Step 4</span> 自测思考题与定量推导练习

{% details 练习 1：Blackwell FA4 的 SFU 瓶颈比计算与 FMA 多项式卸载下界 %}
**题目**：假设在 NVIDIA B200（`sm_100`）GPU 上，单 SM 的 BF16 Tensor Core 吞吐为 $T_{\text{TC}} = 8192\text{ FLOPs/cycle}$，SFU 吞吐为 $T_{\text{SFU}} = 16\text{ ops/cycle}$。
1. 当头维度分别取 $d = 64$ 与 $d = 128$ 时，如果所有 `exp2` 均仅由硬件 SFU 执行，计算对应的周期瓶颈比 $\rho_{\text{SFU/TC}}$，并求此时 Tensor Core 理论利用率的硬上限。
2. 当 $d = 64$ 时，若采用 FA4 的软件仿真技术将比例为 $\beta$ 的 `exp2` 运算卸载到 FP32 FMA 单元并行执行，至少需要卸载多少比例 $\beta$，才能让剩余硬件 SFU 的耗时不再拖慢 Tensor Core？

**参考解答**：
1. 代入公式 $\rho_{\text{SFU/TC}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$：
   - 当 $d = 128$ 时：$\rho_{\text{SFU/TC}} = \frac{8192}{4 \times 128 \times 16} = \mathbf{1.00}$。纯 `exp2` 已完全填满 TC 窗口，若计入 `max` 规约、重缩放与其他流水线停顿，TC 利用率必然低于 $100\%$（实测常跌至 60% 以下）。
   - 当 $d = 64$ 时：$\rho_{\text{SFU/TC}} = \frac{8192}{4 \times 64 \times 16} = \mathbf{2.00}$。硬件 SFU 耗时是 Tensor Core 的 **2 倍**，内核总体周期至少为 $t_{\text{SFU}} = 2 t_{\text{TC}}$，Tensor Core 理论利用率硬上限被直接腰斩至 **50%**。
2. 卸载比例 $\beta$ 后，硬件 SFU 仅处理 $(1 - \beta)$ 份元素，所需周期为 $(1 - \beta) t_{\text{SFU}}$。令其不超过 Tensor Core 窗口 $t_{\text{TC}}$：

   $$(1 - \beta) \cdot \rho_{\text{SFU/TC}}(d=64) \le 1 \implies (1 - \beta) \cdot 2 \le 1 \implies \beta \ge \mathbf{50\%}$$

   因此，在 $d=64$ 的配置下至少需要将 **50% 以上** 的 `exp2` 卸载到 FMA 多项式路径（并辅以条件重缩放节省 FMA 周期），才能重新解放 Blackwell 翻倍后的 Tensor Core 算力。
{% enddetails %}

{% details 练习 2：Online Softmax 数值验证与 FA1 vs FA2 的 HBM 写流量对比 %}
**题目**：设某行 Query 对应的注意力分数分两块到达（每块 $B_c = 2$）：第一块 $x^{(1)} = [1.0, 3.0]$，对应值向量（标量简化）$V_1 = [2.0, 4.0]^\top$；第二块 $x^{(2)} = [4.0, 2.0]$，对应 $V_2 = [10.0, 6.0]^\top$（计算中保留 4 位小数，设 $e^1 \approx 2.7183, e^2 \approx 7.3891, e^{-1} \approx 0.3679, e^{-2} \approx 0.1353$）。
1. 按 Online Softmax 递推公式逐步计算第 1 步状态 $(m^{(1)}, \ell^{(1)}, O^{(1)})$ 与第 2 步更新后的 $(m^{(2)}, \ell^{(2)}, O^{(2)})$，并验证其与全局一次性 Softmax 结果是否一致。
2. 若序列长度 $N = 8192$、头维度 $d = 128$、片上分块取 $B_r = 64, B_c = 64$（共 $T_c = 128$ 个 KV 块），计算 FA1 外层循环 $K, V$ 导致对中间输出矩阵 $O$（BF16, 2 字节/元素）的 HBM 额外读写总量，并与 FA2 对比。

**参考解答**：
1. **第 1 步**：$m^{(1)} = \max(1.0, 3.0) = 3.0$，$\tilde{P}^{(1)} = [e^{-2}, e^0] = [0.1353, 1.0000]$，$\ell^{(1)} = 1.1353$，
   $$O^{(1)} = \frac{0.1353 \times 2.0 + 1.0000 \times 4.0}{1.1353} = \frac{4.2706}{1.1353} \approx \mathbf{3.7617}$$
   **第 2 步**：局部统计量 $m_{\text{loc}}^{(2)} = \max(4.0, 2.0) = 4.0$，$\tilde{P}^{(2)} = [e^0, e^{-2}] = [1.0000, 0.1353]$，$\tilde{\ell}^{(2)} = 1.1353$，局部输出和 $\tilde{P}^{(2)} V_2 = 1.0000 \times 10.0 + 0.1353 \times 6.0 = 10.8118$。
   更新全局最大值：$m^{(2)} = \max(3.0, 4.0) = 4.0$。重缩放系数：$e^{3.0 - 4.0} = e^{-1} = 0.3679$，$e^{4.0 - 4.0} = 1.0000$。
   $$\ell^{(2)} = 0.3679 \times 1.1353 + 1.0000 \times 1.1353 = 0.4177 + 1.1353 = \mathbf{1.5530}$$
   $$O^{(2)} = \frac{0.3679 \times 4.2706 + 1.0000 \times 10.8118}{1.5530} = \frac{1.5712 + 10.8118}{1.5530} = \frac{12.3830}{1.5530} \approx \mathbf{7.9736}$$
   **全局验算**：以 $m^* = 4.0$ 一次性计算 $[e^{-3}, e^{-1}, e^0, e^{-2}] = [0.0498, 0.3679, 1.0000, 0.1353]$，总和为 $1.5530$，加权和为 $0.0498\times 2 + 0.3679\times 4 + 1.0000\times 10 + 0.1353\times 6 = 12.3830$，结果完全一致。
2. 单个头输出矩阵 $O$ 大小为 $8192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$。
   - **FA1（外层遍历 $T_c = 128$ 块 $K,V$）**：每个外层步都要读回并写回完整的 $O$（以及统计量），仅 $O$ 矩阵的 HBM 读写流量即高达 $128 \times 2 \times 2\text{ MB} = \mathbf{512\text{ MB/head}}$（假设 32 头则达 16 GB 额外流量）。
   - **FA2（外层遍历 $Q$，内层遍历 $K,V$）**：$O_i$ 全程常驻片上寄存器，仅在最终写回 HBM 一次，流量骤降至 **2 MB/head**（减少 **256×**）。
{% enddetails %}

{% details 练习 3：FlashInfer Cascade Attention 带宽收益与 MiniEngine M2 CUDA Graph 不变式 %}
**题目**：考虑运行在 CS349D-MiniEngine 上的 Qwen3-4B 模型（$H_q = 32, H_{kv} = 8, d = 128$，BF16 每元素 $b = 2$ 字节，共 36 层），当前并发批次大小为 $B = 32$，所有请求共享一段长 $L_p = 4096$ tokens 的工具调用系统提示词，并各自拥有 $L_s = 256$ tokens 的私有对话历史。
1. 对比“独立 Paged Decode”与“FlashInfer Cascade Attention”，计算单步 Decode 全模型（36 层合计）的总 KV Cache HBM 读取量（GB），以及共享前缀计算阶段的算术强度变化。
2. 结合 `upstream-miniengine/miniengine/engine.py` 的 `_capture_flashinfer` 与 `_run_flashinfer` 实现，说明在推理每步动态向请求追加新页时，为什么 Padding 槽位必须使用不同的 `positions` 索引写入 `self.scratch` 页？

**参考解答**：
1. 单层单 token 的 K+V 字节数为 $2 \times H_{kv} \times d \times b = 2 \times 8 \times 128 \times 2 = 4096\text{ B} = 4\text{ KB}$；全模型 36 层合计 $36 \times 4\text{ KB} = 144\text{ KB/token}$。
   - **独立 Paged Decode 基线**：所有请求独立读取完整前缀与后缀，总读取 token 引用数为 $B(L_p + L_s) = 32 \times (4096 + 256) = 139{,}264$ tokens，36 层总 HBM 读流量 $= 139{,}264 \times 144\text{ KB} \approx \mathbf{19.12\text{ GB}}$。由于 GQA 组比 $G = H_q / H_{kv} = 4$，算术强度锁定在 $\text{AI}_{\text{base}} = 2G / b = \mathbf{4\text{ FLOPs/Byte}}$。
   - **FlashInfer Cascade Attention**：共享前缀 $L_p$ 仅读 1 次，总读取 token 数为 $L_p + B L_s = 4096 + 32 \times 256 = 12{,}288$ tokens，36 层总 HBM 读流量 $= 12{,}288 \times 144\text{ KB} \approx \mathbf{1.69\text{ GB}}$，HBM 带宽压力直降 **$11.33\times$**！Level 1 将 $B=32$ 个请求的 Query 打包共享同一前缀 KV，算术强度同步放大 $32\times$ 跃升至 $\mathbf{128\text{ FLOPs/Byte}}$。
2. 在 CUDA Graph 固定批量大小桶 `bs` 内，当真实请求数 $B < bs$ 时，余下的 $n_{\text{pad}} = bs - B$ 个填充槽位在重放 `append_paged_kv_cache` 时同样会被并行执行 K/V 散列写入。这些填充槽位的 `kv_indices` 都指向同一个物理 `self.scratch` 页；如果在 `_run_flashinfer` 中不赋予它们互不相同的 `positions`（代码中采用 `positions.extend(range(n_pad))`），多个 GPU 线程块就会并发写入该页内的同一个偏移槽位，引发未定义的写写数据竞争（Data Race）。给予互异槽位可确保写入无冲突且不污染任何有效请求的物理页。
{% enddetails %}
