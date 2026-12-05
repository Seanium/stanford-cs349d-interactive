---
title: L10–L11：高效注意力内核（FA1–4/FlashInfer）与混合 LLM
---

在现代 LLM 推理基础设施中，**自注意力（Self-Attention）**既是计算复杂度的二次项瓶颈（$O(L^2)$），也是长上下文显存容量与 HBM 带宽的绝对支配者。CS349D 的 **Lecture 10（Efficient Attention）** 与 **Lecture 11（Hybrid LLMs）** 从“微观硬件内核”与“宏观模型架构”两条互补路径切入，完整勾勒出 2022–2026 年注意力系统的演进脉络：一方面，**FlashAttention 系列（FA1→FA3→FA4）** 与 **FlashInfer** 在保持精确数学语义的前提下，通过 IO 感知分块、异步硬件流水线、面向 Blackwell 非对称硬件缩放的软件仿真指令以及 Block-Sparse 统一调度，把 GPU Tensor Core 与 HBM 推向物理极限；另一方面，当上下文跨入 128K–1M 时代，纯稠密注意力的渐近代价难以仅靠算子优化化解，**Mamba（选择性状态空间模型）**、**Marconi（混合架构前缀缓存）** 与 **DeepSeek-V3.2（DSA 细粒度稀疏注意力）** 从模型状态表示与系统缓存协同的层面改写了复杂度边界。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L10 · IO 感知与非对称缩放（FA1→FA4）</div>
    <p>从 HBM-SRAM 分块（FA1）与 Hopper TMA/WGMMA 异步流水（FA3），演进至 Blackwell B200 TC 翻倍而 SFU/SMEM 停滞下的 FA4 软件仿真 <code>exp2</code> 与 2-CTA TMEM。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L10 · 异构推理引擎（FlashInfer）</div>
    <p>用统一 Block-Sparse 表达兼容 Paged KV、Ragged Prefill 与 Cascade 共享前缀树，以 <code>plan()</code>/<code>run()</code> 负载均衡调度无缝支持 CUDA Graph，并直接驱动 MiniEngine M2。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L11 · 混合状态前缀缓存（Mamba + Marconi）</div>
    <p>SSM/Mamba 原地覆写的 $O(1)$ 隐状态打破了 KV Cache 可逐 token 切片的假设；Marconi 以重叠分类、复用预测与计算/显存比准入策略实现最高 34.4× 命中率提升。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L11 · 原生稀疏 MLA（DeepSeek-V3.2 DSA）</div>
    <p>在 MLA 低秩压缩 KV 之上叠加 FP8 Lightning Indexer 与细粒度 Top-$k$ 选择器，经稠密 KL 蒸馏热身训练将核心注意力从 $O(L^2)$ 压缩至 $O(L\cdot k)$。</p>
  </div>
</div>

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

---

## <span class="step-badge">Step 1</span> FlashAttention（L10 必读）：IO 感知分块与 Online Softmax 基石

**论文**：*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*（Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré, NeurIPS 2022, `arXiv:2205.14135`）。

### (a) 核心瓶颈：HBM 带宽墙与中间矩阵物化

给定 $Q, K, V \in \mathbb{R}^{N \times d}$，标准自注意力按三步执行：$S = QK^\top \in \mathbb{R}^{N \times N}$，$P = \text{softmax}(S) \in \mathbb{R}^{N \times N}$，$O = PV \in \mathbb{R}^{N \times d}$。在传统框架中，这三步作为独立算子依次落盘到 GPU 高带宽显存（HBM）：$S$ 与 $P$ 的读写量高达 $\Theta(N^2)$。尽管 Softmax、Dropout 与 Mask 的 FLOPs 极低，但其算术强度（FLOPs/Byte）远低于现代 GPU 的硬件拐点（Roofline Ridge Point），导致整个注意力层被严重锁死在 **HBM 内存带宽瓶颈** 上；更致命的是，大量近似注意力（Linformer、Performer 等）虽降低了理论 FLOPs，却忽视了 HBM 读写开销，往往无法获得实际墙钟加速。

### (b) 系统架构与核心机制：SRAM Tiling + Online Softmax + 反向重算

FlashAttention 将算法设计与 GPU 存储层级（容量大但慢的 **HBM** vs 容量极小但带宽高出一个数量级的片上 **SRAM**，如 A100 每 SM 仅 192 KB SRAM）显式耦合：

1. **分块融合（SRAM Tiling）**：将 $Q$ 沿序列维切分为大小 $B_r \times d$ 的块，将 $K, V$ 切分为 $B_c \times d$ 的块，其中 $B_c = \lceil M / (4d) \rceil$、$B_r = \min(\lceil M / (4d) \rceil, d)$（$M$ 为片上 SRAM 可用字节数）。在单个融合 CUDA Kernel 内，外层遍历 $K_j, V_j$ 块、内层遍历 $Q_i$ 块，将 $S_{ij} = Q_i K_j^\top$、逐行 Softmax 与 $O_i \leftarrow O_i + P_{ij} V_j$ 全部锁在 SRAM/寄存器中完成，**全程不向 HBM 写回 $S$ 或 $P$**。
2. **在线 Softmax（Online Softmax）**：Softmax 依赖整行最大值与指数和，无法直接分块。FlashAttention 借助 Milakov-Gimelshein 递推，为每个 $Q_i$ 块仅维护两个极小的行统计量——当前最大值 $m_i \in \mathbb{R}^{B_r}$ 与归一化分母 $\ell_i \in \mathbb{R}^{B_r}$——每次载入新块 $K_j, V_j$ 时动态重缩放已累加的 $O_i$。
3. **反向传播重算（Backward Recomputation）**：标准训练需缓存 $O(N^2)$ 的 $S, P$ 供反向求导；FlashAttention 仅在 HBM 中保存输出 $O$ 与 $O(N)$ 的对数和指数统计量 $L_i = m_i + \log \ell_i$，反向传播时在 SRAM 内按块重算 $S_{ij}, P_{ij}$，以少量廉价 Tensor Core 重算换取 HBM 访存的量级骤降。论文同时扩展出 **Block-Sparse FlashAttention**，跳过零掩码块即可将 IO 按非零块比例 $s$ 线性缩减。

### (c) 数学与 IO 复杂度模型

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · Online Softmax 分块递推与 HBM IO 下界</div>

设处理完前 $j-1$ 个 $K,V$ 块后，$Q_i$ 块对应的行最大值、指数和与未归一化（或已归一化）输出分别为 $(m_i^{\text{old}}, \ell_i^{\text{old}}, O_i^{\text{old}})$。当载入第 $j$ 块 $(K_j, V_j)$ 计算局部分数 $S_{ij} = Q_i K_j^\top / \sqrt{d}$ 时：

$$m_{ij} = \text{rowmax}(S_{ij}), \quad \tilde{P}_{ij} = \exp(S_{ij} - m_{ij}), \quad \tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij})$$

$$m_i^{\text{new}} = \max(m_i^{\text{old}}, m_{ij}), \quad \ell_i^{\text{new}} = e^{m_i^{\text{old}} - m_i^{\text{new}}}\ell_i^{\text{old}} + e^{m_{ij} - m_i^{\text{new}}}\tilde{\ell}_{ij}$$

$$O_i^{\text{new}} = \text{diag}(\ell_i^{\text{new}})^{-1}\!\left(\text{diag}(\ell_i^{\text{old}}) e^{m_i^{\text{old}} - m_i^{\text{new}}} O_i^{\text{old}} + e^{m_{ij} - m_i^{\text{new}}} \tilde{P}_{ij} V_j\right)$$

**HBM IO 复杂度证明**：外层循环共 $T_c = \lceil N / B_c \rceil$ 次，每次读取一个 $K_j, V_j$ 块（总计完整扫描 $K, V$ 各一次，IO 为 $\Theta(Nd)$），并在内层扫描整个 $Q, O$ 一次（读写 $\Theta(Nd)$）。因此总 HBM 访存量为：

$$\text{IO}_{\text{FA}} = \Theta\!\left(Nd + T_c \cdot Nd\right) = \Theta\!\left(\frac{N^2 d}{B_c}\right) = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

当 $d = 64$、$M = 100\text{ KB}$（约 $5\times 10^4$ 个 FP16 元素）时，$d^2 / M \approx 0.08 \ll 1$，相比标准注意力的 $\Theta(Nd + N^2)$ 减少一个数量级以上 HBM 流量；论文并利用红蓝鹅卵石游戏（Red-Blue Pebble Game）证明在 $M \in [\Omega(d^2), O(Nd)]$ 区间内该复杂度达到信息论最优。
</div>

### (d) 实测收益与局限性

- **实测收益**：在 BERT-large（序列长 512）上较 MLPerf 1.1 训练纪录实现 **15%** 端到端墙钟加速；GPT-2（1K）提速 **3×**（困惑度改善 0.7）；LRA（1K–4K）提速 **2.4×**；首次使标准 Transformer 在 Path-X（16K，**61.4%** 准确率）和 Path-256（64K，**63.1%** 准确率）上突破随机猜测。
- **架构局限**：(1) FA1 外层遍历 $K,V$、内层遍历 $Q$，导致每个 $K_j$ 步都要重复读写 HBM 中的 $O_i$（后续 FA2 反转内外循环以在寄存器常驻 $O_i$）；(2) 在推理 Decode 阶段（$N_q = 1$），仅按 $Q$ 切分会导致大量 SM 闲置（必须沿 KV 维切分，即 FlashDecoding / Split-KV）；(3) 同步编程模型在 Hopper/Blackwell 上无法掩盖异步数据搬运与 Softmax 延迟。

> **Seminar 讨论问题（FA1）**：为什么在线 Softmax 重算虽然增加了反向传播总 FLOPs，却反而显著缩短了墙钟时间？在推理 Prefill 与 Decode 阶段，IO 感知优化的瓶颈分别在哪里发生转移？

---

## <span class="step-badge">Step 2</span> FA3（Hopper）与 FA4（Blackwell）（L10 选读）：非对称硬件缩放下的内核演进

进入 Hopper（H100）与 Blackwell（B200 / GB200）时代，单纯减少 HBM IO 已不足以填满算力——**片上执行单元间的并发与吞吐失配**成为新的天花板。

### 1. FlashAttention-3（`arXiv:2407.08608`, Shah et al., NeurIPS 2024）— 驾驭 Hopper 异步微架构

FA2 在 H100 上仅达到约 **35%** 的 Tensor Core 利用率，根因在于同步 `mma` 与同步内存搬运导致 Tensor Core 在等待数据加载与 Softmax 期间持续空转。FA3 围绕 Hopper 三大硬件原语重构流水线：

- **Warp 专业化（Warp Specialization）与 TMA/WGMMA 异步解耦**：将线程块内 Warp 划分为 **Producer（生产者）** 与 **Consumer（消费者）**。Producer 专用极少寄存器，异步发射 **TMA（Tensor Memory Accelerator）** 将 $K_j, V_j$ 搬入环形 SMEM 缓冲区；Consumer 释放寄存器压力，异步发射 **WGMMA（Warpgroup MMA）** 吞吐矩阵乘，彻底重叠数据搬运与计算。
- **Ping-Pong 交错调度（Interleaved Matmul & Softmax）**：在单个 CTA 内让两个 Consumer Warpgroup 交替进入临界区——当 Warpgroup 0 在特殊功能单元（SFU）上计算 Softmax 指数与规约时，Warpgroup 1 独占 Tensor Core 执行 WGMMA，消除 Softmax 造成的算力气泡。
- **FP8 块量化与非相干处理（Incoherent Processing）**：针对 FP8（E4M3）动态范围窄、注意力激活存在大离群值的问题，在量化前对 $Q, K$ 施加随机正交/Hadamard 旋转矩阵（$Q' = Q H, K' = K H$，因 $H H^\top = I$ 故内积 $Q'K'^\top = QK^\top$ 严格不变），将离群值能量均匀分散到各维度后再做块量化，使 FP8 数值误差较基线降低 **2.6×**。
- **H100 实测**：FP16 较 FA2 提速 **1.5–2.0×**，最高达 **740 TFLOPS（75% 利用率）**；FP8 接近 **1.2 PFLOPS**。

### 2. FlashAttention-4（`arXiv:2603.05451`, Zadouri et al., March 2026）— 破解 Blackwell 非对称硬件缩放

当集群升级至 **NVIDIA Blackwell（`sm_100` / B200 & GB200）**，微架构呈现出剧烈的**非对称硬件缩放（Asymmetric Hardware Scaling）**：单 SM 的 BF16 Tensor Core 吞吐较 Hopper **翻倍**，但 **Shared Memory 带宽、标量 ALU 以及负责 `exp2` 的 SFU（`MUFU.EX2`）吞吐几乎保持不变**。这导致 FA3 的 Ping-Pong 策略彻底失效——Softmax 耗时不再能隐藏在矩阵乘之后！

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 1 · Blackwell FA4 的 Tensor-Core 与 SFU 周期瓶颈比</div>

考察单个注意力分块 $(B_r, B_c, d)$ 的前向核心循环：包含两次矩阵乘 $S_{ij} = Q_i K_j^\top$（$2 B_r B_c d$ FLOPs）与 $O_i \mathrel{+}= P_{ij} V_j$（$2 B_r B_c d$ FLOPs），总 Tensor Core 计算量为 $4 B_r B_c d$ FLOPs；同时需要对 $S_{ij}$ 的全部 $B_r B_c$ 个元素执行 `exp2`（转换底数 $e^x = 2^{x \log_2 e}$）。

设单 SM 的 BF16 Tensor Core 吞吐为 $T_{\text{TC}}$（FLOPs/cycle），SFU `exp2` 吞吐为 $T_{\text{SFU}}$（ops/cycle），则处理该分块的理想 TC 周期与 SFU 周期分别为：

$$t_{\text{TC}} = \frac{4 B_r B_c d}{T_{\text{TC}}}, \qquad t_{\text{SFU}} = \frac{B_r B_c}{T_{\text{SFU}}}$$

定义 **SFU-to-TC 周期瓶颈比** $\rho_{\text{SFU/TC}}$（注意分块尺寸 $B_r B_c$ 精确消去，瓶颈完全由微架构比例与 $d$ 决定）：

$$\rho_{\text{SFU/TC}} = \frac{t_{\text{SFU}}}{t_{\text{TC}}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$$

代入 Hopper 与 Blackwell 的典型单 SM 硬件规格（$T_{\text{SFU}} = 16\text{ ops/cycle/SM}$；Hopper BF16 `wgmma` 为 $T_{\text{TC}}^{\text{H100}} = 4096\text{ FLOPs/cycle/SM}$；Blackwell BF16 `tcgen05.mma` 翻倍至 $T_{\text{TC}}^{\text{B200}} = 8192\text{ FLOPs/cycle/SM}$）：

- **Hopper (H100)**：当 $d = 128$ 时，$\rho_{\text{SFU/TC}}^{\text{H100}} = \frac{4096}{4 \times 128 \times 16} = \mathbf{0.50}$ —— SFU 仅占 TC 窗口的 50%，可通过 Ping-Pong 轻松隐藏。
- **Blackwell (B200)**：当 $d = 128$ 时，$\rho_{\text{SFU/TC}}^{\text{B200}} = \frac{8192}{4 \times 128 \times 16} = \mathbf{1.00}$ —— 仅 `exp2` 一项就已 **100% 占满** 整个 TC 窗口，任何额外 max 规约、缩放或指令发射气泡都会直接暴露为 TC 停顿；而当 $d = 64$ 时，$\rho_{\text{SFU/TC}}^{\text{B200}} = \mathbf{2.00}$，SFU 甚至比 Tensor Core **慢 2 倍**！
</div>

为打破这一非对称瓶颈，FlashAttention-4 引入四项协同创新：

1. **全异步 MMA 流水线与更大分块**：利用 Blackwell 全异步 `tcgen05` MMA 与专用硬件状态机彻底解耦指令发射与数据依赖，放大 Tile 尺寸以摊销控制开销。
2. **FMA 软件仿真多项式 `exp2` + 条件 Softmax 重缩放**：既然 SFU 饱和而 FP32 FMA 单元仍有余量，FA4 将部分 `exp2` 卸载到 FMA 单元，采用低阶多项式逼近小数部分并与整数指数位拼接，实现双路并行指数计算；同时引入**条件重缩放（Conditional Rescaling）**——仅当新块最大值 $m_{\text{new}}$ 超出旧最大值 $m_{\text{old}}$ 一定阈值时才对累加器 $O_i$ 执行乘法重缩放，大幅削减非矩阵乘 ALU 指令。
3. **Blackwell TMEM 与协同 2-CTA MMA**：将 MMA 累加器常驻于 Blackwell 新增的片上 **Tensor Memory（TMEM）** 而非挤占寄存器/SMEM；反向传播利用 **2-CTA MMA 模式**让两个 CTA 协同共享权重与累加分块，大幅减少 SMEM 带宽争用以及全局显存中对 $dQ$ 的 `atomicAdd` 竞争。
4. **纯 Python CuTe-DSL 实现**：摒弃编译极其缓慢的 C++ 模板元编程，完全基于嵌入 Python 的 **CuTe-DSL** 编写，保留底层指令级表达力的同时将编译速度提升 **20–30×**。
- **B200 实测（BF16）**：最高达到 **1,613 TFLOPS（71% 峰值利用率）**，较 **cuDNN 9.13 快 1.3×**，较 **Triton 快 2.7×**。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>FA1 (Ampere · 2022)</h4>
    <p>核心矛盾：HBM 带宽墙与 $O(N^2)$ 中间物化。<br>手段：SRAM Tiling + Online Softmax + 反向重算。<br>结果：HBM IO 降至 $\Theta(N^2 d^2 / M)$。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>FA3 (Hopper · 2024)</h4>
    <p>核心矛盾：同步执行导致 H100 利用率仅 35%。<br>手段：TMA + WGMMA + Warp 专业化 + Ping-Pong + FP8 Hadamard。<br>结果：H100 达 740 TFLOPS (FP16) / ~1.2 PFLOPS (FP8)。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>FA4 (Blackwell · 2026)</h4>
    <p>核心矛盾：非对称缩放（TC 翻倍，SFU/SMEM 停滞）。<br>手段：FMA 多项式 `exp2` + 条件重缩放 + TMEM + 2-CTA + CuTe-DSL。<br>结果：B200 达 1,613 TFLOPS (71%)，1.3× cuDNN，2.7× Triton。</p>
  </div>
</div>

---

## <span class="step-badge">Step 3</span> FlashInfer（L10 必读）：统一 Block-Sparse 推理内核与 MiniEngine M2 实战

**论文**：*FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*（Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang et al., MLSys 2025, `arXiv:2501.01005`）。

### (a) 核心瓶颈：推理服务的异构 KV 存储、长尾负载失衡与 CUDA Graph 冲突

FlashAttention 家族主要面向规整的训练/离线批处理张量，而生产级 LLM 服务引擎（SGLang、vLLM、MLC-Engine 及 CS349D-MiniEngine）面临三类截然不同的系统难题：
1. **KV 存储高度异构**：Paged KV（非连续页表）、Ragged/Packed Prefill（无填充变长拼接）、Radix Tree 共享前缀（树状拓扑）与混合 Prefill/Decode（Chunked Prefill）并存，为每种组合手写专用内核会导致代码组合爆炸。
2. **变长序列导致 SM 严重负载失衡**：同一批次内既有 128 token 的短对话又有 64K token 的长文档，按请求静态分配 Thread Block 会造成大量 SM 早早完工而少数 SM 成为拖尾 Straggler。
3. **动态调度与 CUDA Graph 静态约束的冲突**：CUDA Graph 要求每次重放的 Grid 维度、核函数指针与参数缓冲区地址完全固定，而连续批处理每一步的序列长度与页表都在变化。

### (b) 系统架构与核心机制

1. **统一 Block-Sparse 表达（BSR）与可组合格式**：FlashInfer 洞察到 **Paged KV、Ragged Tensor 与前缀树在数学上均为块稀疏（Block-Sparse Row, BSR）注意力矩阵的特例**——页大小 $P$ 即列块宽，`kv_indptr` 与 `kv_indices` 即标准 CSR/BSR 索引结构。在此基础上，FlashInfer 支持**可组合格式（Composable Formats）**，可将多级共享前缀树分解为多个独立的 BSR 层级，逐级执行高算术强度的 **Cascade Attention** 后再做精确融合。
2. **`plan()` / `run()` 解耦的负载均衡调度器与 CUDA Graph 兼容**：在每次前向传播（覆盖全部 $L_{\text{layers}}$ 层）开始前，CPU 侧调用一次 `plan()`：它根据当前批次所有请求的 KV 长度执行启发式 **Split-KV 切分与 Tile 级装箱**，把长请求拆成多个工作单元均匀派发到固定数量的持久化 CTA（Persistent Thread Blocks）中，并将调度元数据写入**预分配的静态 GPU 缓冲区**；随后每一层调用 `run()` 时，GPU 核函数仅从固定地址读取元数据，Grid 尺寸恒定不变，从而在动态变长工作负载下保持 **100% CUDA Graph 兼容性**。
3. **可定制模板与 JIT 编译**：提供参数化注意力模板（支持自定义变体如 GQA 组内融合、RoPE、ALiBi、Logit Soft-Capping、Sliding Window 与 FP8/INT4 KV），按需 **Just-In-Time（JIT）** 编译生成特化二进制，消除离线编译膨胀。

### (c) 数学与 IO 收益模型：Cascade 共享前缀注意力

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 2 · FlashInfer Cascade Attention 的 HBM IO 削减与算术强度跃升</div>

假设并发批次包含 $B$ 个解码请求（每请求 $q=1$ 个 Query token），它们共享长度为 $L_p$ 的公共系统提示词/文档前缀，并各自拥有长度为 $L_s$ 的私有后缀。模型有 $H_q$ 个查询头、$H_{kv}$ 个 KV 头（GQA 分组比 $G = H_q / H_{kv}$）、头维度 $d$、单元素字节数 $b$（BF16 时 $b=2$）。

**基线（独立 Paged Decode，无前缀融合）**：每个请求独立读取完整 KV 序列（$L_p + L_s$）。整个批次读取共享前缀 KV 的 HBM 流量为：

$$\text{IO}_{\text{base}}^{\text{prefix}} = B \cdot \left(2 L_p H_{kv} d b\right)$$

此时每个 KV 头仅服务 $G$ 个 Query 向量，算术强度为 $\text{AI}_{\text{base}} = \frac{4 B L_p H_q d}{2 B L_p H_{kv} d b} = \frac{2G}{b}$（以 Qwen3 为例 $G=4, b=2 \implies \text{AI} = 4\text{ FLOPs/Byte}$，远低于 H100 的 ~295 FLOPs/Byte 拐点，彻底受限于显存带宽）。

**FlashInfer Cascade Attention（两级分解 + 精确 LSE 归约）**：
- **Level 1（共享前缀级）**：将全部 $B$ 个请求的 Query 打包为矩阵 $Q \in \mathbb{R}^{(B \cdot G) \times d}$（按 KV 头组织），与共享前缀 KV $(K_p, V_p)$ 执行一次类 Prefill 的稠密矩阵乘，输出局部结果 $(O^{(1)}, m^{(1)}, \ell^{(1)})$。**共享前缀 KV 仅从 HBM 读取一次！**

  $$\text{IO}_{\text{cascade}}^{\text{prefix}} = 2 L_p H_{kv} d b = \frac{1}{B}\,\text{IO}_{\text{base}}^{\text{prefix}}, \qquad \text{AI}_{\text{cascade}}^{\text{prefix}} = \frac{2 B G}{b} = B \cdot \text{AI}_{\text{base}}$$

- **Level 2（私有后缀级）**：各请求独立对私有后缀 $(K_{s,r}, V_{s,r})$ 执行常规 Decode，得到 $(O^{(2)}, m^{(2)}, \ell^{(2)})$。
- **精确归约（LSE Merge）**：利用 Log-Sum-Exp 的结合律合并两级结果（数学上与单遍完整注意力完全等价）：

  $$m = \max\!\left(m^{(1)}, m^{(2)}\right), \qquad O = \frac{e^{m^{(1)} - m}\ell^{(1)} O^{(1)} + e^{m^{(2)} - m}\ell^{(2)} O^{(2)}}{e^{m^{(1)} - m}\ell^{(1)} + e^{m^{(2)} - m}\ell^{(2)}}$$

总 HBM 读流量缩减倍率（忽略微小 Query/Output IO）为：

$$\frac{\text{IO}_{\text{base}}}{\text{IO}_{\text{cascade}}} = \frac{B(L_p + L_s)}{L_p + B L_s}$$

当 $B = 64, L_p = 8192, L_s = 512$ 时，HBM 读取量直接下降 **$\frac{64 \times 8704}{8192 + 32768} \approx 13.6\times$**，且 Level 1 的算术强度放大 $64\times$（从 $4$ 跃升至 $256\text{ FLOPs/Byte}$），成功从 Memory-Bound 推入 Compute-Bound！
</div>

### (d) 实测收益、局限与 CS349D-MiniEngine Milestone 2 代码映射

- **实测收益**：相比编译器后端降低 **29–69%** 的 Token 间延迟（ITL）；长上下文推理延迟降低 **28–30%**；并行生成（Parallel Generation / 多分支采样）提速 **13–17%**。局限在于 `plan()` 的主机端规划需要跨多层摊销，且首次遇到新配置组合会触发 JIT 编译延迟（工程上通过磁盘缓存规避）。
- **直连 CS349D-MiniEngine Milestone 2**：在 `upstream-miniengine/miniengine/model.py` 与 `engine.py` 中，PagedAttention 后端直接封装了 `FlashInferContext`：引擎初始化时为共享工作区创建 `BatchPrefillWithPagedKVCacheWrapper` 与 `BatchDecodeWithPagedKVCacheWrapper`（`kv_layout="NHD"`）；启用 `--cuda-graph` 时，引擎按桶批量大小（如 `1,2,4,8,16,32`）预分配静态 `paged_kv_indptr_buffer`、`paged_kv_indices_buffer`、`paged_kv_last_page_len_buffer` 并开启 `use_cuda_graph=True`。每次前向只需在所有 36 层之前调用一次 `wrapper.plan(...)`，随后每一层调用 `append_paged_kv_cache` 写入新 KV 并执行 `fi_ctx.wrapper.run(q_v, (k_pool, v_pool))`，完美兑现了 Milestone 2 要求的零拷贝分页池、无填充打包 Prefill 与 CUDA Graph 重放（相比 `paged + torch.compile` 再提速 ≥20%）。

> **Seminar 讨论问题（FlashInfer）**：当多级 Radix Tree 的前缀共享扇出 $B$ 很小时（如 $B=2$），Cascade Attention 引入的二次内核启动与 LSE 归约开销是否可能抵消其收益？系统应如何制定 Cascade 分层的代价阈值？

---

## <span class="step-badge">Step 4</span> Mamba（L11 选读）与 Marconi（L11 必读）：混合架构前缀缓存的状态不可切片困境

从 Lecture 11 起，课程视角从“加速二次复杂度的标准注意力”转向**重构序列建模架构本身**——但架构变革立刻在系统层引爆了全新的推理难题。

### 1. Mamba（`arXiv:2312.00752`, Albert Gu & Tri Dao, Dec 2023）— 选择性状态空间模型与 $O(1)$ 状态

传统线性时间 SSM（如 S4）使用输入无关的线性时不变（LTI）参数 $(A, B, C)$，虽可用 FFT 卷积并行训练，却无法基于 token 内容动态决定“记住或遗忘”，在语言建模与上下文复制任务上明显弱于 Transformer。**Mamba（S6）** 的核心突破在于：

- **输入选择性机制（Selectivity）**：让离散化步长 $\Delta_t = \text{softplus}(\text{Linear}(x_t))$ 以及投影矩阵 $B_t = s_B(x_t), C_t = s_C(x_t)$ 成为当前输入 $x_t$ 的函数，经零阶保持（ZOH）离散化后按如下递推更新固定维度隐状态 $h_t \in \mathbb{R}^{D \times N}$：

  $$\bar{A}_t = \exp(\Delta_t A), \qquad \bar{B}_t = (\Delta_t A)^{-1}(\exp(\Delta_t A) - I)\Delta_t B_t \approx \Delta_t B_t, \qquad h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

- **硬件感知并行扫描（Hardware-Aware Parallel Scan）**：失去 LTI 属性后无法使用 FFT 卷积；Mamba 在 GPU SRAM 中融合离散化、并行结合律前缀扫描（Work-efficient Parallel Scan）与输出映射，避免把扩展后的 $(B, L, D, N)$ 状态物化到 HBM。
- **推理优势与短板**：Prefill 时间复杂度降至 $O(L)$，Decode 隐状态显存为**常数 $O(1)$**（与上下文长度 $L$ 无关），推理吞吐较同规模 Transformer 提升 **5×**，Mamba-3B 性能追平两倍参数量的 Transformer。然而，将无限长的历史压缩进固定大小 $h_t$ 导致纯 SSM 在精确长程检索（Needle-in-a-Haystack）与高保真上下文复制上弱于 Attention——由此催生了工业界主流的 **Hybrid LLMs**（如 Jamba、Zamba、Bamba、Hymba、MiniMax-01 等交替堆叠 Transformer 注意力层与 Mamba/SSM 层的混合架构）。

### 2. Marconi（MLSys 2025 Outstanding Paper Honorable Mention, Pan, Wang, Jia, Dao, Netravali et al.）

#### (a) 核心瓶颈：SSM 隐状态的原地覆写打破了 KV 前缀缓存的“可切片性”

<div markdown="1" class="intuition-box">
<div class="box-label">系统洞察 · 为什么 RadixAttention 不能直接用于 Hybrid LLM？</div>

在纯 Transformer 中，长度为 $L_c$ 的缓存 KV 序列 $[K_1, \dots, K_{L_c}]$ 是**逐 token 可切片（Token-Sliceable）**的：只要新请求与缓存条目共享长度为 $p < L_c$ 的任意前缀，引擎即可零代价截取前 $p$ 个槽位直接复用。但在 Hybrid LLM 中，SSM/Mamba 层的递推状态 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$ 是**原地覆写（In-Place Mutation）**的——一旦推进到 $h_{L_c}$，旧状态 $h_p$ 已被不可逆覆盖，既无法切片也无法低成本回滚（$\bar{A}_t$ 的特征值衰减导致数值不可逆）。若仅在请求末尾保存一次 SSM 状态，任何局部前缀重叠的命中率将暴跌至零；若在每个 token 位置都保存一份完整 SSM 检查点，则会把 $O(1)$ 状态重新膨胀为 $O(L)$ 显存灾难！
</div>

#### (b) 系统架构与核心机制

Marconi 是首个面向 Hybrid（Attention + SSM）LLM 的前缀缓存系统，包含三大核心组件：

1. **混合重叠与命中分类学（Hybrid Overlap Taxonomy）**：系统化刻画新请求前缀 $p$ 与前缀树中已缓存分支（总长 $L_c$，带有离散 SSM 检查点集合 $\{c_1, \dots, c_K\}$）的拓扑关系：
   - *精确检查点命中*（$p \in \{c_k\}$）：Attention KV 与 SSM 状态全部直接复用；
   - *次优回退命中*（$c_k < p < c_{k+1}$）：SSM 必须回退至最近祖先检查点 $c_k$，并重新前向计算 $(p - c_k)$ 个中间 token 以重建 $h_p$（即便这 $(p-c_k)$ 个 token 的 Attention KV 仍在池中，SSM 层仍需重算）；
   - *边中段分叉未命中*（$p < c_1$）：SSM 层完全无法复用，前缀收益归零。
2. **复用可能性预测（Reuse-Likelihood Forecasting）**：利用请求前缀树的历史访问模式与结构信号，预测哪些中间 token 位置（如共享系统提示词边界、RAG 文档块边界、多轮对话轮次边界）在未来最可能发生分支复用，仅在这些高概率分叉点有选择地物化 SSM 检查点，避免盲目等距或逐 token 落盘。
3. **计算/显存比准入与驱逐策略（Compute-to-Footprint Admission & Eviction）**：打破纯 Transformer 引擎中“所有 KV token 单位字节价值等价 → 统一 LRU 驱逐”的假设。在混合模型中，缓存一个深前缀检查点可节省 $O(L)$ 的全模型 Prefill 算力，而其 SSM 边际显存是固定的常数 $N_M S_M$；相反，缓存一个极短前缀检查点几乎不省算力，却要白白支付整份 $N_M S_M$ 显存。Marconi 将**预测复用概率 × 节省的计算量 / 边际显存占用**作为统一效用指标，同时指导缓存准入与驱逐淘汰。

#### (c) 数学与代价模型：混合检查点间距与计算/显存权衡

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 3 · Marconi 混合状态检查点最优间距与准入效用公式</div>

设某 Hybrid LLM 包含 $N_A$ 个 Attention 层（单层每 token KV 占用 $s_A$ 字节）与 $N_M$ 个 SSM/Mamba 层（单层单份循环状态占用常数 $S_M$ 字节）。对一段长度 $L$ 的缓存前缀，若在其中等距放置 $K$ 个 SSM 检查点（间距 $\Delta = L/K$），其总显存开销为：

$$M(L, K) = N_A s_A L + K \cdot N_M S_M$$

假设后续请求以均匀分布在前 $L$ 个 token 的某处 $p$ 发生分叉，则必须回退到最近检查点 $\lfloor p / \Delta \rfloor \Delta$，平均被迫重算的 token 数为 $\mathbb{E}[p \bmod \Delta] \approx \frac{\Delta}{2} = \frac{L}{2K}$。记单 token Prefill 算力代价为 $c_{\text{tok}}$，HBM 容量的拉格朗日乘子（显存影子价格，单位为算力/字节）为 $\lambda$，则总期望代价为：

$$J(K) = c_{\text{tok}} \cdot \frac{L}{2K} + \lambda \cdot K N_M S_M$$

令 $\frac{dJ}{dK} = -\frac{c_{\text{tok}} L}{2K^2} + \lambda N_M S_M = 0$，解得理论最优检查点数 $K^*$ 与检查点间距 $\Delta^*$：

$$K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}}, \qquad \Delta^* = \frac{L}{K^*} = \sqrt{\frac{2 \lambda L N_M S_M}{c_{\text{tok}}}}$$

进一步地，在非均匀真实流量下，针对任意候选分叉位置 $L$（距离父检查点偏移 $\delta L = L - L_{\text{parent}}$），Marconi 的**计算/显存比效用函数（Compute-to-Footprint Utility）**刻画了其准入与保留优先级：

$$U(L) = \frac{P_{\text{reuse}}(L) \cdot C_{\text{save}}(\delta L)}{M_{\text{delta}}(\delta L)} = \frac{P_{\text{reuse}}(L) \cdot c_{\text{tok}}\,\delta L}{N_A s_A\,\delta L + N_M S_M}$$

关键推论：当 $\delta L$ 很小时，分母被常数项 $N_M S_M$ 主导，$U(L) \propto \delta L$ 极低（应拒绝准入，防止碎片检查点挤爆 HBM）；随着 $\delta L$ 增大，$U(L)$ 渐近趋近于 $\frac{P_{\text{reuse}}(L)\cdot c_{\text{tok}}}{N_A s_A}$，只有同时具备高复用概率与足够跨度的检查点才值得常驻显存。
</div>

#### (d) 实测收益与局限性

- **实测收益**：在多轮对话、共享模板与长上下文工作负载下，Marconi 相比朴素混合前缀缓存实现了最高 **34.4× 的 Token 命中率提升**，并带来显著的 **TTFT 下降**，荣获 **MLSys 2025 杰出论文荣誉提名（Outstanding Paper Honorable Mention）**。
- **权衡与局限**：复用预测器依赖工作负载的前缀统计规律（面对完全冷启动或高度非平稳流量时预测退化）；若检查点密度配置过高，多份 SSM 状态副本会部分抵消 Mamba 原本的显存节省优势。

> **Seminar 讨论问题（Marconi）**：当 Hybrid LLM 中 Attention 层比例从 10%（如 Jamba 的 1:7 混合比）提升至 50% 时，根据上述公式，最优检查点间距 $\Delta^*$ 与准入阈值 $\delta L$ 会如何移动？在 PD 分离（Disaggregated Serving）集群中，跨节点通过 RDMA 传输 SSM 检查点与 KV Cache 的调度策略应如何改造？

---

## <span class="step-badge">Step 5</span> DeepSeek-V3.2（L11 必读）：MLA 之上的细粒度稀疏注意力（DSA）

**论文**：*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*（DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue et al., Dec 2025, `arXiv:2512.02556`）。

### (a) 核心瓶颈：MLA 压缩了 KV 显存，却未改变 $O(L^2)$ 计算复杂度

DeepSeek-V2/V3 引入的 **多头潜在注意力（Multi-head Latent Attention, MLA）** 将每 token 的多头 $K, V$ 联合投影为一个极低维的共享压缩潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（$d_c \ll H_q d_h$），在推理 Decode 阶段通过矩阵吸收（Matrix Absorption）等价为共享潜向量的 MQA 模式，将 KV Cache 显存压减至传统 MHA 的几分之一。然而，**MLA 本质仍是稠密注意力**：当上下文长度 $L$ 扩展至 128K 以上，以及大规模强化学习（RL）后训练与 Agentic 长轨迹推理普及后，$O(L^2)$ 的主注意力计算与长序列 Decode 访存重新成为吞吐瓶颈。

### (b) 系统架构与核心机制：DeepSeek Sparse Attention（DSA）

DeepSeek-V3.2 在 MLA 之上构建原生细粒度稀疏机制 **DSA**，由两大模块与两阶段训练协议组成：

1. **轻量级 FP8 Lightning Indexer（闪电索引器）**：对当前 Query token $t$ 与全部历史 token $s \le t$，使用极少索引头数 $H_I$、紧凑维度 $d_I$、**FP8 低精度**与 **ReLU 激活**计算标量相关性打分 $I_{t,s}$：

   $$I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}^{I} \cdot \text{ReLU}\!\left(q_{t,j}^{I} \cdot k_s^{I}\right)$$

   其中 $q_{t,j}^{I}, w_{t,j}^{I}$ 由当前隐状态 $h_t$ 线性映射生成，$k_s^{I}$ 由历史 token $h_s$ 映射生成。选用 **ReLU + FP8** 是极致的软硬件协同决策：既避免 Softmax 触发 Blackwell/Hopper 的 SFU 指数瓶颈，又充分利用 FP8 Tensor Core 的双倍峰值算力。
2. **细粒度 Top-$k$ Token 选择器（Fine-Grained Token Selection）**：按 $I_{t,s}$ 为每个 Query token $t$ 精确挑出得分最高的 $k$ 个历史 token 索引集合 $\mathcal{S}_t = \text{TopK}_s(I_{t,s})$，仅从 KV 池中提取对应的 $k$ 个压缩 MLA 潜在向量 $\{c_s^{KV} : s \in \mathcal{S}_t\}$ 送入主 MLA 注意力计算：

   $$u_t = \text{Attn}\!\left(h_t,\; \{c_s^{KV} \mid s \in \mathcal{S}_t\}\right)$$

   **与 MLA 架构的深层耦合**：在标准 MHA/GQA 中，若不同 Query 头各自选择不同的 Top-$k$ token，会导致极其破碎的 HBM 随机访存；而在 MLA（MQA 吸收模式）中，**所有 $H_q$ 个查询头共享同一份压缩潜向量 $c_s^{KV}$**，因此 token 级统一的 $\mathcal{S}_t$ 使得每搬运一次 $c_s^{KV}$ 即可被全部 $H_q$ 个头复用，大幅提升了稀疏 Gather 后的算术强度！
3. **两阶段继续训练范式（Dense Warm-up → Sparse Continued Training）**：直接从零训练稀疏注意力易因梯度稀疏而崩溃。DeepSeek-V3.2 从已训练好的稠密 MLA 检查点出发：
   - **Stage 1（稠密热身 KL 蒸馏）**：保持主注意力稠密且冻结主模型全部参数，仅训练 Lightning Indexer——将主注意力各头聚合后的真实注意力分布 $p_t$ 作为目标，用 **KL 散度损失** $\mathcal{L}_I = \sum_t D_{\text{KL}}\!\left(p_{t,:} \,\|\, \text{softmax}(I_{t,:})\right)$ 监督索引器快速学会对齐关键 token；
   - **Stage 2（稀疏继续训练）**：正式开启 Top-$k$ 选择器并解冻主模型参数，在主模型优化语言建模（及后续大规模 RL 与 Agentic 任务合成微调）的同时，保持索引器在被选中的稀疏集合上进行 KL 对齐，使模型表征与稀疏检索模式端到端共同适应。

### (c) 数学与复杂度模型：$O(L\cdot k)$ 稀疏主注意力 vs $O(L^2)$ 稠密基线

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 4 · DeepSeek-V3.2 DSA 的有效复杂度、成本系数与盈亏平衡点</div>

考察长度为 $L$ 的因果 Prefill 序列（忽略低阶投影项，聚焦注意力核心矩阵乘）。记主 MLA 注意力头数为 $H_q$、有效键值头维度和为 $D_{\text{main}} = d_k + d_v$（BF16），Lightning Indexer 头数为 $H_I$、头维度为 $d_I$（FP8，相对 BF16 硬件吞吐倍率 $\eta_{\text{FP8}} \approx 2$），每个 Query 仅选 Top-$k$ 历史 token（$k \ll L$，例如 $k = 2048$）。

1. **稠密因果注意力计算时间（归一化为 BF16 等效 FLOPs）**：

   $$T_{\text{dense}}(L) \propto \frac{1}{2} L^2 \cdot H_q D_{\text{main}}$$

2. **DSA 计算时间（FP8 索引器 + 稀疏 BF16 主注意力）**：

   $$T_{\text{DSA}}(L) \propto \underbrace{\frac{1}{2} L^2 \cdot \frac{H_I d_I}{\eta_{\text{FP8}}}}_{\text{FP8 Lightning Indexer}} + \underbrace{L \cdot k \cdot H_q D_{\text{main}}}_{\text{Main } O(L\cdot k) \text{ Sparse MLA}}$$

3. **有效计算压缩比与盈亏平衡长度**：定义索引器相对主注意力的微小常数系数 $\alpha = \frac{H_I d_I}{\eta_{\text{FP8}}\, H_q D_{\text{main}}} \ll 1$，则总加速比为：

   $$\text{Speedup}_{\text{DSA}}(L) = \frac{T_{\text{dense}}(L)}{T_{\text{DSA}}(L)} = \frac{1}{\alpha + \frac{2k}{L}}$$

   - 当 $L \le 2k$ 时，稀疏选择无加速收益（直接走稠密路径即可）；
   - 当 $L \gg 2k$ 时（例如 $L = 128\text{K}, k = 2048 \implies \frac{2k}{L} = \frac{1}{32} \approx 0.031$），只要设计满足 $\alpha \ll 0.03$，主注意力核心计算从 $O(L^2)$ 锐减至 **$O(L\cdot k)$**，获得一个数量级以上的核心加速；
   - **Decode 阶段带宽优势更显著**：每生成一个新 token，传统稠密 MLA 需扫描全部 $L$ 个压缩潜向量，而 DSA 仅扫描轻量化 FP8 索引键 $k_s^I$ 后随机读取 $k$ 个 $c_s^{KV}$，将主注意力 HBM 读取量从 $O(L)$ 封顶在 **$O(k)$ 常数级**！
</div>

### (d) 实测收益与局限性

- **实测收益**：结合 DSA、可扩展强化学习协议与大规模 Agentic 任务合成流水线，**DeepSeek-V3.2** 在保持长上下文极高计算效率的同时，综合性能达到 **GPT-5** 级别；高算力版本 **DeepSeek-V3.2-Speciale** 超越 GPT-5，推理能力与 Gemini-3.0-Pro 持平，并在 **2025 年国际数学奥林匹克（IMO）** 与 **2025 年国际信息学奥林匹克（IOI）** 上均斩获**金牌成绩**。
- **架构权衡与极限**：(1) Lightning Indexer 虽有极小常数 $\alpha$，但其渐近复杂度仍为 $O(L^2)$——当上下文未来迈向 $L \ge 1\text{M}$ 且 $\alpha > 2k/L$ 时，索引器自身将成为新的主导项，届时需要引入分层块索引或树状近似检索；(2) Top-$k$ 细粒度选取在系统实现上要求定制支持间接索引 Gather 的融合稀疏内核（与 FlashInfer/FA4 形成下一代算子协同）。

> **Seminar 讨论问题（DeepSeek-V3.2 DSA）**：为什么 DeepSeek-V3.2 选择在 MLA 之上做细粒度 token 级 Top-$k$ 稀疏，而不是像早期工作那样做粗粒度块级（Block-level）稀疏？如果在标准 GQA（无 MLA 吸收）模型上强行移植 DSA，Decode 阶段的 HBM 访问模式会发生什么退化？

---

## <span class="step-badge">Step 6</span> 全景对照与 Seminar 深度思考题

下表将 Lecture 10 与 Lecture 11 的全部 7 篇核心文献按优化层级、复杂度与系统权衡统一收敛，便于横向对照：

| 系统 / 论文 | 课程定位 | 优化层级 | 核心机理 | 复杂度 / 关键实测收益 | 主要系统权衡 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FlashAttention** (`2205.14135`) | L10 必读 | 单算子片上存储 | SRAM Tiling + Online Softmax + 反向重算 | HBM IO $\Theta(N^2) \to \Theta(N^2 d^2/M)$；GPT-2 3× | 反向额外重算 FLOPs；未适配动态分页服务 |
| **FlashAttention-3** (`2407.08608`) | L10 选读 | Hopper 异步流水 | TMA + WGMMA + Warp 专业化 + Ping-Pong + FP8 Hadamard | H100 FP16 740 TFLOPS (75%)；FP8 ~1.2 PFLOPS，误差降 2.6× | 深度绑定 SM90 微架构；Blackwell 下 SFU 失配 |
| **FlashAttention-4** (`2603.05451`) | L10 选读 | Blackwell 非对称缩放 | FMA 多项式 `exp2` + 条件重缩放 + TMEM + 2-CTA + CuTe-DSL | B200 1,613 TFLOPS (71%)；1.3× cuDNN，2.7× Triton；编译快 20–30× | 多项式逼近与条件重缩放需严格校准数值误差上界 |
| **FlashInfer** (`2501.01005`) | L10 必读 | 推理服务内核引擎 | 统一 BSR + Cascade 前缀树 + `plan()`/`run()` CUDA Graph + JIT | ITL 降 29–69%，长上下文降 28–30%，并行生成快 13–17% | 主机端 `plan()` 需跨层摊销；首次运行有 JIT 编译延迟 |
| **Mamba** (`2312.00752`) | L11 选读 | 序列模型架构 | 输入选择性 SSM ($\Delta,B,C$) + 硬件感知并行扫描 | $O(L)$ 时间、$O(1)$ Decode 状态；5× 吞吐 | 固定维压缩状态在精确长程检索上弱于全注意力 |
| **Marconi** (`MLSys 2025`) | L11 必读 | 混合模型前缀缓存 | 重叠分类学 + 复用预测 + 计算/显存比准入驱逐 | 最高 **34.4×** Token 命中率提升，显著降 TTFT | 预测依赖负载平稳性；密集检查点占用额外 HBM |
| **DeepSeek-V3.2 DSA** (`2512.02556`) | L11 必读 | 原生稀疏 MLA | FP8 ReLU Lightning Indexer + Top-$k$ + 稠密 KL 蒸馏热身 | 主注意力 $O(L^2) \to O(L\cdot k)$；Speciale 获 IMO/IOI 金牌 | 索引器仍为小常数 $O(L^2)$；高度依赖 MLA 共享潜向量 |

<div markdown="1" class="takeaway">
**核心方法论总结**：观察 Lecture 10 与 11 的交汇点可以发现，2026 年的 AI 推理基础设施已彻底告别“算法与系统各自演进”的时代——**FlashAttention-4** 是微架构比例（TC vs SFU）反向塑造数学逼近（多项式 `exp2`）的典范；**FlashInfer** 证明了把页表与前缀树抽象为统一稀疏矩阵才能同时拿下性能与 CUDA Graph；**Marconi** 揭示了新模型架构（Hybrid SSM）会打破既有系统缓存的核心不变式（状态可切片性）；而 **DeepSeek-V3.2 DSA** 则展示了“模型压缩（MLA）+ 硬件友好稀疏索引（FP8 ReLU）”的联合设计如何同时赢得推理效率与推理智能上限。
</div>

### Seminar 深度思考与定量练习

{% details 思考题 1：Blackwell FA4 的 SFU 瓶颈定量评估与 FMA 仿真卸载比例 %}
**题目**：在 NVIDIA B200（`sm_100`）上，单 SM 的 BF16 Tensor Core 吞吐为 $T_{\text{TC}} = 8192\text{ FLOPs/cycle}$，SFU 吞吐为 $T_{\text{SFU}} = 16\text{ ops/cycle}$。
1. 当头维度 $d = 64$ 时，若全部 `exp2` 均由硬件 SFU 执行，理想情况下 SFU 周期是 Tensor Core 周期的几倍？此时即使不计任何其他开销，Attention 内核的理论 Tensor Core 利用率上限会被压低到多少？
2. 若通过 FA4 的软件多项式仿真将比例为 $\beta$ 的 `exp2` 卸载到 FMA 单元并行执行，至少需要多大的卸载比例 $\beta$，才能使剩余的硬件 SFU 周期不超过 Tensor Core 周期？

**参考解答**：
1. 由 Step 2 推导公式 $\rho_{\text{SFU/TC}} = \frac{T_{\text{TC}}}{4 d \cdot T_{\text{SFU}}}$，代入 $d = 64$：

   $$\rho_{\text{SFU/TC}}(d=64) = \frac{8192}{4 \times 64 \times 16} = \mathbf{2.0}$$

   即硬件 SFU 周期是 Tensor Core 周期的 **2 倍**。由于两者受限于较慢者，内核耗时至少为 $t_{\text{SFU}} = 2 t_{\text{TC}}$，理论 Tensor Core 利用率上限被直接腰斩至 **50%**（若计入 max 规约、重缩放和指令停顿，实际利用率会跌破 40%）。
2. 将比例 $\beta$ 的元素卸载至 FMA 后，硬件 SFU 仅需处理 $(1-\beta)$ 比例的 `exp2`，其周期降至 $(1-\beta) \cdot t_{\text{SFU}}$。为使其不再阻塞 Tensor Core，需满足：

   $$(1 - \beta) \cdot \rho_{\text{SFU/TC}} \le 1 \implies 1 - \beta \le \frac{1}{2} \implies \beta \ge \mathbf{50\%}$$

   换言之，在 $d=64$ 下至少需要将 **一半以上** 的指数运算分流到 FMA 单元（且同时借助条件重缩放释放 FMA 吞吐），才能重新释放 Blackwell Tensor Core 的算力。
{% enddetails %}

{% details 思考题 2：FlashInfer Cascade Attention 带宽收益与 MiniEngine M2 CUDA Graph 不变式 %}
**题目**：考虑使用 CS349D-MiniEngine（Qwen3-4B 配置：$H_q = 32, H_{kv} = 8, d = 128$，BF16 每元素 2 字节，36 层）运行一个批量大小 $B = 32$ 的 Agent 推理批次，所有请求共享一段长 $L_p = 4096$ 的工具定义系统提示词，各自另有 $L_s = 256$ 的私有对话历史。
1. 对比传统独立 Paged Decode 与 FlashInfer Cascade Attention，计算单步 Decode（36 层合计）的总 KV Cache HBM 读取量（单位 GB）以及共享前缀层的算术强度变化。
2. 结合 `miniengine/engine.py` 的实现，解释为什么 `BatchDecodeWithPagedKVCacheWrapper` 在开启 `use_cuda_graph=True` 时必须将 `plan()` 放在图重放之外，并预分配 `paged_kv_indptr_buffer` 等静态张量？

**参考解答**：
1. 每层单 token 的 K+V 字节数为 $2 \times H_{kv} \times d \times 2 = 2 \times 8 \times 128 \times 2 = 4096\text{ B} = 4\text{ KB}$；全模型 36 层合计 $36 \times 4\text{ KB} = 144\text{ KB/token}$。
   - **基线（独立 Paged Decode）**：读取总 token-引用数为 $B(L_p + L_s) = 32 \times (4096 + 256) = 139{,}264$，36 层总 HBM 读取量 $\approx 139{,}264 \times 144\text{ KB} \approx \mathbf{19.12\text{ GB}}$。算术强度仅由 GQA 组比 $G = 32/8 = 4$ 决定：$\text{AI}_{\text{base}} = 2G/b = \mathbf{4\text{ FLOPs/Byte}}$。
   - **Cascade Attention**：共享前缀仅读 1 次，总读取 token 数为 $L_p + B L_s = 4096 + 32 \times 256 = 12{,}288$，36 层总 HBM 读取量 $\approx 12{,}288 \times 144\text{ KB} \approx \mathbf{1.69\text{ GB}}$，HBM 流量锐减 **$11.33\times$**！共享前缀级算术强度跃升 $32\times$ 至 $\mathbf{128\text{ FLOPs/Byte}}$，大幅逼近计算密集区。
2. CUDA Graph 录制的是固定 GPU 虚拟内存地址与固定 Grid/Block 启动参数的指令序列，禁止图内出现动态内存分配或 CPU↔GPU 同步。`plan()` 需在 CPU 端根据本步动态变化的请求序列长度重新划分 Split-KV 任务并填充调度表，因此必须在图外执行；而把 `plan()` 的输出原地拷入预分配的静态 `paged_kv_indptr_buffer` / `paged_kv_indices_buffer` / `paged_kv_last_page_len_buffer` 后，图内录制好的 `wrapper.run()` 就能始终从同一指针读取最新页表与负载均衡计划，兼顾动态调度与零 Python 启动开销。
{% enddetails %}

{% details 思考题 3：Marconi 混合架构检查点最优间距与准入决策定量计算 %}
**题目**：某 32 层 Hybrid LLM 由 4 层 Attention 与 28 层 Mamba 组成。已知单层 Attention 每 token KV 占用 $s_A = 4\text{ KB}$，单层 Mamba 循环状态占用 $S_M = 256\text{ KB}$。对于一段长度 $L = 8192$ tokens 的文档前缀：
1. 计算该前缀仅保存 Attention KV 所需的显存，以及额外放置 $K = 4$ 个等距 Mamba 检查点所增加的显存开销占比。
2. 若在距父检查点仅 $\delta L = 64$ tokens 处出现一个复用概率 $P_{\text{reuse}} = 0.8$ 的短分叉，对比另一处距父检查点 $\delta L = 2048$ tokens、复用概率 $P_{\text{reuse}} = 0.4$ 的长分叉，根据 Marconi 的计算/显存比效用 $U(L)$，哪一个应优先准入 HBM？

**参考解答**：
1. 4 层 Attention 的 $L = 8192$ tokens KV 显存为：$N_A s_A L = 4 \times 4\text{ KB} \times 8192 = 131{,}072\text{ KB} = \mathbf{128\text{ MB}}$。
   单份完整 Mamba 检查点（28 层）占用：$N_M S_M = 28 \times 256\text{ KB} = 7{,}168\text{ KB} = \mathbf{7\text{ MB}}$。
   放置 $K = 4$ 个检查点仅增加 $4 \times 7\text{ MB} = \mathbf{28\text{ MB}}$，占 Attention KV 显存的 **21.9%**（总显存 156 MB），却将随机分叉的期望重算长度从 4096 tokens 压降至 1024 tokens（减少 75%）。
2. 代入效用公式 $U = \frac{P_{\text{reuse}}\cdot c_{\text{tok}}\,\delta L}{N_A s_A\,\delta L + N_M S_M}$（其中 $N_A s_A = 16\text{ KB/tok}$，$N_M S_M = 7168\text{ KB}$）：
   - **短分叉（$\delta L = 64, P = 0.8$）**：边际显存 $16 \times 64 + 7168 = 8192\text{ KB}$，效用 $U_{\text{short}} = \frac{0.8 \times 64}{8192} c_{\text{tok}} = \mathbf{0.00625\, c_{\text{tok}}\text{ / KB}}$。
   - **长分叉（$\delta L = 2048, P = 0.4$）**：边际显存 $16 \times 2048 + 7168 = 39{,}936\text{ KB}$，效用 $U_{\text{long}} = \frac{0.4 \times 2048}{39{,}936} c_{\text{tok}} = \mathbf{0.02051\, c_{\text{tok}}\text{ / KB}}$。
   尽管短分叉复用概率高出一倍，但其固定 7 MB 的 Mamba 状态开销严重稀释了单位字节节省的算力，长分叉的单位显存效用是短分叉的 **3.28×**，因此 Marconi 会优先准入长分叉并拒绝低效的短分叉检查点。
{% enddetails %}

{% details 思考题 4：DeepSeek-V3.2 DSA 的盈亏平衡点与 MLA 耦合必要性 %}
**题目**：在 DeepSeek-V3.2 的 DSA 架构中，假设主 MLA 注意力有 $H_q = 128$ 个查询头、等效头维度和 $D_{\text{main}} = 256$（BF16），FP8 Lightning Indexer 有 $H_I = 32$ 个索引头、$d_I = 64$（FP8 相对 BF16 吞吐加速 $\eta_{\text{FP8}} = 2$），Top-$k$ 固定为 $k = 2048$。
1. 计算索引器相对成本系数 $\alpha$，并求 Prefill 长度 $L = 65{,}536$ 与 $L = 131{,}072$ 时核心注意力的理论加速比。
2. 当上下文继续拉长至 $L \to \infty$ 时，DSA 加速比的理论渐近上限是多少？此时系统瓶颈转移到了哪里？

**参考解答**：
1. 首先计算索引器相对主注意力的成本系数 $\alpha$：

   $$\alpha = \frac{H_I d_I}{\eta_{\text{FP8}} \cdot H_q D_{\text{main}}} = \frac{32 \times 64}{2 \times 128 \times 256} = \frac{2048}{65{,}536} = \frac{1}{32} = \mathbf{0.03125}$$

   代入加速比公式 $\text{Speedup}(L) = \frac{1}{\alpha + 2k/L}$：
   - 当 $L = 65{,}536$（64K）时：$\frac{2k}{L} = \frac{4096}{65{,}536} = 0.0625$，理论加速比 $= \frac{1}{0.03125 + 0.0625} \approx \mathbf{10.7\times}$。
   - 当 $L = 131{,}072$（128K）时：$\frac{2k}{L} = \frac{4096}{131{,}072} = 0.03125$，理论加速比 $= \frac{1}{0.03125 + 0.03125} = \mathbf{16.0\times}$。
2. 当 $L \to \infty$ 时，$\frac{2k}{L} \to 0$，理论加速比收敛于渐近上限 $\frac{1}{\alpha} = \mathbf{32\times}$。原因在于 Lightning Indexer 仍需对全部 $L$ 个历史 token 执行两两打分（$O(L^2)$ 复杂度）；一旦 $L > \frac{2k}{\alpha} = 131{,}072$，索引器自身耗时就会反超主稀疏注意力成为新的主导项。因此面向百万级上下文，下一代 DSA 需将索引器进一步分层化（如粗粒度块索引初筛 + 细粒度 token 精排）以消除其 $O(L^2)$ 尾部。
{% enddetails %}
