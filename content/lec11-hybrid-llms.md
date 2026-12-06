在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的课程体系中，第 11 讲（Mon May 4：**Hybrid LLMs**，同期对应 [Milestone 2](../milestone2-paged-kv/) 提交截止节点）承接 [Lecture 10：高效注意力内核](../lec10-efficient-attention/) 中 FlashAttention 1–4 与 FlashInfer 将标准稠密注意力算子压榨至硬件极限的底层视角，正式将问题域跃迁至**序列建模状态表示重构与推理引擎缓存协同设计**。当在线服务上下文延伸至 $128\text{K}$–$1\text{M}$ tokens，且长思维链强化学习与多步 Agentic 工作流持续放大重复上下文开销时，纯稠密注意力的 $O(L^2)$ 计算复杂度与 $O(L)$ KV Cache 显存墙迫使基础设施走向两条正交演化路线。

本讲系统精解两篇必读核心论文——**Marconi**（MLSys 2025 Outstanding Paper Award Honorable Mention，[`mlsys.org/virtual/2025/poster/3260`](https://mlsys.org/virtual/2025/poster/3260)）与 **DeepSeek-V3.2**（[`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)），以及一篇选读奠基论文——**Mamba**（[`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)）；全文贯穿状态空间递推数学、SSM 不可切片性严格证明、Marconi 最优检查点与效用驱逐模型、DeepSeek MLA + DSA 细粒度 FP8 稀疏流水线、三大范式统一显存带宽账本，以及与 `CS349D-MiniEngine`（[Milestone 2](../milestone2-paged-kv/) 与 [Milestone 3](../milestone3-chunked-radix/)）源码级状态不变式的对照剖析。

---

## 1. 问题根源：长上下文推理的双重物理墙与架构分叉

在标准自回归 Transformer 架构下，即便通过 [Lecture 10](../lec10-efficient-attention/) 的 IO 感知分块与 Blackwell 异步 MMA 流水线将注意力内核利用率推至硬件峰值附近，推理系统在超长上下文面前仍受制于两堵由算法复杂度决定的硬物理墙。

### 1.1 二次算力墙与线性显存带宽墙的定量剖析

考虑一个层数为 $N_L$、模型隐藏维为 $d_{\text{model}}$、查询头数为 $H_q$、KV 头数为 $H_{kv}$（分组比 $G = H_q / H_{kv}$）、单头维度为 $d_h$、元素字节宽度为 $b$（BF16 时 $b = 2\text{ B}$，FP8 时 $b = 1\text{ B}$）的稠密 GQA Transformer，单条序列长度为 $L$：

1. **Prefill 二次算力墙**：单层前向中，全部线性投影与 FFN 的计算量随 $L$ 线性增长（约 $24 d_{\text{model}}^2 L\text{ FLOPs}$），而因果自注意力的 $QK^\top$ 与 $PV$ 矩阵乘计算量随 $L^2$ 二次增长（约 $2 d_{\text{model}} L^2\text{ FLOPs}$）。二者相等的交叉长度满足：

$$2 d_{\text{model}} L_{\text{attn\_dom}}^2 = 24 d_{\text{model}}^2 L_{\text{attn\_dom}} \implies L_{\text{attn\_dom}} = 12\, d_{\text{model}}$$

   对于 $d_{\text{model}} = 8192$ 的主流大型模型，一旦序列超过约 $98\text{K}$ tokens，注意力矩阵乘便正式反超 FFN 成为 Prefill 延迟的绝对主导项；序列长度每翻一倍，注意力算力开销暴涨 $4\times$。

2. **Decode 线性显存容量与带宽墙**：每条请求必须为全部 $N_L$ 层缓存全部历史 Key 与 Value，全模型每 token 显存足迹与总容量为：

$$m_{\text{tok}}^{\text{GQA}} = N_L \cdot \big(2 H_{kv} d_h b\big), \qquad M_{\text{GQA}}(L) = L \cdot m_{\text{tok}}^{\text{GQA}}$$

   以典型 $64$ 层大模型（$N_L = 64,\; H_q = 64,\; H_{kv} = 8,\; d_h = 128,\; b = 2\text{ B}$）为例，单层单 token 占 $4\text{ KB}$，全模型单 token 占 $256\text{ KB}$；当 $L = 128\text{K}$（$131{,}072$）时，仅单条请求的 KV Cache 就高达 **$32.00\text{ GB}$**。更致命的是，自回归 Decode 每生成一个新 token 都要从 HBM 完整扫读全部历史 KV，注意力阶段的算术强度（Arithmetic Intensity）被锁死在极低常数：

$$\text{AI}_{\text{GQA}}^{\text{decode}} = \frac{4 H_q d_h L}{2 H_{kv} d_h L b} = \frac{2G}{b}$$

   当 $G = 8,\; b = 2\text{ B}$ 时，$\text{AI}_{\text{GQA}}^{\text{decode}} = \mathbf{8\text{ FLOPs/Byte}}$，距离 NVIDIA H100 SXM 的计算拐点（约 $295\text{ FLOPs/Byte}$）相差超过 $36$ 倍，单步 Decode 完全陷入 HBM 带宽泥潭。

### 1.2 两条正交技术路线的系统权衡

为同时击穿 $O(L^2)$ 算力墙与 $O(L)$ KV 显存墙，2024–2026 年的学术界与工业界分化出两条截然不同的系统演化路线：

- **路线 A · 状态压缩混合化（Mamba + Hybrid Attention/SSM + Marconi）**：在大部分层中以线性时间选择性状态空间模型（Selective State Space Models, SSMs，如 Mamba）或线性注意力（如 Gated DeltaNet）替代全局自注意力，将对应层的解码状态压缩为与 $L$ 无关的常数级固定矩阵 $O(1)$，仅保留少量全注意力层（典型比例 `1:7` 或 `1:3`）兜底长程精确检索。然而，循环状态的**原地覆写**（In-Place Mutation）破坏了纯 Transformer 引擎赖以运转的“逐 Token 可切片”不变式，必须引入 **Marconi** 这类混合前缀缓存引擎，以检查点物化与 `FLOPs saved per byte` 效用调度挽救前缀复用。
- **路线 B · 低秩潜向量 + 原生细粒度稀疏化（DeepSeek MLA + DSA）**：坚守全层注意力结构以保住无损历史记忆与 100% 逐 Token 可切片前缀缓存兼容性；先通过 **多头潜在注意力**（Multi-head Latent Attention, MLA）将每层每 token 显存压缩为所有查询头共享的 $576$ 维潜向量，再叠加 FP8 **Lightning Indexer** 与细粒度 **Top-$k$** 选择器（DeepSeek Sparse Attention, DSA），将主注意力计算降至 $O(L \cdot k)$、Decode 主 KV 访存封顶于 $O(k)$，同时依托吸收态 MQA 的高头复用率保住稀疏 Gather 的 Tensor Core 算术强度。

---

## 2. 选读基石：Mamba —— 选择性状态空间模型与硬件感知扫描（`arXiv:2312.00752`）

**核心文献**：Albert Gu（CMU）、Tri Dao（Princeton），*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*，December 2023，[`arXiv:2312.00752`](https://arxiv.org/abs/2312.00752)。

### 2.1 研究动机：传统亚二次模型的“内容失明”瓶颈

在 Mamba 之前，研究者已提出多种亚二次时间复杂度（Subquadratic-Time）序列架构，包括线性注意力（Linear Attention）、门控卷积（Gated Convolution）以及结构化状态空间模型（Structured SSMs，如 S4）。尽管这类模型具备线性预填充时间与常数解码显存，但在自然语言建模、程序合成与复杂推理等离散信息密集模态上长期大幅落后于 Transformer。

Gu 与 Dao 精确定位了这一表达能力鸿沟的数学根源——**线性时不变约束**（Linear Time-Invariant, LTI）导致的**内容推理失明**（Inability to Perform Content-Based Reasoning）。在经典 S4 中，状态转移矩阵 $A$、输入投影矩阵 $B$、输出投影矩阵 $C$ 以及离散化步长 $\Delta$ 在整个序列维度上均为静态常数，与当前输入 token $x_t$ 无关。LTI 特性虽然允许训练阶段利用快速傅里叶变换（FFT）等价为全局长卷积并行计算，却导致两类基础离散任务彻底失效：

1. **选择性复制失效**（Selective Copying）：当有效语义 token 以随机可变间隔穿插于大量无关填充噪声中时，LTI 卷积核只能依据固定相对位置施加静态权重，无法识别当前输入属于“必须长期保持的信号”还是“应当立即忽略的噪声”。
2. **归纳头与上下文条件召回受限**（Induction Heads）：Transformer 的注意力机制能够依据当前查询动态检索历史中出现过的关联二元组（例如根据 `[A][B] ... [A]` 精准回忆出 `[B]`），而缺乏输入依赖门控的 LTI 动力学无法在有限维隐状态中动态执行边界重置与条件提取。

### 2.2 连续状态空间、零阶保持离散化与 S6 选择性机制

连续时间状态空间模型通过隐状态 $h(t) \in \mathbb{R}^N$ 将一维输入信号 $x(t) \in \mathbb{R}$ 映射为输出 $y(t) \in \mathbb{R}$：

$$h'(t) = A h(t) + B x(t), \qquad y(t) = C h(t)$$

其中 $A \in \mathbb{R}^{N \times N}$ 在 Mamba 采用的实数对角参数化（S4D）中取负实数对角矩阵（确保连续动力学满足 Hurwitz 渐近稳定性），$B \in \mathbb{R}^{N \times 1}$，$C \in \mathbb{R}^{1 \times N}$。应用到具有 $D$ 个独立通道的离散 token 序列时，需借助步长参数 $\Delta \in \mathbb{R}_{>0}$ 通过**零阶保持**（Zero-Order Hold, ZOH）将连续参数 $(A, B)$ 转化为离散参数 $(\bar{A}, \bar{B})$：

$$\bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}\big(\exp(\Delta A) - I\big) \cdot \Delta B \approx \Delta B$$

为了赋予状态空间模型基于输入内容动态决定“写入、保持或遗忘”的能力，Mamba 打破 LTI 约束，提出**选择性状态空间机制**（Selective Scan / **S6**）——令离散步长 $\Delta_t$、输入矩阵 $B_t$ 与输出矩阵 $C_t$ 全部成为当前输入 $x_t \in \mathbb{R}^{B \times L \times D}$ 的函数：

$$s_B(x_t) = \text{Linear}_N(x_t), \qquad s_C(x_t) = \text{Linear}_N(x_t)$$

$$s_\Delta(x_t) = \text{Broadcast}_D\big(\text{Linear}_1(x_t)\big), \qquad \Delta_t = \tau_\Delta\big(\text{Parameter} + s_\Delta(x_t)\big), \quad \tau_\Delta = \text{softplus}$$

在每个离散时间步 $t = 1, \dots, L$，S6 按照时变（Time-Varying）递推方程原地更新固定形状的隐状态 $h_t \in \mathbb{R}^{D \times N}$：

$$\bar{A}_t = \exp(\Delta_t A), \qquad \bar{B}_t = \Delta_t B_t, \qquad h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

**输入选择性步长 $\Delta_t$ 的门控物理语义**（定理 1：当 $N=1,\; A=-1,\; B=1$ 时精确退化为经典门控 RNN）：
- **重置与强写入**（$\Delta_t \to \infty$）：由于 $A$ 的对角元严格为负，遗忘因子 $\bar{A}_t = \exp(\Delta_t A) \to 0$，历史状态被快速清空衰减，同时当前输入通过 $\bar{B}_t x_t$ 强力覆盖写入隐状态——对应上下文主题切换或关键信息出现；
- **忽略与记忆保持**（$\Delta_t \to 0$）：此时 $\bar{A}_t \to I$ 且 $\bar{B}_t \to 0$，历史状态 $h_{t-1}$ 几乎无损透传至 $h_t$，当前输入被完全过滤——对应填充噪声或无关过渡词元。
- 同时，$B_t$ 与 $C_t$ 的输入依赖性分别控制“当前输入哪些特征维度进入隐状态”以及“隐状态哪些维度投影到当前输出”，使模型具备与注意力相似的细粒度内容路由能力。

### 2.3 硬件感知并行扫描与 GPU 存储层级协同设计

打破 LTI 约束带来了严峻的系统工程代价：由于 $(\bar{A}_t, \bar{B}_t, C_t)$ 随时间步 $t$ 变化，系统不再满足平移不变性，**无法再等价为 FFT 全局卷积**。如果直接在 PyTorch 中按 $t$ 串行展开循环，或在 GPU HBM 中显式物化离散化后的扩展状态张量 $(\bar{A}, \bar{B}, h) \in \mathbb{R}^{B \times L \times D \times N}$，全局显存读写量将被状态维度 $N$ 放大 $N$ 倍（典型 $N = 16$ 时 HBM 流量暴涨 $16\times$），性能彻底崩溃于显存带宽瓶颈。

借鉴 [Lecture 10](../lec10-efficient-attention/) FlashAttention 的 IO 感知设计范式，Mamba 设计了**硬件感知并行扫描算法**（Hardware-Aware Selective Scan），将算法与 GPU 的 HBM–SRAM 存储层级深度协同：

1. **片上 SRAM 融合离散化与状态展开**：内核仅从 HBM 加载紧凑的原始参数 $(\Delta, A, B, C, x)$（数据规模 $O(BLD + BLDN_{\text{proj}})$），在速度比 HBM 高出一个数量级的 GPU 片上 SRAM / 寄存器中即时计算 $\bar{A}_t = \exp(\Delta_t A)$ 与 $b_t = \bar{B}_t x_t$，**严禁将体积庞大的 $(B, L, D, N)$ 中间隐状态写回 HBM**。
2. **工作高效结合律并行前缀扫描**（Work-Efficient Associative Parallel Scan）：尽管时变递推无法用 FFT，但一阶线性仿射递推 $h_t = \bar{A}_t h_{t-1} + b_t$ 定义了一个满足**结合律**（Associativity）的二元复合算子 $\circ$：

$$(a_2,\; b_2) \circ (a_1,\; b_1) = \big(a_2 a_1,\; a_2 b_1 + b_2\big)$$

   验证结合律：对任意三个相邻步 $(a_3, b_3), (a_2, b_2), (a_1, b_1)$，均有 $\big((a_3, b_3) \circ (a_2, b_2)\big) \circ (a_1, b_1) = (a_3 a_2 a_1,\; a_3 a_2 b_1 + a_3 b_2 + b_3) = (a_3, b_3) \circ \big((a_2, b_2) \circ (a_1, b_1)\big)$。借助 Blelloch 并行前缀扫描算法，GPU 线程块在片上 SRAM 中以 **$O(\log L)$ 并行深度** 与 **$O(L)$ 总工作量** 完成整段序列的状态归约（超长序列则按分块流式传递块末尾状态），并在同一融合内核内即时完成 $y_t = C_t h_t$ 的收缩输出后才将 $y \in \mathbb{R}^{B \times L \times D}$ 写回 HBM，实测相比标准 PyTorch 实现最高加速达 $40\times$。
3. **反向传播重算**（Recomputation）：前向传播不持久化 $(B, L, D, N)$ 隐状态，反向传播时直接从 HBM 重载紧凑输入并在片上 SRAM 内重新展开前向扫描与梯度计算，将训练激活显存压低至与 FlashAttention 相当的量级。

在宏观网络拓扑上，Mamba 将早期状态空间块（H3）与门控 MLP（SwiGLU）统一融合为同构的 **Mamba Block**（线性扩展投影 $\to$ 短一维因果卷积 `Conv1D` $\to$ SiLU $\to$ S6 选择性扫描 $\to$ 与旁路 SiLU 门控逐元素相乘 $\to$ 输出线性投影），彻底取消了独立的 Attention 层与独立 MLP 层。在后续演进的 **Mamba-2** 中，Gu 与 Dao 进一步提出**结构化状态空间对偶性**（Structured State Space Duality, SSD），证明特定块对角结构的 SSM 与半可分矩阵（Semiseparable Matrix）注意力数学等价，从而将核心计算转化为可直接调度 GPU Tensor Core 的分块矩阵乘法，进一步推高了训练与 Prefill 的硬件算力利用率。

### 2.4 推理复杂度特征、实证表现与 Hybrid LLM 的诞生

在推理服务维度，Mamba 展现出与标准 Transformer 截然不同的扩展规律：

- **Prefill 阶段**：总计算复杂度严格随序列长度 $L$ 呈**线性增长** $O(L \cdot D N)$，彻底消除了 $O(L^2)$ 二次项；
- **Decode 阶段**：每生成一个新 token，仅需原地更新固定尺寸的短卷积滑窗缓冲与状态矩阵 $h_t \in \mathbb{R}^{D \times N}$。状态显存占用与单步访存带宽完全不随历史上下文长度 $L$ 增长，锁定为**常数 $O(1)$**。

原论文实证表明：Mamba 在自回归解码上实现了相比同等规模 Transformer 高达 **$5\times$ 的推理吞吐提升**；在真实语言建模任务上可扩展至百万 token 序列；**Mamba-3B** 在预训练困惑度与下游零样本评测中全面超越同规模 Transformer，并追平参数量两倍于自身的 Transformer（6B 级）。

然而，随着社区在长上下文精确检索基准（Needle-in-a-Haystack、Passkey Retrieval、Phonebook 精确键值查找与长文档逐字复制）上的深入压力测试，纯 SSM 架构的**本质理论边界**迅速暴露：

> 纯 SSM 必须把任意长度 $L$ 的历史信息压缩进固定容量的有限维状态矩阵 $h_t \in \mathbb{R}^{D \times N}$ 中，本质上属于**有损固定容量压缩器**。一旦需要从十万 token 历史中一字不差地随机召回某个低频细节，纯 Mamba 会因状态容量饱和而出现显著精度退化；而 Transformer 的 KV Cache 以 $O(L)$ 显存换取了**无损、可任意随机寻址的外部记忆**。

这一互补物理规律直接催生了 2024–2026 年工业界广泛落地的 **Hybrid LLMs**（混合架构大模型）：在网络层间交替堆叠高比例的循环 / SSM / 线性注意力层与低比例的全局自注意力层——代表性架构包括 **Jamba**（`1:7` 的 Attention 与 Mamba 层配比）、**Zamba / Zamba2**（共享全局注意力骨干搭配 Mamba 块）、**Samba**（Mamba + 滑动窗口注意力）、**Bamba / Hymba**，以及 **Qwen3-Next**（`3:1` 的 Gated DeltaNet 线性注意力与全注意力混合结构）。Hybrid LLM 以几分之一的全注意力层保住了长程精确召回，同时将线性增长的 KV Cache 体积压缩 $4\times$–$8\times$；然而，正是这种混合状态结构，在生产推理引擎中引爆了 **Marconi** 所揭示的前缀缓存危机。

---

## 3. 必读论文一：Marconi —— 混合 LLM 时代的前缀缓存系统（MLSys 2025）

**核心文献**：Rui Pan、Zhuang Wang、Zhen Jia、Can Karakus、Luca Zancato、Tri Dao、Yida Wang、Ravi Netravali（Princeton / AWS / Together AI），*Marconi: Prefix Caching for the Era of Hybrid LLMs*，MLSys 2025（**Outstanding Paper Award Honorable Mention**），[`mlsys.org/virtual/2025/poster/3260`](https://mlsys.org/virtual/2025/poster/3260)（预印本 `arXiv:2411.19379`）。

### 3.1 核心系统困境：为什么前缀缓存不变式在混合模型中崩塌？

在多轮对话、共享系统提示词（System Prompt）、RAG 检索增强生成、Few-Shot 模板以及 Agentic 工具调用（参见 [Lecture 15](../lec15-agentic-workflows/)）中，大量在线推理请求共享长达数千至数万 token 的公共前缀。以 [Lecture 03](../lec03-serving-engines/) 中的 **SGLang RadixAttention** 与 **vLLM Automatic Prefix Caching（APC）** 为代表的现代推理引擎，通过在 HBM 中缓存公共前缀状态并由后续请求直接复用，大幅削减冗余 Prefill FLOPs 与首字延迟（TTFT）。

纯 Transformer 前缀缓存的高效运行建立在一个极少被显式陈述、却至关重要的架构不变式之上——**KV Cache 严格追加（Append-Only）且逐 Token 任意可切片（Token-Sliceable）**：

- 前向计算第 $t$ 个 token 时产生的 $(K_t, V_t)$ 只写入独立的第 $t$ 个物理槽位，绝不修改此前 $[1, t - 1]$ 位置的历史 KV 内容；
- 因此，只要引擎在 Radix 树中缓存了一条总长 $L_c$ 的前缀 KV，若新请求在任意中间位置 $p \le L_c$ 发生分叉，前缀截断算子 $\Pi_p$ 仅是一个**零算力开销的内存指针切片**：

$$K_{1:p} = K_{1:L_c}[1:p], \qquad V_{1:p} = V_{1:L_c}[1:p]$$

**Hybrid LLM 彻底粉碎了这一不变式。** 在 Hybrid LLM 的 SSM / Mamba 层（或 Gated DeltaNet 等递归线性注意力层）中，隐状态遵循**输入耦合、原地覆写**的递推更新。一旦前向推进至 $L_c$，旧的中间状态 $h_p$（$p < L_c$）已被原地覆盖而彻底消失。更根本的是，系统**不可能通过数学逆运算从末尾状态 $h_{L_c}$ 回滚（Roll Back）到任意前置位置 $h_p$**。

#### 严格证明：SSM 状态转移的不可逆奇异性与激活缺失壁垒

将选择性状态空间递推 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$ 从任意中间分叉点 $p$ 展开至缓存末尾 $L_c$：

$$h_{L_c} = \underbrace{\left(\prod_{j=p+1}^{L_c} \bar{A}_j\right)}_{\Phi(L_c,\, p)} h_p + \sum_{k=p+1}^{L_c} \left(\prod_{j=k+1}^{L_c} \bar{A}_j\right) \bar{B}_k x_k$$

若企图从 $h_{L_c}$ 反向求解 $h_p$，必须先减去后缀激励项再左乘累积状态转移矩阵的逆 $\Phi(L_c, p)^{-1}$：

$$h_p = \Phi(L_c, p)^{-1} \left[ h_{L_c} - \sum_{k=p+1}^{L_c} \Phi(L_c, k)\, \bar{B}_k x_k \right]$$

这一逆向求解在数值分析与系统物理上受到双重绝对封锁：

1. **Hurwitz 稳定性引发的指数病态奇异性**：为确保动力学能量有界，连续状态矩阵对角元满足 $A_{ii} = -\lambda_i < 0$，离散化后 $\bar{A}_{j,ii} = \exp(-\Delta_j \lambda_i) \in (0, 1)$。只要后缀区间 $[p + 1, L_c]$ 中出现哪怕少量触发遗忘门控的 token（较大步长 $\Delta_j$），累积衰减因子即呈指数塌缩：

$$\prod_{j=p+1}^{L_c} \bar{A}_{j,ii} = \exp\!\left(-\lambda_i \sum_{j=p+1}^{L_c} \Delta_j\right) \xrightarrow{\sum \Delta_j \gg 1/\lambda_i} 0$$

   矩阵条件数 $\kappa(\Phi)$ 呈指数级爆炸。在有限浮点精度（BF16 机器精度 $\epsilon_{\text{mach}} \approx 2^{-7}$，FP16 为 $2^{-10}$）下，来自 $h_p$ 的历史信息早已被不可逆地截断淹没于舍入噪声之下；强行求逆只会把微小浮点舍入误差指数放大为完全无意义的溢出噪声。
2. **中间层激活的不可得性**：重构区间 $[p + 1, L_c]$ 内的时变系数 $\bar{A}_j(x_j)$、$\bar{B}_j(x_j)$ 与 `Conv1D` 滑窗缓冲需要每一层全部历史隐状态 $x_j$，而出于显存约束，这些中间激活在原请求 Prefill 结束时早已释放。

因此，SSM 状态演化属于**数值有损的不可逆半群演化**（Lossy Irreversible Semigroup Evolution）。这导致朴素移植纯 Transformer 前缀缓存引擎至 Hybrid LLM 时陷入两难死局：

1. **单末尾状态模式（Exact-Match 命中率灾难）**：若每条缓存序列仅在末尾 $L_c$ 保存一份 SSM 状态，则后续请求必须与缓存序列**严格完整匹配**至 $L_c$ 才能命中。只要在任意 $p < L_c$ 处出现哪怕 $1$ 个 token 的分叉（例如同一 System Prompt 搭配不同用户问题，或时间戳差异），SSM 路径便完全无法复用，迫使整条请求从 Token 0 全量重算。
2. **密集逐页检查点模式（显存爆炸与缓存抖动）**：若企图效仿 PagedAttention 按页（如每 $16$ 或 $32$ tokens）物化一份 SSM 状态快照来强行恢复切片性，将会引发灾难性的**字节通胀**。以 $64$ 层 `7:1` 混合模型（$N_A = 8$ 层 GQA 每 token $4\text{ KB/层}$，$N_M = 56$ 层 Mamba 每层状态 $S_M = 512\text{ KB}$）为例：$16$ 个 tokens 的全部 Attention KV 仅占 $16 \times 32\text{ KB} = \mathbf{512\text{ KB}}$，而仅仅**一份**全模型 Mamba 检查点就要占 $56 \times 512\text{ KB} = \mathbf{28\text{ MB}}$——是 $16$ token KV 体积的 **$56$ 倍**！按 $16$ token 密度保存检查点会把等效每 token 显存从 $32\text{ KB}$ 推高至 $1.78\text{ MB/tok}$，瞬间摧毁 Hybrid LLM 的全部显存优势并诱发剧烈的**缓存抖动**（Cache Thrashing）。

### 3.2 Marconi 系统架构与三大核心机制

Marconi 是首个面向 Hybrid（Attention + SSM / Recurrent）LLM 的专用前缀缓存系统。其核心架构原则是：**放弃“所有前缀均等可切片、所有缓存条目等值”的纯 Transformer 假设，将“在哪里物化 SSM 检查点”与“优先准入及保留哪些混合缓存节点”统一建模为受 HBM 容量约束的算力节省最大化优化问题**。系统由以下三大机制协同驱动：

#### 1. 混合重叠与命中分类学（Hybrid Overlap & Hit Taxonomy）

假设混合 Radix 前缀树的某条边上存储了长度 $L_c$ 的连续 Attention KV 页，同时仅在若干离散前缀位置物化了 SSM 状态检查点集合 $\mathcal{C} = \{c_1, c_2, \dots, c_K\}$（其中 $0 < c_1 < c_2 < \dots < c_K \le L_c$）。当新请求抵达并与该分支共享长度为 $p$ 的最长公共前缀时，Marconi 严格区分三种命中情形：

| 命中类别 | 数学条件 | 引擎执行路径 | 重算开销 |
| :--- | :--- | :--- | :--- |
| **精确检查点命中**（Exact Checkpoint Hit） | $p \in \mathcal{C}$ | 直接复用 $[1, p]$ 的 Attention KV 页并加载 SSM 快照 $h_p$ | **$0$ FLOPs**（100% 零重算复用） |
| **次优回退命中**（Suboptimal / Rollback Hit） | $\exists\, k:\; c_k < p < c_{k+1}$ | 无法从 $h_{c_{k+1}}$ 逆推；**回退至最近前置检查点 $c_k$** 加载 $h_{c_k}$，对区间 $[c_k + 1, p]$ 执行局部前向递推重构 $h_p$ | 正比于 **$(p - c_k)$ tokens**（即使该区间的 Attention KV 仍在显存中，仍须逐层前向以推进 SSM 隐状态） |
| **前置检查点缺失未命中**（Pre-Checkpoint Miss） | $p < c_1$ | 树中不存在早于 $p$ 的合法 SSM 检查点快照 | 整段 **$p$ tokens 全量重算**（退化为无缓存） |

#### 2. 复用可能性预测与自适应检查点放置（Reuse-Likelihood Forecasting & Adaptive Checkpointing）

检查点集合 $\mathcal{C}$ 的稀疏度直接支配“HBM 检查点体积”与“回退重算惩罚”之间的帕累托前沿。我们首先在理想均匀分叉模型下导出理论最优检查点间距，再推广至真实生产工作负载的非均匀预测放置。

**推导 1 · 均匀分叉下的最优检查点密度**：设一段长为 $L$ 的共享前缀，单 token 全模型 Prefill 算力代价为 $c_{\text{tok}}$，单层 Attention 每 token KV 占 $s_A$，单层 SSM 状态快照占 $S_M$。若沿长度 $L$ 等距放置 $K$ 个检查点（间距 $\Delta = L / K$），总混合显存足迹为：

$$M(L, K) = N_A s_A L + K \cdot N_M S_M$$

假设新请求以均匀分布于 $[0, L]$ 的位置 $p$ 发生分叉。按照次优回退命中语义，系统必须回退至 $\lfloor p / \Delta \rfloor \Delta$，期望被迫重算的 token 数为 $\mathbb{E}[p \bmod \Delta] \approx \frac{\Delta}{2} = \frac{L}{2K}$。引入 HBM 显存容量的拉格朗日乘子 $\lambda > 0$（代表每字节 HBM 的算力等价影子价格），构造总代价泛函 $J(K)$：

$$J(K) = c_{\text{tok}} \cdot \frac{L}{2K} + \lambda \cdot \big(N_A s_A L + K N_M S_M\big)$$

对 $K$ 求一阶导数并令其为零（二阶导 $\frac{d^2 J}{dK^2} = \frac{c_{\text{tok}} L}{K^3} > 0$，目标函数严格凸）：

$$\frac{dJ}{dK} = -\frac{c_{\text{tok}} L}{2K^2} + \lambda N_M S_M = 0 \implies K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}}, \qquad \Delta^* = \frac{L}{K^*} = \sqrt{\frac{2 \lambda L N_M S_M}{c_{\text{tok}}}}$$

该闭式解揭示了两条核心系统规律：（1）最优检查点数 $K^*$ 仅随前缀长度的**平方根 $\sqrt{L}$** 增长，而非线性 $O(L)$；（2）SSM 状态快照体积 $N_M S_M$ 越大或集群 HBM 越紧张（$\lambda$ 越高），理论最优间距 $\Delta^*$ 应同步拉宽。

**真实流量的在线复用预测**：生产环境的分叉并非均匀随机，而是高度聚集于语义结构边界（System Prompt 结尾、RAG 文档分块边界、多轮对话每轮的 User/Assistant 结束符）。Marconi 维护在线**复用可能性预测器**（Reuse-Likelihood Forecaster），结合前缀树的实时分支拓扑统计与历史命中分类记录，估算候选前缀位置 $L$ 在未来窗口内被复用的概率 $P_{\text{reuse}}(L)$。仅当候选位置兼具较高 $P_{\text{reuse}}(L)$ 与足够大的前向算力覆盖跨度 $\delta L = L - L_{\text{parent}}$ 时，引擎才物化对应的 SSM 检查点；对于距父检查点过近的微小片段或高度个性化的长尾后缀，则主动跳过检查点落盘。

#### 3. 计算/显存比准入与 FLOP 感知混合 Radix 驱逐（Compute-to-Footprint Admission & FLOP-Aware Eviction）

在纯 Transformer 引擎（SGLang / vLLM / MiniEngine Milestone 3）中，**LRU**（最近最少使用）作为唯一驱逐策略效果良好，因为任意位置 $1$ 个 KV 页的“每字节显存成本”与“每字节所节省的 Prefill 算力”几乎均匀一致。

但在 Hybrid LLM 中，**不同检查点节点的单位显存算力回报（FLOPs Saved per Byte）相差几个数量级**：
- 一个覆盖 $\delta L = 4096$ tokens 的主干检查点，虽然消耗固定体积 $N_M S_M$，却能在命中时免除整整 $4096$ 个 token 的全模型前向计算；
- 一个距父检查点仅有 $\delta L = 32$ tokens 的浅层检查点，消耗**完全相同**的昂贵 $N_M S_M$ 字节，命中时却只能省下区区 $32$ 个 token 的局部递推。

为此，Marconi 将**计算/显存比效用函数**（Compute-to-Footprint Utility）嵌入 Radix 树的准入控制与驱逐器：

$$U(L) = \frac{P_{\text{reuse}}(L) \cdot c_{\text{tok}}\, \delta L}{N_A s_A\, \delta L + N_M S_M}$$

1. **效用引导的选择性准入**（Utility-Guided Admission）：当新请求结束 Prefill 申请写入缓存池时，若某个候选检查点的边际跨度 $\delta L$ 过小（导致固定分母 $N_M S_M$ 稀释了单位字节收益）或预测复用率过低，使 $U(L)$ 低于动态准入门槛，准入控制器直接拦截该检查点写入，从源头杜绝低价值状态挤占 HBM。
2. **FLOP 感知解耦驱逐**（FLOP-Aware Hybrid Radix Eviction）：当显存水位告急时，Marconi 结合访问新近度（Recency）与计算效率对节点打分排序：

$$\text{Priority}(n) = \text{Recency}(n) + \gamma \cdot \frac{P_{\text{reuse}}(n) \cdot \text{FLOPs\_Saved}(n)}{\text{Footprint}(n)}$$

   更精妙的是，Marconi 支持**检查点与 KV 页的解耦淘汰**：驱逐器可以单独释放某个低性价比中间节点上沉重的 SSM 状态快照（将其降级为非检查点普通边，令后续请求安全回退至仍驻留在树中的祖先检查点，仅付出极少量可接受的局部重算），而无需粗暴销毁整条高价值前缀分支。

### 3.3 Marconi 混合 Radix 缓存数据流拓扑与 MLSys '25 实证评估

下图展示了 Marconi 混合 Radix 检查点缓存的三级命中回退路径与效用准入/驱逐门控：

```text
================================================================================
              Marconi Hybrid Radix Checkpoint Cache (Attention + SSM)
================================================================================

  [Root] ──(Tokens 1..2048: System Prompt)──▶ [Node A]  KV Pages: [P1..P128]
                                               │        SSM Ckpt:  ★ h_2048 (Pinned)
                                               │
            ┌──────────────────────────────────┴────────────────────────────────┐
            ▼ (Tokens 2049..4096: RAG Doc #1)                                   ▼ (New Request 分叉)
        [Node B]  KV Pages: [P129..P256]                                  Query Prefix = 2600 tokens
         │        SSM Ckpt:  ★ h_4096 (Saved)                             (共享 1..2048 + RAG 前 552 词)
         │
         ├──▶ 情况 1 · Exact Checkpoint Hit (p = 2048 ∈ C)
         │      └─▶ 直接复用 KV[1..2048] + 加载 ★ h_2048 ──▶ 重算量 = 0 FLOPs
         │
         ├──▶ 情况 2 · Suboptimal Rollback Hit (2048 < p = 2600 < 4096)
         │      ├─▶ 禁止从 Node B 的 h_4096 逆推 (矩阵病态奇异 + 激活已释放)
         │      └─▶ 回退至 Node A ★ h_2048 ──▶ 局部重算区间 [2049..2600] (552 tokens)
         │
         └──▶ 情况 3 · Pre-Checkpoint Miss (p = 300 < c_1 = 2048)
                └─▶ 无前置 SSM 检查点可用 ──▶ 从 Token 0 全量 Prefill

  [Admission & FLOP-Aware Eviction Gate]:
    候选检查点 δL=64   (P=0.80) ──▶ 固定 28MB 状态严重拉低 FLOPs/Byte ──▶ [REJECT / 优先剥离]
    主干检查点 δL=2048 (P=0.45) ──▶ FLOPs/Byte 极高 ──────────────────▶ [ADMIT & PIN in HBM]
================================================================================
```

**MLSys 2025 实证收益与适用边界**：在覆盖多轮对话、共享系统模板、长文档 QA 与 Agent 工具调用等真实工作负载，以及 **Jamba**、**Zamba / Zamba2** 等主流 Hybrid LLM 上的端到端评测表明：
- 相比沿用纯 Transformer 逻辑的朴素前缀缓存方案，Marconi 实现了最高 **$34.4\times$ 的 Token 命中率提升**；
- 通过消除因不可切片引发的大规模全量重算，端到端 **TTFT 最高降低 $71.1\%$（最多缩短 $617\text{ ms}$）**；
- **系统局限与权衡**：预测器与准入控制器的增益取决于业务前缀分布的时间局部性与结构规律；当面对完全独立、零复用意图的随机长请求时，Marconi 会依据低 $P_{\text{reuse}}$ 自动退化为保守缓存以避免无谓的 HBM 浪费，但同样无法凭空创造复用收益。

---

## 4. 必读论文二：DeepSeek-V3.2 —— MLA 压缩之上的细粒度稀疏注意力 DSA（`arXiv:2512.02556`）

**核心文献**：DeepSeek-AI（Aixin Liu、Aoxue Mei、Bangcai Lin、Bing Xue 等），*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*，December 2025，[`arXiv:2512.02556`](https://arxiv.org/abs/2512.02556)。

### 4.1 设计哲学与核心瓶颈：MLA 攻克了显存墙，却未消除 $O(L^2)$ 计算壁垒

与引入 SSM 循环状态改变记忆结构的 Hybrid 路线截然不同，DeepSeek-V3.2 选择了一条坚持纯注意力范式的正交路线：**保留全层注意力的无损长程随机召回与 100% 逐 Token 可切片特性，在低秩 KV 潜向量压缩之上引入原生、硬件友好的细粒度稀疏注意力**。

在前代 DeepSeek-V2 与 DeepSeek-V3 中，**多头潜在注意力**（Multi-head Latent Attention, MLA）已大幅缓解了 KV Cache 显存墙。MLA 不再为各注意力头独立缓存完整的 Key 和 Value，而是通过联合下投影矩阵 $W^{DKV}$ 将每个 token 的隐状态 $h_t$ 压缩为单一低维共享潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（典型 $d_c = 512$），并辅以一段极短的解耦旋转位置编码共享键向量 $k_t^R \in \mathbb{R}^{d_h^R}$（典型 $d_h^R = 64$）：

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{512}, \qquad k_t^R = \text{RoPE}\!\left(W^{KR} h_t\right) \in \mathbb{R}^{64}$$

由此，每层每个 token 仅需在 KV Cache 中追加存储 **$512 + 64 = 576$ 维**向量（BF16 下仅占 **$1{,}152\text{ B/tok/层}$**；FP8 量化存储下仅 **$576\text{ B/tok/层}$**）。在自回归解码阶段，借助**矩阵吸收**（Matrix Absorption）——将键上投影矩阵 $W^{UK}$ 吸收进查询投影矩阵 $W^{UQ}$，将值上投影矩阵 $W^{UV}$ 吸收进输出投影矩阵 $W^O$——MLA 在数学上严格等价于一个**全部 $H_q = 128$ 个查询头共同检索同一份 $576$ 维压缩潜向量的 MQA（Multi-Query Attention）模式**（训练与常规 Prefill 则可灵活运行在 MHA 展开模式）。

然而，MLA 本质上依然是**全稠密注意力**：每个 Query token 仍须与此前全部 $1 \dots t$ 个历史压缩潜向量逐一计算注意力权重。当上下文窗口扩展至 $128\text{K}$ 以上，叠加超长思维链（Long CoT）强化学习 Rollout 与多轮 Agentic 轨迹交互时，$O(L^2)$ 的 Prefill 主注意力算力消耗以及 Decode 每步全量扫描 $L$ 个潜向量的 HBM 流量，重新成为制约训练吞吐与线上服务成本的关键瓶颈。

### 4.2 DeepSeek Sparse Attention（DSA）系统架构与软硬件协同

为在不损伤长上下文精度的前提下打破 $O(L^2)$ 计算墙，DeepSeek-V3.2 在 MLA 之上构建了原生细粒度稀疏注意力机制——**DeepSeek Sparse Attention**（DSA），由轻量级 **Lightning Indexer**（闪电索引器）与 **Fine-Grained Token Selection**（细粒度 Top-$k$ 选择器）两大模块组成。

#### 1. 闪电索引器（Lightning Indexer）

对于当前查询位置 $t$ 与任意因果历史位置 $s \le t$，Lightning Indexer 通过一组规模极小的索引查询头与跨头共享索引键，高速计算标量相关性得分 $I_{t,s}$：

$$I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}^{I} \cdot \text{ReLU}\!\left(q_{t,j}^{I} \cdot k_s^{I}\right)$$

其中：
- 索引查询向量 $q_{t,j}^I \in \mathbb{R}^{d_I}$（$j = 1, \dots, H_I$）与各索引头标量加权门控 $w_{t,j}^I \in \mathbb{R}$ 由当前隐状态 $h_t$ 经轻量线性层映射生成；
- 索引键向量 $k_s^I \in \mathbb{R}^{d_I}$ 由历史隐状态 $h_s$ 线性映射得到，且**在全部 $H_I$ 个索引头之间共享**（MQA 结构，大幅压低索引键显存占用与访存带宽）；
- **两项极致的软硬件协同微架构优化**：
  1. **FP8 低精度 Tensor Core 执行**：索引器点积全部以 **FP8** 精度在 Tensor Core 上执行（配合 DeepGEMM / FlashMLA 定制内核），直接获取相对 BF16 翻倍的算力峰值吞吐与减半的访存带宽消耗；
  2. **ReLU 替代 Softmax（呼应 Lecture 10 Blackwell SFU 瓶颈）**：正如 [Lecture 10](../lec10-efficient-attention/) 中 FlashAttention-4 所揭示的硬件非对称演进规律，在 Hopper 与 Blackwell（B200）架构上，Tensor Core 算力倍增而负责计算 `exp2` 的特殊功能单元（SFU）吞吐停滞。索引器需要对全序列 $(t, s)$ 对打分，若采用 Softmax 将瞬间撞上全局归约与 SFU `exp2` 瓶颈；改用 **ReLU 激活**后，整个索引打分完全由 FP8 Tensor Core 与极轻量向量 ALU 吞吐，彻底绕开 SFU 竞争，同时借非负截断实现了稀疏门控语义。

#### 2. 细粒度 Top-$k$ Token 选择器与 MLA 的深度耦合

获得所有前置位置的相关性得分 $\{I_{t,s}\}_{s \le t}$ 后，**Fine-Grained Token Selection** 为当前 token $t$ 精确选取 Top-$k$ 个历史 token 索引集合（DeepSeek-V3.2 典型超参为 **`index_topk` $= 2048$**）：

$$\mathcal{S}_t = \left\{ s \;\middle|\; I_{t,s} \in \text{Top-}k\big(\{I_{t,1}, \dots, I_{t,t}\}\big) \right\}$$

随后，主 MLA 注意力**仅从 KV Cache 中稀疏提取集合 $\mathcal{S}_t$ 对应的 $k$ 个压缩潜向量**，执行高精度主注意力计算：

$$u_t = \text{Attn}\!\left(h_t,\; \big\{ c_s^{KV},\, k_s^R \;\big|\; s \in \mathcal{S}_t \big\}\right)$$

核心主注意力的 Prefill 计算复杂度由 $O(L^2)$ 锐减至 **$O(L \cdot k)$**；在 Decode 阶段，尽管索引器仍须扫读紧凑的 FP8 索引键 $k_s^I$，但主 MLA 阶段从 HBM 搬运高维潜向量的规模被严格封顶在常数 **$O(k)$**（最多读取 $2048$ 个 token）。

#### 3. 架构级洞见：为什么细粒度 Token 级稀疏必须在 MLA 中才能兑现硬件效率？

早期研究常被迫采用粗粒度**块级稀疏**（Block-Sparse，如每 $64$ 或 $128$ 个连续 token 作为选择单元），因为标准 MHA / GQA 在细粒度 Token 级稀疏下存在严重的硬件访存坍塌：
- 在标准 GQA 中，Key 与 Value 按 $H_{kv}$ 个头分组存储。若不同 KV 头选出互异的 Top-$k$ token 索引，HBM 的 Gather 访存会彻底退化为海量细碎随机读；即便强制同层所有头共享同一索引集，单个被搬运的 KV 槽位也仅服务于少量查询头（如 $G = 4$ 或 $8$），稀疏 Gather 后的算术强度依然远低于 Tensor Core 拐点。
- 而在 **DeepSeek-V3.2 的 MLA 吸收态（MQA）** 下，整层全部 **$H_q = 128$ 个查询头共享同一份 $576$ 维压缩潜向量**！系统只需按 Token 级索引集 $\mathcal{S}_t$ 从 HBM 将一个历史 token 的 $(c_s^{KV}, k_s^R)$ 加载进片上 SRAM / 寄存器，这份数据就能**一次性喂饱全部 $128$ 个查询头的矩阵乘运算**。这既规避了粗粒度块稀疏遗漏孤立关键 token 引发的精度损失（Needle Retrieval 掉点），又在 Token 级稀疏 Gather 下维持了极高的 Tensor Core 算术强度。

```text
================================================================================
          DeepSeek-V3.2 DSA (MLA 576-dim Latent + FP8 Lightning Indexer)
================================================================================

  HBM KV Pool (100% 逐 Token 追加且可任意切片! 无缝兼容 PagedAttention / RadixAttention)
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ Token s=1..L :  [ c_s^KV (512d) | k_s^R (64d) ] (576d Latent) + k_s^I (FP8)│
  └──────────────────────────┬──────────────────────────────┬─────────────────┘
                             │                              │
                             │ (2) 稀疏 Gather 仅 k=2048 个  │ (1) 全序列轻量扫描
                             │     高分历史 Token 潜向量     │     (FP8 共享索引键)
                             │                              ▼
  Current Token h_t ──▶ [Index Proj] ──▶ q_{t,j}^I, w_{t,j}^I (FP8 Tensor Core)
                             │                              │
                             │                              ▼
                             │              I_{t,s} = Σ_j w_{t,j}^I · ReLU(q_{t,j}^I · k_s^I)
                             │              (零 Softmax / 零 SFU exp2 竞争!)
                             │                              │
                             │                              ▼
                             │              [Top-k Selector] ──▶ 索引集 S_t (|S_t| = 2048)
                             │                              │
                             ▼                              ▼
                      [Sparse MLA Gather] ◀─────── 间址加载 {c_s^KV, k_s^R | s ∈ S_t}
                             │
                             ▼ (MQA 吸收态: 1 份 576d 潜向量一次性喂饱全部 H_q=128 查询头!)
                   [Absorbed BF16 Tensor Core MMA] ──▶ 精确输出 u_t (主复杂度 O(L·k))
================================================================================
```

### 4.3 两阶段继续训练范式：稠密热身蒸馏 $\to$ 稀疏联合演化

在千亿参数大模型上直接从随机初始化的索引器执行硬 Top-$k$ 稀疏训练，极易因早期路由失准引发梯度阻塞与长上下文能力退化。DeepSeek-V3.2 从已成熟的稠密 MLA 基座检查点 **DeepSeek-V3.1-Terminus** 出发，采用严格解耦的**两阶段继续训练协议**（Continued Training Protocol）：

1. **Stage 1 · 稠密热身阶段**（Dense Warm-up via KL Distillation）：
   - 保持主 MLA 注意力为完全稠密计算，**冻结主干模型全部参数**，仅解锁并训练新挂载的 Lightning Indexer；
   - 提取主稠密注意力在所有 $H_q$ 个查询头上沿头维聚合、再经 $L_1$ 归一化后的真实注意力分布，记为目标分布 $p_{t,:}$；通过 **KL 散度损失**监督索引器输出对齐该分布：

$$\mathcal{L}_I = \sum_t D_{\text{KL}}\!\left(p_{t,:} \;\middle\|\; \text{softmax}\!\left(I_{t,:}\right)\right)$$

   - 仅需极短热身（约 $1{,}000$ 步、$128\text{K}$ 序列长度、总计约 **$2.1\text{B}$ tokens**），Lightning Indexer 即可学会精准复现稠密注意力的全局关注排序。

2. **Stage 2 · 稀疏继续训练阶段**（Sparse Continued Training）：
   - 正式开启 Top-$k$（$k = 2048$）硬稀疏掩码，**解冻全部主干模型参数**，在长上下文语料上进行大规模继续训练（总计约 **$943.7\text{B}$ tokens**）；
   - **计算图梯度隔离**（Stop-Gradient）：将索引器的输入从主干计算图中分离（Detach）。主干网络仅依据标准语言建模交叉熵损失端到端适应稀疏上下文窗口；索引器则继续仅通过 KL 散度损失，在**被选中的稀疏集合 $\mathcal{S}_t$ 上**拟合主注意力真实权重分布：

$$\mathcal{L}_I^{\text{sparse}} = \sum_t D_{\text{KL}}\!\left(p_{t,\mathcal{S}_t} \;\middle\|\; \text{softmax}\!\left(I_{t,\mathcal{S}_t}\right)\right)$$

   这一解耦训练设计既避免了索引器路由受到语言建模梯度的不稳定扰动，又保证稀疏排序目标与主注意力分布同步演化，最终实现几乎无损的长上下文精度迁移。

### 4.4 可扩展强化学习、Agentic 合成流水线与系统渐近边界

在 DSA 高效长上下文底座之上，DeepSeek-V3.2 进一步结合了两项后训练系统突破：
- **可扩展强化学习框架**（Scalable RL via GRPO）：采用统一阶段的 **GRPO**（Group Relative Policy Optimization）将复杂推理、Agent 工具执行与人类偏好对齐融合训练，避免了多阶段微调的灾难性遗忘（大规模 RL 推理基础设施细节见 [Lecture 17](../lec17-rl-serving/)）；
- **大规模 Agentic 任务合成流水线**：系统化合成覆盖复杂多步交互与工具调用的真实验证环境与训练轨迹，显著提升了长程指令遵循与环境泛化鲁棒性。

**实证表现与生态兼容**：
- **DeepSeek-V3.2** 在大幅压缩长上下文推理与训练算力的同时，综合能力达到与 **GPT-5** 比肩的水平；其高算力推理变体 **DeepSeek-V3.2-Speciale** 超越 GPT-5、推理能力比肩 **Gemini-3.0-Pro**，并在 **2025 年国际数学奥林匹克（IMO）** 与 **2025 年国际信息学奥林匹克（IOI）** 上双双斩获**金牌**。
- **推理系统生态零摩擦**：由于每个 token 的历史记忆依然以严格追加的独立潜向量 $(c_s^{KV}, k_s^R)$ 与索引键 $k_s^I$ 存储，DeepSeek-V3.2 **100% 保留了逐 Token 可切片性与任意前缀复用性**，可直接接入 PagedAttention 与 SGLang RadixAttention，完全绕开了 Hybrid SSM 的 Marconi 不可回滚检查点难题。

**渐近理论边界**：尽管 Lightning Indexer 采用极小的头数、维度与 FP8 ReLU 执行，令其相对主稠密注意力的等效成本系数 $\alpha \ll 1$，但它在渐近意义上依然需要遍历全部 $(t, s)$ 对，复杂度仍为 $O(\alpha L^2)$。设主稀疏注意力 Prefill 耗时比例于 $L \cdot k$，索引器耗时比例于 $\frac{1}{2} \alpha L^2$，则二者总加速比与反超临界长度分别为：

$$\text{Speedup}_{\text{DSA}}(L) = \frac{1}{\alpha + \frac{2k}{L}}, \qquad L_{\text{cross}} = \frac{2k}{\alpha}$$

当上下文长度跨过 $L_{\text{cross}}$ 并继续迈向百万乃至千万 token 级时，索引器自身的 $O(\alpha L^2)$ 项将反超 $O(L \cdot k)$ 成为新的主导项，总加速比也将触及渐近天花板 $1 / \alpha$。彼时仍需向分层块初筛或近似树索引结构进一步演进。

---

## 5. 三大范式统一显存带宽账本与文献全景对照

为了在系统架构选型时建立严格量化的坐标系，下面将 **Standard GQA**、**DeepSeek MLA + DSA** 与 **Hybrid Attention + SSM / DeltaNet**（`3:1` 与 `7:1`）置于同一套 $64$ 层模型基线（$N_L = 64,\; L = 128\text{K} = 131{,}072$，主计算精度 BF16 $b = 2\text{ B}$）下进行全维度定标。

### 5.1 统一状态显存方程

1. **Standard GQA**（$H_q = 64,\; H_{kv} = 8,\; d_h = 128$）：

$$m_{\text{tok}}^{\text{GQA}} = N_L \cdot (2 H_{kv} d_h b) = 64 \times 4\text{ KB} = 256\text{ KB/tok} \implies M_{\text{GQA}}(128\text{K}) = \mathbf{32.00\text{ GB}}$$

2. **DeepSeek MLA + DSA**（每层每 token 存 $d_c + d_h^R = 576$ 维 BF16 潜向量 + $d_I = 128$ 维 FP8 索引键 $b_I = 1\text{ B}$，$k = 2048$）：

$$m_{\text{tok}}^{\text{MLA+DSA}} = N_L \cdot \big((d_c + d_h^R)b + d_I b_I\big) = 64 \times (1152 + 128)\text{ B} = 80\text{ KB/tok} \implies M_{\text{MLA+DSA}}(128\text{K}) = \mathbf{10.00\text{ GB}}$$

   在单步 Decode 中，仅全量扫读紧凑 FP8 索引键（$1.00\text{ GB}$）并稀疏 Gather $k = 2048$ 个潜向量（$2048 \times 64 \times 1152\text{ B} = 144\text{ MB} \approx 0.141\text{ GB}$），总历史 HBM 读取量仅 **$1.141\text{ GB/step}$**，相对 GQA 的 $32.00\text{ GB/step}$ 实现 **$28.0\times$ 读带宽缩减**。

3. **Hybrid Attention + Mamba / DeltaNet**（$N_L = N_A + N_M$，Attention 层 $s_A = 4\text{ KB/tok/层}$，SSM/DeltaNet 层状态快照 $S_M = 512\text{ KB/层}$，保留 $K$ 个检查点）：

$$M_{\text{Hybrid}}(L, K) = L \cdot N_A s_A + K \cdot N_M S_M$$

   - **Hybrid 3:1**（如 Qwen3-Next，$N_A = 16,\; N_M = 48$）：线性增长 $64\text{ KB/tok}$，单份检查点 $24\text{ MB}$；$K = 1$ 时 $128\text{K}$ 总显存 **$8.02\text{ GB}$**；
   - **Hybrid 7:1**（如 Jamba，$N_A = 8,\; N_M = 56$）：线性增长 $32\text{ KB/tok}$，单份检查点 $28\text{ MB}$；$K = 1$ 时 $128\text{K}$ 总显存 **$4.03\text{ GB}$**。

### 5.2 三大架构与 Lecture 11 核心文献全景对照表

| 对比维度 | Standard GQA（$H_{kv}=8$） | DeepSeek MLA + DSA（$k=2048$） | Hybrid 3:1（如 Qwen3-Next） | Hybrid 7:1（如 Jamba） |
| :--- | :--- | :--- | :--- | :--- |
| **每 Token 线性显存** | $256\text{ KB/tok}$ | $80\text{ KB/tok}$（BF16 KV + FP8 索引） | $64\text{ KB/tok}$ | $32\text{ KB/tok}$ |
| **单份循环检查点体积** | $0$ | $0$ | $\sim 24\text{ MB}$ | $\sim 28\text{ MB}$ |
| **$L=128\text{K}$ 单请求总显存（$K=1$）** | $32.00\text{ GB}$ | $10.00\text{ GB}$ | $8.02\text{ GB}$ | $4.03\text{ GB}$ |
| **Prefill 核心计算复杂度** | $O(L^2)$ | 主计算 $O(L \cdot k)$ + 小常数 $O(\alpha L^2)$ | $25\%\, O(L^2) + 75\%\, O(L)$ | $12.5\%\, O(L^2) + 87.5\%\, O(L)$ |
| **Decode 单步 HBM 读复杂度** | $O(L)$（$32.0\text{ GB}$） | 主 KV $O(k)$ + 索引 $O(L d_I)$（$1.14\text{ GB}$） | $25\%\, O(L) + 75\%\, O(1)$ | $12.5\%\, O(L) + 87.5\%\, O(1)$ |
| **前缀缓存可切片性** | 100% 逐 Token 可切片 | 100% 逐 Token 可切片 | **SSM 层不可切片**（需 Marconi） | **SSM 层不可切片**（需 Marconi） |
| **长程精确 Needle 召回** | 无损精确 | 近乎无损（依赖 Top-$k$ 索引召回） | 依靠 $16$ 层全注意力兜底 | 依靠 $8$ 层全注意力兜底 |

| 论文 / 系统 | 课程定位 | 核心创新与算法机制 | 状态表示形式 | 实测收益与核心系统权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **Mamba**（`arXiv:2312.00752`） | 选读基石 | S6 输入选择性状态空间 + SRAM 融合结合律并行扫描 + 反向重算 | 固定尺寸循环状态 $h_t \in \mathbb{R}^{D \times N}$ + 短卷积缓冲 | 吞吐较同规模 Transformer 提升 **$5\times$**，Mamba-3B 追平 $2\times$ 规模 Transformer；有损固定状态导致精确复制弱于注意力，催生 Hybrid LLM |
| **Marconi**（`MLSys 2025`） | 必读 1 | 混合重叠命中分类学 + 复用可能性预测 + `FLOPs/Byte` 效用准入与解耦驱逐 | 连续 Attention KV 页 + 稀疏离散 SSM 检查点集 $\{c_k\}$ | Token 命中率最高提升 **$34.4\times$**，TTFT 最高降低 **$71.1\%$（$617\text{ ms}$）**；依赖前缀复用局部性，需权衡检查点显存 |
| **DeepSeek-V3.2**（`arXiv:2512.02556`） | 必读 2 | MLA 吸收态上的 FP8 ReLU Lightning Indexer + Top-$k$ 细粒度选择 + 两阶段 KL 蒸馏 | 每 token $576$ 维潜向量 $(c_t^{KV}, k_t^R)$ + 紧凑 FP8 索引键 $k_t^I$ | 100% 兼容 Paged / Radix 前缀缓存，Speciale 获 **IMO/IOI 2025 金牌**；超长 $L \ge 1\text{M}$ 时索引器 $O(\alpha L^2)$ 尾部重现 |

---

## 6. 课程实战映射：Milestone 2 截止节点与 `CS349D-MiniEngine` 状态不变式剖析

在 Stanford CS349D 官方日程（`schedule.js`）中，第 11 讲（Mon May 4）同步对应 **`Milestone 2 due`**。结合 `CS349D-MiniEngine` 官方源码中的 [Milestone 2：预分配 Paged KV 池与 CUDA Graph](../milestone2-paged-kv/) 与 [Milestone 3：Chunked Prefill 与 Radix 前缀缓存](../milestone3-chunked-radix/)，可以极其直观地看到“状态表示形态”如何从代码行级别支配整个推理引擎的数据结构。

### 6.1 源码直击：MiniEngine 静态分页池与 Radix 树的纯注意力不变式

在 `miniengine/kv_memory_pool.py` 中，Milestone 2 要求用静态预分配的页主序（Page-Major / NHD）张量池取代 Milestone 1 的动态 `torch.cat`：

```python
class KVMemoryPool:
    SCRATCH_PAGE = 0  # never handed out — graph padding writes here

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self._free: list[int] = list(range(1, num_pages))
```

而在 `miniengine/radix_cache.py` 中，Milestone 3 的前缀缓存直接建立在该分页池之上：

```python
class RadixNode:
    __slots__ = ("parent", "children", "key", "pages", "ref_count", "last_access")

    def __init__(self) -> None:
        self.parent: RadixNode | None = None
        self.children: dict = {}
        self.key: list[int] = []
        self.pages: list[int] = []
        self.ref_count: int = 0
        self.last_access: float = time.monotonic()


class RadixCache:
    """Required behaviours:
      * page-aligned matching — never return a partial-page result
      * LRU eviction of unlocked subtrees
      * eviction-on-allocate: KVMemoryPool.allocate calls cache.evict(n)
      * inc_lock_ref / dec_lock_ref protect in-flight requests
    """
    def match_prefix(self, tokens: list[int]) -> MatchResult: ...
    def insert_and_return(
        self, tokens: list[int], pages: list[int]
    ) -> tuple[RadixNode, list[int]]: ...
    def evict(self, n_pages_needed: int) -> int: ...
```

这两段核心代码隐含了三条**纯注意力架构不变式**：
1. **等长等值页映射**（`len(pages) == len(key) // page_size`）：任意前缀边都可以沿 `page_size` 边界无损劈裂（Split），且每个物理页占用完全相同的字节数 `2 * num_layers * num_kv_heads * page_size * head_dim * elem`；
2. **纯 `last_access` 驱动的 LRU 驱逐**：因为所有叶子节点的单位字节算力价值近似相等，只需按 `last_access` 从最旧的无锁叶子（`ref_count == 0`）向上回收物理页即可；
3. **固定张量地址支撑 CUDA Graph**：`KVMemoryPool` 永不重新分配张量，且保留 `SCRATCH_PAGE = 0` 吸收分桶填充的丢弃写入。

### 6.2 架构对照：如果把 MiniEngine 升级为 DeepSeek DSA 或 Hybrid + Marconi，源码将如何演化？

| 引擎子模块 | 纯 GQA（当前 MiniEngine `Qwen3-8B`） | 迁移至 **DeepSeek MLA + DSA** | 迁移至 **Hybrid Attention + SSM（Marconi）** |
| :--- | :--- | :--- | :--- |
| **静态显存池**（`kv_memory_pool.py`） | 逐层 `K, V: (num_pages, page_size, H_kv, d_h)` | 单一潜向量页池 `C: (num_pages, page_size, 576)` + FP8 索引键页池 `K_idx: (num_pages, page_size, d_I)`，**保持完全页对齐追加** | **双池异构管理**：仅 $N_A$ 层用 `KVMemoryPool`；另建固定尺寸循环状态块池 `SSMStatePool: (num_slots, N_M, state_bytes)` |
| **树节点元数据**（`RadixNode`） | `key, pages, ref_count, last_access` | **零结构改动**（只需指向共享页索引，仍可按页任意 Split） | 新增可选 `ssm_slot_id: int \| None`、`parent_ckpt_dist: int`、`reuse_prob: float` 与 `flops_per_byte: float` |
| **前缀匹配**（`match_prefix`） | 沿树匹配最长页对齐前缀，直接返回 `matched_pages` | **完全兼容**；命中前缀直接跳过 Prefill，仅对后缀算潜向量与索引键 | 必须实现 **Rollback-Aware 匹配**：记录最长公共前缀 $p$ 及路径上**最后一个拥有有效 `ssm_slot_id` 的祖先节点 $c_k$**，通知引擎从 $c_k$ 局部重算 $(p - c_k)$ tokens |
| **准入与驱逐**（`insert` / `evict`） | 无条件插入 + 纯 `last_access` LRU 淘汰 | **完全兼容**（每页单位字节 FLOPs 价值均等） | 插入前必须通过 **Utility 准入门控** 拦截微小跨度检查点；驱逐时按 `Priority(n)` 支持**单独回收高开销 `ssm_slot_id` 而保留 KV 分支** |

### 6.3 Milestone 2 交付物与实测达标核对（Mon May 4 截止）

在完成本讲理论学习并提交 [Milestone 2](../milestone2-paged-kv/) 时，务必确保 NVIDIA L4 + `Qwen/Qwen3-8B` 上的以下工程门禁全部通过：
- **必选 CLI 标志**：`--mode paged`、`--mem-fraction-static 0.85`、`--page-size 32`、`--torch-compile`；可选加分项 `--cuda-graph` 与 `--cuda-graph-batch-sizes 1,2,4,8,16,32`；
- **必选性能达标线**：
  1. `paged`（含无填充打包批量 Prefill）相对 Milestone 1 `batched` 基线实现 **$\ge 2\times$ 吞吐提升**；
  2. 叠加 `torch.compile`（针对形状稳定的子模块如 MLP / LayerNorm / QK-Norm，而非整模型）相对纯 `paged` 在吞吐与延迟上均实现 **$\ge 10\%$ 提升**；
  3. （加分项）手动 `CudaGraphRunner`（采样留于图外，使用 `SCRATCH_PAGE = 0` 隔离填充槽）相对 `paged + torch.compile` 再实现 **$\ge 20\%$ 提升**；
  4. `bench_accuracy`（MMLU / GSM8K）与 Milestone 1 基线保持统计一致，并附两组 `--page-size`（如 `16` vs. `128`）对比分析。

---

## 7. CS349D 研讨班定量推演与批判性思考

### 思考题 1：GQA vs. DeepSeek MLA+DSA vs. Hybrid（7:1）全模型显存与单步 Decode 读带宽定量对比

**题目**：考察一个 $64$ 层（$N_L = 64$）大语言模型在上下文长度 $L = 131{,}072$（$128\text{K}$）下执行单请求自回归 Decode（Batch Size $= 1$，主计算精度 BF16 $b = 2\text{ B}$）：
- **配置 A（Standard GQA）**：$H_q = 64,\; H_{kv} = 8,\; d_h = 128$；
- **配置 B（DeepSeek MLA + DSA）**：每层每 token 存 $576$ 维 BF16 压缩潜向量与 $d_I = 128$ 维 FP8 索引键（$b_I = 1\text{ B}$），Top-$k$ 固定为 $k = 2048$；
- **配置 C（Hybrid 7:1 Attention + Mamba）**：$N_A = 8$ 层 GQA（同配置 A 参数），$N_M = 56$ 层 Mamba（每层循环状态快照 $S_M = 512\text{ KB}$），沿该前缀共保存 $K = 4$ 个离散 Marconi 检查点。

1. 计算三种配置在 $L = 128\text{K}$ 下的单请求总缓存显存占用（单位 GB，保留两位小数）；
2. 计算单步 Decode 中，配置 A 与配置 B 从 HBM 读取历史上下文状态的总字节量（忽略寄存器 Top-$k$ 排序开销），并求出配置 B 相对配置 A 的读带宽缩减倍率。

**解析与推导**：

1. **单请求总缓存显存占用**：
   - **配置 A（GQA）**：单层单 token 占 $2 \times 8 \times 128 \times 2 = 4{,}096\text{ B} = 4\text{ KB}$，全模型 $256\text{ KB/tok}$：

$$M_{\text{GQA}} = 131{,}072 \times 256\text{ KB} = 33{,}554{,}432\text{ KB} = \mathbf{32.00\text{ GB}}$$

   - **配置 B（MLA + DSA）**：单层单 token 占 $576 \times 2 + 128 \times 1 = 1{,}280\text{ B} = 1.25\text{ KB}$，全模型 $80\text{ KB/tok}$：

$$M_{\text{MLA+DSA}} = 131{,}072 \times 80\text{ KB} = 10{,}485{,}760\text{ KB} = \mathbf{10.00\text{ GB}}\quad(\text{潜向量 } 9.00\text{ GB} + \text{索引键 } 1.00\text{ GB})$$

   - **配置 C（Hybrid 7:1，$K = 4$）**：仅 $8$ 层存 KV，线性部分为 $8 \times 4\text{ KB} = 32\text{ KB/tok}$；每份 Mamba 检查点占 $56 \times 512\text{ KB} = 28\text{ MB}$：

$$M_{\text{Hybrid}} = 131{,}072 \times 32\text{ KB} + 4 \times 28\text{ MB} = 4.00\text{ GB} + 0.109\text{ GB} \approx \mathbf{4.11\text{ GB}}$$

2. **单步 Decode HBM 历史状态读带宽**：
   - **配置 A**：需全量扫读全部历史 KV，读流量 $= \mathbf{32.00\text{ GB/step}}$；
   - **配置 B**：分为两阶段——① 索引器扫读全部 $128\text{K}$ 个 FP8 索引键：$131{,}072 \times 64 \times 128\text{ B} = 1.00\text{ GB}$；② 主 MLA 稀疏 Gather $k = 2048$ 个 BF16 潜向量：$2048 \times 64 \times 1152\text{ B} = 144\text{ MB} \approx 0.141\text{ GB}$。单步总读取量 $= \mathbf{1.141\text{ GB/step}}$，相对配置 A 实现 **$32.00 / 1.141 \approx 28.0\times$ 读带宽缩减**。

---

### 思考题 2：Marconi 最优检查点间距 $K^*$ 与 `FLOPs saved per byte` 准入决策

**题目**：某 Hybrid 3:1 模型共 $32$ 层（$N_A = 8$ 层 Attention，$N_M = 24$ 层 DeltaNet/SSM）。单层 Attention 每 token KV 占 $s_A = 4\text{ KB}$，单层循环状态快照占 $S_M = 1\text{ MB}$。系统服务一条长 $L = 16{,}384$ tokens 的文档前缀，单 token 全模型 Prefill 算力代价归一化为 $c_{\text{tok}} = 1\text{ unit/tok}$，当前 HBM 显存影子价格为 $\lambda = 2^{-10}\text{ unit/KB}$。

1. 计算全模型单份循环状态检查点体积 $N_M S_M$（MB），并利用 Marconi 理论公式求解最优检查点数 $K^*$ 与最优间距 $\Delta^*$；
2. 现有两个候选可缓存节点竞争最后一块 HBM 配额：
   - 节点 X：距父检查点 $\delta L_X = 256$ tokens，预测复用概率 $P_{\text{reuse}}(X) = 0.90$；
   - 节点 Y：距父检查点 $\delta L_Y = 4096$ tokens，预测复用概率 $P_{\text{reuse}}(Y) = 0.45$。
   计算二者的 `FLOPs saved per byte` 效用值 $U(X)$ 与 $U(Y)$（单位 $\text{unit/MB}$），并指出 Marconi 应准入哪一个节点。

**解析与推导**：

1. 全模型单份循环检查点体积为：

$$N_M S_M = 24 \times 1\text{ MB} = \mathbf{24\text{ MB}} = 24{,}576\text{ KB}$$

   则 $\lambda N_M S_M = 2^{-10} \times 24{,}576 = 24\text{ units}$，代入最优检查点数公式：

$$K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}} = \sqrt{\frac{1 \times 16{,}384}{2 \times 24}} = \sqrt{341.33} \approx \mathbf{18.48}$$

   取整保存 **$18$ 个检查点**，对应最优间距 $\Delta^* = \frac{16{,}384}{18} \approx \mathbf{910\text{ tokens}}$。

2. Attention 线性增量 $N_A s_A = 8 \times 4\text{ KB} = 32\text{ KB/tok} = \frac{1}{32}\text{ MB/tok}$。代入效用公式 $U = \frac{P_{\text{reuse}} \cdot c_{\text{tok}} \delta L}{N_A s_A \delta L + N_M S_M}$：
   - **节点 X**（$\delta L_X = 256,\; P = 0.90$）：Attention 增量 $= 256 / 32 = 8\text{ MB}$，总边际显存 $= 8 + 24 = 32\text{ MB}$：

$$U(X) = \frac{0.90 \times 256}{32} = \mathbf{7.20\text{ unit/MB}}$$

   - **节点 Y**（$\delta L_Y = 4096,\; P = 0.45$）：Attention 增量 $= 4096 / 32 = 128\text{ MB}$，总边际显存 $= 128 + 24 = 152\text{ MB}$：

$$U(Y) = \frac{0.45 \times 4096}{152} \approx \mathbf{12.13\text{ unit/MB}}$$

   **系统决策**：尽管节点 X 的预测复用率高达 $90\%$（是节点 Y 的两倍），但因覆盖跨度过窄，沉重的 $24\text{ MB}$ 固定循环状态把单位字节算力收益严重拉低；节点 Y 的 `FLOPs saved per byte` 效用高出 **$68.5\%$**，因此 Marconi 优先准入并锁定主干节点 Y，拒绝或优先剥离碎片节点 X。

---

### 思考题 3：DeepSeek-V3.2 DSA 成本系数 $\alpha$、加速比与索引器 $O(L^2)$ 反超临界点

**题目**：在 DeepSeek-V3.2 DSA 模块中，主 MLA 注意力在吸收态下的等效查询头数 $H_q = 128$，等效每头 QK/PV 维度和 $D_{\text{main}} = 256$（BF16 执行）。FP8 Lightning Indexer 配置为 $H_I = 64$ 个索引头、维度 $d_I = 64$，FP8 相对 BF16 的 Tensor Core 吞吐倍率 $\eta_{\text{FP8}} = 2$，Top-$k$ 固定为 $k = 2048$。

1. 推导并计算该配置下 Lightning Indexer 相对稠密主注意力的等效计算成本系数 $\alpha$，并求上下文长度 $L = 32\text{K}$（$32{,}768$）与 $L = 128\text{K}$（$131{,}072$）时的核心注意力理论计算加速比；
2. 当上下文长度超过多少时，索引器自身的 $O(\alpha L^2)$ 计算耗时将反超 $O(L \cdot k)$ 的稀疏主注意力？该配置下的理论最大加速比天花板是多少？

**解析与推导**：

1. 依据因果注意力 Prefill 等效 BF16 FLOPs 模型，稠密主注意力为 $T_{\text{dense}}(L) \propto \frac{1}{2} L^2 H_q D_{\text{main}}$，DSA 总耗时为 $T_{\text{DSA}}(L) \propto \frac{1}{2} L^2 \frac{H_I d_I}{\eta_{\text{FP8}}} + L k H_q D_{\text{main}}$。等效成本系数 $\alpha$ 为：

$$\alpha = \frac{H_I d_I}{\eta_{\text{FP8}} \cdot H_q D_{\text{main}}} = \frac{64 \times 64}{2 \times 128 \times 256} = \frac{4096}{65{,}536} = \frac{1}{16} = \mathbf{0.0625}$$

   代入理论加速比公式 $\text{Speedup}(L) = \frac{1}{\alpha + 2k/L}$：
   - **$L = 32{,}768$（32K）**：$\frac{2k}{L} = \frac{4096}{32{,}768} = 0.125 \implies \text{Speedup}(32\text{K}) = \frac{1}{0.0625 + 0.125} \approx \mathbf{5.33\times}$；
   - **$L = 131{,}072$（128K）**：$\frac{2k}{L} = \frac{4096}{131{,}072} = 0.03125 \implies \text{Speedup}(128\text{K}) = \frac{1}{0.0625 + 0.03125} \approx \mathbf{10.67\times}$。

2. 索引器耗时反超稀疏主注意力的临界交叉长度 $L_{\text{cross}}$ 满足 $\alpha = \frac{2k}{L_{\text{cross}}}$：

$$L_{\text{cross}} = \frac{2k}{\alpha} = \frac{4096}{0.0625} = \mathbf{65{,}536\text{ tokens}\;(64\text{K})}$$

   当 $L \to \infty$ 时，$\frac{2k}{L} \to 0$，加速比收敛于渐近天花板 $\frac{1}{\alpha} = \mathbf{16\times}$。若进一步缩减索引头数/维度使 $\alpha = 1/32$，反超点推迟至 $128\text{K}$ 且天花板升至 $32\times$；但只要索引器仍做全对扫描，在 $L \ge 1\text{M}$ 的超长上下文中最终仍需引入分层块初筛或树索引消除 $O(L^2)$ 尾部。

---

### 思考题 4（跨讲综合）：当 Hybrid LLM 遇上 PD 分离（Lecture 06）与分层上下文缓存（Lecture 09）

**题目**：在 [Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/)（DistServe / NVIDIA Dynamo）与 [Lecture 09：长上下文缓存管理](../lec09-context-management/)（Mooncake / Strata）的多节点分布式架构中，若将后端模型从纯 GQA 替换为 **Hybrid 7:1（Jamba 类）** 或 **DeepSeek-V3.2（MLA + DSA）**，分析以下两项系统层连锁反应：
1. 在 P 节点向 D 节点执行 NIXL 异步状态迁移时，两类新架构分别如何改变单请求跨池传输体积与传输流水线设计？
2. 在集群级 KV-Aware Router（如 Dynamo Router 或 [Lecture 14：Preble](../lec14-routing-balancing/)）中，Hybrid LLM 路由评分函数必须做何种本质修正？

**分析要点**：

1. **P $\to$ D 跨池迁移体积与流水线差异**：
   - **DeepSeek-V3.2（MLA + DSA）**：单请求跨池迁移数据由完整 GQA KV（$128\text{K}$ 下 $32\text{ GB}$）骤降至压缩潜向量 + FP8 索引键（$10\text{ GB}$，全 FP8 下仅 $5.5\text{ GB}$），NIXL 跨机 RDMA 流量直接缩减 **$3.2\times$–$5.8\times$**，大幅降低了低速互联集群启用 PD 分离的带宽门槛；且因为各层潜向量逐层独立产出，可无缝复用 Splitwise 逐层流水线异步传输。
   - **Hybrid 7:1（Attention + SSM）**：单请求在 $L = 128\text{K}$ 下仅需迁移 $8$ 层 Attention KV（$4.00\text{ GB}$）加 $1$ 份末尾 $56$ 层 Mamba 状态快照（$28\text{ MB}$），总跨池流量暴跌 **$7.9\times$**；但在工程实现上，NIXL 的 Scatter-Gather 描述符必须同时支持异构内存布局（离散分页的 Attention KV 页表 + 连续固定块状的 SSM 状态快照），且 P 节点在流式传输某层 SSM 终态前必须确保该层最后一个 chunk 的递推全部收敛（无法像 KV 页那样按前缀分块边算边发中间状态，只能按层流水发射终态）。
2. **KV-Aware Router 的路由语义修正**：
   - 传统 KV-Aware Router（针对纯 Transformer 与 MLA+DSA）只需计算各 Worker 的最长公共前缀块哈希长度 $L_{\text{hit}}(w)$ 即可精确等价为节省的 Prefill 算力；
   - 面向 Hybrid LLM 时，Router 必须**感知各 Worker 上 Marconi 检查点集合 $\mathcal{C}(w)$ 的精确位置**：两个 Worker 即使拥有完全相同的最长文本前缀 $L_{\text{hit}} = 8192$，若 Worker A 在 $c_k = 8192$ 处存有 SSM 检查点（精确命中，$0$ 重算），而 Worker B 最近的祖先检查点停留在 $c_k = 2048$（次优回退，须重算 $6144$ tokens），二者的真实有效命中长度相差 $4\times$！因此，Hybrid 集群路由器必须将目标函数中的前缀命中项从 $\text{LCP}(w)$ 修正为**有效检查点命中深度** $\max\{c \in \mathcal{C}(w) \mid c \le \text{LCP}(w)\}$，方能避免把长共享请求错误派发至触发大跨度回退重算的节点。
