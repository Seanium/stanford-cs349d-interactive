在 Stanford CS349D 的推理系统架构图谱中，Lecture 10 聚焦于在不改变标准自注意力数学语义的前提下，通过 IO 感知分块、异步硬件流水与 Block-Sparse 内核（FlashAttention 1–4、FlashInfer）压榨 GPU 片上存储与 Tensor Core 极限。进入 **Lecture 11：Hybrid LLMs（混合架构大模型）**，视角正式从“算子内核加速”跃迁至**序列建模状态表示的重构与系统级缓存协同设计**：面对 128K 至百万 token 级长上下文推理以及大规模强化学习 / Agentic 长轨迹工作负载，纯稠密注意力的 $O(L^2)$ 计算复杂度与线性膨胀的 KV Cache 显存墙倒逼出两条截然不同的演化路线——一条以 **Mamba（选择性状态空间模型）** 与 **Hybrid Attention+SSM 架构（Jamba / Zamba / Samba / Qwen3-Next）** 为代表，在部分或全部层中以常数 $O(1)$ 循环状态替代 KV Cache，却在系统层引爆了 **Marconi（MLSys 2025）** 所揭示的“循环状态不可切片”前缀缓存难题；另一条则以 **DeepSeek-V3.2（DSA 细粒度稀疏注意力）** 为代表，在 **MLA（多头潜在注意力）** 极低 KV 潜向量压缩之上叠加 FP8 **Lightning Indexer** 与 **Top-$k$ Token 选择器**，在保留纯注意力无损前缀切片与精确长程召回的同时，将核心注意力计算从 $O(L^2)$ 压缩至 $O(L \cdot k)$。

---

## 一、选读基础：Mamba —— 选择性状态空间模型与线性时间推理（`arXiv:2312.00752`）

**文献信息**：*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*（Albert Gu, Tri Dao, December 2023, `arXiv:2312.00752`）。

### 1.1 研究动机：传统线性序列模型的“内容失明”瓶颈

自 Transformer 成为基础模型的主流底座以来，研究者提出了大量亚二次复杂度（Subquadratic-Time）的替代架构，包括线性注意力（Linear Attention）、门控卷积（Gated Convolution）以及结构化状态空间模型（Structured State Space Models, SSMs，如 S4）。尽管这类模型在推理时仅需常数级记忆状态、在序列长度 $L$ 上呈线性计算复杂度，但它们在语言建模、复杂推理与信息检索等离散模态上的表现长期显著落后于 Transformer。

Gu 与 Dao 在 Mamba 中精确定位了这一差距的根源：**传统 SSM 缺乏基于输入内容进行推理（Content-Based Reasoning）的能力**。以 S4 为代表的经典 SSM 采用**线性时不变（Linear Time-Invariant, LTI）**参数化——其状态转移矩阵 $A$、输入投影矩阵 $B$、输出投影矩阵 $C$ 以及离散化步长 $\Delta$ 在整个序列上均为固定常数，不随当前输入 token $x_t$ 变化。LTI 特性虽然允许模型在训练期利用快速傅里叶变换（FFT）等价为全局长卷积并行计算，却带来了致命的表达能力缺陷：

1. **选择性复制（Selective Copying）失效**：当有效信息以随机间隔穿插在大量填充噪声 token 中时，LTI 卷积核只能使用固定位置权重进行滤波，无法识别当前 token 是“需要长期记住的信号”还是“应当过滤掉的噪声”。
2. **归纳头（Induction Heads）与上下文学习受限**：Transformer 能够通过注意力机制动态查找历史中出现过的关联二元组（例如根据前置序列 `[A][B] ... [A]` 检索出 `[B]`），而缺乏输入依赖门控的 LTI 系统难以在高维隐状态空间中精确执行条件召回与边界重置。

### 1.2 选择性状态空间模型（S6）与零阶保持离散化

**连续时间状态空间方程**将一维输入信号 $x(t) \in \mathbb{R}$ 通过隐状态 $h(t) \in \mathbb{R}^N$ 映射为输出 $y(t) \in \mathbb{R}$：

$$h'(t) = A h(t) + B x(t), \qquad y(t) = C h(t)$$

其中 $A \in \mathbb{R}^{N \times N}$（在 Mamba 的实数对角化参数化 S4D 中取负实数对角矩阵），$B \in \mathbb{R}^{N \times 1}$，$C \in \mathbb{R}^{1 \times N}$。在离散序列（共 $D$ 个独立通道）上应用时，需借助步长参数 $\Delta \in \mathbb{R}_{>0}$ 对连续参数 $(A, B)$ 进行**零阶保持（Zero-Order Hold, ZOH）离散化**：

$$\bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I) \cdot \Delta B \approx \Delta B$$

为了赋予模型动态选择“记住或遗忘”的能力，Mamba 打破了 LTI 约束，提出**选择性扫描层（Selective Scan / S6）**：让离散化步长 $\Delta_t$、输入矩阵 $B_t$ 与输出矩阵 $C_t$ 全部成为当前输入 $x_t \in \mathbb{R}^{B \times L \times D}$ 的函数：

$$s_B(x_t) = \text{Linear}_N(x_t), \quad s_C(x_t) = \text{Linear}_N(x_t), \quad s_\Delta(x_t) = \text{Broadcast}_D(\text{Linear}_1(x_t)), \quad \Delta_t = \text{softplus}(\text{Parameter} + s_\Delta(x_t))$$

在每个时间步 $t = 1, \dots, L$ 上，离散化后的时变（Time-Varying）递推方程更新形状固定为 $D \times N$ 的隐状态矩阵 $h_t \in \mathbb{R}^{D \times N}$：

$$\bar{A}_t = \exp(\Delta_t A), \qquad \bar{B}_t = \Delta_t B_t, \qquad h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

**输入选择性的门控物理含义**：
- 当模型遇到关键信息或上下文切换标记，输出较大的离散步长 $\Delta_t \to \infty$ 时，由于 $A$ 为负对角矩阵，遗忘因子 $\bar{A}_t = \exp(\Delta_t A) \to 0$，旧状态被快速衰减或清空，同时 $\bar{B}_t x_t$ 将当前输入强力写入隐状态 $h_t$（等价于标准 RNN 的重置与写入门控）。
- 当当前 token 为无关填充噪声，模型输出极小步长 $\Delta_t \to 0$ 时，$\bar{A}_t \to I$ 且 $\bar{B}_t \to 0$，模型几乎原封不动地透传历史隐状态 $h_{t-1}$，忽略当前输入干扰。

### 1.3 硬件感知并行扫描（Hardware-Aware Parallel Scan）与极简架构

一旦 $(A, B, C, \Delta)$ 变成输入相关的时变参数，序列变换不再具备时不变性，**无法再借助 FFT 全局卷积并行化**。若朴素地在 PyTorch 中展开循环或直接在 GPU 全局显存（HBM）中物化离散化后的 $(B, L, D, N)$ 扩展状态张量，会引发灾难性的 HBM 带宽瓶颈（数据读写量放大 $N$ 倍，如 $N=16$ 时显存流量暴增 16 倍）。

Mamba 的系统贡献在于设计了**硬件感知并行扫描算法（Hardware-Aware Associative Scan）**，精准适配 GPU 的 HBM–SRAM 存储层级：

1. **片上 SRAM 融合离散化与状态展开**：仅从 HBM 读取紧凑的低维张量 $(\Delta, A, B, C, x)$（规模为 $O(BLD + BLDN_{\text{proj}})$，远小于扩展状态），在 GPU 极高速片上 SRAM/寄存器中实时计算 $\bar{A}_t = \exp(\Delta_t A)$ 与 $\bar{B}_t x_t$，绝不将体积庞大的 $(B, L, D, N)$ 隐状态写回 HBM。
2. **工作高效并行结合律前缀扫描（Work-Efficient Parallel Scan）**：线性递推 $h_t = \bar{A}_t h_{t-1} + b_t$（令 $b_t = \bar{B}_t x_t$）满足仿射算子的**结合律（Associativity）**：
   $$(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)$$
   利用这一数学性质，GPU 线程块在片上 SRAM 内以 $O(\log L)$ 并行深度与 $O(L)$ 总工作量完成跨时间步的归约（长序列则跨分块传递块首尾状态），并在同一融合内核内完成 $y_t = C_t h_t$ 的输出投影后才写回 HBM。
3. **反向传播重算（Recomputation）**：与 FlashAttention 思路一致，前向传播不保存庞大的中间状态 $(B, L, D, N)$，仅保留输入与关键检查点，反向传播时在 SRAM 中重新加载并重算离散状态梯度，大幅压缩训练显存峰值。

在宏观网络结构上，Mamba 将早期状态空间块（H3）与门控 MLP（如 SwiGLU）融合成单一的同构 **Mamba 块**（通过线性扩展投影、短一维因果卷积 `Conv1D`、SiLU 激活、S6 选择性扫描以及门控输出分支组成），去除了独立的 Attention 层与独立的 MLP 层。在后续的 Mamba-2 中，Gu 与 Dao 进一步揭示了结构化状态空间与块对角/半可分注意力矩阵之间的**状态空间对偶性（Structured State Space Duality, SSD）**，将核心递推转化为可以直接调用 GPU Tensor Core 的分块矩阵乘法，进一步推高了训练吞吐。

### 1.4 推理复杂度优势、实测性能与 Hybrid LLM 的兴起

Mamba 在推理服务场景下展现出与 Transformer 截然不同的复杂度特征：
- **Prefill 阶段**：总计算复杂度随序列长度 $L$ 呈**线性增长 $O(L \cdot D N)$**，彻底消除了标准自注意力的 $O(L^2)$ 项。
- **Decode 阶段**：每生成一个新 token，只需维护并原地更新固定尺寸的卷积缓冲与隐状态 $h_t \in \mathbb{R}^{D \times N}$。状态显存占用与历史上下文长度 $L$ 无关，保持为**常数 $O(1)$**，Decode 单步访存带宽也被锁定在常数级别。

在实测表现上，Mamba 实现了比同等规模 Transformer 高达 **5× 的推理吞吐提升**；其语言建模能力随真实长序列可扩展至百万 token 级别，**Mamba-3B** 在预训练困惑度与下游零样本评估上超越同规模 Transformer，并追平参数量两倍于自身的 Transformer 模型。

然而，工程实践与后续基准测试（如 Needle-in-a-Haystack、Passkey Retrieval、Phonebook 精确键值查询与长文档多跳复制）暴露了纯 SSM 架构的**本质局限**：由于必须将任意长的历史序列压缩进有限容量的固定维度矩阵 $h_t \in \mathbb{R}^{D \times N}$ 中，纯 SSM 本质上属于**有损状态压缩器**。当需要从十万 token 历史中一字不差地精确检索或复制某个低频细节时，纯 Mamba 模型会因状态容量饱和而出现明显的性能退化；相比之下，Transformer 的 KV Cache 以 $O(L)$ 空间换取了**无损、可随机精确寻址的历史记忆**。

这一互补特性直接催生了 2024–2026 年工业界主流的 **Hybrid LLMs（混合架构大模型）**：通过在模型层间以特定比例交替堆叠大量高效循环/SSM 层与少量全局注意力层（如 **Jamba** 采用 `1:7` 的 Attention 与 Mamba 层比例、**Zamba / Zamba2** 采用共享注意力骨干搭配 Mamba 块、**Samba** 结合 Mamba 与滑动窗口注意力、**Bamba / Hymba** 以及 **Qwen3-Next** 采用 `3:1` 的 Gated DeltaNet 线性注意力与全注意力混合结构），既保留了远低于纯 Transformer 的 KV Cache 显存开销与超高解码吞吐，又借助少数 Attention 层兜底了精确长程召回能力。

---

## 二、必读论文一：Marconi —— 混合 LLM 时代的前缀缓存系统（MLSys 2025）

**文献信息**：*Marconi: Prefix Caching for the Era of Hybrid LLMs*（Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, Ravi Netravali, MLSys 2025, **Outstanding Paper Award Honorable Mention**, `mlsys.org/virtual/2025/poster/3260`）。

### 2.1 核心系统困境：为什么前缀缓存（RadixAttention）在混合模型中失灵？

在多轮对话、系统提示词共享（System Prompt）、RAG 检索增强生成以及 Agentic 工具调用工作流中，不同推理请求之间往往共享大量相同的长前缀。以 SGLang 的 RadixAttention 与 vLLM 的 Automatic Prefix Caching（APC）为代表的现代推理引擎，能够将公共前缀的推理状态缓存在显存中供后续请求直接复用，从而大幅削减冗余的 Prefill 计算量与首字延迟（TTFT）。

纯 Transformer 前缀缓存之所以能够高效运转，高度依赖于一个隐含的架构不变式——**KV Cache 是严格追加（Append-Only）且逐 Token 可切片（Token-Sliceable）的**：
- 处理第 $t$ 个 token 时生成的 $(K_t, V_t)$ 只写入专属的第 $t$ 个物理槽位，永远不会修改此前 $[1, t-1]$ 任何位置的历史 KV 内容。
- 因此，只要引擎缓存了一段长度为 $L_c$ 的序列 KV Cache，若新请求与该缓存条目共享任意长度 $p \le L_c$ 的前缀（哪怕新请求在第 $p+1$ 个 token 就发生分叉），引擎只需**零代价截取前 $p$ 个 token（或页对齐边界）的 KV 页**，即可无缝继续计算剩余后缀。

**然而，Hybrid LLM 彻底打破了这一核心不变式！**

在 Hybrid LLM 的 SSM/Mamba 层（或 Gated DeltaNet 等线性循环层）中，模型状态是通过**非线性输入耦合、原地覆写（In-Place Mutation）**的递推更新维护的：

$$h_t = \bar{A}_t(x_t) h_{t-1} + \bar{B}_t(x_t) x_t$$

当模型处理完长度为 $L_c$ 的序列并推进到末尾时，隐状态 $h_{L_c}$ 已经成为全部 $[1, L_c]$ 历史的耦合压缩摘要，旧的中间隐状态 $h_p$（$p < L_c$）**已经被原地覆写而永久消失**。更关键的是，系统**不可能**通过对 $h_{L_c}$ 做逆向运算来“回滚（Roll Back）”到中间位置 $h_p$：一方面，遗忘门 $\bar{A}_t = \exp(\Delta_t A)$ 包含趋近于零的衰减特征值，导致状态转移矩阵奇异或极端病态（数值不可逆）；另一方面，反向剥离 $[p+1, L_c]$ 的贡献需要全部中间层的精确激活值，而这些中间激活在 Prefill 完成后早已释放。

这导致 Hybrid LLM 在面对前缀缓存时陷入进退两难的系统困境：
1. **单末尾状态模式（低命中率灾难）**：如果像普通推理一样仅在请求完成后的末尾 $L_c$ 位置保存一份 SSM 状态，那么只有当后续请求的前缀**严格完整匹配**到 $L_c$ 时才能实现缓存复用。只要新请求在 $p < L_c$ 处出现哪怕一个 token 的分叉（例如同一模板下的不同用户输入、末尾多出一个标点或系统时间戳差异），SSM 层就无法利用已有缓存，被迫退化为从第 0 个 token 重头计算整条序列！
2. **密集逐 Token 检查点模式（显存爆炸与缓存抖动）**：如果在每个 token 或每个小分页处都保存一份 SSM 状态快照，虽然恢复了可切片性，但代价极其高昂。单个全模型（含数十层 Mamba）的 SSM 状态快照体积可达数 MB（等价于数百至上千个 token 的 Attention KV 显存）。盲目保存大量检查点不仅会瞬间吞噬 Mamba 原有的显存节省优势，还会制造出大量体积庞大却极少被命中的冗余缓存条目，引发严重的**缓存抖动（Cache Thrashing）**。

### 2.2 Marconi 的系统架构与三大核心机制

针对上述困境，Pan 等人提出了首个面向 Hybrid（Attention + SSM）LLM 的前缀缓存系统 **Marconi**。其核心思想是：**不再假定状态可任意切片，也不对所有前缀无差别地保存或淘汰状态，而是将“在何处物化 SSM 检查点”与“优先保留哪些混合缓存节点”建模为一个受显存预算约束的计算收益最大化问题**。Marconi 由以下三大核心机制协同驱动：

#### 1. 混合重叠与命中分类学（Hybrid Overlap & Hit Taxonomy）

Marconi 首先在工程与算法层面建立了一套完整的混合前缀匹配分类学。假设 Radix 前缀树中已缓存某条总长为 $L_c$ 的分支，且沿该边在若干离散位置保存了 SSM 状态检查点集合 $\mathcal{C} = \{c_1, c_2, \dots, c_K\}$（同时 Attention 层保留全部连续 KV 页）。当一个新请求到达并与该分支共享长度为 $p$ 的最长公共前缀时，可能出现三种截然不同的命中状态：

- **精确检查点命中（Exact Checkpoint Hit）**：匹配长度恰好等于某个已缓存检查点位置，即 $p \in \mathcal{C}$。此时 Attention KV 页（$1\dots p$）与 SSM 状态 $h_p$ 均直接可用，**实现 100% 零重算复用**。
- **次优回退命中（Suboptimal / Rollback Hit）**：匹配长度落在两个检查点之间，即存在 $c_k < p < c_{k+1}$。此时系统不能使用 $c_{k+1}$ 处的超前状态，必须**回退到最近的前置检查点 $c_k$** 加载 $h_{c_k}$，并重新前向计算区间 $[c_k + 1, p]$ 内的 $(p - c_k)$ 个 token 来重构 $h_p$。注意：即便区间 $[c_k + 1, p]$ 的 Attention KV 依然存在于显存池中，为了给 SSM 层提供正确的逐层输入并推进隐状态，仍需付出与 $(p - c_k)$ 成正比的局部重算开销。
- **前置检查点缺失未命中（Pre-Checkpoint Miss）**：匹配长度小于第一个检查点，即 $p < c_1$。由于不存在早于 $p$ 的合法 SSM 状态快照，整段长度为 $p$ 的公共前缀在 SSM 路径上完全无法复用，必须从 token 0 重新 Prefill。

#### 2. 复用可能性预测与自适应检查点放置（Reuse-Likelihood Forecasting & Adaptive Checkpointing）

基于上述命中分类学，检查点放置位置直接决定了命中率与局部重算代价。Marconi 没有采用僵化的固定间隔策略，而是引入了**复用可能性预测器（Reuse-Likelihood Forecaster）**：

- **工作负载与树拓扑信号感知**：Marconi 在线追踪前缀树的分支分叉统计特征、历史请求访问模式以及输入序列的结构边界（例如 System Prompt 结束符、RAG 检索文档分块边界、多轮对话中每轮 User/Assistant 轮次边界），为一条序列上的潜在分叉位置 $L$ 预测未来的复用概率 $P_{\text{reuse}}(L)$。
- **FLOPs 感知与显存约束的自适应层/位置检查点**：并非每个请求、每个位置都值得落盘检查点。Marconi 结合模型中 Attention 层数 $N_A$、SSM 层数 $N_M$、单 token 计算开销以及可用 HBM 缓冲预算，仅在预期能覆盖足够重算 FLOPs 且未来分叉概率高（$P_{\text{reuse}}(L)$ 较高）的临界前缀位置物化完整的 SSM 检查点；对于高度个性化的长尾后缀或距父检查点过近（跨度 $\delta L$ 太小）的微小片段，则主动放弃检查点物化，从而避免了无价值的显存碎片化。

#### 3. 计算/显存比准入与混合 Radix 驱逐策略（Compute-to-Footprint Admission & FLOP-Aware Eviction）

传统的纯 Transformer 前缀缓存引擎（如 SGLang RadixAttention）默认采用 **LRU（最近最少使用）** 作为单一驱逐准则，因为在纯 Transformer 中，每个 KV 页的“每字节显存成本”和“每字节所能节省的 Prefill FLOPs”在所有位置几乎是均等的。

而在 Hybrid LLM 中，这一假设完全失效：**不同缓存条目的计算效率（FLOPs Saved per Byte）存在几个数量级的巨大差异**。
- 缓存一个紧跟在长共享前缀（如 $\delta L = 4096$ tokens）之后的 SSM 检查点，虽然多付出了固定大小的 SSM 状态显存 $N_M S_M$，但它能避免后续请求重算整整 4096 个 token 的全模型前向 FLOPs，单位显存字节的算力回报极高。
- 反之，如果一个检查点距离其父检查点仅有 $\delta L = 32$ tokens，它同样要消耗固定且昂贵的 $N_M S_M$ 字节显存，但命中后仅能节省区区 32 个 token 的重算量，性价比极低。

为此，Marconi 对 Radix 树的准入与驱逐逻辑进行了彻底重构：
1. **选择性准入（Utility-Guided Admission）**：新检查点只有在满足“预期节省算力 / 边际显存占用”（即 `FLOPs saved per byte`）高于系统动态门槛时才被允许写入缓存池，直接拦截那些体积庞大但复用价值微薄的浅前缀状态。
2. **FLOP 感知混合 Radix 驱逐（FLOP-Aware Hybrid Radix Eviction）**：当 HBM 显存不足触发驱逐时，Marconi 不仅考察节点的访问新近度（Recency），还显式将 **FLOP Efficiency（节省的 FLOPs 与混合显存占用的比值）** 纳入节点效用评分：
   $$\text{Utility}(n) = f\big(\text{Recency}(n),\; \text{ReuseLikelihood}(n),\; \text{FLOP\_Efficiency}(n)\big)$$
   在显存承压时，系统可以**解耦驱逐**——例如只淘汰某个高开销低跨度的中间 SSM 检查点（让该分支安全回退至仍驻留在树中的更早祖先检查点，仅仅引入少量可接受的重算，而无需整条分支失效），同时牢牢保护住那些带来最高 FLOPs 节省的主干检查点与高复用 Attention KV 页。

### 2.3 实测收益与系统权衡

在涵盖多种真实交互工作负载（多轮对话、共享系统模板、长文档 QA 与 Agent 工具调用）以及多种主流 Hybrid 模型（如 **Jamba**、**Zamba / Zamba2** 等）的端到端评测中：
- **Token 命中率暴涨**：相比沿用纯 Transformer 逻辑的朴素前缀缓存方案，Marconi 实现了最高 **34.4× 的 Token 命中率提升**。
- **首字延迟显著下降**：通过消除大部分因不可切片引起的全量重算，Marconi 将端到端 **TTFT 最高降低 71.1%（最多缩短 617 ms）**。
- **局限与权衡**：复用预测器的效果在一定程度上取决于工作负载前缀分布的时间局部性与结构规律；当面对完全无规律的随机前缀（零复用意图）时，Marconi 会通过低准入分数自动退化为保守缓存，避免额外显存浪费，但本身也无法无中生有地创造复用机会。

---

## 三、必读论文二：DeepSeek-V3.2 —— MLA 压缩之上的细粒度稀疏注意力 DSA（`arXiv:2512.02556`）

**文献信息**：*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*（DeepSeek-AI: Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue 等, December 2025, `arXiv:2512.02556`）。

### 3.1 设计哲学与核心瓶颈：MLA 压缩了显存，但未解决 $O(L^2)$ 计算壁垒

与引入 Mamba/SSM 改变循环状态的混合路线不同，DeepSeek-V3.2 选择了另一条技术路径：**坚守纯注意力架构的精确长程召回与逐 token 可切片特性，通过原生细粒度稀疏注意力解决二次方计算复杂度瓶颈**。

在先前的 DeepSeek-V2 与 DeepSeek-V3 中，**多头潜在注意力（Multi-head Latent Attention, MLA）**已经成功攻克了 Transformer 的 KV Cache 显存墙。MLA 不再为所有查询头或分组头单独缓存完整的 Key 和 Value 张量，而是将输入隐状态 $h_t$ 联合下投影为一个低维压缩潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（典型维度 **$d_c = 512$**），同时保留一段极短的解耦 RoPE（Decoupled RoPE）共享键向量 $k_t^R \in \mathbb{R}^{d_h^R}$（典型维度 **$d_h^R = 64$**）：

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{512}, \qquad k_t^R = \text{RoPE}\!\left(W^{KR} h_t\right) \in \mathbb{R}^{64}$$

由此，每层每个 token 仅需在 KV Cache 中存储 **$512 + 64 = 576$ 维**向量（在 BF16 精度下仅占用 **1,152 字节/token/层**；若 KV 量化为 FP8 则仅 **576 字节/token/层**）。推理阶段通过将上投影矩阵 $W^{UK}, W^{UV}$ 分别吸收进 Query 权重与 Output 投影权重（Matrix Absorption），MLA 在数学上严格等价于一个**所有 $H_q$ 个查询头共享同一份 576 维压缩潜向量的 MQA（Multi-Query Attention）**。

然而，MLA 本质上依然是**全稠密注意力（Dense Attention）**：每个 Query token 仍必须与全部历史 $1\dots t$ 个压缩潜向量进行点积交互。当上下文窗口扩展到 128K 以上，特别是进入大规模强化学习（RL）长思考链与多步 Agentic 任务轨迹时代后，单次长上下文的反复生成使得 $O(L^2)$ 的 Prefill 主注意力计算以及 Decode 阶段每步扫描全量 $L$ 个潜向量的 HBM 访存开销，重新成为制约训练与推理效率的瓶颈。

### 3.2 DeepSeek Sparse Attention（DSA）系统架构

为打破这一瓶颈，DeepSeek-V3.2 在 MLA 之上构建了原生、硬件友好的细粒度稀疏机制——**DeepSeek Sparse Attention（DSA）**。DSA 包含两个核心组件：轻量级 **Lightning Indexer（闪电索引器）** 与 **Fine-Grained Token Selection（细粒度 Top-$k$ 选择器）**。

#### 1. 闪电索引器（Lightning Indexer）

对于当前查询位置 $t$ 与任意因果前置位置 $s \le t$，Lightning Indexer 通过一组规模极小的索引查询头与共享索引键，快速计算标量相关性得分 $I_{t,s}$：

$$I_{t,s} = \sum_{j=1}^{H_I} w_{t,j}^{I} \cdot \text{ReLU}\!\left(q_{t,j}^{I} \cdot k_s^{I}\right)$$

其中：
- 索引查询向量 $q_{t,j}^I \in \mathbb{R}^{d_I}$（$j = 1, \dots, H_I$）与各索引头的标量加权系数 $w_{t,j}^I \in \mathbb{R}$ 均由当前 token 隐状态 $h_t$ 经轻量线性层映射得到；
- 索引键向量 $k_s^I \in \mathbb{R}^{d_I}$ 由历史 token 隐状态 $h_s$ 线性映射生成，且**在全部 $H_I$ 个索引头之间共享**（类似 MQA 结构）；
- **极致软硬件协同设计（FP8 + ReLU）**：
  1. **FP8 低精度执行**：Lightning Indexer 的全部矩阵点积运算均以 **FP8** 精度在 Tensor Core 上执行（结合定制 DeepGEMM/FlashMLA 内核），享受相较 BF16 翻倍的峰值算力吞吐；
  2. **ReLU 替代 Softmax**：索引打分摒弃了需要全局归约与指数运算的 Softmax，改用极低开销的 **ReLU 激活**。这不仅彻底规避了 Hopper/Blackwell 架构上 SFU（特殊功能单元）的 `exp2` 瓶颈，还通过将负相关性截断为零提供了天然的非负可加门控。

由于索引器的头数 $H_I$（例如相对于主注意力的 $H_q=128$ 头与高维总特征，索引器总通道数极为精简）与维度 $d_I$ 极小，再加上 FP8 的算力倍率，尽管索引器在渐近符号上仍需遍历 $(t, s)$ 对，但其计算耗时占主稠密注意力的比例系数 $\alpha$ 极小，在实际 128K 长度下开销微乎其微。

#### 2. 细粒度 Top-$k$ Token 选择器与 MLA 深度耦合

在获得全部历史位置 $s \le t$ 的索引得分 $\{I_{t,s}\}$ 后，**Fine-Grained Token Selection** 为当前 Query token $t$ 选出得分最高的 $k$ 个历史 token 索引集合（DeepSeek-V3.2 典型设定 **`index_topk` $= 2048$**）：

$$\mathcal{S}_t = \left\{ s \;\middle|\; I_{t,s} \in \text{Top-}k\big(\{I_{t, 1}, \dots, I_{t, t}\}\big) \right\}$$

随后，主 MLA 注意力**仅从 KV Cache 中提取对应集合 $\mathcal{S}_t$ 内的 $k$ 个压缩潜向量**（每 token 576 维），执行精确的稀疏注意力输出计算：

$$u_t = \text{Attn}\!\left(h_t,\; \big\{ c_s^{KV},\, k_s^R \;\big|\; s \in \mathcal{S}_t \big\}\right)$$

通过上述机制，主注意力的核心计算复杂度从 $O(L^2)$ 锐减至 **$O(L \cdot k)$**；在 Decode 阶段，虽然索引器仍需扫描轻量化 FP8 索引键 $k_s^I$，但主 MLA 阶段从 HBM 读取高维 KV 潜向量的总量被严格封顶在 **$O(k)$ 常数级**（最多读取 2048 个 token）。

**为什么细粒度 Token 级稀疏必须在 MLA（而非标准 GQA）中才能兑现硬件效率？**
- 在标准 MHA 或 GQA 模型中，Key 和 Value 按 KV 头分组独立存储。若各头选择不同的 Top-$k$ token 集合，HBM 的 Gather 访存会碎片化为大量互不重合的细碎随机读；即便强行统一选择同一批 token，每个 KV 槽位也只服务于少量查询头（如 GQA 的 $G=4$ 或 $G=8$ 个头），稀疏 Gather 后的算术强度依然很低。
- 而在 **MLA 的矩阵吸收（MQA）模式**下，全层 **128 个查询头共享同一份 576 维压缩潜向量**。一旦系统按照 Token 级集合 $\mathcal{S}_t$ 从 HBM 将某个历史 token 的 $(c_s^{KV}, k_s^R)$ 搬运进片上 SRAM/寄存器，这份数据可以**一次性供给全部 $H_q = 128$ 个查询头复用**！这不仅避免了粗粒度块级（Block-level）稀疏容易丢失孤立关键 token 引发的精度损失，更在细粒度 Token 级稀疏下依然维持了极高的 Tensor Core 算术强度。

### 3.3 两阶段继续训练范式：稠密热身蒸馏 → 稀疏联合演化

直接从随机初始化的稀疏路由对大型语言模型进行硬 Top-$k$ 训练极易导致梯度阻塞与表征退化。DeepSeek-V3.2 采用从成熟稠密 MLA 检查点（DeepSeek-V3.1-Terminus）平滑过渡的**两阶段继续训练（Continued Training）协议**：

1. **Stage 1：稠密热身阶段（Dense Warm-up via KL Distillation）**：
   - 保持主注意力完全稠密计算，并**冻结主干模型的全部参数**，仅解锁并训练新引入的 Lightning Indexer 参数。
   - 提取主 MLA 注意力在全部 $H_q$ 个查询头上聚合得到的真实注意力分布（沿头维求和后进行 L1 归一化），记为目标分布 $p_{t,:}$；随后用 **KL 散度损失**监督索引器对齐这一分布：
     $$\mathcal{L}_I = \sum_t D_{\text{KL}}\!\left(p_{t,:} \;\middle\|\; \text{softmax}\!\left(I_{t,:}\right)\right)$$
   - 在短短数千步热身（约 2.1B tokens 级别）内，Lightning Indexer 即可迅速学会精准复现稠密注意力的全局关注模式。
2. **Stage 2：稀疏继续训练阶段（Sparse Continued Training）**：
   - 正式启用 Top-$k$（$k=2048$）硬稀疏掩码，并**解冻主干模型全部参数**，在长上下文预训练语料上继续训练（约 943.7B tokens）。
   - 主模型参数依据标准语言建模损失（后续进一步接入大规模推理强化学习与 Agentic 任务合成微调）进行端到端更新；与此同时，在反向传播图中**将索引器输入与主干计算图做梯度隔离（Stop-Gradient）**，使索引器继续仅通过 KL 散度损失在**被选中的稀疏集合 $\mathcal{S}_t$ 上**拟合主注意力稀疏分布：
     $$\mathcal{L}_I^{\text{sparse}} = \sum_t D_{\text{KL}}\!\left(p_{t,\mathcal{S}_t} \;\middle\|\; \text{softmax}\!\left(I_{t,\mathcal{S}_t}\right)\right)$$
   - 这一解耦设计确保了主干表征能够适应稀疏上下文窗口，同时索引器的排序目标始终与主注意力在选中集合上的真实权重保持一致，从而实现无损的长上下文精度迁移。

### 3.4 性能表现、系统生态兼容与局限

在结合 DSA 稀疏注意力、可扩展强化学习后训练框架（Scalable RL）以及大规模 Agentic 任务合成流水线后，**DeepSeek-V3.2** 在大幅降低长上下文算力开销的前提下，保持了与稠密基线相当乃至更优的长程推理与检索精度，综合能力比肩 **GPT-5**；其高算力版本 **DeepSeek-V3.2-Speciale** 超越 GPT-5 并达到与 Gemini-3.0-Pro 持平的顶尖推理水平，在 **2025 年国际数学奥林匹克（IMO）** 与 **2025 年国际信息学奥林匹克（IOI）** 上均夺得**金牌**。

在推理引擎系统生态层面，DSA 同样带来了显著利好：由于每个 token 的历史记忆依然以独立的压缩潜向量 $(c_s^{KV}, k_s^R)$ 与索引键 $k_s^I$ 形式追加存储，**DeepSeek-V3.2 完整保留了逐 token 可切片性与前缀可复用性**，可以直接对接 PagedAttention 与 SGLang RadixAttention，完全不会遇到 Hybrid SSM 架构的 Marconi 状态检查点困境。

当然，DSA 亦有其渐近边界：Lightning Indexer 本身虽然常数 $\alpha$ 极小且以 FP8 执行，但其时间复杂度依然是 $O(L^2)$。当未来上下文进一步迈向百万乃至千万 token 时，一旦索引器的 $O(L^2 \cdot \alpha)$ 项反超主稀疏注意力的 $O(L \cdot k)$ 项，索引器自身将成为新的主导瓶颈，届时仍需向分层块索引或近似树检索进一步演进。

---

## 四、Lecture 11 核心文献全景对照

| 论文 / 系统 | 课程定位 | 架构 / 优化路径 | 状态 / 记忆表示形式 | 复杂度（Prefill / Decode 单步） | 前缀缓存与可切片性 | 核心优势与系统权衡 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mamba** (`arXiv:2312.00752`) | 选读基础 | 纯选择性状态空间模型（S6 + 硬件感知并行扫描） | 固定尺寸循环隐状态 $h_t \in \mathbb{R}^{D \times N}$ + 卷积缓冲 | $O(L)$ 时间 / $O(1)$ 状态显存与带宽 | **不可逐 token 切片**（原地覆写更新） | 推理吞吐较同规模 Transformer 提升 **5×**；无损失检索与精确上下文复制能力弱于注意力，催生 Hybrid LLM |
| **Marconi** (`MLSys 2025`) | 必读 1 | Hybrid Attention+SSM 前缀缓存系统（重叠分类 + 复用预测 + FLOP 感知准入驱逐） | 连续 Attention KV 页 + 稀疏离散 SSM 检查点集 $\{c_k\}$ | 命中 $c_k$ 时零重算；回退命中重算 $(p - c_k)$ token | 通过**选择性物化检查点**部分恢复分支复用能力 | 相比朴素混合前缀缓存最高实现 **34.4×** Token 命中率提升、TTFT 降低 **71.1%**；依赖工作负载复用规律，需权衡检查点显存 |
| **DeepSeek-V3.2 DSA** (`arXiv:2512.02556`) | 必读 2 | MLA 低秩压缩之上的原生细粒度稀疏注意力（FP8 ReLU Lightning Indexer + Top-$k$） | 每 token 576 维压缩潜向量 $(c_t^{KV}, k_t^R)$ + 紧凑 FP8 索引键 $k_t^I$ | 主注意力 **$O(L \cdot k)$**；索引器小常数 $O(L^2)$ / Decode 主读 $O(k)$ | **100% 逐 token 可切片**（完美兼容 Paged / Radix 前缀缓存） | 保留无损长程召回且大幅压缩长上下文算力（Speciale 获 IMO/IOI 金牌）；超长 $L \ge 1\text{M}$ 时索引器 $O(L^2)$ 尾部会重新显现 |
