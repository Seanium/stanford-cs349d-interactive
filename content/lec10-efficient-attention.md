在现代大语言模型（LLM）训练与在线推理系统中，**自注意力（Self-Attention）**既是序列长度 $N$ 的二次方时间与空间复杂度瓶颈（$O(N^2)$），也是长上下文推理阶段高带宽显存（HBM）容量与访存带宽的绝对支配者。**Lecture 10（Efficient Attention）** 聚焦于 GPU 注意力算子内核的四代演进与推理服务引擎的统一内核抽象：从奠定 IO 感知计算范式的必读论文 **FlashAttention（NeurIPS 2022）** 与统一异构推理服务的必读论文 **FlashInfer（MLSys 2025 Best Paper）**，延伸至驾驭 Hopper 异步微架构的选读论文 **FlashAttention-3（NeurIPS 2024）** 与破解 Blackwell 非对称硬件缩放的选读论文 **FlashAttention-4（2026）**。

---

## 课程阅读定位与四篇核心论文演进主线

| 论文 | 课程定位 | 目标 GPU 微架构 | 核心矛盾 | 关键突破 |
| :--- | :--- | :--- | :--- | :--- |
| **FlashAttention** (`arXiv:2205.14135`) | **必读（Required）** | Ampere (A100, `sm_80`) 等 | $O(N^2)$ 注意力矩阵读写被锁死在 HBM 带宽墙 | SRAM 分块融合 + Online Softmax 单遍递推 + 反向重算 + Block-Sparse |
| **FlashInfer** (`arXiv:2501.01005`) | **必读（Required）** | Ampere / Hopper / Blackwell | 异构 KV（Paged / Ragged / 前缀树）、变长负载失衡与 CUDA Graph 冲突 | 统一 BSR 块稀疏表达 + Cascade 前缀分解 + `plan()`/`run()` 负载均衡调度 + JIT 模板 |
| **FlashAttention-3** (`arXiv:2407.08608`) | **选读（Optional）** | Hopper (H100, `sm_90`) | 同步执行使 FA2 在 H100 上 Tensor Core 利用率仅约 35% | TMA + WGMMA 异步 Warp 专业化 + Warpgroup Ping-Pong 交错 + FP8 Hadamard 非相干处理 |
| **FlashAttention-4** (`arXiv:2603.05451`) | **选读（Optional）** | Blackwell (B200 / GB200, `sm_100`) | **非对称硬件缩放**：BF16 Tensor Core 翻倍，SFU `exp2` 与 SMEM 停滞 | 全异步 `tcgen05` UMMA + FMA 多项式仿真 `exp2` + 条件重缩放 + TMEM + 2-CTA + CuTe-DSL |

---

## 必读一：FlashAttention — IO 感知的精确注意力算子

**论文信息**：*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*，Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré（NeurIPS 2022, [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)）。

### 1. 标准注意力的 HBM 带宽墙与现有近似方法的失效

给定输入查询、键、值矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$（其中 $N$ 为序列长度，$d$ 为单头维度），标准缩放点积注意力按以下三步计算输出 $O \in \mathbb{R}^{N \times d}$：

$$S = Q K^\top \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

在 PyTorch 等传统深度学习框架的**未融合（Unfused）**执行路径中，上述每一步均作为独立 CUDA Kernel 启动，且所有中间结果必须写回并再次读取自 GPU 的片外高带宽显存（HBM）：

1. 第一步计算 $S = QK^\top$ 后，将大小为 $O(N^2)$ 的注意力分数矩阵 $S$ 写入 HBM；
2. 第二步从 HBM 读回 $S$，依次执行因果掩码（Mask）、逐行 $\text{softmax}$ 与 Dropout，再将大小为 $O(N^2)$ 的概率矩阵 $P$ 写回 HBM；
3. 第三步从 HBM 读回 $P$ 与 $V$，计算矩阵乘 $O = PV$ 并写出最终结果 $O$。

GPU 的存储层级在容量与带宽上存在悬殊鸿沟：以 NVIDIA A100-40GB/80GB 为例，**HBM** 容量高达 40–80 GB，但带宽仅为 1.5–2.0 TB/s；而分布于每个流式多处理器（SM）内部的片上 **SRAM（Shared Memory + 寄存器文件）** 每 SM 仅约 192 KB，但其有效带宽高达 **~19 TB/s**，比 HBM 高出一个数量级。

对于 $\text{softmax}$、Mask、Dropout 等逐元素或行归约操作，其总浮点运算量（FLOPs）相对于内存读写字节数极低，算术强度（Arithmetic Intensity, FLOPs/Byte）远低于现代 GPU 的 Roofline 计算-访存拐点（Ridge Point）。因此，尽管矩阵乘本身是计算密集型的，但整个注意力层被严重锁死在 **HBM 内存带宽墙（Memory-Bound）** 上，大量时间耗费在向 HBM 反复物化（Materialize）$N \times N$ 中间矩阵。

论文进一步指出：大量早期“高效注意力”方法（如 Linformer、Performer、Reformer 等近似注意力）虽然在理论上将 FLOPs 从 $O(N^2 d)$ 降到了 $O(N d^2)$ 或 $O(N \log N)$，却因**缺乏 IO 感知（IO-Awareness）**——仍然引入过多随机访存、额外投影内核或无法融合的中间张量读写——导致在真实 GPU 上往往**无法获得与理论 FLOPs 缩减相匹配的墙钟时间（Wall-Clock Time）加速**。

### 2. 核心设计：SRAM 分块、Online Softmax 与反向传播重算

FlashAttention 在保持**精确数学输出（零近似误差）**的前提下，通过三项紧耦合的算法-硬件协同机制消除对 $N \times N$ 中间矩阵的 HBM 读写：

#### (1) 片上分块融合（SRAM Tiling）

设片上 SRAM 可用字节容量为 $M$（单位按元素数计，或对应 FP16/BF16 下可用元素上限）。FlashAttention 将 $Q, O$ 沿序列维划分为 $T_r = \lceil N / B_r \rceil$ 个行块，每块大小为 $B_r \times d$；将 $K, V$ 划分为 $T_c = \lceil N / B_c \rceil$ 个列块，每块大小为 $B_c \times d$。其中分块尺寸受制于 SRAM 容量约束：

$$B_c = \left\lceil \frac{M}{4 d} \right\rceil, \qquad B_r = \min\!\left(\left\lceil \frac{M}{4 d} \right\rceil,\; d\right)$$

之所以除以 $4d$，是因为片上需要同时驻留当前块 $K_j$（$B_c \times d$）、$V_j$（$B_c \times d$）、$Q_i$（$B_r \times d$）以及输出块 $O_i$（$B_r \times d$）与局部分数块 $S_{ij}$（$B_r \times B_c$，当 $B_r \le d$ 时 $B_r B_c \le B_c d$，总占用可控在 $\Theta(M)$ 内）。在单个融合内核中，外层循环遍历 $K_j, V_j$ 块（$j = 1, \dots, T_c$），内层循环遍历 $Q_i, O_i$ 块（$i = 1, \dots, T_r$），将 $S_{ij} = Q_i K_j^\top$、逐行 Softmax、Mask/Dropout 与累加 $O_i$ 全部锁在 SRAM 内完成，**全程不向 HBM 写入任何 $S_{ij}$ 或 $P_{ij}$**。

#### (2) Online Softmax 单遍精确递推

标准 $\text{softmax}(x)$ 需要两遍扫描整行向量：第一遍求全局最大值 $m(x) = \max_k x_k$ 以保证数值稳定性，第二遍求指数和 $\ell(x) = \sum_k e^{x_k - m(x)}$ 并归一化 $e^{x - m(x)} / \ell(x)$。当矩阵按列块 $j = 1, \dots, T_c$ 分批载入 SRAM 时，完整行尚未全部可见。

FlashAttention 引入 **Online Softmax**（基于 Milakov & Gimelshein 2018 递推思想）：对于每个 $Q_i$ 块，仅在 HBM（及当前计算期间的片上缓存）中维护两个极小的 $O(N)$ 行统计量向量——**当前全局最大值** $m_i \in \mathbb{R}^{B_r}$ 与**当前指数和分母** $\ell_i \in \mathbb{R}^{B_r}$。

假设已处理完前 $j-1$ 个块，得到状态 $(m_i^{\text{old}}, \ell_i^{\text{old}}, O_i^{\text{old}})$。当第 $j$ 个块 $(K_j, V_j)$ 载入 SRAM 后，执行以下精确单遍更新：

1. 计算当前分块局部分数（含缩放因子 $1/\sqrt{d}$ 与可选因果掩码）：
   $$S_{ij} = \frac{1}{\sqrt{d}}\, Q_i K_j^\top \in \mathbb{R}^{B_r \times B_c}$$
2. 计算当前分块的局部行统计量：
   $$m_{ij} = \text{rowmax}(S_{ij}) \in \mathbb{R}^{B_r}, \qquad \tilde{P}_{ij} = \exp(S_{ij} - m_{ij}) \in \mathbb{R}^{B_r \times B_c}, \qquad \tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij}) \in \mathbb{R}^{B_r}$$
3. 合并全局最大值与指数和（对历史分母乘以校正因子 $e^{m_i^{\text{old}} - m_i^{\text{new}}}$）：
   $$m_i^{\text{new}} = \max\!\left(m_i^{\text{old}},\, m_{ij}\right), \qquad \ell_i^{\text{new}} = e^{m_i^{\text{old}} - m_i^{\text{new}}} \ell_i^{\text{old}} + e^{m_{ij} - m_i^{\text{new}}} \tilde{\ell}_{ij}$$
4. 对历史输出累加器 $O_i^{\text{old}}$ 进行同步重缩放，并叠加当前块的贡献：
   $$O_i^{\text{new}} = \operatorname{diag}(\ell_i^{\text{new}})^{-1} \left( \operatorname{diag}(\ell_i^{\text{old}})\, e^{m_i^{\text{old}} - m_i^{\text{new}}}\, O_i^{\text{old}} + e^{m_{ij} - m_i^{\text{new}}}\, \tilde{P}_{ij} V_j \right)$$

该递推保证了即使只按块单遍扫描 $K, V$，最终循环结束时的 $O_i$ 在实数域上与标准两遍全局 Softmax 注意力**完全恒等**。

#### (3) 反向传播重算（Backward Activation Recomputation）

在神经网络训练的前向阶段，如果为了反向传播求导而保存 $S$ 和 $P$，显存占用仍会回到 $O(N^2)$。FlashAttention 选择在 HBM 中**仅保存前向输出 $O \in \mathbb{R}^{N \times d}$ 以及对数和指数统计量 $L = m + \log \ell \in \mathbb{R}^{N}$**（即 Log-Sum-Exp，总空间仅为 $O(N)$），以及用于确定性重放 Dropout 掩码的伪随机数种子（PRNG Seed）。

在反向传播（Backward Pass）输入梯度 $dO \in \mathbb{R}^{N \times d}$ 时，FlashAttention 按同样的 SRAM 分块方式载入 $(Q_i, K_j, V_j, O_i, dO_i, L_i)$，在片上 SRAM 内**重新计算** $S_{ij} = Q_i K_j^\top / \sqrt{d}$ 与归一化概率 $P_{ij} = \exp(S_{ij} - L_i)$（无需再做 $\max$ 或 $\sum \exp$ 归约，因为 $L_i$ 已包含完整的全局归一化分母），随后直接计算局部梯度并更新 HBM 中的 $dQ_i, dK_j, dV_j$：

$$dV_j \mathrel{+}= P_{ij}^\top dO_i, \qquad dP_{ij} = dO_i V_j^\top$$

$$D_i = \text{rowsum}(dO_i \odot O_i), \qquad dS_{ij} = P_{ij} \odot \left(dP_{ij} - D_i\right)$$

$$dQ_i \mathrel{+}= \frac{1}{\sqrt{d}}\, dS_{ij} K_j, \qquad dK_j \mathrel{+}= \frac{1}{\sqrt{d}}\, dS_{ij}^\top Q_i$$

这里蕴含了极强的系统权衡直觉：尽管反向重算 $S_{ij}, P_{ij}$ 增加了额外的 Tensor Core 浮点计算量（FLOPs），但由于彻底消除了 $O(N^2)$ 矩阵在 HBM 与 SRAM 之间的往返搬运，整体**墙钟执行时间反而大幅缩短**，同时激活显存从 $O(N^2)$ 降至 $O(N)$。

### 3. HBM IO 复杂度证明与最优性下界

**定理（FlashAttention IO 复杂度）**：设序列长度为 $N$、头维度为 $d$、片上 SRAM 容量为 $M$（以元素数量计，满足 $M \ge 4d$）。标准注意力需要 $\Theta(Nd + N^2)$ 次 HBM 读写；而 FlashAttention 仅需：

$$\text{IO}_{\text{FA}} = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

**证明概要**：
- 外层循环共执行 $T_c = \lceil N / B_c \rceil$ 次迭代。在整个外层循环过程中，$K, V \in \mathbb{R}^{N \times d}$ 的每一块只被从 HBM 读入 SRAM 一次，因此读取 $K, V$ 的总 HBM 访存量为 $2 N d = \Theta(Nd)$。
- 在每一次外层迭代内部，内层循环遍历全部 $T_r = \lceil N / B_r \rceil$ 个 $Q_i$ 块，读取 $Q_i$ 并读写 $O_i$（以及极小的 $m_i, \ell_i$），每次外层迭代对 $Q, O$ 的总 HBM 访存量为 $\Theta(Nd)$。
- 合计总 HBM 访存量为 $\Theta\!\left(Nd + T_c \cdot Nd\right) = \Theta\!\left(\frac{N}{B_c} \cdot Nd\right)$。代入分块参数 $B_c = \Theta\!\left(\frac{M}{d}\right)$，即得：

$$\text{IO}_{\text{FA}} = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$

当典型配置取 $d = 64$、$M = 100\text{ KB}$（约 $5 \times 10^4$ 个 FP16 元素）时，$d^2 / M \approx 4096 / 50000 \approx 0.08 \ll 1$，这意味着 FlashAttention 的 HBM 访存量较标准注意力的 $\Theta(N^2)$ 减少了一个数量级以上。论文进一步利用**红蓝鹅卵石游戏（Red-Blue Pebble Game）**建模两级存储体系，证明对于任意在 SRAM 中完成精确注意力的算法，当 $M \in [\Omega(d^2), O(Nd)]$ 时，$\Omega(N^2 d^2 / M)$ 是不可逾越的 HBM IO 信息论下界——即 **FlashAttention 在渐近意义上达到 IO 最优**。

### 4. Block-Sparse FlashAttention 与实测收益

基于分块框架，论文自然扩展出 **Block-Sparse FlashAttention**：给定预先定义的块级稀疏掩码矩阵 $\tilde{M} \in \{0, 1\}^{T_r \times T_c}$（非零块占比为 $s \in (0, 1]$），内核只需在内层/外层循环中直接跳过 $\tilde{M}_{ij} = 0$ 的零块，即可将 HBM IO 复杂度按稀疏度线性缩减至：

$$\text{IO}_{\text{BlockSparse-FA}} = \Theta\!\left(s \cdot \frac{N^2 d^2}{M}\right)$$

这使得 Block-Sparse FlashAttention 成为当时唯一在长序列上真正超越所有稠密与近似基线的稀疏注意力实现（例如在 $s = 10\%$ 时较稠密注意力实现数倍真实端到端加速）。

**关键实测成果（NeurIPS 2022）**：
- **BERT-large（序列长 512）**：相比 MLPerf 1.1 训练速度世界纪录取得 **15%** 的端到端墙钟时间加速；
- **GPT-2（序列长 1K）**：较 HuggingFace / Megatron-LM 基线实现 **3×** 端到端训练加速，同时支持更长上下文后困惑度（Perplexity）改善 **0.7**；
- **Long-Range Arena（LRA，序列长 1K–4K）**：取得 **2.4×** 加速；长文档分类任务准确率提升 **6.4 个百分点**；
- **极限长上下文突破**：首次使标准 Transformer 架构在 **Path-X（16K 序列，61.4% 准确率）** 与 **Path-256（64K 序列，63.1% 准确率）** 挑战中突破随机猜测门槛。

**工程演进遗留问题（通向 FA2 / FlashInfer / FA3）**：
1. FA1 采用外层循环 $K, V$、内层循环 $Q$ 的调度顺序，导致每个 $K_j$ 步都必须把中间累加器 $O_i$ 写回 HBM 并在下一轮重新读入（后续 **FlashAttention-2** 反转循环顺序，改为外层遍历 $Q_i$、内层遍历 $K_j, V_j$，将 $O_i$ 全程常驻于片上寄存器，进一步将速度提升约 2×）；
2. 在自回归推理的 Decode 阶段（批内每请求 $N_q = 1$），仅沿 $Q$ 维度并行切分会导致大批 SM 闲置，必须沿 KV 序列维拆分并执行规约（即 Split-KV / FlashDecoding）；
3. 同步加载与计算模式在 Hopper（H100）及更新代架构上无法掩盖片上执行单元延迟。

---

## 必读二：FlashInfer — 面向 LLM 推理服务的统一可定制注意力引擎

**论文信息**：*FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*，Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang 等（MLSys 2025 Best Paper, [`arXiv:2501.01005`](https://arxiv.org/abs/2501.01005)）。

### 1. 生产级 LLM 服务面临的三重系统难题

FlashAttention 系列最初围绕规整的批量训练或静态形状推理张量设计；然而，进入 SGLang、vLLM、MLC-Engine（以及本课程的 **CS349D-MiniEngine**）等生产级在线推理服务引擎后，注意力算子面临三类与训练截然不同的结构性挑战：

1. **KV Cache 存储布局高度异构**：
   - **Ragged / Packed Prefill**：为消除不同长度提示词间的零填充浪费，整个批次的 Query/Key/Value 被拼接为一维紧凑扁平张量（以累积偏移 `qo_indptr` 界定边界）；
   - **Paged KV Cache（vLLM / MiniEngine）**：为消除物理显存碎片，KV Cache 被切分为固定页大小 $P$（Page Size，如 16 或 32 tokens）的离散物理页框，逻辑连续序列通过间接页表 `kv_indices` 映射到分散显存；
   - **前缀共享树（Radix Tree / SGLang）与多分支采样（SpecInfer / Parallel Generation）**：多个请求共享系统提示词、RAG 知识块或投机验证树祖先节点，若分别复制或重复读取同一物理页，将浪费海量 HBM 容量与访存带宽；
   - **混合批处理（Chunked Prefill + Decode）**：同一迭代内既有 $q > 1$ 的预填充请求，又有 $q = 1$ 的解码请求。为每一种布局组合手写独立 CUDA 内核会导致工程复杂度与代码体积组合爆炸。
2. **极度变长序列造成的 SM 负载失衡（Wave Quantization & Straggler）**：
   同一批次内可能同时包含 64 token 的短对话和 64K token 的长文档。如果按照“每个请求分配固定数量 Thread Block（CTA）”的朴素方式调度，处理短请求的 SM 会迅速完工并空转，少数处理超长 KV 的 SM 成为拖尾瓶颈（Straggler），造成严重的计算浪涌（Wave Quantization）与尾延迟劣化。
3. **动态调度与 CUDA Graph 静态图约束的根本冲突**：
   在 Decode 阶段，内核单次执行极快，Python 与 CUDA Launch 开销占比极高，因此服务引擎必须依赖 **CUDA Graph** 固化前向计算图。但 CUDA Graph 要求每次重放（Replay）时的 **Grid 维度、Kernel 函数指针与输入缓冲区显存地址完全不变**，这与连续批处理（Continuous Batching）每步都在变化的序列长度、页表数量和 Split-KV 切分方案存在直接冲突。

### 2. 核心架构机制

#### (1) 统一 Block-Sparse Row（BSR）表达与可组合格式

FlashInfer 的核心抽象洞察在于：**Paged KV Cache、Ragged Tensor、因果掩码、滑动窗口掩码、投机解码树掩码乃至 Radix Tree 共享前缀，在数学上全部可以统一表示为块稀疏行（Block-Sparse Row, BSR）格式的稀疏注意力矩阵**！

具体而言：
- 将整个批次的请求拼接为全局逻辑矩阵时，Query 维由 `qo_indptr` 切分，KV 维按物理页大小 $P$ 作为列块宽度（即 BSR 块宽为 $P$），而页表数组 `kv_indptr`（每请求累积页数）与 `kv_indices`（扁平物理页号列表）本身**天然就是标准的 CSR / BSR 行指针与列索引数组**（配合 `kv_last_page_len` 精确界定尾页有效 token 数）。
- **页内内存布局权衡（`NHD` vs `HND`）**：FlashInfer 支持 `(num_pages, page_size, num_kv_heads, head_dim)`（`NHD`）与 `(num_pages, num_kv_heads, page_size, head_dim)`（`HND`）两种页池布局。`NHD` 与现代模型前向线性投影输出形状天然对齐，写入 `append_paged_kv_cache` 极为高效；`HND` 则让同一头内多个连续 token 的向量在物理显存上连续排列，利于 Tensor Core 向量化加载。
- **可组合格式（Composable Formats）与 Cascade Attention**：面对多级共享前缀树（如系统提示词 → RAG 文档 → 用户多轮对话），FlashInfer 将复杂树状 KV 矩阵分解为**多个独立的 BSR 稀疏层级**。先让共享同一前缀节点的所有请求将 Query 打包为矩阵，对该共享 BSR 块执行一次高算术强度的类似 Prefill 的密集读取；再对各自的私有后缀 BSR 块执行独立扫描；最后利用 Log-Sum-Exp（LSE）结合律将多层输出精确归约，在零数据拷贝的前提下将共享前缀的 HBM 读取次数从 $B$ 次骤降至 **1 次**。

#### (2) `plan()` / `run()` 两阶段解耦与负载均衡持久化调度器

为同时实现“消除 SM 负载失衡”与“100% 兼容 CUDA Graph”，FlashInfer 首创了将**元数据规划（`plan()`）与算子执行（`run()`）彻底解耦**的两阶段编程模型：

1. **图外规划阶段（`plan()`）**：在每次模型前向传播开始前（覆盖模型全部 $L_{\text{layers}}$ 层，跨层摊销规划开销），CPU 侧仅执行一次轻量级 `plan()`：
   - 依据当前批次各请求的 $(q_{\text{len}}, kv_{\text{len}})$，启发式估算计算/访存工作量，对长 KV 请求自动实施 **Split-KV 切分**，将大任务拆解为粒度均匀的 Tile 工作单元；
   - 通过负载均衡装箱算法，把全部工作单元均匀映射到**数量恒定的持久化线程块（Persistent Thread Blocks / CTAs）**上（每个 CTA 内部循环消费分配给它的任务队列）；
   - 将切分后的块索引表、Split-KV 归约索引与工作队列偏移写入**预先分配的固定地址静态 GPU 缓冲区**。
2. **图内执行阶段（`run()`）**：在接下来的所有 Transformer 层中（无论在 Eager 模式还是已录制的 CUDA Graph 内），`wrapper.run(q, kv_pool)` 以**固定不变的 Grid/Block 维度**启动持久化内核，直接从上述静态缓冲区指针读取最新调度表并执行计算与可选的 Split-KV 跨 CTA LSE 合并。由于核函数启动参数和指针地址在重放期间零变化，FlashInfer 在动态变长、动态页表的在线服务场景下实现了 **100% CUDA Graph 兼容**。

#### (3) 可定制模板与按需 JIT 编译

现代模型变体层出不穷（GQA 组比 $G = H_q / H_{kv}$、RoPE 旋转位置编码融合、ALiBi 线性偏置、Gemma-2 Logit Soft-Capping `tanh` 截断、Sliding Window 局部窗口、FP8/INT4 KV Cache 实时反量化、自定义任意树形/文档掩码等）。如果把所有正交特性组合全部预编译进静态二进制包（Ahead-of-Time, AOT），会导致 `.so` 体积膨胀至数 GB 且编译耗时数小时。

FlashInfer 将内核抽象为高度参数化的 **CUDA 模板（Composable Attention Templates）**：
- 用户可通过自定义函数子（Functor）在 Score 计算与 Softmax 之间注入算子变体（如 `LogitsTransform`、`MaskFunctor`）；
- 运行时仅针对当前服务实际用到的模型超参数与变体组合触发 **Just-In-Time（JIT）编译**并缓存二进制，既消除了通用分支判断开销，又将二进制分发体积控制在最小范围。

### 3. Cascade Attention 收益模型与 CS349D-MiniEngine Milestone 2 实战映射

**Cascade Attention 定量收益**：设并发批次中有 $B$ 个解码请求，共享长度为 $L_p$ 的公共前缀，各自拥有长度为 $L_s$ 的私有后缀；模型包含 $H_q$ 个查询头、$H_{kv}$ 个 KV 头（GQA 分组比 $G = H_q / H_{kv}$）、头维度 $d$、元素字节数 $b$。
- **独立 Paged Decode 基线**：每个请求独立读取完整 $(L_p + L_s)$ KV 序列，共享前缀被重复读取 $B$ 次（流量 $2 B L_p H_{kv} d b$），且每个 KV 头仅复用 $G$ 次，算术强度锁定在 $\text{AI}_{\text{base}} = \frac{2G}{b}$（例如 Qwen3-4B 取 $G=4, b=2 \implies 4\text{ FLOPs/Byte}$），彻底受限于显存带宽。
- **Cascade 两级分解 + 精确 LSE 归约**：
  - Level 1 将 $B$ 个请求的 Query 打包为矩阵 $Q \in \mathbb{R}^{(B\cdot G)\times d}$，对共享前缀 $(K_p, V_p)$ **仅读取一次**，输出 $(O^{(1)}, m^{(1)}, \ell^{(1)})$，算术强度跃升 $B$ 倍至 $\frac{2BG}{b}$；
  - Level 2 各请求独立扫描各自私有后缀 $(K_{s,r}, V_{s,r})$，输出 $(O^{(2)}, m^{(2)}, \ell^{(2)})$；
  - 利用 Log-Sum-Exp 结合律合并：
    $$m = \max\!\left(m^{(1)}, m^{(2)}\right), \qquad O = \frac{e^{m^{(1)} - m}\ell^{(1)} O^{(1)} + e^{m^{(2)} - m}\ell^{(2)} O^{(2)}}{e^{m^{(1)} - m}\ell^{(1)} + e^{m^{(2)} - m}\ell^{(2)}}$$
  总 HBM 读流量缩减倍率为 $\frac{B(L_p + L_s)}{L_p + B L_s}$。当 $B = 64, L_p = 8192, L_s = 512$ 时，HBM 读取量锐减 **13.6×**，共享前缀计算从 Memory-Bound 成功推入 Compute-Bound。

**实测端到端成绩（MLSys 2025）**：
- 相比编译器生成的注意力后端，将 Token 间延迟（ITL）降低 **29–69%**；
- 在长上下文推理基准上实现 **28–30%** 的延迟缩减；
- 在并行生成 / 多分支采样工作负载上取得 **13–17%** 端到端加速；现已成为 **SGLang、vLLM V1 与 MLC-Engine** 的核心注意力引擎。

**CS349D-MiniEngine Milestone 2 代码直连（`miniengine/engine.py` & `model.py`）**：
在课程实验仓库 `upstream-miniengine` 中，PagedAttention 默认后端即采用 FlashInfer（`--attention-backend flashinfer`）：
- **引擎初始化**：`PagedEngine.__init__` 预分配共享工作区（默认 `flashinfer_workspace_mb=128`），创建 `flashinfer.BatchPrefillWithPagedKVCacheWrapper` 与 `BatchDecodeWithPagedKVCacheWrapper`；若启用 `--cuda-graph`，则为每个批大小桶（如 `1, 2, 4, 8, 16, 32`）构建带 `use_cuda_graph=True` 的专用 Wrapper 与静态元数据缓冲区（`kv_indptr`、`kv_indices`、`kv_last_page_len`、`positions`、`batch_indices`）。
- **每步规划与执行**：`_fi_kwargs_prefill` 与 `_fi_kwargs_decode` 在前向之前调用一次 `wrapper.plan(...)`（或 `_run_flashinfer` 在 CUDA Graph 重放前于图外调用 `wrapper.plan(...)` 更新静态缓冲区），并将封装好的 `FlashInferContext` 传入 `model(...)`；模型每层在完成 RoPE 后调用 `flashinfer.append_paged_kv_cache(..., kv_layout="NHD")` 将新token 写入物理页池，随即执行 `fi_ctx.wrapper.run(q_v, (k_pool, v_pool))` 完成所有 36 层计算。

---

## 选读一：FlashAttention-3 — 驾驭 Hopper `sm_90` 异步微架构与 FP8 低精度

**论文信息**：*FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*，Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani（NeurIPS 2024, [`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)）。

### 1. 性能诊断：为何 FA2 在 H100 上仅跑出 35% 算力？

虽然 FlashAttention-2 在 Ampere（A100）上接近硬件上限，但将其直接移植到 NVIDIA Hopper（H100, `sm_90`）时，FP16 Tensor Core 实测利用率仅约为 **35%**（约 350 TFLOPS / 989 TFLOPS 峰值）。核心根因在于**同步编程模型与 Hopper 异步硬件特性的失配**：

1. **Warp 级同步指令阻塞**：传统 CUDA 线程块内所有 Warp 同步执行“加载数据 $\to$ `mma` 矩阵乘 $\to$ Softmax 指数规约”，不仅同步内存搬运（`cp.async`）无法完全隐藏长延迟，而且在计算非矩阵乘的 Softmax（依赖低吞吐的特殊功能单元 SFU `exp2` 与共享内存归约）期间，高算力的 Tensor Core 只能彻底停转等待（Bubble）；
2. **新硬件原语闲置**：Hopper 引入了硬件级异步张量内存加速器 **TMA（Tensor Memory Accelerator）** 与以 128 线程（4 个 Warp）为单位协同发射的异步矩阵乘指令 **WGMMA（Warpgroup MMA）**，传统同步循环未能释放二者的并发潜力。

### 2. 三大核心优化技术

#### (1) Warp 专业化（Warp Specialization）与 TMA/WGMMA 异步解耦

FlashAttention-3 将单个线程块（CTA）内的 Warpgroup 划分为职责截然不同的两类角色：
- **Producer Warpgroup（生产者）**：仅负责地址计算与发射异步 **TMA** 描述符，将下一批 $K_j, V_j$ 分块从 HBM 异步流式预取至共享内存（SMEM）的**多级环形缓冲区（Circular Buffer）**，通过异步事务屏障（`mbarrier`）通知消费者。由于不参与矩阵乘与 Softmax 计算，Producer 几乎不需要寄存器，可通过 `setmaxnreg` 指令将节省出的海量寄存器配额动态让渡给 Consumer。
- **Consumer Warpgroup（消费者）**：获得更多寄存器以支持更大的分块与双缓冲累加器，专门异步发射 **WGMMA** 指令直接在 SMEM 与寄存器间执行 $QK^\top$ 与 $PV$ 矩阵乘，彻底重叠数据搬运延迟与算术执行。

#### (2) Inter-Warpgroup Ping-Pong 交错调度

为了消除单个 Warpgroup 在执行 Softmax 时 Tensor Core 出现算力气泡，FA3 在同一 CTA 内启用两个 Consumer Warpgroup（WG0 与 WG1），通过轻量级命名屏障（Named Barriers）强制二者**错相交替（Ping-Pong）**进入硬件单元：
- 当 **WG0** 占用 **Tensor Core** 执行 $Q_0 K_j^\top$ 与 $P_0 V_j$ 的 `WGMMA` 突击计算时，**WG1** 正处于 **SFU / 标量单元** 执行前一轮分块的在线 `exp2` 与行最大值/行和规约；
- 下一相位二者角色互换：WG1 接管 Tensor Core，WG0 退居 SFU 计算 Softmax。

这种任务级流水线交错还允许在块内继续叠加精细的 **Intra-Warpgroup WGMMA-Softmax 重叠**（利用多级寄存器缓冲让上一组 $V$ 的 GEMM 与下一组 $S$ 的 Softmax 并行），大幅推高 Hopper Tensor Core 占空比。

#### (3) FP8 块量化与非相干处理（Block Quantization & Incoherent Processing）

Hopper 提供了高达 ~2 PFLOPS 理论峰值的 **FP8（E4M3）** Tensor Core，但注意力激活 $Q, K, V$ 往往包含剧烈的通道级离群值（Outliers），而 E4M3 仅有 3 位尾数与极窄的动态范围，直接对整个张量做单一尺度量化（Per-Tensor Quantization）会导致灾难性精度损失。FA3 结合两项机制解决 FP8 精度难题：
1. **分块量化（Block Quantization）**：在 SRAM 分块加载边界上，按每个 $(B_r \times d)$ 或 $(B_c \times d)$ 子块独立计算局部缩放因子（Scale），将量化误差局域化，避免远处极大值拉垮当前块的量化精度。
2. **非相干处理（Incoherent Processing / Hadamard 变换）**：在量化为 FP8 前，先对 $Q, K$ 右乘一个随机正交矩阵（实践中采用高效可分解的随机符号翻转 + 快速 **Walsh-Hadamard 变换**矩阵 $H$，满足 $H H^\top = I$）：
   $$Q' = Q H, \qquad K' = K H \implies Q' K'^\top = Q (H H^\top) K^\top = Q K^\top$$
   正交变换严格保持内积不变，却能将集中在少数特征维度上的**尖锐离群值能量均匀扩散到所有 $d$ 个维度上**，使分块内元素分布接近高斯同分布，从而极大压低 FP8 截断误差。

### 3. H100 实测性能

在 NVIDIA H100 SXM5（FP16 峰值 ~989 TFLOPS，FP8 峰值 ~1979 TFLOPS）上：
- **FP16**：相比 FlashAttention-2 实现 **1.5–2.0×** 加速，实测算力高达 **740 TFLOPS（75% 硬件峰值利用率）**；
- **FP8**：实测算力逼近 **1.2 PFLOPS（1,200 TFLOPS）**；
- **数值保真度**：结合块量化与 Hadamard 非相干处理，FP8 FlashAttention-3 的数值误差相比基线 FP8 注意力**降低了 2.6×**。

---

## 选读二：FlashAttention-4 — 面向 Blackwell 非对称硬件缩放的算法-内核协同设计

**论文信息**：*FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*，Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar（March 2026, [`arXiv:2603.05451`](https://arxiv.org/abs/2603.05451)）。

### 1. Blackwell (`sm_100`) 的核心挑战：非对称硬件缩放

当算力基础设施从 Hopper（H100）升级至 **NVIDIA Blackwell（B200 / GB200, `sm_100`）** 时，GPU 微架构首次出现了剧烈的**非对称硬件缩放（Asymmetric Hardware Scaling）**：
- **BF16/FP16 Tensor Core 吞吐翻倍**：单 SM 的 Tensor Core 算力从 Hopper 的 `4,096 FLOPs/cycle` 跃升至 Blackwell 的 `8,192 FLOPs/cycle`（整卡 BF16 稠密峰值达到约 **2.25 PFLOPS**）；
- **非矩阵单元几乎零增长**：然而，负责计算 Softmax 指数的特殊功能单元 **SFU（`MUFU.EX2`，每 SM 仍约 16 ops/cycle）**、Shared Memory（SMEM）带宽以及通用标量 ALU 吞吐并未按同等比例翻倍，甚至基本保持不变。

这一硬件比例突变直接击穿了 FlashAttention-3 的核心前提：在 Hopper 上（以 $d = 128$ 为例），单个分块的 `exp2` 耗时仅占 Tensor Core 矩阵乘窗口的 **50%**，因此 Ping-Pong 调度可以轻松将 Softmax 完全隐藏在 WGMMA 之后；而在 Blackwell B200 上，$t_{\text{SFU}} / t_{\text{TC}}$ 在 $d=128$ 时直接达到 **100%**，而在 $d=64$ 时更是飙升至 **200%**——**SFU 指数运算反超 Tensor Core，成为绝对的片上算力瓶颈！**

### 2. 四大协同创新技术

为化解 Blackwell 的非对称硬件缩放困局，FlashAttention-4 从微架构流水线、数值算法与编译基础设施三个层面进行了彻底重构：

#### (1) 全异步 `tcgen05`（UMMA）流水线与超大 Tile 尺寸

Blackwell 引入了第五代 Tensor Core 指令 `tcgen05.mma`（简称 **UMMA**），其执行模型较 Hopper 的 `wgmma` 更加彻底异步化——仅需单线程（Single-Thread）发射指令并由硬件专用状态机全权驱动，不强制绑定整个 Warpgroup 的同步停顿。FA4 基于此重构了全异步多级流水线，并结合更高容量的片上存储扩大分块尺寸（Tile Size，如 $B_r, B_c$ 进一步放大），有效摊销指令发射与控制流开销。

#### (2) 软件仿真 FMA 多项式 `exp2` 与条件 Softmax 重缩放

既然硬件 SFU 已被彻底打满，而同一 SM 内的通用 FP32 FMA（融合乘加）单元在注意力内核中仍有大量空闲周期，FA4 采取了极具创造性的**“算术单元负载均衡”**：
1. **软件仿真多项式 `exp2`**：利用 $e^x = 2^{x \log_2 e}$，将缩放与基转换合并为 $y = x \cdot \frac{\log_2 e}{\sqrt{d}}$，随后将 $y$ 拆分为整数部分 $n = \lfloor y \rfloor$ 与小数部分 $f = y - n \in [0, 1)$：
   - 对小数部分 $f$ 在 **FP32 FMA 单元**上使用低阶极小极大（Minimax）多项式逼近 $2^f \approx p(f)$（例如 3 阶多项式仅需 3 条 `FFMA` 指令）；
   - 将整数部分 $n$ 直接通过整数位移与 IEEE-754 指数偏置加法拼接到浮点数的指数位中，完成 $2^y = 2^n \cdot 2^f$ 的精确重构。
   通过将一定比例的 `exp2` 计算从拥堵的 SFU 分流至富余的 FMA 单元，双路并行彻底消除了 SFU 队列拥塞。
2. **条件 Softmax 重缩放（Conditional Rescaling）**：标准 Online Softmax 在每载入一个 $K_j, V_j$ 块时，无论局部最大值 $m_{ij}$ 是否显著改变，都会无条件对累加器 $O_i$ 执行乘法重缩放 $O_i \leftarrow e^{m_i^{\text{old}} - m_i^{\text{new}}} O_i$，消耗大量 FMA 与寄存器带宽。FA4 观察到在真实注意力分布中，连续分块的最大值往往波动有限：仅当新局部最大值超出旧最大值达到预设阈值（即 $m_{ij} - m_i^{\text{old}} > \tau$）时才更新 $m_i$ 并触发 $O_i$ 重缩放；否则直接沿用旧的基准最大值 $m_i^{\text{old}}$ 计算 $\exp(S_{ij} - m_i^{\text{old}})$ 并累加（由于 $m_{ij} - m_i^{\text{old}} \le \tau$ 有界，指数不会上溢！），从而大幅削减非矩阵乘指令数并保证严格的数值误差上界。

#### (3) Blackwell TMEM 常驻与协同 2-CTA MMA 模式

Blackwell 为每个 SM 新增了独立的 256 KB 片上专用存储器 **TMEM（Tensor Memory）**，专门用于存放 `tcgen05` 的矩阵乘累加器。
- **TMEM 累加器常驻**：FA4 将 $S_{ij}$ 与 $O_i$ 的中间累加器直接驻留在 TMEM 中，既彻底解放了宝贵的通用寄存器文件（Register File），又大幅减少了原本经由 SMEM 中转产生的带宽争用。
- **协同 2-CTA MMA（2-CTA Cooperative Mode）**：Blackwell 允许同一个 Cluster 内相邻的两个 CTA 协同执行单条 `tcgen05` 指令，物理共享加载自各自 SMEM 的操作数分块（每个 CTA 仅需搬运一半的 $K/V$ 或 $Q$ 分块）。在注意力**反向传播**中，原本各个 CTA 对同一 $dQ$ 地址的全局显存 `atomicAdd` 竞争极为严重；利用 2-CTA 模式与跨 CTA 归约，FA4 显著压低了 SMEM 流量与全局显存原子加冲突。

#### (4) 基于纯 Python CuTe-DSL 的底层内核工程化

传统 FlashAttention-1/2/3 重度依赖 C++ / CUTLASS 模板元编程，导致编译单套内核常需数十分钟且调试周期漫长。FlashAttention-4 摒弃了笨重的 C++ 模板实例化，**完全采用嵌入 Python 的 CuTe-DSL（Domain-Specific Language）编写**：在保留对 TMEM、`tcgen05`、TMA 与寄存器布局的底层指令级控制力的同时，将内核编译速度提升了 **20–30×**，极大加速了面向 Blackwell 硬件的流水线迭代与定制化开发。

### 3. B200 实测性能

在 **NVIDIA B200（`sm_100`，BF16）** GPU 上，FlashAttention-4 取得如下突破性成绩：
- **峰值算力**：BF16 注意力实测算力最高达到 **1,613 TFLOPS（占 B200 理论峰值的 71% 利用率）**；
- **横向对比**：比高度优化的官方闭源库 **cuDNN 9.13 快 1.3×**，比编译器方案 **Triton 快 2.7×**；
- **工程敏捷度**：Python CuTe-DSL 相比传统 C++ 模板工程实现 **20–30×** 的编译提速。
