在 Stanford CS349D 的推理基础设施版图中，Lecture 10（FlashAttention 1–4 与 FlashInfer）把标准 $O(L^2)$ 稠密注意力在 GPU SRAM/TMEM 与 Tensor Core 上的执行效率推向物理天花板；而 **Lecture 11：Hybrid LLMs** 则直面一个更深层的系统命题——当上下文拉长到 128K–1M tokens、且 Agentic 多轮轨迹与长思维链（Long CoT）推理使计算与显存双重过载时，**改变序列建模的数学状态表示，会如何重塑整个推理引擎的显存账本、前缀缓存不变式与硬件访存路径？** 本精学指南将带你从第一性原理出发，穿透 **Standard GQA**、**DeepSeek MLA + DSA** 与 **Hybrid Attention+Mamba/DeltaNet（3:1 / 7:1）** 三大架构的数学本质，完整推导 SSM 不可切片性的严格证明与 Marconi 检查点优化理论，并通过架构级 ASCII 流水线图与三道定量实战题彻底掌握本讲精髓。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L11 选读基石 · Mamba 选择性状态机</div>
    <p>以输入依赖的 $\Delta_t, B_t, C_t$ 打破 LTI 限制，靠 SRAM 融合并行扫描将 Decode 状态压为常数 $O(1)$，但有损压缩引发长程精确召回短板。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L11 必读 1 · Marconi 混合前缀缓存</div>
    <p>SSM 状态原地覆写打破“逐 token 可切片性”；以命中分类学、复用预测与 <code>FLOPs/Byte</code> 效用准入驱逐，最高实现 34.4× 命中率跃升。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L11 必读 2 · DeepSeek-V3.2 DSA</div>
    <p>在 MLA 每 token 576 维共享潜向量之上叠加 FP8 ReLU Lightning Indexer 与 Top-$k$ 选择，保留可切片性的同时将主计算降至 $O(L \cdot k)$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">系统工程主线 · 状态形态决定系统边界</div>
    <p>从“每 token 字节数”到“前缀可否回滚”，把 GQA、MLA+DSA 与 3:1/7:1 Hybrid 放进同一套显存—算力—缓存坐标系中横向定标。</p>
  </div>
</div>

<div class="interactive-widget" data-widget="cs349d-attn-matrix"></div>

---

## <span class="step-badge">Step 1</span> 上下文与学习地图：两条击穿长上下文瓶颈的技术路线

在纯稠密 Transformer 中，推理系统同时承受着两堵物理墙：
1. **Prefill 二次算力墙（$O(L^2)$ Compute Wall）**：即便 FlashAttention-4 在 B200 上达到 1,613 TFLOPS（71% 峰值利用率），序列长度 $L$ 翻倍仍意味着注意力计算量翻 4 倍。在 128K 上下文下，注意力矩阵乘很快反超 FFN 成为 Prefill 延迟的绝对主导项。
2. **Decode 线性显存与带宽墙（$O(L)$ KV Capacity & Bandwidth Wall）**：自回归每生成一个 token，都要把前文所有 $L$ 个 token 的 Key 和 Value 从 HBM 搬进片上寄存器做一次点积，算术强度（Arithmetic Intensity）被锁死在极低的 GQA 分组比 $2G/b$ 上（典型值仅 4–16 FLOPs/Byte，远低于 H100 的 ~295 FLOPs/Byte 计算拐点）。

面对这一双重挤压，2025–2026 年的工业界与学术界分化出两条核心演进路径：

- **路线 A（状态压缩混合化：Hybrid Attention + Mamba/DeltaNet + Marconi）**：将大部分 Transformer 层替换为线性时间 SSM（如 Mamba）或线性注意力（如 Gated DeltaNet），仅保留 $1/4$（`3:1`）或 $1/8$（`7:1`）的全注意力层负责精确长程检索。代价是**破坏了 KV Cache 的无损追加与任意切片性质**，必须依赖 **Marconi** 这类混合检查点缓存引擎来挽救多轮/模板前缀复用。
- **路线 B（低秩投影 + 原生稀疏化：DeepSeek MLA + DSA）**：坚持全层注意力以保住无损记忆和 100% 逐 token 可切片前缀缓存，先利用 **MLA** 把单 token 显存压到 576 维共享潜向量，再叠加 FP8 **Lightning Indexer** 与细粒度 **Top-$k$** 选择器将主注意力计算降至 $O(L \cdot k)$、Decode 主读取封顶在 $O(k)$。

---

## <span class="step-badge">Step 2</span> 三大范式定量对比：Standard GQA vs DeepSeek MLA+DSA vs Hybrid (3:1 / 7:1)

为了在系统架构选型时做到心里有数，我们需要对三类架构建立统一的**每 Token 字节开销、检查点状态体积、Prefill 复杂度与 Decode 算术强度**数学账本。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 1 · 三大架构的每 Token 显存足迹与检查点容量方程</div>

设模型总层数为 $N_L$，使用高精度激活/KV 字节数 $b$（BF16 时 $b = 2\text{ B}$，FP8 时 $b = 1\text{ B}$），序列长度为 $L$，沿前缀共保存 $K$ 个状态检查点（$K \ge 1$，仅含请求自身末尾运行态时 $K=1$）。

**1. Standard GQA（标准分组查询注意力）**
每层包含 $H_{kv}$ 个 KV 头、头维度 $d_h$，所有 $N_L$ 层均存储完整 K 和 V 张量：

$$m_{\text{tok}}^{\text{GQA}} = N_L \cdot \big(2 H_{kv} d_h b\big), \qquad M_{\text{GQA}}(L) = L \cdot m_{\text{tok}}^{\text{GQA}}$$

以典型 64 层大模型（$N_L=64, H_q=64, H_{kv}=8, d_h=128$，BF16 $b=2$）为例：
- 单层单 token 占用 $2 \times 8 \times 128 \times 2 = 4{,}096\text{ B} = 4\text{ KB}$；
- 全模型单 token 占用 $m_{\text{tok}}^{\text{GQA}} = 64 \times 4\text{ KB} = \mathbf{256\text{ KB/tok}}$；
- 在 $L = 128\text{K}$ ($131{,}072$) 时，单条请求的 KV Cache 高达 **$32\text{ GB}$**。
- Decode 算术强度（GQA 组比 $G = H_q/H_{kv} = 8$）：$\text{AI}_{\text{GQA}} = \frac{4 H_q d_h}{2 H_{kv} d_h b} = \frac{2G}{b} = \mathbf{8\text{ FLOPs/Byte}}$。

**2. DeepSeek MLA + DSA（低秩潜向量 + 细粒度 FP8 索引）**
在 MLA 下，每层每个 token 仅缓存压缩 KV 潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（$d_c = 512$）与解耦 RoPE 键 $k_t^R \in \mathbb{R}^{d_h^R}$（$d_h^R = 64$），合计 **576 维**；开启 DSA 后，额外缓存紧凑的 FP8 索引键 $k_t^I \in \mathbb{R}^{d_I}$（$b_I = 1\text{ B}$，典型 $d_I = 128$）：

$$m_{\text{tok}}^{\text{MLA+DSA}} = N_L \cdot \Big((d_c + d_h^R)\, b + d_I \cdot b_I\Big), \qquad M_{\text{MLA+DSA}}(L) = L \cdot m_{\text{tok}}^{\text{MLA+DSA}}$$

代入 $N_L=64, d_c+d_h^R=576$（BF16 $b=2$）、$d_I=128$（FP8 $b_I=1$）：
- 单层单 token 仅占用 $576 \times 2 + 128 \times 1 = 1{,}280\text{ B} = 1.25\text{ KB}$（若潜向量也采用 FP8 存储则降至 $704\text{ B}$）；
- 全模型单 token 为 $64 \times 1.25\text{ KB} = \mathbf{80\text{ KB/tok}}$（比上述 GQA 再省 **3.2×**，比同规模 $H_{kv}=64$ MHA 省 **25.6×**）；
- **Decode 主注意力读取封顶**：主注意力仅读取 $k = 2048$ 个潜向量（$2048 \times 64 \times 1.125\text{ KB} \approx \mathbf{144\text{ MB/step}}$），而全序列仅扫描轻量 $k_s^I$（$128\text{K} \times 64 \times 128\text{ B} = 1\text{ GB}$）；更关键的是，**吸收后的 MQA 模式让全部 $H_q=128$ 个查询头共享同一份 576 维潜向量**，将 Sparse Gather 阶段的算术强度推升至 $\text{AI}_{\text{MLA}} \approx \frac{4 H_q d_{\text{eff}}}{2 \cdot 576 \cdot b} \gg \text{AI}_{\text{GQA}}$！

**3. Hybrid Attention + Mamba / Gated DeltaNet（3:1 与 7:1 混合比）**
设总层数 $N_L = N_A + N_M$，全注意力层占比 $r = N_A / N_L$（`3:1` 如 Qwen3-Next 时 $r = 1/4$；`7:1` 如 Jamba 时 $r = 1/8$）。每层 SSM/DeltaNet 不产生随 $L$ 增长的 token 级 KV，但每个检查点需保存固定尺寸的循环状态 $S_M$（Mamba 为 $D \cdot N \cdot b$ 状态矩阵 + 短卷积缓冲；DeltaNet 为 $H_v \cdot d_k \cdot d_v \cdot b$ 状态矩阵，典型值 $S_M \approx 512\text{ KB–}2\text{ MB/层}$）：

$$M_{\text{Hybrid}}(L, K) = L \cdot \underbrace{N_A s_A}_{\text{仅保留 } r \text{ 比例 KV}} + K \cdot \underbrace{N_M S_M}_{\text{离散循环检查点}}$$

以 $N_L=64$、$s_A = 4\text{ KB/tok/层}$、$S_M = 512\text{ KB/层}$ 为例：
- **3:1 混合（$N_A=16, N_M=48$）**：线性 KV 增长仅 $16 \times 4\text{ KB} = \mathbf{64\text{ KB/tok}}$；但**每份完整检查点**需 $48 \times 512\text{ KB} = \mathbf{24\text{ MB}}$（等价于 384 个 token 的注意力 KV！）。
- **7:1 混合（$N_A=8, N_M=56$）**：线性 KV 增长锐减至 $8 \times 4\text{ KB} = \mathbf{32\text{ KB/tok}}$（相比 GQA 缩减 **8×**）；但**每份完整检查点**高达 $56 \times 512\text{ KB} = \mathbf{28\text{ MB}}$（等价于 896 个 token 的注意力 KV！）。
</div>

下表汇总了三大架构在相同 64 层基线参数规模下的全维度系统特性对比：

| 对比维度 | Standard GQA（$H_{kv}=8$） | DeepSeek MLA + DSA（$k=2048$） | Hybrid 3:1（如 Qwen3-Next） | Hybrid 7:1（如 Jamba） |
| :--- | :--- | :--- | :--- | :--- |
| **每 Token 线性显存** | $256\text{ KB/tok}$ | $80\text{ KB/tok}$（BF16 KV + FP8 Idx） | $64\text{ KB/tok}$ | $32\text{ KB/tok}$ |
| **固定循环检查点体积** | $0$ | $0$ | $\sim 24\text{ MB / 检查点}$ | $\sim 28\text{ MB / 检查点}$ |
| **$L=128\text{K}$ 单请求总显存（$K=1$）** | $32.0\text{ GB}$ | $10.0\text{ GB}$ | $8.02\text{ GB}$ | $4.03\text{ GB}$ |
| **Prefill 核心计算复杂度** | $O(L^2)$ | 主计算 $O(L \cdot k)$ + 极小 $O(\alpha L^2)$ | $25\%\, O(L^2) + 75\%\, O(L)$ | $12.5\%\, O(L^2) + 87.5\%\, O(L)$ |
| **Decode 单步 HBM 读复杂度** | $O(L)$ | 主 KV $O(k)$ + 索引扫描 $O(L \cdot d_I)$ | $25\%\, O(L) + 75\%\, O(1)$ | $12.5\%\, O(L) + 87.5\%\, O(1)$ |
| **前缀缓存可切片性** | 100% 逐 token 可切片 | 100% 逐 token 可切片 | **SSM 层不可切片**（需 Marconi） | **SSM 层不可切片**（需 Marconi） |
| **精确 Needle / Copy 召回** | 无损精确 | 近乎无损（取决于 Top-$k$ 召回） | 靠 16 层全局注意力兜底 | 靠 8 层全局注意力兜底 |

---

## <span class="step-badge">Step 3</span> 深度证明与推导：SSM 状态不可切片性证明与 Marconi 最优检查点模型

### 3.1 严格证明：为什么 SSM 循环状态禁止任意前缀回滚与切片？

在纯 Transformer（或 MLA+DSA）中，第 $t$ 步前向写入的 $(K_t, V_t)$ 与之前位置互不干扰。对任意中间前缀长度 $t' < L$，前缀截断算子 $\Pi_{t'}$ 只是一个零计算量的内存切片操作：

$$K_{1:t'} = K_{1:L}[1:t'], \qquad V_{1:t'} = V_{1:L}[1:t']$$

而在 SSM/Mamba（以及 DeltaNet 等原地递推层）中，假设我们只保留了序列末尾 $L$ 处的最终隐状态 $h_L$，现在新请求在 $t' < L$ 处分叉，系统能否通过数学逆运算从 $h_L$ 恢复出 $h_{t'}$？答案是否定的，严格推导如下：

<div markdown="1" class="formula-card">
<div class="box-label">严格证明 · SSM 状态转移矩阵的不可逆奇异性与激活缺失壁垒</div>

将 Mamba 选择性递推 $h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$ 从 $t'$ 展开至 $L$：

$$h_L = \underbrace{\left(\prod_{j=t'+1}^{L} \bar{A}_j\right)}_{\Phi(L,\, t')} h_{t'} + \sum_{k=t'+1}^{L} \left(\prod_{j=k+1}^{L} \bar{A}_j\right) \bar{B}_k x_k$$

若想从 $h_L$ 反向求得 $h_{t'}$，必须先减去右侧的后缀激励和项，再左乘状态转移累积矩阵的逆 $\Phi(L, t')^{-1}$：

$$h_{t'} = \Phi(L, t')^{-1} \left[ h_L - \sum_{k=t'+1}^{L} \Phi(L, k) \bar{B}_k x_k \right]$$

这一逆向操作在物理与数值上被双重锁死：
1. **Hurwitz 稳定性导致的指数病态奇异性（Numerical Singularity）**：为保证系统能量有界，连续状态矩阵 $A$ 的特征值严格为负（实对角 $A_{ii} = -\lambda_i < 0$）。离散化后 $\bar{A}_j = \exp(-\Delta_j \lambda_i) \in (0, 1)$。只要中间序列 $[t'+1, L]$ 中存在任意一个触发“遗忘/切换门控”的 token（即较大步长 $\Delta_j$），对应通道的转移因子就会指数衰减：

   $$\prod_{j=t'+1}^{L} \bar{A}_{j,ii} = \exp\!\left(-\lambda_i \sum_{j=t'+1}^{L} \Delta_j\right) \xrightarrow{\sum \Delta_j \gg 1/\lambda_i} 0$$

   其矩阵条件数 $\kappa(\Phi)$ 呈指数爆炸。在有限精度浮点表示（BF16 机器精度 $\epsilon_{\text{mach}} \approx 2^{-7}$，FP16 为 $2^{-10}$）下，来自 $h_{t'}$ 的历史信号信息已被彻底淹没在舍入噪声之下（信息熵不可逆丢失），$\Phi(L, t')^{-1}$ 会把微小的浮点舍入误差指数放大为完全无意义的溢出噪声。
2. **中间层激活的不可得性（Missing Activations）**：计算 $\bar{A}_j(x_j)$、$\bar{B}_j(x_j)$ 以及卷积滑窗缓冲本身依赖于每一层的瞬时输入隐状态 $x_j$（$j \in [t'+1, L]$），而出于显存限制，所有中间层激活张量在原始 Prefill 结束后均已释放。

**结论（Q.E.D.）**：SSM 隐状态的推进是一个**数值有损的不可逆半群演化（Lossy Irreversible Semigroup Evolution）**。若不曾在该前缀位置显式物化检查点 $h_{t'}$，系统就无法通过切片或回滚得到 $h_{t'}$，只能回退至最近的前置检查点 $c_k < t'$ 重新前向递推 $(t' - c_k)$ 步。
</div>

<div class="callout" markdown="1">
**工程陷阱警示：盲目加密 SSM 检查点引发的“字节通胀与缓存抖动”**

初学 Hybrid LLM 推理部署的工程师常有一个直觉误区：“既然按 page（如每 16 tokens）保存 KV Cache，那顺手每 16 tokens 也存一份 Mamba 状态不就能恢复切片了吗？”

让我们算一笔显存账：在前文的 7:1 混合 64 层模型中，16 个 tokens 的全部 Attention KV 仅占 $16 \times 32\text{ KB} = \mathbf{512\text{ KB}}$，而仅仅**一份** Mamba 检查点就要占 **$28\text{ MB}$**——是 16 token KV 体积的 **56 倍**！每 16 token 存一个检查点会让等效每 token 显存从 $32\text{ KB}$ 暴涨至 $1.78\text{ MB/tok}$，比最原始的 MHA 还要大出一个数量级，瞬间触发 HBM 容量雪崩与高频 LRU 缓存抖动。这正是 Marconi 必须用数学优化控制检查点密度的根本原因。
</div>

### 3.2 Marconi 最优检查点间距与 `FLOPs saved per byte` 准入驱逐公式

Marconi 通过联合建模**期望重算算力惩罚**与**HBM 显存影子成本**，在数学上精确导出检查点的最佳放置密度与节点效用排序准则：

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 2 · Marconi 混合检查点最优间距 $K^*$ 与计算/显存比效用 $U(L)$</div>

**第一部分：均匀分叉假设下的最优检查点间距**
设一段长度为 $L$ 的共享前缀，单 token 全模型 Prefill 算力代价为 $c_{\text{tok}}$，单层 Attention 每 token KV 占用 $s_A$，单层 SSM 状态占用 $S_M$。若在长度 $L$ 上等距放置 $K$ 个检查点（间距 $\Delta = L / K$），总混合显存占用为：

$$M(L, K) = N_A s_A L + K \cdot N_M S_M$$

假设新请求以均匀概率在 $[0, L]$ 的任意位置 $p$ 发生分叉。按照 Marconi 的“次优回退命中”语义，SSM 必须回退到 $\lfloor p / \Delta \rfloor \Delta$，平均被迫重算的 token 数为 $\mathbb{E}[p \bmod \Delta] \approx \frac{\Delta}{2} = \frac{L}{2K}$。引入 HBM 显存容量的拉格朗日乘子 $\lambda > 0$（代表每字节 HBM 的算力等价影子价格），构造总代价函数 $J(K)$：

$$J(K) = c_{\text{tok}} \cdot \frac{L}{2K} + \lambda \cdot \big(N_A s_A L + K N_M S_M\big)$$

对 $K$ 求一阶导数并令其为零（二阶导 $\frac{c_{\text{tok}} L}{K^3} > 0$ 严格凸）：

$$\frac{dJ}{dK} = -\frac{c_{\text{tok}} L}{2K^2} + \lambda N_M S_M = 0 \implies K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}}$$

对应的理论最优检查点间距 $\Delta^*$ 为：

$$\Delta^* = \frac{L}{K^*} = \sqrt{\frac{2 \lambda L N_M S_M}{c_{\text{tok}}}}$$

**物理意义解读**：
- 最优检查点数 $K^*$ 与 $\sqrt{L}$ 成正比，而非线性 $O(L)$——前缀越长，间距 $\Delta^*$ 也应适当放宽，避免长序列占据过多检查点槽位；
- SSM 状态体积 $N_M S_M$ 越大或显存越紧缺（$\lambda$ 越高），$\Delta^*$ 越大（检查点越稀疏）。

**第二部分：真实非均匀流量下的 `FLOPs saved per byte` 准入与驱逐效用**
在实际生产流量中，分叉高度集中于语义边界（System Prompt 末尾、RAG 文档块边界、多轮对话结尾）。对于一个距离其最近前置父检查点跨度为 $\delta L = L - L_{\text{parent}}$ 的候选检查点，若未来被复用概率为 $P_{\text{reuse}}(L)$：
- **预期节省计算量**：$C_{\text{save}}(\delta L) = c_{\text{tok}} \cdot \delta L$；
- **边际新增显存足迹**：$M_{\text{delta}}(\delta L) = N_A s_A\,\delta L + N_M S_M$（若此前父节点到该处的 Attention KV 尚未计入或联合评估）；若仅评估额外保存该 SSM 检查点的边际价值（当 KV 页已存在时），分子节省重算跨度 $\delta L$，分母为固定 $N_M S_M$。

综合得到 Marconi 的核心**计算/显存比效用函数（Compute-to-Footprint Utility）**：

$$U(L) = \frac{P_{\text{reuse}}(L) \cdot c_{\text{tok}}\,\delta L}{N_A s_A\,\delta L + N_M S_M}$$

结合新近度（Recency）衰减权重，Marconi 为 Radix 树上每个节点 $n$ 计算统一驱逐优先级：

$$\text{Priority}(n) = \text{Recency}(n) + \gamma \cdot \underbrace{\frac{P_{\text{reuse}}(n) \cdot \text{FLOPs\_Saved}(n)}{\text{Footprint}(n)}}_{\text{FLOPs saved per byte}}$$

当 $\delta L \to 0$ 时，分母被常数 $N_M S_M$ 锁死，效用 $U(L) \propto \delta L$ 跌向零——**准入控制器直接拒绝微小跨度的碎片检查点**；当 HBM 告急触发淘汰时，**驱逐器优先剥离低效用叶子与过密中间检查点**（让分支优雅降级回退到祖先检查点），从而牢牢保住带来最高 `FLOPs saved per byte` 的高价值主干状态！
</div>

---

## <span class="step-badge">Step 4</span> 硬件级架构图解：Marconi Hybrid Radix Cache vs DeepSeek-V3.2 MLA+DSA

下面两张数据流与内存拓扑图，直观揭示了两条路线在推理服务执行期如何处理前缀缓存、访存控制与 Tensor Core 计算调度。

### 4.1 图解 A：Marconi 混合 Radix 检查点缓存与三级命中回退路径

```text
================================================================================
              Marconi Hybrid Radix Checkpoint Cache (Attention + SSM)
================================================================================

  [Root] ──(Tokens 1..2048: System Prompt)──▶ [Node A]  KV Pages: [P1..P128]
                                               │        SSM Ckpt:  ★ h_2048 (Saved!)
                                               │
            ┌──────────────────────────────────┴────────────────────────────────┐
            ▼ (Tokens 2049..4096: RAG Doc #1)                                   ▼ (New Req 分叉)
        [Node B]  KV Pages: [P129..P256]                                  Query Prefix = 2600 tokens
         │        SSM Ckpt:  ★ h_4096 (Saved!)                            (共享 1..2048 + RAG前552词)
         │
         ├──▶ 情况 1: 新请求前缀 p = 2048 (Exact Hit @ Node A)
         │      └─▶ 直接复用 KV[1..2048] + 加载 ★ h_2048 ──▶ 重算量 = 0 FLOPs!
         │
         ├──▶ 情况 2: 新请求前缀 p = 2600 (Suboptimal Rollback Hit: 2048 < p < 4096)
         │      ├─▶ 无法从 Node B 的 h_4096 回滚 (矩阵奇异 + 激活已丢)!
         │      └─▶ 回退至 Node A ★ h_2048 ──▶ 仅重算 SSM 区间 [2049..2600] (552 tokens)
         │
         └──▶ 情况 3: 新请求前缀 p = 300 < c_1 (Pre-Checkpoint Miss)
                └─▶ 无前置 SSM 检查点可用 ──▶ 从 Token 0 全量重算

  [Admission & Eviction Gate]:
    候选检查点 δL=64  (P=0.8) ──▶ FLOPs/Byte 过低 (被固定 28MB 状态稀释) ──▶ [REJECT / 优先驱逐]
    主干检查点 δL=2048(P=0.4) ──▶ FLOPs/Byte 极高 ──▶ [ADMIT & PIN in HBM]
================================================================================
```

### 4.2 图解 B：DeepSeek-V3.2 MLA + FP8 Lightning Indexer + Top-$k$ Gather 流水线

```text
================================================================================
          DeepSeek-V3.2 DSA (MLA 576-dim Latent + FP8 Lightning Indexer)
================================================================================

  HBM KV Pool (逐 Token 100% 可切片! 完美兼容 PagedAttention / RadixAttention)
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ Token s=1..L :  [ c_s^KV (512d) | k_s^R (64d) ] (576d Latent) + k_s^I (FP8)│
  └──────────────────────────┬──────────────────────────────┬─────────────────┘
                             │                              │
                             │ (2) Gather 仅 k=2048 个       │ (1) 全序列轻量扫描
                             │     高分历史 Token 潜向量      │     (FP8 极低带宽)
                             │                              ▼
  Current Token h_t ──▶ [Index Proj] ──▶ q_{t,j}^I, w_{t,j}^I (FP8 Tensor Core)
                             │                              │
                             │                              ▼
                             │              I_{t,s} = Σ_j w_{t,j}^I · ReLU(q_{t,j}^I · k_s^I)
                             │              (无 Softmax / 无 SFU exp2 竞争!)
                             │                              │
                             │                              ▼
                             │              [Top-k Selector] ──▶ 索引集 S_t (|S_t| = 2048)
                             │                              │
                             ▼                              ▼
                      [Sparse MLA Gather] ◀─────── 间址加载 {c_s^KV, k_s^R | s ∈ S_t}
                             │
                             ▼ (MQA 吸收模式: 1 份 576d 潜向量共享给全部 H_q=128 查询头!)
                   [Absorbed BF16 Tensor Core MMA] ──▶ 精确输出 u_t (复杂度 O(L·k))
================================================================================
```

<div class="callout" markdown="1">
**软硬件协同洞察：为什么 DSA 用 `FP8 + ReLU + MLA` 完美避开 Blackwell SFU 墙与随机访存碎片？**

把 Lecture 10 与 Lecture 11 串联起来，你会惊叹于 DeepSeek-V3.2 的架构直觉：
1. **规避 Blackwell SFU 瓶颈（联结 L10 FA4）**：在 B200 上 SFU `exp2` 吞吐相对翻倍的 Tensor Core 严重滞后。Lightning Indexer 要在全长 $L$ 上做全对打分，若用 Softmax 就会被 SFU 指数单元卡死；改用 `ReLU` 后，索引打分纯由 **FP8 Tensor Core + 轻量向量 ALU** 吞吐，完全不碰 SFU！
2. **消除细粒度稀疏访存碎片**：传统的 Token 级稀疏注意力在 GQA 下往往因每个 KV 头服务太少查询头，导致离散 Gather 变成低算术强度的带宽灾难。而 MLA 吸收态下，从 HBM 离散 Gather 出的每一个 576 维压缩槽位都能同时喂饱 **全部 128 个查询头**，把稀疏 Gather 后的核心矩阵乘稳稳拉回高效率 Compute-Bound 区间！
</div>

---

## <span class="step-badge">Step 5</span> 实战自测与定量推导练习（含完整解析）

{% details 练习 1：GQA vs DeepSeek MLA+DSA vs Hybrid (7:1 / 3:1) 全模型显存账本与解码带宽对比 %}
**题目**：考察一个 64 层（$N_L = 64$）的大语言模型在上下文长度 $L = 131{,}072$（128K）下运行自回归 Decode（Batch Size $= 1$，BF16 主计算 $b = 2\text{ B}$）：
- **配置 A（Standard GQA）**：$H_q = 64, H_{kv} = 8, d_h = 128$。
- **配置 B（DeepSeek MLA + DSA）**：每层每 token 存储 $576$ 维压缩 KV 潜向量（BF16）与 $d_I = 128$ 维 FP8 索引键（$b_I = 1\text{ B}$）；DSA 固定选取 `index_topk` $= 2048$。
- **配置 C（Hybrid 7:1 Attention+Mamba）**：$N_A = 8$ 层 GQA（同配置 A 参数），$N_M = 56$ 层 Mamba（每层循环状态快照 $S_M = 512\text{ KB}$），保存 $K = 4$ 个离散前缀检查点。

**问题**：
1. 分别计算三种配置在 $L = 128\text{K}$ 下的单请求总缓存显存占用（单位 GB，精确到小数点后两位）。
2. 在单步 Decode（$q=1$）中，忽略索引器 Top-$k$ 排序本身的极小寄存器开销，计算配置 A 与配置 B 从 HBM 读取历史上下文状态的总数据量（单位 GB 或 MB）以及配置 B 相对配置 A 的 HBM 读带宽缩减倍率。

**参考解答**：
1. **单请求总缓存显存占用**：
   - **配置 A（GQA）**：每 token 全模型占 $64 \times (2 \times 8 \times 128 \times 2) = 256\text{ KB/tok}$。
     $M_{\text{GQA}} = 131{,}072 \times 256\text{ KB} = 33{,}554{,}432\text{ KB} = \mathbf{32.00\text{ GB}}$。
   - **配置 B（MLA + DSA）**：每 token 全模型占 $64 \times (576 \times 2 + 128 \times 1) = 64 \times 1280\text{ B} = 80\text{ KB/tok}$。
     $M_{\text{MLA+DSA}} = 131{,}072 \times 80\text{ KB} = 10{,}485{,}760\text{ KB} = \mathbf{10.00\text{ GB}}$（其中 KV 潜向量占 $9.00\text{ GB}$，FP8 索引键占 $1.00\text{ GB}$）。
   - **配置 C（Hybrid 7:1, $K=4$）**：仅 $N_A=8$ 层存储 KV，每 token 占 $8 \times 4\text{ KB} = 32\text{ KB/tok}$；每份 Mamba 检查点占 $56 \times 512\text{ KB} = 28{,}672\text{ KB} = 28\text{ MB}$。
     $M_{\text{Hybrid}} = 131{,}072 \times 32\text{ KB} + 4 \times 28\text{ MB} = 4.00\text{ GB} + 0.109\text{ GB} \approx \mathbf{4.11\text{ GB}}$。
2. **单步 Decode HBM 读带宽对比**：
   - **配置 A（GQA）**：必须完整扫描全部 $128\text{K}$ 历史 KV，读取量 $= \mathbf{32.00\text{ GB/step}}$。
   - **配置 B（MLA + DSA）**：分为两步读取：
     - 索引器扫描全部 $128\text{K}$ 个 FP8 索引键 $k_s^I$：$131{,}072 \times 64 \times 128\text{ B} = 1.00\text{ GB}$；
     - 主 MLA 仅稀疏读取 $k = 2048$ 个 576 维 BF16 潜向量：$2048 \times 64 \times 1152\text{ B} = 144\text{ MB} \approx 0.141\text{ GB}$。
     - 单步 Decode 总 HBM 历史读取量 $= 1.00 + 0.141 = \mathbf{1.141\text{ GB/step}}$，相比 GQA 缩减了 **$32.00 / 1.141 \approx \mathbf{28.0\times}$**！
{% enddetails %}

{% details 练习 2：Marconi 混合检查点最优间距 $K^*$ 与 `FLOPs saved per byte` 准入驱逐决策 %}
**题目**：某 Hybrid 3:1 模型共有 32 层（$N_A = 8$ 层 Attention，$N_M = 24$ 层 DeltaNet/SSM）。已知单层 Attention 每 token KV 占用 $s_A = 4\text{ KB}$，单层循环状态快照占用 $S_M = 1\text{ MB}$。系统正在服务一条长 $L = 16{,}384$ tokens 的文档前缀。设单 token 全模型 Prefill 算力代价归一化为 $c_{\text{tok}} = 1\text{ unit/tok}$，当前 HBM 显存影子价格为 $\lambda = 2^{-10}\text{ unit/KB}$。

**问题**：
1. 求全模型单份 SSM 状态检查点占用大小 $N_M S_M$（MB），并利用 Marconi 理论公式计算最优检查点数 $K^*$ 与最优间距 $\Delta^*$。
2. 假设当前前缀树中存在两个候选可缓存节点：
   - 节点 X：距父检查点 $\delta L_X = 256$ tokens，预测复用概率 $P_{\text{reuse}}(X) = 0.9$；
   - 节点 Y：距父检查点 $\delta L_Y = 4096$ tokens，预测复用概率 $P_{\text{reuse}}(Y) = 0.45$。
   计算两者的 `FLOPs saved per byte` 效用值 $U(X)$ 与 $U(Y)$（单位 $\text{unit/MB}$）。当 HBM 空间仅够保留一个节点时，Marconi 应准入哪一个？

**参考解答**：
1. 全模型单份 SSM 检查点体积：
   $$N_M S_M = 24 \times 1\text{ MB} = \mathbf{24\text{ MB}} = 24{,}576\text{ KB}$$
   代入 Marconi 最优检查点数公式 $K^* = \sqrt{\frac{c_{\text{tok}} L}{2 \lambda N_M S_M}}$（其中 $\lambda N_M S_M = 2^{-10} \times 24{,}576 = 24\text{ units}$）：
   $$K^* = \sqrt{\frac{1 \times 16{,}384}{2 \times 24}} = \sqrt{341.33} \approx \mathbf{18.48}$$
   取整后约保存 **$18$ 个检查点**，对应的最优检查点间距为 $\Delta^* = \frac{16{,}384}{18} \approx \mathbf{910\text{ tokens}}$。
2. Attention 每 token 显存增量为 $N_A s_A = 8 \times 4\text{ KB} = 32\text{ KB/tok} = \frac{1}{32}\text{ MB/tok}$。代入效用公式 $U = \frac{P_{\text{reuse}} \cdot c_{\text{tok}} \delta L}{N_A s_A \delta L + N_M S_M}$（统一以 MB 为分母单位）：
   - **节点 X（$\delta L_X = 256, P = 0.9$）**：
     Attention 增量 $= 256 / 32 = 8\text{ MB}$，总边际显存 $= 8 + 24 = 32\text{ MB}$。
     $$U(X) = \frac{0.9 \times 256}{32} = \mathbf{7.20\text{ unit/MB}}$$
   - **节点 Y（$\delta L_Y = 4096, P = 0.45$）**：
     Attention 增量 $= 4096 / 32 = 128\text{ MB}$，总边际显存 $= 128 + 24 = 152\text{ MB}$。
     $$U(Y) = \frac{0.45 \times 4096}{152} \approx \mathbf{12.13\text{ unit/MB}}$$
   **决策**：尽管节点 X 复用概率高达 90%（是 Y 的两倍），但因跨度过短导致固定 24 MB 的 SSM 状态严重拉低了单位显存收益；节点 Y 的 `FLOPs saved per byte` 效用高出 **68.5%**，因此 Marconi 优先准入并保留节点 Y，拒绝或优先淘汰碎片检查点 X。
{% enddetails %}

{% details 练习 3：DeepSeek-V3.2 DSA 成本系数 $\alpha$、加速比与索引器 $O(L^2)$ 盈亏平衡点推导 %}
**题目**：在 DeepSeek-V3.2 的 DSA 模块中，主 MLA 注意力在吸收模式下的等效查询头数 $H_q = 128$，等效每头 QK/PV 维度和为 $D_{\text{main}} = 256$（以 BF16 计算）。FP8 Lightning Indexer 配置为 $H_I = 64$ 个索引头、维度 $d_I = 64$（FP8 相对于 BF16 的 Tensor Core 吞吐倍率 $\eta_{\text{FP8}} = 2$），Top-$k$ 固定为 $k = 2048$。

**问题**：
1. 推导并计算该配置下 Lightning Indexer 相对于稠密主注意力的等效计算成本系数 $\alpha$，并计算上下文长度 $L = 32{,}768$（32K）与 $L = 131{,}072$（128K）时核心注意力阶段的理论计算加速比。
2. 当上下文长度超过多少时，Lightning Indexer 自身的 $O(L^2)$ 计算耗时将会反超 $O(L \cdot k)$ 的稀疏主注意力耗时？此时理论最大加速比天花板是多少？

**参考解答**：
1. 依据因果注意力 Prefill 等效 BF16 FLOPs 模型，稠密主注意力为 $T_{\text{dense}}(L) \propto \frac{1}{2} L^2 H_q D_{\text{main}}$，而 DSA 为 $T_{\text{DSA}}(L) \propto \frac{1}{2} L^2 \frac{H_I d_I}{\eta_{\text{FP8}}} + L k H_q D_{\text{main}}$。成本系数 $\alpha$ 为：
   $$\alpha = \frac{H_I d_I}{\eta_{\text{FP8}} \cdot H_q D_{\text{main}}} = \frac{64 \times 64}{2 \times 128 \times 256} = \frac{4096}{65{,}536} = \frac{1}{16} = \mathbf{0.0625}$$
   加速比公式为 $\text{Speedup}(L) = \frac{1}{\alpha + 2k/L}$：
   - 当 $L = 32{,}768$（32K）时：$\frac{2k}{L} = \frac{4096}{32{,}768} = 0.125$，理论加速比 $= \frac{1}{0.0625 + 0.125} \approx \mathbf{5.33\times}$。
   - 当 $L = 131{,}072$（128K）时：$\frac{2k}{L} = \frac{4096}{131{,}072} = 0.03125$，理论加速比 $= \frac{1}{0.0625 + 0.03125} \approx \mathbf{10.67\times}$。
2. 索引器耗时反超稀疏主注意力的临界交叉长度 $L_{\text{cross}}$ 满足两项相等，即 $\alpha = \frac{2k}{L_{\text{cross}}}$：
   $$L_{\text{cross}} = \frac{2k}{\alpha} = \frac{4096}{0.0625} = \mathbf{65{,}536\text{ tokens (64K)}}$$
   （注：若进一步缩小索引维度或头数使 $\alpha = 1/32$，交叉点会推迟至 128K。）
   当 $L \to \infty$ 时，$\frac{2k}{L} \to 0$，加速比收敛于渐近天花板 $\frac{1}{\alpha} = \mathbf{16\times}$。这清晰地说明：虽然 DSA 在 128K 尺度下极度高效，但若向百万级上下文演进，仍需用分层块初筛消除索引器自身的 $O(L^2)$ 项。
{% enddetails %}

<div class="takeaway" markdown="1">
**Lecture 11 架构师心法总结**：没有任何一种序列状态表示能免费获得所有系统美德。**Mamba / Hybrid SSM** 用 $O(1)$ 原地覆写状态赢下了单步解码显存与吞吐，却迫使缓存系统必须如 **Marconi** 般引入“复用预测 + `FLOPs/Byte` 检查点效用管理”；**DeepSeek-V3.2** 则证明了另一条同样强大的正交路线——只要先用 **MLA** 把 KV 压缩为全头共享的 576 维潜向量，再辅以 **FP8 ReLU Lightning Indexer** 做细粒度 Top-$k$ 筛选，就能在不牺牲逐 token 可切片性与长程精确召回的前提下，把计算复杂度直接拉入 $O(L \cdot k)$ 区间。
</div>
