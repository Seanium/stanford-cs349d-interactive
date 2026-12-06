自回归大语言模型在 Decode 阶段受制于严格的串行数据依赖：每生成 $K$ 个 Token，必须串行执行 $K$ 次完整的目标模型前向传播，将数十至数百 GB 权重重复从 HBM 搬运至片上 SRAM，而每次仅计算单个 Token 的矩阵–向量乘（GEMV）。本精学指南覆盖 Stanford CS349D **Lecture 07: Speculative Decoding**（2026 春季，Mon Apr 20，Christos Kozyrakis 主讲；同期截止 Milestone 1，核心算法直接延伸至 **MiniEngine Milestone 4 Track 2**）的两篇必读论文——[Speculative Decoding](https://arxiv.org/abs/2211.17192)（Leviathan et al., ICML 2023）与 [SpecInfer](https://arxiv.org/abs/2305.09781)（Miao et al., ASPLOS 2024）——并延展至生产栈中的 **Medusa**、**EAGLE-3** 与 **DeepSeek Native MTP**，自底向上打通硬件屋顶线物理、无损采样证明、树并行验证、高并发加速崩塌边界与引擎落地不变量。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L7 · 硬件物理与算术强度重塑</div>
    <p>将低并发下算术强度仅 $1\text{ FLOP/Byte}$ 的单 Token GEMV，转化为小批量 GEMM 并行验证，用闲置 Tensor Core 换取 HBM 权重搬运倍减。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L7 · Modified Rejection Sampling 证明</div>
    <p>完整展开离散词表三情形恒等证明、期望产出 $\mathbb{E}[N]$、边际收益最优性判据 $\gamma^*$ 与算力放大倍数。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L7 · SpecInfer 词元树并行验证</div>
    <p>拆解 Boost-Tuned SSMs、深度 RoPE 索引、拓扑因果位掩码、逆向归纳树无损证明与离散 KV 紧凑重排。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L7 · Roofline 崩塌与 M4 实战</div>
    <p>推导高并发三段式验证膨胀系数 $\eta(B,\gamma)$ 与临界关闭点 $B_{\text{cutoff}}$，串联 EAGLE-3 / MTP 与 MiniEngine M4 Track 2。</p>
  </div>
</div>

---

## 1. 硬件第一性原理：为什么单请求 Decode 极度浪费算力？

在 CS349D 推理栈演进路径中，[Lecture 03](../lec03-serving-engines/)（PagedAttention / RadixAttention）、[Lecture 05](../lec05-batching/)（Continuous Batching）与 [Lecture 06](../lec06-disaggregation/)（Prefill-Decode 分离）主要解决高并发吞吐、显存碎片与阶段干扰问题。但当服务面向**低并发、强交互延迟敏感**负载（如实时 Coding Agent、语音交互或长思维链推理的单路会话）时，活跃批大小 $B$ 很小，端到端体验完全由单请求 **TPOT（Time-Per-Output-Token）** 决定。

从硬件 Roofline 模型定量审视标准自回归 Decode：设稠密 Transformer 目标模型总参数量为 $N$，权重采用 BF16/FP16 存储（每参数 $2\text{ Bytes}$），单 Token 全层 KV Cache 体积为 $c_{\text{kv}}$，当前上下文长度为 $S$。在 $B = 1$ 的单步前向中，所有线性层投影（QKV、O、FFN）执行矩阵–向量乘（GEMV）：

- **总计算量**：约 $2N\text{ FLOPs}$（线性层每参数一次乘加，加上相对较小的 $4 L S d$ 注意力点积）；
- **HBM 访存量**：必须完整读取 $2N\text{ Bytes}$ 模型权重与 $S c_{\text{kv}}$ 历史 KV Cache；
- **算术强度（Arithmetic Intensity）**：忽略较短上下文的 KV 读写时，线性层的算术强度恒为

$$I_{\text{decode}}(B = 1) \approx \frac{2N\text{ FLOPs}}{2N\text{ Bytes}} = 1\text{ FLOP/Byte}$$

对照现代 GPU 在 BF16 下的算力–带宽脊点（Ridge Point，$I_{\text{ridge}} = \text{Peak BF16 TFLOPS} / \text{HBM Bandwidth}$）：

| GPU 型号 | 峰值 BF16 算力 | HBM 带宽 | 理论脊点 $I_{\text{ridge}}$ | $B=1$ 算术强度占比 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM** | $989\text{ TFLOPS}$ | $3.35\text{ TB/s}$ | $\approx 295\text{ FLOPs/Byte}$ | $\approx 0.34\%$ |
| **NVIDIA L4**（CS349D 实验卡） | $121\text{ TFLOPS}$ | $0.30\text{ TB/s}$ | $\approx 403\text{ FLOPs/Byte}$ | $\approx 0.25\%$ |

$1\text{ FLOP/Byte}$ 与 $300\text{–}400\text{ FLOPs/Byte}$ 之间存在两个数量级的鸿沟——GPU 超过 **$99\%$ 的 Tensor Core 周期都在等待 HBM 权重搬运**。

<div class="intuition-box">
<div class="box-label">Hardware Principle · 超标量 CPU 投机执行与 LLM 投机解码的严格同构</div>

在乱序执行超标量处理器中，面对条件分支指令时，流水线不会停顿等待分支求值，而是由低延迟**分支预测器**推测后续指令流并并行发射；待分支条件解析完成后，预测命中则直接提交（Commit）寄存器状态，失误则冲刷（Flush）流水线并回滚微架构状态。

**投机解码**（Speculative Decoding）是这一硬件机制在 Transformer 推理上的严格同构映射：

1. **串行起草（Drafting $\leftrightarrow$ Branch Prediction）**：使用参数极小或仅由单层特征头构成的轻量级草稿机制 $M_q$，以极低 HBM 访存代价连续预测未来 $\gamma$ 个候选词元 $\tilde{x}_1, \dots, \tilde{x}_\gamma$。
2. **并行验证（Batched Verification $\leftrightarrow$ Speculative Issue）**：因果自注意力天然支持在单次前向中同时计算多个前缀位置的条件分布。目标模型 $M_p$ 将 $(x_t, \tilde{x}_1, \dots, \tilde{x}_\gamma)$ 打包为长度 $\gamma + 1$ 的序列块执行**一次前向传播**。只要单次处理的 Token 总数 $B(\gamma + 1)$ 未越过 GPU 脊点，权重仍只需从 HBM 读取一遍，并行验证 $\gamma + 1$ 个位置的延迟几乎与单步 Decode 相同。
3. **提交与回滚（Commit & Rollback $\leftrightarrow$ ROB Commit / Pipeline Flush）**：保留最长合法前缀，在首个拒绝位置通过残差分布重采样出正确词元，并精确回滚目标与草稿的无效 KV Cache。

</div>

---

## 2. 论文精读一：Speculative Decoding（Leviathan et al., ICML 2023）

**必读论文**：*Fast Inference from Transformers via Speculative Decoding*（Yaniv Leviathan, Matan Kalman, Yossi Matias — Google Research，ICML 2023，[`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)）。

### 2.1 双重核心洞察与 Algorithm 1 完整流程

Leviathan et al. 指出，无需重新训练或修改目标模型架构，即可直接加速任意现成自回归 Transformer。其立论建立在两项观测之上：

1. **困难任务中的易近似子任务**：即便在机器翻译、长文档摘要或代码补全等复杂任务中，输出序列仍包含大量句法衔接词、固定搭配与高确定性片段，参数量小一到两个数量级的近似模型（Draft Model）$M_q$ 足以在这些位置高度逼近目标模型 $M_p$ 的概率分布。
2. **Memory-Bound 区的零边际验证延迟**：在低并发下，目标模型单次前向读取一遍权重即可同时算出 $\gamma + 1$ 个位置的真实分布 $p_1, \dots, p_{\gamma+1}$，单步前向时间与仅计算 $1$ 个位置几乎一致。

设目标模型条件分布为 $p$、草稿模型条件分布为 $q$、每轮起草步数（Lookahead）为 $\gamma \in \mathbb{Z}^+$。在已确认前缀 $x_{\le t}$ 上，单轮投机解码步骤如下：

<div class="algorithm">

**Algorithm 1 · `SpeculativeDecodingStep`（单轮投机采样完整流程）**

**输入**：目标模型 $M_p$、草稿模型 $M_q$、已确认前缀 $x_{\le t}$、投机步数 $\gamma$。

1. **串行起草（Drafting）**：令 $\tilde{x}_0 = x_t$。对 $i = 1, \dots, \gamma$ 串行运行草稿模型：
   - 计算草稿分布 $q_i(x) \leftarrow M_q(x \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1})$；
   - 采样候选词元 $\tilde{x}_i \sim q_i(x)$ 并缓存完整分布 $q_i$。
2. **单次并行验证（Parallel Verification）**：将前缀末尾与 $\gamma$ 个候选词元拼接为长度 $\gamma + 1$ 的输入块 $(x_t, \tilde{x}_1, \dots, \tilde{x}_\gamma)$，执行**一次** $M_p$ 前向传播，并行产出 $\gamma + 1$ 个目标条件分布：
   $$p_i(x) \leftarrow M_p(x \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1}), \quad i = 1, 2, \dots, \gamma + 1$$
3. **顺序检验与修改拒绝采样（Modified Rejection Sampling）**：
   - 独立抽取均匀随机数 $r_1, \dots, r_\gamma \sim \text{Uniform}(0, 1)$；
   - 沿 $i = 1, \dots, \gamma$ 顺序检验：若 $q_i(\tilde{x}_i) > 0$ 且 $r_i \le \min\!\left(1, \dfrac{p_i(\tilde{x}_i)}{q_i(\tilde{x}_i)}\right)$，则**接受** $x_{t+i} \leftarrow \tilde{x}_i$；
   - 一旦在首个位置 $i = n \le \gamma$ 出现拒绝，立即丢弃后续所有草稿 $\tilde{x}_{n+1}, \dots, \tilde{x}_\gamma$，构造归一化残差分布：
     $$p'_n(x) = \text{norm}\bigl(\max(0,\, p_n(x) - q_n(x))\bigr)$$
     从中重采样替换词元 $x_{t+n} \sim p'_n(x)$ 并终止本轮检验。
4. **奖励词元（Bonus Token）**：若全部 $\gamma$ 个草稿均被接受（记 $n = \gamma + 1$），直接从目标模型已算出的第 $\gamma + 1$ 个分布中免费采样额外词元 $x_{t+\gamma+1} \sim p_{\gamma+1}(x)$。
5. **状态提交与 KV 回滚**：提交 $n \in [1, \gamma + 1]$ 个新确认词元 $x_{t+1}, \dots, x_{t+n}$，并将 $M_p$ 与 $M_q$ 的 KV Cache 长度截断回滚至 $t + n$。

</div>

**结构不变量**：无论草稿预测好坏，每执行一次目标模型前向**至少前进 $1$ 个有效 Token**（第 $1$ 位即拒绝时产出替换词元 $x_{t+1}$），**至多前进 $\gamma + 1$ 个有效 Token**（全部接受并附带 Bonus Token $x_{t+\gamma+1}$）。

---

### 2.2 定理 1：离散词表无损等价性的完整分步证明

如何保证引入草稿模型 $M_q$ 后，任意温度、Top-$k$ 或 Top-$p$ 采样下的生成分布与直接运行 $M_p$ 之间**零近似误差**？下面给出覆盖离散有限词表 $\mathcal{V}$ 及零概率边界 $q(x) = 0$ 的严格推导。

<div class="formula-card">
<div class="box-label">Theorem 1 · Modified Rejection Sampling 精确无损分布等价证明</div>

固定某一检验位置，设有限词表 $\mathcal{V}$ 上的目标分布为 $p(x)$、草稿分布为 $q(x)$，满足 $\sum_{x \in \mathcal{V}} p(x) = \sum_{x \in \mathcal{V}} q(x) = 1$。按如下规则输出随机变量 $X \in \mathcal{V}$：
1. 采样 $\tilde{x} \sim q$；
2. 若 $q(\tilde{x}) > 0$，以接受概率 $A(\tilde{x}) = \min\!\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$ 接受并输出 $X = \tilde{x}$；
3. 否则拒绝 $\tilde{x}$，从归一化残差分布 $p'(x) = \text{norm}\bigl(\max(0, p(x) - q(x))\bigr)$ 中采样并输出 $X$。

**求证**：对任意 $x \in \mathcal{V}$，恒有 $P(X = x) = p(x)$。

**第一步：推导单步总体接受率 $\beta$ 与总变差距离 $D_{\text{TV}}(p, q)$ 的恒等关系**

任何满足 $q(x') = 0$ 的词元都不会在第 1 步被抽中（贡献为 $0$）。对所有正支持集 $q(x') > 0$ 求全概率：

$$\beta = P(\text{accept}) = \sum_{x' \in \mathcal{V}:\, q(x') > 0} q(x') \min\!\left(1, \frac{p(x')}{q(x')}\right) = \sum_{x' \in \mathcal{V}:\, q(x') > 0} \min\bigl(q(x'), p(x')\bigr) = \sum_{x' \in \mathcal{V}} \min\bigl(p(x'), q(x')\bigr)$$

最后一个等号成立，因为当 $q(x') = 0$ 时 $\min(p(x'), 0) = 0$。代入实数恒等式 $\min(a, b) = \frac{a + b - |a - b|}{2}$ 及分布归一化条件：

$$\beta = \frac{1}{2}\sum_{x' \in \mathcal{V}} p(x') + \frac{1}{2}\sum_{x' \in \mathcal{V}} q(x') - \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')| = 1 - D_{\text{TV}}(p, q)$$

其中 $D_{\text{TV}}(p, q) = \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')|$ 为总变差距离（Total Variation Distance）。

- 若 $\beta = 1$，则 $D_{\text{TV}}(p, q) = 0 \implies p \equiv q$，算法以概率 $1$ 接受且永不进入残差重采样，结论平凡成立。
- 以下设 $\beta < 1$（即 $p \not\equiv q$）。

**第二步：证明残差质量归一化分母恰好等于拒绝概率 $1 - \beta$**

对任意非负实数 $a, b$ 恒有 $\max(0, a - b) = a - \min(a, b)$。对全词表 $\mathcal{V}$ 求和：

$$Z = \sum_{x' \in \mathcal{V}} \max\bigl(0, p(x') - q(x')\bigr) = \sum_{x' \in \mathcal{V}} p(x') - \sum_{x' \in \mathcal{V}} \min\bigl(p(x'), q(x')\bigr) = 1 - \beta > 0$$

因此归一化残差分布 $p'(x)$ 严格良定义，且具有封闭解析形式：

$$p'(x) = \frac{\max\bigl(0, p(x) - q(x)\bigr)}{1 - \beta}$$

**第三步：逐词元分三情形验证 $P(X = x) \equiv p(x)$**

对任意固定词元 $x \in \mathcal{V}$，事件 $\{X = x\}$ 分解为两个互斥分支：“草稿抽中 $x$ 且接受”与“草稿被拒绝后残差重采样命中 $x$”：

$$P(X = x) = P(\text{accept} \land \tilde{x} = x) + P(\text{reject}) \cdot p'(x)$$

由于 $P(\text{reject}) = 1 - \beta$，分三种完备情形检验：

- **情形 A（草稿高估：$p(x) \le q(x)$ 且 $q(x) > 0$）**：接受概率为 $p(x)/q(x) \le 1$，残差项 $\max(0, p(x) - q(x)) = 0 \implies p'(x) = 0$。故
  $$P(X = x) = q(x) \cdot \frac{p(x)}{q(x)} + (1 - \beta) \cdot 0 = p(x)$$
- **情形 B（草稿低估：$p(x) > q(x) > 0$）**：接受概率为 $1$，残差项 $p'(x) = \dfrac{p(x) - q(x)}{1 - \beta}$。故
  $$P(X = x) = q(x) \cdot 1 + (1 - \beta) \cdot \frac{p(x) - q(x)}{1 - \beta} = q(x) + p(x) - q(x) = p(x)$$
- **情形 C（草稿零概率：$q(x) = 0$）**：草稿抽中 $x$ 的概率为 $0$，全部概率质量由残差分布补回：$p'(x) = \dfrac{p(x)}{1 - \beta}$。故
  $$P(X = x) = 0 + (1 - \beta) \cdot \frac{p(x)}{1 - \beta} = p(x)$$

三种情形统一写成代数恒等式：$P(X = x) = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$。

**第四步：沿序列长度归纳至整条输出序列**

在单轮投机步中，位置 $i = 1$ 输出 $X_{t+1}$ 严格服从 $p_1(\cdot) = M_p(\cdot \mid x_{\le t})$。给定前 $i - 1$ 个均被接受的词元 $\tilde{x}_1, \dots, \tilde{x}_{i-1}$，进入位置 $i$ 的条件输出同样严格服从 $p_i(\cdot) = M_p(\cdot \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1})$；若前 $\gamma$ 个全接受，第 $\gamma + 1$ 个 Bonus Token 直接采样自 $p_{\gamma+1}$。由条件概率链式法则与数学归纳法，整条生成序列的联合概率分布与直接运行 $M_p$ **严格恒等**。$\blacksquare$

</div>

从概率质量守恒角度看，Modified Rejection Sampling 做的是精准的**过估削峰与欠估填谷**：凡是草稿过度自信的词元（$q(x) > p(x)$），按比例 $p(x)/q(x)$ 削去多余质量；被削去的总质量恰好为 $1 - \beta = D_{\text{TV}}(p, q)$，全部经由残差分布 $p'(x)$ 按缺口比例精确补回草稿低估的词元。

该证明适用于任意预先施加了温度缩放（Temperature）、Top-$k$ 或 Top-$p$ 截断后的归一化分布。特别地，在**贪心解码**（$T \to 0$）极限下，$p(x)$ 退化为在 $\arg\max p$ 处取 $1$ 的独热分布，规则简化为直接比对 $\tilde{x}_i \stackrel{?}{=} \arg\max p_i$，不等则确定性替换为 $\arg\max p_i$。

<div class="callout">

**工程注意 · GPU 浮点非结合性导致的偶发贪心分叉**

理论上贪心投机解码应与非投机基线严格**逐 Token 一致（Token-Identical）**。但在实际 GPU（FP16/BF16 Tensor Core）上，标准单步 Decode 执行的是 $M = 1$ 的 GEMV，而投机验证执行的是 $M = \gamma + 1$ 的小批量 GEMM，两者的矩阵分块累加顺序（Reduction Order）不同。由于 IEEE 754 浮点加法不满足结合律，当某步 Top-1 与 Top-2 的 logit 差值极小（例如 $< 10^{-3}$）时，微小的舍入差异可能偶发引发 `argmax` 翻转，一旦分叉，后续自回归序列将出现级联偏移。因此，工程验收（如 MiniEngine M4）除执行贪心 Token-Identity 烟雾测试外，还必须辅以随机采样 MMLU 精度校验（偏差 $\le \pm 1\text{ pp}$）。

</div>

---

### 2.3 期望产出、墙钟加速比、最优步数 $\gamma^*$ 判据与算力开销推导

令各位置期望接受率在条件独立同分布近似下均为 $\alpha = \mathbb{E}[\beta] \in (0, 1)$（实证中代码补全与摘要常达 $0.80\text{–}0.90$，开放对话约为 $0.55\text{–}0.75$）。定义**延迟成本系数** $c = \frac{T_{\text{draft}}}{T_{\text{target}}}$ 与**算力成本系数** $\hat{c} = \frac{\text{FLOPs}_{\text{draft}}}{\text{FLOPs}_{\text{target}}}$。

<div class="formula-card">
<div class="box-label">Derivations · 期望接受长度、净加速比、边际最优性条件与算力放大倍数</div>

**1. 单轮期望产出有效 Token 数 $\mathbb{E}[N]$**

设本轮接受的草稿数为 $N_{\text{draft}} \in \{0, 1, \dots, \gamma\}$，其服从截断几何分布：

$$P(N_{\text{draft}} = k) = \begin{cases} \alpha^k (1 - \alpha), & 0 \le k < \gamma \\ \alpha^\gamma, & k = \gamma \end{cases}$$

加上每轮必产出的 $1$ 个确认词元（首次拒绝替换词元或全接受 Bonus Token），总有效产出 $N = N_{\text{draft}} + 1$。利用非负整数随机变量的尾概率求和公式 $\mathbb{E}[N_{\text{draft}}] = \sum_{k=1}^{\gamma} P(N_{\text{draft}} \ge k)$（其中 $P(N_{\text{draft}} \ge k) = \alpha^k$ 表示前 $k$ 个草稿均被接受）：

$$\mathbb{E}[N] = 1 + \sum_{k=1}^{\gamma} \alpha^k = \sum_{k=0}^{\gamma} \alpha^k = \begin{cases} \dfrac{1 - \alpha^{\gamma+1}}{1 - \alpha}, & \alpha < 1 \\[8pt] \gamma + 1, & \alpha = 1 \end{cases}$$

可见当 $\alpha < 1$ 时，即使 $\gamma \to \infty$，单轮期望产出也受限于几何级数硬上限 $\dfrac{1}{1 - \alpha}$（例如 $\alpha = 0.80$ 时上限为 $5.0$ 个 Token）。

**2. 低并发墙钟加速比 $S(\gamma)$ 与加速充要条件**

在低并发 Memory-Bound 区间，$T_{\text{verify}}(\gamma) \approx T_{\text{target}}$。一轮“$\gamma$ 步串行起草 + $1$ 次目标并行验证”耗时 $(\gamma c + 1) T_{\text{target}}$，而标准解码生成 $\mathbb{E}[N]$ 个 Token 需耗时 $\mathbb{E}[N] \cdot T_{\text{target}}$。故净墙钟加速比为：

$$S(\gamma) = \frac{\mathbb{E}[N]}{\gamma c + 1} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)} \quad (\alpha < 1)$$

- **正加速充要条件 $\alpha > c$**：
  - 充分性：取 $\gamma = 1$，有 $S(1) = \dfrac{1 + \alpha}{1 + c} > 1 \iff \alpha > c$。
  - 必要性：若 $\alpha \le c$，则对任意 $\gamma \ge 1$ 有 $\sum_{k=1}^{\gamma} \alpha^k \le \gamma \alpha \le \gamma c$，从而 $\mathbb{E}[N] = 1 + \sum_{k=1}^{\gamma} \alpha^k \le 1 + \gamma c \implies S(\gamma) \le 1$，任何步数都不可能产生正加速。

**3. 严格单峰性与离散最优步数 $\gamma^*$ 的边际收益判据**

记 $E_\gamma = \mathbb{E}[N(\gamma)] = \sum_{k=0}^{\gamma} \alpha^k$。比较步数 $\gamma + 1$ 与 $\gamma$ 的加速比：

$$S(\gamma + 1) > S(\gamma) \iff \frac{E_\gamma + \alpha^{\gamma+1}}{(\gamma + 1)c + 1} > \frac{E_\gamma}{\gamma c + 1}$$

交叉相乘并展开消去 $E_\gamma(\gamma c + 1)$：

$$\alpha^{\gamma+1}(\gamma c + 1) > c E_\gamma \iff \underbrace{\frac{\alpha^{\gamma+1}}{c}}_{\text{第 }\gamma+1\text{ 步的边际加速}} > \underbrace{\frac{E_\gamma}{\gamma c + 1}}_{S(\gamma)\text{：当前平均加速}}$$

因为 $\alpha \in (0, 1)$，左侧边际加速 $\frac{\alpha^{\gamma+1}}{c}$ 随 $\gamma$ 严格指数衰减，而右侧 $S(\gamma)$ 在未达峰值前严格递增。因此 $S(\gamma)$ 在正整数集上**严格单峰**，最优步数 $\gamma^*$ 是满足 $\dfrac{\alpha^{\gamma+1}}{c} \le S(\gamma)$ 的最小正整数（即最后一步带来的边际收益刚好不再高于当前平均加速比）。

**4. 每 Token 算力消耗放大倍数（FLOPs Overhead Ratio）**

每轮投机执行 $\gamma$ 步草稿前向与 $\gamma + 1$ 个位置的目标验证，总算力为 $(\gamma \hat{c} + \gamma + 1)\,\text{FLOPs}_{\text{target}}$。摊薄到 $\mathbb{E}[N]$ 个有效输出 Token 后，相对标准解码的算力放大倍数为：

$$\text{FLOPs Overhead Ratio} = \frac{\gamma \hat{c} + \gamma + 1}{\mathbb{E}[N]} = \frac{(1 - \alpha)(\gamma \hat{c} + \gamma + 1)}{1 - \alpha^{\gamma+1}} > 1$$

例如当 $\alpha = 0.80, \gamma = 5, \hat{c} = 0.075$（如 0.6B 辅助 8B）时，每有效 Token 消耗的 FLOPs 放大至 $\frac{6.375}{3.689} \approx \mathbf{1.73\times}$。投机解码**从不减少总计算量**，其物理本质是用闲置算力换取延迟下降。

</div>

**原论文实证基准（T5-XXL 11B）**：Leviathan et al. 在 WMT 英德翻译（EnDe）与 CNN/DailyMail 摘要任务上，以 **T5-XXL（11B）** 为目标模型，直接采用现成的 **T5-Small（77M）**、**T5-Base（250M）**、**T5-Large（800M）** 作为免微调草稿模型。实测平均接受率 $\alpha \approx 0.60\text{–}0.85$，相比标准 T5X 实现取得了 **$2\times\text{–}3\times$** 的端到端墙钟加速，输出分布完全无损。

---

## 3. 交互实验室与高并发 Roofline 加速崩塌边界

### 3.1 动手调参：探索 $\alpha$、$\gamma$ 与 $c$ 的最优拐点

利用下方交互计算器，直接验证第 2.3 节推导的边际收益判据与临界门槛。建议依次执行三组对照实验：

1. **独立小模型 vs 轻量草稿头**：保持 $\alpha = 0.80$，先设 $c = 0.08$（对应独立 `Qwen3-0.6B` 辅助 `8B`），观察到 $\gamma^* = 6$（峰值加速 $2.67\times$）；再将 $c$ 压低至 $0.02$（对应 **EAGLE-3** 单层草稿头），观察最优步数右移至 $\gamma^* = 11$，净加速跃升至 **$3.82\times$**。
2. **过度起草惩罚（Over-Drafting）**：设 $\alpha = 0.60, c = 0.08$，将 $\gamma$ 从最优值 $3$（$1.75\times$）拖向 $12$，观察边际产出 $\alpha^{\gamma+1}$ 趋零而串行起草成本线性攀升，净加速跌回 $1.27\times$。
3. **盈亏死线验证（$\alpha \le c$）**：将 $c$ 拉至 $0.30$、$\alpha$ 降至 $0.30$，在任意 $\gamma > 1$ 下加速比标红跌破 $1.0\times$（$\gamma = 5$ 时仅 $0.57\times$）。

<div data-widget="cs349d-spec-lab"></div>

### 3.2 高并发 Roofline 失效边界：为什么大 Batch 下投机解码反向减速？

上面的解析式 $S(\gamma)$ 隐含了一个关键低并发假设：**并行验证 $\gamma + 1$ 个 Token 的耗时等于验证 $1$ 个 Token 的耗时**。然而在生产在线服务中，随着并发请求批大小 $B$ 增大，单次验证需要处理的有效 Token 总数 $M = B(\gamma + 1)$ 将率先撞上 GPU 的计算屋顶，使验证延迟从“免费”变为线性膨胀。

<div class="formula-card">
<div class="box-label">Roofline Analysis · 有效脊点 $B^*_{\text{ridge}}$、三段式膨胀系数 $\eta(B,\gamma)$ 与临界关闭点 $B_{\text{cutoff}}$</div>

设目标模型 BF16 权重体积为 $2N\text{ Bytes}$，GPU 有效 HBM 带宽为 $\text{BW}_{\text{eff}}$，有效 Tensor Core 算力为 $\text{FLOPS}_{\text{eff}}$。定义不计长序列 KV 带宽抢占时的**有效脊点批大小（Effective Ridge Batch Size）**：

$$B^*_{\text{ridge}} = \frac{\text{FLOPS}_{\text{eff}} / (2N)}{\text{BW}_{\text{eff}} / (2N)} = \frac{\text{FLOPS}_{\text{eff}}}{\text{BW}_{\text{eff}}}$$

计入约 $60\%\text{–}75\%$ 的实际 GEMM 有效利用率后，H100 BF16 下 $B^*_{\text{ridge}} \approx 180\text{–}240\text{ tokens}$，L4 下约 $220\text{–}300\text{ tokens}$（若上下文长度 $S$ 较长，每步额外读取 $B S c_{\text{kv}}$ 字节 KV Cache 会占用 HBM 带宽，可参照 [Lecture 02](../lec02-parallelism/) 临界批大小公式修正有效脊点）。

由 Roofline 模型，处理 $M$ 个活跃 Token 的单次目标前向耗时为：

$$T(M) = \max\!\left(\frac{2N}{\text{BW}_{\text{eff}}},\; \frac{2NM}{\text{FLOPS}_{\text{eff}}}\right) = T_{\text{mem}} \cdot \max\!\left(1,\; \frac{M}{B^*_{\text{ridge}}}\right)$$

对比并发批大小为 $B$ 时的非投机基线耗时 $T_{\text{target}}(B) = T(B)$ 与投机验证耗时 $T_{\text{verify}}(B, \gamma) = T\bigl(B(\gamma + 1)\bigr)$，定义**验证膨胀系数** $\eta(B, \gamma) = \dfrac{T_{\text{verify}}(B, \gamma)}{T_{\text{target}}(B)}$：

$$\eta(B, \gamma) = \frac{\max\!\left(1,\; \dfrac{B(\gamma + 1)}{B^*_{\text{ridge}}}\right)}{\max\!\left(1,\; \dfrac{B}{B^*_{\text{ridge}}}\right)} = \begin{cases} 1, & B(\gamma + 1) \le B^*_{\text{ridge}} \quad (\text{Zone I：纯内存受限区，验证免费}) \\[8pt] \dfrac{B(\gamma + 1)}{B^*_{\text{ridge}}}, & B \le B^*_{\text{ridge}} < B(\gamma + 1) \quad (\text{Zone II：过渡区，验证算力收费}) \\[8pt] \gamma + 1, & B \ge B^*_{\text{ridge}} \quad (\text{Zone III：纯计算受限区，验证完全按 Token 倍增}) \end{cases}$$

由此得到任意并发批大小 $B$ 下的**广义净加速比**（设草稿模型较小，仍处于内存受限区，单步相对延迟保持 $c$）：

$$S(B, \gamma) = \frac{\mathbb{E}[N]}{\gamma c + \eta(B, \gamma)} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)\bigl(\gamma c + \eta(B, \gamma)\bigr)}$$

**两项核心系统推论**：

1. **计算受限区必然负优化定理**：一旦 $B \ge B^*_{\text{ridge}}$，基线本身已跑满 Tensor Core，此时 $\eta(B, \gamma) = \gamma + 1$。由于 $\mathbb{E}[N] \le \gamma + 1$（且当 $\alpha < 1$ 时严格小于），净加速比恒满足
   $$S_{\text{compute}}(B, \gamma) = \frac{\mathbb{E}[N]}{\gamma c + \gamma + 1} < \frac{\gamma + 1}{\gamma c + \gamma + 1} < 1$$
   每一个被拒绝的草稿 Token 都在消耗原本可用于生成真实 Token 的稀缺算力，导致**单请求 TPOT 上升与系统总吞吐同步恶化**。
2. **临界关闭批大小 $B_{\text{cutoff}}$ 早于硬件脊点**：在 Zone II 过渡区令 $S(B, \gamma) = 1$，解得
   $$\gamma c + \frac{B_{\text{cutoff}}(\gamma + 1)}{B^*_{\text{ridge}}} = \mathbb{E}[N] \implies B_{\text{cutoff}} = \frac{B^*_{\text{ridge}}}{\gamma + 1}\bigl(\mathbb{E}[N] - \gamma c\bigr) < B^*_{\text{ridge}}$$
   即使系统基线并发 $B$ 远未打满 GPU 计算脊点，固定 $\gamma$ 的投机验证总量 $B(\gamma + 1)$ 也已提前击穿脊点并跌破 $1.0\times$ 盈亏线。

</div>

```text
  净加速比 S(B, γ)
    ^
2.6 | * * * * *
    |           \   Zone I: Memory-Bound      Zone II: Transition        Zone III: Compute-Bound
    |            \  B(γ+1) <= B*_ridge        B <= B*_ridge < B(γ+1)     B >= B*_ridge
1.0 +-------------+---------------------------*--------------------------+----------------------> 并发批 B
    |                                          \   <-- B_cutoff          |
0.6 |                                           \                        * * * * *  (S < 1 负优化!)
    +-------------------------------------------+------------------------+---------------------->
    0                                   B*_ridge/(γ+1)               B*_ridge
    [引擎策略]    开启大 γ (如 5~7)              动态收缩 γ (3 -> 1)        自动旁路关闭投机 (γ = 0)
```

这决定了生产推理引擎（vLLM、SGLang、TensorRT-LLM）不能把投机解码做成静态开关，而必须部署**并发感知动态投机调度（Dynamic Speculation）**：在低负载区间用较大 $\gamma$ 压榨极限低 TPOT，当活跃批大小上升使 $B(\gamma + 1)$ 逼近 $B^*_{\text{ridge}}$ 时平滑收缩 $\gamma$，直至在 $B_{\text{cutoff}}$ 附近自动旁路关闭。

---

## 4. 论文精读二：SpecInfer（Miao et al., ASPLOS 2024）

**必读论文**：*SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification*（Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang 等 — CMU / Stanford / FlexFlow，ASPLOS 2024，[`arXiv:2305.09781`](https://arxiv.org/abs/2305.09781)）。

### 4.1 从“线性链”到“词元树”的系统动机与 Boost-Tuned SSMs

线性投机解码暴露出两个结构性短板：
- **单链猜错即全盘作废**：在高熵分叉位置（如分支逻辑、实体名），单个小模型仅押注一条路径，一旦首步猜错，后续起草与验证全部白费。
- **验证算力窗口严重未填满**：在 $B = 1, \gamma = 5$ 时，单次验证仅使用 $6$ 个 Token 槽位，距离 $B^*_{\text{ridge}} \approx 200$ 仍有海量免费算力闲置。

SpecInfer 将大语言模型的系统角色从**增量解码器（Incremental Decoder）**重构为**词元树并行验证器（Token Tree Verifier）**：

1. **集体增强型小模型集合（Boost-Tuned SSMs）**：通过 Collective Fine-Tuning（Boosting）微调多个轻量级小型投机模型（SSMs）。后续 SSM 重点拟合前面 SSM 预测失败的样本分布，使多个 SSM 在高熵位置互补覆盖目标分布的不同概率峰值；同时单个 SSM 也可在每步展开 Top-$k$ 分支。
2. **合并公共前缀构成 Token Tree $\mathcal{T}$**：多个 SSM 或 Top-$k$ 展开生成的多条候选续写共享大量前缀。SpecInfer 按公共前缀将其合并为一棵唯一根节点的词元树 $\mathcal{T}$——每个节点 $u \in \mathcal{T}$ 保存候选词元及草稿概率，根到 $u$ 的唯一路径对应一条候选续写——既大幅削减待验证节点总数 $N_{\text{tree}}$，又消除公共前缀的重复计算。

### 4.2 Tree Attention：深度位置索引、拓扑因果位掩码与内核融合

要在单次目标模型前向传播中并行、互不串扰地验证整棵 $N_{\text{tree}}$ 节点词元树，SpecInfer 攻克了三项底层算子设计：

1. **拓扑展平与深度位置索引（Depth-Based Positional Indexing）**：将树中全部 $N_{\text{tree}}$ 个节点按拓扑序（如层序或先序）展平为一维输入序列。关键约束：**节点 $u$ 的位置编码（RoPE / 绝对位置 ID）绝不能取展平数组下标，而必须取 $L_{\text{ctx}} + \text{depth}(u)$**。因此同层所有兄弟节点严格共享相同的位置编号。
2. **拓扑感知因果注意力位掩码（Topology-Aware Causal Bitmask）**：标准下三角掩码会让展平数组中靠后的分支错误 Attend 到前面兄弟分支的词元，彻底污染条件分布。SpecInfer 构造布尔位掩码 $M_{\text{tree}} \in \{0, 1\}^{N_{\text{tree}} \times (L_{\text{ctx}} + N_{\text{tree}})}$：
   - **历史前缀列（前 $L_{\text{ctx}}$ 列）**：全 $1$，树上所有节点均可见完整历史上下文；
   - **树内部列（后 $N_{\text{tree}}$ 列）**：节点 $u$ 仅对**自身及树中严格祖先节点**置 $1$，对所有兄弟分支与旁系后代严格置 $0$。
3. **Tree Attention Kernel Fusion（树注意力内核融合）**：将长度为 $L_{\text{ctx}}$ 的历史 KV Cache 读取与整棵树 $N_{\text{tree}}$ 个 Query 的计算融合在单个 CUDA 内核内执行，历史 KV 只需从 HBM 读入片上 SRAM 一次即可服务所有树分支，避免按路径复制 KV 引发的显存与带宽爆炸（现代推理引擎多通过 [Lecture 10](../lec10-efficient-attention/) 的 **FlashInfer** Cascade / Block-Sparse 注意力原生承接）。

下图以一棵 $5$ 节点 Token Tree 完整呈现从树拓扑、展平张量与深度 RoPE、拓扑因果位掩码到验证后非连续 KV 紧凑重排的全链路：

```text
  [1] Token Tree 拓扑结构          [2] 展平输入 & 深度位置 ID (假设历史前缀长度 L = 100)
          t0 (depth=0)               展平序列 : [  t0,   t1,   t2,   t3,   t4 ]
         /  \                        树中深度 : [   0,    1,    1,    2,    2 ]
       t1    t2 (depth=1)            RoPE ID  : [ 100,  101,  101,  102,  102 ]  <- 同层兄弟共享 RoPE ID!
       |      |
       t3    t4 (depth=2)          [3] 拓扑感知因果注意力位掩码 M_tree (Prefix 全 1 + 树内部严格祖先掩码)
                                                Prefix(0..99) |  t0   t1   t2   t3   t4
                                        t0  [   1  1 ... 1    |   1    0    0    0    0  ]
                                        t1  [   1  1 ... 1    |   1    1    0    0    0  ]  <- 仅看前缀 + t0,t1
                                        t2  [   1  1 ... 1    |   1    0    1    0    0  ]  <- 屏蔽兄弟 t1!
                                        t3  [   1  1 ... 1    |   1    1    0    1    0  ]  <- 路径 t0->t1->t3
                                        t4  [   1  1 ... 1    |   1    0    1    0    1  ]  <- 路径 t0->t2->t4

  [4] 验证后离散 KV 回滚与紧凑重排 (假设获胜路径为 t0 -> t2 -> t4):
      验证缓冲区槽位 : [ slot0(t0) | slot1(t1) | slot2(t2) | slot3(t3) | slot4(t4) ]
      Compact Gather :    保留        丢弃        保留        丢弃        保留
      提交后连续/分页 KV: [ slot0(t0) | slot1(t2) | slot2(t4) ]  -> seq_len = L + 3，释放多余槽位!
```

### 4.3 无损多分支随机树验证：算法与逆向归纳证明

单次前向并行产出每个节点 $u \in \mathcal{T}$ 处的目标分布 $p_u(x)$ 后：
- **贪心解码**：自根节点向下检查当前节点 $u$ 的直接子节点集合 $\mathcal{C}(u)$ 中是否存在 $\arg\max p_u(x)$，命中则沿该分支递归推进，否则采纳 $\arg\max p_u(x)$ 终止。
- **随机采样（Temperature $> 0$）**：同一父节点 $u$ 拥有 $m$ 个兄弟子节点 $v_1, \dots, v_m \in \mathcal{C}(u)$（各自草稿分布为 $q_1, \dots, q_m$，独立提议词元 $\tilde{x}_j \sim q_j$）。若分别独立用原始 $p_u$ 检验，会破坏采样互斥性并扭曲输出分布。SpecInfer 设计了**迭代残差拒绝采样（Iterative Residual Rejection Sampling）**。

<div class="formula-card">
<div class="box-label">Theorem 2 · SpecInfer 树状多分支迭代残差验证的无损逆向归纳证明</div>

**验证流程（固定父节点 $u$，目标分布 $p_u$）**：
1. 初始化剩余目标分布 $\tilde{p}^{(0)} \leftarrow p_u$；
2. 对 $j = 1, \dots, m$ 依次检验兄弟子节点 $v_j$（提议词元 $\tilde{x}_j \sim q_j$）：
   - 以概率 $\min\!\left(1,\, \dfrac{\tilde{p}^{(j-1)}(\tilde{x}_j)}{q_j(\tilde{x}_j)}\right)$ 接受 $v_j$；若接受，则输出 $X = \tilde{x}_j$ 并递归检验子树 $\mathcal{C}(v_j)$；
   - 若拒绝 $v_j$，扣除 $q_j$ 已覆盖的概率质量并重归一化，更新剩余目标分布：
     $$\tilde{p}^{(j)}(x) \leftarrow \text{norm}\Bigl(\max\bigl(0,\, \tilde{p}^{(j-1)}(x) - q_j(x)\bigr)\Bigr)$$
     进入下一兄弟节点 $j + 1$；
3. 若全部 $m$ 个兄弟节点均被拒绝，直接从最终剩余分布 $\tilde{p}^{(m)}(x)$ 采样新词元并结束本轮。

**逆向归纳证明（Backward Induction）**：定义 $Y_j$ 为“在已知前 $j - 1$ 个兄弟全部被拒绝的条件下，从第 $j$ 步开始执行剩余检验流程最终在节点 $u$ 处输出的词元”。求证对所有 $j = m, m-1, \dots, 1$ 均有 $Y_j \sim \tilde{p}^{(j-1)}$：

- **归纳基（$j = m$）**：到达最后一个兄弟 $v_m$ 时，算法以 $q_m$ 为草稿分布、$\tilde{p}^{(m-1)}$ 为目标分布执行单步 Modified Rejection Sampling，拒绝后直接从 $\tilde{p}^{(m)} = \text{norm}(\max(0, \tilde{p}^{(m-1)} - q_m))$ 采样。由第 2.2 节定理 1，精确有 $Y_m \sim \tilde{p}^{(m-1)}$。
- **归纳步（由 $j + 1$ 推 $j$）**：假设若第 $j$ 个兄弟被拒绝，后续流程（第 $j+1, \dots, m$ 步及兜底采样）输出严格服从 $Y_{j+1} \sim \tilde{p}^{(j)}$。那么对第 $j$ 步而言，其“接受 $v_j$，否则输出 $Y_{j+1} \sim \tilde{p}^{(j)}$”的逻辑，与以 $\tilde{p}^{(j-1)}$ 为目标、$q_j$ 为草稿、$\tilde{p}^{(j)}$ 为残差分布的单步 Modified Rejection Sampling **完全同构**。再次应用定理 1，立得 $Y_j \sim \tilde{p}^{(j-1)}$。
- **结论**：令 $j = 1$，节点 $u$ 处最终输出 $Y_1$ 的精确边缘分布严格等于 $\tilde{p}^{(0)} = p_u$。沿获胜路径对深度施用链式法则归纳，整条生成序列与直接运行 $M_p$ 严格等价。$\blacksquare$

</div>

### 4.4 离散 KV 紧凑重排、实测加速与系统权衡

- **KV Rollback & Compaction**：树节点在验证时按展平序写入缓冲，获胜路径节点下标通常非连续（如 `[t0, t1, t2, t3, t4]` 中获胜 `t0 -> t2 -> t4` 对应下标 `0, 2, 4`）。提交阶段必须执行一次轻量 **KV Gather / Compaction**，将获胜路径的 KV 紧凑写入请求尾槽并回收多余槽位。
- **原论文实测性能**：
  - **分布式多 GPU 推理**：相比 FasterTransformer 与 Orca 实现 **$1.5\times\text{–}2.8\times$** 端到端延迟加速，输出质量零损失。
  - **CPU 参数卸载（Offloading）推理**：当显存不足、模型权重驻留 CPU DRAM 并经 PCIe（Gen4/Gen5 带宽仅 $32\text{–}64\text{ GB/s}$）流式搬入 GPU 时，带宽墙比 HBM 严苛 $50\times\text{–}100\times$，使有效脊点 $B^*_{\text{ridge}}$ 高达数千 Token。验证整棵宽词元树的计算几乎完全隐藏在 PCIe 权重传输时间内，取得了高达 **$2.6\times\text{–}3.5\times$** 的端到端加速。
- **三大工程局限**：
  1. **非规则稀疏掩码代价**：任意树拓扑破坏了标准 FlashAttention 规整下三角 Tile Skipping，需要专用 Tree Attention 或 FlashInfer 块稀疏内核支持。
  2. **多 SSM 显存与 CPU 构树开销**：同时驻留多套 SSM 增加显存占用，CPU 端前缀树合并、去重与多轮残差计算带来调度开销。
  3. **树规模指数爆炸约束**：满 $k$ 叉深度 $d$ 树含 $\frac{k^{d+1}-1}{k-1}$ 个节点。生产中普遍使用**浅层宽、深层窄的非对称稀疏树**（控制 $N_{\text{tree}} \in [16, 64]$），防止在高并发下过早击穿 Compute Roofline。

---

## 5. 生产级演进：从独立草稿到 Medusa、EAGLE-3 与 DeepSeek MTP

独立小型草稿模型（如 `Qwen3-0.6B` 辅助 `Qwen3-8B`）虽免重训即插即用，但在生产部署中面临三重瓶颈：跨模型词表强绑定、完整多层小模型前向导致的较高成本比（$c \approx 0.06\text{–}0.15$），以及小模型缺乏大模型深层隐藏语义导致的接受率 $\alpha$ 天花板。2024–2026 年的工业界全面转向**特征空间复用与原生多步预测**：

<div class="compare-grid">
  <div class="compare-card">
    <h4>1. 独立草稿模型（Draft Model）</h4>
    <ul>
      <li><strong>代表</strong>：Leviathan (<code>2211.17192</code>)、SpecInfer、MiniEngine M4 基线</li>
      <li><strong>结构</strong>：完整小型 LLM，维护独立 KV Cache，输入离散 Token ID。</li>
      <li><strong>权衡</strong>：零重训即插即用；但 $c \approx 0.06\text{–}0.15$ 偏高，且缺乏目标深层表征。</li>
    </ul>
  </div>
  <div class="compare-card">
    <h4>2. Medusa（并行多预测头）</h4>
    <ul>
      <li><strong>结构</strong>：冻结目标模型，在末层隐藏状态 $h_t$ 上挂载 $K$ 个并行 MLP 头，配合静态树验证。</li>
      <li><strong>权衡</strong>：几乎零串行起草延迟（$c \approx 0$）；但各头彼此<strong>条件独立</strong>，深层联合接受率陡降。</li>
    </ul>
  </div>
  <div class="compare-card">
    <h4>3. EAGLE / EAGLE-3（特征级自回归）</h4>
    <ul>
      <li><strong>代表</strong>：EAGLE-3 (<code>2503.01840</code>)，CS349D Bonus 选用 <code>AngelSlim/Qwen3-8B_eagle3</code></li>
      <li><strong>结构</strong>：融合目标<strong>多层隐藏特征</strong> + 上步词元 Embedding 送入<strong>单层 Decoder</strong>，共享冻结目标 <code>lm_head</code>。</li>
      <li><strong>权衡</strong>：兼顾严格自回归依赖与极低 $c \approx 0.01\text{–}0.03$，大幅抬升平均接受长度。</li>
    </ul>
  </div>
  <div class="compare-card">
    <h4>4. DeepSeek Native MTP（原生多步预测）</h4>
    <ul>
      <li><strong>代表</strong>：DeepSeek-V3 等前沿千亿/万亿级架构</li>
      <li><strong>结构</strong>：预训练期原生联合训练的串行轻量 MTP 模块（前层特征 + 偏移词元 Embedding）。</li>
      <li><strong>权衡</strong>：零训练–推理错配，既增强主干表征，又在部署侧取得 $85\%\text{–}90\%+$ 首步接受率。</li>
    </ul>
  </div>
</div>

| 演进维度 | 独立草稿模型 | Medusa | EAGLE-3 (`2503.01840`) | DeepSeek Native MTP |
| :--- | :--- | :--- | :--- | :--- |
| **草稿输入源** | 离散 Token ID | 目标末层特征 $h_t$ | 目标浅/中/深多层融合特征 + 偏移 Embedding | 前层特征 + 偏移 Embedding |
| **头间条件依赖** | 严格自回归 | 各头条件独立（非自回归） | 单层 Decoder 严格自回归 | 轻量串行模块严格自回归 |
| **词表对齐保障** | 需同族共享 Tokenizer | 独立 MLP 投影至目标词表 | 直接共享目标冻结 `lm_head` | 预训练原生共享 `lm_head` |
| **典型成本系数 $c$** | $0.06\text{–}0.15$ | $\approx 0$（单步并行） | $0.01\text{–}0.03$ | 单层级极低开销 |
| **核心瓶颈 / 突破** | 语义浅、$c$ 偏高 | 独立假设导致深层命中率骤降 | 摒弃 L2 特征回归 + TTT 消除曝光偏差 | 预训练期原生联合优化，零外挂错配 |

### EAGLE-3 关键架构跃迁剖析

早期 EAGLE-1/2 在训练单层草稿头时采用 L2 特征回归损失去拟合目标模型末层隐藏状态，这带来了两项顽疾：（1）特征回归误差在多步起草展开时逐层放大；（2）训练时输入的是目标模型的真实特征，推理时却要消费草稿头自身预测的特征，形成严重的**训练–推理曝光偏差（Exposure Bias）**。

**EAGLE-3（`arXiv:2503.01840`）** 通过两项架构改动突破了这一上限：
1. **多层特征融合（Multi-Layer Feature Fusion）**：不再只取目标最后一层隐藏状态，而是同时拼接目标模型**浅层**（词法/句法）、**中层**（局部语义）与**深层**（高阶规划）的特征并线性投影降维为融合表示 $g_t$。
2. **摒弃 L2 特征回归 + 训练期测试（Training-Time Test, TTT）**：取消特征级 L2 损失，直接以目标模型词表分布的交叉熵 / KL 蒸馏为端到端监督；并在训练前向中模拟推理期多步自回归展开，将草稿头前一步自身生成的隐藏输出喂回下一步，彻底消除多步误差累积。

```text
[传统独立草稿模型] (Token-Level, 28~36 层小模型, c ≈ 0.08~0.15)
  Token_t ──> [Embed] ──> [28层小Transformer + 独立KV] ──> [独立/共享 lm_head] ──> q_1(x) ──> 串行 γ 步

[EAGLE-3 特征级自回归草稿头] (Feature-Level, 单层Decoder + 共享冻结 lm_head, c ≈ 0.01~0.03)
  目标模型内部隐藏层:  h_shallow ──┐
                       h_middle  ──┼──> [Linear Fusion 降维] ──> g_t (融合语义特征)
                       h_deep    ──┘                                │
                                                                    ▼ (拼接 Concat)
  已采样草稿 Token x~_1 ──> [共享 Embed] ──> e(x~_1) ───────> [单层轻量 Transformer Decoder + 极小KV]
                                                                    │
                 ┌─────────── 训练期测试 (TTT) 闭环喂回下一草稿步 <────┴──> [共享冻结目标 lm_head] ──> q(x)
                 └─────────── 摒弃 L2 特征回归，直接以目标分布 KL/交叉熵端到端蒸馏!
```

---

## 6. 工程映射：CS349D-MiniEngine Milestone 4（Track 2）实战指南

在课程项目 **CS349D-MiniEngine** 中，本讲理论直接对应 **[Milestone 4 Track 2（Speculative Decoding）](../milestone4-advanced/)**。你必须在完整保留 Milestone 3 引擎特性（Continuous Batching、PagedAttention、Chunked Prefill、Radix Prefix Cache、`torch.compile` + CUDA Graphs，**不可禁用 M3 组件**）的前提下，以 `Qwen/Qwen3-8B` 为目标模型、`Qwen/Qwen3-0.6B` 为草稿模型打通端到端投机路径：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

### 6.1 必须死守的四大引擎不变量（Engine Invariants）

1. **词表与 Tokenizer 严格对齐（Vocab Parity）**：`Qwen/Qwen3-0.6B` 与 `Qwen/Qwen3-8B` 共享完全相同的词表与 Tokenizer，确保任意检验位置上草稿分布 $q_i$ 与目标分布 $p_i$ 逐索引直接对应。
2. **双端 KV Cache 状态同步与零拷贝回滚**：
   - **目标模型（Paged KV Pool）**：验证前按需预留容纳 $K + 1$ 个新 Token 的逻辑槽位（跨 `page_size=32` 页边界时预分配物理页）。若最终仅接受 $a \in [0, K]$ 个草稿（合计提交 $a + 1$ 个有效 Token），直接将逻辑长度 `seq_len` 减去多余的 $K - a$，并将不再含有效数据的末尾空物理页退回全局 Free List，无需显存拷贝。
   - **草稿模型 KV 状态**：由于草稿模型显存占用极小，可使用独立连续 KV 张量或独立小分页池。回滚截断被拒绝的后缀后，**必须将目标模型新产出的替换词元（或全接受时的 Bonus Token）补算入草稿模型的下一步输入**，确保双端历史上下文零漂移（Zero Drift）。
3. **Chunked Prefill 与 Radix Prefix Cache 协同屏障**：
   - 投机解码**仅在 Decode 阶段激活**；Prefill（含 Chunked Prefill）沿用 M3 路径，请求首次转入 Decode 时为草稿模型执行一次轻量 Prefill 对齐历史 KV。
   - **Radix 前缀树提交锁**：处于“预分配待验证”或“已回滚”状态的临时物理页严禁注册进全局 `radix_cache.py`；仅当物理页经目标模型验证确认接受并完全填满后，才允许计算前缀哈希并挂载至全局 Radix 树。
4. **固定形状验证与 CUDA Graph 捕获**：草稿单步前向（`seq_len_step = 1`）与目标固定步长批量验证（`seq_len_step = K + 1`）均应纳入 CUDA Graph 捕获范围，否则 Python 调度与核启动延迟（Launch Overhead）会吞噬小模型起草的延迟优势。

<div class="callout">

**MiniEngine M4 Track 2 高频隐蔽 Bug 排查与官方 L4 验收门槛**

- **三大高频致命 Bug**：
  1. **草稿上下文 1-Token 漏喂（1-Token Drift）**：当第 $k$ 位拒绝并由目标模型重采样出新词元 $x_{t+k}$ 时，草稿模型上一轮起草时只见过 $\tilde{x}_k$ 而非 $x_{t+k}$；当全部 $K$ 位接受并获得 Bonus Token $x_{t+K+1}$ 时，草稿同样尚未处理 $\tilde{x}_K$ 之后的 $x_{t+K+1}$。下一轮起草前必须把最新的已确认尾部词元补算入草稿 KV Cache。
  2. **草稿 RoPE 位置错位**：草稿 KV 回滚时若只截断张量切片却未同步修正草稿的 `position_ids` / `seq_len`，会导致后续全部草稿位置编码偏移，接受长度断崖式跌回 $1.0$。
  3. **Radix Cache 脏页污染**：若在目标验证写入槽位时即提前将页插入 Radix 树，一旦发生部分拒绝或回滚，并发请求将命中未确认或被覆写的脏 KV 数据。
- **官方验收标准（NVIDIA L4 GPU，`Qwen/Qwen3-8B` + `Qwen/Qwen3-0.6B`）**：
  - **Full Credit**：贪心解码（`temperature=0`）与非投机基线 **Token-Identical**；随机采样 MMLU `bench_accuracy` 误差 **$\le \pm 1\text{ pp}$**；`bench_serving`（WildChat 默认负载，concurrency=1）平均接受长度 **$\bar{L}_{\text{accept}} \ge 2.0$**（并展示随 $K$ 变化曲线）；每 Token 目标模型前向次数降至 $1/\bar{L}_{\text{accept}} \le 0.5$。
  - **Bonus 方向（三选一）**：**(a) Tree Verification**——实现 SpecInfer 风格多分支树起草与掩码并行验证，在相当的目标前向代价下超越线性草稿平均接受长度；**(b) EAGLE-3 草稿头**——加载公开权重 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) 替换独立 0.6B 模型，对比接受长度与 TPOT；**(c) 端到端真实延迟收益**——在 concurrency=1 下取得 **$\ge 20\%$ 的实测 TPOT 下降**，并从硬件屋顶线定量解释最优 $K^*$。

</div>

---

## 7. 深度推导与工程自测题

{% details 自测题 1：离散词表修改拒绝采样与 SpecInfer 多分支残差验证手工推演 %}
**题目**：设离散词表仅含四个词元 $\mathcal{V} = \{A, B, C, D\}$。在某解码位置 $u$，目标模型真实条件分布为 $p_u = (0.45, 0.30, 0.15, 0.10)$。

1. **单链修改拒绝采样**：若草稿分布为 $q = (0.20, 0.50, 0.30, 0.00)$，计算单步总体接受率 $\beta$、总变差距离 $D_{\text{TV}}(p_u, q)$ 与归一化残差分布 $p'(x)$，并逐词元验证（含草稿零概率词元 $D$）输出概率严格等于 $p_u$。
2. **SpecInfer 兄弟分支迭代验证**：若节点 $u$ 下展开了两个兄弟子节点：$v_1 = B$（来自 $q_{v_1} = (0.20, 0.50, 0.30, 0.00)$）与 $v_2 = A$（来自另一互补 SSM 的 $q_{v_2} = (0.60, 0.20, 0.10, 0.10)$）。当第一个兄弟 $v_1$ 被拒绝后，写出更新后的剩余目标分布 $\tilde{p}^{(1)}$，并计算检验第二个兄弟 $v_2 = A$ 时的接受概率。

**分步解答**：

1. **单链修改拒绝采样**
   - 总变差距离：
     $$D_{\text{TV}}(p_u, q) = \frac{1}{2}\bigl(|0.45 - 0.20| + |0.30 - 0.50| + |0.15 - 0.30| + |0.10 - 0.00|\bigr) = \frac{1}{2}(0.25 + 0.20 + 0.15 + 0.10) = \mathbf{0.35}$$
   - 单步总体接受率：
     $$\beta = \sum_{x \in \mathcal{V}} \min\bigl(p_u(x), q(x)\bigr) = 0.20 + 0.30 + 0.15 + 0.00 = \mathbf{0.65} = 1 - D_{\text{TV}}(p_u, q)$$
   - 未归一化残差 $\max(0, p_u - q) = (0.25, 0, 0, 0.10)$，总质量 $Z = 0.35 = 1 - \beta$。归一化残差分布为：
     $$p' = \left(\frac{0.25}{0.35},\; 0,\; 0,\; \frac{0.10}{0.35}\right) = \left(\frac{5}{7},\; 0,\; 0,\; \frac{2}{7}\right)$$
   - 逐词元概率核算：
     - $P(X = A) = 0.20 \times 1 + 0.35 \times \dfrac{0.25}{0.35} = 0.45 = p_u(A)$；
     - $P(X = B) = 0.50 \times \dfrac{0.30}{0.50} + 0.35 \times 0 = 0.30 = p_u(B)$；
     - $P(X = C) = 0.30 \times \dfrac{0.15}{0.30} + 0.35 \times 0 = 0.15 = p_u(C)$；
     - $P(X = D) = 0 + 0.35 \times \dfrac{0.10}{0.35} = 0.10 = p_u(D)$（草稿完全漏掉的 $D$ 由残差精确补全）。

2. **SpecInfer 兄弟迭代验证**
   - 检验 $v_1 = B$ 的接受概率：$\min\!\left(1, \dfrac{p_u(B)}{q_{v_1}(B)}\right) = \dfrac{0.30}{0.50} = \mathbf{0.60}$。
   - 一旦 $v_1$ 被拒绝，扣除 $q_{v_1}$ 后归一化得到的剩余目标分布 $\tilde{p}^{(1)}$ 即为第 1 问求出的残差分布：
     $$\tilde{p}^{(1)} = \text{norm}\bigl(\max(0, p_u - q_{v_1})\bigr) = \left(\frac{5}{7},\; 0,\; 0,\; \frac{2}{7}\right) \approx (0.7143,\; 0,\; 0,\; 0.2857)$$
   - 用 $\tilde{p}^{(1)}$ 检验第二个兄弟 $v_2 = A$，接受概率为：
     $$\min\!\left(1, \frac{\tilde{p}^{(1)}(A)}{q_{v_2}(A)}\right) = \min\!\left(1, \frac{5/7}{0.60}\right) = \min(1, 1.1905) = \mathbf{1.0}$$
     若该兄弟仍被拒绝（例如其他词元场景），则继续更新 $\tilde{p}^{(2)} = \text{norm}(\max(0, \tilde{p}^{(1)} - q_{v_2}))$ 直至兜底重采样，由逆向归纳定理保证最终边际分布严格等于 $p_u$。
{% enddetails %}

{% details 自测题 2：最优草稿步数 $\gamma^*$ 判据、算力开销与高并发 Roofline 失效阈值计算 %}
**题目**：在单卡部署 BF16 目标模型，测得其有效脊点批大小为 $B^*_{\text{ridge}} = 200\text{ tokens}$。采用轻量化草稿模型，测得单步接受率 $\alpha = 0.80$、延迟成本比 $c = 0.08$、算力成本比 $\hat{c} = 0.075$（设草稿模型始终处于内存受限区）。

1. 在 $B = 1$ 低并发下，计算 $\gamma \in \{3, 5, 6, 7, 9\}$ 对应的期望产出 $\mathbb{E}[N]$ 与净加速比 $S(1, \gamma)$，用边际收益判据 $\frac{\alpha^{\gamma+1}}{c} \le S(\gamma)$ 验证全局最优整数步数 $\gamma^*$，并求盈亏平衡最小接受率 $\alpha_{\min}$ 及 $\gamma = 5$ 时的每 Token 算力放大倍数。
2. 固定 $\gamma = 5$，分别计算批大小 $B = 16$、$B = 80$、$B = 220$ 下的验证膨胀系数 $\eta(B, 5)$ 与广义净加速比 $S(B, 5)$，并求解应当自动关闭投机解码的临界批大小 $B_{\text{cutoff}}$。

**分步解答**：

1. **低并发最优步数、盈亏底线与算力开销**
   代入 $\mathbb{E}[N] = \dfrac{1 - 0.80^{\gamma+1}}{0.20}$ 与 $S(1, \gamma) = \dfrac{\mathbb{E}[N]}{0.08\gamma + 1}$：
   - $\gamma = 3$：$\mathbb{E}[N] = \dfrac{1 - 0.4096}{0.20} = 2.952$，耗时 $1.24\times$，$S = 2.952 / 1.24 = \mathbf{2.381\times}$；
   - $\gamma = 5$：$\mathbb{E}[N] = \dfrac{1 - 0.262144}{0.20} = 3.689$，耗时 $1.40\times$，$S = 3.689 / 1.40 = \mathbf{2.635\times}$；
   - $\gamma = 6$：$\mathbb{E}[N] = \dfrac{1 - 0.209715}{0.20} = 3.951$，耗时 $1.48\times$，$S = 3.951 / 1.48 = \mathbf{2.670\times}$；
   - $\gamma = 7$：$\mathbb{E}[N] = \dfrac{1 - 0.167772}{0.20} = 4.161$，耗时 $1.56\times$，$S = 4.161 / 1.56 = \mathbf{2.667\times}$；
   - $\gamma = 9$：$\mathbb{E}[N] = \dfrac{1 - 0.107374}{0.20} = 4.463$，耗时 $1.72\times$，$S = 4.463 / 1.72 = \mathbf{2.595\times}$。

   **边际收益判据核验**：
   - 从 $\gamma = 5 \to 6$：边际加速 $\dfrac{0.80^6}{0.08} = \dfrac{0.262144}{0.08} = 3.277 > S(5) = 2.635$，递增有效；
   - 从 $\gamma = 6 \to 7$：边际加速 $\dfrac{0.80^7}{0.08} = \dfrac{0.209715}{0.08} = 2.621 < S(6) = 2.670$，递增开始拉低平均加速。故全局最优步数为 **$\gamma^* = 6$**（$2.670\times$）。
   - **盈亏平衡下限**：由 $S(1, 1) > 1 \iff \alpha > c$，得 $\alpha_{\min} = \mathbf{0.08}$。
   - **算力放大倍数（$\gamma = 5$）**：$\dfrac{5 \times 0.075 + 6}{3.689} = \dfrac{6.375}{3.689} = \mathbf{1.73\times}$。

2. **高并发 Roofline 退化与关闭阈值（$\gamma = 5,\; \mathbb{E}[N] = 3.689,\; \gamma c = 0.40$）**
   - **$B = 16$**：验证总 Token 数 $M = 16 \times 6 = 96 \le 200$（Zone I），$\eta = 1.0$，$S(16, 5) = \dfrac{3.689}{0.40 + 1.0} = \mathbf{2.64\times}$；
   - **$B = 80$**：$M = 80 \times 6 = 480 > 200$ 且基线 $B = 80 \le 200$（Zone II），$\eta = \dfrac{480}{200} = 2.40$，$S(80, 5) = \dfrac{3.689}{0.40 + 2.40} = \mathbf{1.32\times}$（加速已腰斩）；
   - **$B = 220$**：$B > 200$（Zone III），$\eta = \gamma + 1 = 6.0$，$S(220, 5) = \dfrac{3.689}{0.40 + 6.0} = \mathbf{0.58\times}$（吞吐与延迟同步恶化 $42\%$）。
   - **临界关闭批大小**：
     $$B_{\text{cutoff}} = \frac{B^*_{\text{ridge}}}{\gamma + 1}\bigl(\mathbb{E}[N] - \gamma c\bigr) = \frac{200}{6}(3.689 - 0.40) \approx \mathbf{109.6}$$
     即并发批大小一旦超过 **$109$**（仅为硬件计算脊点 $200$ 的约 $55\%$），固定 $\gamma = 5$ 的投机解码即跌破盈亏线，引擎必须下调 $\gamma$ 或关闭投机。
{% enddetails %}

{% details 自测题 3：Continuous Batching + PagedAttention + Radix Cache 下的异构接受长度与回滚设计 %}
**题目**：在同时启用 Continuous Batching、PagedAttention（`page_size=32`）与 Radix Prefix Cache 的服务引擎中（如 MiniEngine Milestone 4），同一个 Decode Batch 内包含请求 A 与请求 B。本轮设定 $K = 5$，验证后请求 A 接受全部 $5$ 个草稿并获 Bonus Token（共推进 $6$ 步），请求 B 在第 $1$ 个草稿处即被拒绝（仅推进 $1$ 个替换词元）。请从**目标 Paged KV 回滚、草稿状态对齐与 CUDA Graph 兼容性、Radix 树安全不变量**三个维度给出完整工程实现。

**分步解答**：

1. **目标 Paged KV Pool 零拷贝回滚**
   - 验证前，调度器为每条活跃请求预留足以容纳 $K + 1 = 6$ 个新槽位的逻辑空间（若跨越 32-token 页边界则预先从 Free List 分配新物理页并追加至该请求私有的 `block_table`）。
   - 验证后，请求 B 仅前 $1$ 个新槽位有效，尾部 $5$ 个槽位作废。由于 PagedAttention 仅通过每条请求的 `seq_len` 与 `block_table` 寻址，**无需任何显存拷贝**：只需将请求 B 的 `seq_len` 减 $5$；若回退后的 $\lceil \text{seq\_len} / 32 \rceil < \text{len}(\text{block\_table})$，立即将尾部空页弹出 `block_table` 并归还全局 Free List。

2. **草稿 KV 对齐与固定形状 CUDA Graph 兼容**
   - **双端上下文追平**：请求 B 新确认的是目标替换词元 $x_{t+1}$（草稿未处理过）；请求 A 新确认了 Bonus Token $x_{t+6}$（草稿上一轮仅处理至 $\tilde{x}_5$）。引擎在截断请求 B 的无效草稿 KV 槽位并同步修正其 `position_ids` 后，须在下一轮起草前统一将每条请求最后确认但草稿尚未编码的尾部词元（请求 B 的 $x_{t+1}$ 与请求 A 的 $x_{t+6}$）喂入草稿模型完成状态对齐，彻底杜绝 1-Token Drift。
   - **静态张量形状捕获**：尽管不同请求最终提交的接受长度不同，只要本轮批内所有活跃请求共享相同的超参数 $K$，目标模型每次验证的输入形状始终整齐为 $(B, K + 1)$（历史变长前缀由 PagedAttention / FlashInfer 通过 `cu_seqlens_k` 读取），因此可对常见批大小档位 $B$ 提前捕获静态 CUDA Graph。

3. **Radix Prefix Cache 验证后提交屏障**
   - 严禁在预分配阶段或目标前向写入 KV 的同时将物理页插入全局 Radix 前缀树；只有在本轮验证采样与尾部空页回滚全部完成后，才允许对**完全填满且 $100\%$ 经目标模型验证确认**的物理页计算 Prefix Hash 并注册至 `radix_cache.py`，从根源上杜绝并发请求脏读未确认 KV。
{% enddetails %}

---

<div class="takeaway">

**Lecture 07 精学核心**：投机解码不是削减总 FLOPs 的压缩算法，而是**用低并发下闲置的 Tensor Core 算力置换 HBM 权重搬运次数的系统重构**。牢牢掌握三根支柱——（1）**Modified Rejection Sampling** 将过估削峰质量精准搬运至残差分布 $p'(x) = \text{norm}(\max(0, p - q))$ 从而保证 $1 - D_{\text{TV}}(p, q)$ 接受率与零分布失真；（2）**Roofline 三段式膨胀边界**决定一旦 $B(\gamma + 1)$ 跨越有效脊点（临界点 $B_{\text{cutoff}} < B^*_{\text{ridge}}$）必须动态降 $\gamma$ 或关闭投机；（3）**SpecInfer 树状并行验证**（深度 RoPE + 拓扑因果位掩码 + 逆向归纳无损残差）与 **EAGLE-3 / DeepSeek MTP** 特征空间起草共同推高平均接受长度并压低草稿开销 $c$——即可在生产引擎与 MiniEngine M4 Track 2 中稳健兑现低延迟加速。

</div>
