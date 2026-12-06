自回归大语言模型（LLM）在推理解码（Decode）阶段面临一个根本性的系统瓶颈：每生成 $K$ 个 Token，就必须**串行执行 $K$ 次**目标模型的完整前向传播。对于拥有数十亿至数千亿参数的 Transformer 模型，单次 Decode 前向几乎不消耗多少计算单元，却必须把整套模型权重从高带宽显存（HBM）完整搬运到片上计算核心（SRAM/寄存器），导致绝大多数算力在漫长的访存等待中闲置。

**Lecture 7（Speculative Decoding）**围绕两篇奠基性必读论文展开：Google Research 提出的 **Speculative Decoding**（Leviathan et al., ICML 2023，`arXiv:2211.17192`）与 CMU/Stanford 提出的 **SpecInfer**（Miao et al., ASPLOS 2024，`arXiv:2305.09781`），并进一步延伸至现代生产引擎广泛采用的 **Medusa**、**EAGLE / EAGLE-3** 与 **DeepSeek Native MTP**。其核心思想借鉴自现代处理器微架构中的**分支预测与投机执行（Speculative Execution）**：利用廉价的草稿机制预测后续多个候选 Token，再利用目标模型在**单次前向传播**内并行验证全部候选位置，并通过数学上**严格无损的拒绝采样**保证输出分布与原始目标模型完全恒等。

---

## 1. 自回归解码的物理瓶颈与投机执行思想

在标准自回归解码中，给定历史上下文前缀 $x_{\le t} = (x_1, \dots, x_t)$，生成下一个 Token $x_{t+1}$ 必须等待目标模型 $M_p$ 完成一次前向传播并输出条件概率分布 $p(x_{t+1} \mid x_{\le t})$；只有当 $x_{t+1}$ 采样确定后，才能启动针对 $x_{t+2}$ 的下一次前向传播。这种严格的数据依赖链决定了每生成一个 Token 至少需要一次完整的模型权重读取。

从硬件 Roofline 模型来看，设稠密 Transformer 目标模型的参数量为 $N$，权重采用 BF16/FP16 存储（每参数 $2\text{ Bytes}$）。在单请求（$B = 1$）或低并发 Decode 阶段，线性层投影（QKV、O、FFN）针对单个 Token 执行矩阵-向量乘（GEMV）：
- **计算量**：约 $2N\text{ FLOPs}$（每个权重参数对应一次乘加运算）；
- **HBM 访存量**：至少需要读取 $2N\text{ Bytes}$ 的模型权重（暂不计入 KV Cache 读写）；
- **算术强度（Arithmetic Intensity）**：

$$I_{\text{decode}}(B = 1) \approx \frac{2N\text{ FLOPs}}{2N\text{ Bytes}} = 1\text{ FLOP/Byte}$$

对比现代数据中心 GPU 的算力-带宽脊点（Ridge Point，$I_{\text{ridge}} = \text{Peak FLOPS} / \text{HBM Bandwidth}$）：
- **NVIDIA H100 SXM（BF16）**：$989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295\text{ FLOPs/Byte}$；
- **NVIDIA L4（BF16，CS349D 实验卡）**：$121\text{ TFLOPS} / 0.30\text{ TB/s} \approx 403\text{ FLOPs/Byte}$。

由于 $I_{\text{decode}} \ll I_{\text{ridge}}$，低并发自回归解码处于极端的 **内存带宽受限（Memory-Bound）** 区域，GPU 超过 $99\%$ 的 Tensor Core 算力处于空闲状态。这一硬件现实直接催生了投机解码的切入点：只要单次前向的批处理 Token 数仍落在硬件脊点左侧，把原本单步只算 $1$ 个 Token 的 GEMV 变成同时验证 $\gamma + 1$ 个 Token 的小批量 GEMM，**几乎不会增加目标模型的单次前向墙钟耗时**。

---

## 2. 论文精读一：Speculative Decoding（Leviathan et al., ICML 2023）

**必读论文**：*Fast Inference from Transformers via Speculative Decoding*（Yaniv Leviathan, Matan Kalman, Yossi Matias — Google Research，ICML 2023，`arXiv:2211.17192`）。

### 2.1 双重核心洞察

Leviathan 等人指出，标准自回归推理低效的根源在于对序列中的所有 Token 一视同仁地动用庞大的目标模型 $M_p$。论文建立在两项关键观测之上：
1. **困难任务中的易近似子任务**：即便是复杂的语言建模任务（如机器翻译、文档摘要、代码补全），生成文本中依然充斥着大量句法衔接词、固定搭配或局部高度可预测的片段；一个规模小得多、前向开销极低的近似模型（Approximation / Draft Model）$M_q$ 足以在这些位置准确逼近目标模型 $M_p$ 的概率分布。
2. **并行验证的零边际延迟特性**：自回归 Transformer 天然支持在单个前向传播中沿着序列维度并行计算多个前缀位置。当系统处于 Memory-Bound 区间时，目标模型同时计算 $\gamma + 1$ 个位置的条件分布 $p(x_{t+1} \mid x_{\le t}), \dots, p(x_{t+\gamma+1} \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_\gamma)$ 所需的 HBM 权重读取量与只计算 $1$ 个位置完全相同，因此验证多个候选 Token 的额外硬件延迟近乎为零。

更关键的是，该方法**不需要对现有预训练目标模型进行任何重新训练或架构修改**，即可作为即插即用的推理加速算法部署。

### 2.2 Algorithm 1：投机采样完整算法流程

设目标模型为 $M_p$（真实条件分布记为 $p$），近似草稿模型为 $M_q$（草稿条件分布记为 $q$），超参数 $\gamma \in \mathbb{Z}^+$ 表示每轮投机起草的候选 Token 步数（Lookahead）。在当前已确认前缀 $x_{\le t}$ 基础上，单轮投机解码包含“草稿起草—并行验证—修改拒绝采样”三个步骤：

<div class="algorithm" markdown="1">
**Algorithm 1：SpeculativeDecodingStep（单轮投机解码）**

**输入**：目标模型 $M_p$、草稿模型 $M_q$、已确认前缀 $x_{\le t}$、投机步数 $\gamma$。

1. **串行起草（Drafting）**：令 $\tilde{x}_0 = x_t$，对 $i = 1, \dots, \gamma$ 串行执行草稿模型前向：
   - 计算草稿分布 $q_i(x) \leftarrow M_q(x \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1})$；
   - 从中采样候选词元 $\tilde{x}_i \sim q_i(x)$ 并缓存分布 $q_i$。
2. **单次并行验证（Parallel Target Verification）**：将前缀末尾与 $\gamma$ 个候选词元拼接为长度为 $\gamma + 1$ 的输入块，调用目标模型 $M_p$ 执行**一次**前向传播，并行产出 $\gamma + 1$ 个真实条件分布：
   $$p_i(x) \leftarrow M_p(x \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1}), \quad i = 1, 2, \dots, \gamma + 1$$
3. **顺序接受与拒绝（Modified Rejection Sampling）**：
   - 独立生成 $\gamma$ 个均匀随机数 $r_1, \dots, r_\gamma \sim \text{Uniform}(0, 1)$；
   - 确定首个被拒绝的位置 $n$（即满足 $\forall j < n,\; r_j \le \frac{p_j(\tilde{x}_j)}{q_j(\tilde{x}_j)}$ 的最大有效前缀长度 $n - 1$，其中 $n \in \{1, \dots, \gamma + 1\}$）：
     - 从 $i = 1$ 到 $\gamma$ 顺序检验：若 $r_i \le \min\left(1, \frac{p_i(\tilde{x}_i)}{q_i(\tilde{x}_i)}\right)$，则**接受** $x_{t+i} \leftarrow \tilde{x}_i$；
     - 一旦在位置 $i = n \le \gamma$ 首次出现 $r_n > \frac{p_n(\tilde{x}_n)}{q_n(\tilde{x}_n)}$，立即**拒绝** $\tilde{x}_n$ 并丢弃后续全部草稿 $\tilde{x}_{n+1}, \dots, \tilde{x}_\gamma$，构造归一化残差分布：
       $$p'_n(x) = \text{norm}\bigl(\max(0,\, p_n(x) - q_n(x))\bigr)$$
       从中重采样替换词元 $x_{t+n} \sim p'_n(x)$ 并终止循环。
4. **奖励词元（Bonus Token）**：若全部 $\gamma$ 个草稿均被接受（即 $n = \gamma + 1$），则直接从目标模型已算出的第 $\gamma + 1$ 个分布中免费采样一个额外词元 $x_{t+\gamma+1} \sim p_{\gamma+1}(x)$。
5. **状态提交与 KV 回滚**：提交 $n$ 个新确认词元 $x_{t+1}, \dots, x_{t+n}$，并将 $M_p$ 与 $M_q$ 的 KV Cache 长度截断回滚至 $t + n$。
</div>

需要注意一个重要的结构性质：无论草稿命中与否，每一轮 `SpeculativeDecodingStep` 至少推进 $1$ 个有效 Token（即使 $\tilde{x}_1$ 在第 $1$ 位即被拒绝，也会从 $p'_1$ 采样出有效的 $x_{t+1}$），至多推进 $\gamma + 1$ 个有效 Token（$\gamma$ 个全部接受加上 $1$ 个 Bonus Token）。

### 2.3 定理 1：无损等价性的完整数学证明

论文最核心的理论基石是 **Modified Rejection Sampling（修改拒绝采样）**：只要先按 $q(x)$ 采样、按 $\min(1, p(x)/q(x))$ 接受，并在拒绝时从 $\text{norm}(\max(0, p(x) - q(x)))$ 重采样，则输出样本的精确概率分布严格等于目标分布 $p(x)$，没有任何近似误差。

下面给出覆盖离散词表 $\mathcal{V}$ 所有情形的完整证明：

**定理（Exact Distributional Equivalence）**：设离散词表 $\mathcal{V}$ 上给定任意目标概率分布 $p(x)$ 与草稿概率分布 $q(x)$（满足 $\sum_{x \in \mathcal{V}} p(x) = \sum_{x \in \mathcal{V}} q(x) = 1$）。若采样过程按如下规则输出随机变量 $X \in \mathcal{V}$：
1. 采样 $\tilde{x} \sim q$；
2. 若 $q(\tilde{x}) > 0$ 且以概率 $A(\tilde{x}) = \min\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$ 接受，则输出 $X = \tilde{x}$；
3. 否则（以总拒绝概率 $1 - \beta$ 拒绝），从残差分布 $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$ 中采样并输出 $X$。

则对任意 $x \in \mathcal{V}$，恒有 $P(X = x) = p(x)$。

**证明**：

**第一步：确立总体接受概率 $\beta$ 与总变差距离的关系。**

因为 $\tilde{x}$ 按 $q$ 采样（所有使 $q(x') = 0$ 的词元不可能被草稿采出，对接受率求和贡献为 $0$），对词表 $\mathcal{V}$ 求全概率可得单步期望接受概率 $\beta$：

$$\beta = \sum_{x' \in \mathcal{V}:\, q(x') > 0} q(x') \min\left(1, \frac{p(x')}{q(x')}\right) = \sum_{x' \in \mathcal{V}} \min\bigl(p(x'), q(x')\bigr)$$

利用实数恒等式 $\min(a, b) = \frac{a + b - |a - b|}{2}$ 及分布归一化条件 $\sum_{x'} p(x') = \sum_{x'} q(x') = 1$：

$$\beta = \frac{1}{2}\sum_{x' \in \mathcal{V}} p(x') + \frac{1}{2}\sum_{x' \in \mathcal{V}} q(x') - \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')| = 1 - D_{\text{TV}}(p, q)$$

其中 $D_{\text{TV}}(p, q) = \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')|$ 为两分布之间的总变差距离（Total Variation Distance）。当且仅当 $p \equiv q$ 时，$\beta = 1$，算法以概率 $1$ 接受且永不进入重采样分支，命题显然成立；以下只需讨论 $\beta < 1$（即 $p \not\equiv q$）的情形。

**第二步：计算残差质量归一化因子。**

注意到对任意实数均有 $a - \min(a, b) = \max(0, a - b)$，因此残差函数 $\max(0, p(x') - q(x'))$ 在全词表上的总概率质量恰好等于总拒绝概率 $1 - \beta$：

$$\sum_{x' \in \mathcal{V}} \max\bigl(0, p(x') - q(x')\bigr) = \sum_{x' \in \mathcal{V}} \Bigl(p(x') - \min\bigl(p(x'), q(x')\bigr)\Bigr) = 1 - \beta > 0$$

由此，归一化残差分布 $p'(x)$ 良定义且具有封闭形式：

$$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x' \in \mathcal{V}} \max(0, p(x') - q(x'))} = \frac{\max(0, p(x) - q(x))}{1 - \beta}$$

**第三步：验证任意词元 $x \in \mathcal{V}$ 的最终输出边缘概率。**

输出特定词元 $X = x$ 可由两个互斥事件达成：（1）草稿采样到 $x$ 且被接受，概率为 $P(\text{accept} \land \tilde{x} = x)$；（2）草稿被拒绝且残差重采样命中 $x$，概率为 $P(\text{reject}) \cdot p'(x)$。由全概率公式：

$$P(X = x) = P(\text{accept} \land \tilde{x} = x) + P(\text{reject}) \cdot p'(x)$$

- 若 $q(x) = 0$，则 $P(\text{accept} \land \tilde{x} = x) = 0 = \min(p(x), q(x))$；
- 若 $q(x) > 0$，则 $P(\text{accept} \land \tilde{x} = x) = q(x)\min\left(1, \frac{p(x)}{q(x)}\right) = \min(p(x), q(x))$。

代入 $P(\text{reject}) = 1 - \beta$ 与 $p'(x)$ 的表达式：

$$P(X = x) = \min\bigl(p(x), q(x)\bigr) + (1 - \beta) \cdot \frac{\max(0, p(x) - q(x))}{1 - \beta} = \min\bigl(p(x), q(x)\bigr) + \max\bigl(0, p(x) - q(x)\bigr) = p(x)$$

分情况核验最后一个恒等式：
- 当 $p(x) \le q(x)$ 时（草稿高估了该词元）：$\min(p(x), q(x)) = p(x)$ 且 $\max(0, p(x) - q(x)) = 0$，故 $P(X = x) = p(x)$；
- 当 $p(x) > q(x)$ 时（草稿低估了该词元，含 $q(x) = 0$）：$\min(p(x), q(x)) = q(x)$ 且 $\max(0, p(x) - q(x)) = p(x) - q(x)$，故 $P(X = x) = q(x) + p(x) - q(x) = p(x)$。

**第四步：归纳推广至整条生成序列。**

在单轮投机步中，第一个位置 $i = 1$ 的输出 $X_{t+1}$ 严格服从 $p_1(\cdot) = M_p(\cdot \mid x_{\le t})$。在给定前 $i - 1$ 个已接受词元 $\tilde{x}_1, \dots, \tilde{x}_{i-1}$ 的条件下，第 $i$ 个位置进入检验并输出的条件分布同样由上述定理保证严格等于 $M_p(\cdot \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1})$；若前 $\gamma$ 个均被接受，第 $\gamma + 1$ 个 Bonus Token 直接从 $p_{\gamma+1}$ 采样。由条件概率链式法则与数学归纳法，整条自回归生成序列的联合分布与直接运行 $M_p$ 完全相同。$\blacksquare$

> **采样策略兼容性说明**：上述证明适用于任意预先施加了温度缩放（Temperature）、Top-$k$ 截断或核采样（Top-$p$）之后的归一化分布 $p(x)$ 与 $q(x)$。特别地，在贪心解码（$T \to 0$）极限下，$p(x)$ 退化为在 $\arg\max p$ 处取 $1$ 的独热分布（One-hot）；此时只要 $\tilde{x}_i \ne \arg\max p_i$ 就会以概率 $1$ 被拒绝，并从残差分布 $p'_i = p_i$ 中确定性重采样出 $\arg\max p_i$。

### 2.4 期望生成 Token 数与净加速比模型

论文进一步建立了分析墙钟加速比（Wall-Clock Speedup）与算力开销的解析模型。记单步随机变量的期望接受率为 $\alpha = \mathbb{E}[\beta] \in (0, 1]$，假设在一轮投机的 $\gamma$ 个位置上，各步是否接受近似服从独立同分布的伯努利试验（即条件独立近似假设）。

1. **期望产出 Token 数（Expected Generated Tokens）**：

   令单轮被接受的草稿 Token 数为随机变量 $N_{\text{draft}} \in \{0, 1, \dots, \gamma\}$，其概率分布为截断几何分布：

   $$P(N_{\text{draft}} = k) = \begin{cases} \alpha^k (1 - \alpha), & 0 \le k < \gamma \\ \alpha^\gamma, & k = \gamma \end{cases}$$

   因为无论接受多少草稿，每轮都会额外产生 $1$ 个确认 Token（首次拒绝位置重采样出的替换 Token，或全部接受时的 Bonus Token），单轮最终产出的总有效 Token 数为 $N = N_{\text{draft}} + 1$。对尾概率 $P(N_{\text{draft}} \ge k) = \alpha^k$ 求和，可得单轮期望产出 Token 数：

   $$\mathbb{E}[N] = 1 + \mathbb{E}[N_{\text{draft}}] = 1 + \sum_{k=1}^{\gamma} \alpha^k = \sum_{k=0}^{\gamma} \alpha^k = \begin{cases} \dfrac{1 - \alpha^{\gamma+1}}{1 - \alpha}, & \alpha < 1 \\[8pt] \gamma + 1, & \alpha = 1 \end{cases}$$

   可见当 $\gamma \to \infty$ 且 $\alpha < 1$ 时，单轮期望产出存在硬上限 $\frac{1}{1 - \alpha}$。

2. **墙钟加速比（Wall-Clock Speedup）**：

   定义**成本系数（Cost Coefficient）** $c = \frac{T_{\text{draft}}}{T_{\text{target}}}$ 为草稿模型运行单个自回归步的时间与目标模型运行单步时间之比。在低并发 Memory-Bound 条件下，目标模型并行验证 $\gamma + 1$ 个 Token 的耗时几乎等于标准单步耗时 $T_{\text{target}}$。因此，完成一轮“$\gamma$ 步草稿起草 + $1$ 次目标模型验证”的总时间（忽略极轻量的拒绝采样标量开销）为：

   $$T_{\text{step}}(\gamma) = \gamma T_{\text{draft}} + T_{\text{target}} = (\gamma c + 1)\, T_{\text{target}}$$

   标准自回归生成相同期望数量 $\mathbb{E}[N]$ 个 Token 需要 $\mathbb{E}[N] \cdot T_{\text{target}}$ 时间，因此**净墙钟加速比**为：

   $$S(\gamma) = \frac{\mathbb{E}[N] \cdot T_{\text{target}}}{T_{\text{step}}(\gamma)} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)} \quad (\alpha < 1)$$

   分析 $S(\gamma)$ 的单调性与极值特征：
   - **加速门槛**：取 $\gamma = 1$，有 $S(1) = \frac{1 + \alpha}{1 + c} > 1 \iff \alpha > c$；反之若 $\alpha \le c$，则对任意 $\gamma \ge 1$ 均有 $\sum_{k=1}^{\gamma}\alpha^k \le \gamma \alpha \le \gamma c$，恒有 $S(\gamma) \le 1$。故 $\alpha > c$ 是获得正加速的充要条件。
   - **最优步数 $\gamma^*$**：分子 $1 - \alpha^{\gamma+1}$ 随 $\gamma$ 的边际增量以 $\alpha^{\gamma+1}$ 指数衰减，而分母 $\gamma c + 1$ 线性增长，故 $S(\gamma)$ 关于 $\gamma$ 呈现单峰形态，存在唯一的全局最优 $\gamma^*$。

3. **算力消耗放大倍数（Compute Overhead）**：

   设草稿模型与目标模型单步算力（FLOPs）之比为 $\hat{c} = \frac{\text{FLOPs}_{\text{draft}}}{\text{FLOPs}_{\text{target}}}$。每轮投机共执行了 $\gamma$ 步草稿前向与 $\gamma + 1$ 个位置的并行目标前向，总共消耗 $(\gamma \hat{c} + \gamma + 1) \cdot \text{FLOPs}_{\text{target}}$ 的算力，平均到每个有效产出 Token 的算力相对于标准解码的放大倍数为：

   $$\text{FLOPs Overhead Ratio} = \frac{\gamma \hat{c} + \gamma + 1}{\mathbb{E}[N]} = \frac{(1 - \alpha)(\gamma \hat{c} + \gamma + 1)}{1 - \alpha^{\gamma+1}} > 1$$

   这揭示了投机解码的本质：**它不是减少总计算量的算法，而是用原本闲置的算力换取墙钟延迟下降的系统折衷**。

### 2.5 实验结果与架构权衡

- **实验验证（T5-XXL 11B）**：论文在 WMT 英德翻译（EnDe）与 CNN/DailyMail 摘要等任务上，以 **T5-XXL（11B）** 作为目标模型，直接采用现成的 **T5-Small（77M）**、**T5-Base（250M）**、**T5-Large（800M）** 作为无需微调的草稿模型。实验测得单步平均接受率 $\alpha$ 普遍达到 $0.6\text{–}0.85$，在无任何输出分布偏移的前提下，相比标准 T5X 基线实现了 **$2\times\text{–}3\times$ 的端到端墙钟加速**。
- **核心局限与工程权衡**：
  1. **高并发 Roofline 退化**：当请求批大小 $B$ 增大导致 $B(\gamma + 1)$ 跨越 GPU 计算脊点时，目标模型的并行验证不再“免费”，$T_{\text{verify}}$ 迅速线性膨胀，投机解码在纯 Compute-Bound 区反而会降低吞吐并升高延迟。
  2. **词表强绑定约束**：$M_q$ 与 $M_p$ 必须共享完全一致的 Tokenizer 与词表空间，才能对齐任意位置的 $p_i(x)$ 与 $q_i(x)$。
  3. **单链猜错即作废**：线性草稿在每个深度只保留唯一分支，一旦某个关键分叉词元（例如代码逻辑转折或实体名称）预测失误，其后已完成的起草与验证工作全部浪费。

---

## 3. 论文精读二：SpecInfer（Miao et al., ASPLOS 2024）

**必读论文**：*SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification*（Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang 等 — CMU / Stanford / FlexFlow，ASPLOS 2024，`arXiv:2305.09781`）。

### 3.1 从“线性链”到“词元树”的系统动机

SpecInfer 针对原始线性投机解码的两大结构性短板做出了根本升级：
1. **突破单草稿模型的接受率天花板**：单个超小模型在面临高熵（多峰）语义分叉时能力有限；单纯把草稿模型做大又会推高成本比 $c$。
2. **填满验证阶段的闲置计算窗口**：在低并发（如 $B=1, \gamma=5$）下，目标模型单次仅验证 $6$ 个 Token，距离硬件计算脊点（通常数百个 Token）仍存在数量级的算力富余。与其只验证 $1$ 条单薄的候选链，不如在同一次前向传播中同步验证一整棵包含多条候选路径的树！

基于此，SpecInfer 将 LLM 的系统角色从传统的**增量解码器（Incremental Decoder）**重构为**词元树并行验证器（Token Tree Verifier）**。

### 3.2 增强型小模型集合与 Token Tree 构建

1. **集体增强型投机模型（Boost-Tuned Small Speculative Models, SSMs）**：
   SpecInfer 利用多个轻量级 SSM 的集合（Collective Fine-Tuning / Boosting）来协同逼近目标 LLM。在 Boosting 训练中，后续 SSM 重点拟合前面 SSM 预测失败的样本分布模式，使不同 SSM 在高熵词元处各司其职、覆盖目标分布的不同概率峰值；同时单个 SSM 也可以在每步展开 Top-$k$ 候选。
2. **合并公共前缀构建 Token Tree $\mathcal{T}$**：
   多个 SSM（或多次 Top-$k$ 展开）产出的多条候选续写序列往往共享大量前缀。若将每条序列独立送入目标模型验证，会导致公共前缀被重复计算和重复缓存。SpecInfer 将所有候选序列合并成一棵带唯一根节点的**词元树（Token Tree）** $\mathcal{T}$：
   - 根节点对应当前已确认前缀的末尾词元；
   - 树中每个节点 $u \in \mathcal{T}$ 存储一个候选词元及其草稿概率，从根到节点 $u$ 的唯一路径代表一条完整的候选续写序列；
   - 合并公共前缀后，既大幅压缩了需验证的总节点数 $N_{\text{tree}}$，又保证了每个前缀只计算一次注意力。

### 3.3 Tree Attention 与拓扑感知因果掩码

要在目标模型的一次前向传播中同时、互不干扰地算出树上全部 $N_{\text{tree}}$ 个节点的 logits，必须解决**非连续位置编码**与**分支间因果隔离**两个底层算子难题：

1. **拓扑展平与深度位置索引（Depth-Based Positional Indexing）**：
   将整棵树的所有 $N_{\text{tree}}$ 个节点按拓扑序（例如先序或层序）展平为一个一维输入张量送入目标模型。关键在于：**每个节点的旋转位置编码（RoPE）或绝对位置 ID 不能取其在展平数组中的下标，而必须设置为历史上下文长度 $L_{\text{ctx}}$ 加上该节点在树中的深度 $\text{depth}(u)$**。因此，同一深度的不同兄弟节点严格共享相同的逻辑位置编号。

2. **拓扑感知因果注意力掩码（Topology-Aware Causal Bitmask）**：
   标准自回归前向使用的下三角因果掩码（Lower-Triangular Mask）会导致展平数组中排在后面的分支错误地 Attend 到前面兄弟分支的 Token，从而彻底破坏条件概率语境。SpecInfer 构造了一个布尔因果拓扑位掩码 $M_{\text{tree}} \in \{0, 1\}^{N_{\text{tree}} \times (L_{\text{ctx}} + N_{\text{tree}})}$：
   - 对于历史上下文前缀部分（前 $L_{\text{ctx}}$ 列）：树中所有节点均可见（全 $1$）；
   - 对于树内部节点部分（后 $N_{\text{tree}}$ 列）：节点 $u$ 仅允许 Attend 至**自身及树中 $u$ 的严格祖先节点**，其与所有兄弟分支、旁系后代节点之间的掩码严格置为 $0$。

3. **Tree Attention Kernel Fusion（树注意力内核融合）**：
   在 CUDA 内核实现上，SpecInfer 设计了融合的 Tree Attention 算子：将对历史前缀 KV Cache（长度 $L_{\text{ctx}}$）的读取与整棵树 $N_{\text{tree}}$ 个 Query 的计算融合在一起，历史前缀 KV 只需从 HBM 读入 SRAM 一次即可服务树中所有节点，彻底避免了按分支逐条复制前缀 KV Cache 带来的显存爆炸与带宽浪费。

### 3.4 无损树状并行验证与 KV Rollback

目标模型单次前向完成后，即并行得到树中每个节点 $u \in \mathcal{T}$ 对应的真实条件分布 $p_u(x)$。根据解码模式的不同，SpecInfer 执行如下验证与状态提交：

- **贪心解码（Greedy Tree Verification）**：自根节点出发，检查当前节点 $u$ 的直接子节点集合 $\mathcal{C}(u)$ 中是否存在词元恰好等于 $\arg\max p_u(x)$ 的分支；若存在则沿该分支向下推进并重复检验，否则采纳 $\arg\max p_u(x)$ 并终止。
- **随机采样无损多分支验证（Exact Stochastic Tree Verification）**：在随机采样（Temperature $> 0$）下，若对多个兄弟分支独立检验会破坏采样分布的互斥性。SpecInfer 提出**迭代残差拒绝采样**：
  1. 在当前已确认父节点 $u$ 处，初始化动态剩余目标分布 $\tilde{p} \leftarrow p_u$；
  2. 依次遍历子节点 $v \in \mathcal{C}(u)$（对应候选词元 $x_v$ 及其由草稿树记录的提议概率 $q_v(x_v)$）：
     - 以概率 $\min\left(1, \frac{\tilde{p}(x_v)}{q_v(x_v)}\right)$ 接受子节点 $v$；若接受，则验证指针移动至 $v$ 并递归检验其子树 $\mathcal{C}(v)$；
     - 若拒绝子节点 $v$，则将当前未满足的目标概率质量扣除 $q_v$ 后重新归一化：
       $$\tilde{p}(x) \leftarrow \text{norm}\Bigl(\max\bigl(0,\, \tilde{p}(x) - q_v(x)\bigr)\Bigr)$$
       随后用更新后的 $\tilde{p}$ 继续检验下一个兄弟节点；
  3. 若 $\mathcal{C}(u)$ 中所有候选子节点均被拒绝，则直接从最终剩余分布 $\tilde{p}(x)$ 中采样一个新词元作为最终确认输出，结束本轮验证。

  由数学归纳法可知，每拒绝一个兄弟节点 $v$ 等价于将该位置剩余待解释分布从 $p_u$ 连续缩减为残差分布，因此节点 $u$ 处最终选中任意词元 $x$ 的边际概率依然**精确等于 $p_u(x)$**。

- **离散 KV 回滚与紧凑重排（KV Rollback & Compaction）**：
  由于树节点是按展平数组写入验证期 KV 缓冲区的，最终被接受的获胜路径节点在缓冲中的下标往往是**非连续的**（例如展平序列 `[t0, t1, t2, t3, t4]` 中若获胜路径为 `t0 -> t2 -> t4`，下标 `0, 2, 4` 间夹杂了被拒绝的 `t1, t3`）。因此验证提交阶段必须执行一次轻量级的 **KV Gather / Compaction**（将获胜路径的 KV 紧凑拷贝至请求的连续或 Paged KV 尾槽），更新逻辑序列长度 `seq_len` 并释放多余槽位，以保证后续解码步骤的 KV 连续性。

### 3.5 实验性能与系统权衡

- **实验加速表现（来自 SpecInfer 原论文评测）**：
  - **分布式多 GPU LLM 推理**：在保持与目标模型生成质量完全一致的条件下，SpecInfer 相比 FasterTransformer、Orca 等现有推理系统实现了 **$1.5\times\text{–}2.8\times$ 的端到端延迟加速**；
  - **参数卸载（Offloading-based）LLM 推理**：当显存不足需要将部分模型权重卸载到 CPU DRAM、推理时经由 PCIe 总线实时流式拉入 GPU 时，受限于 PCIe 极低的带宽（如 Gen4/Gen5 仅 $32\text{–}64\text{ GB/s}$，有效脊点 $B^*_{\text{ridge}}$ 高达数千 Token），单次前向多验证一整棵树几乎完全免费，SpecInfer 在此场景下取得了高达 **$2.6\times\text{–}3.5\times$ 的端到端加速**。
- **系统开销与工程局限**：
  1. **非规则掩码算子代价**：任意形状的稀疏树掩码打破了标准 FlashAttention 规整下三角分块（Tile Skipping）的假设，需要专用的 Tree Attention 内核或块稀疏调度支持（如 FlashInfer）。
  2. **多 SSM 显存与树构造开销**：同时驻留多个 Boosted SSM 会占用额外显存，且 CPU 侧树合并、去重及多轮分布修正也会带来一定调度延迟。
  3. **树宽与并发的平衡**：完全 $k$ 叉深度 $d$ 的树节点数达 $\frac{k^{d+1}-1}{k-1}$ 呈指数膨胀；在实际部署中通常采用**浅层宽、深层窄的非对称稀疏树**（如控制 $N_{\text{tree}} \in [16, 64]$），防止在高并发下过早撞上 Compute Roofline。

---

## 4. 生产级前沿演进：Medusa、EAGLE / EAGLE-3 与 DeepSeek MTP

尽管独立小型草稿模型（如以 0.6B/1B 辅助 8B/70B 目标模型）具备无需修改目标权重的优势，但在大规模生产环境中暴露出三项瓶颈：跨模型词表对齐限制、草稿自身完整多层前向导致的成本比 $c$ 偏高（通常 $0.06\text{–}0.15$）、以及独立小模型缺乏目标模型深层表征带来的 $\alpha$ 上限。自 2024 年起，工业界演进出了特征复用与原生多词元预测三大主流范式：

| 范式 / 代表系统 | 草稿器结构与输入源 | 自回归依赖与对齐性 | 相对草稿开销 $c$ | 核心优势与典型局限 |
| :--- | :--- | :--- | :--- | :--- |
| **独立草稿模型**<br>（Leviathan / SpecInfer） | 完整小型 Transformer，输入离散 Token ID，独立 KV Cache | 严格自回归；需与目标模型共享相同词表 | 较高（$0.06\text{–}0.15$） | 零重训即插即用；小模型语义浅，$\alpha$ 天花板有限 |
| **Medusa**<br>（并行多预测头） | 在冻结的目标最后隐藏状态 $h_t$ 上挂载 $K$ 个并行 MLP 头 | 各头彼此**条件独立**，通过预设静态树协同验证 | 极低（$c \approx 0$） | 零串行起草延迟；缺乏头间条件依赖，深层联合接受率陡降 |
| **EAGLE / EAGLE-3**<br>（`arXiv:2503.01840`） | **单层轻量级 Transformer Decoder**，融合目标隐藏特征 + 上步 Token Embedding，**共享目标 `lm_head`** | 保持严格自回归条件依赖，天然词表对齐 | 极低（$c \approx 0.01\text{–}0.03$） | 结合特征级表征与动态树验证；EAGLE-3 消除回归误差积累 |
| **Native MTP**<br>（DeepSeek-V3） | 预训练期原生联合训练的串行轻量 MTP 模块（前层特征 + 偏移 Embedding） | 严格串行自回归，原生与主模型协同优化 | 极低（单层级） | 零训练-推理错配，既增强主干表征又在部署侧实现极高首步接受率（生产实测常达 $85\%\text{–}90\%+$） |

### EAGLE-3 与 DeepSeek MTP 的关键突破

- **从 Token 空间跃迁至特征空间（Feature-Level Extrapolation）**：纯小模型仅能观测离散的 Token ID，难以洞察大模型内部的深层规划与推理状态；而目标模型的隐藏状态（Hidden States）蕴含了高维连续语义，大幅降低了下一步预测的不确定性。
- **EAGLE-3 的架构跃迁（`arXiv:2503.01840`）**：早期 EAGLE-1/2 采用 L2 特征回归损失强迫单层草稿头去预测目标模型的最后一层特征，这不仅存在特征预测误差在多步展开时的指数级累积，而且训练期只看到目标模型的真实特征（Train-Test Mismatch）。EAGLE-3 提出了两项根本性革新：
  1. **多层特征融合（Multi-Layer Feature Fusion）**：同时聚合目标模型**浅层、中层、深层**的多尺度隐藏状态并投影降维，为轻量草稿头提供更完备的句法与高阶语义线索；
  2. **摒弃特征回归 + 训练期测试（Training-Time Test, TTT）**：取消特征级 L2 损失，直接以目标模型最终词表分布的交叉熵/KL 蒸馏为监督目标，并在训练前向中展开多步自回归（将草稿头自身前一步产生的隐藏输出喂回下一步），彻底消除多步起草的曝光偏差（Exposure Bias）。
- **DeepSeek Native MTP**：在千亿/万亿级 MoE 模型预训练阶段即引入按顺序连接的轻量级 Multi-Token Prediction 模块，使推理侧部署无需额外外挂训练好的投机头即可获得极高的可接受长度与极低的单步起草延迟。

---

## 5. 工程映射：CS349D-MiniEngine Milestone 4（Track 2）与讨论总结

在课程实战项目 **CS349D-MiniEngine** 中，Lecture 7 直接对应 **[Milestone 4（Track 2：Speculative Decoding）](../milestone4-advanced/)**。学生需要在 M1–M3 构建的连续批处理、PagedAttention、Chunked Prefill 与 Radix Prefix Cache 引擎之上，以 `Qwen/Qwen3-8B` 为目标模型、`Qwen/Qwen3-0.6B` 为草稿模型（两者严格共享 Tokenizer 与词表）实现完整的投机解码流水线：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

- **核心工程不变量**：
  1. **正确性底线**：贪心解码（`temperature=0`）输出必须与非投机路径**逐 Token 完全一致**；随机采样在 MMLU `bench_accuracy` 上与基线误差控制在 $\pm 1\text{ pp}$ 以内；
  2. **双端 KV 精确回滚**：目标模型 PagedAttention 池释放被拒绝的尾部逻辑槽位与空页；草稿模型回滚后还需补入目标模型的替换词元（或 Bonus Token），防止草稿与目标上下文发生偏移；
  3. **Radix 前缀缓存安全**：只有经目标模型验证**确认接受**的物理页才允许写入全局 Radix 前缀树；
  4. **性能达标与 Bonus**：Full-Credit 要求在 `bench_serving`（concurrency=1）下实现 **Mean Accept Length $\ge 2.0$** 且每生成 $1$ 个 Token 消耗的目标前向次数降至 $1 / \bar{L}_{\text{accept}} \le 0.5$；三大 Bonus 方向涵盖 **SpecInfer 树验证**、加载 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) 实现 **EAGLE-3 草稿头**，以及在并发 $1$ 下实现 **$\ge 20\%$ 的 TPOT 下降**。

### Seminar 批判性讨论要点

1. **浮点非结合性与贪心一致性**：尽管投机解码在数学上与原始目标分布严格等价，但在实际 GPU 硬件（FP16/BF16 Tensor Core）上，批处理长度为 $\gamma + 1$ 的验证 GEMM 与单 Token GEMV 的矩阵分块累加顺序不同，当 Top-1 与 Top-2 的 logit 差值极小时，可能以极低概率引发贪心 argmax 分叉。
2. **高并发调度策略**：投机解码不是“无条件加速开关”。生产级服务引擎必须监控批处理总验证 Token 数 $B(\gamma + 1)$ 与硬件有效脊点 $B^*_{\text{ridge}}$ 的关系，在系统步入 Compute-Bound 前动态收缩 $\gamma$ 或自动旁路关闭投机。

<div class="takeaway" markdown="1">
**本讲核心要点总结**

1. **物理动因**：自回归 Decode（$B=1$）的算术强度仅为 $1\text{ FLOP/Byte}$，远低于现代 GPU 脊点（$300\text{–}400\text{ FLOPs/Byte}$）；投机解码用闲置的 Tensor Core 算力填平 HBM 权重搬运开销，大幅压低单请求 TPOT。
2. **数学基石**：Leviathan et al. 的修改拒绝采样通过将高估词元削去的概率质量精准转移至归一化残差分布 $p'(x) = \text{norm}(\max(0, p(x)-q(x)))$，令单步接受率为 $1 - D_{\text{TV}}(p, q)$，并严格保证输出序列分布与目标模型恒等。
3. **树并行验证与演进**：SpecInfer 借助 Boosted SSMs 与拓扑感知因果树掩码（Depth-based RoPE + 祖先可见 bitmask）在单次前向内并行验证多分支 Token Tree，在分布式与参数卸载推理中分别实现 $1.5\times\text{–}2.8\times$ 与 $2.6\times\text{–}3.5\times$ 加速；而现代生产系统进一步通过 **EAGLE-3** 与 **Native MTP** 将草稿从词元空间推进至特征空间，兼顾极低开销 $c$ 与超高接受率 $\alpha$。
</div>
