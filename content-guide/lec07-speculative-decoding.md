在大型语言模型（LLM）推理系统中，**Decode 阶段的严格串行数据依赖**是单请求延迟（TPOT，Time-Per-Output-Token）最难击穿的物理墙：生成 $K$ 个 Token 必须串行执行 $K$ 次完整的目标模型前向传播，每一次前向传播都要把数十至数百 GB 的权重从 HBM 完整搬运至片上 SRAM，却仅仅为了计算单个 Token 的矩阵-向量乘（GEMV）。**Lecture 7（Speculative Decoding）**揭示了在无需修改目标模型权重的前提下跳出串行瓶颈的系统路径——借鉴处理器微架构中的**分支预测与投机执行（Speculative Execution）**，用廉价草稿机制预测后续候选序列，由目标模型在**单次前向传播**内并行验证，并借助**无损修改拒绝采样**在数学上严格保证输出分布与原始目标模型**完全一致**。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">硬件本质：算术强度重塑</div>
    将低并发下极度 **Memory-Bound** 的单 Token GEMV，重塑为小批量 GEMM 并行验证，用闲置 Tensor Core 算力换取 HBM 权重搬运次数的倍数级削减。
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">数学基石：离散无损证明</div>
    Leviathan et al.（`2211.17192`）证明 Modified Rejection Sampling 的输出边际分布严格等于目标分布 $p(x)$，不改变任意温度/Top-$p$ 生成质量。
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">结构突破：SpecInfer 树验证</div>
    Miao et al.（`2305.09781`, ASPLOS 2024）将单链草稿拓宽为多分支 **Token Tree**，以深度 RoPE 与拓扑因果位掩码实现单次前向全树验证。
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">Roofline 边界与 M4 实战</div>
    剖析高并发临界批大小 $B_{\text{cutoff}}$ 处的加速坍塌机理，并连接 **EAGLE-3 / MTP** 与 **MiniEngine M4 Track 2** 工程落地。
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 课程定位与硬件瓶颈：为什么单请求 Decode 极度浪费算力？

在 CS349D 的全栈推理地图中，**Milestone 1–3（Continuous Batching $\to$ PagedAttention $\to$ Chunked Prefill + Radix Prefix Cache）**主要解决高并发吞吐与显存碎片问题；但当系统服务**低并发、强交互**请求（例如个人 Coding Agent、实时语音对话或推理模型长思维链的单个会话）时，批大小 $B$ 很小，系统受制于单条请求的串行 TPOT。

从硬件 Roofline 模型定量考察：设稠密 Transformer 目标模型总参数量为 $N$，权重采用 BF16（$2\text{ Bytes}$/参数）。在单请求自回归 Decode（$B = 1$）中，所有线性层投影（QKV、O、MLP/FFN）合计执行约 $2N\text{ FLOPs}$ 的乘加运算，却必须从 HBM 完整读取至少 $2N\text{ Bytes}$ 的权重：

$$I_{\text{decode}}(B = 1) \approx \frac{2N\text{ FLOPs}}{2N\text{ Bytes}} = 1\text{ FLOP/Byte}$$

对照现代 GPU 的硬件算力-带宽脊点（Ridge Point，$I_{\text{ridge}} = \text{Peak BF16 TFLOPS} / \text{HBM Bandwidth}$）：
- **NVIDIA H100 SXM**：$989\text{ TFLOPS} / 3.35\text{ TB/s} \approx 295\text{ FLOPs/Byte}$；
- **NVIDIA L4（CS349D 官方实验 GPU）**：$121\text{ TFLOPS} / 0.30\text{ TB/s} \approx 403\text{ FLOPs/Byte}$。

$1\text{ FLOP/Byte}$ 与 $300\text{–}400\text{ FLOPs/Byte}$ 之间横亘着两个数量级的鸿沟——GPU 超过 **$99\%$ 的 Tensor Core 周期都在等待 HBM 权重传输**。

<div markdown="1" class="intuition-box">
<div class="box-label">Hardware Principle · 从超标量 CPU 分支预测到 LLM 投机解码</div>

在乱序执行超标量处理器中，遇到条件分支指令时，流水线不会原地停顿等待分支求值，而是由低延迟**分支预测器**推测后续指令流并并行发射执行；待分支条件解析完毕后，命中则直接提交（Commit）寄存器状态，失误则冲刷（Flush）流水线并回滚微架构状态。

**投机解码（Speculative Decoding）**是该硬件原理在 Transformer 推理上的严格同构映射：
1. **起草（Drafting）**：利用参数极小或仅单层特征头构成的低开销草稿模型 $M_q$，连续推测未来 $\gamma$ 个候选 Token $\tilde{x}_1, \dots, \tilde{x}_\gamma$；
2. **并行验证（Batched Verification）**：因为因果自注意力天然支持前缀内所有位置同时打分，目标模型 $M_p$ 将 $(x_t, \tilde{x}_1, \dots, \tilde{x}_\gamma)$ 打包为长度 $\gamma + 1$ 的单个序列块执行**一次前向传播**。只要 $B(\gamma + 1)$ 未越过 GPU 脊点，这次前向的权重读取量与计算 $1$ 个 Token 完全一致，几乎不增加额外耗时；
3. **提交与回滚（Commit & Rollback）**：保留最长合法前缀，在首个拒绝点依据修正残差分布重采样，并精确截断目标与草稿的无效 KV Cache。
</div>

---

## <span class="step-badge">Step 2</span> Modified Rejection Sampling 分步严格证明（离散词表版）

如何证明“用小模型 $M_q$ 先猜、再由大模型 $M_p$ 验证”不会丝毫劣化生成质量？**Leviathan et al.（`arXiv:2211.17192`）**给出的 **Modified Rejection Sampling（修改拒绝采样）** 在离散有限词表 $\mathcal{V}$ 上提供了零近似的代数恒等保证。

<div markdown="1" class="formula-card">
<div class="box-label">Theorem · 离散词表下无损修改拒绝采样的分步推导</div>

固定某一待检验位置，令离散词表为 $\mathcal{V}$，目标模型条件分布为 $p(x)$，草稿模型条件分布为 $q(x)$，满足 $\sum_{x \in \mathcal{V}} p(x) = \sum_{x \in \mathcal{V}} q(x) = 1$。

**采样规则**：
1. 从草稿分布抽样 $\tilde{x} \sim q$；
2. 抽取 $r \sim \text{Uniform}(0, 1)$。若 $q(\tilde{x}) > 0$ 且 $r \le \min\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$，则**接受**并输出 $X = \tilde{x}$；
3. 否则（**拒绝**），丢弃 $\tilde{x}$ 并从归一化残差分布 $p'(x) = \text{norm}\bigl(\max(0, p(x) - q(x))\bigr)$ 中重采样输出 $X$。

---

**Step 1：边缘接受概率 $\beta$ 与总变差距离 $D_{\text{TV}}(p, q)$**

所有使 $q(x') = 0$ 的词元绝不会被第 1 步抽中。对全部正概率支持集求和，单步总体接受率 $\beta$ 为：

$$\beta = \sum_{x' \in \mathcal{V}:\, q(x') > 0} q(x') \min\left(1, \frac{p(x')}{q(x')}\right) = \sum_{x' \in \mathcal{V}} \min\bigl(p(x'), q(x')\bigr)$$

代入实数恒等式 $\min(a, b) = \frac{a + b - |a - b|}{2}$ 及概率归一化条件：

$$\beta = \frac{1}{2}\sum_{x' \in \mathcal{V}} p(x') + \frac{1}{2}\sum_{x' \in \mathcal{V}} q(x') - \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')| = 1 - D_{\text{TV}}(p, q)$$

其中 $D_{\text{TV}}(p, q) = \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')|$。若 $\beta = 1$，则 $p \equiv q$，永远接受且无需残差重采样，结论平凡成立；以下设 $\beta < 1$。

**Step 2：验证残差分布 $p'(x)$ 的分母恰好等于拒绝概率 $1 - \beta$**

对任意词元 $x'$ 均有 $\max(0, p(x') - q(x')) = p(x') - \min(p(x'), q(x'))$，全词表求和得：

$$Z = \sum_{x' \in \mathcal{V}} \max\bigl(0, p(x') - q(x')\bigr) = \sum_{x' \in \mathcal{V}} p(x') - \sum_{x' \in \mathcal{V}} \min\bigl(p(x'), q(x')\bigr) = 1 - \beta > 0$$

因此归一化残差分布写为：

$$p'(x) = \frac{\max\bigl(0, p(x) - q(x)\bigr)}{1 - \beta}$$

**Step 3：逐词元验证 $P(X = x) \equiv p(x)$**

对词表中任意给定词元 $x \in \mathcal{V}$，事件 $\{X = x\}$ 由“被草稿抽中且接受”与“草稿被拒绝后残差重采样命中 $x$”两个互斥事件组成：

$$P(X = x) = P(\text{accept} \land \tilde{x} = x) + P(\text{reject}) \cdot p'(x)$$

分三类情况严格检验（覆盖 $q(x)=0$ 边界）：
- **情形 A（草稿高估：$p(x) \le q(x)$ 且 $q(x) > 0$）**：接受概率为 $p(x)/q(x) \le 1$，而 $\max(0, p(x) - q(x)) = 0 \implies p'(x) = 0$。故：
  $$P(X = x) = q(x)\cdot\frac{p(x)}{q(x)} + (1 - \beta)\cdot 0 = p(x)$$
- **情形 B（草稿低估：$p(x) > q(x) > 0$）**：接受概率为 $1$，而 $p'(x) = \frac{p(x) - q(x)}{1 - \beta}$。故：
  $$P(X = x) = q(x)\cdot 1 + (1 - \beta)\cdot\frac{p(x) - q(x)}{1 - \beta} = q(x) + p(x) - q(x) = p(x)$$
- **情形 C（草稿零概率：$q(x) = 0$）**：第 1 步抽中概率为 $0$，全部质量由残差分布补偿：$p'(x) = \frac{p(x)}{1 - \beta}$，故：
  $$P(X = x) = 0 + (1 - \beta)\cdot\frac{p(x)}{1 - \beta} = p(x)$$

合并三种情形，对一切 $x \in \mathcal{V}$ 均有 $P(X = x) = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$。沿投机位置 $i = 1, \dots, \gamma + 1$ 对前缀条件概率链式法则施用数学归纳法，整条输出序列的联合概率分布与直接运行 $M_p$ **完全等价**。$\blacksquare$
</div>

直观来看，Modified Rejection Sampling 的本质是一次**概率质量守恒搬运**：对于草稿模型过度自信的词元（$q(x) > p(x)$），以概率 $p(x)/q(x)$ 截断“削平”多出的部分；所有被削去的总概率质量恰好等于 $1 - \beta = D_{\text{TV}}(p, q)$，再按缺口比例 $\max(0, p(x) - q(x))$ 原封不动地分配给草稿低估的词元。

<div class="callout" markdown="1">
**工程注意 · 贪心解码（$T=0$）与随机采样（$T>0$）在硬件上的数值差异**

当温度 $T \to 0$ 时，$p(x)$ 退化为独热分布，修改拒绝采样等价于直接比对 $\tilde{x}_i \stackrel{?}{=} \arg\max p_i$（若不等则直接替换为 $\arg\max p_i$）。理论上贪心解码应保证与非投机基线 **逐 Token 完全一致（Token-Identical）**。

但在实际 GPU（FP16/BF16 Tensor Core）上，单步 Decode 的 `M=1` GEMV 与投机验证的 `M=γ+1` GEMM 在矩阵分块规约（Reduction）时的浮点累加顺序并不相同。当某个上下文中 Top-1 与 Top-2 的 logit 极为接近（例如差值 $< 10^{-3}$）时，微小的浮点舍入差异偶发会导致 `argmax` 翻转，一旦发生分叉后续上下文将出现雪崩式偏移。因此在验收测试中（如 MiniEngine M4），除了检查贪心 Token-Identity 烟雾测试外，还应结合 MMLU 精度（$\pm 1\text{ pp}$）验证随机采样的分布等价性。
</div>

---

## <span class="step-badge">Step 3</span> 期望加速公式、交互实验室与高并发 Roofline 崩溃边界

### 3.1 期望生成 Token 数与理论最优 $\gamma^*$

设各检验位置上的期望接受率近似满足独立同分布假设 $\alpha = \mathbb{E}[\beta] \in (0, 1)$（实证中代码补全与摘要常达 $0.80\text{–}0.90$，开放对话约为 $0.55\text{–}0.75$）。一轮接受的草稿数 $N_{\text{draft}} \in \{0, 1, \dots, \gamma\}$ 服从截断几何分布，加上每轮必定产出的 $1$ 个拒绝替换词元或全接受 Bonus Token，单轮期望产出的有效 Token 数（**Mean Accept Length**）为：

$$\mathbb{E}[N] = 1 + \sum_{k=1}^{\gamma} P(N_{\text{draft}} \ge k) = 1 + \sum_{k=1}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \quad (\alpha < 1)$$

记草稿模型与目标模型单步前向延迟之比为 $c = T_{\text{draft}} / T_{\text{target}}$。在低并发验证几乎免费的区域（$T_{\text{verify}}(\gamma) \approx T_{\text{target}}$），单轮延迟为 $(\gamma c + 1) T_{\text{target}}$，净墙钟加速比为：

$$S(\gamma) = \frac{\mathbb{E}[N]}{\gamma c + 1} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

注意两个极值规律：
1. **加速必要与充分条件**：考察 $\gamma = 1$ 得 $S(1) = \frac{1+\alpha}{c+1} > 1 \iff \alpha > c$。若 $\alpha \le c$，则对任意 $\gamma \ge 1$ 均有 $\sum_{k=1}^\gamma \alpha^k \le \gamma \alpha \le \gamma c$，不可能产生任何加速。
2. **严格单峰存在唯一 $\gamma^*$**：分子边际收益以 $\alpha^{\gamma+1}$ 指数衰减，分母 $\gamma c + 1$ 线性刚性增长，因此盲目增大 $\gamma$ 反而会因串行起草时间过长而拉低净加速。

用下方交互实验室调节接受率 $\alpha$、草稿步数 $\gamma$ 与成本比 $c$，观察最优拐点 $\gamma^*$ 的移动规律（提示：尝试 $c = 0.08$ 对比独立 0.6B 草稿模型，再下调至 $c = 0.02$ 体验 EAGLE-3 草稿头）：

<div data-widget="cs349d-spec-lab"></div>

### 3.2 高并发 Roofline 失效边界：为什么大 Batch 下投机解码会反向减速？

经典加速公式 $S(\gamma)$ 隐藏着一个关键前提：**验证 $\gamma + 1$ 个 Token 的耗时等于验证 $1$ 个 Token 的耗时**。在并发批大小 $B$ 较小时这完全成立；但当在线服务并发上升，单次验证需要处理的有效 Token 总数 $M = B(\gamma + 1)$ 将率先撞上 GPU 的计算屋顶（Compute Roofline），导致验证成本急剧膨胀。

<div markdown="1" class="formula-card">
<div class="box-label">Roofline Analysis · 临界验证批大小 $B^*$ 与三段式加速退化推导</div>

设目标模型 BF16 权重读取量为 $W_{\text{bytes}} = 2N$，硬件有效 HBM 带宽为 $\text{BW}_{\text{eff}}$，有效 Tensor Core 算力为 $\text{FLOPS}_{\text{eff}}$。单次前向处理 $M$ 个 Token 的线性投影总算力约为 $2NM$（忽略短序列 KV 读取占用）。定义目标模型在当前硬件上的**有效脊点批大小（Effective Ridge Batch Size）**：

$$B^*_{\text{ridge}} = \frac{\text{FLOPS}_{\text{eff}} / (2N)}{\text{BW}_{\text{eff}} / (2N)} = \frac{\text{FLOPS}_{\text{eff}}}{\text{BW}_{\text{eff}}}$$

（计入约 $60\%\text{–}75\%$ 的实际 Tensor Core 有效利用率后，H100 BF16 下 $B^*_{\text{ridge}} \approx 180\text{–}240$ tokens，L4 下约 $220\text{–}300$ tokens；长上下文 KV 读取会进一步抢占带宽或略微推移拐点）。

由 Roofline 物理定律，单次前向耗时 $T(M) = \max\left(\frac{2N}{\text{BW}_{\text{eff}}},\, \frac{2NM}{\text{FLOPS}_{\text{eff}}}\right) = T_{\text{mem}} \cdot \max\left(1, \frac{M}{B^*_{\text{ridge}}}\right)$。对比并发为 $B$ 的非投机基线耗时 $T_{\text{target}}(B)$ 与投机验证耗时 $T_{\text{verify}}(B, \gamma) = T\bigl(B(\gamma + 1)\bigr)$，定义**验证膨胀系数** $\eta(B, \gamma) = \frac{T_{\text{verify}}(B, \gamma)}{T_{\text{target}}(B)}$：

$$\eta(B, \gamma) = \frac{\max\left(1,\, \dfrac{B(\gamma + 1)}{B^*_{\text{ridge}}}\right)}{\max\left(1,\, \dfrac{B}{B^*_{\text{ridge}}}\right)} = \begin{cases} 1, & B(\gamma + 1) \le B^*_{\text{ridge}} \quad (\text{纯内存受限区：验证近似免费}) \\[8pt] \dfrac{B(\gamma + 1)}{B^*_{\text{ridge}}}, & B \le B^*_{\text{ridge}} < B(\gamma + 1) \quad (\text{过渡区：验证算力收费，收益坍塌}) \\[8pt] \gamma + 1, & B \ge B^*_{\text{ridge}} \quad (\text{纯计算受限区：验证完全按 Token 数倍增}) \end{cases}$$

由此得到任意并发 $B$ 下的广义净加速比：

$$S(B, \gamma) = \frac{\mathbb{E}[N]}{\gamma c + \eta(B, \gamma)} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)\bigl(\gamma c + \eta(B, \gamma)\bigr)}$$

**关键推论（计算受限区必然负优化定理）**：
1. **纯 Compute-Bound 区必然减速**：一旦 $B \ge B^*_{\text{ridge}}$，基线本身已经跑满计算单元，此时 $\eta(B, \gamma) = \gamma + 1$。由于 $\mathbb{E}[N] \le \gamma + 1$（且当 $\alpha < 1$ 时严格小于），净加速比满足：
   $$S_{\text{compute}}(B, \gamma) = \frac{\mathbb{E}[N]}{\gamma c + \gamma + 1} < \frac{\gamma + 1}{\gamma c + \gamma + 1} < 1$$
   此时每一个被拒绝的草稿 Token 都在白白浪费稀缺的 Tensor Core 算力，同时导致单请求 TPOT 上升与系统总吞吐（Tokens/s）下降！
2. **临界失效点早于脊点**：令 $S(B, \gamma) = 1$，在过渡区即可解出投机解码的**临界关闭批大小（Cutoff Batch Size）**：
   $$B_{\text{cutoff}} = \frac{B^*_{\text{ridge}}}{\gamma + 1}\bigl(\mathbb{E}[N] - \gamma c\bigr) < B^*_{\text{ridge}}$$
   可见当基线请求批 $B$ 尚未达到 $B^*_{\text{ridge}}$ 时，固定 $\gamma$ 的投机验证总 Token 数 $B(\gamma + 1)$ 已提前撞穿脊点并跌破盈亏线。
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
    +-------------------------------------------+------------------------+--------------------->
    0                                   B*_ridge/(γ+1)               B*_ridge
    [策略]       开启大 γ (如 5~7)               动态收缩 γ (3 -> 1)        自动旁路关闭投机 (γ = 0)
```

这就是为什么生产级推理引擎（vLLM、SGLang、TensorRT-LLM）必须部署**并发感知自适应投机调度（Dynamic Speculation）**：在低并发区间开启较长草稿窗口压榨最低 TPOT；当活跃批大小上升使 $B(\gamma + 1)$ 逼近硬件脊点时，平滑收缩 $\gamma$ 直至旁路关闭。

---

## <span class="step-badge">Step 4</span> SpecInfer 树状并行验证：ASCII 掩码图解与无损多分支采样

线性投机解码每步只押注单条路径：不仅在多峰高熵位置命中率受限，而且在低并发下仅使用 $\gamma + 1 \approx 6$ 个验证槽位，距离 $B^*_{\text{ridge}} \approx 200$ 仍有大量“免费算力窗口”闲置。**SpecInfer（Miao et al., ASPLOS 2024，`arXiv:2305.09781`）**将大语言模型重塑为**词元树并行验证器（Token Tree Verifier）**：

1. **Boost-Tuned SSMs 集成与 Token Tree 合并**：通过 Boosting 微调多个互补的小型投机模型（SSMs）并结合 Top-$k$ 分支展开，将多条候选序列按公共前缀合并为一棵**词元树（Token Tree）** $\mathcal{T}$。公共前缀只保留一个节点，消除重复验证。
2. **深度位置索引与拓扑感知因果位掩码（Topology-Aware Causal Bitmask）**：将树中 $N_{\text{tree}}$ 个节点按拓扑序展平为一维张量送入目标模型，每个节点的 RoPE 位置 ID 取 $L_{\text{ctx}} + \text{depth}(u)$（同层兄弟共享位置 ID），并构造布尔因果位掩码 $M_{\text{tree}}$ 严格屏蔽兄弟与旁系分支间的相互 Attend；结合 **Tree Attention Kernel Fusion** 一次性读取共享前缀 KV Cache。

下图完整展示了一棵 $5$ 节点 Token Tree 从拓扑结构、展平张量与深度位置索引、到拓扑因果掩码及验证后离散 KV 回滚压缩的全流程：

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

  [4] 验证后 KV 回滚与紧凑重排 (假设获胜路径为 t0 -> t2 -> t4):
      验证缓冲区槽位 : [ slot0(t0) | slot1(t1) | slot2(t2) | slot3(t3) | slot4(t4) ]
      Compact Gather :    保留        丢弃        保留        丢弃        保留
      提交后连续/分页 KV: [ slot0(t0) | slot1(t2) | slot2(t4) ]  -> seq_len = L + 3，释放多余槽位!
```

### 3.3 树状无损多分支验证与 Offloading 超高加速解析

在随机采样下，同一个父节点 $u$ 拥有多个兄弟子节点 $\mathcal{C}(u)$。SpecInfer 通过**多候选迭代残差拒绝采样**维持精确无损性：
- 初始化父节点 $u$ 处的剩余待解释目标分布 $\tilde{p} \leftarrow p_u$；
- 依次检验每个子节点 $v \in \mathcal{C}(u)$（候选词元 $x_v$，草稿提议概率 $q_v(x_v)$）：
  - 以概率 $\min\left(1, \frac{\tilde{p}(x_v)}{q_v(x_v)}\right)$ 接受 $v$，若接受则沿 $v$ 递归检验子树 $\mathcal{C}(v)$；
  - 若拒绝 $v$，将剩余分布更新为 $\tilde{p}(x) \leftarrow \text{norm}\bigl(\max(0, \tilde{p}(x) - q_v(x))\bigr)$，然后用更新后的 $\tilde{p}$ 继续检验下一兄弟节点；
- 若全部子节点均被拒绝，从最终的 $\tilde{p}(x)$ 中直接采样新词元并结束。

直观上，每拒绝一个兄弟节点就相当于把该兄弟提供的草稿概率“从目标分布中扣除”，因此所有兄弟联合起来严格满足目标分布 $p_u(x)$。从实测来看，树并行验证在**分布式 GPU 服务**中取得 **$1.5\times\text{–}2.8\times$** 加速；而在 **CPU Offloading 推理**中，由于权重需经 PCIe（约 $32\text{–}64\text{ GB/s}$）流式搬入 GPU，单步带宽墙比 HBM 严苛 $50\times\text{–}100\times$，使 $B^*_{\text{ridge}}$ 高达数千 Token，验证一整棵较宽的 Token Tree 几乎完全隐藏在 PCIe 传输时间内，从而取得了更为惊人的 **$2.6\times\text{–}3.5\times$** 端到端加速。

---

## <span class="step-badge">Step 5</span> 生产演进图解：Medusa、EAGLE-3 特征级起草与 DeepSeek MTP

在生产级部署中，独立小型草稿模型（例如以 `Qwen3-0.6B` 辅助 `Qwen3-8B`）仍受制于 $c \approx 0.06\text{–}0.15$ 的多层前向成本及小模型的表征瓶颈。2024–2026 年的工业栈普遍演进为**隐藏特征复用 + 轻量自回归头 / 原生 MTP**：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>1. 独立草稿模型（Draft Model）</h4>
    - **代表**：Leviathan (`2211.17192`)、SpecInfer、MiniEngine M4 基线
    - **机制**：完整小型 LLM 维护独立 KV Cache，输入离散 Token ID。
    - **优劣**：免训练即插即用；但成本比 $c$ 较高，且缺乏大模型深层语义。
  </div>
  <div markdown="1" class="compare-card">
    <h4>2. Medusa（并行 MLP 头）</h4>
    - **机制**：冻结目标模型，在最后层隐藏状态 $h_t$ 上挂载 $K$ 个并行 MLP 头，同时预测未来 $K$ 个位置并用静态树验证。
    - **优劣**：几乎无串行起草延迟（$c \approx 0$）；但各头彼此**条件独立**，深层联合命中率迅速下降。
  </div>
  <div markdown="1" class="compare-card">
    <h4>3. EAGLE / EAGLE-3（特征级自回归）</h4>
    - **代表**：EAGLE-3（`arXiv:2503.01840`），CS349D Bonus 选用 `AngelSlim/Qwen3-8B_eagle3`
    - **机制**：融合目标**多层隐藏特征**与上步 Token Embedding 送入**单层 Decoder**，复用目标模型 `lm_head`。
    - **优劣**：兼顾严格自回归依赖与极低 $c \approx 0.01\text{–}0.03$，显著拉高平均接受长度。
  </div>
  <div markdown="1" class="compare-card">
    <h4>4. DeepSeek Native MTP（原生多步预测）</h4>
    - **代表**：DeepSeek-V3 等前沿大模型架构
    - **机制**：在预训练期原生联合训练轻量串行 MTP 模块（融合前层隐藏状态与偏移词元 Embedding）。
    - **优劣**：推理期“零训练错配”直接使用，兼具主干表征增强与超高首步接受率（$85\%\text{–}90\%+$）。
  </div>
</div>

下图对比了独立草稿模型与 **EAGLE-3 特征级自回归起草（`arXiv:2503.01840`）** 的核心数据流差异——重点注意 EAGLE-3 如何通过**多层特征融合（Multi-Layer Fusion）**与**训练期测试自回归展开（Training-Time Test, TTT）**消除早期 EAGLE-1/2 的 L2 特征回归误差积累：

```text
[传统独立草稿模型] (Token-Level, 28~36 层小模型, c ≈ 0.08~0.15)
  Token_t ──> [Embed] ──> [28层小Transformer + 独立KV] ──> [独立/共享 lm_head] ──> q_1(x) ──> 串行 γ 步

[EAGLE-3 特征级自回归草稿头] (Feature-Level, 单层Decoder + 共享目标 lm_head, c ≈ 0.01~0.03)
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

## <span class="step-badge">Step 6</span> MiniEngine Milestone 4（Track 2）实战全链路指南

在 **CS349D-MiniEngine** 中，本讲理论直接落地为 **[Milestone 4 Track 2（Speculative Decoding）](../milestone4-advanced/)**。你需要在 Milestone 3 引擎（Continuous Batching + PagedAttention + Chunked Prefill + Radix Prefix Cache + CUDA Graph）基础上，以 `Qwen/Qwen3-8B` 为目标模型、`Qwen/Qwen3-0.6B` 为草稿模型接通完整投机路径：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

### 必须死守的四大引擎不变量（Engine Invariants）

1. **词表与 Tokenizer 严格对齐（Vocab Parity）**：`Qwen3-0.6B` 与 `Qwen3-8B` 共享完全相同的词表与 Tokenizer，确保任意草稿位置上的概率向量 $q_i$ 与 $p_i$ 可直接逐索引对齐运算。
2. **双端 KV Cache 状态同步与精确回滚**：
   - **目标模型（Paged KV Pool）**：验证前按需预留容纳 $K + 1$ 个新 Token 的物理页槽位；若最终仅接受了 $a \in [0, K]$ 个草稿（合计推进 $a + 1$ 个有效 Token），必须将逻辑长度 `seq_len` 减去多余的 $K - a$ 个槽位，并立刻将不再包含有效 Token 的末尾空物理页退还全局空闲页链表（Free List）。
   - **草稿模型 KV 状态**：草稿显存极小，可使用独立连续张量或轻量分页池；在回滚截断被拒绝的后缀槽位后，**必须注意将目标模型新产出的替换 Token（或全接受时的 Bonus Token）补入草稿模型的下一步输入**，保证两者上下文状态零漂移（Zero Drift）。
3. **Chunked Prefill 与 Radix Prefix Cache 协同安全**：
   - 投机解码**仅在 Decode 阶段激活**；Prefill（含 Chunked Prefill）由目标模型按 M3 路径推进，请求首次转入 Decode 时同步为草稿模型执行一次轻量 Prefill 对齐历史 KV。
   - **Radix 前缀树提交锁**：处于“预分配待验证”或“已回滚”状态的临时物理页严禁注册进全局 `radix_cache.py`；只有经过目标模型验证确认接受并填满的物理页，才允许计算哈希并插入前缀树共享给其他并发请求。
4. **固定验证步长与 CUDA Graph 捕获**：草稿模型的单步前向（`seq_len_step = 1`）与目标模型的固定批量验证前向（`seq_len_step = K + 1`）均应纳入 CUDA Graph 捕获范围，避免 Python 调度与核启动开销（Launch Overhead）抵消草稿加速收益。

<div class="callout" markdown="1">
**MiniEngine M4 Track 2 高频 Bug 排查清单与验收门槛**

- **三大高频隐蔽 Bug**：
  1. **草稿上下文漏喂（1-Token Drift）**：当第 $k$ 位拒绝并由目标模型重采样得到新词元 $x_{t+k}$ 时，草稿模型在上一轮起草时只见过 $\tilde{x}_k$ 而非 $x_{t+k}$；当全部 $K$ 位接受并获得 Bonus Token $x_{t+K+1}$ 时，草稿模型同样尚未处理 $\tilde{x}_K$ 之后的 $x_{t+K+1}$。下一轮起草前必须把最新的已确认尾部词元补算入草稿 KV Cache！
  2. **草稿 RoPE 位置错位**：草稿 KV 回滚时若只截断张量切片却未同步更新草稿的 `position_ids` / `seq_len`，会导致后续所有草稿位置编码整体偏移，$a$ 断崖式跌回 $0$。
  3. **Radix Cache 脏页污染**：若在目标前向写入 KV 槽位的同时就将物理页写入 Radix 树，一旦被拒绝或部分接受，并发请求会命中未确认或被覆盖的脏 KV 数据。
- **验收标准（L4 GPU, `Qwen/Qwen3-8B`）**：
  - **Full Credit**：贪心解码（`temperature=0`）与非投机路径 **Token-Identical**；随机采样 MMLU `bench_accuracy` 偏差 **$\le \pm 1\text{ pp}$**；`bench_serving`（WildChat-style, concurrency=1）平均接受长度 **$\ge 2.0$**；每 Token 目标模型前向次数降至 $1/\bar{L}_{\text{accept}} \le 0.5$。
  - **Bonus 方向（三选一）**：**(a)** 实现 SpecInfer 风格的 **Tree Verification** 并展示超越线性草稿的平均接受长度；**(b)** 接入 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) 实现 **EAGLE-3 轻量草稿头**并与 0.6B 对比 $c$ 与 TPOT；**(c)** 在 concurrency=1 下取得 **$\ge 20\%$ 的真实 TPOT 下降**并定量解释最优 $K^*$ 的硬件物理成因。
</div>

---

## <span class="step-badge">Step 7</span> 深度推导与自测思考题

{% details 思考题 1：离散词表下的修改拒绝采样与 SpecInfer 树残差验证手工推演 %}
**题目**：设离散词表仅含四个 Token $\mathcal{V} = \{A, B, C, D\}$。在某解码位置 $u$，目标模型真实分布为 $p_u = (0.45, 0.30, 0.15, 0.10)$。
1. **单链修改拒绝采样**：若草稿分布为 $q = (0.20, 0.50, 0.30, 0.00)$，计算单步接受率 $\beta$、总变差距离 $D_{\text{TV}}(p_u, q)$、归一化残差分布 $p'(x)$，并验证对 $D$（$q(D)=0$）及所有 Token 最终输出概率严格等于 $p_u$。
2. **SpecInfer 多分支树迭代验证**：若节点 $u$ 下展开了两个兄弟候选子节点 $v_1 = B$（记录草稿概率 $q_{v_1}(B)=0.50$，其余分布 $q_{v_1}=(0.20, 0.50, 0.30, 0.00)$）与 $v_2 = A$（独立兄弟分支由另一 SSM 给出 $q_{v_2}=(0.60, 0.20, 0.10, 0.10)$）。当 $v_1$ 被拒绝后，写出更新后的动态剩余目标分布 $\tilde{p}$，并计算此时检验第二个兄弟 $v_2 = A$ 的接受概率。

**解答**：
1. **单链验证**：
   - 总变差距离：$D_{\text{TV}}(p_u, q) = \frac{1}{2}(|0.45-0.20| + |0.30-0.50| + |0.15-0.30| + |0.10-0.00|) = \frac{1}{2}(0.25 + 0.20 + 0.15 + 0.10) = \mathbf{0.35}$。
   - 总体接受率：$\beta = \sum_{x} \min(p_u(x), q(x)) = 0.20 + 0.30 + 0.15 + 0.00 = \mathbf{0.65} = 1 - D_{\text{TV}}(p_u, q)$。
   - 未归一化残差：$\max(0, p_u - q) = (0.25, 0, 0, 0.10)$，总质量 $0.35 = 1 - \beta$。故归一化残差分布为：
     $$p' = \left(\frac{0.25}{0.35},\, 0,\, 0,\, \frac{0.10}{0.35}\right) = \left(\frac{5}{7},\, 0,\, 0,\, \frac{2}{7}\right)$$
   - 逐点概率验证：
     - $P(X=A) = 0.20 \cdot 1 + 0.35 \cdot \frac{0.25}{0.35} = 0.45 = p_u(A)$；
     - $P(X=B) = 0.50 \cdot \frac{0.30}{0.50} + 0.35 \cdot 0 = 0.30 = p_u(B)$；
     - $P(X=C) = 0.30 \cdot \frac{0.15}{0.30} + 0.35 \cdot 0 = 0.15 = p_u(C)$；
     - $P(X=D) = 0 + 0.35 \cdot \frac{0.10}{0.35} = 0.10 = p_u(D)$（草稿完全漏掉的 $D$ 由残差分布精确补回）。
2. **SpecInfer 兄弟迭代验证**：
   - 第一步检验 $v_1 = B$ 时，其接受概率为 $\min(1, p_u(B)/q_{v_1}(B)) = 0.30 / 0.50 = 0.60$。
   - 一旦 $v_1$ 被拒绝，剩余未解释的目标分布 $\tilde{p}$ 直接就是第一步求出的残差分布：
     $$\tilde{p} = \text{norm}\bigl(\max(0, p_u - q_{v_1})\bigr) = \left(\frac{5}{7},\, 0,\, 0,\, \frac{2}{7}\right) \approx (0.7143,\, 0,\, 0,\, 0.2857)$$
   - 接着检验第二个兄弟节点 $v_2 = A$：此时以 $\tilde{p}$ 作为目标分布，故 $v_2$ 的接受概率为：
     $$\min\left(1, \frac{\tilde{p}(A)}{q_{v_2}(A)}\right) = \min\left(1, \frac{0.7143}{0.60}\right) = \mathbf{1.0}$$
     （若该兄弟继续被拒绝，再进一步用 $\tilde{p} - q_{v_2}$ 迭代扣除，直到底部无子节点时从最终残差重采样，全程严格保持边际分布为 $p_u$）。
{% enddetails %}

{% details 思考题 2：最优草稿步数 $\gamma^*$、盈亏平衡 $\alpha_{\min}$ 与高并发 Roofline 失效阈值计算 %}
**题目**：在单卡部署 BF16 目标模型，测得其有效脊点批大小为 $B^*_{\text{ridge}} = 200$ tokens。若采用轻量化草稿配置，测得单步接受率 $\alpha = 0.80$、草稿相对开销 $c = 0.08$（设草稿模型始终处于内存受限区）。
1. 在 $B = 1$ 的低并发场景下，比较 $\gamma \in \{3, 5, 7, 9\}$ 的期望接受长度 $\mathbb{E}[N]$ 与净加速比 $S(1, \gamma)$，确定最优步数 $\gamma^*$，并求出任意 $\gamma \ge 1$ 下能实现净加速的最小接受率 $\alpha_{\min}$。
2. 固定 $\gamma = 5$，分别计算批大小 $B = 16$、$B = 80$、$B = 220$ 下的验证膨胀系数 $\eta(B, 5)$ 与净加速比 $S(B, 5)$，并求解应当自动关闭投机解码的临界批大小 $B_{\text{cutoff}}$。

**解答**：
1. **低并发最优步数与盈亏下限**：
   代入 $\mathbb{E}[N] = \frac{1 - 0.80^{\gamma+1}}{0.20}$ 与 $S(1, \gamma) = \frac{\mathbb{E}[N]}{0.08\gamma + 1}$：
   - $\gamma = 3$：$\mathbb{E}[N] = \frac{1 - 0.4096}{0.20} = 2.952$，耗时 $1.24\times$，$S = 2.952 / 1.24 = \mathbf{2.38\times}$；
   - $\gamma = 5$：$\mathbb{E}[N] = \frac{1 - 0.262144}{0.20} = 3.689$，耗时 $1.40\times$，$S = 3.689 / 1.40 = \mathbf{2.64\times}$；
   - $\gamma = 7$：$\mathbb{E}[N] = \frac{1 - 0.1678}{0.20} = 4.161$，耗时 $1.56\times$，$S = 4.161 / 1.56 = \mathbf{2.667\times}$（约 $2.67\times$）；
   - $\gamma = 9$：$\mathbb{E}[N] = \frac{1 - 0.1074}{0.20} = 4.463$，耗时 $1.72\times$，$S = 4.463 / 1.72 = \mathbf{2.59\times}$。
   （补充校验 $\gamma = 6$：$\mathbb{E}[N] = \frac{1 - 0.80^7}{0.20} = 3.951$，耗时 $1.48\times$，$S(1, 6) = 3.951 / 1.48 = \mathbf{2.670\times}$；$\gamma = 8$：$4.329/1.64 = 2.64\times$。在整数步长中 **$\gamma^* = 6$** 达到全局峰值 $2.670\times$，而在测试集 $\{3, 5, 7, 9\}$ 中 $\gamma = 7$ 最高）。
   盈亏平衡底线由 $\gamma = 1$ 决定：$S(1, 1) = \frac{1 + \alpha}{c + 1} > 1 \iff \alpha > c = \mathbf{0.08}$。若 $\alpha \le 0.08$，则无论 $\gamma$ 取何值都不可能加速。
2. **高并发 Roofline 退化与关闭阈值（$\gamma = 5, \mathbb{E}[N] = 3.689, \gamma c = 0.40$）**：
   - **$B = 16$**：验证总 Token 数 $M = 16 \times 6 = 96 \le 200$，纯内存受限区，$\eta = 1.0$，$S(16, 5) = \frac{3.689}{0.40 + 1.0} = \mathbf{2.64\times}$；
   - **$B = 80$**：验证总 Token 数 $M = 80 \times 6 = 480 > 200$，而基线 $B = 80 \le 200$，进入过渡区，$\eta = \frac{480}{200} = 2.40$，$S(80, 5) = \frac{3.689}{0.40 + 2.40} = \mathbf{1.32\times}$（加速已腰斩）；
   - **$B = 220$**：基线与验证均大于 $200$，进入纯计算受限区，$\eta = \gamma + 1 = 6.0$，$S(220, 5) = \frac{3.689}{0.40 + 6.0} = \mathbf{0.58\times}$（吞吐与延迟双双恶化 $42\%$！）。
   - **求解临界关闭批大小 $B_{\text{cutoff}}$**：在过渡区令 $S(B, 5) = 1$：
     $$B_{\text{cutoff}} = \frac{B^*_{\text{ridge}}}{\gamma + 1}(\mathbb{E}[N] - \gamma c) = \frac{200}{6}(3.689 - 0.40) \approx \mathbf{109.6}$$
     即批大小一旦超过约 **$109$**（仅为基线计算脊点 $200$ 的一半左右），固定 $\gamma = 5$ 的投机解码便不再盈利，调度器必须开始降 $\gamma$ 或关闭投机。
{% enddetails %}

{% details 思考题 3：Continuous Batching + PagedAttention 下的异构接受长度与 KV 回滚工程设计 %}
**题目**：在支持 Continuous Batching、PagedAttention 与 Radix Prefix Cache 的服务引擎中（如 MiniEngine Milestone 4），同一个 Decode Batch 内包含多条并发请求。一轮投机验证（$K = 5$）后，请求 A 接受了全部 $5$ 个草稿 Token（加上 Bonus Token 共推进 $6$ 步），而请求 B 在第 $1$ 个草稿处即被拒绝（仅推进了 $1$ 个替换 Token）。请从**目标 Paged KV 池回滚、草稿状态对齐与 CUDA Graph 兼容性、Radix 树安全**三个维度给出完整工程解决方案。

**解答**：
1. **目标 Paged KV Pool 零拷贝回滚**：
   - 验证前，调度器为每条活跃请求预留最多可容纳 $K + 1 = 6$ 个新 Token 的逻辑槽位（若跨过 `page_size=32` 边界则预分配新物理页并追加到请求私有的 `block_table`）。
   - 验证后，请求 B 仅前 $1$ 个槽位有效，尾部 $5$ 个槽位作废。由于 PagedAttention 依靠每条请求的 `seq_len` 与 `block_table` 访问 KV，**无需任何显存数据拷贝**：只需将请求 B 的 `seq_len` 减 $5$；如果回退后的 `ceil(seq_len / page_size)` 小于当前 `len(block_table)`，立刻把尾部多余空页弹出 `block_table` 并归还全局 Free List 即可。
2. **草稿 KV 对齐与固定形状 CUDA Graph 兼容**：
   - **双状态同步**：请求 B 被替换了 $1$ 个新 Token $x_{t+1}$，草稿模型上一轮从未处理过这个新 Token；请求 A 获得了额外的 Bonus Token $x_{t+6}$，草稿模型上一轮也只处理到了 $\tilde{x}_5$。引擎在下一轮起草前需对草稿模型做一次轻量的 1-step/2-step 状态追平（或统一在起草循环前把上一轮最后提交的待编码词元喂给草稿），防止草稿与目标上下文出现 1-token 错位。
   - **固定张量形状捕获**：只要本轮所有活跃请求采用相同的超参数 $K$，目标模型每轮验证的输入张量形状始终是齐整的 $(B, K + 1)$（配合 FlashInfer / PagedAttention 读取变长历史前缀 `cu_seqlens_k`），因此可以直接对常见并发档位 $B$ 捕获静态 CUDA Graph。
3. **Radix Prefix Cache 写回不变量**：
   - 严禁在“验证前”或“验证过程中”将投机预分配页挂载到全局 Radix 前缀树中；只有在本轮验证、拒绝采样与尾部页回滚彻底完成后，才允许对**完全填满且全部经过目标模型验证确认**的物理页计算 Prefix Hash 并安全插入 Radix 树，彻底杜绝并发请求的脏读或前缀缓存污染。
{% enddetails %}

---

<div markdown="1" class="takeaway">
**本讲核心总结（Key Takeaways）**

1. **硬件本质**：投机解码不是减少总 FLOPs 的算法，而是**用低并发下闲置的 Tensor Core 算力换取 HBM 权重搬运次数的成倍减少**；一旦并发总验证 Token 数 $B(\gamma + 1)$ 跨越有效脊点 $B^*_{\text{ridge}}$（临界点 $B_{\text{cutoff}} < B^*_{\text{ridge}}$），净加速比必然跌破 $1.0\times$，必须动态降 $\gamma$ 或关闭。
2. **数学无损保证**：Leviathan et al. 的修改拒绝采样通过将高估词元削去的概率质量精准转移至归一化残差分布 $p'(x) = \text{norm}(\max(0, p - q))$，使单步接受率等于 $1 - D_{\text{TV}}(p, q)$，并严格保证了输出分布与目标模型 $p(x)$ 数学恒等。
3. **从单链到树状与特征空间**：SpecInfer 利用 Boosted SSMs 与拓扑感知因果树掩码（Depth-based RoPE + 祖先位掩码）在单次前向中并行验证 Token Tree；而现代生产系统（EAGLE-3、DeepSeek Native MTP）通过直接复用目标多层隐藏特征与共享 `lm_head`，将草稿开销 $c$ 压低至 $0.01\text{–}0.03$ 并突破了独立小模型的接受率上限。
4. **MiniEngine M4 落地要诀**：实现 Track 2 的核心在于守住词表对齐、目标/草稿双端 KV 精确回滚与补喂、Radix 树验证后提交三项工程不变量，并用贪心 Token-Identity 与 MMLU $\pm 1\text{ pp}$ 双重校验守住无损底线。
</div>
