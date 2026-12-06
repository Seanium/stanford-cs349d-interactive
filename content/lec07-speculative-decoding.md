在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）的课程排期中，第 7 讲（Mon Apr 20：**Speculative Decoding**，同步为 **Milestone 1** 提交节点）承接模块 I（[Lecture 02：分布式推理并行](../lec02-parallelism/)、[Lecture 03：现代推理引擎](../lec03-serving-engines/)、[Lecture 05：批处理演进](../lec05-batching/) 与 [Lecture 06：PD 分离](../lec06-disaggregation/)）构建的高吞吐服务底座，正式开启模块 II 的低延迟解码加速专题。批量调度与 PD 分离可以显著放大系统总吞吐量，却无法突破单条请求在自回归解码（Autoregressive Decode）阶段面临的物理延迟墙——生成 $K$ 个 Token 仍必须串行执行 $K$ 次目标模型前向传播。

本讲精读两篇确立投机解码算法与系统架构基石的必读论文：Google Research 提出的 **Speculative Decoding**（Leviathan et al., ICML 2023，[`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)）与 CMU/Stanford 提出的 **SpecInfer**（Miao et al., ASPLOS 2024，[`arXiv:2305.09781`](https://arxiv.org/abs/2305.09781)），延伸至现代生产引擎广泛部署的 **Medusa**、**EAGLE / EAGLE-3**（[`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)）与 **DeepSeek Native MTP**，并完整映射到课程实战项目 **CS349D-MiniEngine** 的 [Milestone 4（Track 2：Speculative Decoding）](../milestone4-advanced/)。核心机制借鉴处理器微架构中的**分支预测与投机执行**（Speculative Execution）：利用极低开销的草稿机制预测后续多个候选 Token，再利用目标模型在**单次前向传播**内并行验证全部候选位置，并通过数学上**严格无损的修改拒绝采样**保证输出序列的联合概率分布与原始目标模型完全恒等。

---

## 1. 自回归解码的物理瓶颈与投机执行第一性原理

### 1.1 串行数据依赖链与低并发屋顶线（Roofline）定量诊断

给定历史上下文前缀 $x_{\le t} = (x_1, \dots, x_t)$，标准自回归 Transformer 模型 $M_p$ 生成下一个 Token $x_{t+1}$ 必须完整经历“前向计算条件分布 $p(x_{t+1} \mid x_{\le t}) \to$ 采样确定 $x_{t+1} \to$ 将 $x_{t+1}$ 喂入下一步计算 $p(x_{t+2} \mid x_{\le t+1})$”的严格串行依赖链。这意味着每推进 $1$ 个生成步，就至少需要执行 $1$ 次完整的目标模型权重读取。

从硬件屋顶线（Roofline）视角建模，设稠密 Transformer 目标模型的非嵌入参数量为 $N$，权重与 KV Cache 均采用 BF16/FP16 存储（每元素 $b = 2\text{ Bytes}$），并发批大小为 $B$，平均历史上下文长度为 $L$，单 Token 全层 KV Cache 体积为 $c_{\text{kv}} = 2 N_{\text{layers}} H_{\text{kv}} d_h b$。在单步 Decode 前向中：

- **线性投影与注意力总计算量**：约 $2NB + 4 B L N_{\text{layers}} H_q d_h$ FLOPs（短上下文或大参数模型下由线性投影项 $2NB$ 主导）；
- **HBM 总访存量**：必须读取全部模型权重 $2N$ Bytes，并读取每个活跃请求的历史 KV Cache $B \cdot L \cdot c_{\text{kv}}$ Bytes；
- **算术强度**（Arithmetic Intensity）：

$$I_{\text{decode}}(B, L) = \frac{2NB + 4 B L N_{\text{layers}} H_q d_h}{2N + B L c_{\text{kv}}}$$

当系统处于低并发单请求场景（$B = 1$）且上下文长度未达到十万级（$L c_{\text{kv}} \ll 2N$）时，所有线性层（QKV、Output 投影与 FFN）退化为单 Token 的矩阵-向量乘（GEMV），算术强度塌缩至理论下界：

$$I_{\text{decode}}(B = 1) \approx \frac{2N\text{ FLOPs}}{2N\text{ Bytes}} = 1\text{ FLOP/Byte}$$

将这一数值与主流 GPU 硬件以及 CPU 参数卸载（Offloading）架构的算力-带宽脊点（Ridge Point，$I_{\text{ridge}} = \text{Peak FLOPS} / \text{Memory Bandwidth}$）并排对照：

| 部署硬件平台 | 稠密 BF16/FP16 峰值算力 | 权重搬运有效带宽 | 硬件理论脊点 $I_{\text{ridge}}$ | $B=1$ Decode 算力利用率上限 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM**（80 GB HBM3） | $989\text{ TFLOPS}$ | $3.35\text{ TB/s}$（HBM3） | $\approx 295\text{ FLOPs/Byte}$ | $\approx 0.34\%$ |
| **NVIDIA A100 SXM**（80 GB HBM2e） | $312\text{ TFLOPS}$ | $2.04\text{ TB/s}$（HBM2e） | $\approx 153\text{ FLOPs/Byte}$ | $\approx 0.65\%$ |
| **NVIDIA L4**（24 GB GDDR6，CS349D 实验卡） | $121\text{ TFLOPS}$ | $0.30\text{ TB/s}$（GDDR6） | $\approx 403\text{ FLOPs/Byte}$ | $\approx 0.25\%$ |
| **GPU + CPU DRAM 权重卸载**（PCIe Gen4 x16） | $312\text{–}989\text{ TFLOPS}$ | $\approx 25\text{–}32\text{ GB/s}$（PCIe） | $\approx 10{,}000\text{–}30{,}000\text{ FLOPs/Byte}$ | $< 0.01\%$ |

由于 $I_{\text{decode}}(B=1) \ll I_{\text{ridge}}$，低并发自回归解码深陷极端的**显存带宽受限**（Memory-Bandwidth-Bound）区间——GPU 上超过 $99\%$ 的 Tensor Core 算力在等待 HBM 搬运权重的过程中白白空转。这一物理不对称性恰恰为投机解码创造了零边际成本的并行验证窗口：只要单次前向的批处理 Token 数 $M$ 仍位于硬件脊点左侧，将单 Token GEMV 扩展为同时计算 $\gamma + 1$ 个 Token 的小批量 GEMM，**模型权重的 HBM 读取次数仍严格为 $1$ 次，单次前向的墙钟耗时几乎不增加**。

### 1.2 从处理器分支预测到 LLM 投机执行

在现代乱序超标量 CPU 微架构中，面对尚未求值的条件分支指令，指令发射单元不会原地停顿等待结果，而是调用廉价的**分支预测器**（Branch Predictor）推测后续控制流并提前并行执行指令；待分支条件解析完成后，命中路径的微操作按序提交（Commit），预测失误路径则立即冲刷流水线并回滚微架构状态。

**投机解码**（Speculative Decoding）在 LLM 推理系统中实现了与处理器投机执行严格同构的四元组映射：

| 处理器微架构原语 | 投机解码系统对应组件 | 核心工程语义与一致性契约 |
| :--- | :--- | :--- |
| 分支预测器（Branch Predictor） | **草稿器**（Draft Model $M_q$ / EAGLE 头 / MTP 模块） | 参数量极小或仅单层特征头，以极低时间成本 $T_{\text{draft}} \ll T_{\text{target}}$ 串行生成 $\gamma$ 个候选 Token |
| 超标量并行执行（Speculative Issue） | **目标模型单次批量验证**（Parallel Verification） | 利用因果注意力掩码的序列并行性，单次前向传播并行产出 $\gamma + 1$ 个位置的真实分布 $p_1, \dots, p_{\gamma+1}$ |
| 重排序缓冲提交（ROB Commit） | **无损修改拒绝采样**（Modified Rejection Sampling） | 保留最长通过检验的前缀，在首个拒绝位置从残差分布精确重采样，确保分布零偏移 |
| 流水线冲刷与状态恢复（Pipeline Flush） | **双端 KV Cache 回滚**（KV Rollback / Compaction） | 截断目标模型与草稿模型尾部的无效 KV 槽位并释放空闲物理页，防止脏状态污染后续解码与前缀树 |

---

## 2. 论文精读一：Speculative Decoding（Leviathan et al., ICML 2023）

**必读论文**：Yaniv Leviathan, Matan Kalman, Yossi Matias（Google Research），*Fast Inference from Transformers via Speculative Decoding*，ICML 2023，[`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)。

### 2.1 研究动机与双重核心洞察

标准自回归推理将生成序列中的每一个 Token 不分难易地交由数十亿至数千亿参数的目标模型 $M_p$ 串行计算。Leviathan 等人指出这一范式的根本低效，并提炼出两条支撑投机解码的核心洞察：

1. **困难语言任务中的易近似子任务**：即便是机器翻译、长文档摘要或复杂代码生成等高难度任务，输出序列中依然充斥着大量句法衔接词、固定搭配、局部重复实体与高置信度延续片段。一个参数量小一到两个数量级、前向延迟极低的近似模型（Approximation / Draft Model）$M_q$ 足以在这些位置高度逼近目标模型 $M_p$ 的条件概率分布。
2. **并行验证与无损采样的协同加速**：自回归 Transformer 天然支持在单次前向传播中沿着序列维度并行评估多个前缀位置。将 $M_q$ 串行产出的 $\gamma$ 个草稿 Token 连同最后一个已确认 Token 一次性送入 $M_p$，借助内存受限区的空闲算力并行验证，再配合新型无损拒绝采样方案，可在**不重新训练、不修改目标模型任何架构与权重、且完全不改变输出概率分布**的前提下，实现多倍墙钟加速。

### 2.2 Algorithm 1：投机采样完整算法流程

设目标模型为 $M_p$（真实条件分布记为 $p$），近似草稿模型为 $M_q$（草稿条件分布记为 $q$），超参数 $\gamma \in \mathbb{Z}^+$ 表示每轮投机起草的候选步数（Lookahead）。在当前已确认前缀 $x_{\le t}$ 基础上，单轮投机解码由“串行起草—并行验证—顺序拒绝采样与奖励词元—状态回滚”四步组成：

<div class="algorithm" markdown="1">
**Algorithm 1：SpeculativeDecodingStep（Leviathan et al., 2023）**

**输入**：目标模型 $M_p$、草稿模型 $M_q$、已确认前缀 $x_{\le t}$、草稿步数 $\gamma \in \mathbb{Z}^+$。

1. **串行起草**（Autoregressive Drafting）：对 $i = 1, \dots, \gamma$ 串行执行草稿模型前向传播：
   - 计算并缓存草稿条件分布 $q_i(x) \leftarrow M_q(x \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1})$；
   - 采样候选词元 $\tilde{x}_i \sim q_i(x)$。
2. **目标模型单次并行验证**（Parallel Target Verification）：将当前末尾确认词元与全部 $\gamma$ 个候选词元拼接为长度 $\gamma + 1$ 的输入块 $(x_t, \tilde{x}_1, \dots, \tilde{x}_\gamma)$，调用目标模型 $M_p$ 执行**一次**前向传播，并行产出 $\gamma + 1$ 个真实条件分布：
   $$p_i(x) \leftarrow M_p(x \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1}), \qquad i = 1, 2, \dots, \gamma + 1$$
3. **顺序检验与修改拒绝采样**（Modified Rejection Sampling）：
   - 独立生成 $\gamma$ 个均匀随机数 $r_1, \dots, r_\gamma \sim \text{Uniform}(0, 1)$；
   - 确定首个被拒绝的位置 $n$，即满足 $\forall j < n,\; r_j \le \frac{p_j(\tilde{x}_j)}{q_j(\tilde{x}_j)}$ 的最大有效前缀长度 $n - 1$（其中 $n \in \{1, \dots, \gamma + 1\}$）：
     - 从 $i = 1$ 到 $\gamma$ 依次检验：若 $r_i \le \min\!\left(1, \frac{p_i(\tilde{x}_i)}{q_i(\tilde{x}_i)}\right)$，则**接受** $x_{t+i} \leftarrow \tilde{x}_i$；
     - 一旦在位置 $i = n \le \gamma$ 首次出现 $r_n > \frac{p_n(\tilde{x}_n)}{q_n(\tilde{x}_n)}$，立即**拒绝** $\tilde{x}_n$ 并丢弃后续全部草稿 $\tilde{x}_{n+1}, \dots, \tilde{x}_\gamma$，构造归一化残差分布：
       $$p'_n(x) = \text{norm}\!\bigl(\max(0,\; p_n(x) - q_n(x))\bigr)$$
       从中重采样替换词元 $x_{t+n} \sim p'_n(x)$ 并终止检验循环。
4. **奖励词元**（Bonus Token）：若全部 $\gamma$ 个草稿均获通过（$n = \gamma + 1$），直接从目标模型已并行算出的第 $\gamma + 1$ 个分布中免费采样一个额外词元 $x_{t+\gamma+1} \sim p_{\gamma+1}(x)$。
5. **提交与 KV 回滚**：向输出序列提交 $n$ 个新确认词元 $x_{t+1}, \dots, x_{t+n}$，并将 $M_p$ 与 $M_q$ 的 KV Cache 精确截断对齐至逻辑长度 $t + n$。
</div>

该算法满足一条关键的**确定性推进不变量**：无论草稿预测准确与否，每执行 $1$ 轮 `SpeculativeDecodingStep` 至少严格推进 **$1$ 个有效 Token**（即使第 $1$ 位 $\tilde{x}_1$ 被拒绝，仍会从残差分布 $p'_1$ 采出有效的 $x_{t+1}$），至多推进 **$\gamma + 1$ 个有效 Token**（全部 $\gamma$ 个草稿命中再叠加第 $\gamma + 1$ 位的 Bonus Token）。

下面给出单步验证与修改拒绝采样的 PyTorch 参考实现，明确呈现浮点数值保护（`clamp_min`）与 Bonus Token 路径的边界逻辑：

```python
import torch

def speculative_verify_step(
    draft_tokens: torch.Tensor,   # shape: [gamma], int64
    draft_probs: torch.Tensor,    # shape: [gamma, vocab_size], float32
    target_probs: torch.Tensor,   # shape: [gamma + 1, vocab_size], float32
) -> tuple[list[int], int]:
    """
    执行单请求的严格无损修改拒绝采样（Algorithm 1）。
    返回: (accepted_and_new_tokens, num_accepted_drafts)
    """
    gamma = draft_tokens.shape[0]
    accepted: list[int] = []

    # 预先抽出每个位置上草稿候选词元对应的目标概率与草稿概率
    idx = torch.arange(gamma, device=draft_tokens.device)
    p_vals = target_probs[idx, draft_tokens]            # p_i(\tilde{x}_i)
    q_vals = draft_probs[idx, draft_tokens].clamp_min(1e-12)  # q_i(\tilde{x}_i)
    accept_ratios = torch.minimum(torch.ones_like(p_vals), p_vals / q_vals)
    rand_u = torch.rand(gamma, device=draft_tokens.device, dtype=torch.float32)

    for i in range(gamma):
        if rand_u[i] <= accept_ratios[i]:
            accepted.append(int(draft_tokens[i].item()))
        else:
            # 首次拒绝：从归一化残差分布 p'(x) = norm(max(0, p_i(x) - q_i(x))) 重采样
            residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
            residual_sum = residual.sum()
            if residual_sum > 0:
                residual = residual / residual_sum
            else:
                # 极端数值下溢兜底（理论上拒绝仅发生在 p_i != q_i 时）
                residual = target_probs[i]
            replacement = int(torch.multinomial(residual, num_samples=1).item())
            accepted.append(replacement)
            return accepted, i

    # 全部 gamma 个草稿均被接受：免费从 p_{gamma+1} 采样 Bonus Token
    bonus = int(torch.multinomial(target_probs[gamma], num_samples=1).item())
    accepted.append(bonus)
    return accepted, gamma
```

### 2.3 定理 1：无损修改拒绝采样的完整数学证明

投机解码最核心的理论贡献在于**定理 1（Exact Distributional Equivalence）**：只要在单步拒绝采样中将高估词元被拒绝的概率质量精准转移给被低估词元的残差分布，最终输出的每一个 Token 乃至整条生成序列的概率分布，都与直接运行目标模型 $M_p$ **严格相等，没有任何近似误差**。

**定理 1（无损分布等价性）**：设离散词表 $\mathcal{V}$ 上给定任意目标概率分布 $p(x)$ 与草稿概率分布 $q(x)$（满足 $\sum_{x \in \mathcal{V}} p(x) = \sum_{x \in \mathcal{V}} q(x) = 1$ 且 $p(x), q(x) \ge 0$）。定义随机输出 $X \in \mathcal{V}$ 如下：
1. 先从草稿分布采样候选 $\tilde{x} \sim q$；
2. 若以条件接受概率 $A(\tilde{x}) = \min\!\left(1, \frac{p(\tilde{x})}{q(\tilde{x})}\right)$ 接受（对 $q(\tilde{x}) = 0$ 的零概率事件约定其不发生），则输出 $X = \tilde{x}$；
3. 否则（以总拒绝概率 $1 - \beta$ 拒绝），从残差分布 $p'(x) = \text{norm}\!\bigl(\max(0, p(x) - q(x))\bigr)$ 采样并输出 $X$。

则对词表中的任意词元 $x \in \mathcal{V}$，恒有：

$$P(X = x) = p(x)$$

**证明**：

**第一步：确立单步边缘接受概率 $\beta$ 与总变差距离的恒等关系。**

因为候选词元 $\tilde{x}$ 由 $q$ 采样产生，所有满足 $q(x') = 0$ 的词元绝不会被采出，对接受率求和的贡献为 $0$。对全词表 $\mathcal{V}$ 求全概率，得到单步边缘接受率 $\beta$：

$$\beta = P(\text{accept}) = \sum_{x' \in \mathcal{V}:\, q(x') > 0} q(x') \min\!\left(1, \frac{p(x')}{q(x')}\right) = \sum_{x' \in \mathcal{V}} \min\!\bigl(p(x'), q(x')\bigr)$$

应用实数恒等式 $\min(a, b) = \frac{a + b - |a - b|}{2}$ 及分布归一化条件 $\sum_{x' \in \mathcal{V}} p(x') = \sum_{x' \in \mathcal{V}} q(x') = 1$：

$$\beta = \frac{1}{2}\sum_{x' \in \mathcal{V}} p(x') + \frac{1}{2}\sum_{x' \in \mathcal{V}} q(x') - \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')| = 1 - D_{\text{TV}}(p, q)$$

其中 $D_{\text{TV}}(p, q) = \frac{1}{2}\sum_{x' \in \mathcal{V}} |p(x') - q(x')| \in [0, 1]$ 为分布 $p$ 与 $q$ 之间的**总变差距离**（Total Variation Distance，又称 $L_1$ 统计距离）。当且仅当 $p \equiv q$ 时，$\beta = 1$，算法以概率 $1$ 接受草稿且永不进入拒绝分支，此时 $P(X = x) = q(x) = p(x)$ 显然成立。下文仅需考察 $\beta < 1$（即 $p \not\equiv q$）的情形。

**第二步：推导残差分布的归一化因子。**

注意到对任意实数 $a, b$ 恒有 $a - \min(a, b) = \max(0, a - b)$，因此未归一化残差函数在全词表上的概率质量之和精确等于总拒绝概率 $1 - \beta$：

$$\sum_{x' \in \mathcal{V}} \max\!\bigl(0,\, p(x') - q(x')\bigr) = \sum_{x' \in \mathcal{V}} \Bigl(p(x') - \min\!\bigl(p(x'), q(x')\bigr)\Bigr) = 1 - \beta = D_{\text{TV}}(p, q) > 0$$

因此，归一化残差分布 $p'(x)$ 严格良定义，并具备封闭形式：

$$p'(x) = \frac{\max(0,\, p(x) - q(x))}{\sum_{x' \in \mathcal{V}} \max(0,\, p(x') - q(x'))} = \frac{\max(0,\, p(x) - q(x))}{1 - \beta}$$

**第三步：核验任意词元 $x \in \mathcal{V}$ 的最终边缘输出概率。**

事件 $\{X = x\}$ 可分解为两个互斥事件的并集：（i）草稿采样到 $x$ 且被接受；（ii）草稿被拒绝且残差重采样命中 $x$。由全概率公式：

$$P(X = x) = P(\text{accept} \land \tilde{x} = x) + P(\text{reject}) \cdot p'(x)$$

检验第一项：
- 若 $q(x) = 0$，草稿不可能采出 $x$，故 $P(\text{accept} \land \tilde{x} = x) = 0 = \min(p(x), q(x))$；
- 若 $q(x) > 0$，则 $P(\text{accept} \land \tilde{x} = x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) = \min(p(x), q(x))$。

将 $P(\text{reject}) = 1 - \beta$ 与第二步求得的 $p'(x)$ 代入上式，约去正因子 $1 - \beta$：

$$P(X = x) = \min\!\bigl(p(x), q(x)\bigr) + (1 - \beta) \cdot \frac{\max(0,\, p(x) - q(x))}{1 - \beta} = \min\!\bigl(p(x), q(x)\bigr) + \max\!\bigl(0,\, p(x) - q(x)\bigr) = p(x)$$

逐情况验证最后一个实数恒等式：
- **当 $p(x) \le q(x)$**（草稿高估了词元 $x$）：$\min(p(x), q(x)) = p(x)$ 且 $\max(0, p(x) - q(x)) = 0$，故 $P(X = x) = p(x)$；
- **当 $p(x) > q(x)$**（草稿低估了词元 $x$，包含 $q(x) = 0$ 的边界）：$\min(p(x), q(x)) = q(x)$ 且 $\max(0, p(x) - q(x)) = p(x) - q(x)$，故 $P(X = x) = q(x) + p(x) - q(x) = p(x)$。

**第四步：归纳推广至整条自回归生成序列。**

在单轮投机步中，位置 $i = 1$ 的输出 $X_{t+1}$ 严格服从 $p_1(\cdot) = M_p(\cdot \mid x_{\le t})$。以 $i$ 归纳：在给定前 $i - 1$ 个草稿均被接受的条件下，第 $i$ 个位置进入检验并输出的条件分布由上述定理保证严格等于 $M_p(\cdot \mid x_{\le t}, \tilde{x}_1, \dots, \tilde{x}_{i-1})$；若前 $\gamma$ 个位置全部通过，第 $\gamma + 1$ 个 Bonus Token 直接从 $p_{\gamma+1}$ 采样。由条件概率链式法则，整条生成序列的联合分布与直接执行标准自回归目标模型 $M_p$ 完全一致。$\blacksquare$

#### 采样策略兼容性与超参数行为分析

上述定理对 $p(x)$ 与 $q(x)$ 的内部生成方式不作任何限定——只需在采样前对 $M_p$ 和 $M_q$ 各自的 logits 施加目标解码策略（Temperature 缩放、Top-$k$ 截断、Top-$p$ 核采样或 Repetition Penalty）并归一化为概率分布即可：

1. **贪心解码极限**（$T \to 0$）：目标分布 $p_i(x)$ 退化为在 $x^*_i = \arg\max_x p_i(x)$ 处取 $1$ 的独热分布（One-hot）。此时只要 $\tilde{x}_i = x^*_i$ 即以概率 $1$ 接受；一旦 $\tilde{x}_i \ne x^*_i$，则接受概率 $\frac{p_i(\tilde{x}_i)}{q_i(\tilde{x}_i)} = 0$，必定拒绝并从残差分布 $p'_i(x) = \mathbb{I}[x = x^*_i]$ 中确定性输出 $x^*_i$。在贪心模式下，草稿模型同样应采用贪心采样（$T_q = 0$），避免草稿模型因随机采样选出次优 Token 而拉低命中率。
2. **随机采样温度对 $\alpha$ 的影响**：Leviathan 等人在实验中发现，从 $T = 0$ 提高到 $T = 1$ 时，不同任务的平均接受率 $\alpha$ 往往会出现轻度下降（因为高温放大了目标与草稿在尾部候选上的分布差异 $D_{\text{TV}}(p, q)$）。实际部署时，草稿分布 $q$ 通常与目标分布 $p$ 施加完全一致的采样温度与截断规则，以最小化总变差距离 $D_{\text{TV}}(p, q)$。

### 2.4 期望产出长度、墙钟加速比与算力开销解析模型

为了定量指导工程中的草稿模型选型与步数调优，Leviathan 等人建立了关于接受率 $\alpha$、投机步数 $\gamma$ 与成本系数 $c$ 的闭式性能模型。记各步随机接受率的期望为 $\alpha = \mathbb{E}[\beta] \in (0, 1]$，在一轮投机的 $\gamma$ 个位置上采用条件独立近似（各位置以独立概率 $\alpha$ 通过检验）。

#### 1. 单轮期望有效产出 Token 数（Mean Accept Length）

记单轮被接受的草稿 Token 数为随机变量 $N_{\text{draft}} \in \{0, 1, \dots, \gamma\}$，其服从参数为 $\alpha$ 的截断几何分布：

$$P(N_{\text{draft}} = k) = \begin{cases} \alpha^k (1 - \alpha), & 0 \le k < \gamma \\ \alpha^\gamma, & k = \gamma \end{cases}$$

由于无论草稿是否全部命中，每轮都会额外确认 $1$ 个新词元（首次拒绝处的替换词元，或全接受后的 Bonus Token），单轮最终推进的有效 Token 总数为 $N = N_{\text{draft}} + 1$。利用非负整数随机变量的尾概率求和恒等式 $\mathbb{E}[N_{\text{draft}}] = \sum_{k=1}^{\gamma} P(N_{\text{draft}} \ge k) = \sum_{k=1}^{\gamma} \alpha^k$，可得单轮期望产出长度：

$$\mathbb{E}[N] = 1 + \sum_{k=1}^{\gamma} \alpha^k = \sum_{k=0}^{\gamma} \alpha^k = \begin{cases} \dfrac{1 - \alpha^{\gamma+1}}{1 - \alpha}, & \alpha < 1 \\[8pt] \gamma + 1, & \alpha = 1 \end{cases}$$

当 $\alpha < 1$ 且 $\gamma \to \infty$ 时，单轮期望产出存在硬上界 $\lim_{\gamma \to \infty} \mathbb{E}[N] = \frac{1}{1 - \alpha}$。例如当 $\alpha = 0.75$ 时，无论把草稿步数拉到多大，单轮期望接受长度永远不可能超过 $4.0$ 个 Token。

#### 2. 净墙钟加速比与最优步数 $\gamma^*$

定义**成本系数**（Cost Coefficient）$c = \frac{T_{\text{draft}}}{T_{\text{target}}}$ 为草稿模型单步前向时间与目标模型单步前向时间之比。在低并发内存受限区间内，目标模型并行验证 $\gamma + 1$ 个位置的耗时近似等于标准单步耗时 $T_{\text{target}}$。忽略极轻量的标量拒绝采样开销，一轮投机步的墙钟时间为：

$$T_{\text{step}}(\gamma) = \gamma T_{\text{draft}} + T_{\text{target}} = (\gamma c + 1)\, T_{\text{target}}$$

标准自回归解码产出相同期望数量 $\mathbb{E}[N]$ 个 Token 需耗时 $\mathbb{E}[N] \cdot T_{\text{target}}$，故**净墙钟加速比**（Wall-Clock Speedup）为：

$$S(\gamma) = \frac{\mathbb{E}[N] \cdot T_{\text{target}}}{T_{\text{step}}(\gamma)} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)} \qquad (\alpha < 1)$$

对 $S(\gamma)$ 进行单调性与极值分析，可直接推导出两条核心系统律：

- **正加速充要条件（盈亏平衡阈值）**：考察 $\gamma = 1$，有 $S(1) = \frac{1 + \alpha}{1 + c} > 1 \iff \alpha > c$。反之，若 $\alpha \le c$，则对任意 $\gamma \ge 1$ 均有 $\sum_{k=1}^{\gamma} \alpha^k \le \gamma \alpha \le \gamma c$，从而 $S(\gamma) = \frac{1 + \sum_{k=1}^{\gamma}\alpha^k}{1 + \gamma c} \le 1$。因此 **$\alpha > c$ 是投机解码存在净加速的充要条件**。
- **单峰性与离散最优步数 $\gamma^*$**：比较相邻步数的增益，有 $S(\gamma) \ge S(\gamma - 1) \iff \frac{\mathbb{E}[N(\gamma)]}{\gamma c + 1} \ge \frac{\mathbb{E}[N(\gamma - 1)]}{(\gamma - 1)c + 1}$，化简得离散边际最优判据：

$$\frac{\alpha^\gamma}{c} \ge \frac{1 - \alpha^\gamma}{(1 - \alpha)\bigl((\gamma - 1)c + 1\bigr)} = S(\gamma - 1)$$

左侧 $\frac{\alpha^\gamma}{c}$ 表示第 $\gamma$ 步新增草稿的边际产出率（呈指数衰减），右侧 $S(\gamma - 1)$ 为当前平均产出率。只要边际产出率仍高于当前平均产出率，就应继续增大 $\gamma$；一旦跌破即抵达唯一全局最优步数 $\gamma^*$。超过 $\gamma^*$ 后继续增加步数，串行起草耗时 $\gamma c$ 的线性增长会反噬指数衰减的边际命中收益，反而拖慢整体生成速度。

#### 3. 算力消耗放大倍数（Compute Overhead）

记草稿模型与目标模型单步算力之比为 $\hat{c} = \frac{\text{FLOPs}_{\text{draft}}}{\text{FLOPs}_{\text{target}}}$。每轮投机执行了 $\gamma$ 次单步草稿前向与 $1$ 次长度为 $\gamma + 1$ 的目标批量验证前向，总计算量为 $(\gamma \hat{c} + \gamma + 1) \cdot \text{FLOPs}_{\text{target}}$。摊分到每个有效产出的 Token 上，其算力消耗相对于标准解码的放大倍数为：

$$\text{FLOPs Overhead Ratio} = \frac{\gamma \hat{c} + \gamma + 1}{\mathbb{E}[N]} = \frac{(1 - \alpha)(\gamma \hat{c} + \gamma + 1)}{1 - \alpha^{\gamma+1}} > 1$$

由于 $\mathbb{E}[N] \le \gamma + 1$ 且 $\gamma \hat{c} > 0$，该比值**恒严格大于 $1$**。这一公式揭示了投机解码最本质的物理属性：**投机解码从不减少总计算量，甚至会增加算力与功耗；它是一种在低并发带宽受限区“以闲置算力换取延迟下降”的系统折衷**。

### 2.5 高并发 Roofline 失效边界：大 Batch 下的反向减速定理

经典公式 $S(\gamma) = \frac{\mathbb{E}[N]}{\gamma c + 1}$ 隐含了一个仅在低并发下成立的前提：目标模型验证 $\gamma + 1$ 个 Token 与处理 $1$ 个 Token 耗时相同（$T_{\text{verify}} \approx T_{\text{target}}$）。当在线服务并发批大小 $B$ 升高时，单次目标验证前向的总 Token 数 $M = B(\gamma + 1)$ 会率先越过 GPU 的计算屋顶。

设硬件有效矩阵算力为 $\text{FLOPS}_{\text{eff}}$、有效 HBM 带宽为 $\text{BW}_{\text{eff}}$，忽略短上下文 KV 读开销时，定义系统**有效脊点批大小**（Effective Ridge Batch Size）：

$$B^*_{\text{ridge}} = \frac{\text{FLOPS}_{\text{eff}} / (2N)}{\text{BW}_{\text{eff}} / (2N)} = \frac{\text{FLOPS}_{\text{eff}}}{\text{BW}_{\text{eff}}}$$

（计入实际 Tensor Core GEMM 利用率约 $60\%$–$75\%$ 后，BF16 下 H100 的典型 $B^*_{\text{ridge}} \approx 180\text{–}240$ tokens，NVIDIA L4 约 $220\text{–}300$ tokens）。

由 Roofline 模型，目标模型单次处理 $M$ 个 Token 的耗时为 $T(M) = T_{\text{mem}} \cdot \max\!\left(1, \frac{M}{B^*_{\text{ridge}}}\right)$。定义验证耗时膨胀系数 $\eta(B, \gamma) = \frac{T_{\text{verify}}(B, \gamma)}{T_{\text{target}}(B)}$，并发空间自然划分为三个物理区段：

$$\eta(B, \gamma) = \frac{\max\!\left(1,\; \dfrac{B(\gamma+1)}{B^*_{\text{ridge}}}\right)}{\max\!\left(1,\; \dfrac{B}{B^*_{\text{ridge}}}\right)} = \begin{cases} 1, & B(\gamma + 1) \le B^*_{\text{ridge}} \quad (\text{纯内存受限区：验证免费}) \\[8pt] \dfrac{B(\gamma+1)}{B^*_{\text{ridge}}}, & B \le B^*_{\text{ridge}} < B(\gamma+1) \quad (\text{过渡区：加速比急剧坍塌}) \\[10pt] \gamma + 1, & B \ge B^*_{\text{ridge}} \quad (\text{纯计算受限区：验证按比例全额收费}) \end{cases}$$

将 $\eta(B, \gamma)$ 代入广义净加速比表达式：

$$S(B, \gamma) = \frac{\mathbb{E}[N]}{\gamma c + \eta(B, \gamma)} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)\bigl(\gamma c + \eta(B, \gamma)\bigr)}$$

**推论（高并发崩溃定理）**：当系统进入纯计算受限区（$B \ge B^*_{\text{ridge}}$）时，$\eta(B, \gamma) = \gamma + 1$。因为 $\mathbb{E}[N] \le \gamma + 1$ 且 $\gamma c > 0$，恒有：

$$S_{\text{compute}}(B, \gamma) = \frac{\mathbb{E}[N]}{\gamma c + \gamma + 1} \le \frac{\gamma + 1}{\gamma c + \gamma + 1} < 1$$

更严峻的是，在过渡区 $B \in \left(\frac{B^*_{\text{ridge}}}{\gamma + 1}, B^*_{\text{ridge}}\right)$ 内，加速比就已提前跌破 $1.0\times$。令 $S(B_{\text{cutoff}}, \gamma) = 1$，解得**投机失效临界批大小**：

$$B_{\text{cutoff}} = \frac{\mathbb{E}[N] - \gamma c}{\gamma + 1} \cdot B^*_{\text{ridge}}$$

可见只要在线批大小 $B > B_{\text{cutoff}}$，固定步长的投机解码便会同时恶化延迟（TPOT 升高）与吞吐（Tokens/s 下降）。现代生产引擎（如 vLLM、SGLang 与 TensorRT-LLM）必须部署**并发自适应投机调度**（Dynamic Speculation）：低负载时采用较大 $\gamma$ 压榨最低 TPOT；随着并发队列攀升逼近 $B_{\text{cutoff}}$，动态缩减 $\gamma$ 直至彻底旁路关闭投机。

### 2.6 原论文实证结果与三大架构权衡

- **实证评估**（T5-XXL 11B）：Leviathan 等人在 **WMT EnDe 机器翻译**与 **CNN/DailyMail 文档摘要**等标准任务上，以 **T5-XXL（11B）** 作为目标模型，直接使用现成预训练的 **T5-Small（77M）**、**T5-Base（250M）**、**T5-Large（800M）** 作为零微调草稿模型。在未对目标模型作任何改动且输出分布严格一致的条件下，实测单步平均接受率 $\alpha$ 稳定落在 **$0.60$–$0.85$** 区间，相比标准 T5X 基线实现了 **$2\times$–$3\times$ 的端到端墙钟加速**。
- **架构权衡与核心局限**：
  1. **高并发算力墙约束**：随着服务并发度上升，计算放大倍数会迅速把系统推过 $B^*_{\text{ridge}}$，导致高负载场景不可用；
  2. **词表空间强耦合**：独立草稿模型 $M_q$ 必须与目标模型 $M_p$ 共享完全一致的 Tokenizer 与词表映射，才能在每个位置逐一比对 $p_i(x)$ 与 $q_i(x)$，难以跨模型家族自由配对；
  3. **线性单路脆弱性**：每步只押注唯一一条候选链；一旦在语义多峰（高熵）转折词上猜错，该位置之后所有草稿前向与并行验证工作全部作废。

---

## 3. 论文精读二：SpecInfer（Miao et al., ASPLOS 2024）

**必读论文**：Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, Zhihao Jia（CMU / Stanford / FlexFlow），*SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification*，ASPLOS 2024，[`arXiv:2305.09781`](https://arxiv.org/abs/2305.09781)。

### 3.1 从“线性链”到“词元树”的系统动机

SpecInfer 针对原始线性投机解码的两项结构性短板发起了系统级重构：

1. **突破单草稿模型的预测对齐天花板**：单个超轻量草稿模型容量有限，在分布多峰的高熵词元（如分支语法、专有名词、多义推理首词）处往往难以押中目标模型的主峰；如果为了提升 $\alpha$ 而把单一草稿模型做大，成本系数 $c$ 又会急剧恶化。
2. **填满低并发验证阶段的闲置计算窗口**：在 $B = 1$、$\gamma = 5$ 的线性设置下，目标模型单次前向仅处理 $6$ 个 Token，距离硬件脊点 $B^*_{\text{ridge}} \approx 200+$（乃至参数卸载场景下数万 Token 的脊点）存在一到三个数量级的闲置算力窗口。与其只验证 $1$ 条脆弱的单链，不如在同一次前向传播中同步验证一整棵包含多条候选续写路径的**词元树**（Token Tree）。

由此，SpecInfer 确立了核心系统范式转移：**将大型语言模型的运行时角色从“增量解码器（Incremental Decoder）”彻底重构为“词元树并行验证器（Token Tree Verifier）”**。

### 3.2 集体增强型小模型集合与 Token Tree 构建

1. **集体增强型小模型集合**（Boost-Tuned Small Speculative Models, SSMs）：
   SpecInfer 提出利用多个轻量级 SSM 组成的集合替代单一草稿模型，并通过**集体微调 / Boosting**（Collective Fine-Tuning）训练使各 SSM 的预测分布形成互补。训练时按序微调各个 SSM：每个后续 SSM 重点针对前序 SSM 集合在目标模型分布上预测失败（高残差）的样本进行拟合。这样在推理高熵分叉处，不同 SSM 能够分别覆盖目标模型概率分布的不同峰值模态；同时单个 SSM 也可以在每步展开 Top-$k$ 候选分支。
2. **合并公共前缀构建词元树 $\mathcal{T}$**：
   多个 SSM（或多次 Top-$k$ 展开）产出的多条候选续写序列通常共享大量初始前缀。若把每条候选路径独立打包送入目标模型验证，会导致公共前缀被重复计算和重复存储。SpecInfer 将全部候选序列按公共前缀合并为一棵带唯一根节点的**词元树** $\mathcal{T} = (V, E)$：
   - 根节点 $r \in V$ 对应当前已确认前缀的最后一个词元 $x_t$；
   - 树中每个非根节点 $u \in V \setminus \{r\}$ 保存一个候选词元 $x_u$ 及由草稿器记录的提议概率分布 $q_u$；
   - 从根节点 $r$ 到任意节点 $u$ 的唯一有向路径对应一条完整的候选续写前缀，合并公共前缀后大幅压缩了待验证的总节点数 $N_{\text{tree}} = |V|$。

### 3.3 拓扑感知因果树注意力（Tree Attention）与内核融合

要在目标模型的**单次前向传播**内同时、互不串扰地计算出词元树上全部 $N_{\text{tree}}$ 个节点的精确 logits，必须解决底层张量执行的两大难题——**非连续位置编码对齐**与**分支间因果上下文隔离**：

1. **拓扑展平与深度位置索引**（Depth-Based Positional Indexing）：
   将词元树全部 $N_{\text{tree}}$ 个节点按拓扑序（例如先序或层序遍历）展平为一个一维输入张量 `input_ids` 送入目标模型。关键约束在于：**每个节点 $u$ 施加旋转位置编码（RoPE）或绝对位置嵌入时，其位置 ID 绝不能取展平数组下标，而必须设置为历史上下文长度与树深之和**：

   $$\text{pos}(u) = L_{\text{ctx}} + \text{depth}(u)$$

   因此，位于同一深度的不同兄弟节点严格共享完全相同的位置编码，保证各分支的相对位置关系与独立自回归展开完全一致。

2. **拓扑感知因果掩码**（Topology-Aware Causal Bitmask）：
   标准 Transformer 自回归使用的下三角因果掩码（Lower-Triangular Mask）会导致展平数组中排在后面的兄弟分支错误地 Attend 到排在前面的兄弟分支词元，彻底污染条件概率语境。SpecInfer 构造了一个布尔因果拓扑掩码 $M_{\text{tree}} \in \{0, 1\}^{N_{\text{tree}} \times (L_{\text{ctx}} + N_{\text{tree}})}$：
   - **历史前缀列**（前 $L_{\text{ctx}}$ 列）：树中所有节点均完整可见（全 $1$）；
   - **树内部列**（后 $N_{\text{tree}}$ 列）：节点 $u$ 仅允许 Attend 至**自身以及树中 $u$ 的严格祖先节点**，与所有兄弟分支及旁系后代之间的掩码严格置为 $0$（在 Softmax 前映射为 $-\infty$）。

下图展示了一棵包含 $5$ 个节点（根 $t_0$，深度 $1$ 兄弟分支 $t_1, t_2$，深度 $2$ 延续 $t_3$ 挂在 $t_1$ 下、$t_4$ 挂在 $t_2$ 下）的词元树在拓扑展平后的位置 ID 与树内部注意力掩码矩阵结构：

```text
Token Tree 拓扑结构:          拓扑展平序列: [t0,  t1,  t2,  t3,  t4]
       t0 (pos=L)             深度位置 ID : [ L,  L+1, L+1, L+2, L+2]
      /  \
    t1    t2 (pos=L+1)        树内部拓扑因果掩码 M_tree (1=可见, 0=屏蔽):
    |      |                       t0  t1  t2  t3  t4
    t3    t4 (pos=L+2)        t0 [  1   0   0   0   0 ]
                              t1 [  1   1   0   0   0 ]  <- 仅看祖先 t0 与自身
                              t2 [  1   0   1   0   0 ]  <- 屏蔽兄弟 t1
                              t3 [  1   1   0   1   0 ]  <- 仅看路径 t0->t1->t3
                              t4 [  1   0   1   0   1 ]  <- 仅看路径 t0->t2->t4
```

以下 PyTorch 工具函数展示了由父节点数组 `parent_indices` 构造深度位置 ID 与拓扑感知因果掩码的通用方法：

```python
import torch

def build_tree_attention_metadata(
    parent_indices: list[int],  # parent_indices[0] = -1 表示根节点，其余满足 parent[u] < u
    prefix_len: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    依据词元树拓扑序父指针数组，构造深度位置 ID 与布尔树注意力掩码。
    返回:
      position_ids: [N_tree], int64
      tree_mask:    [N_tree, prefix_len + N_tree], bool (True 表示允许 Attend)
    """
    n_tree = len(parent_indices)
    depths = [0] * n_tree
    internal_mask = torch.zeros((n_tree, n_tree), dtype=torch.bool, device=device)

    for u in range(n_tree):
        internal_mask[u, u] = True
        p = parent_indices[u]
        if p >= 0:
            depths[u] = depths[p] + 1
            # 节点 u 继承父节点 p 的全部祖先可见性
            internal_mask[u] |= internal_mask[p]

    position_ids = torch.tensor(
        [prefix_len + d for d in depths], dtype=torch.long, device=device
    )
    prefix_mask = torch.ones((n_tree, prefix_len), dtype=torch.bool, device=device)
    tree_mask = torch.cat([prefix_mask, internal_mask], dim=1)
    return position_ids, tree_mask
```

3. **Tree Attention Kernel Fusion**（树注意力内核融合）：
   如果将树拆解为多条独立序列分别调用标准注意力内核，系统必须为每条路径重复复制和重复读取长度为 $L_{\text{ctx}}$ 的历史 KV Cache，导致显存占用与 HBM 带宽随分支数成倍爆炸。SpecInfer 在 CUDA 内核层面设计了融合的 **Tree Attention 算子**：将整棵树 $N_{\text{tree}}$ 个 Query 与同一份共享的历史前缀 KV Cache 融合在单次内核访存周期内完成点积与 Online Softmax 归约，历史前缀 KV 只需从 HBM 读入片上 SRAM 一次即可服务树中所有节点，同时利用 `tree_mask` 完成树内部节点间的精确局部注意力计算。

### 3.4 无损树状并行验证算法与离散 KV Compaction

目标模型执行单次 Tree Attention 前向传播后，即并行产出词元树中每个节点 $u \in V$ 对应的真实条件分布 $p_u(x)$。随后进入与解码模式严格匹配的树验证与状态提交阶段：

- **贪心树验证**（Greedy Tree Verification）：从根节点 $r$ 出发，计算当前节点 $u$ 的目标贪心词元 $x^* = \arg\max_x p_u(x)$；若在 $u$ 的直接子节点集合 $\mathcal{C}(u)$ 中存在节点 $v$ 满足 $x_v = x^*$，则接受节点 $v$ 并令 $u \leftarrow v$ 向下推进；否则输出 $x^*$ 并终止验证。
- **随机采样无损多分支树验证**（Exact Stochastic Tree Verification）：当采样温度 $T > 0$ 时，父节点 $u$ 下存在多个候选子节点 $v \in \mathcal{C}(u)$，若对各兄弟节点独立执行单链拒绝采样会破坏互斥事件的概率守恒。SpecInfer 提出**多候选迭代残差拒绝采样**（Multi-Step / Tree-Based Token Verification）：

<div class="algorithm" markdown="1">
**Algorithm 2：ExactStochasticTreeVerification（SpecInfer，ASPLOS 2024）**

**输入**：词元树 $\mathcal{T} = (V, E)$、根节点 $r$、各子节点草稿分布 $q_v(x)$、目标模型并行算出的各节点真实分布 $p_u(x)$。

1. 初始化当前已确认指针 $u \leftarrow r$，获胜节点路径列表 $\mathcal{P} \leftarrow [r]$，输出新词元列表 $\mathcal{O} \leftarrow []$。
2. 当 $\mathcal{C}(u) \ne \emptyset$ 时循环：
   - 初始化当前节点的**动态剩余目标分布** $\tilde{p}(x) \leftarrow p_u(x)$，置 `accepted_child = None`；
   - 按确定顺序依次遍历子节点 $v \in \mathcal{C}(u)$（对应候选词元 $x_v$ 及其草稿提议分布 $q_v$）：
     - 生成独立均匀随机数 $r_v \sim \text{Uniform}(0, 1)$；
     - 若 $r_v \le \min\!\left(1, \frac{\tilde{p}(x_v)}{q_v(x_v)}\right)$，则**接受子节点 $v$**：记录 `accepted_child = v`，追加 $v$ 至 $\mathcal{P}$、追加 $x_v$ 至 $\mathcal{O}$，立即跳出兄弟遍历循环；
     - 否则**拒绝子节点 $v$**，从当前剩余分布中扣除已被检验的草稿分布质量并重新归一化：
       $$\tilde{p}(x) \leftarrow \text{norm}\!\Bigl(\max\bigl(0,\; \tilde{p}(x) - q_v(x)\bigr)\Bigr)$$
       随后用更新后的 $\tilde{p}(x)$ 继续检验下一个兄弟节点。
   - 若 `accepted_child is not None`，令 $u \leftarrow \text{accepted\_child}$ 并继续向下层验证；
   - 若 $\mathcal{C}(u)$ 中全部兄弟节点均被拒绝，则从最终剩余分布 $\tilde{p}(x)$ 中采样一个替换词元 $x_{\text{new}} \sim \tilde{p}(x)$，追加 $x_{\text{new}}$ 至 $\mathcal{O}$ 并直接返回 $(\mathcal{O}, \mathcal{P})$。
3. 若验证指针一路抵达某个叶节点（$\mathcal{C}(u) = \emptyset$），直接从该叶节点的目标分布 $p_u(x)$ 中免费采样一个 Bonus Token $x_{\text{bonus}} \sim p_u(x)$，追加至 $\mathcal{O}$ 并返回 $(\mathcal{O}, \mathcal{P})$。
</div>

**无损等价性归纳证明**：对节点 $u$ 的子节点数 $m = |\mathcal{C}(u)|$ 施归纳。当 $m = 1$ 时算法退化为 Leviathan et al. 定理 1，输出分布严格为 $p_u$。假设对任意分布和 $m - 1$ 个子节点结论成立；当有 $m$ 个子节点 $(v_1, \dots, v_m)$ 时，检验首个子节点 $v_1$ 后，以概率 $\beta_1 = \sum_x \min(p_u(x), q_{v_1}(x))$ 接受并产出按 $\frac{\min(p_u(x), q_{v_1}(x))}{\beta_1}$ 分布的词元，或以概率 $1 - \beta_1$ 进入剩余 $m - 1$ 个子节点的子流程。由归纳假设，后 $m - 1$ 个子节点与最终兜底采样的联合输出分布严格等于更新后的残差分布 $\tilde{p}_1(x) = \frac{\max(0, p_u(x) - q_{v_1}(x))}{1 - \beta_1}$。合并两项互斥概率：

$$P(X_u = x) = \min\!\bigl(p_u(x), q_{v_1}(x)\bigr) + (1 - \beta_1)\cdot \frac{\max\!\bigl(0, p_u(x) - q_{v_1}(x)\bigr)}{1 - \beta_1} = p_u(x)$$

因此，无论树中分支数量与拓扑形态如何，每个深度位置的条件输出分布均**严格无损地等于目标模型分布**。$\blacksquare$

- **离散 KV 回滚与紧凑重排**（KV Gather / Compaction）：
  与线性验证仅需简单截断尾部不同，词元树的所有 $N_{\text{tree}}$ 个节点是按展平序写入验证期 KV 缓冲区的，最终获胜路径 $\mathcal{P}$ 在缓冲区中的下标通常是**非连续的**（例如上述 5 节点展平序列 `[t0, t1, t2, t3, t4]` 中，若获胜路径为 `t0 -> t2 -> t4`，下标 `0, 2, 4` 之间夹杂了被拒绝的 `t1, t3`）。因此提交阶段必须执行一次轻量级 **KV Gather / Compaction**：将获胜路径下标集合对应的 Key/Value 向量紧凑拷贝至该请求连续或分页 KV Cache 的尾部有效槽位，随后更新 `cache_seq_len` 并释放多余临时槽位或物理页。

### 3.5 树验证的数学收益、实证数据与系统权衡

- **树宽带来的接受长度跃升**：在每个深度同时验证多条候选分支，将单层有效接受概率从单链的 Top-1 命中率 $\alpha_1$ 推升至覆盖多分支的联合接受率 $\alpha_{\text{tree}} > \alpha_1$。例如当单步 Top-1 命中率 $\alpha_1 = 0.70$、引入双分支后该层累计命中率提升至 $\alpha_{\text{tree}} = 0.88$ 时，深度 $d = 4$ 的单链期望产出为 $\frac{1 - 0.70^5}{0.30} \approx 2.77$ tokens，而分支树期望产出跃升至 $\frac{1 - 0.88^5}{0.12} \approx 3.94$ tokens，单轮产出增幅达 **$+42\%$**。
- **指数膨胀与非对称稀疏树**：完全 $k$ 叉深度 $d$ 的树包含 $N_{\text{tree}} = \frac{k^{d+1}-1}{k-1}$ 个节点，随深度呈指数增长。一旦 $B \cdot N_{\text{tree}} > B^*_{\text{ridge}}$，验证阶段会比线性草稿更早撞上 Compute Roofline。因此实际部署均采用**浅层宽、深层窄的非对称稀疏树**（控制总节点数 $N_{\text{tree}} \in [16, 64]$），把宝贵的验证槽位优先分配给高概率浅层分叉。
- **原论文实证加速表现**（SpecInfer, ASPLOS 2024）：
  - **分布式多 GPU 推理**：在保持与目标模型生成分布完全一致的前提下，SpecInfer 相比 FasterTransformer 与 Orca 等主流服务引擎实现了 **$1.5\times$–$2.8\times$ 的端到端延迟加速**；
  - **参数卸载推理**（Offloading-Based LLM Serving）：当显存不足需要将目标模型权重驻留在 CPU DRAM 并经由 PCIe 总线实时流式拉入 GPU 执行推理时，极低的 PCIe 带宽（Gen4/Gen5 仅约 $25\text{–}64\text{ GB/s}$）将有效脊点 $B^*_{\text{ridge}}$ 推高至数万 Token，单次权重传输顺带验证一整棵词元树几乎完全零增量耗时，SpecInfer 在此场景取得了高达 **$2.6\times$–$3.5\times$ 的端到端加速**。
- **系统开销与工程局限**：
  1. **稀疏掩码打破规则内核优化**：任意拓扑的树注意力掩码破坏了标准 FlashAttention（详见 [Lecture 10：高效注意力内核](../lec10-efficient-attention/)）基于规则下三角矩阵的块级跳过（Tile Skipping）优化，需依赖专用 Tree Attention CUDA 内核或 FlashInfer 的自定义掩码支持；
  2. **多 SSM 显存与 CPU 调度开销**：同时驻留多个 Boosted SSM 增加了显存占用，且 CPU 侧树合并、去重以及随机采样下多轮残差分布修正都会带来额外的调度开销。

---

## 4. 生产级前沿演进：Medusa、EAGLE / EAGLE-3 与 DeepSeek Native MTP

独立小型草稿模型（如用 0.6B/1B 辅助 8B/70B 目标模型）具备零重训即插即用的优势，但在大规模生产环境中逐步暴露出三项根本局限：
1. **跨家族词表绑定限制**：目标与草稿必须共享完全相同的 Tokenizer 与词表空间；
2. **草稿自身前向开销 $c$ 偏高**：独立小模型仍包含 $20$–$30$ 层完整 Transformer 与独立 KV Cache，串行运行 $\gamma$ 步的相对时间开销 $c$ 通常在 $0.06$–$0.15$，限制了最优步数 $\gamma^*$；
3. **语义表征鸿沟限制 $\alpha$ 上限**：独立小模型只能观测离散 Token ID，缺乏目标大模型在深层隐藏状态中已经形成的规划与推理表征。

自 2024 年以来，工业界围绕**特征复用**（Feature Reuse）与**原生多词元预测**演进出三大主流架构，下表给出四代范式的全维工程对比：

| 范式 / 代表系统 | 草稿器结构与输入源 | 自回归依赖与词表对齐 | 相对单步开销 $c$ | 核心优势与典型局限 |
| :--- | :--- | :--- | :--- | :--- |
| **独立草稿模型**<br>（Leviathan / SpecInfer / MiniEngine M4 基线） | 完整小型 Transformer，输入离散 Token ID，独立维护 KV Cache | 严格自回归；需与目标模型共享完全一致词表 | 较高（$0.06$–$0.15$） | 无需修改或重训目标模型，开箱即用；小模型语义深度有限，高层任务 $\alpha$ 天花板较低 |
| **Medusa**<br>（并行多预测头） | 冻结目标模型，在最后隐藏状态 $h_t$ 上并联挂载 $K$ 个轻量级 MLP 预测头 | 各预测头彼此**条件独立**，借静态预设树组合验证；天然共享词表 | 极低（$c \approx 0$，无串行起草） | 零串行起草延迟、部署简单；第 $k$ 头看不到前序采样结果 $\tilde{x}_{<k}$，深层联合接受率陡降 |
| **EAGLE / EAGLE-3**<br>（[`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)） | **单层轻量级 Transformer Decoder**，融合目标隐藏特征与上步 Token Embedding，**共享目标 `lm_head`** | 严格保持自回归条件依赖；复用目标词表投影，天然对齐 | 极低（$c \approx 0.01$–$0.03$） | 融合深层语义特征与动态树验证；EAGLE-3 彻底消除特征回归误差累积，接受长度显著领先 |
| **Native MTP**<br>（DeepSeek-V3） | 预训练期原生联合训练的串行轻量 MTP 模块（前层特征 + 偏移 Embedding $\to$ 单层 Block + 共享 `lm_head`） | 严格串行自回归，与主干模型联合优化，零分布错配 | 极低（单层级开销） | 既增强主模型训练期表征规划能力，又在推理侧原生解锁超高首步接受率（生产实测常达 $85\%$–$90\%+$） |

### 4.1 Medusa：并行多头的速度优势与条件独立性瓶颈

Medusa 直接在冻结目标模型的最后一层隐藏状态 $h_t$ 上外挂 $K$ 个小型残差 MLP 预测头，第 $k$ 个头直接输出未来第 $t + k$ 个位置的词表分布 $q^{(k)}(x \mid h_t)$。由于全部 $K$ 个头在目标模型前向结束瞬间**完全并行执行**，其串行草稿开销几乎为零（$c \approx 0$）。为了缓解预测质量问题，Medusa 从各头取 Top-$k_i$ 候选通过笛卡尔积构建预设的静态词元树，再借助 Tree Attention 一次性验证。

然而，Medusa 的致命瓶颈在于**条件独立假设**：第 $2$ 个头预测 $x_{t+2}$ 时只看得到 $h_t$，完全不知道第 $1$ 个头刚刚采样出的 $\tilde{x}_{t+1}$ 是什么。一旦 $x_{t+1}$ 存在多个合理语法选择（例如 `"The"` vs `"A"` 决定后续冠词与名词搭配），条件独立预测必然导致深层联合概率崩溃，平均接受长度难以突破 $2.5$–$3.5$。

### 4.2 EAGLE 到 EAGLE-3（`arXiv:2503.01840`）：特征空间外推与 Training-Time Test

**EAGLE**（Extrapolation Algorithm for Greater Language-model Efficiency）指出了破解草稿模型困境的第一性原理：**在特征层（Feature Level）执行自回归远比在离散词元层（Token Level）更具可预测性**。目标模型的隐藏状态 $h_t$ 已经编码了高维连续的语义与推理状态；如果草稿头仅包含**单层轻量级 Transformer Decoder**，在每一步将“目标模型（或上一步草稿）的隐藏特征”与“刚刚采样的候选 Token Embedding”拼接融合后送入该单层解码器，并直接共享目标模型冻结的 `lm_head`（无需额外训练庞大的词表输出层权重），便同时兼顾了**严格的自回归条件依赖**、**极低的时间成本**（$c \approx 0.01$–$0.03$）与**显著更高的接受率**。

早期的 EAGLE-1/2 采用特征级 L2 回归损失（Feature Regression Loss）强迫草稿头去拟合目标模型最后一层隐藏状态 $h_{t+k}$，这在深层草稿展开中暴露出两大瓶颈：（i）**误差指数累积**：特征回归的微小偏差经过多步自回归输入反馈后迅速放大；（ii）**训练-推理错配**（Exposure Bias / Train-Test Mismatch）：训练期草稿头每步看到的都是目标模型的真实特征，而推理期第 $2$ 步起只能看到草稿头自己预测出的近似特征。

**EAGLE-3**（[`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)）提出两项决定性的架构与训练革新，成为当前主流生产引擎（SGLang、vLLM）与 CS349D Milestone 4 Bonus 的首选草稿方案：

1. **多层特征融合**（Multi-Layer Feature Fusion）：不再仅依赖目标模型最顶层的隐藏状态，而是同时抽取目标模型**浅层**（句法与局部词汇线索）、**中层**（语义组合）与**深层**（全局推理规划）三层隐藏状态，经拼接与线性投影降维融合为统一特征输入，大幅拓宽草稿头的信息带宽。
2. **摒弃特征回归 + 训练期测试**（Training-Time Test, TTT）：彻底移除特征空间的 L2 回归损失，直接以目标模型最终词表概率分布的交叉熵 / KL 蒸馏损失端到端监督草稿头；并在训练前向中显式展开多步自回归（将草稿头前一步自身生成的隐藏输出喂回下一步），直接把推理期的多步级联误差纳入反向传播优化，彻底消除曝光偏差。

在工程落地层面，与 CS349D-MiniEngine 目标模型 `Qwen/Qwen3-8B` 匹配的公开权重 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) 仅包含单层轻量解码器并直接复用目标模型的 `lm_head`，单步起草延迟比独立 $28$ 层的 `Qwen/Qwen3-0.6B` 低数倍，从而允许在相同延迟预算下采用更优的树深度与分支宽，显著压低单请求 TPOT。

### 4.3 DeepSeek Native MTP（原生多词元预测）

以 **DeepSeek-V3** 为代表的千亿级开源 MoE 模型将投机解码进一步前移至**预训练架构设计阶段**，原生内建串行 **Multi-Token Prediction（MTP）** 模块：在预测深度 $k \in \{1, \dots, D\}$ 上，第 $k$ 个 MTP 模块接收第 $k-1$ 层主干/MTP 的归一化隐藏状态与向后偏移的 Token Embedding，经线性投影融合后通过单个轻量 Transformer Block，再经由**与主干共享的 `lm_head`** 输出第 $t + k + 1$ 步的 logits。

Native MTP 带来了双重系统红利：在预训练期，多步预测损失迫使主干网络提前规划未来语义表征，提升了模型自身质量；在推理部署期，原生 MTP 模块无需任何额外外挂蒸馏训练即可直接充当零错配的草稿头，在生产环境实测中首步接受率常高达 **$85\%$–$90\%+$**，成为超大规模 MoE 模型降低 Decode 延迟的标配基础设施。

---

## 5. 工程落地：CS349D-MiniEngine Milestone 4（Track 2）源码级规格与架构设计

在 Stanford CS349D 课程实战项目 [`CS349D-miniengine`](https://github.com/stanford-mast/CS349D-miniengine) 中，Lecture 07 的全部理论直接映射为 **[Milestone 4（Track 2：Speculative Decoding）](../milestone4-advanced/)**。学生必须在 Milestone 1–3 已经构建完成的连续批处理（`scheduler.py`）、预分配分页 KV 池（`kv_memory_pool.py`）、`torch.compile` + CUDA Graphs（`engine.py`）、分块预填充与 Radix 前缀缓存（`radix_cache.py`）之上**直接叠加**投机解码，严禁为简化实现而关闭 Chunked Prefill 或 Radix Cache。

### 5.1 官方 CLI 规格、评测目标与加分赛道

所有基准测试均统一在 **NVIDIA L4 GPU** 上以 **`Qwen/Qwen3-8B`** 作为目标模型、[`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) 作为独立草稿模型（两者严格共享 Tokenizer 与词表）运行：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 \
    --speculative-draft-model Qwen/Qwen3-0.6B \
    --speculative-num-draft-tokens 5
```

| 必选 CLI 参数 | 语义与工程说明 |
| :--- | :--- |
| `--speculative-draft-model NAME` | 草稿模型 HuggingFace ID（例如 `Qwen/Qwen3-0.6B`）；留空时自动关闭投机路径，保持与 Milestone 3 默认行为一致 |
| `--speculative-num-draft-tokens K` | 每次目标模型验证前由草稿模型串行起草的候选 Token 数（典型取值为 $3$–$7$） |

- **满分（Full-Credit）三项核心验收指标**：
  1. **管线正确性与精度零退化**：在贪心模式（`temperature == 0`）下，投机解码生成的输出 Token 序列必须与同一批 Prompt 的非投机路径**逐 Token 完全一致（Token-Identical）**；在随机采样模式（`temperature > 0`）下，采用标准修改拒绝采样，`Qwen/Qwen3-8B` 在 `bench_accuracy`（MMLU）上的准确率必须与非投机基线落在 **$\pm 1\text{ pp}$** 统计噪声范围内。
  2. **平均接受长度达标与 $K$ 扫描**：在 `bench_serving`（默认 WildChat 风格工作负载，`concurrency=1`）下报告**平均接受长度**（Mean Accept Length），达标线为 **$\ge 2.0$**，并展示平均接受长度随草稿步数 $K$ 变化的扫描曲线。
  3. **目标前向次数显著下降**：在引擎中埋点统计“每生成一个有效 Token 所消耗的目标模型前向次数”。非投机基线恒为 `1.0`；开启投机解码后该比值必须稳定收敛至 `1 / mean_accept_length`（$\le 0.5$）。
- **三大高阶加分方向（Bonus，三选一）**：
  - **（a）树状并行验证（Tree Verification）**：将线性 $K$ 步草稿升级为 SpecInfer 风格的分支验证树（每步取 Top-$k$ 分支、深度 $d$），构造拓扑感知因果树掩码在单次批量目标前向中并行验证，定量证明在相近目标验证耗时下获得高于线性草稿的平均接受长度；
  - **（b）EAGLE-3 轻量草稿头**：加载公开匹配的 [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) 权重替代独立 `Qwen3-0.6B` 模型（消费目标模型隐藏状态），横向对比两者的成本系数 $c$、平均接受长度与 TPOT；
  - **（c）端到端真实延迟净胜**：在自选 `bench_serving` 配置上，实现 `conc=1` 下相对 Milestone 3 默认基线 **$\ge 20\%$ 的 TPOT 降低**，并从硬件瓶颈（L4 核启动开销、草稿耗时 $c$ 与接受率 $\alpha$）定量解释所选最优 $K^*$ 的成因。

### 5.2 MiniEngine 源码模块改造与核心调度骨架

回顾 `upstream/miniengine/miniengine/` 的模块边界：
- `core.py` 定义了模式无关的 `Request`（含 `input_ids`、`output_ids`、`sampling_params`）与 `SamplingParams`（含 `temperature`、`top_p`、`top_k`、`repetition_penalty`）；
- `sampler.py` 目前仅暴露单 Token 接口 `sample_token(logits, params, output_ids) -> int`；
- `engine.py` 在 `mode="paged"` 下通过私有字典 `_paged_state[req.request_id]` 维护每个请求的 `_PagedState(page_table, cache_seq_len)`，使用 `KVMemoryPool`（含 `SCRATCH_PAGE = 0`）与 `flash_attn` / `flashinfer` 后端执行 `paged_batched_prefill` 与 `paged_batched_decode`；
- `scheduler.py` 的 `_step_paged()` 驱动“接纳等待请求 $\to$ Prefill $\to$ Decode $\to$ 流式推送 `TokenOutput`”。

在 `sampler.py` 中，为同时支持精确的随机修改拒绝采样与贪心一致验证，需要将采样变换抽离为可复用的概率分布构造原语 `logits_to_probs`（对目标模型与草稿模型施加**完全相同**的 `repetition_penalty`、`temperature`、`top_k`、`top_p` 管线）：

```python
import torch
from miniengine.core import SamplingParams
from miniengine.sampler import apply_repetition_penalty

def logits_to_probs(
    logits: torch.Tensor,          # shape: [..., vocab_size]
    params: SamplingParams,
    output_ids: list[int] | None = None,
) -> torch.Tensor:
    """将原始 logits 按 SamplingParams 规范化为精确概率分布（用于 p_i 与 q_i 对齐）。"""
    logits = logits.float().clone()
    if output_ids and params.repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, output_ids, params.repetition_penalty)

    if params.temperature == 0:
        # 贪心极限退化为独热分布，与 argmax 校验完全等价
        one_hot = torch.zeros_like(logits)
        one_hot.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return one_hot

    logits = logits / params.temperature
    if params.top_k > 0:
        k = min(params.top_k, logits.size(-1))
        threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if 0 < params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = (cum_probs - sorted_probs) >= params.top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)
    return torch.softmax(logits, dim=-1)
```

在 `engine.py` 中，新增 `paged_speculative_decode(requests, num_draft_tokens)`，其核心执行管线与双端 KV 账本同步逻辑如下：

```python
def paged_speculative_decode_single(
    target_engine,
    draft_engine,
    req: Request,
    k: int,
) -> list[int]:
    """
    面向 MiniEngine Milestone 4 Track 2 的单请求投机解码步骨架。
    前置条件：req 已完成目标模型 Prefill（含最后一个已确认 token = req.output_ids[-1]），
             且 draft_engine 的 KV 状态已同步至 len(prompt) + len(output_ids) - 1。
    """
    last_confirmed = req.output_ids[-1]
    target_state = target_engine._state(req)
    orig_target_len = target_state.cache_seq_len

    # ── 1. 草稿模型串行起草 K 个候选 token ─────────────────────────
    draft_tokens: list[int] = []
    draft_probs: list[torch.Tensor] = []
    curr_token = last_confirmed
    # 注意：进入本轮前 draft KV 可能落后于 target 1 个（或上轮全接受 Bonus 后的 2 个）token，
    # 需先将未写入 draft KV 的已确认尾词元补齐喂入草稿模型
    for step in range(k):
        d_logits = draft_engine.forward_one_token(req, curr_token)  # [1, vocab]
        q_dist = logits_to_probs(d_logits, req.sampling_params, req.output_ids + draft_tokens)
        if req.sampling_params.temperature == 0:
            next_tok = int(d_logits.argmax(dim=-1).item())
        else:
            next_tok = int(torch.multinomial(q_dist, num_samples=1).item())
        draft_tokens.append(next_tok)
        draft_probs.append(q_dist.squeeze(0))
        curr_token = next_tok

    # ── 2. 目标模型单次批量验证全部 K + 1 个位置 ─────────────────────
    # 输入块为 [last_confirmed, d_0, d_1, ..., d_{K-1}]，长度固定为 K + 1
    verify_inputs = [last_confirmed] + draft_tokens
    # 为目标模型预分配足以容纳 K + 1 个新槽位的物理页，执行单次变长/定长批量前向
    t_logits = target_engine.paged_verify_forward(req, verify_inputs)  # [K + 1, vocab]

    # ── 3. 逐位置校验（贪心直接比对 argmax；随机采样执行修改拒绝采样） ──
    accepted_new: list[int] = []
    num_accepted_drafts = 0
    if req.sampling_params.temperature == 0:
        target_preds = t_logits.argmax(dim=-1).tolist()
        for i in range(k):
            if draft_tokens[i] == target_preds[i]:
                accepted_new.append(draft_tokens[i])
                num_accepted_drafts += 1
            else:
                accepted_new.append(target_preds[i])
                break
        else:
            # 全部 K 个草稿命中：领取第 K + 1 位的 Bonus Token
            accepted_new.append(target_preds[k])
    else:
        t_probs = torch.stack([
            logits_to_probs(
                t_logits[i : i + 1],
                req.sampling_params,
                req.output_ids + draft_tokens[:i],
            ).squeeze(0)
            for i in range(k + 1)
        ], dim=0)
        accepted_new, num_accepted_drafts = speculative_verify_step(
            torch.tensor(draft_tokens, device=t_logits.device),
            torch.stack(draft_probs, dim=0),
            t_probs,
        )

    # ── 4. 双端 KV Cache 精确回滚（核心不变量） ─────────────────────
    # 目标模型写入了 K + 1 个槽位；有效已确认位置为 orig_target_len + num_accepted_drafts + 1
    # 注意：最后一个新产出的 token（替换词元或 Bonus Token）尚未作为输入写入 KV，
    # 它将在下一轮 verify_inputs[0] 时写入，故当前目标 KV 有效长度应回滚为：
    new_target_kv_len = orig_target_len + num_accepted_drafts + 1
    target_engine.rollback_paged_kv(req, new_target_kv_len)

    # 草稿模型写入了 K 个槽位（对应 last_confirmed, d_0, ..., d_{K-2}）；
    # 若在位置 i = num_accepted_drafts < K 拒绝，则 draft KV 仅前 orig_draft_len + i + 1 有效；
    # 若全接受（num_accepted_drafts == K），则 d_{K-1} 尚未喂入 draft KV，下一轮需先补入 d_{K-1} 再起草
    draft_engine.rollback_and_sync_kv(req, num_accepted_drafts, draft_tokens, accepted_new)

    return accepted_new
```

### 5.3 生产级四大工程不变量（Engine Invariants）

在 MiniEngine 中打通投机解码最容易踩坑的地方往往不在采样公式本身，而在于与现有分页显存池、前缀缓存及 CUDA Graph 的边界交互：

1. **双端 KV Cache 精确回滚与 Bonus Token 错位陷阱**：
   - **目标模型零拷贝回滚**：在 `KVMemoryPool` 分页布局下，验证前预分配了容纳 $K + 1$ 个槽位的物理页；若最终接受了 $a \in \{0, \dots, K\}$ 个草稿（连同第 $a+1$ 个替换/奖励词元，本轮推进 $a + 1$ 个新输出，而目标 KV 中仅需保留 `last_confirmed` 及前 $a$ 个被接受草稿，共 $a + 1$ 个写入槽位，最后一个刚采样出的新词元留待下一轮作为输入写入）。回滚时**无需搬移任何张量数据**，只需将 `target_state.cache_seq_len` 设为 `orig_target_len + a + 1`，计算所需页数 `needed_pages = ceil(new_len / page_size)`，将 `page_table[needed_pages:]` 中多出的尾部物理页弹出归还 `pool.free()` 即可。
   - **草稿模型两类边界对齐**：草稿模型在起草 $K$ 个候选时，依次以 `last_confirmed, d_0, ..., d_{K-2}` 为输入，共向草稿 KV 写入了 $K$ 个槽位（注意第 $K$ 个候选 `d_{K-1}` 仅产出而尚未作为输入计算其自身的 KV）。因此验证结束后会出现两种容易写错的分支：
     - **中途拒绝**（$a < K$）：草稿模型前 $a + 1$ 个写入槽位（对应 `last_confirmed` 与 `d_0, ..., d_{a-1}`）完全有效，截断尾部被拒绝槽位后，下一轮只需直接喂入替换词元 `accepted_new[-1]`；
     - **全接受并领取 Bonus Token**（$a = K$）：草稿 KV 停留在 `d_{K-2}`，既缺少最后一个被接受草稿 `d_{K-1}` 的 KV，也尚未处理 `bonus_token`！下一轮起草前必须把 `[d_{K-1}, bonus_token]` 两个 Token 补入草稿前向，否则草稿与目标的上下文将发生永久性的 **1-Token 偏移（Drift）**，导致后续接受率断崖暴跌。
2. **与 Chunked Prefill 和 Radix Prefix Cache 的安全协同**：
   - 投机路径仅在请求完成 Prefill、进入 **Decode 阶段**后激活；Prefill 阶段（含 `--prefill-chunk-size` 分块）按 Milestone 3 原路径运行，并在请求首次切入 Decode 时同步为草稿模型执行一次轻量 Prefill 对齐前缀状态；
   - **Radix 树零脏读不变量**：严禁将处于“投机验证预分配态”或“尚未确认回滚态”的物理页挂入 `RadixCache`。只有在验证与回滚彻底完成、且请求生成结束或显式同步时，才允许将**经过目标模型确认且完整填满的页对齐物理页**调用 `insert_and_return` 写入全局基数树，防止并发请求共享到已被拒绝的脏草稿 KV。
3. **停止词截断与 `max_new_tokens` 边界处理**：
   - 单轮投机可能一次产出 $a + 1 > 1$ 个新词元，其中间位置可能提前命中 `<EOS>` / 停止词或触达 `sampling_params.max_new_tokens`。调度器在将 `accepted_new` 推入 `req.token_queue` 流式返回前，必须逐 Token 扫描停止条件并立即截断多余尾部词元，确保客户端接收到的输出流长度与非投机路径严格一致。
4. **CUDA Graph 捕获与 NVIDIA L4 核启动开销压制**：
   - NVIDIA L4 上 `Qwen/Qwen3-0.6B` 单步权重仅约 $1.2\text{ GB}$，HBM 访存极快，若在 Eager PyTorch 模式下串行跑 $K = 5$ 步草稿，Python 调度与数百次小内核启动开销（Launch Overhead）很容易把草稿耗时拉高至接近目标模型，彻底吞噬加速收益。
   - 借助 MiniEngine 现有的 `SCRATCH_PAGE = 0` 保留页机制，可以分别为**草稿模型单步前向**（固定输入长度 $1$）和**目标模型验证前向**（固定输入长度 $B \times (K + 1)$）捕获静态 CUDA Graph，这是在 Milestone 4 Track 2 Bonus (c) 中稳定达成 `conc=1` 下 $\ge 20\%$ TPOT 下降的关键工程杠杆。

---

## 6. CS349D 研讨班定量推演与批判性思考

### 6.1 课堂核心批判性讨论问题

1. **浮点非结合性与贪心一致性边界**：尽管定理 1 在实数域上证明了投机解码与目标模型严格等价，但在实际 GPU 硬件（BF16/FP16 Tensor Core）上，目标模型验证长度为 $K + 1$ 的小批量 GEMM 与非投机路径单 Token GEMV 采用不同的矩阵分块与累加归约顺序。由于 IEEE-754 浮点加法不满足结合律 $(a + b) + c \ne a + (b + c)$，当某个位置的 Top-1 与 Top-2 logit 差值处于机器精度量级（如 $< 10^{-3}$）时，即便采用贪心解码（`temperature = 0`），仍有极低概率引发单步 argmax 分叉并因自回归放大导致后续文本偏离。在工程调试中，可通过比对 `max |logits_verify - logits_decode|` 区分“真实代码 Bug（如位置编码/KV 回滚错误）”与“硬件数值噪声”。
2. **Repetition Penalty 与有状态采样的顺序依赖**：在 MiniEngine 的 `sampler.py` 中，`repetition_penalty != 1.0` 依赖于已生成的历史 `output_ids`。当一轮投机同时验证 $K + 1$ 个位置时，第 $i$ 个位置（$i \ge 1$）的目标 logits 施加重复惩罚时，必须使用 `req.output_ids + draft_tokens[:i]` 而非静止的 `req.output_ids`，否则会破坏前后步骤的分布等价性。
3. **跨章节系统联动**：投机解码在高并发下受制于 Compute Roofline，而 [Lecture 06：PD 分离](../lec06-disaggregation/) 将低并发低延迟 SLA 的 Decode 实例从重计算 Prefill 实例中解耦，天然为投机解码创造了稳定的低并发内存受限环境；同时，[Lecture 10：高效注意力内核](../lec10-efficient-attention/)（FlashInfer）提供的自定义掩码与变长分页验证原语，直接扫清了 SpecInfer 与 EAGLE-3 树状并行验证的底层算子性能瓶颈。

### 6.2 定量推演与系统分析题

{% details 推演 1：三词元离散分布手工验证修改拒绝采样的分布守恒 %}
**题目**：设词表仅含三个词元 $\mathcal{V} = \{A, B, C\}$。在某一解码步，目标模型条件分布为 $p = (0.50, 0.30, 0.20)$，草稿模型条件分布为 $q = (0.20, 0.60, 0.20)$。
1. 计算总变差距离 $D_{\text{TV}}(p, q)$ 与单步总体接受概率 $\beta$；
2. 写出拒绝后的归一化残差分布 $p'(x)$；
3. 分别计算经过修改拒绝采样后输出 $A, B, C$ 的最终边缘概率，验证其严格等于 $p$。

**解答**：
1. 总变差距离与接受率：

$$D_{\text{TV}}(p, q) = \frac{1}{2}\bigl(|0.50 - 0.20| + |0.30 - 0.60| + |0.20 - 0.20|\bigr) = \frac{1}{2}(0.30 + 0.30 + 0) = 0.30$$

$$\beta = \sum_{x \in \mathcal{V}} \min\!\bigl(p(x), q(x)\bigr) = 0.20 + 0.30 + 0.20 = 0.70 = 1 - D_{\text{TV}}(p, q)$$

2. 归一化残差分布 $p'(x) = \frac{\max(0, p(x) - q(x))}{1 - \beta}$：
   - 分子逐项计算：$\max(0, 0.50 - 0.20) = 0.30$，$\max(0, 0.30 - 0.60) = 0$，$\max(0, 0.20 - 0.20) = 0$；
   - 分母 $1 - \beta = 0.30$，故 $p' = (1.0, 0.0, 0.0)$（一旦触发拒绝，必然确定性重采样至被草稿低估的词元 $A$）。
3. 最终边缘概率校验：
   - $P(X = A) = q(A)\min\!\left(1, \frac{0.50}{0.20}\right) + (1 - \beta)p'(A) = 0.20 \times 1 + 0.30 \times 1.0 = 0.50 = p(A)$；
   - $P(X = B) = q(B)\min\!\left(1, \frac{0.30}{0.60}\right) + (1 - \beta)p'(B) = 0.60 \times 0.5 + 0.30 \times 0 = 0.30 = p(B)$；
   - $P(X = C) = q(C)\min\!\left(1, \frac{0.20}{0.20}\right) + (1 - \beta)p'(C) = 0.20 \times 1 + 0.30 \times 0 = 0.20 = p(C)$。

修改拒绝采样精确“削平”了草稿高估的 $B$（将概率从 $0.60$ 压回 $0.30$），并将削去的 $0.30$ 概率质量无损转移给了草稿低估的 $A$。
{% enddetails %}

{% details 推演 2：最优投机步数 $\gamma^*$ 与盈亏平衡临界接受率 $\alpha_{\min}$ %}
**题目**：在 CS349D-MiniEngine（`Qwen3-0.6B` 辅助 `Qwen3-8B`）单请求推理中，实测草稿与目标模型单步前向耗时比为 $c = 0.10$，低并发下验证免费（$\eta = 1$）。
1. 当平均单步接受率 $\alpha = 0.75$ 时，分别计算 $\gamma = 3, 4, 5, 6, 7$ 对应的期望产出长度 $\mathbb{E}[N]$、净墙钟加速比 $S(\gamma)$ 与每 Token 目标前向次数，确定最优步数 $\gamma^*$；
2. 证明使投机解码至少不慢于基线的临界接受率 $\alpha_{\min} = c$。

**解答**：
1. 代入 $\mathbb{E}[N] = \frac{1 - 0.75^{\gamma+1}}{0.25}$ 与 $S(\gamma) = \frac{\mathbb{E}[N]}{0.10\gamma + 1}$：
   - $\gamma = 3$：$\mathbb{E}[N] = 2.734$，单轮耗时 $1.30\,T_{\text{target}}$，$S(3) = 2.103\times$，目标前向/Token $= 0.366$；
   - $\gamma = 4$：$\mathbb{E}[N] = 3.051$，单轮耗时 $1.40\,T_{\text{target}}$，$S(4) = 2.179\times$，目标前向/Token $= 0.328$；
   - $\gamma = 5$：$\mathbb{E}[N] = 3.288$，单轮耗时 $1.50\,T_{\text{target}}$，$S(5) = \mathbf{2.192\times}$，目标前向/Token $= 0.304$；
   - $\gamma = 6$：$\mathbb{E}[N] = 3.466$，单轮耗时 $1.60\,T_{\text{target}}$，$S(6) = 2.166\times$，目标前向/Token $= 0.289$；
   - $\gamma = 7$：$\mathbb{E}[N] = 3.600$，单轮耗时 $1.70\,T_{\text{target}}$，$S(7) = 2.118\times$，目标前向/Token $= 0.278$。

   用边际判据核验：在 $\gamma = 5$ 处，$\frac{0.75^5}{0.10} = 2.373 > S(4) = 2.179$（应递增）；在 $\gamma = 6$ 处，$\frac{0.75^6}{0.10} = 1.780 < S(5) = 2.192$（应停止）。因此唯一全局最优步数为 **$\gamma^* = 5$**，这与 Milestone 4 Track 2 默认命令 `--speculative-num-draft-tokens 5` 完全吻合。
2. 对任意 $\gamma \ge 1$，$S(\gamma) > 1 \iff 1 + \sum_{k=1}^{\gamma}\alpha^k > 1 + \gamma c \iff \sum_{k=1}^{\gamma}\alpha^k > \gamma c$。若 $\alpha > c$，则取 $\gamma = 1$ 即满足 $S(1) = \frac{1+\alpha}{1+c} > 1$；反之若 $\alpha \le c$，因 $\alpha \in [0, 1]$ 对所有 $k \ge 1$ 均有 $\alpha^k \le \alpha \le c$，从而 $\sum_{k=1}^{\gamma}\alpha^k \le \gamma c$，对任意 $\gamma \ge 1$ 恒有 $S(\gamma) \le 1$。故盈亏平衡临界接受率为 **$\alpha_{\min} = c = 0.10$**。
{% enddetails %}

{% details 推演 3：高并发 Roofline 失效临界批大小 $B_{\text{cutoff}}$ 定量求解 %}
**题目**：某在线推理节点部署 BF16 目标模型，实测有效脊点批大小为 $B^*_{\text{ridge}} = 180$ tokens。当前投机解码配置参数为 $\alpha = 0.80$、$\gamma = 5$、$c = 0.08$（假设草稿模型在测试并发区间内仍处于内存受限区）。
1. 分别计算批大小 $B = 16$、$B = 64$、$B = 192$ 时的验证膨胀系数 $\eta(B, \gamma)$ 与净墙钟加速比 $S(B, \gamma)$；
2. 求解净加速比跌破 $1.0\times$（调度器必须自动关闭固定 $\gamma = 5$ 投机）的临界批大小 $B_{\text{cutoff}}$。

**解答**：
先算固定期望产出与草稿相对开销：$\mathbb{E}[N] = \frac{1 - 0.80^6}{0.20} = \frac{1 - 0.262144}{0.20} = 3.689$，$\gamma c = 5 \times 0.08 = 0.40$。
1. 分并发区段计算：
   - **$B = 16$**：总验证 Token 数 $M = 16 \times 6 = 96 \le 180$，处于纯内存受限区，$\eta = 1.0$，净加速比 $S(16, 5) = \frac{3.689}{0.40 + 1.0} = \mathbf{2.64\times}$；
   - **$B = 64$**：验证 Token 数 $M = 64 \times 6 = 384 > 180$，而基线 $B = 64 \le 180$，进入过渡区，$\eta = \frac{384}{180} = 2.133$，净加速比骤降至 $S(64, 5) = \frac{3.689}{0.40 + 2.133} = \mathbf{1.46\times}$；
   - **$B = 192$**：基线与验证均超过 $180$，步入纯计算受限区，$\eta = \gamma + 1 = 6.0$，净加速比跌至 $S(192, 5) = \frac{3.689}{0.40 + 6.0} = \mathbf{0.58\times}$（反减速 $42\%$）。
2. 在过渡区（$B \le 180 < 6B$）求解 $S(B_{\text{cutoff}}, 5) = 1$：

$$B_{\text{cutoff}} = \frac{\mathbb{E}[N] - \gamma c}{\gamma + 1} \cdot B^*_{\text{ridge}} = \frac{3.689 - 0.40}{6} \times 180 = 3.289 \times 30 \approx \mathbf{98.7}$$

可见当在线批大小超过 **$98$ 条请求**时——远早于基线解码自身触达计算脊点 $B^*_{\text{ridge}} = 180$——固定 $\gamma = 5$ 的投机解码即沦为负优化。
{% enddetails %}

{% details 推演 4：CPU Offloading 脊点重估与 PagedAttention 异构批回滚设计 %}
**题目**：
1. 结合 SpecInfer 评测结果，以 NVIDIA A100（有效 BF16 算力 $240\text{ TFLOPS}$）通过 PCIe Gen4 x16（实测有效流式带宽 $24\text{ GB/s}$）执行 CPU 参数卸载推理，重新估算有效脊点 $B^*_{\text{ridge}}$，解释为何 SpecInfer 在 Offloading 场景下获得了比分布式 GPU 推理更高的加速比（$2.6\times$–$3.5\times$ vs $1.5\times$–$2.8\times$）；
2. 在支持 Continuous Batching 与 PagedAttention 的生产引擎中，同批次内请求 A 在 $\gamma = 5$ 下接受全部 $5$ 个草稿（共推进 $6$ 个 Token），而请求 B 接受 $0$ 个草稿（共推进 $1$ 个 Token）。请说明目标模型分页 KV 回滚、草稿模型状态同步与静态 CUDA Graph 兼容的工程解法。

**解答**：
1. **CPU Offloading 脊点重估**：将 HBM 带宽替换为 PCIe 流式带宽 $24\text{ GB/s} = 0.024\text{ TB/s}$，有效脊点飙升至：

$$B^*_{\text{ridge, offload}} = \frac{240\text{ TFLOPS}}{0.024\text{ TB/s}} = \mathbf{10{,}000\text{ tokens}}$$

   相比 HBM 场景约 $150$–$240$ tokens 的脊点扩大了近两个数量级。因此在 Offloading 推理中，SpecInfer 可以安全地把词元树展开到更大宽度与深度（如数十至上百节点），单次经 PCIe 拉取目标权重顺带验证整棵树几乎不增加任何计算墙钟时间，同时大幅压低 PCIe 权重传输总次数，因而取得了高达 $2.6\times$–$3.5\times$ 的显著加速。
2. **异构接受长度与 PagedAttention / CUDA Graph 协同设计**：
   - **目标分页 KV 零拷贝回滚**：两请求验证前均预分配足以容纳 $6$ 个槽位的物理页。验证后请求 A 保留全部 $6$ 个新槽位；请求 B 仅保留第 $1$ 个槽位，直接将其 `cache_seq_len` 减 $5$，若末尾物理页不再含任何有效槽位则立即从 `page_table` 弹出归还 `KVMemoryPool._free`，全程零数据搬移；
   - **草稿异构对齐**：请求 B 截断草稿尾部无效 KV 后，下一轮只需输入 $1$ 个替换词元；请求 A 因拿到 Bonus Token，草稿 KV 落后于目标 $2$ 个词元（`d_4` 与 `bonus_token`），需通过小批量变长/2-Token 草稿同步步补齐状态，随后再进入统一 $K$ 步起草；
   - **静态 CUDA Graph 兼容**：由于每轮目标验证前所有活跃请求的候选长度统一固定为 $K + 1$（树验证下统一固定为 $N_{\text{tree}}$），输入张量维度齐整为 $B \times (K + 1)$，配合 PagedAttention / FlashInfer 读取各请求异构长度的历史 `block_table` 与 `cache_seq_len`，即可直接命中预捕获的定长验证 CUDA Graph（不足捕获档位的 Padding 槽位写入 `SCRATCH_PAGE = 0`）。
{% enddetails %}

---

<div class="takeaway" markdown="1">
**本讲核心要点总结**

1. **物理动因与边界**：低并发自回归 Decode（$B=1$）的算术强度仅为 $1\text{ FLOP/Byte}$，远低于现代 GPU 脊点（$150$–$400\text{ FLOPs/Byte}$）。投机解码本质上不是减少算力的算法，而是用低并发下闲置的 Tensor Core 算力去摊销 HBM 权重访存延迟；一旦批验证 Token 数 $B(\gamma+1)$ 跨越有效脊点 $B^*_{\text{ridge}}$，验证不再免费，净加速比必然在 $B > B_{\text{cutoff}}$ 后跌破 $1.0\times$。
2. **无损采样数学基石**：Leviathan et al.（ICML 2023）的修改拒绝采样通过将高估词元削去的概率质量精准转移至归一化残差分布 $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$，确立了单步接受率 $\beta = 1 - D_{\text{TV}}(p, q)$，并严格证明输出序列的联合分布与目标模型完全恒等；正加速的充要条件为 $\alpha > c$。
3. **树并行验证与特征复用演进**：SpecInfer（ASPLOS 2024）借助 Boost-Tuned SSMs、Depth-Based RoPE、拓扑感知因果掩码与融合 Tree Attention 将 LLM 重构为词元树并行验证器，配合多候选迭代残差拒绝采样保证随机无损，在分布式与参数卸载推理中分别实现 $1.5\times$–$2.8\times$ 与 $2.6\times$–$3.5\times$ 加速；前沿生产架构（**EAGLE-3** 与 **DeepSeek Native MTP**）进一步通过多层隐藏特征融合、训练期测试（TTT）与共享 `lm_head`，将草稿开销压至 $c \approx 0.01\text{–}0.03$ 同时大幅推高接受率。
4. **CS349D-MiniEngine Milestone 4 工程要诀**：落地 Track 2（`Qwen3-0.6B` $\to$ `Qwen3-8B`）的核心在于守住四条不变量——严格词表与采样变换对齐（贪心 Token-Identical、MMLU $\pm 1\text{ pp}$）、目标分页零拷贝回滚与草稿 Bonus Token 状态补齐、Radix 前缀树仅提交已验证满页、以及借助 CUDA Graph 压制 NVIDIA L4 的低并发核启动开销。
</div>
