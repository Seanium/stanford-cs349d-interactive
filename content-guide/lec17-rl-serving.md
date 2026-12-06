在预训练（Pretraining）与监督微调（SFT）中，整条序列的所有 Token 在前向开始前完全已知，计算主体是高算术强度的稠密矩阵乘（GEMM），集群长期运行在 **Compute-Bound** 区间。进入推理模型（Reasoning Models）的强化学习后训练（RLHF / RLVR）后，硬件负载结构发生根本反转：每轮策略迭代必须先由 Actor 从零自回归解码 $B_p \times G$ 条长度达数千至数万 Token 的长思维链（Long CoT），再执行一次全序列前向与反向策略更新。由于自回归生成是典型的 **HBM 带宽受限（Memory-Bound）** 与 **重尾长度偏斜** 负载，**Inference Rollout 取代反向传播占据整个 RL 训练墙钟时间的 70%–85%**——现代 RL 后训练系统的本质，就是**带权重周期刷新的大规模异构推理服务系统**。

本精学指南对应 Stanford CS349D Spring 2026 第 17 讲（Wed May 27: *Reinforcement Learning*），从显存账本、Roofline 算术强度、集合通信带宽与顺序统计量第一性原理出发，系统拆解本讲三篇核心文献：选读基石 **[DeepSeek-R1 Technical Report](https://arxiv.org/abs/2501.12948)**（DeepSeek-AI, 2025.01）、必读论文一 **[HybridFlow / veRL](https://arxiv.org/abs/2409.19256)**（EuroSys 2025）与必读论文二 **[RLHFuse](https://arxiv.org/abs/2409.13221)**（PKU & ByteDance, 2024.09），并延伸至后 DeepSeek-R1 时代的异步分离式部分回放（Partial Rollout）架构与 `CS349D-MiniEngine` 源码映射。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. DeepSeek-R1 与负载反转</div>
    <p><strong>GRPO + RLVR</strong> 移除等规模 Critic 与神经奖励模型，将静态训练显存立减 <strong>50%</strong>；$G$ 倍组采样与涌现式长 CoT 将 <strong>70%–85% 墙钟时间</strong>推向 Memory-Bound 自回归 Rollout。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. HybridFlow (veRL) 混合控制流</div>
    <p><strong>节点间 Single-Controller + 节点内 Multi-Controller</strong> 分层解耦，以 <code>DataProto</code> 与 <code>@register</code> 屏蔽底层切分，数十行 Python 编排 PPO/GRPO/ReMax，保留原生 3D 并行 SPMD 性能。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. 3D-HybridEngine 原位重切分</div>
    <p>按微组 $m = (T_t P_t)/T_g$ 在机内 NVLink 域执行局部 AllGather，彻底消除同置双份权重冗余：70B 模型每卡净释 <strong>35 GB HBM</strong> 给 KV Cache，同步延迟压至亚秒级（机内 <strong>68 ms</strong>）。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. RLHFuse 两级阶段融合</div>
    <p>击穿块同步长尾气泡 $\beta = 1 - \bar{L}/L_{\max}$ 与双倍 1F1B 气泡：<strong>跨阶段</strong>样本迁移提前执行 Ref/RM + <strong>阶段内</strong> Actor/Critic 微批交错填泡，端到端最高提速 <strong>3.7×</strong>。</p>
  </div>
</div>

---

## 一、选读基石：DeepSeek-R1、GRPO 与 RL 负载结构反转

**文献出处**：DeepSeek-AI（Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song 等），*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*，2025 年 1 月，[`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948)。

在传统面向对话对齐的 RLHF（如 InstructGPT 采用的 PPO）中，模型回复平均长度仅 $200\text{–}512$ Token，Rollout 与梯度更新耗时大致相当。**DeepSeek-R1-Zero** 直接以基座模型 **DeepSeek-V3-Base** 为起点，跳过 SFT 冷启动，在基于规则的可验证奖励（Reinforcement Learning with Verifiable Rewards, **RLVR**）下实施大规模纯强化学习，使模型在无需人类示范 CoT 的前提下自发涌现出自我反思（Reflection）、交叉验证（Verification）与错误回溯（Backtracking）等“顿悟时刻（Aha Moment）”，同时彻底重构了集群的显存与算力账本。

### 1.1 RLVR 规则奖励与 GRPO 去 Critic 化显存账本

DeepSeek-R1-Zero 摒弃易遭奖励黑客（Reward Hacking）攻击且显存沉重的神经奖励模型（Neural Reward Model），改用两类确定性规则奖励：
1. **准确率奖励（Accuracy Rewards）**：数学竞赛题校验 `\boxed{}` 中的最终答案精确匹配；编程题（LeetCode / Codeforces）将生成代码投入编译执行沙箱，按预置单元测试通过率打分。
2. **格式奖励（Format Rewards）**：强制将内部推理草稿置于 `<think>...</think>` 之间、将最终回答置于 `<answer>...</answer>` 之间，在输出结构上隔离思考链与最终解答。

算法层面，传统 PPO 需同时训练与 Actor 同规模的 **Critic 价值网络 $V_\psi$** 以计算每个 Token 的广义优势估计（GAE）。当奖励仅在数万 Token 结尾处由规则稀疏给出时，Critic 不仅难以准确拟合中间推理步骤价值，还使训练态显存直接翻倍。**GRPO（Group Relative Policy Optimization）** 彻底移除 Critic，改为对同一提示词 $q$ 采样 $G$ 条轨迹并以组内相对回报充当基线。

设单模型参数量为 $\Psi$。在标准 BF16 混合精度 + AdamW 训练下，一个可训练模型的静态状态包括：BF16 权重 $2\Psi$、BF16 梯度 $2\Psi$，以及 FP32 优化器状态（FP32 主权重 $4\Psi$ + 一阶动量 $4\Psi$ + 二阶动量 $4\Psi$ = $12\Psi$），合计 **$16\Psi$ 字节**；冻结推理模型仅需 BF16 权重 **$2\Psi$ 字节**。由此可得 PPO 与 GRPO 的完整静态显存账本：

| 模型组件 | 传统 PPO 静态显存（BF16 + AdamW） | GRPO (DeepSeek-R1) 静态显存 | 架构变化与系统影响 |
| :--- | :--- | :--- | :--- |
| **Actor（可训练）** | $16\Psi$ | $16\Psi$ | 保留权重、梯度与 AdamW 优化器状态 |
| **Critic（可训练）** | $16\Psi$ | **$0$（完全移除）** | **可训练态显存立减 50%**，消除 Critic 前向/反向与 1F1B 流水线 |
| **Reference（冻结）** | $2\Psi$ | $2\Psi$ | 仅需前向推理计算 $\log \pi_{\text{ref}}$ |
| **Reward（打分器）** | $2\Psi$（神经 RM） | **$\approx 0$（CPU 规则沙箱）** | 正则匹配 / 代码编译执行脱离 GPU HBM，转向 CPU 异步集群 |
| **静态显存合计** | **$36\Psi$** | **$18\Psi$（减半）** | 同等集群可释放海量 HBM 用于大批量长 CoT KV Cache |
| **Rollout 放大倍数** | 通常 1 条/Prompt（短回复 $200\text{–}512$ tok） | **$G$ 条/Prompt（典型 $G = 8\text{–}64$，长 CoT 数千–数万 tok）** | **KV Cache 容量与 Decode HBM 带宽取代训练成为绝对瓶颈** |

### 1.2 GRPO 目标函数与无偏非负 KL 估计器推导

对每个输入提示词 $q \sim P(Q)$，使用旧策略 $\pi_{\theta_{\text{old}}}$ 自回归采样 $G$ 条完整输出轨迹 $\{o_1, o_2, \dots, o_G\}$，由规则验证器获得标量奖励 $\{r_1, \dots, r_G\}$。GRPO 以组内 Z-Score 标准化回报作为第 $i$ 条轨迹所有 Token 的统一优势估计：

$$\hat{A}_{i,t} = A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\})}$$

策略更新最大化如下带裁剪重要性采样与显式 KL 正则的目标函数：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Big( \rho_{i,t}(\theta)\,\hat{A}_{i,t},\; \text{clip}\!\big(\rho_{i,t}(\theta),\, 1-\varepsilon,\, 1+\varepsilon\big)\hat{A}_{i,t} \Big) - \beta\,\mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) \right) \right]$$

其中逐 Token 策略概率比为 $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。不同于传统 PPO 将 $-\beta \log(\pi_\theta / \pi_{\text{ref}})$ 混入每步奖励再送入 GAE，GRPO 直接在损失项中引入 Schulman $k_3$ 形式的 KL 散度估计器：

$$\widehat{\mathbb{D}}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1$$

<div class="formula-card">

<div class="box-label">公式推导 · 为何 $k_3$ 估计器同时保证严格无偏性与逐点非负性？</div>

记单步条件分布上的概率比 $r(x) = \frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} > 0$（省略条件前缀 $q, o_{i,<t}$），令 $k_1(x) = -\log r(x) = \log \frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}$ 与 $k_3(x) = r(x) - \log r(x) - 1$。

**1. 期望无偏性证明（采样自 $\pi_\theta$）**：
计算 $r(x)$ 在 $\pi_\theta$ 下的期望：

$$\mathbb{E}_{x \sim \pi_\theta}[r(x)] = \sum_{x} \pi_\theta(x) \cdot \frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} = \sum_{x} \pi_{\text{ref}}(x) = 1$$

因此 $r(x) - 1$ 是一个零均值控制变量（Control Variate）：

$$\mathbb{E}_{x \sim \pi_\theta}[k_3(x)] = \underbrace{\mathbb{E}_{x \sim \pi_\theta}[r(x) - 1]}_{=\,0} + \mathbb{E}_{x \sim \pi_\theta}\!\left[\log \frac{\pi_\theta(x)}{\pi_{\text{ref}}(x)}\right] = \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

**2. 逐点非负性证明**：
令 $u = \log r(x) \in \mathbb{R}$，则 $r(x) = e^u$。由于指数函数 $f(u) = e^u$ 严格凸且在 $u = 0$ 处的切线为 $1 + u$，对任意实数 $u$ 恒成立不等式 $e^u \ge 1 + u$，移项即得：

$$k_3(x) = e^u - u - 1 \ge 0 \quad (\forall x,\; \text{等号成立当且仅当 } \pi_\theta(x) = \pi_{\text{ref}}(x))$$

**3. 工程方差优势**：朴素估计器 $k_1(x) = \log(\pi_\theta / \pi_{\text{ref}})$ 虽然期望无偏，但在单个 Token 上可正可负（当 $\pi_\theta < \pi_{\text{ref}}$ 时为负值），在长 CoT 蒙特卡洛采样下方差极大；而 $k_3(x)$ 利用控制变量 $r(x) - 1$ 与 $-\log r(x)$ 在 $r \approx 1$ 附近一阶项完全抵消（泰勒展开 $k_3 = \frac{1}{2}(r - 1)^2 + O((r-1)^3)$），既恒非负又大幅压低梯度方差。

</div>

### 1.3 第一性原理推导：为何 Rollout 独占 70%–85% 墙钟时间？

从硬件 Roofline 模型（见 [Lecture 01](../lec01-introduction/) 与 [Lecture 12](../lec12-moe-serving/)）可直接推导出 Rollout 与 Training 之间的时间剪刀差。

<div class="formula-card">

<div class="box-label">公式推导 · RL 单步迭代中 Rollout 耗时占比的 Roofline 定量模型</div>

设每轮 GRPO 包含 $B_p$ 个 Prompt，组大小 $G$，平均生成长度 $\bar{L}$，总生成 Token 数为 $N_{\text{tok}} = B_p \cdot G \cdot \bar{L}$。考虑参数量为 $\Psi$ 的稠密模型（BF16 权重 $2\Psi$ 字节），部署于 H100 SXM 集群（BF16 峰值 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM 带宽 $M_{\text{bw}} = 3.35\text{ TB/s}$，硬件拐点 $I^*_{\text{hw}} = F_{\text{peak}} / M_{\text{bw}} \approx 295\text{ FLOP/Byte}$）。

**Step 1：两阶段浮点运算总量对比**
- **Rollout 自回归解码**：生成 $N_{\text{tok}}$ 个 Token 的线性投影总计算量约为 $\text{FLOPs}_{\text{rollout}} \approx 2\Psi N_{\text{tok}}$（忽略相对较小的注意力点积项）；
- **Policy Update 训练阶段**：整批 $N_{\text{tok}}$ 序列已完全已知，按 Packed Sequence 打包执行：`ref_log_prob` 前向（$2\Psi N_{\text{tok}}$）+ Actor 前向与反向传播（$6\Psi N_{\text{tok}}$，若多 Epoch 迭代或独立重算 `old_log_prob` 则约 $8\Psi\text{–}10\Psi N_{\text{tok}}$）。取典型单轮更新基准 $\text{FLOPs}_{\text{train}} \approx 8\Psi N_{\text{tok}}$，即**训练阶段的纯计算量约是 Rollout 的 $4\times$**。

**Step 2：有效算力利用率（MFU）的悬殊反差**
- **训练阶段（Compute-Bound）**：打包后的序列 Token 数可达数万，算术强度远超 $295\text{ FLOP/Byte}$，借助 FlashAttention（见 [Lecture 10](../lec10-efficient-attention/)）与高并行 GEMM，稳态 $\text{MFU}_{\text{train}} \approx 0.45\text{–}0.50$；
- **Rollout 阶段（Memory-Bound + 长尾批萎缩）**：Decode 每步每条活跃序列仅生成 1 个 Token，需遍历全部权重 $2\Psi$ 及所有活跃请求的平均 KV Cache $\bar{M}_{\text{KV}}$。设单模型副本有效并发批大小为 $b_{\text{eff}}$，则算术强度为：

$$\text{AI}_{\text{decode}} = \frac{2\Psi \cdot b_{\text{eff}}}{2\Psi + b_{\text{eff}} \cdot \bar{M}_{\text{KV}}}$$

代入 70B GQA 模型（$2\Psi = 140\text{ GB}$，每 Token 全模型 KV 占 $320\text{ KiB}$，平均 CoT 长度 $\bar{L} = 8{,}192 \implies$ 生成中段均值 $\bar{M}_{\text{KV}} \approx \frac{1}{2} \times 8{,}192 \times 320\text{ KiB} \approx 1.25\text{ GiB}$）。即便单副本并发维持 $b_{\text{eff}} = 16$：

$$\text{AI}_{\text{decode}} \approx \frac{2 \times 70\text{ G} \times 16}{140\text{ GB} + 16 \times 1.34\text{ GB}} \approx 13.9\text{ FLOP/Byte} \ll 295\text{ FLOP/Byte}$$

理论峰值利用率上限仅为 $13.9 / 295 \approx 4.7\%$；叠加长尾拖尾期 $b_{\text{eff}}$ 断崖跌至 $1\text{–}2$ 的影响，整个 Rollout 阶段的平均有效算力利用率仅为 $\text{MFU}_{\text{rollout}} \approx 2.5\%\text{–}5.0\%$。

**Step 3：墙钟时间占比推导**
两阶段墙钟耗时之比为：

$$\frac{T_{\text{rollout}}}{T_{\text{train}}} = \frac{\text{FLOPs}_{\text{rollout}} / \text{MFU}_{\text{rollout}}}{\text{FLOPs}_{\text{train}} / \text{MFU}_{\text{train}}} = \frac{1}{4} \cdot \frac{\text{MFU}_{\text{train}}}{\text{MFU}_{\text{rollout}}}$$

取 $\text{MFU}_{\text{train}} = 0.48$：
- 当 $\text{MFU}_{\text{rollout}} = 0.050$ 时，$\frac{T_{\text{rollout}}}{T_{\text{train}}} = 2.4 \implies \frac{T_{\text{rollout}}}{T_{\text{rollout}} + T_{\text{train}}} = \frac{2.4}{3.4} \approx \mathbf{70.6\%}$；
- 当 $\text{MFU}_{\text{rollout}} = 0.025$（更长 CoT 或更重拖尾）时，$\frac{T_{\text{rollout}}}{T_{\text{train}}} = 4.8 \implies \frac{T_{\text{rollout}}}{T_{\text{rollout}} + T_{\text{train}}} = \frac{4.8}{5.8} \approx \mathbf{82.8\%}$。

这一定量结果精确解释了为何在 DeepSeek-R1 类后训练集群中，尽管训练计算量是生成的 4 倍，**Rollout 却稳定吞噬 70%–85% 以上的端到端墙钟时间**。

</div>

```text
单步 GRPO 迭代 · 计算量 (FLOPs) vs 墙钟时间 (Wall-Clock Time) 剪刀差示意
================================================================================
FLOPs 占比 : [=== Rollout ~20% ===][============== Ref + Actor Train ~80% ==============]
             (2Ψ·N_tok, Memory-Bound)               (8Ψ·N_tok, Compute-Bound)

墙钟时间占比: [===================== Rollout 70%–85% =====================][Train 15%–30%]
             ▲ HBM 带宽墙 (AI ~ 14 FLOP/B) + 长尾拖尾 (b_eff 跌至 1~2)      ▲ MFU ~48%
```

<div class="intuition-box">

<div class="box-label">工程协同 · GRPO 组采样与 Prefix Caching（RadixAttention）的 $G$ 倍红利</div>

在 GRPO 中，单个提示词 $q$（在代码库修复、长文档推理中常达 $2\text{K–}8\text{K}$ Token）会衍生出 $G$ 条并发 Rollout 轨迹（典型 $G = 16\text{–}64$）。若推理引擎支持树状物理 KV 页共享（如 [Lecture 03](../lec03-serving-engines/) 与 [Lecture 08](../lec08-sglang-guest/) 剖析的 **SGLang RadixAttention** 或 **vLLM Automatic Prefix Caching**）：
1. **Prefill 计算量缩减 $G$ 倍**：同一组 $G$ 条轨迹只需对共享前缀 $q$ 执行 **1 次 Prefill**；
2. **Prompt KV 显存占用缩减 $G$ 倍**：在整段长 CoT 解码期间，$G$ 条轨迹通过分页块表指向同一组只读前缀 KV 物理块，直接释放大量 HBM 提升并发批大小 $B$；
3. **训练端 Tree Attention 延伸**：若训练后端支持树状共享前缀掩码，还可进一步消除同组 $G$ 条轨迹在前向/反向中对 Prompt $q$ 的重复计算。

这正是工业界 `veRL + SGLang` 组合在 GRPO 长推理训练中表现突出的核心底层协同。

</div>

---

## 二、必读论文一：HybridFlow（veRL）——分层混合控制流与 3D-HybridEngine

**文献出处**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu（ByteDance & HKU），*HybridFlow: A Flexible and Efficient RLHF Framework*，EuroSys 2025，[`arXiv:2409.19256`](https://arxiv.org/abs/2409.19256)（官方开源实现 `volcengine/verl`）。

### 2.1 问题诊断：多模型数据流图的控制与并行双重困境

与单模型预训练不同，RLHF / GRPO 本质上是一个**异构多模型数据流图（Multi-Model Dataflow Graph）**，包含 Actor Rollout、Actor Train、Critic（可选）、Reference Policy 与 Reward Model（或规则验证器）。该计算图呈现两层耦合复杂度：
- **节点内部（Intra-Node）**：每个模型节点自身是一个采用 3D 并行（TP + PP + DP）的高性能分布式程序；
- **节点之间（Inter-Node）**：有向边代表跨角色、多对多的分布式张量重分布与广播通信，且不同算法拓扑迥异（PPO 含 Critic 与 GAE，ReMax 需额外一次 Greedy Rollout 作基线，GRPO 需对每个 Prompt 执行 $G$ 路采样与组内归一化）。

既有 RLHF 框架在控制流范式上陷入非此即彼的两难：

| 控制流范式 | 代表系统 | 核心执行机制 | 优势 | 致命短板 |
| :--- | :--- | :--- | :--- | :--- |
| **纯单控制器（Single-Controller）** | 早期 Ray RL 框架、ColossalChat（部分） | 单一中心进程显式编排并向每个 GPU Worker 下发算子级控制与张量 | 集中式编程视图，数十行 Python 即可切换 PPO / GRPO / ReMax | 中心进程必须感知底层切分，带来高昂的跨进程 RPC 派发与序列化开销 |
| **纯多控制器（Multi-Controller）** | DeepSpeed-Chat、Megatron-LM / NeMo-Aligner、早期 OpenRLHF | 所有 GPU 进程以 SPMD 模式运行同一代码，各自负责本地计算与点对点跨角色通信 | 零中心控制派发税，节点内 3D 并行与 NCCL 执行效率极高 | 算法逻辑、模型实现与设备映射硬编码耦合，改算法或换放置策略需重写大量通信代码 |
| **分层混合控制流（HybridFlow）** | **HybridFlow / veRL** | **节点间 Single-Controller + 节点内 Multi-Controller** | **兼得算法拓扑的极高灵活性与底层 3D 并行引擎的零开销执行** | 超万卡规模下需控制中心 `DataProto` 元数据与调度序列化开销 |

与此同时，**训练引擎与推理引擎的并行布局存在结构性失配**：Actor 训练为了容纳参数、梯度、激活与 AdamW 优化器状态，常采用较高张量并行度与流水线并行度 $(T_t, P_t, D_t)$；而 Rollout 自回归解码追求低延迟与大 KV 池并发，偏好无流水线气泡的布局 $(T_g, P_g = 1, D_g)$。直接分池部署或朴素同置双副本都会触发严重的算力空转或 HBM 浪费。

### 2.2 分层混合编程模型与解耦抽象

HybridFlow 将“算法数据流编排”与“分布式张量计算”切分到两个正交控制平面：

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ 控制平面 I：Single-Controller Driver (单节点 Python 进程)                   │
│   编写线性算法伪代码：prompts -> generate() -> ref_logprob() -> update()     │
└───────────────┬───────────────────────────────────────────▲───────────────┘
                │ @register(dispatch_mode)                  │ collect_mode
                │ 自动按 DP 切片、按 TP/PP 广播 DataProto     │ 仅从 DP 主 Rank 汇聚
┌───────────────▼───────────────────────────────────────────┴───────────────┐
│ 控制平面 II：Multi-Controller WorkerGroup (绑定至 ResourcePool)             │
│                                                                           │
│  [DP Rank 0: TP=4, PP=2]        [DP Rank 1: TP=4, PP=2]        ...        │
│  ┌────────────────────────┐     ┌────────────────────────┐                │
│  │ 原生 SPMD 高速执行      │     │ 原生 SPMD 高速执行      │ (零中心算子干预) │
│  │ Megatron / FSDP / vLLM │     │ Megatron / FSDP / vLLM │                │
│  └────────────────────────┘     └────────────────────────┘                │
└───────────────────────────────────────────────────────────────────────────┘
```

三项核心抽象完成彻底解耦：
1. **`ResourcePool`（物理资源虚拟池化）**：对集群物理 GPU 拓扑建模。不同模型角色可绑定至独立 `ResourcePool`（分池放置），亦可绑定至同一 `ResourcePool`（同置共卡），更改设备映射策略无需改动算法代码。
2. **`WorkerGroup`（节点内 Multi-Controller 容器）**：每个模型角色封装为一个 `WorkerGroup`，内部以纯 SPMD 模式运行原生 **Megatron-LM**、**PyTorch FSDP**、**vLLM** 或 **SGLang**，中心控制器完全不干预算子级内部集合通信。
3. **`DataProto` 与 `@register` 传输协议**：Driver 仅操作统一逻辑数据容器 `DataProto`（封装 `TensorDict` 与非张量元数据），彻底屏蔽底层引擎的 3D 并行切分。当 Driver 调用带有 `@register(dispatch_mode, collect_mode)` 的方法时，框架自动按目标 `WorkerGroup` 的 DP 组切片、沿 TP/PP 维复制下发；计算完毕后仅从每个 DP 组的代表 Rank 回收结果（消除 TP/PP 冗余副本回传）。

下面为 HybridFlow（`veRL`）编排完整 GRPO / PPO 迭代循环的核心代码骨架：

```python
# 控制平面 I：Single-Controller Driver（集中式定义任意 RL 数据流拓扑）
# 控制平面 II：WorkerGroup 内部以 Multi-Controller SPMD 模式运行 Megatron/FSDP/vLLM

# 1. 资源池映射：修改此处即可在同置 (Colocated) 与分池 (Disaggregated) 间零代码切换
resource_pool = ResourcePool(process_on_nodes=[8, 8, 8, 8])  # 4 nodes × 8 GPUs = 32 GPUs

# 2. 绑定底层 3D 并行计算引擎至 WorkerGroup
actor_rollout_wg = RayWorkerGroup(resource_pool, ActorRolloutWorker)  # 封装 3D-HybridEngine
ref_policy_wg    = RayWorkerGroup(resource_pool, RefPolicyWorker)
# critic_wg      = RayWorkerGroup(resource_pool, CriticWorker)        # PPO 启用，GRPO 省略

# Worker 侧通过声明式 @register 解耦数据切分与汇聚协议：
# class ActorRolloutWorker(Worker):
#     @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, collect_mode=Collect.DP_COMPUTE_PROTO)
#     def generate_sequences(self, prompts: DataProto) -> DataProto: ...

# 3. 线性 Python 循环清晰表达完整 RL 闭环（切换 PPO / ReMax / GRPO 仅需改动此处几行）
for step in range(total_steps):
    batch: DataProto = dataloader.next()

    # Step A: 自回归 Rollout（3D-HybridEngine 原位重切分权重至 vLLM/SGLang 推理布局）
    gen_batch = actor_rollout_wg.generate_sequences(batch)

    # Step B: 计算参考策略对数概率与规则验证/奖励模型打分
    ref_log_prob = ref_policy_wg.compute_ref_log_prob(gen_batch)
    rewards      = reward_fn(gen_batch)  # CPU 规则沙箱（RLVR）或 RewardModel WorkerGroup

    # Step C: Driver 端轻量计算优势函数（GRPO 组内 Z-Score 标准化或 PPO GAE）
    batch = compute_advantage(gen_batch, ref_log_prob, rewards, algo="grpo")

    # Step D: 策略更新（3D-HybridEngine 销毁临时推理缓冲与 KV，零通信切回 3D 并行训练）
    actor_metrics = actor_rollout_wg.update_actor(batch)
```

### 2.3 3D-HybridEngine 显存账本与微组重切分通信推导

为同时根除“同步分池导致近半集群算力空转”与“朴素同置双副本侵占 KV Cache”两大弊病，HybridFlow 提出 **3D-HybridEngine**，在同组 GPU 上实现**零冗余权重常驻与原位轻量级重切分**。下面从第一性原理给出完整定量推导：

<div class="formula-card">

<div class="box-label">公式推导 · 同步分池利用率上界、双副本冗余与 3D-HybridEngine 微组通信界</div>

设 Actor 模型参数量为 $\Psi$（BF16 权重总量为 $2\Psi$ 字节），集群共有 $N$ 张 GPU。
- **训练态并行布局**：Megatron 3D 并行 $(T_t, P_t, D_t)$，满足 $T_t \cdot P_t \cdot D_t = N$。每卡持有的训练权重分片为 $M_{w,\text{train}} = \frac{2\Psi}{T_t P_t}$；
- **推理态并行布局**：vLLM / SGLang 布局 $(T_g, P_g = 1, D_g)$，满足 $T_g \cdot D_g = N$（通常 $P_g = 1$ 消除推理流水线气泡，且 $T_g \mid T_t P_t$）。每卡在 Rollout 时需持有推理权重分片 $M_{w,\text{gen}} = \frac{2\Psi}{T_g}$。

**1. 为何同步独立分池（Disaggregated Separate Pools）必然浪费近半集群？**

将 $N$ 张卡划分为推理池 $N_{\text{gen}} = p N$ 与训练池 $N_{\text{train}} = (1 - p) N$（$0 < p < 1$）。设单步迭代所需的总等效计算工作量分别为 $W_{\text{gen}}$ 与 $W_{\text{train}}$（单位：GPU·秒），定义负载比 $\kappa = W_{\text{gen}} / W_{\text{train}}$。
- **理想同置耗时（全员 $N$ 卡依次执行两阶段）**：$T_{\text{coloc}} = \frac{W_{\text{gen}} + W_{\text{train}}}{N}$；
- **同步分池耗时（严格 On-Policy 下两池互斥等待）**：

$$T_{\text{disagg}}(p) = \frac{W_{\text{gen}}}{p N} + \frac{W_{\text{train}}}{(1 - p) N}$$

对 $p$ 求导置零，得理论最优分池配比 $p^* = \frac{\sqrt{W_{\text{gen}}}}{\sqrt{W_{\text{gen}}} + \sqrt{W_{\text{train}}}}$，代回得最小同步分池耗时 $T_{\text{disagg}}(p^*) = \frac{(\sqrt{W_{\text{gen}}} + \sqrt{W_{\text{train}}})^2}{N}$。即使配比达到理论最优，同步分池的集群有效算力利用率上限仍被锁死在：

$$U^*_{\text{sync-disagg}} = \frac{T_{\text{coloc}}}{T_{\text{disagg}}(p^*)} = \frac{W_{\text{gen}} + W_{\text{train}}}{\big(\sqrt{W_{\text{gen}}} + \sqrt{W_{\text{train}}}\big)^2} = \frac{1 + \kappa}{\big(1 + \sqrt{\kappa}\big)^2}$$

代入典型值：若两阶段工作量均衡（$\kappa = 1$），利用率上限仅为 **$50.0\%$**；即便在长 CoT 场景下 Rollout 占总工作量 80%（$\kappa = 4$），即便按 $2:1$ 最优切池，利用率上限仍只有 $\frac{5}{9} \approx \mathbf{55.6\%}$——且每步还须跨池全量广播 $2\Psi$ 权重。

**2. 朴素同置双副本 vs 3D-HybridEngine 显存账本**
- **朴素同置双副本（Naive Colocated）**：全部 $N$ 张卡常驻训练引擎分片（$2\Psi/(T_t P_t)$）与推理引擎权重（$2\Psi/T_g$）两套独立内存，单卡永久浪费冗余权重显存：

$$\Delta M_{\text{dup/GPU}} = \frac{2\Psi}{T_g}$$

- **3D-HybridEngine（零冗余原位重切分）**：仅常驻一份训练分片 $M_{w,\text{train}}$。训练态结束后先销毁梯度（$2\Psi/(T_t P_t)$）与激活、按需将 ZeRO-1 优化器分片（$12\Psi/(T_t P_t D_t)$）卸载至 Host CPU DRAM，随后原位拼装推理权重；Rollout 结束后立即释放临时拼装缓冲与 KV Cache，零通信开销瞬间切回训练态。**相比朴素双副本，每张卡净释放的峰值 HBM 冗余权重显存为**：

$$\Delta M_{\text{saved/GPU}} = \frac{2\Psi}{T_g}$$

**3. 微数据并行组（Micro-DP Group）与 Ring AllGather 通信量**

将每个训练模型副本内的 $T_t \cdot P_t$ 张 GPU 按推理张量并行度 $T_g$ 划分为 $T_g$ 个互不相交的**微数据并行组（Micro-DP Groups）**，每组包含的 GPU 数为：

$$m = \frac{T_t \cdot P_t}{T_g}$$

通过对齐训练期 TP/PP 与推理期 TP 的分片映射，同一微组内 $m$ 张卡持有的互不重叠训练分片（每卡 $\frac{2\Psi}{T_t P_t} = \frac{1}{m}\cdot\frac{2\Psi}{T_g}$），其并集**恰好构成推理态所需的 1 份完整 TP 权重分片（大小为 $\frac{2\Psi}{T_g}$）**，无跨微组通信依赖。各微组内部并行执行一次局部 **NCCL Ring AllGather**，每张 GPU 仅需接收组内其余 $m - 1$ 张卡的分片：

$$V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{2\Psi}{T_g}\left(1 - \frac{T_g}{T_t P_t}\right)$$

**4. 三重硬件带宽边界（NVLink vs InfiniBand vs PCIe Offload）**

设微组局部有效单向互联带宽为 $B_{\text{net}}$，权重重切分通信耗时下界为 $T_{\text{reshard}} \ge \frac{V_{\text{comm/GPU}}}{B_{\text{net}}}$。以 70B 模型（$2\Psi = 140\text{ GB}$）在 64×H100 上配置 $(T_t=8, P_t=4, D_t=2) \leftrightarrow (T_g=4, P_g=1, D_g=16)$ 为例，得 $m = 8$、$V_{\text{comm/GPU}} = \frac{7}{8} \times 35\text{ GB} = 30.625\text{ GB}$：
- **机内 NVLink 域对齐（$m \le 8$，$B_{\text{NVLink}} \approx 450\text{ GB/s}$）**：$T_{\text{NVLink}} \approx \frac{30.625}{450} \approx \mathbf{0.068\text{ s}}$（68 毫秒）；
- **跨机未对齐（受限于 InfiniBand $B_{\text{IB}} \approx 50\text{ GB/s}$）**：$T_{\text{IB}} \approx \frac{30.625}{50} \approx \mathbf{0.613\text{ s}}$（慢 $9\times$）；
- **隐藏瓶颈——PCIe Gen5 优化器卸载**：单卡 ZeRO-1 优化器分片为 $\frac{12 \times 70\text{ GB}}{64} = 13.125\text{ GB}$；在 PCIe Gen5 $\times 16$（峰值 $64\text{ GB/s}$，实测有效约 $50\text{ GB/s}$）上卸载/回载单程耗时约 $\mathbf{0.263\text{ s}}$，反而比机内 NVLink 权重重切分慢近 $4\times$，必须与通信流水重叠或在显存允许时减少卸载。

</div>

### 2.4 交互实验：RL Rollout 并发波动下的最优推理并行拓扑相变

3D-HybridEngine 将训练切分 $(T_t, P_t, D_t)$ 与推理切分 $(T_g, D_g)$ 彻底解耦，使推理侧可以独立选取最优并行度。但 RL Rollout 具备独特的**动态并发坍缩特征**：批次刚开始时并发请求数高达 $B_p \cdot G$（如 $64\text{–}128$），系统处于高吞吐区间；而进入长 CoT 拖尾后半程，大部分短序列结束，活跃并发骤降至个位数而单序列上下文拉长至 $32\text{K–}64\text{K}$，系统瞬间转为低并发延迟敏感区间（衔接 [Lecture 02](../lec02-parallelism/)）。

<div class="intuition-box">

<div class="box-label">交互实验 · 观察单节点 8×H100 在 Rollout 初期（高并发）与拖尾期（低并发长 CoT）的并行相变</div>

拖动下方两个滑块模拟同一 RL Rollout 批次内的两个典型时刻：
1. **Rollout 初期满批态**：将**并发请求数**调至 `64–128`、**上下文长度**设为 `4 K–16 K`，观察系统为何推荐 `DP=4 × TP=2`（缩小 $T_g$ 以减少层间 AllReduce 并放大 $D_g$ 吞吐）；
2. **长 CoT 拖尾末期**：将**并发请求数**拉低至 `2–6`、同时将**上下文长度**推高至 `32 K–64 K`，观察最优策略如何骤变至 `TP=8` 或 `Ulysses SP + TP=8`——这也从侧面揭示了固定静态 $T_g$ 在重尾 Rollout 后半程必然遭受的算力效率折损。

</div>

<div class="interactive-widget" data-widget="cs349d-parallel-tradeoff"></div>

### 2.5 实证表现与 3D-HybridEngine 生产级三大隐蔽陷阱

在 7B、13B、34B、70B 模型规模以及 PPO、ReMax、Safe-RLHF 等算法评测中，HybridFlow 相对 DeepSpeed-Chat、Megatron-LM / NeMo-Aligner 与 OpenRLHF 取得 **1.53× 至 20.57× 的端到端训练吞吐提升**，70B 模型单步权重重切分耗时稳定在百毫秒至亚秒级（仅占 Rollout 总时间的 $<1\%\text{–}2\%$）。其开源版本 **`veRL`** 已成为复现 DeepSeek-R1 等长推理模型后训练的事实标准框架之一。

在百卡至千卡生产集群落地 3D-HybridEngine 时，必须规避以下三类隐蔽工程陷阱：

<div class="callout">

**生产避坑指南 · 3D-HybridEngine 的三大隐蔽陷阱**

1. **拓扑亲和性失配陷阱（$m > \text{NVLink Domain}$）**：若训练态采用过高的跨节点流水线并行 $P_t$ 而推理态 $T_g$ 偏小，导致微组规模 $m = (T_t P_t)/T_g > 8$（超过单台 8 卡 H100 NVLink 域），Ring AllGather 会被迫跨越慢速 IB/RoCE 网络，切换延迟瞬间恶化 $9\times$。工程上应通过物理 Rank 重排使微组严格对齐单机 NVLink 边界，或适度提高 $T_g$ 将 $m$ 压在 8 以内。
2. **FP8 Rollout 与 BF16 Train 的精度漂移及重切分顺序**：为压榨 Rollout 吞吐，工程实践常在推理态采用 FP8 权重而训练态保留 BF16 主权重。一方面，跨上万步自回归解码时，FP8 与 BF16 在 Softmax 尾部的微小 logits 差异会逐 Token 放大，导致重要性采样比 $\rho_{i,t} = \pi_{\theta_{\text{BF16}}} / \pi_{\theta_{\text{FP8}}}$ 剧烈抖动甚至触发 PPO-Clip 大面积截断或梯度爆炸，生产系统需以训练精度重算 `old_log_prob` 并监控对数概率 KL 漂移；另一方面，在 3D-HybridEngine 切换时，“先在训练分片本地量化为 FP8 再 AllGather”可将通信量减半，但要求量化缩放因子粒度（Per-Block / Per-Channel Scale）不跨越训练 TP 切分维度，否则必须先 BF16 AllGather 再本地量化。
3. **显存分配器碎片踩踏（PyTorch CachingAllocator vs PagedAttention KV Pool）**：vLLM / SGLang 启动时会按剩余可用 HBM 预锁静态 PagedAttention KV Pool（见 [Lecture 03](../lec03-serving-engines/)）。若训练态与推理态交替期间仅调用常规 `torch.cuda.empty_cache()` 而未借助底层虚拟内存管理（如 CUDA VMM / `CuMemAllocator` 与推理引擎 Sleep Mode），碎裂的显存块会导致 AllGather 临时缓冲与 KV Pool 相互踩踏触发 OOM。

</div>

---

## 三、必读论文二：RLHFuse——顺序统计量拖尾模型与两级阶段融合

**文献出处**：Yinmin Zhong, Zili Zhang, Bingyang Wu, Shengyu Liu, Yukun Chen, Xin Jin 等（Peking University & ByteDance），*Optimizing RLHF Training for Large Language Models with Stage Fusion*，2024 年 9 月，[`arXiv:2409.13221`](https://arxiv.org/abs/2409.13221)。

### 3.1 问题诊断：块同步串行执行下的两大结构性气泡

即便通过 HybridFlow 消除了双引擎显存冗余并换上高速推理后端，传统 RLHF 框架依然采用粗粒度的**块同步串行阶段模型（Bulk-Synchronous Stage-by-Stage Execution）**：

$$\text{Generation (Rollout)} \;\longrightarrow\; \text{Inference (Ref / RM / Actor-init)} \;\longrightarrow\; \text{Actor Training} \;\longrightarrow\; \text{Critic Training}$$

RLHFuse 对大规模 RLHF 集群的细粒度画像揭示了两大导致 GPU 利用率长期低迷的结构性气泡：
1. **跨阶段长尾拖尾气泡（Inter-Stage Rollout Straggler Bubble）**：Rollout 批次内序列生成长度呈强烈重尾偏斜。绝大多数样本在短长度输出 `<EOS>` 结束，而极少数复杂样本解码至数倍乃至十几倍于均值。在全局同步屏障下，**高达 90% 的批槽位与 DP 实例被迫空等最后几条拖尾序列**，无法提前启动后续 Reference / Reward 推理。
2. **阶段内双倍流水线气泡（Intra-Stage Pipeline Bubbles）**：在经典 PPO 中，Actor 与 Critic 两个庞大模型各自以流水线并行（PP，如 1F1B 调度）串行训练，每步必须先后完整支付两轮流水线预热（Warm-up）与排空（Cool-down）气泡。

### 3.2 数学推导：Rollout 长尾拖尾气泡的顺序统计量模型

设一个同步 Rollout 批次包含 $B = B_p \cdot G$ 条独立同分布的生成序列，长度分别为 $L_1, L_2, \dots, L_B \stackrel{\text{i.i.d.}}{\sim} F$，截断上限为 $L_{\text{cap}}$。下面从顺序统计量第一性原理推导三种分布族下的拖尾放大因子与气泡率：

<div class="formula-card">

<div class="box-label">公式推导 · 均匀、指数与截断帕累托分布下的 $\mathcal{S}(B)$ 与气泡率 $\beta_{\text{bubble}}$</div>

记批内平均长度为 $\bar{L} = \frac{1}{B}\sum_{i=1}^B L_i$，最长序列为 $L_{\max} = \max_{1 \le i \le B} L_i$。在同步屏障下，全批槽位-步总容量为 $B \cdot L_{\max}$，有效生成总 Token 数为 $B \cdot \bar{L}$（忽略尾部批变小带来的单步时延变化，给出气泡率乐观下界）。定义**拖尾放大因子 $\mathcal{S}(B)$** 与**期望拖尾气泡率 $\beta_{\text{bubble}}(B)$**：

$$\mathcal{S}(B) = \frac{\mathbb{E}[L_{\max}]}{\mathbb{E}[L]}, \qquad \beta_{\text{bubble}}(B) = 1 - \frac{\mathbb{E}[L]}{\mathbb{E}[L_{\max}]} = 1 - \frac{1}{\mathcal{S}(B)}$$

**1. 均匀分布 $L_i \sim \text{Uniform}(0, L_{\text{cap}})$（薄尾有界基准）**

最大值累积分布函数为 $F_{\max}(x) = \mathbb{P}(\max_i L_i \le x) = \left(\frac{x}{L_{\text{cap}}}\right)^B$，密度函数为 $f_{\max}(x) = \frac{B \, x^{B-1}}{L_{\text{cap}}^B}$。直接积分求期望：

$$\mathbb{E}[L_{\max}] = \int_0^{L_{\text{cap}}} x \cdot \frac{B \, x^{B-1}}{L_{\text{cap}}^B} \, dx = \frac{B}{L_{\text{cap}}^B} \left[\frac{x^{B+1}}{B+1}\right]_0^{L_{\text{cap}}} = \frac{B}{B + 1} L_{\text{cap}}$$

结合 $\mathbb{E}[L] = \frac{1}{2} L_{\text{cap}}$：

$$\mathcal{S}_{\text{Unif}}(B) = \frac{2B}{B + 1} \xrightarrow{B \to \infty} 2, \qquad \beta_{\text{bubble}}^{\text{Unif}}(B) = 1 - \frac{B + 1}{2B} < 50\%$$

**2. 指数分布 $L_i \sim \text{Exp}(\lambda)$（传统短对话 RLHF）**

将样本从小到大排序为顺序统计量 $0 = L_{(0)} \le L_{(1)} \le \dots \le L_{(B)}$，定义相邻间距 $D_k = L_{(k)} - L_{(k-1)}$。当第 $k-1$ 条序列结束后，剩余 $B - k + 1$ 条活跃序列由指数分布无记忆性，各自剩余长度仍独立服从 $\text{Exp}(\lambda)$；它们中最早结束者的等待时间 $D_k$ 为 $B - k + 1$ 个独立 $\text{Exp}(\lambda)$ 之最小值，故 $D_k \sim \text{Exp}\big((B - k + 1)\lambda\big)$，期望 $\mathbb{E}[D_k] = \frac{1}{(B - k + 1)\lambda}$。逐项求和即得调和级数 $H_B$：

$$\mathbb{E}[L_{\max}] = \sum_{k=1}^{B} \mathbb{E}[D_k] = \frac{1}{\lambda} \sum_{k=1}^{B} \frac{1}{B - k + 1} = \frac{H_B}{\lambda} \approx \frac{\ln B + \gamma}{\lambda} \quad (\gamma \approx 0.5772)$$

由于 $\mathbb{E}[L] = 1/\lambda$，立即得到对数增长规律：

$$\mathcal{S}_{\text{Exp}}(B) = H_B \approx \ln B + 0.5772, \qquad \beta_{\text{bubble}}^{\text{Exp}}(B) = 1 - \frac{1}{H_B}$$

**3. 截断帕累托重尾分布 $P(L > x) = (x_{\min}/x)^\alpha$（$\alpha \in (1, 2)$，截断于 $L_{\text{cap}}$；刻画长 CoT 反思）**

未截断均值有限：$\mathbb{E}[L] = x_{\min} + \int_{x_{\min}}^\infty (x_{\min}/x)^\alpha dx = \frac{\alpha}{\alpha - 1} x_{\min}$。对于最大值期望，利用非负随机变量尾积分公式 $\mathbb{E}[L_{\max}] = \int_0^\infty \big(1 - F(x)^B\big)\,dx$：大 $B$ 时主贡献位于 $x \gg x_{\min}$，代入 $F(x)^B = \big(1 - (x_{\min}/x)^\alpha\big)^B \approx \exp\!\big(-B (x_{\min}/x)^\alpha\big)$，作变量替换 $t = B (x_{\min}/x)^\alpha$（即 $x = x_{\min} B^{1/\alpha} t^{-1/\alpha}$，$|dx| = \frac{1}{\alpha} x_{\min} B^{1/\alpha} t^{-1/\alpha - 1} dt$），再分部积分：

$$\mathbb{E}[L_{\max}] \approx x_{\min} B^{1/\alpha} \int_0^\infty \big(1 - e^{-t}\big) \frac{1}{\alpha} t^{-1/\alpha - 1}\,dt = x_{\min} B^{1/\alpha} \int_0^\infty t^{-1/\alpha} e^{-t}\,dt = \Gamma\!\left(1 - \frac{1}{\alpha}\right) x_{\min} B^{1/\alpha}$$

可见最大值按幂律 $B^{1/\alpha}$ 急剧膨胀直至撞击截断上限 $L_{\text{cap}}$：

$$\mathcal{S}_{\text{Pareto}}(B) \approx \min\!\left(\frac{L_{\text{cap}}}{\mathbb{E}[L]},\;\; \frac{\alpha - 1}{\alpha}\,\Gamma\!\left(1 - \frac{1}{\alpha}\right) B^{1/\alpha}\right), \qquad \beta_{\text{bubble}}^{\text{Pareto}}(B) = 1 - \frac{1}{\mathcal{S}_{\text{Pareto}}(B)}$$

</div>

下表定量对比三种分布在批大小 $B = 16, 64, 256$ 下的拖尾放大倍数与气泡率（取 $\alpha = 1.5$，$\Gamma(1/3) \approx 2.679$，截断比 $L_{\text{cap}}/\mathbb{E}[L] = 16$）：

| 输出长度分布族 | $B = 16$ ($\mathcal{S}$ / 气泡率) | $B = 64$ ($\mathcal{S}$ / 气泡率) | $B = 256$ ($\mathcal{S}$ / 气泡率) | 系统瓶颈诊断 |
| :--- | :--- | :--- | :--- | :--- |
| **Uniform（均匀薄尾）** | $1.88\times$ / **46.9%** | $1.97\times$ / **49.2%** | $1.99\times$ / **49.8%** | 有界薄尾，气泡率收敛不超过 50% |
| **Exponential（指数中尾）** | $3.38\times$ / **70.4%** | $4.74\times$ / **78.9%** | $6.12\times$ / **83.7%** | 对数增长，百级并发即浪费约 80% 算力 |
| **Truncated Pareto（重尾 CoT，$\alpha = 1.5$）** | $5.67\times$ / **82.4%** | $14.3\times$ / **93.0%** | 触顶 $16.0\times$ / **93.75%** | 幂律暴涨迅速触顶 $L_{\text{cap}}$，**超九成集群时间空等拖尾** |

### 3.3 机制一：跨阶段样本级融合（Inter-Stage Fusion）与 KV 迁移收益界

RLHFuse 打破“整阶段为调度原子”的粗粒度抽象，将 **Generation 阶段** 与 **Inference 阶段**（Reference 对数概率、Reward Model 打分、Actor 初始对数概率）拆解为**样本级子任务（Sample-Level Subtasks）**，以三步协同击穿拖尾气泡：

1. **长尾监测与动态迁移整合（Tail Consolidation & Migration）**：调度器持续监测每个 Rollout DP 实例上的活跃序列数与 KV 显存占用。当大部分短样本生成完毕、多个 DP 实例有效批大小跌破阈值时，调度器**将残余少量长尾活跃序列及其 KV Cache 动态迁移整合到少数几个保留的 DP 实例上集中继续解码**。
2. **空闲 GPU 提前接管 Reference / Reward 推理**：被腾空释放的 DP 实例无需等待长尾结束，立刻加载或切换至 Reference / Reward 权重，对**已经生成完毕的样本**提前执行前向推理，将原本纯空等的长尾窗口转化为有效计算。
3. **长度排序微批流水线（Length-Sorted Micro-Batch Pipelining）**：已完工样本进入 Inference 阶段时，若随机组批，短样本与长样本混排会造成大量零填充（Padding）浪费与 PP 阶段负载失衡；RLHFuse 按样本真实长度排序后组成等长微批，压平各微批执行耗时并大幅削减填充开销。

<div class="formula-card">

<div class="box-label">公式推导 · 跨阶段重叠收益界与长尾序列 KV 迁移 vs 重算盈亏点</div>

**1. 跨阶段融合联合耗时界**

设原 Rollout 墙钟耗时为 $T_{\text{gen}}$（其中折算全集群满载的有效生成计算时间为 $T_{\text{gen}}^{\text{eff}} = (1 - \beta_{\text{bubble}}) T_{\text{gen}}$，拖尾空闲总容量为 $T_{\text{idle}} = \beta_{\text{bubble}} T_{\text{gen}}$），后续 Reference / Reward 前向推理满载总耗时为 $T_{\text{inf}}$。
- **传统块同步总耗时**：$T_{\text{sync}} = T_{\text{gen}} + T_{\text{inf}}$；
- **RLHFuse 跨阶段融合总耗时**：空闲窗口最多可吸收 $\min(T_{\text{inf}},\, T_{\text{idle}})$ 的推理工作量（外加最后一批拖尾样本自身完工后的微小收尾推理 $\delta_{\text{tail}}$）：

$$T_{\text{fused}} \approx \max\!\big(T_{\text{gen}},\;\; T_{\text{gen}}^{\text{eff}} + T_{\text{inf}}\big) + \delta_{\text{tail}}$$

当 $T_{\text{inf}} \le T_{\text{idle}}$ 时，绝大多数 Reference / Reward 推理被完全藏进长尾空窗，联合阶段耗时逼近 $T_{\text{gen}}$ 本身。

**2. 迁移 KV Cache vs 丢弃重算的决策阈值**

将一条当前已生成 $L_{\text{cur}}$ Token 的长尾序列从源 DP 实例迁移至目标 DP 实例（单 Token 全模型 KV 字节数为 $c_{\text{kv}}$，源/目标副本跨卡聚合有效带宽为 $B_{\text{net}}$，网络协议启动延迟为 $\alpha_{\text{net}}$）：
- **迁移 KV Cache 耗时**：$t_{\text{migrate}}(L_{\text{cur}}) = \alpha_{\text{net}} + \frac{c_{\text{kv}} \, L_{\text{cur}}}{B_{\text{net}}}$；
- **仅传 Token ID 并在目标节点重算 Prefill 耗时**：$t_{\text{recomp}}(L_{\text{cur}}) \approx \frac{2\Psi L_{\text{cur}} + 4 n_L d \, L_{\text{cur}}^2}{F_{\text{eff}}}$。

比较两者随 $L_{\text{cur}}$ 增长的斜率（以 70B GQA 模型、$T_g = 4$ 跨 4×H100 为例：$c_{\text{kv}} = 320\text{ KiB/tok}$，$B_{\text{net}} = 4 \times 50 = 200\text{ GB/s}$ 聚合 IB 带宽，$F_{\text{eff}} = 4 \times 500 = 2{,}000\text{ TFLOPS}$）：
- 迁移斜率：$\frac{320\text{ KiB}}{200\text{ GB/s}} \approx \mathbf{1.64\ \mu\text{s/token}}$（$L_{\text{cur}} = 8{,}192$ 时仅耗时 **13.4 ms**）；
- 重算斜率：$\frac{140\text{ GFLOP}}{2{,}000\text{ TFLOPS}} = \mathbf{70\ \mu\text{s/token}}$（叠加二次注意力项，$L_{\text{cur}} = 8{,}192$ 时耗时约 **660 ms**，慢约 **$50\times$**）。

**决策双准则**：（1）只要序列长度超过百级 Token（摊薄 $\alpha_{\text{net}}$），**点对点迁移 KV 绝对优于重算**；（2）只要预期剩余解码耗时 $t_{\text{rem}} \gg t_{\text{migrate}}$（几十毫秒以上），将长尾迁移集中并提前释放整组 DP 卡就稳赚不赔。

</div>

### 3.4 交互实验：70B 长尾序列 KV 迁移延迟与互联带宽边界测算

无论是 RLHFuse 跨阶段融合中**迁移长尾活跃序列的 KV Cache**，还是后 DeepSeek-R1 时代在 Rollout 引擎内部引入 PD 分离（见 [Lecture 06](../lec06-disaggregation/)），核心传输代价均由 **70B GQA KV 体积（$320\text{ KiB/token}$）** 与 **集群互联带宽（跨机 IB $50\text{ GB/s}$ vs 机内 NVLink $450\text{ GB/s}$）** 决定。

<div class="intuition-box">

<div class="box-label">交互实验 · 测算 70B 长尾上下文迁移耗时与跨节点带宽敏感度</div>

将下方测算器中的**平均 Prompt 长度 $L_{\text{in}}$** 视为待迁移的长尾序列当前已生成长度 $L_{\text{cur}}$，**Output 长度 $L_{\text{out}}$** 视为剩余待生成的 CoT 长度：
1. 将 $L_{\text{in}}$ 从 `4096` 拉至 `16384`（70B GQA 对应 $1.25\text{ GiB} \to 5\text{ GiB}$ KV），并将**互联带宽**先设为 `50 GB/s`（单卡 IB），观察单卡传输延迟如何从 ~25 ms 跳升至 ~100 ms 并触发“跨节点传输重，需逐层流水线掩盖”告警；
2. 将互联带宽拉升至 `200 GB/s`（$T_g = 4$ 聚合 IB）或 `450 GB/s`（机内 NVLink），观察迁移耗时瞬间压至 `11–25 ms` 区间，直观验证为何 RLHFuse 在高速互联域内可以近乎无痛地迁移 8K–16K 长尾序列。

</div>

<div class="interactive-widget" data-widget="cs349d-pd-goodput"></div>

### 3.5 机制二：阶段内微批级融合（Intra-Stage Fusion）与 1F1B 填泡数学

针对 PPO 训练阶段 Actor 与 Critic 串行隔离导致的双倍流水线气泡，RLHFuse 将两个模型的训练阶段拆解为**微批级子任务（Micro-Batch Subtasks）**，构建**融合流水线调度（Fused Pipeline Schedule）**：当 Actor 流水线进入 Cool-down 排空期、前端 PP Stage 陆续空闲时，立即将 Critic 的 Warm-up 微批交错注入这些空闲 Stage。

```text
[传统分离 1F1B（双倍流水线气泡，假设 p=4 级流水）]
Stage 0: [A-F0][A-F1][A-F2][A-F3][A-B0][A-B1][A-B2][A-B3] | [C-F0][C-F1][C-F2][C-F3][C-B0][C-B1][C-B2][C-B3]
Stage 3: ────(Actor Warmup 3F)────[A-F0][A-B0]...[A-B3]   | ────(Critic Warmup 3F)────[C-F0][C-B0]...[C-B3]
         ▲ 气泡 1: (p-1)(t_F+t_B)                         | ▲ 气泡 2: 再支付一次 (p-1)(t_F+t_B)!

[RLHFuse 阶段内融合 1F1B（Critic Warm-up 精准填入 Actor Cool-down 空槽）]
Stage 0: [A-F0][A-F1][A-F2][A-F3][A-B0][A-B1][A-B2][A-B3][C-F0][C-F1][C-F2][C-F3][C-B0][C-B1][C-B2][C-B3]
Stage 3: ────(仅一次 Warmup)────[A-F0][A-B0]...[A-B3][C-F0][C-B0]...[C-B3]
         ▲ Actor 排空与 Critic 预热无缝咬合，两份流水线气泡压缩为一份!
```

<div class="formula-card">

<div class="box-label">公式推导 · 阶段内融合对 1F1B 流水线气泡的定量压缩</div>

设流水线并行度为 $p$，Actor 与 Critic 规模对称（单微批前向耗时 $t_F$、反向耗时 $t_B$，令 $t_{\text{mb}} = t_F + t_B$），两者分别划分为 $M_A$ 与 $M_C$ 个微批。

1. **传统分离串行 1F1B**：
   单模型稳态 1F1B 的有效计算时间为 $M t_{\text{mb}}$，首尾 Warm-up/Cool-down 暴露的总气泡时间为 $(p - 1) t_{\text{mb}}$。两模型串行执行时：

$$T_{\text{sep}} = \big(M_A + M_C + 2(p - 1)\big) t_{\text{mb}}, \qquad f_{\text{bubble}}^{\text{sep}} = \frac{2(p - 1)}{M_A + M_C + 2(p - 1)}$$

2. **RLHFuse 阶段内融合 1F1B**：
   将 Critic 的 $p - 1$ 步 Warm-up 直接注入 Actor 的 $p - 1$ 步 Cool-down 空槽，两份气泡合并为单份 $(p - 1) t_{\text{mb}}$：

$$T_{\text{fused-pp}} = \big(M_A + M_C + (p - 1)\big) t_{\text{mb}}, \qquad f_{\text{bubble}}^{\text{fused}} = \frac{p - 1}{M_A + M_C + (p - 1)}$$

气泡绝对时间直接**削减 $50\%$**。例如 $p = 8,\; M_A = M_C = 8$ 时，气泡占比从 $\frac{14}{30} = 46.7\%$ 降至 $\frac{7}{23} = 30.4\%$，纯训练阶段提速 $1.30\times$。

3. **联合显存与计算均衡约束**：交错执行会在过渡窗口短暂叠加 Actor 尚未释放的反向激活与 Critic 新注入的前向激活。RLHFuse 通过整数/启发式联合调度器协调微批注入节奏与选择性激活重计算（Activation Checkpointing），严格满足每张 GPU 的峰值 HBM 约束 $M_{\text{act}}^{\text{Actor}}(t) + M_{\text{act}}^{\text{Critic}}(t) \le M_{\text{HBM,avail}}$。

</div>

### 3.6 实证收益与后 DeepSeek-R1 时代的架构分化

- **实证表现**：在多规模模型与真实长尾长度分布的 RLHF 基准测试中，RLHFuse 叠加“跨阶段样本迁移融合 + 长度排序微批 + 阶段内双模型 1F1B 融合”后，相比当时 SOTA RLHF 训练框架实现**最高 3.7× 的端到端吞吐提升**。
- **向 Critic-Free GRPO 演进时的分化效应**：
  1. **阶段内 Actor + Critic 融合适用面收窄**：GRPO 移除 Critic 后，若无额外神经奖励模型训练，双模型 PP 交错不再直接触发（但在多模型联合蒸馏或带辅助价值头训练中仍有价值）；
  2. **跨阶段融合价值成倍放大，但暴露同步天花板**：在 $L_{\text{cap}} = 16\text{K–}32\text{K}$ 的长 CoT GRPO 中，空闲 DP 卡提前消化已完成样本的 `ref_log_prob`、`old_log_prob` 以及耗时漫长的代码沙箱单测至关重要；但当 $\beta_{\text{bubble}} > 90\%$ 且无 Critic / 无神经 RM 时，可重叠的推理任务量 $T_{\text{inf}}$ 远小于拖尾空窗 $T_{\text{idle}}$（$T_{\text{inf}} \ll T_{\text{idle}}$），这直接催生了新一代**异步分离式部分回放**（Disaggregated Async / Partial Rollout）架构。

---

## 四、架构全景对比：同置重切分 vs 阶段融合 vs 异步分离式部分回放

将 HybridFlow、RLHFuse 与后 DeepSeek-R1 超大规模集群演进的异步分离式部分回放置于同一硬件时间轴下，可以清晰看到 AI 基础设施在**显存冗余、同步气泡、通信带宽与 RL 策略一致性**四维空间中的帕累托演进：

```text
=====================================================================================
[路线 1] Colocated Single-Pool 3D-HybridEngine (veRL 同步基线)
  物理拓扑：全部 N 张 GPU 共池；零双副本权重冗余（单卡仅常驻训练分片）
  -----------------------------------------------------------------------------------
  GPU 0..k-1: [Reshard]══[Gen: 短样本完成]───────(空闲等待拖尾)───────[Ref/RM]═[Train]
  GPU k     : [Reshard]══[Gen: 极长 CoT 拖尾序列解码至 L_max ........][Ref/RM]═[Train]
              ▲ 0.07~0.6s          ▲ 同步屏障气泡: β = 1 - L_bar/L_max (可达 80%~93%)
=====================================================================================

[路线 2] RLHFuse 两级阶段融合 (在同步 On-Policy 语义下击穿拖尾与流水线气泡)
  物理拓扑：细粒度动态调度器，拆解样本级 (Inter-Stage) 与微批级 (Intra-Stage) 子任务
  -----------------------------------------------------------------------------------
  (A) 跨阶段融合 (Inter-Stage):
  GPU 0..k-1: [Gen短样完成]──▶ 迁移残余长尾至 GPU k ──▶ [提前执行已完成样本的 Ref/RM!]
  GPU k     : [Gen 长尾样本 + 迁入长尾集中解码 ......................][剩余 Ref/RM]
              └─────────────── 原拖尾空闲窗口被 Ref/RM 有效计算填满 ──────────────┘

  (B) 阶段内融合 (Intra-Stage, PPO 双模型 PP):
  传统分离 1F1B: [Actor Warmup|1F1B|Cooldown] + [Critic Warmup|1F1B|Cooldown] (双倍气泡)
  RLHFuse 融合 : [Actor Warmup|1F1B| Actor Cooldown ◄── 注入 Critic Warmup! ──|1F1B|Cool]
=====================================================================================

[路线 3] Disaggregated Async / Partial Rollout (千卡~万卡级超长 CoT RLVR 演进)
  物理拓扑：推理池 A (N_gen 卡专职 vLLM/SGLang) ──[RDMA 异步广播]── 训练池 B (N_train 卡)
  -----------------------------------------------------------------------------------
  推理池 A (连续流式): [Seq1 v_t][Seq2 v_t][未完长尾 Seq3 截断挂起前缀, 结转 v_{t+1} 续写!]
                          │ (收满目标样本数立即送入经验回放池，彻底取消同步屏障)
                          ▼
  训练池 B (持续计算): [异步消费完整样本执行 Update v_t -> v_{t+1}] ──(周期 RDMA 刷权)──▶
              ▲ 拖尾气泡压至 ≈0%，但引入有界策略滞后 (Bounded-Staleness Off-Policy)!
=====================================================================================
```

### 4.1 三大 RL 基础设施架构路线定量对照

| 架构维度 | 路线 1：Colocated 3D-HybridEngine（`veRL`） | 路线 2：RLHFuse（Stage Fusion） | 路线 3：Disaggregated Async / Partial Rollout |
| :--- | :--- | :--- | :--- |
| **物理显存冗余** | **极低**（每卡仅 1 份训练权重 + 瞬态切分缓冲） | **中低**（跨阶段重叠期需在部分卡容纳 Ref/RM 权重） | **存在冗余**（推理池与训练池各自常驻独立完整权重） |
| **权重同步机制与开销** | 微组内 NVLink / IB 原位 AllGather（0.07s–0.6s），零跨池拷贝 | 同置下复用切换；叠加轻量级样本 KV 迁移动态调度 | 跨节点 RDMA 异步广播 $2\Psi$ 参数（可与计算流水重叠） |
| **Rollout 长尾气泡** | 高（同步屏障下 $\beta = 1 - \bar{L}/L_{\max}$，重尾可达 93%） | **显著压低**（空闲卡提前消化 Ref/RM，受限于 $T_{\text{inf}}$ 上限） | **趋近于 0%**（Partial Rollout 将未完长尾结转至下代策略） |
| **RL 数学策略一致性** | **严格 On-Policy**（零策略滞后，梯度方差最小） | **严格 On-Policy**（仅重排执行时序，不改变数学等价性） | **有界 Off-Policy**（存在 $1\text{–}k$ 步策略滞后，依赖 IS / Clip） |
| **集群伸缩与配比难点** | 单池自均衡，无需静态切分 $N_{\text{gen}} : N_{\text{train}}$ | 需协同规划重叠期显存峰值与动态迁移阈值 | 推理池与训练池配比 $N_{\text{gen}} : N_{\text{train}}$ 随平均 CoT 长度漂移 |
| **最佳工程适用域** | 8–512 卡集群、HBM 紧张、对严格 On-Policy 高度敏感的研究与生产 | 含多推理/训练阶段（Ref/RM/Critic）且长尾显著的同步 RLHF | 千卡至万卡级超大集群、$L_{\text{cap}} \ge 32\text{K}$ 极重尾 RLVR 连续生产 |

### 4.2 Lecture 17 三篇核心文献系统级总览

| 对比维度 | DeepSeek-R1（`2501.12948`，选读） | HybridFlow / veRL（`2409.19256`，必读） | RLHFuse（`2409.13221`，必读） |
| :--- | :--- | :--- | :--- |
| **核心定位** | 推理模型 RL 算法范式与长 CoT 负载画像定义者 | 灵活编排、零冗余引擎切换的通用 RLHF/RL 框架 | 消除跨阶段拖尾与阶段内流水线气泡的细粒度调度器 |
| **直击的核心痛点** | Critic 显存翻倍、神经 RM 奖励黑客；激发长 CoT 推理涌现 | Single vs Multi-Controller 两难；训练/推理并行布局冲突与双副本冗余 | Bulk-Synchronous 下高达 90% 的拖尾空等与 Actor/Critic 双倍 PP 气泡 |
| **关键技术机制** | GRPO 组内相对优势（去 Critic）+ $k_3$ KL + 规则可验证奖励 RLVR | 节点间 Single + 节点内 Multi-Controller；**3D-HybridEngine** 微组 AllGather | **跨阶段融合**（样本迁移 + 提前推理 + 长度排序微批）；**阶段内融合**（1F1B 交错） |
| **与推理引擎的耦合** | Rollout 占总耗时 70%–85%+，高度依赖长上下文高吞吐推理与 Prefix Cache | `WorkerGroup` 原生封装 vLLM / SGLang，全量释放节省 HBM 给 KV Pool | 监控 DP 活跃度并动态迁移长尾序列 KV 状态，打破生成与推理同步墙 |
| **核心量化收益** | 移除 Critic 静态显存减半（$36\Psi \to 18\Psi$）；自发涌现万级 Token 反思链 | 相对基线实现 **1.53×–20.57×** 吞吐加速；70B 每卡释放 **35 GB** HBM | 相对当时 SOTA RLHF 训练系统实现**最高 3.7×** 端到端吞吐加速 |

---

## 五、与 `CS349D-MiniEngine` 的底层映射与单机复现路径

百卡级 RL 后训练集群的每一项核心瓶颈，都与课程实战项目 `CS349D-MiniEngine`（见 [Milestone 1](../milestone1-batching/) 至 [Milestone 3](../milestone3-chunked-radix/)）中的推理引擎原语一一对应：

| Lecture 17 前沿集群机制 | `CS349D-MiniEngine` 对应模块与底层机理 | 可复现单机验证实验 |
| :--- | :--- | :--- |
| **DeepSeek-R1 GRPO $G$-路共享前缀 Rollout** | **M3 `radix_cache.py`**（RadixAttention 前缀树）：同一 Prompt $q$ 的 $G$ 条轨迹在物理块表上 100% 共享前缀 KV 页，消除 $(G-1)/G$ 的 Prefill 计算与前缀 HBM 冗余 | 构造 $G = 16$ 条共享 2K Prompt 的并发请求，对比关闭与开启 RadixCache 的 TTFT 与峰值 KV 槽位占用 |
| **3D-HybridEngine 显存池与 KV 容量释放** | **M2 `kv_memory_pool.py`**（预分配静态分页 KV 池）：KV 池容量直接决定最大并发批大小 $B$；每多释放 1 GB HBM，即可线性拉高 Decode 算术强度并推迟 M3 Retraction（显存抢占） | 在 `engine.py` 中分别调低与调高 KV 池显存比例，观测长 CoT 负载下 Retraction 触发频率与吞吐断崖 |
| **RLHFuse 长尾拖尾气泡（$\beta = 1 - \bar{L}/L_{\max}$）** | **M1 `scheduler.py` 连续批处理** 与 `benchmark/bench_serving.py` 的 `--randomness` 参数：静态批处理强制全批等待最长序列，与块同步 Rollout 气泡完全同构 | 在 `bench_serving.py` 中对比 `--randomness 1.0`（等长）与 `--randomness 0.0`（宽方差长尾）在静态批与迭代级连续批下的吞吐落差 |

---

## 六、定量实战演练与研讨课深度自测

{% details 演练 1：3D-HybridEngine 64×H100 显存扩容、NVLink vs IB vs PCIe 瓶颈与 FP8 量化顺序 %}

**题目**：在 $N = 64$ 张 H100-80GB GPU（机内 8 卡 NVLink 单向有效带宽 $B_{\text{NVLink}} = 450\text{ GB/s}$，跨机 InfiniBand 单卡有效带宽 $B_{\text{IB}} = 50\text{ GB/s}$，单卡 PCIe Gen5 $\times 16$ 有效卸载带宽 $B_{\text{PCIe}} = 50\text{ GB/s}$）上运行 70B 稠密模型（BF16 权重 $2\Psi = 140\text{ GB}$，GQA 全模型 BF16 KV Cache 占 $320\text{ KiB/token}$）的同步 GRPO 训练。
Actor 训练态采用 Megatron 3D 并行 + ZeRO-1 分布式优化器 $(T_t = 8, P_t = 4, D_t = 2)$，Rollout 推理态采用 vLLM $(T_g = 4, P_g = 1, D_g = 16)$。

1. 分别计算训练态与推理态下，单张 GPU 持有的模型权重分片体积，以及训练态单卡 ZeRO-1 优化器状态体积；
2. 相比朴素同置双副本架构，3D-HybridEngine 每张卡净释放多少 HBM 显存？这部分显存可为全集群额外容纳多少个 KV Cache Tokens？
3. 计算微数据并行组大小 $m$ 与单卡 AllGather 接收字节数 $V_{\text{comm/GPU}}$。对比“微组严格落入单机 8 卡 NVLink 内”、“微组跨机走 IB”以及“单卡卸载 ZeRO-1 优化器至 Host CPU DRAM”三项耗时，指出真正的切换瓶颈；
4. 若 Rollout 推理端启用 FP8 权重量化，比较“先 BF16 AllGather 再本地量化为 FP8”与“先在训练分片本地量化为 FP8 再 AllGather”的通信量与量化缩放因子约束。

**完整解答**：

1. **权重分片与优化器状态体积**：
   - 训练态模型并行度 $T_t \cdot P_t = 8 \times 4 = 32$，单卡训练权重分片：

$$M_{w,\text{train}} = \frac{140\text{ GB}}{32} = 4.375\text{ GB}$$

   - 推理态模型并行度 $T_g \cdot P_g = 4 \times 1 = 4$，单卡推理权重分片：

$$M_{w,\text{gen}} = \frac{140\text{ GB}}{4} = 35\text{ GB}$$

   - 训练态 AdamW 混合精度优化器状态总量 $12\Psi = 840\text{ GB}$，经 ZeRO-1 沿全部 $T_t P_t D_t = 64$ 卡切分，单卡占存：

$$M_{\text{opt/GPU}} = \frac{840\text{ GB}}{64} = 13.125\text{ GB}$$

2. **显存释放与全集群 KV Cache 扩容上限**：
   - 相比朴素同置双副本永久保留推理引擎权重副本，3D-HybridEngine 在训练/推理态交替中每卡净释放权重冗余显存：

$$\Delta M_{\text{saved/GPU}} = \frac{2\Psi}{T_g} = 35\text{ GB}\;\text{（按 GiB 计约 } 35\text{ GiB）}$$

   - 在 $T_g = 4$ 切分下，单卡分摊的每 Token KV Cache 为 $320\text{ KiB} / 4 = 80\text{ KiB/token}$。单卡多出的 $35\text{ GiB}$ HBM 可额外容纳：

$$\frac{35 \times 1{,}024^2\text{ KiB}}{80\text{ KiB/token}} = 458{,}752\text{ tokens/GPU}$$

   - 全集群共 $D_g = 16$ 个 Rollout DP 副本（每副本 4 卡协同保存同组请求的 KV 分片），全集群总计额外扩容 $16 \times 458{,}752 = 7{,}340{,}032$（约 **734 万 Tokens**）并发 KV 缓冲空间。

3. **微组重切分与 PCIe 卸载三重延迟对比**：
   - 微组大小与单卡 AllGather 接收字节数：

$$m = \frac{T_t \cdot P_t}{T_g} = \frac{8 \times 4}{4} = 8, \qquad V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{7}{8} \times 35\text{ GB} = 30.625\text{ GB}$$

   - **机内 NVLink 拓扑对齐（$m = 8$ 位于同节点）**：

$$T_{\text{NVLink}} \approx \frac{30.625\text{ GB}}{450\text{ GB/s}} \approx 0.068\text{ s}\;\text{（68 毫秒）}$$

   - **未做拓扑对齐（微组跨机受限于 IB）**：

$$T_{\text{IB}} \approx \frac{30.625\text{ GB}}{50\text{ GB/s}} = 0.6125\text{ s}\;\text{（612.5 毫秒，慢 } 9\times\text{）}$$

   - **PCIe Gen5 单程卸载 ZeRO-1 优化器**：

$$T_{\text{offload}} \approx \frac{13.125\text{ GB}}{50\text{ GB/s}} = 0.2625\text{ s}\;\text{（262.5 毫秒）}$$

   - **工程结论**：一旦微组对齐单机 NVLink，权重重切分仅耗时 **68 ms**（在 60 s Rollout 循环中仅占 **0.11%**）；此时 **PCIe 优化器卸载（262.5 ms 单程，往返 525 ms）反而成为比权重重切分慢近 $4\times$ 的隐藏瓶颈**，应尽量用 CUDA 异步流与梯度清零/通信重叠，或在 HBM 充裕时保留部分优化器常驻。

4. **FP8 量化与 AllGather 顺序权衡**：
   - **先量化再 AllGather**：通信量立减 $50\%$（$30.625\text{ GB} \to 15.3125\text{ GB}$），但前提是量化缩放因子（Scaling Factor）的统计归约维度**不能被训练态 TP 切断**。对于 Per-Block（如 $128 \times 128$ 块量化，且块大小整除训练分片维度）或沿未切分轴的 Per-Channel 量化，可安全先量化再通信；若采用 Per-Tensor 或跨训练 TP 轴的 Per-Channel 量化，则需先额外同步局部最大值 `amax`（一次轻量级 AllReduce）再本地量化，或退回“先 BF16 AllGather 再量化”。

{% enddetails %}

{% details 演练 2：重尾 CoT 触顶概率、RLHFuse 跨阶段融合加速界与 KV 迁移 vs 重算盈亏点 %}

**题目**：某同步 RL 迭代的 Rollout 批次包含 $B = 128$ 条独立序列（分布在 $D_g = 16$ 个 DP 实例上，每实例 4 卡 $T_g = 4$，初始并发 8 条），最大截断长度 $L_{\text{cap}} = 16{,}384$ tokens。

1. 若序列长度服从均值 $\bar{L} = 1{,}024$ 的重尾分布，其中 95% 样本较短，而 5% 极端难题会触及上限 $L_{\text{cap}} = 16{,}384$。计算至少出现一条触顶长尾的概率 $P(L_{\max} = L_{\text{cap}})$ 及同步屏障气泡率 $\beta_{\text{bubble}}$；
2. 设整个 Rollout 墙钟耗时 $T_{\text{gen}} = 100\text{ s}$，后续 Reference + Reward 前向推理满载总耗时 $T_{\text{inf}} = 48\text{ s}$。若 RLHFuse 在长尾期将残余样本迁移集中到 2 个 DP 实例，释放其余 14 个 DP 实例提前处理已完工样本的 Ref/RM 推理，估算联合阶段的理论耗时与加速比；
3. 将 1 条已生成 $L_{\text{cur}} = 8{,}192$ tokens 的长尾序列（70B GQA，$320\text{ KiB/token}$）从空闲 DP 实例迁移至目标 DP 实例（$T_g = 4$，4 条 IB 链路各 $50\text{ GB/s}$），对比迁移 KV Cache 耗时与在目标节点重新 Prefill 计算该前缀的耗时（4×H100 有效 BF16 算力 $2{,}000\text{ TFLOPS}$）。

**完整解答**：

1. **触顶概率与拖尾气泡率**：
   - 128 条轨迹全部避开 5% 极长尾的概率为 $0.95^{128} \approx 0.00141$，故至少一条触顶的概率高达：

$$P(L_{\max} = L_{\text{cap}}) = 1 - 0.95^{128} \approx 99.86\%$$

   - 在几乎必然出现 $L_{\max} = 16{,}384$ 的同步屏障下，气泡率为：

$$\beta_{\text{bubble}} = 1 - \frac{\bar{L}}{L_{\max}} = 1 - \frac{1{,}024}{16{,}384} = 1 - \frac{1}{16} = 93.75\%$$

2. **RLHFuse 跨阶段融合收益界**：
   - 传统块同步总耗时：$T_{\text{sync}} = T_{\text{gen}} + T_{\text{inf}} = 100 + 48 = 148\text{ s}$。
   - 在 $100\text{ s}$ 生成窗口内，全集群有效满载生成工作量仅折合 $T_{\text{gen}}^{\text{eff}} = (1 - 0.9375) \times 100 = 6.25\text{ s}$，拖尾空闲窗口高达 $T_{\text{idle}} = 93.75\text{ s} > T_{\text{inf}} = 48\text{ s}$。
   - 释放出的 14 个 DP 实例足以在长尾解码结束前消化完绝大部分已完工样本的 Ref/RM 推理，仅剩最后 2 个 DP 实例上长尾样本自身的收尾推理（约占总推理量 $2/16$，折算全集群耗时约 $\delta_{\text{tail}} \approx 48 \times \frac{2}{16} \times \frac{1}{1} \approx 3\text{–}6\text{ s}$，视最后 2 个实例收尾并行度而定；按全集群 16 实例收尾长尾 6% 样本、占总 token 约 $50\%$ 计约需 $\sim 3\text{–}4\text{ s}$）。
   - 取乐观下界 $T_{\text{fused}} \approx 100 + 3 = 103\text{ s}$，仅跨阶段融合一项即可带来 $148 / 103 \approx \mathbf{1.44\times}$ 加速；若再叠加长度排序微批消除填充与阶段内 1F1B 融合，即可迈向论文报告的最高 **3.7×** 端到端加速。

3. **KV 迁移 vs 重算 Prefill 耗时对比**：
   - 已生成 $8{,}192$ tokens 的全模型 KV Cache 体积：

$$M_{\text{KV}} = 8{,}192 \times 320\text{ KiB} = 2{,}621{,}440\text{ KiB} = 2.5\text{ GiB} \approx 2.684\text{ GB}$$

   - 经 4 条并行 $50\text{ GB/s}$ IB 链路（单卡传输 $0.671\text{ GB}$，聚合带宽 $200\text{ GB/s}$）迁移纯传输耗时：

$$t_{\text{migrate}} = \frac{2.684\text{ GB}}{200\text{ GB/s}} \approx 0.0134\text{ s}\;\text{（13.4 毫秒）}$$

   - 若不传 KV 而在目标 4×H100 上重算 $8{,}192$ tokens 的 Prefill（线性层 $2\Psi L_{\text{cur}} = 1.4 \times 10^{11} \times 8{,}192 \approx 1.147 \times 10^{15}\text{ FLOPs}$，加 80 层 $d=8{,}192$ 因果注意力约 $2 n_L d L_{\text{cur}}^2 \approx 8.8 \times 10^{13}\text{ FLOPs}$，合计约 $1.235 \times 10^{15}\text{ FLOPs}$）：

$$t_{\text{recomp}} \approx \frac{1.235 \times 10^{15}\text{ FLOPs}}{2{,}000 \times 10^{12}\text{ FLOP/s}} \approx 0.618\text{ s}\;\text{（618 毫秒）}$$

   - **决策结论**：点对点迁移 KV Cache（13.4 ms）比丢弃重算（618 ms）快约 **$46\times$**；只要剩余长尾解码时间超过数十毫秒，迁移整合长尾并立刻释放 4 张 H100 去执行 Ref/RM 就具有压倒性收益。

{% enddetails %}

{% details 演练 3：RLHFuse 阶段内融合——Actor + Critic 1F1B 流水线气泡定量压缩 %}

**题目**：某 PPO 训练集群在多机上采用 $p = 8$ 级流水线并行（1F1B 调度），Actor 与 Critic 均为同规模 70B 模型（单微批前向+反向耗时均为 $t_{\text{mb}} = 120\text{ ms}$）。每步策略更新包含 $M_A = 16$ 个 Actor 微批与 $M_C = 16$ 个 Critic 微批。

1. 分别计算传统分离串行 1F1B 与 RLHFuse 阶段内融合 1F1B 的训练阶段总墙钟耗时、气泡总时间与气泡占比；
2. 若在更大规模数据并行下，单 DP 副本分得的微批数缩减至 $M_A = M_C = 8$，气泡占比的改善幅度如何变化？为什么融合调度必须引入显存感知的微批注入节流？

**完整解答**：

1. **$M_A = M_C = 16,\; p = 8$ 时的定量对比**：
   - **传统分离 1F1B**：Actor 与 Critic 各自支付 $(p - 1) = 7$ 个微批槽位的气泡：

$$T_{\text{sep}} = \big(16 + 16 + 2 \times 7\big) \times 120\text{ ms} = 46 \times 120\text{ ms} = 5{,}520\text{ ms}$$

$$\text{气泡总时间} = 14 \times 120 = 1{,}680\text{ ms}, \qquad f_{\text{bubble}}^{\text{sep}} = \frac{14}{46} \approx 30.4\%$$

   - **RLHFuse 阶段内融合 1F1B**：Critic 的 7 步 Warm-up 直接填入 Actor 的 7 步 Cool-down 空槽，仅支付一次气泡：

$$T_{\text{fused-pp}} = \big(16 + 16 + 7\big) \times 120\text{ ms} = 39 \times 120\text{ ms} = 4{,}680\text{ ms}$$

$$\text{气泡总时间} = 7 \times 120 = 840\text{ ms}\;\text{（减半）}, \qquad f_{\text{bubble}}^{\text{fused}} = \frac{7}{39} \approx 17.9\%$$

   - 纯训练阶段提速 $5{,}520 / 4{,}680 \approx \mathbf{1.18\times}$。

2. **小微批数（$M_A = M_C = 8$）下的放大效应与显存约束**：
   - 当 $M_A = M_C = 8$ 时，分离 1F1B 总耗时 $30 \, t_{\text{mb}}$（气泡占比 $14 / 30 = \mathbf{46.7\%}$），而融合 1F1B 压缩至 $23 \, t_{\text{mb}}$（气泡占比降至 $7 / 23 = \mathbf{30.4\%}$），纯训练阶段提速升至 $30 / 23 \approx \mathbf{1.30\times}$。可见在集群扩大 DP 导致每卡微批数 $M$ 变小时，阶段内融合的价值愈发关键。
   - **显存节流必要性**：标准 1F1B 的峰值在途（in-flight）激活数为 $p$ 份（对应 Stage 0）。交错注入过渡期间，Stage 0 上 Actor 末尾微批的反向释放尚未全部完成，Critic 的前向微批已开始累积激活；若不施加显存预算感知的节流与激活重计算协调，峰值激活显存可能短暂冲破单卡 HBM 上限触发 OOM。

{% enddetails %}

{% details 演练 4：同步融合的天花板 vs 异步分离式部分回放（Partial Rollout）帕累托选型 %}

**题目**：回到演练 2 的极限场景：$\beta_{\text{bubble}} = 93.75\%$，但算法已从传统 PPO 切换为 DeepSeek-R1 式 **无 Critic、无神经 RM 的纯规则验证 GRPO**，此时每步需要 GPU 执行的推理阶段仅剩 `ref_log_prob` 计算（耗时 $T_{\text{inf}} = 12\text{ s}$，而 $T_{\text{gen}} = 100\text{ s}$）。

1. 计算即使 RLHFuse 完美隐藏全部 `ref_log_prob`，集群在整个 Rollout 窗口内仍有多大比例的 GPU 算力空耗在拖尾等待中？为什么纯粹的同步跨阶段融合无法突破该天花板？
2. 阐明 **Disaggregated Async + Partial Rollout** 打破该天花板的机制，以及它引入的两项核心系统与算法代价；
3. 给出 **Colocated 3D-HybridEngine** 与 **Disaggregated Async + Partial Rollout** 的生产级架构选型准则。

**完整解答**：

1. **同步跨阶段融合的硬天花板**：
   - 在 $100\text{ s}$ 的生成窗口中，有效满载生成工作量仅 $6.25\text{ s}$，完美重叠进来的 `ref_log_prob` 工作量仅 $12\text{ s}$，两者合计有效满载算力时间仅 $18.25\text{ s}$；集群仍有高达 **$81.75\%$** 的算力空耗在等待最后几条 $16\text{K}$ 长度的极端拖尾上。
   - 根因在于：跨阶段融合的本质是**用下一阶段的 GPU 计算填补本阶段的空闲气泡**。当 GRPO 剥离 Critic 与神经 RM 后，待重叠的下一阶段计算量远小于拖尾空闲容量（$T_{\text{inf}} \ll T_{\text{idle}}$），只要坚持全局 On-Policy 同步屏障，剩余空泡在数学上不可消除。

2. **Disaggregated Async + Partial Rollout 的破局机制与双重代价**：
   - **破局机制**：物理拆分推理池（$N_{\text{gen}}$）与训练池（$N_{\text{train}}$）。推理池持续流式生成；一旦收集够目标批大小的完整轨迹（或触达步时间预算），立即将未完成的长尾序列**截断挂起并保留已生成前缀**，先送出完整样本令训练池更新至 $\pi_{\theta_{t+1}}$；随后推理池经 RDMA 异步刷新权重，直接从挂起前缀续写这些长尾序列的后半段（按版本分段计算重要性采样比率并施加 PPO/GRPO Clip 修正）。长尾序列不再阻塞当前训练步，Rollout 池有效利用率可拉升至 **95%+**。
   - **两项新代价**：
     1. **策略滞后（Policy Staleness / Off-Policy 偏差）**：单条跨步续写轨迹的前半段由 $\pi_{\theta_t}$ 采样、后半段由 $\pi_{\theta_{t+1}}$ 采样，放大重要性采样比率 $\rho_{i,t}$ 方差；若滞后步数 $k$ 过大，裁剪区 $\text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)$ 会令大量 Token 梯度归零，降低样本效率甚至诱发训练不稳定。
     2. **权重显存冗余与动态配比漂移**：两池各自常驻模型权重，放弃了 3D-HybridEngine 的零冗余共享 HBM 红利；且随着长 CoT 训练中平均输出长度 $\bar{L}$ 从 $1\text{K}$ 演化至 $16\text{K}$，静态池配比 $N_{\text{gen}} : N_{\text{train}}$ 会周期性失衡，需要弹性重分配或动态调节训练池消费速率。

3. **工程架构选型准则**：
   - **首选 Colocated 3D-HybridEngine（`veRL` 同步模式，按需叠加 RLHFuse 跨阶段重叠）**：8–512 卡中小规模集群、显存高度紧张（亟需释放 $2\Psi/T_g$ HBM 扩大并发批）、或对严格 On-Policy 收敛精度敏感的算法探索阶段；
   - **首选 Disaggregated Async + Partial Rollout**：千卡至万卡级超大集群、$L_{\text{cap}} \ge 32\text{K}$ 导致同步拖尾气泡长期突破 70%–85%、且训练配方已验证可稳定容忍 $\le 1\text{–}2$ 步有界策略滞后（Bounded Staleness）的大规模工业级 RLVR 持续后训练。

{% enddetails %}

---

<div class="takeaway">

**本讲核心工程法则（Key Takeaways）**

1. **负载反转的 Roofline 定律**：DeepSeek-R1 的 GRPO + RLVR 将静态训练显存立减 50%（$36\Psi \to 18\Psi$），但 $G$ 倍组采样与万级长 CoT 把 70%–85% 的墙钟时间推入 Memory-Bound 自回归 Rollout。推理引擎的吞吐、Prefix Cache 复用率与 KV 池容量直接决定了 RL 集群的端到端训练速度。
2. **控制平面正交解耦与零冗余重切分**：**HybridFlow（`veRL`）** 证明了“节点间 Single-Controller + 节点内 Multi-Controller”可兼得算法拓扑灵活性与 SPMD 零开销执行；**3D-HybridEngine** 通过微组 $m = (T_t P_t)/T_g$ 的机内 NVLink 局部 AllGather，同时绕开了同步分池 $\le 50\%\text{–}56\%$ 的利用率魔咒与朴素同置双副本 $2\Psi/T_g$ 的显存浪费。
3. **重尾拖尾气泡的阶梯式治理**：在重尾帕累托分布下，同步 Rollout 气泡 $\beta = 1 - \bar{L}/L_{\max}$ 极易飙升至 85%–94%。**RLHFuse** 在严格 On-Policy 语义下以样本级 KV 迁移提前执行 Ref/RM 与微批级 1F1B 融合填泡将利用率大幅拉升（最高 3.7×）；而当无 Critic GRPO 令 $T_{\text{inf}} \ll T_{\text{idle}}$ 撞上同步重叠天花板时，千卡以上集群则进一步跨越到 **Disaggregated Async + Partial Rollout**，以有界策略滞后换取近 100% 的连续硬件利用率。

</div>
