在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）课程体系中，第 17 讲（Wed May 27：**Reinforcement Learning**，位于 Week 9 阵亡将士纪念日之后，紧接 [Lecture 18：GPU 多租户与资源隔离](../lec18-multitenancy/) 与 Milestone 4 交付节点）承接 [Lecture 02：分布式推理并行](../lec02-parallelism/)、[Lecture 03：现代推理引擎](../lec03-serving-engines/)、[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/) 与 [Lecture 12：MoE 大规模推理](../lec12-moe-serving/)，聚焦大规模强化学习后训练（RLHF / RLVR）对 AI 推理基础设施造成的范式冲击。以 **DeepSeek-R1** 为代表的推理大模型（Reasoning Models）彻底反转了后训练集群的算力与时间结构：**自回归推理采样（Inference Rollout）取代梯度反向传播成为绝对性能瓶颈，稳定占据整个 RL 训练墙钟时间的 70%–85% 以上**。推理引擎不再仅仅是线上部署组件，而是直接决定万卡级后训练吞吐上限的核心子系统。

本讲围绕 `schedule.js` 指定的三篇核心文献展开完整精译、数学推导与工程综合，并最终映射到课程实战引擎 `CS349D-MiniEngine` 的源码改造路径：

| 课程属性 | 文献标题与作者 | 发表 / 链接 | 核心系统与算法贡献 |
| :--- | :--- | :--- | :--- |
| **选读基石** | *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*（DeepSeek-AI：Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song 等） | [`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948) | 纯 RLVR 激发长思维链（CoT）与顿悟时刻；**GRPO** 移除等规模 Critic 减半训练显存；四阶段冷启动流水线使 AIME 2024 达 79.8%；长 CoT 组采样引发 Rollout 主导的算力反转 |
| **必读 I** | *HybridFlow: A Flexible and Efficient RLHF Framework*（Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu；ByteDance & HKU） | EuroSys 2025，[`arXiv:2409.19256`](https://arxiv.org/abs/2409.19256) | **分层混合控制流**（节点间 Single-Controller + 节点内 Multi-Controller）解耦算法编排与 3D 并行引擎；**3D-HybridEngine** 零冗余原位微组权重重切分，吞吐加速 **1.53×–20.57×**（开源为 `veRL`） |
| **必读 II** | *Optimizing RLHF Training for Large Language Models with Stage Fusion*（Yinmin Zhong, Zili Zhang, Bingyang Wu, Shengyu Liu, Yukun Chen, Xin Jin 等；Peking University & ByteDance） | [`arXiv:2409.13221`](https://arxiv.org/abs/2409.13221) | 打破块同步阶段屏障：**数据感知跨阶段融合**（样本级长尾迁移 + 提前推理 + 长度排序微批）与**模型感知阶段内融合**（Actor/Critic 微批 1F1B 交错填泡），实现最高 **3.7×** 端到端加速 |

---

## 1. 第一性原理：RL 后训练的算力结构反转与长尾气泡数学模型

在标准预训练（Pretraining）与监督微调（SFT）中，整个输入序列已知，所有 Token 在前向与反向传播中以超大批量打包为规则稠密矩阵乘（GEMM），硬件长期稳态运行在**计算受限**（Compute-Bound）区间，优化的核心始终围绕单模型 3D 并行通信掩盖与 Tensor Core 算力利用率（MFU）。进入强化学习后训练（RLHF / RLVR）后，单次迭代蜕变为一个**由多个异构模型与截然不同算力特征串联而成的闭环数据流系统**。

### 1.1 RLHF 与 RLVR 异构计算图及静态显存账本

标准基于近端策略优化（Proximal Policy Optimization, PPO）的 RLHF 单轮迭代包含四个紧密耦合的阶段：

$$\text{Generation (Rollout)} \;\longrightarrow\; \text{Inference (Ref / RM / Actor-init)} \;\longrightarrow\; \text{Advantage (GAE)} \;\longrightarrow\; \text{Training (Actor + Critic)}$$

设基础策略模型参数量为 $\Psi$。在标准 BF16 混合精度 + AdamW 训练配置下，一个**可训练模型**需保存 BF16 参数权重（$2\Psi$ 字节）、BF16 梯度（$2\Psi$ 字节）以及 FP32 主权重与 Adam 一阶/二阶动量（$4\Psi + 4\Psi + 4\Psi = 12\Psi$ 字节），静态显存总计 **$16\Psi$ 字节**；而一个**冻结推理模型**仅需保存 BF16 权重 **$2\Psi$ 字节**。对照经典 PPO 与 DeepSeek-R1 所采用的 GRPO + RLVR 范式，全系统静态显存与采样负载账本发生剧烈重构：

| 模型组件 | 传统 PPO RLHF 静态显存（BF16 + AdamW） | DeepSeek-R1 GRPO + RLVR 静态显存 | 硬件与系统瓶颈演变 |
| :--- | :--- | :--- | :--- |
| **Actor（可训练策略 $\pi_\theta$）** | $16\Psi$ | $16\Psi$ | 既要以高吞吐执行自回归 Rollout，又要以高 MFU 执行前向/反向策略更新 |
| **Critic（可训练价值 $V_\psi$）** | $16\Psi$（常与 Actor 同规模） | **$0$（彻底移除）** | **可训练静态显存立减 50%**，并完全消除 Critic 前向/反向与 PP 气泡 |
| **Reference（冻结参考 $\pi_{\text{ref}}$）** | $2\Psi$ | $2\Psi$ | 仅需前向计算参考对数概率 $\log \pi_{\text{ref}}$，用于 KL 散度约束 |
| **Reward（奖励打分器）** | $2\Psi$（神经奖励模型） | **$\approx 0$（CPU 规则验证沙箱）** | 数学正则/符号验证与代码编译单测转至 CPU 集群，释放 GPU HBM 并消除 Reward Hacking |
| **总静态参数/优化器显存** | **$36\Psi$** | **$18\Psi$** | 静态模型显存减半，但海量动态 HBM 需求转嫁至长上下文 KV Cache |
| **单 Prompt 采样规模** | 通常 $1$ 条短回复（$200\text{–}512$ tokens） | **$G$ 条长思维链**（$G = 8\text{–}64$，$4\text{K–}32\text{K}$ tokens） | **KV Cache 容量与 Decode 显存带宽墙成为集群绝对瓶颈** |

以 $\Psi = 70\text{B}$ 稠密模型为例，传统 PPO 仅静态权重、梯度与优化器状态即高达 $36 \times 70\text{ GB} = 2{,}520\text{ GB}$；GRPO 将其腰斩至 $1{,}260\text{ GB}$，但同时引入了 $G$ 倍组采样与长达上万 Token 的自回归推理轨迹。

### 1.2 屋顶线剖析：为何 Rollout 吞噬 70%–85% 墙钟时间

设每轮 GRPO 迭代采样 $B_p$ 个输入提示词（Prompt），每个 Prompt 生成 $G$ 条轨迹，平均输出长度为 $\bar{L}$，则单轮总生成 Token 数为：

$$N_{\text{tok}} = B_p \cdot G \cdot \bar{L}$$

在单卡峰值 BF16 算力 $F_{\text{peak}}$ 与显存带宽 $M_{\text{bw}}$ 构成的 GPU 屋顶线（Roofline）模型下（NVIDIA H100 SXM 脊点 $I^*_{\text{hw}} = F_{\text{peak}} / M_{\text{bw}} = 989 / 3.35 \approx 295\text{ FLOPs/Byte}$），比较单轮迭代中**自回归 Rollout** 与**策略训练更新**的硬件算术强度（Arithmetic Intensity, AI）：

1. **Rollout 自回归解码阶段（严重 Memory-Bound）**：
   设单张 GPU 在某解码步上的有效并发请求批大小为 $b_{\text{eff}}$，每条请求当前已累积的每卡 KV Cache 体积为 $M_{\text{KV}}(S)$ 字节，每卡持有的推理权重分片为 $M_{w,\text{gen}} = 2\Psi / T_g$ 字节。单步 Decode 每条请求仅推进 1 个 Token，每卡浮点计算量约为 $\frac{2\Psi}{T_g} b_{\text{eff}}$ FLOPs（不含注意力内积），但每步必须从 HBM 完整流式读取权重与所有活跃请求的全部历史 KV Cache，其算术强度为：

$$\text{AI}_{\text{decode}}(b_{\text{eff}}, S) \approx \frac{\frac{2\Psi}{T_g} \cdot b_{\text{eff}}}{\frac{2\Psi}{T_g} + b_{\text{eff}} \cdot M_{\text{KV}}(S)} = \frac{b_{\text{eff}}}{1 + b_{\text{eff}} \cdot \frac{M_{\text{KV}}(S)}{2\Psi / T_g}}$$

   当推理模型自发拉长思维链至 $S = 8\text{K–}32\text{K}$ 时，两条物理效应同时绞杀 $\text{AI}_{\text{decode}}$：
   - **KV 显存容量挤压 $b_{\text{eff}}$**：以 70B GQA 模型（每 Token 全模型 BF16 KV 约 $320\text{ KB}$）为例，单条 $16\text{K}$ 长度轨迹即占据 $5.0\text{ GB}$ KV Cache，同卡无法容纳数百并发序列，$b_{\text{eff}}$ 被死死压在个位数至数十量级；
   - **KV 读取项稀释算术强度**：随着 $S$ 增大，分母中的 $b_{\text{eff}} \cdot M_{\text{KV}}(S)$ 项迅速逼近甚至超过权重读取项 $2\Psi / T_g$，使得 $\text{AI}_{\text{decode}}$ 远低于脊点 $295\text{ FLOPs/Byte}$，Tensor Core 实际有效算力利用率（MFU）常跌至 **$3\%\text{–}8\%$**。

2. **Reference 前向与 Policy Update 训练阶段（高效率 Compute-Bound）**：
   一旦 $N_{\text{tok}}$ 个 Token 全部生成完毕，整个序列已静态确定。计算 `old_log_prob`、`ref_log_prob` 以及 Actor 前向/反向传播时，引擎可将变长轨迹以无填充打包序列（Packed Varlen Sequence，结合 FlashAttention）一次性送入 GPU。单次前向+反向对每个 Token 执行约 $6\Psi$ FLOPs（考虑激活重计算时约 $8\Psi$ FLOPs），由于每读取一份权重即可同时处理数千乃至数万 Token，$\text{AI}_{\text{train}} \gg I^*_{\text{hw}}$，训练 MFU 稳定在 **$45\%\text{–}55\%$**。

3. **时间剪刀差核算**：
   尽管单轮策略训练（含 Reference 前向、Actor 前向与反向传播）的总浮点计算量约为 Rollout 解码总浮点计算量的 $4\times\text{–}5\times$（$8\Psi N_{\text{tok}} + 2\Psi N_{\text{tok}}$ 对比 $2\Psi N_{\text{tok}}$），但两者的硬件有效执行效率相差 **$10\times\text{–}15\times$**，再叠加下文推导的长尾拖尾气泡放大效应，最终造成：

$$\frac{T_{\text{rollout}}}{T_{\text{rollout}} + T_{\text{ref}} + T_{\text{train}}} \approx 70\%\text{–}85\%+$$

### 1.3 同步屏障下的 Rollout 长尾拖尾气泡：顺序统计量推导

除了单步 Decode 陷入显存带宽墙之外，同步 On-Policy 迭代还遭受致命的**块同步长尾拖尾气泡**（Straggler Bubble）。设一个全局同步 Rollout 批次包含 $B = B_p \cdot G$ 条独立生成轨迹，实际生成长度分别为独立同分布随机变量 $L_1, L_2, \dots, L_B \in [1, L_{\text{cap}}]$。在传统块同步框架中，整个集群必须等到批内最慢的那条轨迹输出 `<EOS>` 或撞击截断上限 $L_{\text{cap}}$ 后，才能统一释放进入后续推理与训练阶段。

记批内样本均值为 $\bar{L} = \frac{1}{B}\sum_{i=1}^B L_i$，批内最长序列为 $L_{\max} = \max_{1 \le i \le B} L_i$。若以单步槽位推进为基准（忽略尾端批大小萎缩带来的微弱单步时延缩短，即给出乐观下界估算），全批占用的槽位-步总容量为 $B \cdot L_{\max}$，而真实有效生成槽位总数为 $\sum_{i=1}^B L_i = B \cdot \bar{L}$。由此定义**拖尾放大因子** $\mathcal{S}(B)$ 与 **Rollout 拖尾气泡率** $\beta_{\text{bubble}}$：

$$\mathcal{S}(B) = \frac{\mathbb{E}[L_{\max}]}{\mathbb{E}[L]}, \qquad \beta_{\text{bubble}} = 1 - \frac{\bar{L}}{L_{\max}} = 1 - \frac{1}{L_{\max}/\bar{L}}$$

下面针对三类代表性输出长度分布族，利用顺序统计量（Order Statistics）严格推导大批量 $B$ 下的期望气泡率：

1. **均匀分布** $L_i \sim \text{Uniform}(0, L_{\text{cap}})$（有界薄尾理想情况）：
   最大值的累积分布函数为 $F_{L_{\max}}(x) = (x / L_{\text{cap}})^B$，密度函数为 $f_{L_{\max}}(x) = \frac{B}{L_{\text{cap}}}(x / L_{\text{cap}})^{B-1}$，故期望最大值为 $\mathbb{E}[L_{\max}] = \frac{B}{B+1} L_{\text{cap}}$，与均值 $\mathbb{E}[L] = \frac{1}{2} L_{\text{cap}}$ 相除得：

$$\mathcal{S}_{\text{Unif}}(B) = \frac{2B}{B+1} \xrightarrow{B \to \infty} 2, \qquad \beta_{\text{bubble}}^{\text{Unif}}(B) = 1 - \frac{B+1}{2B} < 50\%$$

2. **指数分布** $L_i \sim \text{Exp}(\lambda)$（常见于传统短对话 RLHF）：
   将顺序统计量记为 $0 = L_{(0)} \le L_{(1)} \le \dots \le L_{(B)}$。由指数分布的无记忆性，相邻间隔 $D_k = L_{(k)} - L_{(k-1)}$ 彼此独立且服从参数为 $(B - k + 1)\lambda$ 的指数分布（$B - k + 1$ 条残存序列竞争下一个结束事件）。因此最大值期望精确等于第 $B$ 阶调和数 $H_B = \sum_{j=1}^B \frac{1}{j}$ 乘以均值 $1/\lambda$：

$$\mathbb{E}[L_{\max}] = \sum_{k=1}^{B} \mathbb{E}[D_k] = \sum_{k=1}^{B} \frac{1}{(B-k+1)\lambda} = \frac{H_B}{\lambda}$$

$$\mathcal{S}_{\text{Exp}}(B) = H_B \approx \ln B + \gamma \quad (\gamma \approx 0.5772), \qquad \beta_{\text{bubble}}^{\text{Exp}}(B) = 1 - \frac{1}{H_B}$$

3. **截断帕累托重尾分布** $P(L > x) = (x_{\min}/x)^\alpha$（$\alpha \in (1, 2)$，截断于 $L_{\text{cap}}$，精准刻画推理大模型长 CoT 反思轨迹）：
   该分布均值有界为 $\mathbb{E}[L] \approx \frac{\alpha}{\alpha - 1} x_{\min}$，但方差发散；极值理论（Fréchet 极值吸引域）表明其最大值期望随批量按幂律 $B^{1/\alpha}$ 剧烈膨胀，直至撞击长度上限 $L_{\text{cap}}$：

$$\mathcal{S}_{\text{Pareto}}(B) \approx \min\!\left(\frac{L_{\text{cap}}}{\mathbb{E}[L]},\; \frac{\alpha - 1}{\alpha}\,\Gamma\!\left(1 - \frac{1}{\alpha}\right) B^{1/\alpha}\right), \qquad \beta_{\text{bubble}}^{\text{Pareto}}(B) = 1 - \frac{1}{\mathcal{S}_{\text{Pareto}}(B)}$$

下表给出在不同并发批量 $B$ 下三类分布的拖尾放大因子与同步气泡率定量对照（取重尾指数 $\alpha = 1.5$、截断比 $L_{\text{cap}}/\mathbb{E}[L] = 16$）：

| 长度分布族 | $B = 16$（$\mathcal{S}$ / $\beta_{\text{bubble}}$） | $B = 64$（$\mathcal{S}$ / $\beta_{\text{bubble}}$） | $B = 256$（$\mathcal{S}$ / $\beta_{\text{bubble}}$） | 系统物理含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Uniform** | $1.88\times$ / **46.9%** | $1.97\times$ / **49.2%** | $1.99\times$ / **49.8%** | 有界薄尾，气泡率渐近不超过 50% |
| **Exponential** | $3.38\times$ / **70.4%** | $4.74\times$ / **78.9%** | $6.12\times$ / **83.7%** | 对数发散，百级并发即空耗约八成算力 |
| **Truncated Pareto**（$\alpha=1.5$） | $5.67\times$ / **82.4%** | $14.3\times$ / **93.0%** | 触顶 $16.0\times$ / **93.75%** | 极易触发 $L_{\text{cap}}$ 触顶，**超九成集群槽位在陪跑等待长尾** |

正是上述**显存容量冲突**、**训练/推理引擎拓扑失配**与**极端长尾同步气泡**三大第一性原理矛盾，构成了 Lecture 17 三篇核心文献的技术主线。

---

## 2. 选读基石：DeepSeek-R1 技术报告（DeepSeek-AI, 2025）

**选读文献**：DeepSeek-AI（Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song 等），*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*，2025 年 1 月，[`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948)。

在 2024 年底之前，行业普遍认为只有依靠海量人工标注的思维链监督数据或复杂的蒙特卡洛树搜索（MCTS）+ 过程奖励模型（Process Reward Model, PRM），才能激发类似 OpenAI-o1 的深度推理能力。DeepSeek-R1 通过开源基座模型上的规模化纯强化学习推翻了这一前提，并直接定义了新一代推理模型后训练的集群工作负载形态。

### 2.1 DeepSeek-R1-Zero：无 SFT 冷启动的纯 RLVR 范式

**DeepSeek-R1-Zero** 直接以 671B 参数（每 Token 激活 37B）的 MoE 基座模型 **DeepSeek-V3-Base** 为策略初始化起点，完全跳过监督微调（SFT）冷启动阶段，在**基于可验证规则奖励的强化学习**（Reinforcement Learning with Verifiable Rewards, RLVR）下直接运行数千步大规模强化学习。

为避免长周期强化学习中神经奖励模型（Outcome/Process RM）频繁暴露的**奖励黑客**（Reward Hacking）与高昂重训成本，DeepSeek-R1-Zero 设计了极简且完全确定性的两类规则化奖励体系：

1. **准确率奖励**（Accuracy Rewards）：
   - **数学推理题**：要求模型将最终结论包裹在规范格式（如 `\boxed{}`）内，由确定性符号解析器与标准答案精确比对判分；
   - **代码编程题**：针对 LeetCode / Codeforces 等算法竞赛题，从模型回复中提取可执行代码块，送入隔离编译运行沙箱，依据预置隐藏单元测试用例的通过情况返回二值或比例得分。
2. **格式奖励**（Format Rewards）：
   强制模型使用极简模板，将内部思维推演包裹在 `<think>` 与 `</think>` 标签之间，将最终面向用户的简洁解答包裹在 `<answer>` 与 `</answer>` 标签之间，从而在结构上隔离“推理草稿”与“最终结论”，且绝不对思维链内部的具体推理策略施加任何人工先验约束。

### 2.2 GRPO（Group Relative Policy Optimization）完整数学推导

传统 PPO 必须同步训练一个与 Actor 参数量同量级的价值网络（Critic $V_\psi$）来计算广义优势估计（GAE）。在 DeepSeek-V3 这种 671B MoE 规模下，维持同规模 Critic 不仅令训练显存与计算成本翻倍，而且在长达数万 Token 的推理链中，规则验证器仅在序列末尾给出稀疏标量奖励，Critic 极难准确拟合每一个中间推理 Token 的期望价值。

DeepSeek-R1 采用 **群体相对策略优化**（Group Relative Policy Optimization, GRPO），用同组采样输出的经验统计量彻底取代 Critic 网络：

1. **组采样**（Group Sampling）：对每个输入问题 $q \sim P(Q)$，调用旧策略 $\pi_{\theta_{\text{old}}}$ 独立自回归采样生成一组共 $G$ 条完整输出轨迹 $\{o_1, o_2, \dots, o_G\}$（典型组大小 $G = 8\text{–}64$）。
2. **组内相对优势标准化**（Group-Relative Advantage）：由规则验证器为组内每条轨迹给出标量奖励 $\{r_1, r_2, \dots, r_G\}$，在组内执行 Z-Score 标准化，直接将标准化得分作为该轨迹内全部 Token 共享的优势估计 $\hat{A}_{i,t}$：

$$\hat{A}_{i,t} = A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \dots, r_G\})}{\text{std}(\{r_1, r_2, \dots, r_G\})}$$

3. **GRPO 裁剪代理目标与无偏 KL 正则**：最大化如下带重要性采样比率裁剪与显式 KL 惩罚的目标函数：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\; \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\left( \rho_{i,t}(\theta)\,\hat{A}_{i,t},\; \text{clip}\!\left(\rho_{i,t}(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\right)\hat{A}_{i,t} \right) - \beta\,\mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) \right) \right]$$

   其中第 $i$ 条轨迹第 $t$ 个 Token 的重要性采样策略概率比为：

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$$

   与经典 PPO 将 $-\beta \log(\pi_\theta / \pi_{\text{ref}})$ 混入每步奖励不同，GRPO 直接在损失函数中采用 Schulman 提出的非负无偏 $k_3$ 估计器度量 KL 散度：

$$\mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1 \ge 0$$

   由不等式 $x - \ln x - 1 \ge 0$（对所有 $x > 0$ 成立且当且仅当 $x = 1$ 取等），该估计器严格保证非负性，并在期望上精确等于真实 KL 散度，方差显著低于传统蒙特卡洛对数差估计器。

对比主流 LLM 强化学习算法的系统资源轮廓：

| 算法范式 | 需维护的 GPU 模型 | 基线 / 优势估计机制 | 静态训练显存 | Rollout 放大倍数 | 核心系统特征 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PPO** | Actor + Critic + Ref + RM | 可训练 Critic $V_\psi$ + Token 级 GAE | $36\Psi$ | $1\times$ | 静态显存极重；存在 Actor/Critic 双重 PP 气泡 |
| **ReMax** | Actor + Ref + RM | 额外执行一次 Greedy Rollout 作为基线 | $20\Psi$ | $2\times$ | 移除 Critic；需要同步运行 Greedy 与 Sample 两次生成 |
| **GRPO** | Actor + Ref（+ CPU 规则验证） | 同 Prompt 采样 $G$ 条轨迹做组内 Z-Score | **$18\Psi$** | **$G\times$**（8–64） | 显存最轻，但自回归 Rollout 与 KV 显存压力放大 $G$ 倍 |

### 2.3 涌现长思维链、顿悟时刻与四阶段训练流水线

DeepSeek-R1-Zero 在纯 RLVR 驱动下展现了标志性的**测试时计算自主扩展**（Self-Evolved Test-Time Compute Scaling）：

- **思考预算的自主膨胀**：无需任何长度奖励诱导，模型在训练过程中自发将平均响应长度从初期的数百 Token 稳步拉长至数千乃至上万 Token，自发演化出**自我反思**（Self-Reflection）、**中间结论交叉验证**（Verification）与**错误推理回溯**（Backtracking）等高阶认知行为；
- **顿悟时刻**（Aha Moment）：训练中期模型在求解复杂数学题时自发输出 *"Wait, wait. Wait. That's an aha moment I can flag here..."*，主动暂停当前推导并切换解题策略；
- **基准跃升与纯 RL 缺陷**：DeepSeek-R1-Zero 在 **AIME 2024** 数学竞赛基准上的 Pass@1 准确率从初始的 **15.6%** 一路攀升至 **71.0%**（配合 64 路多数投票 `cons@64` 更高达 **86.7%**），直逼 OpenAI-o1-0912。然而纯 RL 模型暴露出两大实用短板：**推理过程可读性差**与**中英语言混杂**（Language Mixing）。

为兼顾顶尖推理能力与通用交互质量，**DeepSeek-R1** 正式版构建了严谨的四阶段后训练流水线：

1. **阶段一：冷启动 SFT**（Cold-Start Data）：收集数千条高质量、格式工整、人类可读的长思维链示范数据微调 `DeepSeek-V3-Base`，为后续 RL 奠定稳定的输出结构与可读性先验，避免纯 RL 初期的不稳定冷启动期；
2. **阶段二：面向推理的大规模 RL**（Reasoning-Oriented RL）：在冷启动检查点上运行大规模 GRPO（覆盖数学、代码、科学逻辑等可验证任务），并在准确率/格式奖励之外增设**语言一致性奖励**（Language Consistency Reward，按目标语言词元占比计分），消除中英混杂；
3. **阶段三：拒绝采样与全领域 SFT**（Rejection Sampling & SFT）：从阶段二收敛检查点执行大规模拒绝采样筛选约 **60 万条**正确且可读的推理轨迹，再混合约 **20 万条**写作、事实问答、角色扮演与自我认知等非推理通用数据，总计约 80 万条样本对基座模型执行 2 个 Epoch 的监督微调；
4. **阶段四：全场景 RL 对齐**（RL for All Scenarios）：融合可验证规则奖励（推理领域）与神经偏好奖励模型（通用领域的有用性与无害性），最终得到的 **DeepSeek-R1** 在 **AIME 2024** 上达到 **79.8%** Pass@1（与 OpenAI-o1-1217 持平甚至略胜），在 MATH-500 达 97.3%，在 Codeforces 达 2,029 Elo（96.3 百分位）。

此外，报告系统验证了**蒸馏 vs. 小模型纯 RL**的效率边界：直接将 DeepSeek-R1 生成的 80 万条长推理轨迹蒸馏给 Qwen-1.5B/7B/14B/32B 与 Llama-8B/70B 稠密模型，其推理指标大幅碾压在同尺寸小模型上直接运行纯 RL 的结果。这对基础设施的直接启示在于：**超大规模 RL 算力高度集中在少数千亿级旗舰推理教师模型上，其 Rollout 推理集群的吞吐与成本效率成为整个研发周期的命脉**。

### 2.4 GRPO 与 Prefix Caching（RadixAttention）的天然系统红利

GRPO 的组采样结构为现代推理引擎带来了极高的前缀共享红利：针对同一个 Prompt $q$（在复杂代码仓库修复、数学背景题或系统提示词场景下，Prompt 长度可达数千 Token），系统会同时并发派生 $G$ 条轨迹（$G = 16\text{–}64$）。

若 Rollout 后端搭载 [Lecture 03](../lec03-serving-engines/) 与 [Lecture 08](../lec08-sglang-guest/) 讨论的 **SGLang RadixAttention** 或 **vLLM Automatic Prefix Caching（APC）**，这 $G$ 条轨迹只需执行 **1 次 Prompt Prefill**，且整段 Prompt 对应的物理 KV Cache 页在所有 $G$ 条长 CoT 解码期间保持零拷贝共享，实现 **$G$ 倍的 Prompt 预填充算力节省与 $G$ 倍的 Prompt KV 显存复用**。进一步地，当训练端支持树状注意力掩码（Tree Attention）时，计算 `ref_log_prob` 与 Actor 前向/反向传播亦可共享同一 Prompt 前缀的中间激活，消除 $G-1$ 份冗余前缀计算。

---

## 3. 必读论文 I：HybridFlow（veRL）—— 混合控制流与 3D-HybridEngine

**必读文献 I**：Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu（ByteDance & The University of Hong Kong），*HybridFlow: A Flexible and Efficient RLHF Framework*，EuroSys 2025，[`arXiv:2409.19256`](https://arxiv.org/abs/2409.19256)（开源实现 [`volcengine/verl`](https://github.com/volcengine/verl)）。

### 3.1 问题诊断：多模型数据流图的控制流两难与放置失配

从分布式系统视角看，传统单模型强化学习（如 Atari / MuJoCo 中的小型 MLP）可自然建模为简单有向无环图（DAG）：每个节点是一次单机前向/反向调用，每条边是轻量级张量传递。然而在大语言模型 RLHF / GRPO 中，该数据流图的复杂度呈指数级膨胀：

- **节点内部**（Intra-Node）：图中的每一个逻辑节点（Actor Rollout、Actor Train、Critic、Reference、Reward）本身都是一个跨越数十至数千张 GPU、采用复杂 3D 并行（张量并行 TP、流水线并行 PP、数据并行 DP 或 FSDP）的分布式程序；
- **节点之间**（Inter-Node）：连接不同模型节点的有向边不再是简单点对点传参，而是涉及不同并行切分策略之间的**多对多分布式张量重分布与广播**（Many-to-Many Multicast）；与此同时，RL 算法拓扑迭代极快（从 PPO 到 ReMax、Safe-RLHF、RLOO 再到 GRPO），不同算法的节点集合、依赖边与设备放置策略（同置、部分同置、全分池）各不相同。

既有开源 RLHF 框架在控制流范式上陷入了非此即彼的两难境地：

| 控制流范式 | 代表系统 | 架构执行机制 | 核心优势 | 致命缺陷 |
| :--- | :--- | :--- | :--- | :--- |
| **纯单控制器**（Single-Controller） | 早期 Ray RL 框架、ColossalChat（部分） | 单一中心 Driver 显式调度每个 GPU Worker，统一下发节点内算子指令与节点间数据传输 | 集中式单一程序视图，算法数据流表达极其灵活，极易切换 PPO/ReMax/GRPO | 中心节点必须感知底层张量切分，产生海量跨进程 RPC 派发延迟与序列化瓶颈，难以扩展至大规模 3D 并行 |
| **纯多控制器**（Multi-Controller） | DeepSpeed-Chat、Megatron-LM / NeMo-Aligner、早期 OpenRLHF | 所有 GPU 进程以 SPMD 模式运行同一份代码，各自并发执行模型计算与点对点跨角色通信 | 无中心派发税，节点内 3D 并行计算与 NCCL 集合通信效率极高 | 算法逻辑、模型实现与物理设备放置硬编码深度耦合；更换算法或调整模型共卡/分池策略需大改分布式通信代码 |
| **混合控制流**（HybridFlow） | **HybridFlow / veRL** | **节点间 Single-Controller + 节点内 Multi-Controller** | **兼得集中式算法编排的极高灵活性与底层 3D 并行引擎的零开销 SPMD 执行效率** | 需严格定义跨层级数据协议（`DataProto`）并控制万卡规模下 Driver 端元数据体积 |

除控制流困境外，既有系统在**训练引擎与推理引擎协同**上同样陷入进退维谷的**显存与并行拓扑失配**：
- **训练态**（Actor Train）必须容纳参数、梯度、激活与 Adam 优化器状态，往往需要较高的模型并行度（如 $T_t = 8, P_t = 4$）；
- **推理态**（Actor Rollout）追求极低每 Token 延迟与高并发吞吐，必须避免流水线气泡（偏好 $P_g = 1$）并采用较窄张量并行配合高数据并行（如 $T_g = 4, P_g = 1, D_g = 16$）。

若将训练与推理部署在**物理分离的独立 GPU 池**（Disaggregated Separate Pools），在同步 On-Policy 模式下两池必然互斥空等，集群平均算力利用率上限跌至约 **50%**，且每次更新都需跨池全量广播模型权重；若**朴素同置**（Naive Colocation），在每张 GPU 上同时常驻 Megatron 训练引擎与 vLLM 推理引擎两份独立权重，仅冗余权重一项就会吞噬数十 GB 宝贵 HBM，严重压缩 KV Cache 容量，迫使 Rollout 批大小萎缩甚至触发频繁抢占换出。

### 3.2 分层混合编程模型与解耦抽象

HybridFlow 的核心软件架构创新是**分层混合编程模型**（Hierarchical Hybrid Programming Model），将“高层算法数据流编排”与“底层分布式张量计算”彻底解耦至两个正交控制平面：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 控制平面 I：Single-Controller Driver（单节点 Python 集中式控制进程）          │
│   线性编写任意 RL 算法控制流：                                               │
│   prompts ─▶ generate_sequences() ─▶ ref_log_prob() ─▶ advantage ─▶ update │
└──────────────────┬─────────────────────────────────────────▲───────────────┘
                   │ @register(dispatch_mode=...)            │ collect_mode=...
                   │ 自动按 DP 切片、按 TP/PP 广播 DataProto  │ 仅从每个 DP 主 Rank 汇聚
┌──────────────────▼─────────────────────────────────────────┴───────────────┐
│ 控制平面 II：Multi-Controller WorkerGroup（绑定至虚拟 ResourcePool）         │
│                                                                            │
│   [DP Group 0: TP=4, PP=2]         [DP Group 1: TP=4, PP=2]       ...      │
│   ┌────────────────────────┐       ┌────────────────────────┐              │
│   │ 原生 SPMD 高速分布式执行 │       │ 原生 SPMD 高速分布式执行 │ (无中心干预) │
│   │ Megatron / FSDP / vLLM │       │ Megatron / FSDP / vLLM │              │
│   └────────────────────────┘       └────────────────────────┘              │
└────────────────────────────────────────────────────────────────────────────┘
```

该模型由三项精炼的核心原语组成：

1. **`ResourcePool`（资源池抽象）**：
   对物理集群 GPU 节点进行虚拟池化管理（例如 `ResourcePool(process_on_nodes=[8, 8, 8, 8])`）。不同模型角色既可以绑定到同一个 `ResourcePool` 实现**同置共卡执行**（Colocated），也可以绑定到互不相交的多个 `ResourcePool` 实现**分池异步/流水执行**（Disaggregated），或者采用混合放置（如 Actor 与 Reference 同置、Critic 与 Reward 同置）。切换放置策略无需修改一行算法与模型代码。
2. **`WorkerGroup`（多控制器计算组）**：
   每个分布式模型角色实例化为一个绑定至 `ResourcePool` 的 `RayWorkerGroup`。在 `WorkerGroup` 内部，所有 GPU 进程以纯 SPMD 多控制器模式直接调用原生 **Megatron-LM**、**PyTorch FSDP**、**vLLM** 或 **SGLang** 执行高频 NCCL 集合通信与算子计算，单控制器 Driver 完全不涉足算子级内部调度，彻底消除传统 Single-Controller 的控制派发税。
3. **`DataProto` 与 `@register` 传输协议装饰器**：
   为使 Driver 无需感知不同后端（FSDP / Megatron / vLLM）迥异的 DP/TP/PP 切分细节，HybridFlow 统一了批量张量与非张量元数据容器 `DataProto`（底层封装 `TensorDict`），并在 Worker 方法上引入声明式装饰器 `@register(dispatch_mode=..., collect_mode=...)`：
   - **Dispatch 阶段**：当 Driver 调用 `actor_rollout_wg.generate_sequences(batch)` 时，代理层自动调用绑定的 `dispatch_fn`，将全局 `DataProto` 沿数据并行维度（DP）切分为 $D$ 份，并向同一模型并行组（TP/PP）内的所有 Rank 复制分发同一份微批次；
   - **Collect 阶段**：各 Worker 并行完成 SPMD 计算后，代理层自动调用 `collect_fn`，仅从每个 DP 组的代表 Rank（如 TP Rank 0 且 PP 末尾 Stage）收集输出并沿 Batch 维拼接为全局 `DataProto`，彻底杜绝 TP/PP 冗余副本回传 Driver。

下面代码展示了在 HybridFlow（veRL）分层混合编程模型下，仅用数十行 Python 同时清晰封装 Worker 通信协议并编排完整 PPO / GRPO / ReMax 训练循环的典型实现：

```python
# ==============================================================================
# 1. Multi-Controller Worker 定义：通过 @register 声明与单控制器的传输协议
# ==============================================================================
class ActorRolloutWorker(Worker):
    def __init__(self, config):
        super().__init__()
        # 内部初始化 3D-HybridEngine：共享同一份物理权重池的训练引擎 + 推理引擎
        self.train_engine = MegatronOrFSDPActor(config.train)
        self.rollout_engine = vLLMOrSGLangRollout(config.rollout)
        self.hybrid_engine = HybridEngine3D(self.train_engine, self.rollout_engine)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, collect_mode=Collect.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        # 节点内 SPMD：原位微组 AllGather 重切分权重 -> 高吞吐 Rollout -> 释放 KV 恢复训练态
        with self.hybrid_engine.rollout_context():
            return self.rollout_engine.generate_sequences(prompts)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, collect_mode=Collect.DP_COMPUTE_PROTO)
    def update_actor(self, batch: DataProto) -> DataProto:
        # 节点内 SPMD：原生 Megatron/FSDP 3D 并行前向、反向与参数更新
        return self.train_engine.update_policy(batch)


# ==============================================================================
# 2. Single-Controller Driver：集中式定义任意 RL 数据流拓扑与设备映射
# ==============================================================================
# 资源池配置：全部角色共享 32 张 GPU（同置）；若需分池，仅需拆分为多个 ResourcePool
resource_pool = ResourcePool(process_on_nodes=[8, 8, 8, 8])

actor_rollout_wg = RayWorkerGroup(resource_pool, ActorRolloutWorker)
ref_policy_wg    = RayWorkerGroup(resource_pool, RefPolicyWorker)
critic_wg        = RayWorkerGroup(resource_pool, CriticWorker)  # GRPO 时省略

for step in range(total_steps):
    batch: DataProto = dataloader.next()

    # Step A: 自回归 Rollout（GRPO 内部自动按 G 路展开组采样）
    gen_batch = actor_rollout_wg.generate_sequences(batch)

    # Step B: 计算参考策略对数概率与奖励（神经 RM 或 CPU 规则验证器）
    ref_log_prob = ref_policy_wg.compute_ref_log_prob(gen_batch)
    rewards      = reward_fn(gen_batch)
    gen_batch    = gen_batch.union(ref_log_prob).union(rewards)

    # Step C: 算法分支（几行代码自由切换 PPO / ReMax / GRPO）
    if algo == "ppo":
        values = critic_wg.compute_values(gen_batch)
        batch  = compute_gae_advantage(gen_batch.union(values))
        critic_metrics = critic_wg.update_critic(batch)
    elif algo == "grpo":
        batch = compute_grpo_group_advantage(gen_batch, group_size=G)

    # Step D: Actor 策略梯度更新
    actor_metrics = actor_rollout_wg.update_actor(batch)
```

### 3.3 3D-HybridEngine：零冗余原位权重重切分与微数据并行组数学

为了在同置模式下同时实现**零权重显存冗余**与**亚秒级训练/推理并行布局切换**，HybridFlow 设计了核心执行组件 **3D-HybridEngine**。

设 Actor 模型总参数量为 $\Psi$（BF16 权重总量 $2\Psi$ 字节），集群共 $N$ 张 GPU：
- **训练态 3D 并行配置**：$(T_t, P_t, D_t)$，满足 $T_t \cdot P_t \cdot D_t = N$。每张 GPU 常驻的训练权重分片大小为：

$$M_{w,\text{train}} = \frac{2\Psi}{T_t P_t}$$

- **推理态并行配置**：为彻底消除自回归解码的流水线气泡并最大化并发数据并行，推理引擎采用四元组布局 $(p_g, t_g, d_g, d)$（标准场景取 $P_g = p_g = 1$，推理张量并行度 $T_g = t_g$ 整除 $T_t P_t$，总推理数据并行度 $D_g = d_g \cdot D_t = N / T_g$）。每张 GPU 在 Rollout 期间需要持有的推理权重分片大小为：

$$M_{w,\text{gen}} = \frac{2\Psi}{T_g}$$

3D-HybridEngine 通过引入**微数据并行组**（Micro-DP Group，维度记为 $d_g$ 或 $m$）将上述两种异构并行布局无缝编织在同一组物理 GPU 上：

1. **微数据并行组构造与零冗余并集定理**：
   将每一个训练数据并行副本内部的 $T_t \cdot P_t$ 张 GPU 划分为 $T_g$ 个互不相交的**微数据并行组**，每个微组包含的 GPU 数量为：

$$m = d_g = \frac{T_t \cdot P_t}{T_g}$$

   通过将训练态的 TP/PP 切分维度与推理态的 TP 切分维度做结构对齐映射，**同一个微组内 $m$ 张 GPU 各自持有的训练权重分片彼此互不重叠，且它们的并集恰好完整拼装出推理引擎所需的某一个 TP 分片（总大小精确等于 $2\Psi / T_g$）**。

   以 $N = 8$ 卡单机、训练 $(T_t = 4, P_t = 2, D_t = 1)$ 切换至推理 $(T_g = 2, P_g = 1, D_g = 4)$ 为例（微组大小 $m = \frac{4 \times 2}{2} = 4$）：

```text
训练态 (T_t=4, P_t=2, D_t=1)：每卡持有 1/8 全模型权重 (PP层分片 × TP列/行分片)
  PP Stage 0 (前 L/2 层): [GPU0: L0_T0] [GPU1: L0_T1] [GPU2: L0_T2] [GPU3: L0_T3]
  PP Stage 1 (后 L/2 层): [GPU4: L1_T0] [GPU5: L1_T1] [GPU6: L1_T2] [GPU7: L1_T3]

微数据并行组划分 (T_g=2 组，每组 m=4 卡)：
  Micro-DP 组 A (拼装推理 TP Rank 0): {GPU0, GPU1, GPU4, GPU5}
    └─ 组内 AllGather 并集 = {L0_T0, L0_T1, L1_T0, L1_T1} = 完整全层推理 TP_0 分片 (2Ψ/2)!
  Micro-DP 组 B (拼装推理 TP Rank 1): {GPU2, GPU3, GPU6, GPU7}
    └─ 组内 AllGather 并集 = {L0_T2, L0_T3, L1_T2, L1_T3} = 完整全层推理 TP_1 分片 (2Ψ/2)!

推理态 (T_g=2, P_g=1, D_g=4)：
  4 个独立推理 DP 实例并行生成：{GPU0,GPU2}, {GPU1,GPU3}, {GPU4,GPU6}, {GPU5,GPU7}
```

2. **原位轻量级 AllGather 通信量推导**：
   由于权重重组被严格限制在各个大小为 $m$ 的局部微组内部（彻底避免跨全集群通信），每张 GPU 仅需通过一次局部 **NCCL Ring AllGather** 收集同微组内其余 $m - 1$ 张卡的权重切片，单卡接收总字节数为：

$$V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{2\Psi}{T_g}\left(1 - \frac{T_g}{T_t P_t}\right)$$

3. **显存生命周期状态机与净释放红利**：
   - **训练 $\to$ 推理切换**：策略反向更新结束后，立即释放梯度（$2\Psi / (T_t P_t)$）与前向激活，并按需将 ZeRO-1 优化器状态卸载至 Host CPU 内存；随后各微组并发执行原位 AllGather 拼装推理分片。相比常驻双份引擎权重的朴素同置方案，3D-HybridEngine **每张 GPU 净释放给 vLLM/SGLang KV Cache 池的 HBM 显存为**：

$$\Delta M_{\text{saved/GPU}} = \frac{2\Psi}{T_g}$$

   - **推理 $\to$ 训练切换**：Rollout 结束后，立即销毁 KV Cache 与临时拼装的推理权重视图，由于本卡原属的训练分片始终原位驻留未动，只需恢复优化器状态即可**以零通信开销瞬间切回训练态**。

4. **物理互连带宽边界与三大生产工程陷阱**：
   设微组内部有效互联带宽为 $B_{\text{net}}$，单次权重重切分理论时间下界为 $T_{\text{reshard}} \ge V_{\text{comm/GPU}} / B_{\text{net}}$：
   - **拓扑亲和性陷阱（$m \le \text{NVLink Domain}$）**：若 $m \le 8$ 且通过 Rank 排布令每个微组完全落入单台 8 卡 NVLink 节点内（单向有效带宽 $B_{\text{NVLink}} \approx 450\text{ GB/s}$），70B 模型（$V_{\text{comm}} \approx 30.6\text{ GB}$）仅需 **$\approx 68\text{ ms}$**；一旦微组跨越机间 InfiniBand（$B_{\text{IB}} \approx 50\text{ GB/s}$），延迟暴增约 $9\times$ 至 **$\approx 613\text{ ms}$**。此外，若触发优化器 CPU 卸载，PCIe Gen5 $\times 16$ 单卡有效带宽仅 $45\text{–}50\text{ GB/s}$，搬运优化器状态往往成为比 NVLink 重切分更慢的隐藏瓶颈。
   - **量化精度错配陷阱（FP8 Rollout vs. BF16 Train）**：若在 Rollout 引擎中将权重在线量化为 FP8 提速而训练保持 BF16，长 CoT 上万步自回归中 Softmax 尾部的细微数值偏差会逐 Token 累积，导致重要性采样比 $\rho_{i,t} = \pi_{\theta_{\text{BF16}}} / \pi_{\theta_{\text{FP8}}}$ 失真甚至引发梯度爆炸。生产系统通常需在训练侧精度重算 `old_log_prob` 或引入 KL / 比率异常熔断监控。
   - **显存碎片与虚拟内存协调（`CuMemAllocator`）**：vLLM / SGLang 的 PagedAttention 会预先锁死剩余 HBM 构建 KV Pool。切换周期内若仅依赖 PyTorch 默认 CachingAllocator，碎片化保留块极易导致 AllGather 临时缓冲与 KV Pool 相互踩踏触发 OOM；工业级 `veRL` 因而集成底层 CUDA 虚拟内存管理（`CuMemAllocator` / 引擎 Sleep Mode），在物理页粒度无损回收与重映射显存。

### 3.4 实证评估与 `veRL` 开源生态影响

HybridFlow 在 EuroSys 2025 论文中覆盖 **7B、13B、34B 与 70B** 模型规模及 **PPO、ReMax、Safe-RLHF** 等多种算法，与 DeepSpeed-Chat、Megatron-LM（NeMo-Aligner）及 OpenRLHF 进行端到端系统基准对比，实测指标如下：

- **端到端吞吐加速**：在全部算法与集群配置上取得 **$1.53\times$ 至 $20.57\times$** 的训练吞吐提升——峰值相对 DeepSpeed-Chat 提升最高 **$7.84\times$**，相对 OpenRLHF 提升最高 **$5.93\times$**，相对 NeMo-Aligner（尤其在 70B 大模型上）提升最高 **$20.57\times$**；
- **权重切换耗时大幅压降**：依托微组局部 AllGather 与零冗余映射，3D-HybridEngine 将 Actor 训练/推理切换耗时平均降低 **55.2%**，在 70B 规模上最高降低 **89.1%**，单步切换时间控制在亚秒级，在数十秒至数分钟的 Rollout 周期中占比低于 1%–2%；
- **工业界开源事实标准**：HybridFlow 的官方开源实现 **veRL**（Volcano Engine Reinforcement Learning）已成为后 DeepSeek-R1 时代大规模 RLVR/GRPO 研发的事实底座，原生对接 FSDP、Megatron-LM、vLLM 与 SGLang，并催生了大量千卡级推理模型开源复现体系。

---

## 4. 必读论文 II：RLHFuse —— 两级阶段融合消除长尾与流水线气泡

**必读文献 II**：Yinmin Zhong, Zili Zhang, Bingyang Wu, Shengyu Liu, Yukun Chen, Xin Jin 等（Peking University & ByteDance），*Optimizing RLHF Training for Large Language Models with Stage Fusion*，[`arXiv:2409.13221`](https://arxiv.org/abs/2409.13221)。

### 4.1 问题诊断：块同步串行执行模型下的两大结构性气泡

尽管 HybridFlow 解决了控制流灵活性与跨引擎显存冗余问题，绝大多数 RLHF 系统（包括早期 DeepSpeed-Chat、OpenRLHF 与同步基线）在时间轴调度上仍严格遵循粗粒度的**块同步逐阶段执行模型**（Bulk-Synchronous Stage-by-Stage Execution）：系统将 Generation、Inference（Reference / Reward / Actor-init）以及 Actor / Critic Training 视为彼此隔离的整体黑盒任务（Monolithic Tasks），必须等前一个阶段在全部 GPU 上 100% 完成后，才能跨过全局同步屏障启动下一阶段。

RLHFuse 团队通过对大规模生产 RLHF 集群的细粒度时间线画像（Profiling），精准定位了导致 GPU 有效利用率长期低迷的两大结构性空泡：

1. **生成阶段数据偏斜引发的跨阶段长尾气泡**（Inter-Stage Rollout Straggler Bubble）：
   在一个并发 Rollout 批次中，样本输出长度呈现剧烈的长尾偏斜（Skewness）。绝大多数样本在较短长度输出 `<EOS>` 结束，而极少数困难样本持续解码至数倍乃至十余倍于均值。受全局块同步屏障束缚，**高达 90% 的批槽位和数据并行（DP）实例被迫空等最后几条极长拖尾序列完成**，无法对已经完工的样本提前启动 Reference 策略与 Reward Model 前向推理。
2. **训练阶段模型分离导致的阶段内流水线气泡**（Intra-Stage Pipeline Bubbles）：
   在标准 PPO 训练中，Actor 与 Critic 两个庞大模型在多机部署时各自采用流水线并行（Pipeline Parallelism, PP，如 1F1B 调度）。设流水线阶段数为 $P$、单模型切分的微批数为 $M$、单微批前向与反向耗时分别为 $t_F$ 与 $t_B$。在标准 1F1B 调度下，单个模型的流水线预热与排空（Warm-up / Cool-down）气泡占比为：

$$\beta_{\text{1F1B}}(P, M) = \frac{P - 1}{M + P - 1}$$

   由于 Actor 训练与 Critic 训练被人为切割为前后两个完全独立的串行阶段，每次 RL 迭代不得不连续完整支付两次 Warm-up 与两次 Cool-down 气泡，造成严重的流水线阶段闲置。

RLHFuse 的核心哲学是**打破“任务级黑盒视图”，将粗粒度 RLHF 阶段下沉拆解为细粒度子任务视图**（Generation / Inference 下沉至**样本级子任务**，Training 下沉至**微批级子任务**），在此基础上实施两级阶段融合（Stage Fusion）。

### 4.2 核心机制 I：数据感知的跨阶段融合（Inter-Stage Fusion）

为将 Rollout 拖尾期原本白白浪费的 GPU 空闲窗口转化为有效计算，RLHFuse 在 Generation 与 Inference（Reference / Reward 前向计算）之间实施**数据感知的跨阶段融合**：

1. **实时负载监测与基于迁移的长尾整合**（Migration-Based Tail Consolidation）：
   运行时调度器持续追踪每个 Rollout DP 实例上仍处于活跃解码状态的残余样本数。随着短序列陆续结束，当全集群或部分 DP 实例上的剩余未完成样本数跌破动态迁移阈值 $R_t$、批内算力利用率显著下滑时，RLHFuse 触发**轻量级在线迁移**——将分散在多个低负载 DP 实例上的极少数残余长尾序列（连同它们已生成的 KV Cache 分页状态）通过高速 RDMA / NVLink 网络集中迁移整合至少数几个指定的保留 DP 实例继续解码。
2. **空闲实例提前切换执行 Reference / Reward 推理**：
   清空活跃生成样本后，被释放出来的绝大多数 DP 实例无需等待长尾序列结束，立刻在本地或按需加载 Reference 与 Reward 模型权重，对**已经完成生成的样本子任务**提前执行前向对数概率计算与奖励打分。由此，长尾序列在少数保留卡上继续推进解码，其余绝大多数 GPU 则在原本的拖尾空窗期内将海量 Ref / RM 推理工作消化完毕。
3. **迁移收益的定量决策边界**：
   设某条长尾序列当前已生成长度为 $L_{\text{cur}}$，其 KV Cache 总字节量为 $M_{\text{KV}}(L_{\text{cur}})$，跨实例互联有效带宽为 $B_{\text{net}}$，则迁移该序列的传输延迟为：

$$t_{\text{migrate}} = \frac{M_{\text{KV}}(L_{\text{cur}})}{B_{\text{net}}}$$

   只要该序列预期的剩余解码时间 $t_{\text{rem}} \gg t_{\text{migrate}}$，且腾空源 DP 实例所释放的 GPU-秒算力收益超过迁移与权重切换开销，长尾迁移即为严格正收益（在高速 IB/NVLink 下，$2.5\text{ GB}$ 的 8K-token KV 迁移仅需十余毫秒，而长尾解码常持续数秒至数十秒，收益比高达数百倍）。
4. **长度排序微批流水线**（Length-Sorted Micro-Batch Pipelining）：
   传统随机组批进入 Inference 与训练前向时，短序列与长序列混排在同一微批中会迫使大量短序列填充零值（Zero Padding），不仅造成无效计算浪费，还会使 PP 流水线各微批耗时参差不齐而诱发额外微批气泡。RLHFuse 将已完工的样本子任务按实际总长度动态排序，将长度相近的样本聚合为紧凑的**长度排序微批**（Length-Sorted Micro-Batches），同步压缩填充冗余并拉平流水线节拍。

### 4.3 核心机制 II：模型感知的阶段内融合（Intra-Stage Fusion）

针对训练阶段 Actor 与 Critic 严格串行导致的双倍流水线气泡，RLHFuse 将两个模型的训练阶段拆解为**微批级子任务**，构建**模型感知的融合流水线调度**（Fused Pipeline Schedule）：

1. **跨模型 1F1B 交错填泡**：
   在传统分离式 1F1B 调度中，当 Actor 训练进入 Cool-down 阶段时，前序流水线阶段（Stage $0, 1, \dots, P-2$）依次完成所有微批的反向传播后陷入空闲，必须干等最终 Stage 排空完毕才能启动 Critic 的 Warm-up。RLHFuse 将两个独立模型的微批序列无缝拼合进同一条连续流水线：一旦 Actor 在前端 PP Stage 完成最后一个微批的前向并进入 Cool-down 排空，调度器**立即将 Critic 模型的 Warm-up 微批注入这些刚空出的 PP Stage 并发执行**（并在多模型同置拓扑下交错排布不同模型的前向/反向微批）。

```text
传统分离式 1F1B（两次独立 Warm-up + 两次独立 Cool-down，双倍流水线气泡）：
  Stage 0: [A-F0..][A-1F1B..][A-B_last]──(空闲气泡)──[C-F0..][C-1F1B..][C-B_last]──(空闲)──
  Stage P: ──(空闲)──[A-F0..][A-1F1B..][A-B_last]──(空闲)──[C-F0..][C-1F1B..][C-B_last]

RLHFuse 阶段内融合流水线（Actor Cool-down 与 Critic Warm-up 无缝嵌合，气泡减半）：
  Stage 0: [A-F0..][A-1F1B..][A-B_last][C-F0..][C-1F1B..][C-B_last]──(单次排空)──
  Stage P: ──(单次预热)──[A-F0..][A-1F1B..][A-B_last][C-F0..][C-1F1B..][C-B_last]
```

2. **气泡压缩定量解析**：
   假设 Actor 与 Critic 同规模且各自切分为 $M$ 个微批（单微批前向+反向耗时 $t_F + t_B$）：
   - **分离串行总耗时与气泡率**：总有效计算时间为 $2M(t_F + t_B)$，总气泡时间为 $2(P - 1)(t_F + t_B)$，气泡率仍为 $\beta_{\text{seq}} = \frac{P - 1}{M + P - 1}$；
   - **RLHFuse 融合总耗时与气泡率**：中间的 Actor Cool-down 与 Critic Warm-up 完全重叠消除，总气泡时间被直接削减一半至 $(P - 1)(t_F + t_B)$，融合后的整体气泡率降至：

$$\beta_{\text{fused}}(P, M) = \frac{(P - 1)(t_F + t_B)}{2M(t_F + t_B) + (P - 1)(t_F + t_B)} = \frac{P - 1}{2M + P - 1}$$

   此外，对于 Reference 前向与 Reward Model 前向这类无反向传播的多模型推理阶段，同样的阶段内融合亦可将两个模型的流水线微批首尾相接，彻底消除模型切换间的排空气泡。
3. **联合显存与激活峰值管控**（Joint Memory & Activation Balancing）：
   交错注入 Critic 微批虽消除了时间气泡，但在交界窗口内会在同一张 GPU 上短暂叠加 Actor 尚未释放的残余反向激活与 Critic 新产生的前向激活。RLHFuse 结合每阶段 HBM 显存预算，精确联合规划微批注入偏移、激活重计算（Activation Checkpointing）与异步卸载策略，确保重叠区不触发 OOM 并将额外重计算税控制在极低范围。

### 4.4 实证收益与后 DeepSeek-R1 时代的演进边界

- **实证表现**：在多组模型规模与真实长尾长度分布的 RLHF 基准测试中，RLHFuse 结合跨阶段长尾迁移融合与阶段内微批流水线融合，相比当时最先进的 RLHF 训练框架（如 DeepSpeed-Chat、OpenRLHF、NeMo-Aligner 等块同步基线）实现了**最高 $3.7\times$ 的端到端训练吞吐提升**。
- **在无 Critic GRPO 时代的分化演进**：
  1. **阶段内融合场景收缩**：当 DeepSeek-R1 推动主流推理后训练由 PPO 全面转向无 Critic、无神经 RM 的纯规则验证 GRPO 后，传统 Actor + Critic 双模型 1F1B 融合失去直接触发前提（仅在多模型在线蒸馏、多奖励模型对齐等场景仍发挥作用）；
  2. **跨阶段融合价值倍增与同步天花板显现**：在长 CoT GRPO 中（$L_{\text{cap}}$ 常达 $16\text{K–}32\text{K}+$），利用空闲 GPU 提前消化已完成样本的 `ref_log_prob`、`old_log_prob` 计算以及耗时漫长的代码沙箱单测编译，正是压榨集群利用率的关键；但同时暴露了**严格同步跨阶段融合的理论上限**——由于去 Critic 化后后续阶段总计算量 $T_{\text{inf}}$ 往往远小于漫长的拖尾空闲窗口 $T_{\text{idle}}$（$T_{\text{inf}} \ll T_{\text{idle}}$），单靠填塞下一阶段已无法彻底填满 90% 的长尾空洞，这直接催生了下一代**分离式异步与部分回放**（Partial Rollout）架构。

---

## 5. 系统架构全景对比：从同步同置到分离式异步部分回放

将 Lecture 17 的理论体系推演至 2025–2026 工业级千卡与万卡推理模型后训练集群，现代 RL 基础设施演进为三条清晰的系统路线：

```text
=======================================================================================
[路线 1] Colocated Single-Pool 3D-HybridEngine（veRL 同步基线）
  物理拓扑：全部 N 张 GPU 共池；训练与推理零冗余共享权重池（微组 AllGather 切换）
  -------------------------------------------------------------------------------------
  GPU 0..k-1: [Reshard]══[Gen: 短样本完成]───────(空闲等待拖尾)───────[Ref/RM]═[Train]
  GPU k     : [Reshard]══[Gen: 极长 CoT 拖尾解码至 L_max .............][Ref/RM]═[Train]
              ▲ 0.07~0.6s         ▲ 同步屏障气泡: β = 1 - L_bar/L_max (可达 80%~93%)
=======================================================================================

[路线 2] RLHFuse 两级阶段融合（严格 On-Policy 下击穿长尾与流水线气泡）
  物理拓扑：细粒度动态调度器，拆解样本级 (Inter-Stage) 与微批级 (Intra-Stage) 子任务
  -------------------------------------------------------------------------------------
  (A) 跨阶段融合 (Inter-Stage):
  GPU 0..k-1: [Gen短样完成]──▶ 迁移残余长尾至 GPU k ──▶ [提前执行已完成样本的 Ref/RM 推理!]
  GPU k     : [Gen 长尾样本 + 迁入的长尾序列集中解码 .................][剩余 Ref/RM]
              └─────────────── 原拖尾空闲窗口被 Ref/RM 有效计算填满 ───────────────┘

  (B) 阶段内融合 (Intra-Stage, PPO 双模型 PP):
  传统分离 1F1B: [Actor Warmup|1F1B|Cooldown] + [Critic Warmup|1F1B|Cooldown] (双倍气泡)
  RLHFuse 融合 : [Actor Warmup|1F1B| Actor Cooldown ◄── 交错注入 Critic Warmup! ─|1F1B|C]
=======================================================================================

[路线 3] Disaggregated Async & Partial Rollout（后 DeepSeek-R1 超大规模集群演进）
  物理拓扑：推理池 A (N_gen 卡专职 vLLM/SGLang) ──[IB/RDMA 权重广播]── 训练池 B (N_train)
  -------------------------------------------------------------------------------------
  推理池 A (连续流式): [Seq1 v_t][Seq2 v_t][长尾未完 Seq3 挂起保留 KV, 结转至 v_{t+1} 续写!]
                          │ (达成目标样本数立即推入经验池，无需等待极端拖尾)
                          ▼
  训练池 B (持续计算): [异步消费完整样本执行 Update v_t -> v_{t+1}] ──(周期 RDMA 异步刷新池 A)─▶
              ▲ 彻底消灭同步长尾气泡 (≈0%)，但引入 bounded-staleness Off-Policy 策略滞后!
=======================================================================================
```

### 5.1 三大 RL 后训练架构路线定量对照

| 架构对比维度 | 路线 1：Colocated 3D-HybridEngine（`veRL`） | 路线 2：RLHFuse（两级阶段融合） | 路线 3：Disaggregated Async & Partial Rollout |
| :--- | :--- | :--- | :--- |
| **物理显存冗余** | **极低**（每卡仅常驻 1 份训练权重，全量释放空间给 KV Cache） | **中低**（跨阶段重叠期空闲卡按需加载 Ref/RM 权重） | **存在冗余**（推理池与训练池各自常驻独立模型权重副本） |
| **权重同步机制与耗时** | 微组内局部 NVLink/IB AllGather（$0.07\text{–}0.6\text{ s}$），零跨池拷贝 | 同置复用权重切换；结合样本 KV 迁移动态调节角色分布 | 跨节点 RDMA 异步广播全量 $2\Psi$ 参数（可与训练/生成流水重叠） |
| **Rollout 长尾气泡率** | 高（受限于块同步屏障 $\beta = 1 - \bar{L}/L_{\max}$） | **显著压低**（空闲卡提前消化 Ref/RM + 长度排序微批） | **趋近于 0%**（Partial Rollout 挂起未完长尾并结转至下一策略步） |
| **RL 数学语义与策略滞后** | **严格 On-Policy**（零策略滞后，梯度方差最小、收敛最稳） | **严格 On-Policy**（仅重排执行时序，完全等价于同步语义） | **有界 Off-Policy**（存在 $1\text{–}k$ 步 Staleness，依赖 Clip 与分段 IS 修正） |
| **核心制约与风险** | 超长 CoT 下极端拖尾导致集群空等 | 在无 Critic/无神经 RM 的 GRPO 中受限于 $T_{\text{inf}} \ll T_{\text{idle}}$ | 滞后步数过大时 PPO/GRPO Clip 大量丢弃样本；两池配比 $N_{\text{gen}}:N_{\text{train}}$ 需随长度动态弹性扩缩 |
| **典型适用场景** | 8–512 卡中小集群、显存极度受限或对严格 On-Policy 敏感的算法探索 | 长尾偏斜显著且包含多个前向/训练阶段（如带 RM/Critic）的 RLHF | 千卡至万卡级超大集群、$L_{\text{cap}} \ge 32\text{K}$ 极重尾 RLVR 规模化生产训练 |

### 5.2 Lecture 17 三篇核心文献系统级总览

| 对比维度 | DeepSeek-R1（`2501.12948`，选读） | HybridFlow / veRL（`2409.19256`，必读 I） | RLHFuse（`2409.13221`，必读 II） |
| :--- | :--- | :--- | :--- |
| **核心系统定位** | 推理模型 RLVR 算法范式与长 CoT 负载画像定义者 | 通用灵活、零冗余权重切换的分布式 RLHF/RL 框架 | 消除跨阶段长尾拖尾与阶段内流水线气泡的细粒度调度器 |
| **直击的核心痛点** | Critic 显存翻倍、奖励黑客；如何纯 RL 激发长链推理 | Single vs. Multi-Controller 控制流两难；训练/推理并行失配与双副本显存浪费 | 块同步下长尾生成空等（高达 90% 闲置）与 Actor/Critic 双倍 1F1B 气泡 |
| **关键技术原语** | GRPO 组内相对优势（去 Critic）+ 规则验证奖励 + 四阶段流水线 | 节点间 Single-Controller + 节点内 Multi-Controller；`DataProto` / `@register`；**3D-HybridEngine** | 样本级**跨阶段融合**（长尾 KV 迁移 + 提前推理 + 长度排序微批）与微批级**阶段内融合** |
| **对推理引擎的依赖** | 极度依赖高吞吐长上下文推理（Rollout 占 70%–85%+）与 Prefix Caching | 原生以 `WorkerGroup` 封装 vLLM / SGLang，将节省的 HBM 全部捐赠给 KV Pool | 要求推理引擎暴露细粒度请求级 KV 状态提取与在线迁移能力 |
| **代表性量化收益** | 移除等规模 Critic 减半训练静态显存；AIME 2024 达 **79.8%** | **1.53×–20.57×** 端到端吞吐提升；切换耗时降 **55.2%–89.1%** | 相比 SOTA RLHF 基线实现 **最高 3.7×** 端到端训练吞吐提升 |

---

## 6. 映射到 CS349D-MiniEngine：将课程推理引擎改造为 RL Rollout 后端

在 CS349D 课程实战项目 `CS349D-MiniEngine` 中，经过 [Milestone 1](../milestone1-batching/)、[Milestone 2](../milestone2-paged-kv/) 与 [Milestone 3](../milestone3-chunked-radix/) 的迭代，引擎已具备迭代级连续批处理、静态预分配 `KVMemoryPool`、FlashInfer / FlashAttention Paged Decode、CUDA Graph 捕获以及 `RadixCache` 前缀树缓存。若要将 `CS349D-MiniEngine` 直接接入 `veRL`（HybridFlow）或 `RLHFuse` 式的 RL 后训练闭环充当 Rollout 引擎，源码层面必须打通四处关键接口改造。

### 6.1 借力 `miniengine/radix_cache.py` 兑现 GRPO 的 $G$ 倍前缀共享

观察 `miniengine/radix_cache.py` 中的 `RadixNode` 与 `RadixCache` 接口定义：

```python
# miniengine/radix_cache.py — Radix 树节点与引用计数锁（SGLang 风格）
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
    def match_prefix(self, tokens: list[int]) -> MatchResult: ...
    def inc_lock_ref(self, node: RadixNode | None) -> None: ...
    def dec_lock_ref(self, node: RadixNode | None) -> None: ...
    def insert_and_return(
        self, tokens: list[int], pages: list[int]
    ) -> tuple[RadixNode, list[int]]: ...
    def evict(self, n_pages_needed: int) -> int: ...
```

在 GRPO 组采样中，当调度器一次性收到同一个 Prompt $q$ 派生的 $G$ 条请求 $\{r_1, \dots, r_G\}$ 时：
- 若朴素地将 $G$ 条请求并发同时送入 `paged_batched_prefill`，由于此时前缀尚未插入 `RadixCache`，所有 $G$ 条请求都会触发完整 Miss 并重复计算 $G$ 遍 Prompt Prefill（直到结束插入时才经 `redundant_pages` 回收，浪费 $G-1$ 倍 Prefill 算力与峰值激活显存）；
- **RL 感知调度改造**：在 `Scheduler` 准入层识别同组 `group_id` 请求，先调度首条领航请求 $r_1$ 完成 Prompt Prefill 并立即调用 `insert_and_return()` 将 Prompt 页写入 `RadixCache`，随即批量放行其余 $G - 1$ 条兄弟请求——它们在 `match_prefix()` 中 100% 命中整段页对齐 Prompt，并通过 `inc_lock_ref(last_node)` 将共享物理页锁死，仅需为各自新生成的 CoT 尾部分配增量私有 KV 页，在组内所有轨迹结束后统一 `dec_lock_ref()` 解锁释放。

### 6.2 `miniengine/engine.py` 与 `kv_memory_pool.py`：原位权重热刷新与显存休眠

对照 `miniengine/engine.py` 与 `miniengine/kv_memory_pool.py` 的当前初始化逻辑：

```python
# miniengine/engine.py — 静态单次加载权重
with torch.device("meta"):
    self.model = CausalLM(config)
load_weights(self.model, model_path, dtype=dtype, device=device)
self.model.eval()
```

```python
# miniengine/kv_memory_pool.py — 静态常驻的预分配 KV 池
shape = (num_pages, page_size, num_kv_heads, head_dim)
self.k_caches = [
    torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
]
self.v_caches = [
    torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
]
```

上述设计面向“权重终身不变”的在线服务，但在 3D-HybridEngine 同置 RL 闭环中会直接撞上两道墙：
1. **CUDA Graph 指针固化与原位权重刷新**：若启用了 `cuda_graph=True`，捕获的计算图硬编码了 `self.model` 全部权重张量与 `self.k_caches` / `self.v_caches` 的 GPU 虚拟地址。因此从训练态同步新权重 $\pi_{\theta_{t+1}}$ 时，**严禁重新分配新张量替换 `nn.Parameter`**，必须提供 `update_weights_inplace(named_tensors)` 接口，利用 `param.data.copy_(new_tensor)` 或 NCCL Broadcast/AllGather 原位覆写既有显存地址，并在刷新权重后立即调用 `radix_cache.reset()` 清空旧策略 $\pi_{\theta_t}$ 遗留的失效 KV 缓存（避免跨代策略 KV 污染）；
2. **训练/推理显存分时复用（Sleep / Wake-Up 机制）**：`KVMemoryPool` 独占了卡上绝大多数 HBM，在 `update_actor` 训练阶段必须让出物理显存给梯度与激活。为此需借鉴 `veRL` / `SGLang` 的 `sleep(tags=["kv_cache", "weights"])` 模式，基于 CUDA 虚拟内存 API（`cuMemUnmap` / `PyTorch CuMemAllocator`）在保持张量虚拟地址不变（从而不破坏 CUDA Graph）的前提下，于推理结束时卸载释放底层物理显存页，并在下一轮 Rollout 启动前执行 `wake_up()` 重新映射物理页。

### 6.3 `miniengine/sampler.py` 与 `core.py`：回传精确 `old_log_prob`

观察 `miniengine/sampler.py` 中 `sample_token` 的末尾实现：

```python
# miniengine/sampler.py — 当前仅返回采样后的离散 token_id，丢弃了概率分布
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()
```

在 PPO / GRPO 目标函数 $\rho_{i,t}(\theta) = \pi_\theta(o_{i,t} \mid q, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})$ 中，策略更新高度依赖行为策略在采样时刻的对数概率（以及可选的 Top-$k$/Top-$p$ 截断前原始策略分布检验）。因此需扩展 `TokenOutput`（`miniengine/core.py`）增加 `logprob: float` 字段，在 `sample_token()` 中由 `F.log_softmax(raw_logits, dim=-1)` 同步提取所选 Token 的精确 FP32 对数概率并返回，为训练端检测 Rollout 与 Train 引擎间的数值精度漂移（Mismatch Audit）提供直接依据。

### 6.4 `miniengine/scheduler.py`：面向长尾的在线挂起与 KV 迁移扩展

观察 `miniengine/scheduler.py` 的 `_step_paged` Phase 2 解码循环：

```python
# miniengine/scheduler.py — Phase 2: paged batched decode
if self.running:
    token_ids = self.engine.paged_batched_decode(self.running)
    still_running: list[Request] = []
    for req, token_id in zip(self.running, token_ids):
        req.output_ids.append(token_id)
        self._stream_token(req, token_id)
        if self._check_finished(req, token_id):
            self._finish_request(req, finished)
        else:
            still_running.append(req)
    self.running = still_running
```

为支撑 **RLHFuse 长尾迁移** 与 **Partial Rollout 跨步续写**，调度器仅需围绕 `_paged_state[req.request_id]`（记录着 `page_table: list[int]` 与 `cache_seq_len: int`）增加两项高阶控制原语：
1. **`export_and_evict_straggler(req_id)`（RLHFuse 跨阶段迁移钩子）**：当 `len(self.running) <= R_t` 时，调度器定位剩余长尾请求的物理页表 `page_table`，通过异步 RDMA/NCCL（如 [Lecture 06](../lec06-disaggregation/) 的 NIXL）将连续分页 KV 发送至目标整合 DP 实例，发送完成后立即调用 `free_paged_state(req)` 腾空本机进入 Reference/Reward 推理；
2. **`pause_and_snapshot(req_id)`（Partial Rollout 挂起钩子）**：当到达本轮同步时间墙或已收集足额完整样本时，将未完成的极端长尾请求从 `self.running` 中暂停，保存其已生成的 `input_ids + output_ids`（以及对应前缀的策略版本号），待下一轮权重刷新后以新策略 $\pi_{\theta_{t+1}}$ 通过高速 Prefill 恢复前缀 KV 并继续解码剩余思维链。

---

## 7. 定量工程演练与研讨课思考题

### 思考题 1：3D-HybridEngine 显存释放、KV Cache 扩容与 NVLink vs. IB 重切分延迟测算

**题目**：在 $N = 64$ 张 NVIDIA H100-80GB GPU（机内 8 卡 NVLink 单向有效带宽 $B_{\text{NVLink}} = 450\text{ GB/s}$；跨机 InfiniBand 单卡有效带宽 $B_{\text{IB}} = 50\text{ GB/s}$）上运行 70B 模型（BF16 参数权重总量 $2\Psi = 140\text{ GB}$，GQA 配置下每 Token 全模型 BF16 KV Cache 体积为 $320\text{ KB/token}$）的同步 GRPO 后训练。Actor 训练采用 Megatron 3D 并行 $(T_t = 8, P_t = 4, D_t = 2)$，Rollout 推理采用 vLLM 并行配置 $(T_g = 4, P_g = 1, D_g = 16)$。
1. 分别计算训练态与推理态下，单张 GPU 必须持有的模型权重体积；
2. 相比“朴素同置双副本”架构，3D-HybridEngine 每张卡净释放多少 HBM 显存？这部分显存可为单张卡以及整个 64 卡集群额外扩容多少个 KV Cache Tokens？
3. 计算从训练态切换至推理态时的微数据并行组大小 $m$ 与单卡 AllGather 通信字节量 $V_{\text{comm/GPU}}$。分别计算微组**严格拓扑对齐于单台 8 卡 NVLink 节点内**与**未对齐而跨越不同节点**（受限于 IB）时的权重重切分通信延迟下界。

**解析与推导**：

1. **单卡模型权重体积**：
   - 训练态模型并行总度数为 $T_t \cdot P_t = 8 \times 4 = 32$，每张 GPU 持有的训练权重分片大小为：

$$M_{w,\text{train}} = \frac{2\Psi}{T_t P_t} = \frac{140\text{ GB}}{32} = \mathbf{4.375\text{ GB}}$$

   - 推理态模型并行总度数为 $T_g \cdot P_g = 4 \times 1 = 4$，每张 GPU 在 Rollout 阶段持有的推理权重分片大小为：

$$M_{w,\text{gen}} = \frac{2\Psi}{T_g} = \frac{140\text{ GB}}{4} = \mathbf{35.0\text{ GB}}$$

2. **显存净释放与全集群 KV Cache 扩容上限**：
   - 朴素同置双副本架构在每张卡上同时永久保留训练与推理两份权重，而 3D-HybridEngine 在推理前销毁梯度/激活并原位组装推理分片，每张 GPU 净释放给 KV Cache 池的 HBM 显存为：

$$\Delta M_{\text{saved/GPU}} = \frac{2\Psi}{T_g} = \mathbf{35.0\text{ GB}}$$

   - 在推理张量并行度 $T_g = 4$ 下，单个 Token 的 KV Cache 均摊到单张卡为 $320\text{ KB} / 4 = 80\text{ KB/token}$。单卡多出的 $35\text{ GB}$ HBM 可额外容纳的 Token 数为：

$$N_{\text{KV/GPU}} = \frac{35 \times 1024^2\text{ KB}}{80\text{ KB/token}} = \mathbf{458{,}752\text{ tokens/GPU}}$$

   - 全集群共有 $D_g = 16$ 个独立的 Rollout DP 副本（每个副本的 4 张卡共同分摊同一组请求的 KV Cache），因此全集群总计额外扩容的 KV 缓存容量为：

$$N_{\text{KV/cluster}} = 16 \times 458{,}752 = \mathbf{7{,}340{,}032\text{ tokens}}\text{（约 }734\text{ 万 Tokens）}$$

   这相当于在 $16\text{K}$ 超长 CoT 场景下可为集群额外承载超过 **458 条**并发长轨迹而不发生显存换出。

3. **微组重切分通信量与互联拓扑延迟对照**：
   - 微数据并行组大小：

$$m = \frac{T_t \cdot P_t}{T_g} = \frac{8 \times 4}{4} = \mathbf{8}$$

   - 每张 GPU 在微组内执行局部 Ring AllGather 所需接收的权重字节量：

$$V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{7}{8} \times 35\text{ GB} = \mathbf{30.625\text{ GB}}$$

   - **场景 A（拓扑对齐，8 卡微组完整落入单机 NVLink 域内）**：

$$T_{\text{NVLink}} \approx \frac{30.625\text{ GB}}{450\text{ GB/s}} \approx \mathbf{0.068\text{ s}}\text{（68 毫秒）}$$

   - **场景 B（拓扑未对齐，微组跨机受限于 InfiniBand 带宽）**：

$$T_{\text{IB}} \approx \frac{30.625\text{ GB}}{50\text{ GB/s}} \approx \mathbf{0.6125\text{ s}}\text{（612.5 毫秒）}$$

   - **工程结论**：只要通过物理 Rank 重排令 $m \le 8$ 的微组严格对齐单机 NVLink 边界，70B 模型每轮权重重切分仅耗时 **68 毫秒**；即便放在 60 秒的 Rollout 迭代中，通信开销占比也仅为 **$0.11\%$**，而未对齐跨机将令切换税放大整整 **$9\times$**。

---

### 思考题 2：Rollout 长尾拖尾气泡 $1 - \bar{L}/L_{\max}$ 与 RLHFuse 跨阶段融合 / KV 迁移边界分析

**题目**：某同步 RLHF 迭代的全局 Rollout 批大小为 $B = 128$ 条生成序列（均匀分布于 $D_g = 16$ 个 Rollout DP 实例，每实例含 $T_g = 4$ 张 GPU，初始各运行 8 条序列），最大截断长度为 $L_{\text{cap}} = 16{,}384$ tokens。
1. 设样本输出长度服从均值 $\bar{L} = 1{,}024$ 的双峰重尾分布：95% 的常规样本在较短长度结束，另有 5% 的极难推理样本会触及截断上限 $L_{\text{cap}} = 16{,}384$ tokens。求本批次中至少出现一条触顶样本的概率 $P(L_{\max} = L_{\text{cap}})$，以及块同步屏障下的 Rollout 拖尾气泡率 $\beta_{\text{bubble}}$；
2. 设整个 Rollout 阶段的墙钟耗时为 $T_{\text{gen}} = 100\text{ s}$，全部生成结束后的 Reference + Reward + Actor-init 联合前向推理阶段耗时为 $T_{\text{inf}} = 60\text{ s}$。若 RLHFuse 采用跨阶段融合（在大部分短样本完成后，将残余极少数长尾序列迁移合并至 2 个 DP 实例继续解码，释放其余 14 个 DP 实例提前处理已完成样本的 Ref/RM 推理），忽略迁移开销时，估算“生成 + 推理”联合阶段的端到端耗时与加速比；
3. 计算将 1 条当前长度 $L_{\text{cur}} = 8{,}192$ tokens 的长尾序列（70B GQA，$320\text{ KB/token}$）经跨机 IB（单卡有效带宽 $50\text{ GB/s}$，$T_g = 4$ 路并行点对点传输）迁移至目标 DP 实例所需的 KV 传输时间，并阐明迁移决策准则。

**解析与推导**：

1. **触顶概率与拖尾气泡率**：
   - 全部 128 条独立样本均避开 5% 极长尾的概率为 $(1 - 0.05)^{128} = 0.95^{128} \approx 0.00141$，故至少一条触顶 $L_{\text{cap}}$ 的概率为：

$$P(L_{\max} = L_{\text{cap}}) = 1 - 0.95^{128} \approx \mathbf{99.86\%}$$

   - 在几乎必然触发 $L_{\max} = 16{,}384$ 的条件下，块同步 Rollout 拖尾气泡率高达：

$$\beta_{\text{bubble}} = 1 - \frac{\bar{L}}{L_{\max}} = 1 - \frac{1{,}024}{16{,}384} = 1 - \frac{1}{16} = \mathbf{93.75\%}$$

2. **RLHFuse 跨阶段融合的联合耗时与加速比**：
   - **传统块同步总耗时**：$T_{\text{sync}} = T_{\text{gen}} + T_{\text{inf}} = 100 + 60 = \mathbf{160\text{ s}}$；
   - **RLHFuse 跨阶段融合耗时**：在 $100\text{ s}$ 的生成窗口内，全集群折算满载有效生成工作量仅约 $(1 - 0.9375) \times 100 = 6.25\text{ s}$，其余高达 $93.75\text{ s}$ 的全局算力空窗容量远大于 $T_{\text{inf}} = 60\text{ s}$。因此前 95% 已完工样本的 Ref/RM 推理可全部被 14 个释放出的 DP 实例在拖尾期内提前消化完毕；待最后 5% 长尾样本（对应约 $5\% \times 60\text{ s}$ 至按长序列权重折算约 $3.75\text{ s}$ 的收尾推理）解码结束瞬间快速完成剩余推理，联合耗时压缩至：

$$T_{\text{fused}} \approx 100 + 3.75 = \mathbf{103.75\text{ s}}$$

   - 仅跨阶段融合一项即可带来联合阶段 **$160 / 103.75 \approx 1.54\times$** 的加速（再叠加阶段内 Actor/Critic 融合与长度排序微批消除 Padding 浪费，综合可达论文报告的最高 **3.7×**）。

3. **单条长尾序列 KV 迁移耗时与决策边界**：
   - 当前已累积 $8{,}192$ tokens 的全模型 KV Cache 体积为：

$$M_{\text{KV}} = 8{,}192 \times 320\text{ KB} = 2{,}621{,}440\text{ KB} = \mathbf{2.5\text{ GB}}$$

   - 在 $T_g = 4$ 路并行点对点传输下，每张卡仅需发送 $2.5 / 4 = 0.625\text{ GB}$ 给目标实例对应 TP Rank，跨机 IB 传输时间为：

$$t_{\text{migrate}} = \frac{0.625\text{ GB}}{50\text{ GB/s}} = \mathbf{0.0125\text{ s}}\text{（12.5 毫秒）}$$

   - **决策准则**：仅付出 **12.5 毫秒** 的网络传输成本，就能立即解放源 DP 实例上的 4 张 H100 提前数秒至数十秒投入 Ref/RM 推理；因此只要长尾预期剩余解码时间 $t_{\text{rem}} \gg t_{\text{migrate}}$（几十毫秒量级以上）且目标保留实例尚有充足 KV 容量，在线迁移长尾 KV 即具备压倒性收益。

---

### 思考题 3：RLHFuse 阶段内 Actor + Critic 融合流水线气泡压缩与显存权衡

**题目**：在经典 PPO RLHF 训练阶段，Actor 与 Critic 均为同规模大模型，各自采用 $P = 8$ 阶段流水线并行（1F1B 调度），每次策略迭代将全局批次切分为 $M = 16$ 个长度排序微批。设单微批在单个流水线阶段上的前向耗时为 $t_F = 10\text{ ms}$、反向耗时为 $t_B = 20\text{ ms}$。
1. 分别计算**传统分离串行 1F1B** 与 **RLHFuse 阶段内融合 1F1B** 的训练总墙钟时间、流水线气泡率以及纯训练阶段加速比；
2. 若在训练阶段为了降低单卡激活显存而将微批数缩减至 $M = 8$（同时加倍每卡数据并行度），重新计算两者的气泡率与加速比，说明融合流水线为何在**小微批数 / 大流水线深度**（$M/P$ 偏小）场景下收益更显著；
3. 简要分析融合交界窗口内的激活显存峰值变化及应对策略。

**解析与推导**：

1. **$M = 16, P = 8$ 下的总耗时、气泡率与加速比**：
   - 单微批前向+反向耗时 $t_F + t_B = 30\text{ ms}$；
   - **传统分离串行 1F1B**：Actor 与 Critic 各自支付 $(M + P - 1)(t_F + t_B)$，总墙钟时间为：

$$T_{\text{seq}} = 2 \times (16 + 8 - 1) \times 30\text{ ms} = 2 \times 23 \times 30 = \mathbf{1{,}380\text{ ms}}$$

     其中总气泡时间为 $2 \times 7 \times 30 = 420\text{ ms}$，气泡率为：

$$\beta_{\text{seq}} = \frac{P - 1}{M + P - 1} = \frac{7}{23} \approx \mathbf{30.43\%}$$

   - **RLHFuse 阶段内融合 1F1B**：Actor Cool-down 与 Critic Warm-up 完全重叠，等效为一条包含 $2M = 32$ 个连续微批的单次流水线，总墙钟时间为：

$$T_{\text{fused}} = (2M + P - 1)(t_F + t_B) = (32 + 7) \times 30 = \mathbf{1{,}170\text{ ms}}$$

     气泡时间减半至 $7 \times 30 = 210\text{ ms}$，气泡率降至：

$$\beta_{\text{fused}} = \frac{P - 1}{2M + P - 1} = \frac{7}{39} \approx \mathbf{17.95\%}$$

   - 纯训练阶段加速比为 $1{,}380 / 1{,}170 \approx \mathbf{1.18\times}$。

2. **$M = 8, P = 8$（小微批比 $M/P = 1$）下的收益放大**：
   - 传统分离串行气泡率飙升至 $\beta_{\text{seq}} = \frac{7}{8 + 7} = \mathbf{46.67\%}$（$T_{\text{seq}} = 900\text{ ms}$），近半数训练算力浪费在流水线预热与排空；
   - RLHFuse 融合后气泡率压降至 $\beta_{\text{fused}} = \frac{7}{16 + 7} = \mathbf{30.43\%}$（$T_{\text{fused}} = 690\text{ ms}$），加速比跃升至 $900 / 690 \approx \mathbf{1.30\times}$。可见在超大模型被迫拉深 $P$ 或因单卡长上下文激活受限而压低 $M$ 时，阶段内融合的气泡压缩收益成倍放大。

3. **交界窗口激活显存峰值与管控策略**：
   在标准 1F1B 稳态中，Stage $s$（$0 \le s < P$）最多同时驻留 $P - s$ 个尚未反向释放的前向微批激活。在融合交界期，每当 Stage $s$ 释放 1 个 Actor 微批的反向激活，才刚好注入 1 个 Critic 微批的前向激活——因此**只要严格保持“1 个 Actor 反向释放 $\leftrightarrow$ 1 个 Critic 前向注入”的 1F1B 守恒节拍**，Stage $s$ 上同时在飞（In-Flight）的激活微批总数恒定不超过 $P - s$，峰值激活显存仅在 Actor 与 Critic 隐藏维度不等时产生微小波动，配合选择性激活重计算即可严格守住单卡 HBM 红线。

---

### 思考题 4：从同步 Colocated HybridEngine 向分离式异步 Partial Rollout 的演进边界

**题目**：回到思考题 2 的长 CoT 极端重尾场景（$\beta_{\text{bubble}} = 93.75\%$，Rollout 墙钟耗时 $T_{\text{gen}} = 100\text{ s}$），但将算法切换为 DeepSeek-R1 式**无 Critic、无神经 RM 的纯规则验证 GRPO**。此时全集群唯一残存的 GPU 前向推理阶段只有轻量级 `ref_log_prob`（耗时 $T_{\text{ref}} = 8\text{ s}$），加上后续 Compute-Bound Actor 训练步（$T_{\text{train}} = 12\text{ s}$）。
1. 即使应用 RLHFuse 将全部 $8\text{ s}$ 的 `ref_log_prob` 完美重叠进 Rollout 拖尾空窗，全集群在 Rollout 阶段仍有多高比例的算力陷入绝对空等？从能量/工作量守恒角度解释为何纯粹同步跨阶段融合在此遇到不可逾越的天花板；
2. 阐明 **分离式异步 + 部分回放（Disaggregated Async + Partial Rollout）** 如何击穿这一天花板，并给出它在系统与算法层面付出的两项代价；
3. 结合集群规模、显存压力、最大生成长度 $L_{\text{cap}}$ 与策略收敛敏感度，总结 **Colocated 3D-HybridEngine** 与 **Disaggregated Partial Rollout** 的工程选型准则。

**解析与推导**：

1. **同步跨阶段融合的天花板**：
   - 在 $100\text{ s}$ 的 Rollout 窗口中，有效生成仅折算 $6.25\text{ s}$ 满载算力，空闲算力窗口高达 $93.75\text{ s}$；
   - 即使将全部 $T_{\text{ref}} = 8\text{ s}$ 完美塞入该空窗，剩余未被填满的绝对空闲时间仍高达 $93.75 - 8 = 85.75\text{ s}$，占整个 Rollout 窗口的 **$85.75\%$**（占整步迭代 $100 + 12 = 112\text{ s}$ 的 **$76.6\%$**）；
   - **本质原因**：同步跨阶段融合的物理机理是“用同轮后续阶段的计算量去填补本轮 Rollout 的长尾空泡”。当 GRPO 移除 Critic 与神经 RM 后，后续有效计算量满足 $T_{\text{inf}} \ll T_{\text{idle}}$，“待填充的有效任务总量”远远小于“拖尾制造的空洞体积”，在严格同步 On-Policy 屏障下不可能被填平。

2. **Disaggregated Async + Partial Rollout 破局机理与新代价**：
   - **破局机理**：将集群拆分为独立推理池与训练池。推理池持续流式生成；一旦收集够本轮训练所需的 $B_{\text{target}}$ 条完整轨迹（或抵达预设时间预算），立即将尚未完工的极少数长尾序列**在当前长度截断挂起（Partial Rollout）**，先将已完工批次推入训练池更新得到 $\pi_{\theta_{t+1}}$；随后训练池通过 RDMA 将新权重异步推送至推理池，被挂起的长尾序列直接保留前缀并在新策略 $\pi_{\theta_{t+1}}$ 下继续解码后半段（训练端按生成版本号对前后两段分别计算 `old_log_prob` 并施加 Importance Sampling 裁剪修正）。由于极端长尾不再阻塞当前迭代，推理池有效并发利用率可稳定拉升至 **95%+**；
   - **两项新代价**：
     1. **有界策略滞后（Bounded Off-Policy Staleness）**：跨步续写轨迹的前半段由旧策略 $\pi_{\theta_t}$ 生成、后半段由新策略 $\pi_{\theta_{t+1}}$ 生成，放大重要性采样比率 $\rho_{i,t}$ 的方差；若滞后步数 $k$ 失控，GRPO 的 $\text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$ 会大量截断失真 Token 的有效梯度，降低样本效率甚至诱发策略坍塌；
     2. **分池显存冗余与动态配比漂移**：两池各自常驻完整模型权重，失去 3D-HybridEngine 零冗余释放 HBM 的优势；且随着训练推进模型自发拉长 CoT（思考长度可能从 2K 涨至 16K），固定的推理池与训练池卡数配比 $N_{\text{gen}} : N_{\text{train}}$ 会迅速失衡，需要弹性池化调度器动态重划 GPU 归属。

3. **架构选型准则**：
   - **首选 Colocated 3D-HybridEngine（`veRL` 同步模式）**：中小规模集群（8–256 卡）、单卡 HBM 显存高度紧张（亟需 3D-HybridEngine 零冗余释放空间支撑高并发 KV Cache）、或处于算法探索期对严格 On-Policy 收敛精度极度敏感的任务；
   - **首选 Disaggregated Async + Partial Rollout**：千卡至万卡级超大集群、最大上下文上限 $L_{\text{cap}} \ge 32\text{K}$ 导致同步气泡长期突破 70%、且算法侧已通过有界滞后（$k \le 1\text{–}2$ 步）与分段重要性采样验证稳定收敛的工业级大规模 RLVR 生产流水线。
