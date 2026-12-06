本讲围绕斯坦福大学 CS349D（2026 春季学期）第 17 讲 **Reinforcement Learning（大规模强化学习后训练与推理基础设施）** 展开。随着以 **DeepSeek-R1** 为代表的推理模型（Reasoning Models）崛起，强化学习后训练的计算特征发生了根本性反转：**自回归推理采样（Inference Rollout）取代梯度反向传播成为绝对性能瓶颈，占据整个 RL 训练墙钟时间的 70%–85% 以上**。本讲系统精译并剖析三篇核心文献——选读基石 **DeepSeek-R1 技术报告**、必读论文 I **HybridFlow（veRL）** 与必读论文 II **RLHFuse**，揭示现代 RL 后训练系统如何通过混合控制流、零冗余 3D 权重重切分与细粒度阶段融合，将高速推理引擎无缝融入分布式训练闭环。

| 课程属性 | 文献标题与作者 | 发表 / 链接 | 核心系统贡献 |
| :--- | :--- | :--- | :--- |
| **选读基石** | *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (DeepSeek-AI) | `arXiv:2501.12948` | 纯 RL 激发长思维链与“顿悟时刻”；GRPO 移除 Critic 网络；长 CoT 导致 Rollout 占据 70%–85% 训练时间 |
| **必读 I** | *HybridFlow: A Flexible and Efficient RLHF Framework* (Guangming Sheng 等, ByteDance & HKU) | EuroSys 2025, `arXiv:2409.19256` | 分层混合控制流（Single + Multi-Controller）解耦算法与并行引擎；3D-HybridEngine 零冗余原位权重重切分（开源为 `veRL`） |
| **必读 II** | *Optimizing RLHF Training for Large Language Models with Stage Fusion* (Yinmin Zhong 等, PKU & ByteDance) | `arXiv:2409.13221` | 跨阶段样本级融合（长尾迁移与提前推理）+ 阶段内微批级融合（Actor/Critic 1F1B 气泡填充），最高实现 3.7× 端到端加速 |

---

## 1. 选读基石：DeepSeek-R1 技术报告与 RL 负载结构反转

在传统面向对话对齐的 RLHF（如 InstructGPT 使用的 PPO）中，模型生成回复的平均长度通常仅为 $200\text{–}512$ 个 Token，Actor 生成阶段与梯度更新阶段的耗时大致相当。然而，DeepSeek-AI 发布的 **DeepSeek-R1**（`arXiv:2501.12948`）通过规模化纯强化学习证明了大语言模型可以在无需人类标注思维链（CoT）的前提下自发涌现出复杂推理能力，从而彻底改写了后训练集群的工作负载特征。

### 1.1 DeepSeek-R1-Zero：无 SFT 冷启动的纯 RLVR 范式

DeepSeek-R1-Zero 直接以基座模型 **DeepSeek-V3-Base** 为起点，跳过监督微调（SFT）冷启动阶段，在基于规则的可验证奖励（Reinforcement Learning with Verifiable Rewards, RLVR）下直接运行大规模强化学习：

- **规则化奖励体系（Rule-Based Rewards）**：摒弃在长周期 RL 中容易遭受“奖励黑客（Reward Hacking）”攻击且显存开销巨大的神经奖励模型（Neural Reward Model），转而采用两类确定性规则奖励：
  1. **准确率奖励（Accuracy Rewards）**：针对数学竞赛题要求模型将最终答案包裹在指定格式（如 `\boxed{}`）中进行精确匹配验证；针对编程题（LeetCode / Codeforces）则将生成代码送入编译执行沙箱，根据预置单元测试用例的通过率给分。
  2. **格式奖励（Format Rewards）**：强制模型将内部思考推理过程置于 `<think>` 与 `</think>` 标签之间，将最终面向用户的解答置于 `<answer>` 与 `</answer>` 标签之间，从而在结构上隔离“推理草稿”与“最终输出”。

### 1.2 GRPO 算法原理与去 Critic 化显存革命

传统近端策略优化（PPO）不仅需要维护 Actor 策略网络 $\pi_\theta$ 和 Reference 参考网络 $\pi_{\text{ref}}$，还必须训练一个与 Actor 参数量同量级（例如 671B 或 70B）的 **Critic（价值网络 $V_\psi$）** 来估计每个 Token 的优势函数（GAE）。这不仅使训练期的参数、梯度和优化器显存开销翻倍，而且在超长 CoT 末尾才能给出稀疏规则奖励的场景下，Critic 极难准确拟合中间推理步骤的价值。

DeepSeek-R1 采用 **群体相对策略优化（Group Relative Policy Optimization, GRPO）** 彻底移除了 Critic 网络：

1. **组采样（Group Sampling）**：对于每个输入提示词（Prompt）$q \sim P(Q)$，使用旧策略 $\pi_{\theta_{\text{old}}}$ 自回归采样生成一组共 $G$ 条完整输出轨迹 $\{o_1, o_2, \dots, o_G\}$（典型组大小 $G = 8\text{–}64$）。
2. **组内相对优势计算（Group-Relative Advantage）**：利用规则验证器为每条轨迹计算标量奖励 $\{r_1, r_2, \dots, r_G\}$，并在组内进行 Z-Score 标准化，直接将组内相对优劣作为整条轨迹每个 Token 的优势估计 $\hat{A}_{i,t}$：

   $$\hat{A}_{i,t} = A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \dots, r_G\})}{\text{std}(\{r_1, r_2, \dots, r_G\})}$$

3. **GRPO 裁剪目标与无偏 KL 正则**：最大化如下带重要性采样裁剪与 KL 惩罚的策略目标函数：

   $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\left( \rho_{i,t}(\theta)\,\hat{A}_{i,t},\; \text{clip}\!\left(\rho_{i,t}(\theta),\, 1-\varepsilon,\, 1+\varepsilon\right)\hat{A}_{i,t} \right) - \beta\,\mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) \right) \right]$$

   其中策略概率比 $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$，且 KL 散度采用非负无偏估计器直接作为损失项（而非混入奖励中）：

   $$\mathbb{D}_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1$$

### 1.3 涌现式长思维链与推理主导的瓶颈转折

随着 GRPO 训练步数的推进，DeepSeek-R1-Zero 展现出显著的**测试时计算扩展（Test-Time Compute Scaling）**涌现现象：

- **生成长度的自主拉长**：模型平均回复长度从初期的数百个 Token 自发增长至数千乃至上万个 Token。模型在没有外部人类示范的情况下，自发演化出**自我反思（Reflection）**、**交叉验证（Verification）**与**错误路径回溯（Backtracking）**等高阶推理行为。
- **顿悟时刻（Aha Moment）**：在训练中期，模型在推理文本中出现诸如 *"Wait, wait. Wait. That's an aha moment I can flag here..."* 的自我纠错与思路重新评估，标志着模型自主学会为复杂问题分配更多的推理 Token 预算。

这一算法成功在系统基础设施层面引发了剧烈的**算力与时间结构反转**：

1. **多轨迹放大系数 $G$**：每个 Prompt 必须生成 $G$ 条独立的自回归序列，总生成 Token 数相比 SFT 或单样本采样放大了 $G$ 倍。
2. **Decode 显存带宽墙（Memory-Bound）**：与前向/反向传播中可以一次性对数千个 Token 并行执行高算术强度矩阵乘（Compute-Bound GEMM）不同，Rollout 阶段每生成一个 Token 都必须从 HBM 完整读取模型权重与不断增长的 KV Cache（低算术强度）。
3. **极端重尾分布（Heavy-Tailed Skew）**：同一批次中简单问题可能在 500 个 Token 结束，而复杂数学题会反思推演至 $16{,}384$ 甚至 $32{,}768$ 个 Token。

综合上述三大因素，在现代长思维链 RL 后训练中，**Inference Rollout（推理采样）占据了全部墙钟时间（Wall-Clock Time）的 70%–85% 以上**。因此，高性能分布式推理引擎（如 vLLM、SGLang）不再只是上线部署工具，而是直接决定了强化学习训练集群吞吐上限的核心引擎。

---

## 2. 必读论文 I：HybridFlow（veRL）—— 混合控制流与 3D-HybridEngine

**论文信息**：*HybridFlow: A Flexible and Efficient RLHF Framework*（Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu；ByteDance & HKU；EuroSys 2025，`arXiv:2409.19256`；开源实现 `volcengine/verl`）。

### 2.1 问题诊断：多模型数据流图的控制与并行困境

与单一模型标准预训练不同，RLHF / GRPO 本质上是一个**异构多模型数据流图（Multi-Model Dataflow Graph）**，通常包含 Actor Rollout（生成）、Actor Train（策略更新）、Critic（可选）、Reference Policy（参考对数概率）以及 Reward Model（或规则验证器）。该计算图呈现出双重复杂性：

- **节点内部（Intra-Node）**：每个模型节点本身都是一个采用 3D 并行（张量并行 TP、流水线并行 PP、数据并行 DP）的分布式计算任务。
- **节点之间（Inter-Node）**：连接各节点的有向边代表跨角色、多对多的分布式张量重分布与广播通信，且不同算法的拓扑结构差异巨大（如 PPO 含 Critic 与 GAE，ReMax 需额外一次 Greedy Rollout 作为基线，GRPO 需对每个 Prompt 执行组采样与组内归一化）。

既有 RLHF 系统在控制流架构上陷入了非此即彼的两难：

| 控制流范式 | 代表系统 | 核心机制 | 优点 | 致命缺陷 |
| :--- | :--- | :--- | :--- | :--- |
| **纯单控制器（Single-Controller）** | 早期 Ray RL 框架、ColossalChat（部分） | 单一中心驱动进程显式编排并向每个 GPU Worker 下发算子级控制指令与张量数据 | 集中式编程视图，算法数据流极其灵活，几十行即可切换 PPO/GRPO/ReMax | 中心调度器必须感知底层张量切分，带来巨大的跨进程 RPC 调度延迟与序列/反序列化开销 |
| **纯多控制器（Multi-Controller）** | DeepSpeed-Chat、Megatron-LM / NeMo-Aligner、早期 OpenRLHF | 所有 GPU 进程以 SPMD 模式同时运行相同代码，各自完成模型计算与点对点跨角色通信 | 无中心派发开销，节点内 3D 并行计算与 NCCL 通信效率极高 | 算法逻辑、模型实现与设备拓扑硬编码耦合在一起，修改算法数据流或变更设备放置策略极为僵硬 |
| **混合控制流（HybridFlow）** | **HybridFlow / veRL** | **节点间 Single-Controller + 节点内 Multi-Controller** | **兼得算法拓扑的极高灵活性与底层 3D 并行引擎的零开销高速执行** | 需严格设计跨层协议封装（`DataProto`）并控制万卡下中心元数据大小 |

此外，既有系统在**训练/推理引擎协同**上面临严峻的**资源与显存失配**：Actor 训练阶段为容纳参数、梯度、激活与 Adam 优化器状态，常采用较高张量并行度与流水线并行度 $(T_t, P_t, D_t)$；而 Rollout 自回归解码要求极低延迟且吞吐优先，更偏好无流水线气泡的布局 $(T_g, P_g=1, D_g)$。若将训练引擎与推理引擎**分池部署（Disaggregated Pools）**，同步 On-Policy 迭代中双方必然轮流空等，导致高达约 50% 的 GPU 算力闲置与跨机权重广播开销；若**朴素同置（Naive Colocation）**，在 GPU 显存中常驻两套引擎的权重副本又会侵占宝贵的 KV Cache 空间。

### 2.2 分层混合编程模型与解耦抽象

HybridFlow 提出**分层混合编程模型（Hierarchical Hybrid Programming Model）**，将“控制逻辑”与“分布式计算执行”彻底解耦：

1. **节点间单控制器（Inter-Node Single-Controller）**：
   系统向算法研究者暴露一个集中式的 Python 驱动进程（Driver）。用户只需像编写单机 Python 脚本一样，依次调用各模型句柄的方法即可构建任意复杂的 RL 数据流（例如在同一个训练循环中轻松将 PPO 切换为 ReMax 或 GRPO）。
2. **节点内多控制器（Intra-Node Multi-Controller，`WorkerGroup` + `ResourcePool`）**：
   - **`ResourcePool`**：对集群物理 GPU 资源进行虚拟池化抽象。不同模型角色可绑定至独立的 `ResourcePool`（分池执行），也可共享同一个 `ResourcePool`（同置执行），实现代码零修改的放置策略切换。
   - **`WorkerGroup`**：每个模型角色实例化为一个绑定至特定 `ResourcePool` 的 `WorkerGroup`。在 `WorkerGroup` 内部，各 GPU Worker 以纯 SPMD 模式运行原生 **Megatron-LM**、**PyTorch FSDP**、**vLLM** 或 **SGLang**，中心控制器完全不干预算子级内部通信。
3. **跨层级传输协议（`@register` 装饰器与 `DataProto`）**：
   为了避免中心控制器手写各后端引擎的 DP/TP/PP 切分细节，HybridFlow 定义了统一的批量数据容器 `DataProto` 与声明式装饰器 `@register(dispatch_mode=..., collect_mode=...)`。当 Driver 调用 `actor_rollout_wg.generate_sequences(prompts)` 时，自动触发对应的 `dispatch_fn` 将 `DataProto` 按目标 `WorkerGroup` 的 DP 组切片、按 TP/PP 维度复制并下发至所有 Worker；计算结束后，自动触发 `collect_fn` 仅从每个 DP 组的代表 Rank 收集结果并拼接回全局 `DataProto`（消除 TP/PP 冗余副本回传）。

下面给出 HybridFlow（veRL）编程模型下编写完整 PPO / GRPO 控制流的典型代码结构示例：

```python
# Single-Controller Driver：集中式定义任意 RL 数据流拓扑
# WorkerGroup 内部以 Multi-Controller SPMD 模式运行 Megatron/FSDP/vLLM

# 1. 资源池映射：支持同置 (Colocated) 或分池 (Disaggregated)
resource_pool = ResourcePool(process_on_nodes=[8, 8, 8, 8])  # 32 GPUs

# 2. 绑定底层 3D 并行计算引擎至 WorkerGroup
actor_rollout_wg = RayWorkerGroup(resource_pool, ActorRolloutWorker)  # 封装 3D-HybridEngine (Megatron/FSDP + vLLM)
critic_wg        = RayWorkerGroup(resource_pool, CriticWorker)        # 若为 GRPO 则省略 Critic
ref_policy_wg    = RayWorkerGroup(resource_pool, RefPolicyWorker)

# Worker 内部通过 @register 解耦数据切分与汇聚协议
# class ActorRolloutWorker(Worker):
#     @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, collect_mode=Collect.DP_COMPUTE_PROTO)
#     def generate_sequences(self, prompts: DataProto) -> DataProto: ...

# 3. 几十行 Python 清晰表达整个 RLHF / GRPO 迭代循环
for step in range(total_steps):
    batch: DataProto = dataloader.next()

    # Step A: 自回归 Rollout（3D-HybridEngine 自动重切分权重至 vLLM/SGLang 布局）
    gen_batch = actor_rollout_wg.generate_sequences(batch)

    # Step B: 计算参考策略对数概率与（可选）奖励模型打分
    ref_log_prob = ref_policy_wg.compute_ref_log_prob(gen_batch)
    rewards      = reward_fn(gen_batch)  # 规则验证器或 RewardModel WorkerGroup

    # Step C: 驱动端轻量计算优势函数（PPO GAE 或 GRPO 组内相对标准化）
    batch = compute_advantage(gen_batch, ref_log_prob, rewards, algo="grpo")

    # Step D: 策略更新（3D-HybridEngine 释放临时推理缓冲，恢复 3D 并行训练）
    actor_metrics = actor_rollout_wg.update_actor(batch)
```

### 2.3 3D-HybridEngine：零冗余原位权重重切分

为彻底解决同置模式下“训练并行布局与推理并行布局不一致”导致的显存冗余与切换开销，HybridFlow 设计了 **3D-HybridEngine**：

1. **零冗余单份权重常驻**：
   Actor 在同一组 GPU 上同时托管训练引擎（如 Megatron-LM $(T_t, P_t, D_t)$）与推理引擎（如 vLLM/SGLang $(T_g, P_g=1, D_g)$），但在训练态时仅保留一份训练切分后的模型权重（每卡占 $2\Psi / (T_t P_t)$，BF16 精度），绝不预先分配独立的推理权重副本。
2. **微数据并行组（Micro-DP Group）划分**：
   设集群共有 $N = T_t \cdot P_t \cdot D_t$ 张 GPU，推理阶段配置满足 $T_g \cdot D_g = N$（通常推理不需要流水线并行即 $P_g = 1$，且满足 $T_g$ 整除 $T_t P_t$）。3D-HybridEngine 将每个训练数据并行副本内的 $T_t \cdot P_t$ 张 GPU 划分为 $T_g$ 个互不相交的**微数据并行组（Micro-DP Groups）**，每个微组包含 GPU 数量为：

   $$m = \frac{T_t \cdot P_t}{T_g}$$

   通过巧妙映射训练期的 TP/PP 维度与推理期的 TP 维度，**同一个微组内 $m$ 张 GPU 上各自持有的训练权重分片，其并集恰好完整拼装出推理引擎所需的某一个 TP 分片（大小为 $2\Psi / T_g$）**，没有任何冗余重叠，也没有任何跨微组数据依赖。
3. **原位轻量级 AllGather 与显存回收流**：
   - **训练 $\to$ 推理切换**：训练步完成后，释放梯度与中间激活显存（并按需将优化器状态卸载至 CPU Host 内存）；随后每个微组内部并行执行一次局部 **NCCL AllGather**，每张 GPU 仅需收集组内其余 $m-1$ 张卡的权重切片即可原位组装出完整的推理 TP 分片：

     $$V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{2\Psi}{T_g}\left(1 - \frac{T_g}{T_t P_t}\right)$$

   - **高并发 Rollout 执行**：相比朴素双副本方案，3D-HybridEngine 为每张卡净释放出 $2\Psi / T_g$ 的 HBM 显存，这些空间全部交给 vLLM/SGLang 的 PagedAttention KV Cache 池，大幅提升并发批大小 $B$。
   - **推理 $\to$ 训练切换**：Rollout 结束后立即销毁临时拼装的推理权重缓冲与 KV Cache，恢复优化器状态，训练分片本就原位驻留，**零通信开销瞬间切回训练态**。

### 2.4 实证评估与 `veRL` 生态影响

在 7B、13B、34B 与 70B 等多种模型规模及 PPO、ReMax、Safe-RLHF 等多种强化学习算法上，HybridFlow 与 DeepSpeed-Chat、Megatron-LM（NeMo-Aligner）及 OpenRLHF 等基线进行了系统评测：

- **端到端吞吐提升**：在各类硬件拓扑与算法配置下实现 **1.53× 至 20.57× 的训练吞吐加速**；
- **重切分极低开销**：即便对于 70B 参数规模的模型，3D-HybridEngine 的单步权重重切分耗时也仅在百毫秒至亚秒级，在数十秒至数分钟的 Rollout 循环中占比不足 1%–2%；
- **工业界开源底座**：HybridFlow 的官方开源实现 **veRL（Volcano Engine Reinforcement Learning）** 已成为推理模型后训练时代（包括大量类 DeepSeek-R1 复现项目）事实上的标准开源框架之一，原生支持对接 vLLM、SGLang、FSDP 与 Megatron-LM。

---

## 3. 必读论文 II：RLHFuse —— 通过两级阶段融合消除长尾与流水线气泡

**论文信息**：*Optimizing RLHF Training for Large Language Models with Stage Fusion*（Yinmin Zhong, Zili Zhang, Bingyang Wu, Shengyu Liu, Yukun Chen, Xin Jin 等；Peking University & ByteDance；`arXiv:2409.13221`）。

### 3.1 问题诊断：块同步执行模型下的两大结构性气泡

尽管 HybridFlow 解决了控制流灵活性与跨引擎显存冗余问题，传统 RLHF 系统的迭代调度仍然遵循粗粒度的**块同步串行阶段模型（Bulk-Synchronous Stage-by-Stage Execution）**：

$$\text{Generation (Rollout)} \;\longrightarrow\; \text{Inference (Ref / RM / Actor-init)} \;\longrightarrow\; \text{Actor Training} \;\longrightarrow\; \text{Critic Training}$$

RLHFuse 团队通过对真实大规模 RLHF 集群的细粒度画像（Profiling），揭示了导致 GPU 有效利用率长期徘徊在低位的两大结构性空泡（Bubbles）：

1. **生成阶段偏斜引发的跨阶段长尾气泡（Inter-Stage Rollout Straggler Bubble）**：
   在一个包含多条并发生成序列的 Rollout 批次中，输出序列长度呈现强烈的**偏斜长尾分布**。大部分样本在较短长度遇到 `<EOS>` 结束，而极少数困难样本或长推理序列会持续解码直到数倍甚至十倍于平均长度的上限。由于阶段间存在全局块同步屏障，**高达 90% 的批槽位（Batch Slots）和数据并行（DP）实例不得不空等最后几条极长拖尾序列完成**，无法提前启动后续的 Reference 策略与 Reward Model 前向推理。
2. **训练阶段分离导致的阶段内流水线气泡（Intra-Stage Pipeline Bubbles）**：
   在标准 PPO 训练中，Actor 与 Critic 是两个参数量庞大的独立 Transformer 模型，在多机部署时各自采用流水线并行（Pipeline Parallelism, PP，如 1F1B 调度）。由于两阶段严格串行隔离，每次迭代必须先后完整支付 Actor 的一次流水线预热/排空（Warm-up / Cool-down）气泡，以及 Critic 的第二次流水线预热/排空气泡，导致大量流水线阶段处于空闲状态。

### 3.2 核心机制 I：跨阶段融合（Fused Inter-Stage Execution）

为了消除长尾拖尾期间的 GPU 闲置，RLHFuse 打破“必须等待整个 Rollout 批次全部生成完毕才能进入推理阶段”的同步限制，将 **Generation 阶段与 Inference 阶段（Reference / Reward 前向计算）拆解为样本级子任务（Sample-Level Subtasks）** 并实施动态融合调度：

1. **实时负载监测与长尾迁移整合（Tail Consolidation & Migration）**：
   调度器持续监控每个 Rollout DP 实例上剩余的活跃生成样本数量与 KV 显存占用。当部分样本已生成完毕且某些 DP 实例的批内有效利用率跌破阈值时，RLHFuse **将残余的少数长尾活跃生成序列及其上下文状态动态迁移整合到少数几个指定 DP 实例上继续解码**。
2. **空闲 GPU 提前切换执行 Reference / Reward 推理**：
   腾空出来的 DP 实例无需等待长尾序列结束，立刻在本地或按需加载 Reference / Reward 模型权重，对**已经完成生成的样本**提前执行前向对数概率计算与奖励打分，从而将原本完全浪费的长尾等待气泡转化为有效的前向推理计算。
3. **长度排序微批流水线（Length-Sorted Micro-Batch Pipelining）**：
   对于进入 Inference 阶段（以及训练前准备阶段）的已完工样本，传统随机组批会使短序列与长序列混排，造成严重的零填充（Padding）计算浪费与 PP 阶段负载失衡。RLHFuse 根据样本实际长度进行排序并组合成长度相近的微批（Length-Sorted Micro-Batches），结合动态调度显著压缩填充开销并拉平各流水线微批的执行时间。

### 3.3 核心机制 II：阶段内融合（Fused Intra-Stage Execution）

针对训练阶段 Actor 与 Critic 分离执行带来的双倍流水线气泡，RLHFuse 将两个模型的训练阶段拆解为**微批级子任务（Micro-Batch Subtasks）**，构建**融合流水线调度（Fused Pipeline Schedule）**：

- **跨模型微批交错填泡**：在一个迭代的训练阶段中，不再等 Actor 的最后一个微批完成 Cool-down 排空才启动 Critic。相反，当 Actor 流水线进入 Cool-down 阶段（前端 PP Stage 开始空闲）时，调度器**立即将 Critic 模型的 Warm-up 微批注入这些空闲的 PP Stage 并行执行**（或者在同置/共卡拓扑下交错调度 Actor 与 Critic 的微批前向/反向任务）。
- **显存与阶段负载均衡（Joint Memory & Compute Balancing）**：交错执行虽然消除了气泡，但可能短暂叠加 Actor 与 Critic 的激活显存峰值。RLHFuse 通过联合规划微批注入节奏与激活重计算/卸载策略，在严格满足单卡 HBM 容量约束的前提下最大化双模型流水线重叠度。

### 3.4 实证收益与后 DeepSeek-R1 时代的架构演进

- **实证结果**：在多种模型规模与真实长尾长度分布的 RLHF 负载测试中，RLHFuse 相比当时最先进的 RLHF 训练系统实现了 **最高 3.7× 的端到端训练吞吐提升**，显著压低了长尾生成等待与流水线空泡比例。
- **在无 Critic GRPO 时代的演进**：随着 DeepSeek-R1 推动行业从 PPO 转向 **无 Critic、无神经 RM 的纯规则验证 GRPO**，RLHFuse 的两项核心技术呈现出分化演进：
  1. 阶段内 Actor + Critic 融合因 Critic 移除而不再直接触发（除非存在多模型蒸馏或复杂 Reward Model）；
  2. **跨阶段融合（Inter-Stage Fusion）的价值反而成倍放大**——在长 CoT GRPO 中，长尾拖尾更加极端（生成上限常达 16K–32K+），空闲 GPU 提前执行已完成样本的 `ref_log_prob`、`old_log_prob` 计算以及耗时漫长的代码沙箱单测，正是掩盖拖尾气泡的关键；同时，这也进一步催生了新一代**部分回放（Partial Rollout）与异步 Off-Policy RL 流水线**（将未在预算内完成的长尾序列暂存并结转至下一代策略继续采样）。

---

## 4. Lecture 17 三篇核心文献系统级对比总览

| 对比维度 | DeepSeek-R1 (`2501.12948`, 选读) | HybridFlow / veRL (`2409.19256`, 必读) | RLHFuse (`2409.13221`, 必读) |
| :--- | :--- | :--- | :--- |
| **核心定位** | 推理大模型 RL 算法范式与负载画像定义者 | 通用灵活、零冗余权重切换的分布式 RLHF/RL 框架 | 消除跨阶段长尾拖尾与阶段内流水线气泡的精细调度器 |
| **解决的核心痛点** | Critic 显存过重、奖励黑客；激发长 CoT 推理涌现 | Single vs Multi-Controller 两难；训练/推理并行布局冲突与权重双份冗余 | Bulk-Synchronous 下的长尾生成空等（可达 90% 闲置）与 Actor/Critic 双倍 PP 气泡 |
| **关键技术机制** | GRPO 组内相对优势（去 Critic）+ 规则可验证奖励 RLVR | 节点间 Single-Controller + 节点内 Multi-Controller；**3D-HybridEngine** 微组 AllGather 原位重切分 | **跨阶段融合**（样本迁移整合 + 提前推理 + 长度排序微批）；**阶段内融合**（Actor/Critic 1F1B 交错填泡） |
| **对推理引擎的依赖** | 极强依赖高吞吐长上下文推理（Rollout 占总耗时 70%–85%+） | 原生以 `WorkerGroup` 封装 vLLM / SGLang，并释放全量节省显存给 KV Cache | 动态迁移长尾生成序列及其 KV 状态，打破生成与推理的块同步屏障 |
| **代表性量化收益** | 移除等规模 Critic 减半训练权重/优化器显存；激发万字长 CoT 推理 | **1.53×–20.57×** 端到端吞吐提升；70B 模型重切分每卡释放 35GB+ HBM | 相比基线 RLHF 系统实现 **最高 3.7×** 端到端训练吞吐提升 |
