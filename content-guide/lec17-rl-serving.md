<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">L17 · DeepSeek-R1 与 RL 负载反转</div>
    GRPO 移除等规模 Critic 网络使训练显存减半；长 CoT 与 $G$ 倍组采样将 **70%–85% 墙钟时间**推向 Memory-Bound 自回归 Rollout。
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">L17 · HybridFlow (veRL) 控制流</div>
    **节点间 Single-Controller + 节点内 Multi-Controller** 分层解耦，几十行 Python 编排 PPO/GRPO，不牺牲 3D 并行 SPMD 性能。
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">L17 · 3D-HybridEngine 原位重切分</div>
    微组 $m = (T_t P_t)/T_g$ 组内 NCCL AllGather 消除双份权重冗余，70B 模型每卡释放 **35 GB HBM** 给 KV Cache，同步仅耗时亚秒级。
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">L17 · RLHFuse 两级阶段融合</div>
    量化并击穿长尾拖尾气泡 $1 - \bar{L}/L_{\max}$：样本级迁移提前执行 Ref/RM + 微批级 Actor/Critic 1F1B 填泡（**3.7×**）。
  </div>
</div>

<div markdown="1" class="intuition-box">
  <div class="box-label">系统第一性原理 · 为什么 RL 后训练本质上是“带权重周期刷新的异构推理服务系统”？</div>
  在预训练（Pretraining）阶段，所有 Token 已知，前向与反向传播本质上是超大序列批量的稠密矩阵乘（GEMM），硬件长期稳定运行在 **Compute-Bound** 区间。而在现代 RL 后训练（RLVR / GRPO）中，系统每轮迭代必须先由 Actor 策略从零自回归解码 $B \times G$ 条长思维链，再做一次前向/反向策略更新。由于**自回归生成是典型的 HBM 带宽受限（Memory-Bound）与长尾偏斜负载**，优化 RL 后训练集群吞吐的核心不再只是提升反向传播 FLOPS，而是解决三大基础设施矛盾：
  1. **引擎异构性**：如何在不浪费显存、不引发跨池空转的前提下，让 **Megatron/FSDP 训练布局** 与 **vLLM/SGLang 推理布局** 共享同一集群 GPU；
  2. **长尾同步气泡**：如何打破块同步 Rollout 屏障下少数超长 CoT 拖尾导致的 $1 - \bar{L}/L_{\max}$ 算力空耗；
  3. **策略一致性边界**：同置同步、融合流水线与异步分离式 Rollout 之间，在显存、带宽、气泡率与 Off-Policy 策略滞后之间的定量帕累托权衡。
</div>

---

## <span class="step-badge">Step 1</span> DeepSeek-R1 与负载结构反转：为什么 Rollout 占据 70%–85% 墙钟时间？

**核心文献**：*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*（`arXiv:2501.12948`）

在传统 PPO RLHF 中，系统需同时维护四个同量级或相近量级的模型状态：**Actor（策略）**、**Critic（价值网络）**、**Reference（冻结参考策略）** 与 **Reward Model（奖励模型）**。DeepSeek-R1-Zero 采用 **RLVR（可验证规则奖励）+ GRPO（Group Relative Policy Optimization）** 彻底改写了计算图与资源瓶颈：

### 1.1 算法去 Critic 化：PPO vs GRPO 显存与算力账本

对参数量为 $\Psi$ 的大模型（BF16 权重占 $2\Psi$，AdamW 优化器混合精度状态占 $12\Psi$、梯度占 $2\Psi$，合计单个可训练模型静态占用约 $16\Psi$）：

| 模型组件 | 传统 PPO 静态显存（BF16 + AdamW） | GRPO (DeepSeek-R1) 静态显存 | 架构变化与系统影响 |
| :--- | :--- | :--- | :--- |
| **Actor（可训练）** | $16\Psi$ | $16\Psi$ | 保留梯度与优化器状态（训练期） |
| **Critic（可训练）** | $16\Psi$ | **$0$（完全移除）** | **静态训练显存立减 50%**，并消除 Critic 反向传播 |
| **Reference（冻结推理）** | $2\Psi$ | $2\Psi$ | 仅需前向推理计算 $\log \pi_{\text{ref}}$ |
| **Reward（打分器）** | $2\Psi$（神经 RM） | **$\approx 0$（CPU 规则沙箱）** | 数学正则匹配 / 代码编译器沙箱，不占 GPU HBM |
| **Rollout 采样放大倍数** | 通常 1 条/Prompt（短回复 200–512 tok） | **$G$ 条/Prompt（典型 $G = 8\text{–}64$，长 CoT 数千–数万 tok）** | **KV Cache 容量与 Decode HBM 带宽成为绝对瓶颈** |

GRPO 通过对同一 Prompt $q$ 采样 $G$ 条输出 $\{o_1, \dots, o_G\}$，以组内标准化回报代替 Critic 价值基线：

$$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\})}$$

### 1.2 算术强度剖析：为何 Rollout 独占 70%–85% 墙钟时间

设每轮 GRPO 包含 $B_p$ 个 Prompt，每个生成 $G$ 条轨迹，平均输出长度 $\bar{L}$（如 $4{,}096$ tokens），总生成 Token 数 $N_{\text{tok}} = B_p \cdot G \cdot \bar{L}$。对比两个核心阶段的硬件执行特征：

1. **Rollout 自回归解码阶段（Memory-Bound）**：
   - **权重与 KV 读取壁垒**：Decode 每步每请求仅产生 1 个 Token，算术强度 $\text{AI}_{\text{decode}} \approx \frac{2 \Psi \cdot b_{\text{eff}}}{2 \Psi + b_{\text{eff}} \cdot \text{KV}_{\text{per-req}}} \ll \text{AI}_{\text{ridge}}$（受限于 H100 的岭点 $\approx 295\text{ FLOPs/Byte}$）。更致命的是，当长 CoT 长度 $\bar{L}$ 达到数万 Token 时，单条轨迹的 KV Cache 体积可达数 GB（例如 70B GQA @ 16K tokens 约 $5\text{ GB}$），严重压低每张 GPU 可同时驻留的并发批大小 $b_{\text{eff}}$，把系统锁死在极低利用率的 HBM 带宽墙内。
   - **长尾同步空转**：同批 $B_p \cdot G$ 条轨迹中只要有一条陷入长达 $L_{\max} = 16\text{K–}32\text{K}$ 的“反思-回溯（Aha Moment）”长思维链，同步等待就会让大量 GPU 在后半程处于低批大小甚至空闲状态。
2. **Policy Update 训练阶段（Compute-Bound）**：
   - Rollout 产出的整条序列 $N_{\text{tok}}$ 在训练阶段是**全序列已知的**，因此计算 `old_log_prob`、`ref_log_prob` 以及 Actor 的前向/反向传播可打包为 Packed Sequence，算术强度高达上千 FLOPs/Byte，直接打满 Tensor Core 峰值算力。
   - 于是呈现 **$3\times$–$6\times$ 的时间剪刀差**：即使训练需要前向 + 反向（约 $3\times$–$4\times$ FLOPs），由于 Decode 的硬件有效算力利用率（MFU）常不足训练阶段的 $1/15\text{–}1/10$，最终导致 **Rollout 耗时稳定占据整个 RL 步墙钟时间的 70%–85%**。

<div class="callout" markdown="1">
  **工程洞察 · GRPO 与 Prefix Cache（RadixAttention）的天然协同红利**：
  在 GRPO 中，同一个 Prompt $q$ 会衍生出 $G$ 条并发 Rollout 轨迹（典型 $G = 16\text{–}64$）。若推理后端（如 **SGLang RadixAttention** 或 **vLLM Automatic Prefix Caching**）支持树状物理 KV 页共享，这 $G$ 条请求只需执行 **1 次 Prompt Prefill**，并且 Prompt 部分的物理 KV 页在 $G$ 条轨迹的整个长 CoT 解码期间实现 **$G$ 倍显存复用**！不仅如此，在训练端支持多分支树状注意力掩码（Tree Attention）时，还可进一步消除同组共享前缀的重复计算。这也是工业界 `veRL + SGLang` 组合在 GRPO 上表现极为优异的底层原因。
</div>

---

## <span class="step-badge">Step 2</span> 量化 Rollout 长尾拖尾气泡：顺序统计量与重尾模型

在同步 On-Policy RL（或块同步 RLHF）中，一个 Rollout 批次包含 $B = B_p \cdot G$ 条独立生成轨迹，长度分别为 $L_1, L_2, \dots, L_B$。在没有阶段融合或异步部分回放的传统框架中，整个批次必须等到**最慢的那一条序列**输出 `<EOS>` 或触及长度上限 $L_{\text{cap}}$ 后，集群才能统一切换至 Reference/训练阶段。

<div markdown="1" class="formula-card">
  <div class="box-label">核心公式推导 · Rollout 长尾拖尾气泡率 $\beta_{\text{bubble}}$ 与分布族对比</div>

  记单批样本平均生成长度为 $\bar{L} = \frac{1}{B}\sum_{i=1}^B L_i$，批内最长序列为 $L_{\max} = \max_{1 \le i \le B} L_i$。假设每步 Decode 周期内各并行槽位本可同速推进（忽略尾端批大小下降引起的单步时延变化，即乐观下界估算），全批占用的槽位-步总容量为 $B \cdot L_{\max}$，而真实有效生成的 Token 槽位-步总数为 $\sum_{i=1}^B L_i = B \cdot \bar{L}$。由此定义**拖尾放大因子 $\mathcal{S}(B)$** 与**Rollout 拖尾气泡率（Straggler Bubble Ratio）**：

  $$\beta_{\text{bubble}} = 1 - \frac{\bar{L}}{L_{\max}} = 1 - \frac{1}{L_{\max}/\bar{L}}, \qquad \mathcal{S}(B) = \frac{\mathbb{E}[L_{\max}]}{\mathbb{E}[L]}$$

  针对三种典型输出长度分布，推导大批量 $B$ 下的期望气泡率：

  1. **均匀分布** $L_i \sim \text{Uniform}(0, L_{\text{cap}})$：
     由连续均匀分布最大值期望 $\mathbb{E}[L_{\max}] = \frac{B}{B+1} L_{\text{cap}}$ 与 $\mathbb{E}[L] = \frac{1}{2} L_{\text{cap}}$：

     $$\mathcal{S}_{\text{Unif}}(B) = \frac{2B}{B+1} \xrightarrow{B \to \infty} 2, \qquad \beta_{\text{bubble}}^{\text{Unif}} = 1 - \frac{B+1}{2B} < 50\%$$

  2. **指数分布** $L_i \sim \text{Exp}(\lambda)$（常见于传统短对话 RLHF）：
     利用顺序统计量的间距无记忆性（$L_{(k)} - L_{(k-1)} \sim \text{Exp}((B - k + 1)\lambda)$），最大值期望为调和级数：

     $$\mathbb{E}[L_{\max}] = \sum_{k=1}^B \frac{1}{(B-k+1)\lambda} = \frac{H_B}{\lambda} \implies \mathcal{S}_{\text{Exp}}(B) = H_B \approx \ln B + \gamma \quad (\gamma \approx 0.5772)$$

     $$\beta_{\text{bubble}}^{\text{Exp}}(B) = 1 - \frac{1}{H_B}$$

  3. **截断帕累托重尾分布** $P(L > x) = (x_{\min}/x)^\alpha$（$\alpha \in (1, 2)$，截断于 $L_{\text{cap}}$，精准刻画长 CoT 反思轨迹）：
     均值有界为 $\mathbb{E}[L] \approx \frac{\alpha}{\alpha-1}x_{\min}$，而极值期望按幂律 $B^{1/\alpha}$ 急剧膨胀，直至撞击截断上限 $L_{\text{cap}}$：

     $$\mathcal{S}_{\text{Pareto}}(B) \approx \min\!\left(\frac{L_{\text{cap}}}{\mathbb{E}[L]},\; \frac{\alpha-1}{\alpha}\,\Gamma\!\left(1 - \frac{1}{\alpha}\right) B^{1/\alpha}\right), \qquad \beta_{\text{bubble}}^{\text{Pareto}} = 1 - \frac{1}{\mathcal{S}_{\text{Pareto}}(B)}$$
</div>

下表展示了在不同批大小 $B$ 下，三类分布的拖尾放大因子与同步屏障气泡率对比（设 $\alpha = 1.5$，$L_{\text{cap}}/\mathbb{E}[L] = 16$）：

| 长度分布类型 | $B = 16$ ($\mathcal{S}$ / 气泡率) | $B = 64$ ($\mathcal{S}$ / 气泡率) | $B = 256$ ($\mathcal{S}$ / 气泡率) | 物理含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Uniform** | $1.88\times$ / **46.9%** | $1.97\times$ / **49.2%** | $1.99\times$ / **49.8%** | 有界薄尾，气泡率收敛不超过 50% |
| **Exponential** | $3.38\times$ / **70.4%** | $4.74\times$ / **78.9%** | $6.12\times$ / **83.7%** | 对数增长，百级并发即浪费约 80% |
| **Truncated Pareto** ($\alpha=1.5$) | $5.67\times$ / **82.4%** | $14.3\times$ / **93.0%** | 触顶 $16.0\times$ / **93.75%** | 极易触发 $L_{\text{cap}}$ 触顶，**超九成集群时间在空等拖尾** |

---

## <span class="step-badge">Step 3</span> HybridFlow (veRL)：混合控制流与 3D-HybridEngine 显存/通信数学

**核心文献**：*HybridFlow: A Flexible and Efficient RLHF Framework*（EuroSys 2025，`arXiv:2409.19256`）

### 3.1 分层混合控制流与 `DataProto` 调度流

HybridFlow 的第一层架构洞见在于：**将“算法数据流编排”与“分布式张量计算”放到两个正交的控制平面**。

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 控制平面 I：Single-Controller Driver (单节点 Python 进程)                  │
│   编写线性算法伪代码：prompts -> generate() -> ref_logprob() -> update()    │
└───────────────┬─────────────────────────────────────────▲───────────────┘
                │ @register(dispatch_mode)                │ collect_mode
                │ 自动按 DP 切片、按 TP/PP 广播 DataProto   │ 仅从 DP 主 Rank 汇聚
┌───────────────▼─────────────────────────────────────────┴───────────────┐
│ 控制平面 II：Multi-Controller WorkerGroup (绑定至 ResourcePool)           │
│                                                                         │
│  [DP Rank 0: TP=4, PP=2]      [DP Rank 1: TP=4, PP=2]      ...          │
│  ┌──────────────────────┐     ┌──────────────────────┐                  │
│  │ 原生 SPMD 高速执行    │     │ 原生 SPMD 高速执行    │  (无中心控制干预) │
│  │ Megatron / FSDP/vLLM │     │ Megatron / FSDP/vLLM │                  │
│  └──────────────────────┘     └──────────────────────┘                  │
└─────────────────────────────────────────────────────────────────────────┘
```

1. **驱动层无感知切分**：Driver 仅操作逻辑张量容器 `DataProto`（包含 `TensorDict` 与非张量元数据），完全不知道底层 Actor 是运行在 FSDP、Megatron-LM 还是 vLLM 之上。
2. **协议解耦（`@register`）**：如果用户将 PPO 改为 GRPO，或将 Actor 与 Critic 从“分池部署”改为“同置共卡”，只需修改 `ResourcePool` 映射配置和驱动端几行 Python 脚本，底层 `WorkerGroup` 的 SPMD 高效内核无需任何重写。

### 3.2 3D-HybridEngine 显存账本与重切分通信公式

为了同时消除“分池部署导致的一半 GPU 闲置”和“朴素同置双副本导致的 HBM 浪费”，HybridFlow 构建了 **3D-HybridEngine**。下面从第一性原理推导其显存节省、Micro-DP 分组逻辑以及不同硬件互联（NVLink vs 跨机 IB vs PCIe）下的同步延迟边界：

<div markdown="1" class="formula-card">
  <div class="box-label">核心推导 · 3D-HybridEngine 显存账本与微组重切分通信瓶颈</div>

  设 Actor 模型参数量为 $\Psi$（BF16 权重总量为 $2\Psi$ 字节），集群共有 $N$ 张 GPU。
  - **训练态并行配置**：Megatron 3D 并行 $(T_t, P_t, D_t)$，满足 $T_t \cdot P_t \cdot D_t = N$。每张 GPU 持有的训练权重分片大小为 $M_{w,\text{train}} = \frac{2\Psi}{T_t P_t}$。
  - **推理态并行配置**：vLLM / SGLang 布局 $(T_g, P_g=1, D_g)$，满足 $T_g \cdot D_g = N$（一般 $P_g = 1$ 消除推理流水线气泡，且 $T_g$ 整除 $T_t P_t$）。每张 GPU 在 Rollout 期间需要的推理权重分片大小为 $M_{w,\text{gen}} = \frac{2\Psi}{T_g}$。

  **1. 跨方案单卡权重冗余与利用率对比**：
  - **独立分池（Disaggregated Separate Pools）**：$N_{\text{train}}$ 卡跑训练，$N_{\text{gen}}$ 卡跑推理。同步 On-Policy 下算力互斥等待，集群理论平均算力利用率受限于 $\frac{\max(T_{\text{train}}, T_{\text{gen}})}{T_{\text{train}} + T_{\text{gen}}} \approx 50\%$，且每次更新必须跨两套卡组广播全量 $2\Psi$ 权重。
  - **朴素同置双副本（Naive Colocated）**：全部 $N$ 张卡常驻训练引擎与推理引擎两份独立权重，每卡额外浪费永久显存：

    $$\Delta M_{\text{dup/GPU}} = \frac{2\Psi}{T_g}$$

  - **3D-HybridEngine（零冗余原位重切分）**：仅常驻训练分片 $M_{w,\text{train}}$。在 Rollout 前，系统先清空训练梯度（$2\Psi/(T_t P_t)$）、前向激活，并按需将优化器状态卸载至 Host CPU 内存（仅留微组重切分临时缓冲），随后拼装推理权重。**相比朴素双副本，每张卡净释放给 KV Cache 的显存为**：

    $$\Delta M_{\text{saved/GPU}} = \frac{2\Psi}{T_g}$$

  **2. 微数据并行组（Micro-DP Group）与 AllGather 通信量**：
  将每个训练模型的 $T_t P_t$ 张卡按推理张量并行度 $T_g$ 等分为 $T_g$ 个**微数据并行组（Micro-DP Groups）**，每组包含 GPU 数为：

  $$m = \frac{T_t \cdot P_t}{T_g}$$

  由于这 $m$ 张卡在训练期持有互不重叠的 PP/TP 层或列/行分片，它们的并集刚好等于推理所需的 1 份 TP 分片（大小为 $2\Psi/T_g$）。因此只需在每个大小为 $m$ 的微组内执行一次局部 **NCCL Ring AllGather**，每张 GPU 接收其余 $m - 1$ 个分片的字节数为：

  $$V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{2\Psi}{T_g}\left(1 - \frac{T_g}{T_t P_t}\right)$$

  **3. 硬件带宽边界：NVLink 机内 vs InfiniBand 跨机 vs PCIe 优化器卸载**：
  设微组局部有效带宽为 $B_{\text{net}}$，单向 AllGather 通信时间下界为 $T_{\text{reshard}} \ge \frac{V_{\text{comm/GPU}}}{B_{\text{net}}}$：
  - 若 $m \le 8$（例如 $T_t P_t = 32, T_g = 4 \implies m = 8$）且通过合理的物理 Rank 重排使微组**全部落入单台 8 卡 NVLink 节点内**，利用 $B_{\text{NVLink}} \approx 450\text{ GB/s}$ 单向有效带宽，70B 模型（$V_{\text{comm}} = 30.625\text{ GB}$）仅需 **$0.07\text{ s}$**！
  - 若微组被迫跨越多个节点（受限于机间 InfiniBand 单卡有效带宽 $B_{\text{IB}} \approx 50\text{ GB/s}$），同规模通信延迟上升约 $9\times$ 至 **$0.61\text{ s}$**。
  - 若集群 HBM 极度紧张而启用优化器状态卸载（Offload），PCIe Gen5 $\times 16$ 单卡理论带宽为 $64\text{ GB/s}$（实测有效约 $45\text{–}50\text{ GB/s}$），搬运 $12\Psi/(T_t P_t D_t)$ 的 ZeRO-1 优化器分片可能成为比 NVLink 权重重切分**更慢的隐藏瓶颈**。
</div>

<div class="callout" markdown="1">
  **工程避坑指南 · 3D-HybridEngine 的三大隐蔽陷阱**：
  1. **拓扑亲和性陷阱（$m \le \text{NVLink Domain}$）**：如果训练阶段使用过高的流水线并行度 $P_t$ 且将同一 PP 组跨越了多个机柜节点，而推理端 $T_g$ 又偏小，会导致微组 $m = (T_t P_t)/T_g > 8$ 并跨越慢速 IB/RoCE 交换机。工程实践中应尽量使 **TP 优先占据机内 NVLink，PP 层级或 Micro-DP 尽量对齐节点边界**，或适当增大 $T_g$ 将 $m$ 压在 8 以内。
  2. **精度不匹配导致的训练发散（FP8 Rollout vs BF16 Train）**：为压榨 Rollout 吞吐，部分团队会在 vLLM/SGLang 推理态将权重在线量化为 FP8，而训练态仍保留 BF16 主权重。由于自回归长 CoT 跨越上万步，FP8 与 BF16 在 Softmax 尾部微小的概率偏差会逐 Token 放大，导致重要性采样比率 $\rho_{i,t} = \pi_{\theta_{\text{BF16}}} / \pi_{\theta_{\text{FP8}}}$ 剧烈抖动甚至触发 PPO-Clip 失效或梯度爆炸。生产级系统常需在计算 `old_log_prob` 时用训练精度重算前向，或引入对数概率漂移监控。
  3. **NCCL Communicator 与显存碎片**：vLLM 的 PagedAttention 会预先探测剩余显存并锁死 KV Pool。3D-HybridEngine 必须在切换周期内精确控制 PyTorch CachingAllocator 的 `empty_cache()` 与虚拟内存释放（如 `CuMemAllocator` / sleep mode），否则碎片化内存会导致 AllGather 临时缓冲与 KV Pool 相互踩踏触发 OOM。
</div>

---

## <span class="step-badge">Step 4</span> 架构全景对比图解：HybridEngine vs RLHFuse vs 分离式异步 Rollout

下面通过硬件级时间线与内存拓扑图，直观对比当前 AI 基础设施演进中的三大主流 RL 架构路线：

```
=====================================================================================
[路线 1] Colocated Single-Pool 3D-HybridEngine (veRL 同步基线)
  物理拓扑：全部 N 张 GPU 共池；训练与推理共享权重内存池（零双副本冗余）
  -----------------------------------------------------------------------------------
  GPU 0..k-1: [Reshard]══[Gen: 短样本完成]───────(空闲等待拖尾)───────[Ref/RM]═[Train]
  GPU k     : [Reshard]══[Gen: 极长 CoT 拖尾序列解码至 L_max ........][Ref/RM]═[Train]
              ▲ 0.1~0.6s           ▲ 同步屏障气泡: β = 1 - L_bar/L_max (可达 80%~93%)
=====================================================================================

[路线 2] RLHFuse 两级阶段融合 (在同置/共池下击穿拖尾与流水线气泡)
  物理拓扑：动态细粒度调度器，拆解样本级 (Inter-Stage) 与微批级 (Intra-Stage) 子任务
  -----------------------------------------------------------------------------------
  (A) 跨阶段融合 (Inter-Stage):
  GPU 0..k-1: [Gen短样完成]──▶ 迁移残余长尾至 GPU k ──▶ [提前执行已完成样本的 Ref/RM 推理!]
  GPU k     : [Gen 长尾样本 + 迁入的长尾序列集中解码 ..............][剩余 Ref/RM]
              └─────────────── 原拖尾空闲窗口被 Ref/RM 有效计算填满 ───────────────┘

  (B) 阶段内融合 (Intra-Stage, PPO 双模型 PP):
  传统分离 1F1B: [Actor Warmup|1F1B|Cooldown] + [Critic Warmup|1F1B|Cooldown] (双倍气泡)
  RLHFuse 融合 : [Actor Warmup|1F1B| Actor Cooldown ◄── 交错注入 Critic Warmup! ──|1F1B|Cool]
=====================================================================================

[路线 3] Disaggregated Async / Partial Rollout (后 DeepSeek-R1 超大规模集群演进)
  物理拓扑：池 A (N_gen 卡专职 vLLM/SGLang 推理) ──[IB/RDMA 权重广播]── 池 B (N_train 卡专职训练)
  -----------------------------------------------------------------------------------
  推理池 A (连续流式): [Seq1 v_t][Seq2 v_t][长尾未完 Seq3 截断保留 KV, 结转至 v_{t+1} 继续解码!]
                          │ (达成目标样本数立即发送至经验池，无需等长尾)
                          ▼
  训练池 B (持续计算): [异步消费完整样本执行 Update v_t -> v_{t+1}] ──(周期 RDMA 异步刷新池 A 权重)──▶
              ▲ 彻底消除同步长尾气泡 (≈0%)，但引入 bounded-staleness Off-Policy 策略滞后!
=====================================================================================
```

三类架构的定量系统指标对照如下：

| 架构维度 | 路线 1：Colocated 3D-HybridEngine (`veRL`) | 路线 2：RLHFuse（Stage Fusion） | 路线 3：Disaggregated Async / Partial Rollout |
| :--- | :--- | :--- | :--- |
| **物理显存冗余** | **极低**（每卡仅 1 份训练权重 + 瞬态切分缓冲） | **中低**（跨阶段重叠期需按需容纳 Ref/RM 权重） | **存在冗余**（推理池与训练池各自常驻独立模型权重） |
| **权重同步机制与开销** | 组内 NVLink/IB 原位 AllGather（0.07s–0.6s），零跨池冗余拷贝 | 同置下复用权重切换；结合样本迁移动态调整角色负载 | 跨节点 RDMA 异步广播 $2\Psi$ 参数（可与训练/推理部分重叠） |
| **Rollout 长尾气泡** | 高（同步屏障下 $\beta = 1 - \bar{L}/L_{\max}$） | **显著压低**（空闲卡提前消化 Ref/RM，配合长度排序微批） | **趋近于 0%**（Partial Rollout 将未完长尾结转下一策略步） |
| **策略同步性（RL 数学特性）** | **严格 On-Policy**（零策略滞后，收敛最稳） | **严格 On-Policy**（仅重排阶段内与跨阶段时序，不改算法语义） | **轻度 Off-Policy**（存在 1–$k$ 步策略滞后 Staleness，依赖 Clip） |
| **典型适用场景** | 中小规模集群（8–512 卡）、对严格 On-Policy 敏感的高难推理训练 | 长尾分布显著且仍包含多个前向/训练阶段（如带 RM/Critic）的 RLHF | 千卡至万卡级超大集群、$L_{\text{cap}} \ge 32\text{K}$ 极重尾 RLVR 连续生产训练 |

---

## <span class="step-badge">Step 5</span> 研讨课深度推导与自测思考题

{% details 思考题 1：3D-HybridEngine 显存释放、KV Cache 扩容与 NVLink vs IB 重切分延迟定量测算 %}
**题目**：
在 $N = 64$ 张 H100-80GB GPU（机内 8 卡 NVLink 单向有效带宽 $B_{\text{NVLink}} = 450\text{ GB/s}$；跨机 InfiniBand 单卡有效带宽 $B_{\text{IB}} = 50\text{ GB/s}$）上运行 70B 模型（BF16 参数权重 $2\Psi = 140\text{ GB}$，GQA 配置下每 Token 全模型 BF16 KV Cache 约为 $320\text{ KB/token}$）的同步 GRPO 训练。
Actor 训练采用 Megatron 3D 并行 $(T_t = 8, P_t = 4, D_t = 2)$，Rollout 推理采用 vLLM $(T_g = 4, P_g = 1, D_g = 16)$。
1. 分别计算训练态与推理态下，单张 GPU 必须持有的模型权重体积。
2. 相比“朴素同置双副本”架构，3D-HybridEngine 每卡净节省多少 HBM 显存？这部分显存可为全集群额外容纳多少个 KV Cache Tokens？
3. 计算从训练态切换至推理态时的微数据并行组大小 $m$ 与单卡通信量 $V_{\text{comm/GPU}}$。若通过拓扑重排使同一微组严格落入单台 8 卡节点内（走 NVLink）与不加优化跨越不同节点（受限于 IB），两者的权重重切分通信延迟分别是多少？

**深度解析**：
1. **单卡模型权重体积**：
   - 训练态模型并行总度数为 $T_t \cdot P_t = 8 \times 4 = 32$，因此每卡持有的训练权重分片为：

     $$M_{w,\text{train}} = \frac{140\text{ GB}}{32} = 4.375\text{ GB}$$

   - 推理态模型并行总度数为 $T_g \cdot P_g = 4 \times 1 = 4$，因此每卡在 Rollout 时需持有：

     $$M_{w,\text{gen}} = \frac{140\text{ GB}}{4} = 35\text{ GB}$$

2. **显存节省与 KV Cache 扩容上限**：
   - 朴素同置双副本需常驻训练与推理两份引擎权重，而 3D-HybridEngine 在推理前销毁梯度/激活并原位拼装推理分片，每张 GPU 净释放冗余权重显存：

     $$\Delta M_{\text{saved/GPU}} = \frac{2\Psi}{T_g} = 35\text{ GB}$$

   - 在 $T_g = 4$ 的张量并行切分下，单个 Token 的 KV Cache 均摊到每张卡为 $320\text{ KB} / 4 = 80\text{ KB/token}$。单卡多出的 $35\text{ GB}$ HBM 可额外容纳：

     $$\frac{35 \times 1024^2\text{ KB}}{80\text{ KB/token}} = 458{,}752\text{ tokens/GPU}$$

   - 整个集群共 $D_g = 16$ 个 Rollout DP 副本（每副本 4 卡共分摊同一组请求的 KV），全集群总计额外扩容了 $16 \times 458{,}752 \approx 7.34 \times 10^6$（约 **734 万 Tokens**）的 KV 缓存空间，直接支撑大批量长 CoT 并发解码而不发生显存换出（Swap/Preemption）。
3. **微组重切分通信量与拓扑延迟对比**：
   - 微组大小：

     $$m = \frac{T_t \cdot P_t}{T_g} = \frac{8 \times 4}{4} = 8$$

   - 单卡 AllGather 接收字节数：

     $$V_{\text{comm/GPU}} = \frac{m - 1}{m} \cdot \frac{2\Psi}{T_g} = \frac{7}{8} \times 35\text{ GB} = 30.625\text{ GB}$$

   - **场景 A（拓扑对齐，微组全部位于单机 8 卡 NVLink 内）**：

     $$T_{\text{NVLink}} \approx \frac{30.625\text{ GB}}{450\text{ GB/s}} \approx 0.068\text{ s}\text{（68 毫秒）}$$

   - **场景 B（跨机拓扑未对齐，微组跨越不同节点受限于 IB）**：

     $$T_{\text{IB}} \approx \frac{30.625\text{ GB}}{50\text{ GB/s}} \approx 0.6125\text{ s}\text{（612.5 毫秒）}$$

   - **工程结论**：只要通过合理的 Rank 映射让 $m \le 8$ 的微组绑定在单机 NVLink 域内，70B 模型每次权重重切分仅耗时 **68 毫秒**——即便在 60 秒的 Rollout 循环中，通信占比也仅为 **0.11%**，几乎完全零开销！
{% enddetails %}

{% details 思考题 2：Rollout 长尾拖尾气泡 $1 - \bar{L}/L_{\max}$ 与 RLHFuse 跨阶段融合 / KV 迁移收益边界分析 %}
**题目**：
某同步 RL 迭代的 Rollout 批大小共包含 $B = 128$ 条生成序列（分配在 $D_g = 16$ 个 DP 实例上，每实例初始并发 8 条），最大截断长度为 $L_{\text{cap}} = 16{,}384$ tokens。
1. 若输出长度服从均值 $\bar{L} = 1{,}024$ 的重尾分布，其中 95% 的样本平均长度仅 $600$ tokens，而 5% 的极难推理样本会触及或接近截断上限 $L_{\text{cap}} = 16{,}384$ tokens。计算至少有一条样本触顶 $L_{\text{cap}}$ 的概率 $P(L_{\max} = L_{\text{cap}})$，以及同步屏障下的 Rollout 拖尾气泡率 $\beta_{\text{bubble}}$。
2. 假设所有生成完毕后，原本的 Reference + Reward Model 前向推理需要消耗 $T_{\text{inf}} = 18\text{ s}$，而整个 Rollout 阶段的墙钟耗时为 $T_{\text{gen}} = 100\text{ s}$。如果 RLHFuse 采用跨阶段融合（在检测到大量 DP 实例空闲后，将最后剩余的少量长尾生成序列迁移合并至 2 个 DP 实例，并立即释放其余 14 个 DP 实例提前处理已完成样本的 Ref/RM 推理），不计迁移开销时“生成 + 推理”联合阶段的理论最大加速比是多少？
3. RLHFuse 将 1 条长达 $L_{\text{cur}} = 8{,}192$ tokens 的长尾序列从空闲 DP 节点迁移至目标 DP 节点继续解码（模型为 70B GQA，$320\text{ KB/token}$，跨机 IB 带宽 $50\text{ GB/s}$）。计算迁移该序列完整 KV Cache 所需时间，并与直接继续留在原 DP 节点占用一个独立 DP 槽位相比，说明何时迁移划算。

**深度解析**：
1. **触顶概率与拖尾气泡率**：
   - 128 条独立轨迹全部避开 5% 极长尾的概率为 $(1 - 0.05)^{128} = 0.95^{128} \approx 0.00141$，因此至少一条触顶的概率为：

     $$P(L_{\max} = L_{\text{cap}}) = 1 - 0.95^{128} \approx 99.86\%$$

   - 由于几乎必然出现 $L_{\max} = 16{,}384$，同步 Rollout 气泡率高达：

     $$\beta_{\text{bubble}} = 1 - \frac{\bar{L}}{L_{\max}} = 1 - \frac{1{,}024}{16{,}384} = 1 - \frac{1}{16} = 93.75\%$$

2. **RLHFuse 跨阶段融合的理论加速比**：
   - **传统块同步总耗时**：$T_{\text{sync}} = T_{\text{gen}} + T_{\text{inf}} = 100 + 18 = 118\text{ s}$。
   - **RLHFuse 跨阶段融合**：在 $100\text{ s}$ 的生成窗口中，有效生成折算满载计算时间仅约 $(1 - 0.9375) \times 100 = 6.25\text{ s}$，其余 $93.75\text{ s}$ 的全局算力空闲槽位足够提前容纳 $18\text{ s}$ 的 Ref/RM 推理任务。只要最后少数拖尾样本自身的 Ref/RM（约占 $18/16 \approx 1.1\text{ s}$）在长尾结束瞬间快速收尾，整个联合耗时被压缩至 $T_{\text{fused}} \approx 100 + 1.1 = 101.1\text{ s}$。
   - 当 Reference/Reward 本身规模更大或包含多个模型（如经典 PPO 含 Ref + RM + Actor-init，若 $T_{\text{inf}} = 60\text{ s}$），则传统耗时 $160\text{ s}$ 可压至 $\approx 103.75\text{ s}$，联合加速比达 $160 / 103.75 \approx 1.54\times$（再叠加阶段内 Actor/Critic 1F1B 融合与长度排序微批，整体可达论文报告的最高 **3.7×**）。
3. **长尾样本 KV Cache 迁移开销与收益边界**：
   - 该序列已生成的 $8{,}192$ tokens 对应的 KV Cache 体积为：

     $$M_{\text{KV}} = 8{,}192 \times 320\text{ KB} = 2{,}621{,}440\text{ KB} = 2.5\text{ GB}$$

   - 在 $T_g = 4$ 与单卡 $50\text{ GB/s}$ IB 下（等效 4 条链路并行点对点发送或按 $0.625\text{ GB/card}$），迁移耗时仅为：

     $$t_{\text{migrate}} = \frac{2.5\text{ GB}}{4 \times 50\text{ GB/s}} = 0.0125\text{ s}\text{（12.5 毫秒）}$$

   - **决策边界**：仅需花费 **12.5 毫秒** 迁移 KV 状态（也可采用异步流水线传输或先传后切），就能让源 DP 实例上的 4 张 H100 提前数秒至数十秒释放出来去服务 Ref/RM 推理或新一轮请求。因此只要预期剩余解码时间 $t_{\text{rem}} \gg t_{\text{migrate}}$（几十毫秒以上），迁移长尾 KV 整合到少数 DP 实例就远比整组 GPU 陪跑空等划算得多。
{% enddetails %}

{% details 思考题 3：从同步 Colocated HybridEngine 到异步 Disaggregated Partial Rollout —— On-Policy 一致性与吞吐权衡 %}
**题目**：
在思考题 2 的极限场景中（$\beta_{\text{bubble}} = 93.75\%$，且在无 Critic、无神经 RM 的 DeepSeek-R1 式 GRPO 中仅剩短暂的 `ref_log_prob` 计算），即使 RLHFuse 将 `ref_log_prob` 全部重叠进长尾空窗，由于 $T_{\text{inf}} \ll T_{\text{idle}}$，集群依然有超过 **70%** 的算力浪费在等待那几条 $16\text{K}$ 长度的极端拖尾上。
1. 为什么 RLHFuse 的纯粹“同步跨阶段融合”无法消除上述剩余的 70% 空泡？
2. 解释 **异步分离式部分回放（Disaggregated Async + Partial Rollout）** 如何打破这一瓶颈，以及它在系统层面引入了哪两项新代价？
3. 在什么集群规模与任务特征下，应坚持 **Colocated 3D-HybridEngine**；何时应转向 **Disaggregated Partial Rollout**？

**深度解析**：
1. **同步融合的天花板**：
   RLHFuse 的跨阶段融合本质是**用下一阶段（Ref/RM）的任务填补本阶段（Rollout）的空闲气泡**。当 GRPO 移除 Critic 和神经 RM 后，下一步（Ref 前向）与训练步（Compute-Bound）的耗时总和往往只有 Rollout 耗时的 15%–25%。这意味着待重叠的“有效工作量”本身远远小于长达 90% 的“拖尾空闲容量”（$T_{\text{inf}} \ll T_{\text{idle}}$），因此在严格同步 On-Policy 屏障下，气泡不可能被完全消除。
2. **Disaggregated Partial Rollout 破局机制与新代价**：
   - **破局机制**：将集群划分为推理池与训练池。推理池持续不断生成轨迹；一旦本轮已收集够 $B_{\text{target}}$ 条完整轨迹（或到达预设时间墙），立刻将未完成的长尾序列**截断挂起并保留其已生成前缀（Partial Rollout）**，先将已完工轨迹送入训练池更新为 $\pi_{\theta_{t+1}}$；随后推理池异步刷新权重，直接从挂起前缀继续生成这些长尾序列的后半段（仅需以新策略重算前缀 `log_prob` 并按版本分段做 Importance Sampling 修正）。由于长尾序列不再阻塞当前训练步，Rollout 有效利用率可拉升至 **95%+**。
   - **两项新代价**：
     1. **策略滞后（Policy Staleness / Off-Policy 偏差）**：单条跨步续写轨迹的前半段由 $\pi_{\theta_t}$ 生成，后半段由 $\pi_{\theta_{t+1}}$ 生成，可能增大重要性采样比率的方差；若滞后步数 $k$ 过大，PPO/GRPO 裁剪机制（Clip）会大量丢弃偏离过远的 Token 梯度，降低样本效率（Sample Efficiency）。
     2. **分池资源静默与跨池带宽**：推理池与训练池各自常驻模型权重，失去 3D-HybridEngine 零冗余共享 HBM 的优势，且两池配比 $N_{\text{gen}} : N_{\text{train}}$ 若不能精准匹配长 CoT 长度变化，仍会出现某一池短暂背压排队。
3. **架构选型准则**：
   - **优先选择 Colocated 3D-HybridEngine（veRL 同步模式）**：中小规模集群（8–256 卡）、显存极其受限（如单机/少机跑 70B+ 模型需要 3D-HybridEngine 挤出最大 KV 空间）、或对严格 On-Policy 收敛精度极度敏感的算法研究阶段。
   - **优先选择 Disaggregated Async + Partial Rollout**：千卡级以上超大集群、最大生成长度 $L_{\text{cap}} \ge 32\text{K}$ 导致同步气泡长期超过 70%、且模型训练容忍 $\le 1\text{–}2$ 步有界策略滞后（Bounded Staleness）的工业级规模化后训练流水线。
{% enddetails %}
