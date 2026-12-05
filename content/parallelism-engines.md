---
title: L2–L3 & L8：推理并行策略与现代服务引擎架构
---

大规模语言模型（LLM）推理系统的性能上限由两个紧耦合的层面共同决定：**跨设备并行策略**（决定算力利用、HBM 带宽聚合与集合通信开销）以及**单节点服务引擎的内存与运行时抽象**（决定有效并发批大小、前缀计算复用与调度开销）。本章对应 Stanford CS349D Spring 2026 的 **Lecture 2（Parallelism）**、**Lecture 3（Serving Engines）** 以及 **Lecture 8（Ying Sheng / RadixArk Guest Lecture）**，系统解剖从静态图自动并行、推理帕累托前沿、运行时动态切换并行，到操作系统级 KV 分页与前缀树协同运行时的完整演进脉络，并直接映射至 **CS349D-MiniEngine** 的 Milestone 2 与 Milestone 3 源码实现。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L2 · 并行搜索与帕累托前沿</div>
    <p>FlexFlow 的 SOAP 四维空间与执行模拟器；Google TPU 团队对 PaLM 540B 多维切分与延迟–MFU 帕累托前沿的屋顶线建模。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L2 Optional · 弹性与动态并行</div>
    <p>Alpa 两层编译优化、LoongServe 弹性序列并行（ESP），以及 Snowflake Arctic Shift Parallelism 在 TP 与 Ulysses SP 间的零重排动态切换。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L3 · KV 显存虚拟化引擎</div>
    <p>PagedAttention / vLLM 引入虚拟页表与写时复制（CoW），将 KV Cache 碎片率从 60%–80% 压低至 4% 以下。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L3 & L8 · 前缀树与生产演进</div>
    <p>SGLang 的前端 DSL、RadixAttention 与压缩 FSM，及 RadixArk 零开销 CPU 调度器、DP Attention + EP 生产架构。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 从算子图并行到推理帕累托前沿（Lecture 2）

在大规模 Transformer 推理中，Prefill 阶段表现为**计算密集型（compute-bound）**，而自回归 Decode 阶段每步仅处理每个请求的单个新 Token，表现为典型的**显存带宽受限型（memory-bandwidth-bound）**。这一物理特性使推理并行策略的设计目标与训练截然不同：训练追求固定大 Batch 下的最高集群吞吐，而推理必须在严格的 **TTFT（Time-to-First-Token）** 与 **TPOT（Time-per-Output-Token）** SLA 约束下，动态权衡单请求延迟与集群 Goodput。

### 1.1 FlexFlow：SOAP 搜索空间与快速执行模拟器

**核心文献**：Zhihao Jia, Matei Zaharia, Alex Aiken, *Beyond Data and Model Parallelism for Deep Neural Networks* (arXiv:`1807.05358`, SysML 2019).

- **核心瓶颈**：早期分布式深度学习框架将并行策略二分为纯数据并行（DP）或人工规则切分的模型并行（MP）。对于拓扑异构的算子图（如卷积、嵌入表、多头注意力、全连接层并存）与多级互联集群（NVLink + PCIe + InfiniBand），全局单一策略往往在部分算子上产生过重的参数同步通信，或在另一些算子上造成算力严重闲置。
- **系统架构与关键机制**：
  1. **SOAP 并行搜索空间**：FlexFlow 将单个算子 $o_i$ 的切分形式化为四个正交维度——**Sample（样本/批维度）**、**Operator（算子级/流水线与分支并行）**、**Attribute（激活特征的空间/序列/通道维度）** 以及 **Parameter（权重参数维度）**。通过允许计算图中每个算子独立选择 SOAP 配置并在算子边界自动插入重切分通信（Resharding），将手工 DP/MP 统一为超集中的特例。
  2. **高速执行模拟器（Execution Simulator）**：针对 SOAP 组合空间爆炸、无法在真实集群逐一编译实测的问题，FlexFlow 构建了基于离散事件的图执行模拟器。模拟器对每个算子仅做一次硬件实测 Profile，结合互联拓扑的带宽–延迟模型预测任意并行策略的端到端迭代耗时，速度比实机评估快**三个数量级（$1000\times$）**。
  3. **引导式随机搜索（MCMC）**：基于模拟器进行马尔可夫链蒙特卡洛搜索，每次局部扰动单个算子的并行配置，通过增量更新任务依赖图（Delta Simulation）快速计算新代价。

<div markdown="1" class="formula-card">
<div class="box-label">数学模型 · FlexFlow 任务图关键路径与 MCMC 接受准则</div>

给定算子计算图 $G=(V,E)$ 与并行策略 $\mathcal{P}$，模拟器将其展开为设备级任务有向无环图 $G_{\mathcal{P}}=(V_{\mathcal{P}}, E_{\mathcal{P}})$。每个任务节点 $u$ 的完成时间满足关键路径递推：

$$T_{\text{end}}(u) = t_{\text{exec}}(u) + \max_{(v,u)\in E_{\mathcal{P}}} \Big(T_{\text{end}}(v) + t_{\text{comm}}(v \to u)\Big)$$

全局执行耗时为 $T(\mathcal{P}) = \max_{u \in V_{\mathcal{P}}} T_{\text{end}}(u)$。在 MCMC 搜索中，从当前策略 $\mathcal{P}$ 扰动生成候选策略 $\mathcal{P}'$ 的 Metropolis-Hastings 接受概率为：

$$P_{\text{accept}}(\mathcal{P} \to \mathcal{P}') = \min\!\left(1,\;\exp\!\Big(\beta \cdot \big(T(\mathcal{P}) - T(\mathcal{P}')\big)\Big)\right)$$

其中 $\beta > 0$ 为退火逆温参数：若 $\mathcal{P}'$ 更快则必然接受，若更慢则以指数衰减概率接受以跳出局部最优。
</div>

- **实证收益与推理局限性**：在 6 个真实 DNN 基准与两套 GPU 集群上，FlexFlow 即使计入搜索耗时，仍比主流基准取得最高 **$3.8\times$ 的训练吞吐提升**并显著改善强扩展性。然而站在现代 LLM 推理视角，FlexFlow 存在本质局限：（1）假设静态计算图与固定张量形状，无法表达自回归 Decode 的动态变长序列与持续批处理；（2）未建模有状态的 **KV Cache 显存驻留与跨步复用**；（3）优化目标为单迭代训练吞吐，缺乏面向 TTFT/TPOT 双指标的延迟约束建模。

<div markdown="1" class="intuition-box">
<div class="box-label">Seminar 批判性讨论 · FlexFlow</div>
1. FlexFlow 的模拟器假设算子执行时间与通信时间可叠加解耦，在现代 GPU 极度依赖细粒度计算–通信重叠（如 Hopper TMA / Warp Specialization）与 L2 Cache 争抢时，这种离线 Profile 模型的预测误差边界在哪里？
2. 如果将 SOAP 扩展到包含 KV Cache 的推理图，为何不能简单对 Prefill 和 Decode 求解同一张静态并行计划？（这直接引出后文 Arctic Shift Parallelism 与 Lecture 6 的 PD 分离。）
</div>

---

### 1.2 Efficiently Scaling Transformer Inference：多维切分与帕累托前沿

**核心文献**：Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury (Google Research), *Efficiently Scaling Transformer Inference* (arXiv:`2211.05102`, MLSys 2023).

- **核心瓶颈**：将 500B+ 参数规模的稠密 Transformer（如 PaLM 540B）部署于低延迟交互场景并支持 2048+ 长上下文时，面临三重刚性约束：（1）单芯片 HBM 无法容纳模型权重与大并发 KV Cache；（2）小 Batch Decode 的算术强度极低，执行时间被权重与 KV 的 HBM 读取带宽彻底锁死；（3）盲目增加张量并行度虽可聚合更多 HBM 带宽，却会引入随芯片数增长的跨片集合通信开销与激活重同步延迟。
- **系统架构与关键机制**：
  1. **TPU v4 多维切分解析模型**：系统刻画 **1D 权重平稳切分（Weight-Stationary TP）**、**2D 权重与激活联合切分**（在 TPU 2D/3D Torus 网格的 $X, Y, Z$ 轴上分别切分模型权重 $W_{XY}$ 与激活 $A_{XZ}$，缩短集合通信环路半径）以及**流水线并行（PP）**在不同批大小与序列长度下的通信/访存代价。
  2. **多查询注意力（Multi-Query Attention, MQA）的硬件级红利**：所有 Query 头共享单个 Key/Value 头，使 KV Cache 的显存占用与 Decode 阶段读取量降低 $H_q\times$（如 $48\times$–$64\times$）。配合合理的并行切分，MQA 使系统在相同显存预算下支持高达 **$32\times$ 的上下文长度扩展**，并显著提高 Decode 批大小上限。
  3. **底层系统协同优化**：结合 **INT8 权重量化**（直接将权重 HBM 读取量减半）、权衡 AllGather 权重 vs AllGather 激活的通信形态，以及将集合通信与矩阵计算重叠执行。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 1 · Decode 阶段 TP vs DP 的延迟–吞吐（MFU）帕累托前沿</div>

设模型总参数量为 $P$（权重精度 $b_w$ 字节，BF16 为 $2$，INT8 为 $1$），层数为 $L$，隐藏维为 $d$，激活精度为 $b_a$ 字节，单 Token 的全层 KV Cache 体积为 $c_{\text{kv}} = 2 L H_{\text{kv}} d_h b_{\text{kv}}$。集群共有 $N$ 张芯片，组织为 $D$ 个数据并行副本、每副本采用 $T$ 路张量并行（$N = D \cdot T$）。单芯片峰值算力为 $F_{\text{chip}}$，HBM 带宽为 $B_{\text{HBM}}$，芯片间互联单向带宽为 $B_{\text{ICI}}$。

设每个 DP 副本当前并发的 Decode 批大小为 $b$（总批大小 $B = D \cdot b$），请求平均上下文长度为 $S$。在 $T \le H_{\text{kv}}$（无 KV 头冗余复制）条件下，单个 Decode 步在单卡上的四项时间分量为：

$$t_{\text{weight}}(T) = \frac{P \cdot b_w}{T \cdot B_{\text{HBM}}}, \qquad t_{\text{kv}}(b, T) = \frac{b \cdot S \cdot c_{\text{kv}}}{T \cdot B_{\text{HBM}}}, \qquad t_{\text{comp}}(b, T) = \frac{2 P \cdot b}{T \cdot F_{\text{chip}}}$$

每层 Attention 输出与 FFN 输出各执行一次 AllReduce（Ring 模型下每卡收发量为 $2\frac{T-1}{T} b d b_a$），$L$ 层累计通信耗时为：

$$t_{\text{comm}}(b, T) = 2 L \left(\alpha(T) + \frac{2(T-1)}{T} \cdot \frac{b \cdot d \cdot b_a}{B_{\text{ICI}}}\right)$$

其中 $\alpha(T)$ 为单次集合通信的同步启动延迟（随 $T$ 递增）。假设计算与 HBM 访存可通过双缓冲取大值、通信未完全掩盖，单步 Decode 延迟（TPOT）为：

$$t_{\text{step}}(b, T) \approx \max\!\Big(t_{\text{comp}}(b, T),\; t_{\text{weight}}(T) + t_{\text{kv}}(b, T)\Big) + t_{\text{comm}}(b, T)$$

令 $t_{\text{comp}} = t_{\text{weight}} + t_{\text{kv}}$，解得进入计算受限区的**屋顶线临界批大小** $b^*$（当 $S$ 较小时忽略 KV 项）：

$$b^* = \frac{P \cdot b_w}{\frac{2 P B_{\text{HBM}}}{F_{\text{chip}}} - S \cdot c_{\text{kv}}} \;\xrightarrow{\,S \cdot c_{\text{kv}} \ll \text{weight}\,}\; b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}}$$

由此得到集群总生成吞吐与**模型算力利用率（MFU）**：

$$\text{Throughput}(b, T) = \frac{D \cdot b}{t_{\text{step}}(b, T)} = \frac{N \cdot b}{T \cdot t_{\text{step}}(b, T)}, \qquad \text{MFU}(b, T) = \frac{2 P \cdot \text{Throughput}(b, T)}{N \cdot F_{\text{chip}}}$$

**帕累托前沿的物理含义**：
- **低延迟区（小 $b \ll b^*$）**：$t_{\text{weight}}(T)$ 主导，增大 $T$（提高 TP、减少 DP）线性聚合 $T \cdot B_{\text{HBM}}$ 带宽，直接压低单请求 TPOT；直到 $t_{\text{comm}}(b, T)$ 中的 $\alpha(T)$ 与带宽项抵消收益，延迟触底。
- **高吞吐 / 高 MFU 区（大 $b \ge b^*$）**：$t_{\text{comp}}$ 与 $t_{\text{comm}}$ 主导，增大 $T$ 不仅无法缩短计算–访存比，反而使每步额外承担 $t_{\text{comm}}(b, T)$ 通信惩罚，拉低 MFU。此时应**压缩 $T$ 至刚好放下模型与 KV 的最小值，将剩余芯片转为 DP（增大 $D$）**，以零跨副本通信换取集群 MFU 最大化。
</div>

- **实证成果与工程权衡**：在 TPU v4 上运行 **PaLM 540B**（上下文长度 2048），Pope 等人确立了超越 FasterTransformer 的全新延迟–MFU 帕累托前沿：在低 Batch 延迟优先模式下（配合 INT8 权重量化）实现 **29 ms/token** 的生成延迟；在大 Batch Prefill 处理模式下达到 **76% MFU**。其核心权衡在于：（1）2D 切分的低通信开销高度依赖 TPU 3D Torus 均匀高带宽 ICI 互联，迁移到节点内 NVLink（900 GB/s）与节点间 InfiniBand（50–100 GB/s）悬殊的 GPU 集群时，必须重新约束跨节点通信；（2）MQA 虽最大化推理效率，但需要在预训练阶段固化架构，现代开源模型普遍折中采用 **GQA（Grouped-Query Attention）** 或 **MLA（Multi-Head Latent Attention）**。

<div markdown="1" class="intuition-box">
<div class="box-label">Seminar 批判性讨论 · Scaling Transformer Inference</div>
1. 上述解析模型中，若上下文长度 $S$ 增长到 $128\text{K}$ 甚至 $1\text{M}$ Token，使得 $S \cdot c_{\text{kv}} \ge \frac{2 P B_{\text{HBM}}}{F_{\text{chip}}}$，临界批大小公式的分母变为非正数——这在物理上意味着什么？（无论 Batch 多大，Attention KV 读取都将系统永久锁定在 HBM 带宽受限区，这也是 GQA、MLA 与 Helix 并行诞生的根源。）
2. 当 $T > H_{\text{kv}}$ 时，传统 TP 必须复制 KV 头，导致 $t_{\text{kv}}(b, T)$ 不再随 $T$ 下降。如何打破这一限制？（参见下节 Sequence Parallelism 与 Lecture 12 的 Helix Parallelism。）
</div>

---

### 1.3 选读论文前沿综览：Alpa、LoongServe 与 Arctic Shift Parallelism

Lecture 2 的三篇 Optional 论文沿着“编译器自动切分 → 变长弹性切分 → 运行时流量自适应切换”三条主线，精准补齐了静态 TP/DP 的工程短板：

| 论文与出处 | 核心机制 | 解决的关键痛点 | 关键系统收益与定位 |
| :--- | :--- | :--- | :--- |
| **Alpa**<br>(Zheng et al., OSDI 2022, `2201.12023`) | 将并行空间解耦为**算子内（Intra-op）ILP** 与**算子间（Inter-op）DP** 两层编译优化 | FlexFlow 扁平搜索空间在百亿参数与多级集群上难收敛；手工 3D 并行无法泛化到异构模型（MoE 等） | 自动生成媲美甚至超越手工 Megatron-LM 的执行计划，确立了现代分层并行编译器范式 |
| **LoongServe**<br>(Wu et al., SOSP 2024) | **弹性序列并行（Elastic Sequence Parallelism, ESP）** | 长短混合请求导致静态 SP/TP 在短请求上通信过载、在长请求上 KV 显存失衡，且 Prefill 与 Decode 最优并行度迥异 | 按请求长度与所处阶段（Prefill/Decode）动态调整 SP 并行度，消除长上下文集群的 GPU 闲置与 KV 倾斜 |
| **Arctic Inference**<br>(Rajbhandari et al., `2507.11830`, 2025) | **Shift Parallelism**：运行时在 **TP** 与 **Arctic Ulysses SP** 间动态切换 + Speculative Decoding + SwiftKV | 企业级实时流量峰谷剧烈，静态部署必须在“低并发延迟优化（TP）”与“高并发/长输入吞吐优化（SP/DP）”间二选一 | 作为开源 vLLM 插件部署于 Snowflake Cortex AI，实现最高 **$3.4\times$ 请求完成加速**、**$1.75\times$ 生成加速**与 **$1.6\text{M}$ tok/s/GPU** 嵌入吞吐 |

**Arctic Shift Parallelism 的精髓在于解决“切换时的 KV Cache 布局兼容性”**。传统观点认为：Prefill 用序列并行（SP）切分上下文、Decode 用张量并行（TP）切分权重，两者切换需要昂贵的跨卡 KV 重排通信。但 **Arctic Ulysses SP** 观察到：只要并行度 $P \le H_{\text{kv}}$，Ulysses 在执行 Attention 前通过 All-to-All 将激活从序列维切分转置为**注意力头维切分**，每张 GPU 恰好计算并本地保存 $H_{\text{kv}}/P$ 个 KV 头——这与 $P$ 路 TP 的 KV Cache 显存布局**完全一致**！因此系统可以在不同批次之间以零 KV 迁移代价，根据瞬时并发度与输入长度无缝切换执行模式。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 2 · Ulysses SP (All-to-All) vs TP (AllReduce) 单层通信量精确对比</div>

设某 Prefill 步总计处理 $B_{\text{tok}} = b \cdot S$ 个 Token，隐藏维度 $d = H_q d_h$，KV 头数为 $H_{\text{kv}}$，激活字节宽度为 $b_a$，并行设备数为 $P$（假设 $P \le H_{\text{kv}}$）。

1. **张量并行（TP=$P$）单层通信量**：每层在 Attention 投影 $W_O$ 后和 FFN 下投影 $W_{\text{down}}$ 后各做一次 AllReduce。在带宽最优的 Ring AllReduce 下，单卡收发总字节数为张量体积的 $2\frac{P-1}{P}$ 倍：

$$V_{\text{TP}}^{\text{layer}} = 2 \times 2\,\frac{P-1}{P}\,(B_{\text{tok}} \cdot d \cdot b_a) = 4\,\frac{P-1}{P}\,B_{\text{tok}} d b_a$$

注意：当 $P$ 增大时，$\frac{P-1}{P} \to 1$，**单卡通信量并不随 $P$ 减小**，长序列 Prefill 迅速受制于跨卡互联带宽。

2. **Ulysses 序列并行（SP=$P$）单层通信量**：输入序列沿 Token 维均分至 $P$ 张卡（每卡 $B_{\text{tok}}/P$ 个 Token）。$QKV$ 线性投影与整个 FFN 层权重完整保留（或配合 ZeRO/DP 策略），**无 FFN AllReduce**。仅在 Attention 前后执行 All-to-All，实现“序列切分 $\leftrightarrow$ 头切分”转置：
   - Attention 前：将每卡局部 $Q$（体积 $\frac{B_{\text{tok}} d b_a}{P}$）与局部 $K, V$（各占 $\frac{H_{\text{kv}}}{H_q}\cdot \frac{B_{\text{tok}} d b_a}{P}$）按头维度 All-to-All；
   - Attention 后：将输出 $O$（体积 $\frac{B_{\text{tok}} d b_a}{P}$）反向 All-to-All 回序列切分。

   由于 All-to-All 中每张卡仅需发送本地切片的 $\frac{P-1}{P}$ 到其他 $P-1$ 张卡，单卡总通信量为：

$$V_{\text{Ulysses}}^{\text{layer}} = \left(2 + 2\frac{H_{\text{kv}}}{H_q}\right)\frac{P-1}{P}\cdot\frac{B_{\text{tok}} d b_a}{P}$$

3. **二者通信量之比**：

$$\frac{V_{\text{Ulysses}}^{\text{layer}}}{V_{\text{TP}}^{\text{layer}}} = \frac{1 + H_{\text{kv}}/H_q}{2 P}$$

- 对标准 MHA（$H_{\text{kv}} = H_q$），Ulysses SP 的单卡通信量严格只有 TP 的 **$\frac{1}{P}$**（$P=8$ 时节省 **$8\times$**）；
- 对 GQA 模型（如 Llama-3 70B，$H_q=64, H_{\text{kv}}=8$，即 $H_{\text{kv}}/H_q = 1/8$），比值进一步降至 $\frac{9}{16 P}$——在 $P=8$ 时，Ulysses SP 通信量仅为 TP 的 **$\approx 7\%$（减少 $14.2\times$）**！这正是长上下文 Prefill 与高并发场景下 Shift Parallelism 切向 Ulysses SP 能大幅压低 TTFT 的数学根源。
</div>

下面的交互实验综合了 8×H100 节点上并发度与上下文长度两个核心维度，帮助你直观定位 DP、TP 与 Arctic Shift Parallelism 的切换边界：

<div class="interactive-widget" data-widget="cs349d-parallel-tradeoff"></div>

---

## <span class="step-badge">Step 2</span> 显存虚拟化革命：PagedAttention 与 vLLM（Lecture 3）

解决了跨卡并行策略后，单机（或单个 TP 组）服务引擎的吞吐瓶颈立刻聚焦于 **KV Cache 显存管理**。在自回归推理中，模型权重大小恒定，而 KV Cache 随每个请求动态增长且无法预先知晓最终输出长度——这使其成为典型的动态内存分配问题。

### 2.1 PagedAttention / vLLM：面向 KV Cache 的操作系统分页机制

**核心文献**：Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng et al. (UC Berkeley), *Efficient Memory Management for Large Language Model Serving with PagedAttention* (arXiv:`2309.06180`, SOSP 2023).

- **核心瓶颈**：在 vLLM 之前，FasterTransformer 与 Orca 等引擎均要求每个请求的 KV Cache 存储在**连续 GPU 显存块**中，并按最大可能序列长度 `max_seq_len` 一次性预分配。vLLM 对真实负载的显存剖析揭示：**高达 60%–80% 的 KV Cache 显存被白白浪费**，直接将系统最大并发 Batch Size 压缩至理论值的 $1/3$–$1/5$。浪费源自三类独立开销：
  1. **保留槽位（Reserved Slots）**：为当前请求未来可能生成的 Token 提前锁定但尚未写入的显存；
  2. **内部碎片（Internal Fragmentation）**：由于生成在遇到 `<EOS>` 时提前终止，实际长度远小于 `max_seq_len` 所永久浪费的尾部空间；
  3. **外部碎片（External Fragmentation）**：不同请求的连续显存块尺寸不一，频繁分配与释放导致显存池中充斥无法满足新连续分配请求的离散空洞。
- **系统架构与关键机制**：
  1. **虚拟内存分页抽象**：类比操作系统将进程虚拟地址空间映射为离散物理页框，vLLM 将每条序列的 KV Cache 划分为固定包含 $B_{\text{blk}}$ 个 Token 的**逻辑 KV 块（Logical Blocks）**，由全局 **Block Manager** 按需映射至 GPU 显存池中非连续的**物理 KV 块（Physical Blocks）**，并通过每条请求维护的 **Block Table** 记录 `logical_block_idx → (physical_block_idx, num_filled)` 映射关系。
  2. **PagedAttention 内核**：改造标准 Self-Attention 算子，使其在计算当前 Query 向量 $q_i$ 与历史 Key/Value 的注意力得分时，直接依据 Block Table 索引离散物理块 $K_j, V_j \in \mathbb{R}^{B_{\text{blk}} \times d_h}$，按块计算部分得分 $A_{ij} = \text{softmax}(q_i K_j^T / \sqrt{d_h})$ 并累加输出 $o_i = \sum_j A_{ij} V_j$，全程无需将非连续块拷贝拼接为连续张量。
  3. **写时复制（Copy-on-Write, CoW）与跨序列共享**：每个物理块维护引用计数 `ref_count`。在 **Parallel Sampling（并行采样 $n$ 条回答）**、**Beam Search（束搜索）** 或共享系统提示词场景下，多条分支的逻辑块直接指向同一组物理块（`ref_count > 1`）；仅当某条分支向一个被共享且未写满的尾部物理块写入新 Token 时，才触发块级 Copy-on-Write 分配新物理块并拷贝已有 Token，实现零冗余共享。
  4. **显存耗尽时的抢占恢复（Preemption）**：由于按需分配不预留最坏情况空间，高并发 Decode 可能耗尽物理块池。vLLM 采用“全有或全无（All-or-Nothing）”序列组抢占策略，支持两种恢复路径：**Swapping**（将受害请求的物理块换出至 CPU DRAM，待有空闲时换回）与 **Recomputation**（直接释放物理块，将已生成 Token 拼接为新 Prompt 重新 Prefill）。当块大小较小、PCIe 带宽受限时，Recomputation 往往比 Swapping 延迟更低。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 3 · PagedAttention 将 KV 碎片率从 60%–80% 压低至 &lt;4% 的数学界</div>

设请求最大配置长度为 $L_{\max}$，实际完成序列长度 $L$ 为随机变量且均值 $\mathbb{E}[L] = \bar{L} \ll L_{\max}$（例如 $L_{\max}=2048$，实际交互平均长度 $\bar{L} \in [400, 750]$）。

1. **传统连续预分配的浪费比例**：每条请求必须静态占据 $L_{\max}$ 个 Token 槽位，即便不计外部碎片 $\epsilon_{\text{ext}} > 0$，仅内部碎片与保留槽位浪费就达到：

$$W_{\text{contig}} = 1 - \frac{\bar{L}}{L_{\max}} + \epsilon_{\text{ext}}$$

代入典型线上分布 $\bar{L} = 512, L_{\max} = 2048$，仅静态预留浪费即达 $1 - 512/2048 = 75\%$；vLLM 论文在真实服务轨迹上实测，传统系统仅有 $20.4\%$–$38.2\%$ 的 KV 显存存储有效状态，总浪费率高达 **$61.8\%$–$79.6\%$**。

2. **PagedAttention 分页分配的浪费比例**：
   - **外部碎片 $= 0$**：所有物理块尺寸严格相等（$B_{\text{blk}}$ 个 Token），任意空闲块可满足任意请求；
   - **保留槽位 $= 0$**：仅当当前尾部物理块写满时才按需分配下一个物理块；
   - **内部碎片仅限于每条序列的最后一个逻辑块**：尾块中未填充的槽位数 $U = B_{\text{blk}} - ((L - 1) \bmod B_{\text{blk}} + 1) \in [0, B_{\text{blk}} - 1]$。在均匀余数假设下 $\mathbb{E}[U] = \frac{B_{\text{blk}} - 1}{2}$，因此期望显存浪费率为：

$$W_{\text{paged}} = \frac{\mathbb{E}[U]}{\bar{L} + \mathbb{E}[U]} = \frac{B_{\text{blk}} - 1}{2\bar{L} + B_{\text{blk}} - 1} \approx \frac{B_{\text{blk}} - 1}{2\bar{L}}$$

代入常用块大小 $B_{\text{blk}} = 16$ 与 $\bar{L} \in [256, 512]$，得 $W_{\text{paged}} \in [1.4\%, 2.8\%]$，严格控制在 **$< 4\%$**！

3. **块大小 $B_{\text{blk}}$ 的系统权衡**：
   - $B_{\text{blk}}$ 过小（如 $1$ 或 $4$）：内部碎片趋近于 $0$，但 Block Table 显存与寻址开销按 $O(L/B_{\text{blk}})$ 膨胀，且 GPU Warp 从全局显存读取非连续小块时难以实现合并访存（Memory Coalescing）；
   - $B_{\text{blk}}$ 过大（如 $128$ 或 $256$）：访存连续性好、页表极小，但内部碎片按 $O(B_{\text{blk}})$ 上升，且粗粒度共享降低了前缀命中率。生产引擎通常取 $B_{\text{blk}} \in \{16, 32, 64\}$（vLLM 默认 $16$，MiniEngine 默认 $32$）。
</div>

- **实证成果与局限性**：在 OPT 与 LLaMA 系列模型上，vLLM 相比 FasterTransformer 和 Orca 在相同延迟下取得 **$2\times$–$4\times$ 的吞吐提升**，在长序列、大模型及 Parallel Sampling / Beam Search 场景下优势更加悬殊（复杂解码可额外节省最高 55% 的 KV 显存）。其局限性同样在后续研究中显露：（1）离散物理块的间接寻址导致裸 PagedAttention 内核相比连续访存存在约 20% 的微基准延迟开销，需要结合 FlashInfer / FlashAttention 分页融合内核加以消除；（2）原始 vLLM 在请求结束后立即释放物理块，未能跨请求持久化复用多轮对话与系统提示词前缀；（3）细粒度离散页使 KV Cache 向 CPU DRAM / SSD 换出或跨节点 RDMA 传输时产生严重的碎片化小包 I/O（这一问题在 Lecture 9 的 Strata 中得到专门解决）。

<div markdown="1" class="intuition-box">
<div class="box-label">源码对接 · CS349D-MiniEngine Milestone 2 (`miniengine/kv_memory_pool.py`)</div>
在课程实战代码 `KVMemoryPool` 中，你可以直接看到 PagedAttention 的工程落地细节：
- **页主序张量布局**：每层预分配形状为 `(num_pages, page_size, num_kv_heads, head_dim)` 的固定 `K/V` 张量池，启动后永不 `torch.cat` 重分配，既给出确定性显存预算，又满足 **CUDA Graph 捕获对张量地址指针恒定不变的刚性要求**；
- **`SCRATCH_PAGE = 0` 保留页设计**：第 0 页永不分配给真实请求，专门用作欠满（under-full）CUDA Graph 批次中 Padding Token 的丢弃写入槽，防止垃圾 K/V 覆写活跃请求数据；
- **零转置内核对接**：通过扁平化槽位映射 `slot_mapping = page_idx * page_size + offset` 直接写入 K/V，并以页表直接驱动 `flash_attn_varlen_func`（打包变长 Prefill）与 `flash_attn_with_kvcache`（分页 Decode）。
</div>

<div markdown="1" class="intuition-box">
<div class="box-label">Seminar 批判性讨论 · PagedAttention</div>
1. 为什么在 GPU 显存池中用“软件页表 + 自定义 Attention 内核”实现分页，而不直接依赖 CUDA 虚拟内存管理 API（`cuMemMap` / 硬件 GPU MMU 页表）？提示：对比 GPU 硬件 2MB 大页粒度与单个 Token KV 大小，以及后续 Lecture 18 中 `Prism / kvcached` 如何重新启用硬件虚拟内存做多模型气球回收。
2. 当一个高并发长文本集群处于 95% 显存水位时，Swapping 与 Recomputation 各自的拐点由哪些硬件参数（PCIe 带宽、GPU TFLOPS、批大小）决定？
</div>

---

## <span class="step-badge">Step 3</span> 程序级协同设计与生产演进：SGLang 与 RadixArk（Lecture 3 & L8）

PagedAttention 解决了“**如何不浪费显存地存下更多并发请求的 KV**”，但现代 LLM 应用已从单次问答演进为包含多轮对话、Agent 工具调用循环、思维树（Tree-of-Thought）、RAG 长文档检索和严格 JSON Schema 输出的**复合语言模型程序（Language Model Programs, LMPs）**。如果推理引擎只看到孤立的 HTTP 请求，就不可避免地陷入两大低效陷阱：**重复计算高度重叠的上下文前缀**，以及**在确定性语法片段上逐 Token 空转自回归前向传播**。

### 3.1 SGLang：前端 DSL、RadixAttention 与压缩有限状态机

**核心文献**：Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang et al. (UC Berkeley / Stanford), *SGLang: Efficient Execution of Structured Language Model Programs* (arXiv:`2312.07104`, NeurIPS 2024).

- **核心瓶颈**：现有推理引擎采用“无状态请求边界”抽象——请求一结束就清空 KV Cache，且前端编排框架与后端运行时彻底割裂。结果导致：（1）多轮对话、Few-shot 评测、Agent 多分支探索反复对相同的系统提示词与历史前缀执行 $O(L^2)$ Prefill；（2）受限结构化生成（如 JSON）虽然通过掩码保证语法合法，但即便接下来的多个字符完全确定（如 `{"summary": "`），模型仍必须逐 Token 串行执行完整的权重读取与 Decode 前向传播。
- **系统架构与关键机制（前端语言 + 后端运行时协同设计）**：
  1. **前端嵌入式 DSL**：提供 `gen`（生成）、`select`（选项打分）、`fork`（并行分支探索）、`join` 及多模态原语，将控制流、数据依赖与并行拓扑以异步数据流图的形式直接暴露给后端运行时。
  2. **RadixAttention（基数树自动前缀缓存）**：将 KV Cache 管理从“按请求分配与释放”重构为**全局基数树（Radix Tree / 压缩前缀 Trie）**。树的每条边标注一段 Token 序列（长度可为任意多 Token），对应指向物理显存池中的 KV 页序列。
     - **持久化复用**：请求完成后，其 Prompt 与生成 Token 的 KV 页**不立即释放**，而是留在基数树中供后续任意请求自动做最长前缀匹配；
     - **引用计数锁页与 LRU 驱逐**：正在执行中的请求会沿匹配路径递增节点引用计数（`inc_lock_ref`），防止在飞页被覆盖；当物理池不足时，仅对 `ref_count == 0` 的未锁定叶子节点按**最近最少使用（LRU）**顺序递归驱逐回收；
     - **缓存感知调度（Cache-Aware Scheduling）**：传统 FCFS 调度在队列中交替穿插不同前缀的请求，容易引发缓存抖动（Thrashing）。SGLang 优先调度与当前基数树**最长共享前缀匹配**的等待请求，将同类前缀请求聚簇执行以最大化命中率。
  3. **压缩有限状态机（Compressed FSM）跳跃式解码**：将正则表达式或 JSON Schema 编译为有限状态机后，SGLang 离线/在线识别 FSM 中的**奇异转移链（Singular Transition Chains）**——即出度为 $1$、不存在其他合法分支的连续字符/Token 序列，将其压缩为单条多 Token 跳转边。解码器一旦抵达该状态，无需逐 Token 跑 Decode，而是直接把整段确定性字符串拼接后以**单步 Prefill（Jump-Forward）**一次性计算全部 KV 状态，跳过大量带宽受限的 Decode 步。
  4. **面向闭源 API 的投机执行（API Speculative Execution）**：当后端为无法访问内部 KV 的商业 API 时，利用前端程序结构让单次调用越过模板分隔符多生成若干 Token，在前端验证匹配后直接省去后续 API 往返轮次。

<div markdown="1" class="formula-card">
<div class="box-label">数学与代价模型 · RadixAttention 预填充削减与 Compressed FSM 步数压缩</div>

1. **RadixAttention 对 Prefill 延迟的削减**：设新请求输入长度为 $L = L_{\text{hit}} + L_{\text{miss}}$，其中 $L_{\text{hit}}$ 为基数树命中的已缓存前缀长度，$L_{\text{miss}}$ 为需新计算的后缀长度。仅对后缀执行 Prefill 时，线性投影 FLOPs 从 $O(L d^2)$ 降至 $O(L_{\text{miss}} d^2)$；Attention 矩阵乘 FLOPs 从完整因果三角 $\frac{1}{2} L^2 \cdot 2d$ 降至新后缀对全前缀的梯形区域 $\big(L_{\text{hit}} L_{\text{miss}} + \frac{1}{2} L_{\text{miss}}^2\big) \cdot 2d$。当线性投影占主导（常规长度）时，TTFT 近似按如下比例缩减：

$$\frac{\text{TTFT}_{\text{radix}}}{\text{TTFT}_{\text{full}}} \approx \frac{L_{\text{miss}}}{L_{\text{hit}} + L_{\text{miss}}} = 1 - \eta_{\text{hit}}$$

其中 $\eta_{\text{hit}} = L_{\text{hit}}/L$ 为前缀命中率，且输出分布与全量重算**数学上完全等价**（零精度损失）。

2. **Compressed FSM 对结构化 Decode 步数的压缩**：设目标 JSON 输出总长为 $L_{\text{out}}$，其中比例 $\rho \in (0,1)$ 的 Token 位于确定性语法骨架（字段名、引号、括号、枚举常量）中，压缩后的奇异跳转边平均包含 $m$ 个 Token。原本需要 $L_{\text{out}}$ 次串行 Decode 前向传播，启用 Jump-Forward 后所需前向步数降至：

$$N_{\text{steps}}^{\text{FSM}} = (1 - \rho) L_{\text{out}} + \frac{\rho}{m} L_{\text{out}} = \left(1 - \rho + \frac{\rho}{m}\right) L_{\text{out}}$$

当 JSON Schema 字段密集（例如 $\rho = 0.5, m = 5$）时，前向步数直接减少 $40\%$，由于 Decode 步数主导响应延迟，端到端吞吐与延迟获得近线性改善。
</div>

- **实证成果与系统权衡**：在 LLaMA 与多模态模型上，针对 Agent 控制、逻辑推理、Few-shot 评测、JSON 解码、RAG 流水线和多轮对话等任务，SGLang 取得了相比当时最优推理系统（vLLM、Guidance、Outlines）最高 **$6.4\times$ 的吞吐提升**。核心权衡包括：（1）缓存感知的最长前缀优先调度若无老化（Aging）或公平性配额，可能导致冷前缀请求遭遇饥饿与长尾 TTFT 恶化；（2）Compressed FSM 在跨跳转边界时可能触发 BPE **分词边界错位（Tokenization Boundary Misalignment）**，需通过回退重分词或字节级 FSM 保证精确概率分布；（3）单卡 HBM 容量有限，长会话与多租户场景下基数树容易迅速打满，必须向分层存储与集群前缀路由演进。

<div markdown="1" class="intuition-box">
<div class="box-label">源码对接 · CS349D-MiniEngine Milestone 3 (`miniengine/radix_cache.py`)</div>
课程 Milestone 3 要求你在 `KVMemoryPool` 之上亲手实现 SGLang 风格的 `RadixCache` 与分块预填充（Chunked Prefill），源码骨架直接揭示了生产级前缀缓存的四大关键不变量：
- **页对齐匹配（Page-Aligned Matching）**：`RadixNode` 强制 `len(key)` 为 `page_size` 的整数倍且 `len(pages) == len(key) // page_size`，绝不返回半页命中，确保与 FlashAttention 分页元数据安全兼容；
- **锁页保护（`inc_lock_ref` / `dec_lock_ref`）**：沿用与 SGLang 相同的方法命名，`ref_count` 统计子树中在飞请求锁定的叶节点数，保证驱逐逻辑 $O(1)$ 判定节点是否可淘汰；
- **分配期按需驱逐（Eviction-on-Allocate）**：缓存持有的页不在 `KVMemoryPool._free` 中，仅当 `pool.allocate(n)` 发现空闲页不足时才回调 `cache.evict(n)` 按 `last_access` 淘汰未锁定 LRU 节点；
- **Decode 期显存枯竭与 Retraction（进阶奖励）**：当所有在飞请求持续 Decode 生长导致 `num_evictable_pages == 0` 时，引擎必须触发 **Retraction**——选中受害请求回收其全部 KV 页并放回等待队列，防止全局 OOM。
</div>

---

### 3.2 Lecture 8 Guest Lecture 综合：Ying Sheng（RadixArk）与 SGLang 生产级演进

在 Week 5 的特邀讲座中，SGLang 核心作者及 RadixArk 创始人 **Ying Sheng** 复盘了 SGLang 从学术原型（Lecture 3 论文）演进为大规模生产级 AI 推理基础设施的关键工程跨越。这一演进集中体现在三个架构级突破：

1. **零开销 CPU 调度器（Zero-Overhead / Overlap Scheduling）**：当模型部署在 H100/B200 集群且启用 TP=8、FP8 与 CUDA Graph 时，单步 Decode 的 GPU 计算耗时可压缩至仅 $2\text{–}5\text{ ms}$。此时 Python 主循环中的请求队列管理、RadixTree 检索、Block Table 组装与采样后处理极易反客为主，在 GPU 时间线上留下高达 20%–40% 的 CPU 气泡。生产版 SGLang 引入**重叠异步调度器**：当 GPU 正在执行第 $t$ 步 Forward 时，CPU 提前为第 $t+1$ 步完成批调度、页分配与元数据准备并异步发射内核，仅将第 $t$ 步的采样 Token 结果延迟一步回传并解析——将 CPU 控制面开销几乎彻底隐藏在 GPU 执行流水线之下。
2. **数据并行注意力 + 专家并行（DP Attention + EP）**：针对 DeepSeek-V3/R1 等结合 MLA 与超大规模 MoE 的前沿架构，传统 TP 会在所有 GPU 上重复保存低秩压缩 KV（或被迫复制 KV 头），严重限制大并发吞吐。生产版 SGLang 全面落地 **DP Attention + EP**：在 Attention 层按请求维度做数据并行（每卡独立处理不同子批次，零 KV 冗余复制），在 MoE FFN 层切换为跨节点大宽度专家并行（Expert Parallelism，借助高效 All-to-All 分发 Token），大幅推高单卡有效并发与集群 MFU（详见 Lecture 12）。
3. **RadixTree 的分层与集群级扩展**：单机 GPU HBM 无法承载长上下文 Agent 群体的全量历史前缀。SGLang 生产架构将 RadixTree 拓展为**多级分层缓存（HiCache：HBM → CPU DRAM → NVMe/分布式存储）**，并向上对接集群级**前缀感知路由器（Cache-Aware Router）**与 **Prefill–Decode 分离（PD Disaggregation）**（详见 Lecture 6、Lecture 9 与 Lecture 14，并在 CS349D-MiniEngine Milestone 4 中实现轻量版 HiCache）。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>vLLM / PagedAttention 的核心视角</h4>
    <ul>
      <li><strong>出发点</strong>：操作系统虚拟内存管理，消灭单请求动态 KV 的内外碎片与预留浪费。</li>
      <li><strong>共享机制</strong>：显式依赖请求内/组内拓扑（Parallel Sampling、Beam Search）的 Block CoW；后续引入 Automatic Prefix Caching（块哈希表）。</li>
      <li><strong>强项</strong>：极简通用块抽象，对无共享的常规高并发请求与异构模型生态兼容性极强。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>SGLang / RadixArk 的核心视角</h4>
    <ul>
      <li><strong>出发点</strong>：编程语言与运行时协同设计，把多步 Agent/RAG/结构化程序作为一等公民。</li>
      <li><strong>共享机制</strong>：全局 RadixTree 原生统一所有隐式/显式跨请求前缀复用，结合缓存感知调度与分层 HiCache。</li>
      <li><strong>强项</strong>：前缀高频重叠负载、受限 JSON/正则输出（Compressed FSM）以及极致低开销的异步调度与 DP+EP 生产吞吐。</li>
    </ul>
  </div>
</div>

<div markdown="1" class="takeaway">
<strong>全章核心架构洞见</strong>：现代 LLM 推理基础设施已形成清晰的“三层正交解耦”——（1）<strong>跨卡并行层</strong>需按负载动态打破静态 TP/DP 僵局（利用屋顶线帕累托模型、Ulysses SP 与 Shift Parallelism 实现零重排切换）；（2）<strong>显存管理层</strong>以固定页池虚拟化消除碎片并为 CUDA Graph 提供稳定地址；（3）<strong>运行时与调度层</strong>以 RadixTree 持久化计算结果、以 Compressed FSM 消除确定性解码空转、以零开销重叠调度榨干硬件算力。三者叠加构成了现代生产推理引擎（vLLM、SGLang、TensorRT-LLM）的共同骨架。
</div>

---

## <span class="step-badge">Step 4</span> CS349D 研讨班定量与系统思考题

{% details 思考题 1：8×H100 上 Llama-3 70B 的 TP vs DP 屋顶线临界批大小与延迟–吞吐拐点 %}
**题目**：考虑在单机 8×H100 SXM（单卡 BF16 峰值算力 $F_{\text{chip}} = 989\text{ TFLOPS}$，HBM 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，NVLink 单向聚合带宽 $B_{\text{ICI}} = 450\text{ GB/s}$）上部署 BF16 精度的 70B 参数模型（$P = 70\times 10^9$，$b_w = b_a = 2\text{ B}$，$L = 80$，$d = 8192$，$H_{\text{kv}} = 8$，$d_h = 128$，单 Token 全层 KV 体积 $c_{\text{kv}} = 320\text{ KB}$）。

1. 忽略 KV Cache 读取时，计算该硬件的 BF16 理论屋顶线临界批大小 $b_0^*$。
2. 当请求平均上下文长度 $S = 4096$ 时，计算单请求 KV 体积，并分别估算 $T = 8, D = 1$ 与 $T = 2, D = 4$ 两种配置下（假设单卡显存均足够，且忽略 $\alpha(T)$）：（a）并发总数 $B = 4$（每副本 $b=4$ vs $b=1$）时的单步 TPOT；（b）并发总数 $B = 128$（每副本 $b=128$ vs $b=32$）时的集群总吞吐与通信占比。

**参考解析**：

1. **理论临界批大小 $b_0^*$**：

   $$b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}} = \frac{989 \times 10^{12} \times 2}{2 \times 3.35 \times 10^{12}} \approx 295\text{ tokens/replica}$$

   即在忽略 KV 访存时，每副本并发至少需接近 295 才可能脱离权重带宽受限区进入计算受限区。

2. **含 KV 与通信的两种并行配置对比**（权重总计 $140\text{ GB}$，单请求 $S=4096$ 的 KV 体积 $= 4096 \times 320\text{ KB} \approx 1.31\text{ GB}$）：
   - **低并发 $B = 4$**：
     - **$T=8, D=1$（每副本 $b=4$）**：$t_{\text{weight}} = \frac{140}{8 \times 3350} = 5.22\text{ ms}$；$t_{\text{kv}} = \frac{4 \times 1.31}{8 \times 3350} = 0.20\text{ ms}$；$t_{\text{comp}} = \frac{2 \times 70\times 10^9 \times 4}{8 \times 989\times 10^{12}} = 0.07\text{ ms}$；$t_{\text{comm}} = 2 \times 80 \times \frac{2 \times 7}{8} \times \frac{4 \times 8192 \times 2}{450\times 10^9} \approx 0.04\text{ ms}$（实际以启动延迟 $\alpha(8)$ 为主，约 $1\text{–}2\text{ ms}$）。**理想 TPOT $\approx 5.5\text{ ms}$**（含启动开销约 $7\text{ ms}$）。
     - **$T=2, D=4$（每副本 $b=1$）**：仅 $t_{\text{weight}} = \frac{140}{2 \times 3350} = 20.9\text{ ms}$，TPOT 劣化接近 **$4\times$**。因此低并发下必须选择高 TP（$T=8$）。
   - **高并发 $B = 128$**：
     - **$T=8, D=1$（每副本 $b=128$）**：$t_{\text{weight}} = 5.22\text{ ms}$，$t_{\text{kv}} = \frac{128 \times 1.31}{8 \times 3350} = 6.26\text{ ms}$（已超过权重读取！），访存总耗时 $11.48\text{ ms}$；$t_{\text{comp}} = 2.26\text{ ms}$；$t_{\text{comm}} \approx 1.29\text{ ms}$（不含 $\alpha$）。总步长 $\approx 12.8\text{ ms}$，集群吞吐 $\approx \frac{128}{0.0128} = 10{,}000\text{ tok/s}$，通信带宽项占比约 $10\%$。
     - **$T=2, D=4$（每副本 $b=32$）**：注意 $T=2$ 单卡权重 $70\text{ GB}$，每卡仅剩 $10\text{ GB}$ 放不下 $32 \times 1.31 / 2 = 21\text{ GB}$ KV（在 80GB H100 上实际上会触发显存上限，需 $T=4, D=2$ 才能放下！）。以可行配置 **$T=4, D=2$（每副本 $b=64$）** 测算：$t_{\text{weight}} = 10.45\text{ ms}$，$t_{\text{kv}} = \frac{64 \times 1.31}{4 \times 3350} = 6.26\text{ ms}$，访存耗时 $16.7\text{ ms}$，$t_{\text{comm}} = 2\times 80 \times 1.5 \times \frac{64\times 8192\times 2}{450\times 10^9} = 0.56\text{ ms}$。可见当模型权重占满单卡大半显存时，**显存容量对最小 $T$ 的硬约束**与**KV 读取随 $b$ 线性增长**会共同收缩 DP 的可行空间。
{% enddetails %}

{% details 思考题 2：GQA 模型下 Ulysses SP vs TP 通信量量化与 $P > H_{\text{kv}}$ 布局破裂分析 %}
**题目**：沿用上述 Llama-3 70B GQA 参数（$H_q = 64, H_{\text{kv}} = 8, d = 8192, L = 80, b_a = 2\text{ B}$），对单条 $S = 65{,}536$（64K）Token 的长文本执行 Prefill。

1. 在 $P = 8$ 张 GPU 上，分别计算 TP 与 Ulysses SP 的全模型（80 层）单卡总通信量（GB）。在 $450\text{ GB/s}$ NVLink 上，两者通信时间相差多少？
2. 若希望扩展到跨节点 $P = 16$ 张 GPU（此时 $P > H_{\text{kv}} = 8$），Ulysses SP 与 Arctic Shift Parallelism 会遇到什么结构性障碍？应如何工程化解？

**参考解析**：

1. **80 层单卡通信量与耗时计算**（单层全激活体积 $B_{\text{tok}} d b_a = 65{,}536 \times 8192 \times 2 = 1.0737\text{ GB}$）：
   - **TP ($P=8$)**：

     $$V_{\text{TP}}^{\text{total}} = 80 \times 4 \times \frac{7}{8} \times 1.0737\text{ GB} \approx 300.6\text{ GB}$$

     在 $450\text{ GB/s}$ 互联上，仅理论通信传输时间就高达 **$668\text{ ms}$**。
   - **Ulysses SP ($P=8$)**：由于 $H_{\text{kv}}/H_q = 8/64 = 0.125$，

     $$V_{\text{Ulysses}}^{\text{total}} = 80 \times \left(2 + 2\times 0.125\right) \times \frac{7}{8} \times \frac{1.0737\text{ GB}}{8} \approx 21.1\text{ GB}$$

     理论通信耗时仅 **$47\text{ ms}$**，相比 TP 通信量**缩减 $14.2\times$**，直接省下超过 $620\text{ ms}$ 的 TTFT！

2. **$P = 16 > H_{\text{kv}} = 8$ 时的结构性障碍与解法**：
   - **障碍**：Ulysses SP 依赖将注意力头均分给 $P$ 张卡。当 $P=16 > H_{\text{kv}}=8$ 时，KV 头无法进一步切分（每 2 张卡必须**复制同一份 KV 头**），不仅导致 KV Cache 显存翻倍，而且若想在 Decode 切换回 TP=16，跨节点 NVLink/IB 带宽断崖下跌会使 TP AllReduce 延迟剧增。
   - **解法**：采用**混合二维序列并行**——例如 **Ulysses ($P_{\text{u}} = H_{\text{kv}} = 8$, 节点内 NVLink)** $\times$ **Ring Attention / Context Parallelism ($P_{\text{r}} = 2$, 节点间 IB)**，节点内零 KV 冗余并可无缝切换至 TP=8，节点间通过 Ring 流水线掩盖低带宽通信；或采用 Lecture 12 的 **Helix Parallelism** 在 Decode 阶段改用 KV 序列维度切分。
{% enddetails %}

{% details 思考题 3：PagedAttention 块大小权衡与 MiniEngine `KVMemoryPool` 显存预算测算 %}
**题目**：假设在单张 80 GB H100 上用 **CS349D-MiniEngine** 运行 BF16 的 Qwen3-8B（权重约占 $16\text{ GB}$，设置 `--mem-fraction-static 0.85`，额外预留 $4\text{ GB}$ 给激活缓冲与 CUDA 上下文；模型参数假设 $L = 36, H_{\text{kv}} = 8, d_h = 128$）。

1. 计算单个 Token 的全层 KV Cache 字节数，以及可用于 KV 显存池的总页数（分别计算 `page_size` $= 16$ 与 `page_size` $= 64$）。记住 `KVMemoryPool` 保留 `SCRATCH_PAGE = 0`。
2. 若线上请求平均长度为 $\bar{L} = 384$，对比 `page_size` $= 16$ 与 `page_size` $= 64$ 下的期望内部碎片率与最大可同时承载的请求数。
3. 解释为什么 `KVMemoryPool` 必须保留 `SCRATCH_PAGE = 0`，如果去掉它会在 CUDA Graph 捕获执行时触发什么 Bug？

**参考解析**：

1. **单 Token KV 体积与可用页数**：
   - 单 Token 全层 KV 字节数：$c_{\text{kv}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KB}$。
   - 静态池可用预算：$\text{Budget}_{\text{KV}} = 80 \times 0.85 - 16 - 4 = 48\text{ GB} \approx 5.033 \times 10^7\text{ KB}$。
   - 总可存 Token 槽位数：$\lfloor 5.033\times 10^7 / 144 \rfloor \approx 349{,}525\text{ tokens}$。
   - 当 `page_size = 16`：总页数 $N_{\text{pages}} = \lfloor 349{,}525 / 16 \rfloor = 21{,}845$ 页，扣除 `SCRATCH_PAGE = 0` 后**可用页数为 $21{,}844$ 页**（支持 $349{,}504$ Token）。
   - 当 `page_size = 64`：总页数 $N_{\text{pages}} = \lfloor 349{,}525 / 64 \rfloor = 5{,}461$ 页，**可用页数为 $5{,}460$ 页**（支持 $349{,}440$ Token）。

2. **期望内部碎片率与并发数**：
   - `page_size = 16`：期望尾块浪费 $7.5$ Token，$W_{16} = \frac{7.5}{384 + 7.5} = \mathbf{1.92\%}$；每请求平均占 $391.5$ 槽位，最大并发 $\approx 892$ 请求。
   - `page_size = 64`：期望尾块浪费 $31.5$ Token，$W_{64} = \frac{31.5}{384 + 31.5} = \mathbf{7.58\%}$；每请求平均占 $415.5$ 槽位，最大并发 $\approx 841$ 请求（并发容量损失约 $5.7\%$，且 RadixCache 前缀对齐粒度粗了 $4\times$）。

3. **`SCRATCH_PAGE = 0` 的必要性**：
   - CUDA Graph 仅能按离散捕获尺寸（例如 Batch Size $= 1, 2, 4, 8, 16, 32$）回放。当实际活跃请求数为 $11$ 时，引擎必须回放 $B=16$ 的捕获图，多出的 $5$ 个 Padding 槽位仍会执行 `index_copy_` 向 KV Pool 写入无效 K/V。
   - 若没有专用的 `SCRATCH_PAGE = 0` 吸收这些 Padding 槽位的 `slot_mapping` 写入（例如错误地将 Padding 映射到索引 $0$ 且索引 $0$ 属于真实请求，或留空导致越界），就会**静默篡改某个真实请求的第 0 页 KV 状态**，造成隐蔽的精度崩坏甚至非法显存访问。
{% enddetails %}

{% details 思考题 4：RadixAttention 锁页导致的 Decode 显存耗尽与 Retraction 边界条件 %}
**题目**：在实现了 `RadixCache` 与 `Chunked Prefill` 的 MiniEngine（Milestone 3）中，设池中共有 $1000$ 个可用 KV 页。当前有 $20$ 个多轮对话请求同时在飞（处于 Decode 阶段），它们共享一个占用 $200$ 页的系统提示词根节点 $R$，且每个请求另外持有 $40$ 页私有历史与生成 KV。

1. 计算此时 `KVMemoryPool` 空闲页数、`RadixCache.num_evictable_pages()`，并分析为何即使总页数中 $200$ 页是“缓存共享页”，下一步任意请求需要分配新页时仍会触发 OOM。
2. 若引入 **Retraction** 机制选择一个受害请求（Victim）回收其页并放回等待队列，回收该请求后最多能释放多少页？为何不能同时释放根节点 $R$ 的 $200$ 页？如果被选中的受害者恰好处于“已执行一半的 Chunked Prefill”，还会遇到什么额外状态一致性问题？

**参考解析**：

1. **页账本与 OOM 触发原因**：
   - 当前已占用物理页数 $= 200\text{（共享根 } R\text{）} + 20 \times 40\text{（私有页）} = 1000$ 页，**空闲页数 $= 0$**。
   - 由于这 $20$ 个请求均处于在飞状态，每个请求都在进入运行态时调用了 `inc_lock_ref` 锁定了其匹配路径（根节点 $R$ 的 `ref_count = 20 > 0`），而私有生成页尚未归还且归属活跃请求。因此基数树中没有任何 `ref_count == 0` 的未锁定页，**`num_evictable_pages() == 0`**。
   - 下一 Decode 步只要任一请求的尾页写满并申请第 $41$ 页，`pool.allocate(1)` 回调 `cache.evict(1)` 将返回 $0$ 页并抛出 OOM——这就是“按需增长 + 锁页保护”下必然出现的 Decode 期死锁风险。

2. **Retraction 回收量与 Chunked Prefill 边界条件**：
   - 驱逐单个受害请求时，必须先调用 `dec_lock_ref` 将根节点 $R$ 的引用计数从 $20$ 减为 $19$（仍 $> 0$，其余 $19$ 个在飞请求仍在读取 $R$ 的 KV，**绝对不可释放 $R$ 的 $200$ 页**），仅能回收该受害者独占的 **$40$ 页私有页**归还空闲表；同时将该受害者已生成的 Token 拼接回其 `prompt_tokens`，重置其 `num_prefilled_tokens = 0`（重新入队后再次匹配根节点 $R$ 时只需重算 $40$ 页私有部分，无需重算 $200$ 页共享根！）。
   - **Chunked Prefill 交互边界**：若受害者正处于分块预填充中途（已计算并写入部分 Chunk 的私有 KV 页），必须完整清理其已分配但尚未插入 RadixTree 的中间私有页、解除其对已命中前缀节点的 `ref_count` 锁，并将 `prefill_offset` 安全回滚至 $0$，确保重新调度时既不泄漏页也不产生重复写入或孤儿锁计数。
{% enddetails %}
