---
title: Lecture 14：推理路由与负载均衡——Preble 与 LLMSELECTOR
---

当单机推理引擎通过 PagedAttention、Continuous Batching、RadixAttention 与 PD 分离（Prefill-Decode Disaggregation）将单卡算力与显存利用率推进至硬件物理极限后，现代大规模 AI 推理系统的主要瓶颈迅速上移至**集群控制面（Cluster Control Plane）**与**多模型编排层（Multi-Model Orchestration Layer）**。在生产环境中，GPU 集群面对的不再是孤立、短小且同质的单一请求，而是两类具有鲜明系统特征的复杂负载：

1. **分布式长前缀共享负载**：在 RAG、Agent 工具调用规范、Few-Shot 示例、代码库问答（RepoQA）以及多轮长对话中，不同请求之间往往共享数千至数万个 Token 的只读前缀。如何在由 $N$ 个推理副本组成的分布式集群中，同时兼顾**跨请求 KV Cache 复用局部性（Cache Locality）**与**GPU 算力负载均衡（Compute Load Balancing）**，成为决定集群吞吐与尾延迟的核心问题。
2. **复合 AI 系统异构工作流（Compound AI Systems）**：真实生产应用不再仅由单次 LLM 调用构成，而是由多个相互依赖的 LLM 模块串联或并联成有向无环图（DAG），例如 Multi-Agent Debate、Self-Refine、检索-生成-校验流水线等。如何在成本（美元预算）与端到端延迟约束下，为工作流中的每个节点分配最优规格的模型（轻量级小模型 vs. 前沿大模型），成为组合优化层面的核心挑战。

本讲完整覆盖 Stanford CS349D **Lecture 14（Load Balancing & Routing）** 的两篇必读论文——**Preble**（`arXiv:2407.00023`）与 **LLMSELECTOR**（`arXiv:2502.14815`），系统梳理从**同模型多副本的分布式前缀感知调度**到**跨异构模型池的复合系统节点级路由优化**的原理、算法、实验对比与工程边界。

---

## 一、分布式前缀感知调度：Preble（`arXiv:2407.00023`）

> **论文信息**：Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang (UCSD), *Preble: Efficient Distributed Prompt Scheduling for LLM Serving*, `arXiv:2407.00023` (2024).

### 1.1 问题背景：单机前缀缓存向分布式集群扩展的困境

早期的 LLM 推理请求通常以简短的用户问题为主，各请求间几乎不存在重叠上下文，因此将传统 Web/RPC 系统的无状态负载均衡器（Stateless Load Balancer，如 Round-Robin 或 Least-Loaded）直接套用到 GPU 推理集群上即可获得良好表现。然而，现代 LLM 工作负载的 Prompt 结构已经发生本质变化：

- **ToolBench / Agent 工具规范**：每次工具调用请求都在头部携带完整的工具描述文档、Schema 定义与调用示例，不同用户请求之间共享数千 Token 的系统前缀。
- **VideoQA / 长文档 RAG / 教材问答**：大量并发用户围绕同一批视频帧编码、长篇技术文档或教材章节提问，共享前缀长度可达数万 Token。
- **多轮对话（Multi-Turn Chat）**：同一会话第 $t$ 轮请求天然以第 $1 \sim t-1$ 轮的完整上下文作为前缀。

在**单 GPU / 单节点**范围内，SGLang 的 RadixAttention 与 vLLM 的 Automatic Prefix Caching（APC）已经证明：通过将已计算的 Prefix KV Cache 组织在基数树（Radix Tree）或哈希块表中，后续到达的共享前缀请求可以跳过绝大部分 Prefill 计算，大幅降低 TTFT（Time-To-First-Token）与 GPU 算力消耗。

然而，当服务扩展到生产级的 **$N$ 节点分布式推理集群**时，传统的静态或无状态路由策略会陷入根本性的两难死锁：

| 路由策略 | 核心机制 | 在分布式长前缀负载下的失效原因 |
| :--- | :--- | :--- |
| **只看负载的路由**（Round-Robin / Least-Loaded） | 将新请求轮询或派发至当前等待队列最短的 GPU 副本 | **彻底摧毁前缀缓存局部性**。同一共享前缀的 $K$ 次请求被打散到 $N$ 张 GPU 上，单卡仅能见到约 $1/N$ 的复用机会。集群重复执行大量冗余 Prefill 计算，且每张卡的 HBM 都被同一份热门前缀的冗余副本填满，有效缓存容量缩水为 $1/N$。 |
| **只看缓存的路由**（Consistent Hashing / 严格前缀粘性路由） | 根据前缀哈希或最大前缀匹配将请求固定路由至持有该缓存的 GPU | **引发严重的算力热点与排队倾斜（Hot-Spot Skew）**。在 ToolBench 或热门文档问答等偏斜流量（Skewed Workload）下，承载高频前缀的少数 GPU 队列急剧堆积，尾延迟（p99）爆炸，而集群中其余 $N-1$ 台 GPU 却处于空闲饥饿状态。 |
| **SGLang 朴素多副本路由器**（早期简单前缀路由） | 缺乏全局负载与淘汰协同的局部感知分发 | 无法在“复用旧缓存节省的计算时间”与“热点副本新增的排队延迟”之间做动态定量权衡，也无法在热点过载时按需复制/迁移前缀。 |

<div class="callout" markdown="1">
**核心洞察（Stateful Distributed Scheduling）**：分布式 LLM 推理集群不是无状态服务器，每台 GPU 的 HBM 中都驻留着几十 GB 与历史 Prompt 强相关的 KV Cache 状态。Preble 指出，分布式提示词调度的本质是**协同优化（Co-Optimize）KV 状态复用收益与计算负载平衡**。
</div>

### 1.2 Preble 系统架构：两级分层协同调度

为了在不牺牲单卡细粒度迭代调度效率的前提下获得集群级全局视野，Preble 设计了**两级分层调度架构（Hierarchical Scheduling Mechanism）**：

1. **全局请求级调度器（Global Request-Level Scheduler）**
   - 位于集群入口前端，维护一棵**全局前缀树（Global Prefix Tree / Global Radix Index）**。
   - 树中每个前缀节点不仅记录 Token 序列与分支拓扑，还追踪该前缀当前驻留在**哪些 GPU 副本集合**上、前缀总长度、时间窗口内的访问频次、最近访问时间（Recency），以及每个 GPU 副本的实时计算负载与队列等待状态。
   - 负责在请求到达时执行跨副本的路由决策，并在检测到持久负载倾斜时主导前缀复制/探索。
2. **本地迭代级调度器（Per-GPU Iteration-Level Scheduler）**
   - 运行在每台 GPU 推理引擎内部（兼容 Continuous Batching 与页式 KV 缓存管理），负责把分配到本卡的请求打入迭代批次执行。
   - 管理本地 HBM 中的 KV Cache 分配与驱逐（Eviction），并将关键缓存变化（新前缀写入、节点淘汰）与实时负载指标（运行队列长度、显存占用、Prefill/Decode 积压）异步汇报给全局调度器。

### 1.3 核心算法：E2（Exploitation + Exploration）与前缀淘汰/迁移

Preble 的核心调度算法被称为 **E2（Exploitation + Exploration）**，显式协调**缓存利用（Exploitation）**、**负载探索与副本复制（Exploration）**以及**全局协同淘汰（Eviction）**：

#### （1）Exploitation：基于计算节省的缓存利用

当请求 $r$（输入 Token 序列长度为 $L_r$）到达时，全局调度器在全局前缀树中执行最长前缀匹配（Longest Prefix Match），识别出每个持有部分前缀的候选副本 $g \in \{1, \dots, N\}$ 及对应命中长度 $h_{r,g}$。

Preble 的关键原则是：**不能仅看命中 Token 数量的绝对值或百分比，而必须将其转化为可量化的时间代价**。在副本 $g$ 上复用 $h_{r,g}$ 个 Token 所节省的 Prefill 计算量，对应未命中后缀 $u_{r,g} = L_r - h_{r,g}$ 的剩余计算耗时 $T_{\text{prefill}}(u_{r,g}, h_{r,g})$。如果将请求派往持有最深前缀的副本 $g^*$ 所带来的 Prefill 计算节省，大于该副本因当前队列更长而额外付出的排队等待代价，Exploitation 分支生效，直接将请求路由至 $g^*$ 以最大化 KV 缓存命中率。

#### （2）Exploration：高负载下的动态分流与按需前缀复制（Migration / Replication）

当负载出现偏斜（例如大量请求连续命中同一系统提示或热门视频/工具文档），持有该前缀的副本 $g^*$ 队列持续积压，即使省去了前缀 Prefill，其排队延迟加上后缀计算时间仍高于将请求发往一台**空闲或低负载副本 $g_{\text{idle}}$ 重新执行冷启动全量 Prefill** 的总延迟。

此时 E2 算法触发 **Exploration（探索）** 分支：
- 全局调度器主动选择负载较低的副本 $g_{\text{idle}}$ 处理当前请求；
- 在 $g_{\text{idle}}$ 完成此次全量 Prefill 后，该热门前缀的 KV 状态便自然**复制（Replicate / Migrate）**到了 $g_{\text{idle}}$ 的本地缓存中，并同步更新全局前缀树的副本映射集合；
- 随后到来的共享同一前缀的请求，即可在这多个持有副本之间实现**既命中 KV Cache、又平摊算力负载**的理想状态（Auto-Scaling Hot Prefixes）。

同时，对于匹配前缀较短、未命中后缀占绝对主导的请求（即缓存复用收益本就微弱），E2 也会倾向于优先做负载均衡探索，避免无意义地把大计算量后缀堆向缓存节点。

#### （3）协同淘汰与反颠簸机制（Prefix Eviction & Anti-Thrashing）

分布式环境下最容易出现的隐蔽故障是**路由与淘汰“互相打架”**：全局路由器以为副本 $g$ 持有前缀 $P$ 而将请求发往 $g$，但在此间隙 $g$ 的本地 LRU 淘汰器恰好因为另一批一次性长请求把 $P$ 驱逐了，导致预期命中变成全量重算，进而打乱整个负载预测。

Preble 通过两项机制解决 Prefix Eviction 与迁移难题：
- **基于重算价值与复用热度的淘汰优先级**：本地与全局协同参考前缀的**Token 长度（重算成本）**与**近期访问频次**，优先保护高复用价值的长共享前缀，抑制一次性长后缀对热点前缀造成的缓存污染（Cache Pollution）。
- **过载驱逐与迁移感知**：当单个副本的算力或 HBM 容量双双逼近极限时，全局调度器避免继续向其塞入新前缀，而是主动通过 Exploration 将新增或次热前缀引导迁移到空闲副本的显存池中，并及时从全局树注销已被淘汰的前缀映射，防止陈旧路由状态引发级联抖动。

### 1.4 评测对比与实验结论

在涵盖 **ToolBench**（高频共享工具规范前缀）、**VideoQA**（超长多模态/文本共享上下文）、多轮对话与混合偏斜到达模式（Skewed Arrival Patterns）的真实工作负载上，Preble 在两款主流开源 LLM（如 Mistral-7B / Llama-2-70B 等规模配置）上的分布式集群实验证明：

- **对比 Round-Robin 与 Least-Loaded**：消除了高达 80% 以上的冗余 Prefill 计算与 HBM 重复占用，在高共享率负载下避免算力饱和导致的延迟雪崩。
- **对比严格前缀粘性路由（Consistent Hashing）与 SGLang 朴素路由**：在存在热点前缀的偏斜流量下，通过 E2 动态探索复制消除了单点排队瓶颈，避免了其余 GPU 的算力空转。
- **端到端性能收益**：相比当时最先进的分布式推理基线系统（包括 vLLM 与 SGLang 原生路由配置），Preble 实现了 **1.5× 至 14.5× 的平均延迟（Average Latency）降低**以及 **2× 至 10× 的 p99 尾延迟（p99 Tail Latency）降低**。

---

## 二、复合 AI 系统的节点级模型选择优化：LLMSELECTOR（`arXiv:2502.14815`）

> **论文信息**：Lingjiao Chen, Jared Quincy Davis, Boris Hanin, Peter Bailis, Matei Zaharia (Stanford / Databricks), *Optimizing Model Selection for Compound AI Systems*, `arXiv:2502.14815` (2025).

如果说 Preble 解决的是**同一模型在多副本 GPU 间如何路由**的“空间局部性 vs. 负载平衡”问题，那么 **LLMSELECTOR** 则把视角上移至更宏观的**多模型异构集群与应用编排层**：当一个请求背后是一个由多步推理构成的工作流时，如何为工作流中的**每一个节点**挑选最合适的模型？

### 2.1 问题背景：从单模型 Prompt 路由到复合 AI 系统组合优化

在传统推理路由（Monolithic Prompt Routing，如 FrugalGPT、RouteLLM 或级联路由）中，系统面对的是**单次独立调用**：给定一条用户 Prompt，路由器判断应该把它发给便宜的小模型（如 8B/70B 开源模型或 GPT-4o-mini）还是昂贵的前沿大模型（如 GPT-4o、Claude 3.5 Sonnet、Gemini 1.5 Pro）。这本质上是一个一维的“单节点分类/阈值决策”问题。

然而，前沿 AI 应用正全面转向**复合 AI 系统（Compound AI Systems）**——通过将多个 LLM 调用与外部工具组合成有向无环图（DAG）来突破单一模型的推理极限。典型范式包括：

- **Multi-Agent Debate（多代理辩论）**：多个智能体各自提出解答、相互质询反驳，最后由裁判模型汇总输出。
- **Self-Refine（生成-反思-修订）**：生成器产出一版回答或代码，批评器（Critic）指出缺陷，修订器（Refiner）根据反馈迭代修正。
- **Majority Voting / Map-Reduce / 检索-重排-生成-验证流水线**：由分解、检索过滤、草稿生成、单元测试验证等多个异构子任务节点构成的复杂流水线。

设一个复合 AI 系统包含 $K$ 个可独立指定 LLM 的模块（节点）$v_1, v_2, \dots, v_K$，集群/API 候选模型池包含 $M$ 个异构模型 $\mathcal{M} = \{m^{(1)}, \dots, m^{(M)}\}$。工程实践中存在两个关键事实：
1. **模型能力的任务异构性**：不同模型在子任务上各有所长（例如某模型擅长代码生成，另一模型擅长逻辑审校或长文本抽取），把所有节点统一设为同一个所谓“最强模型”，往往不仅成本高昂，而且端到端准确率反而显著低于“专才组合”的异构配置。
2. **依赖耦合与组合空间爆炸**：在 DAG 中，上游节点 $v_i$ 的输出分布直接改变下游节点 $v_j$ 的输入分布（例如生成器的错误模式决定审校器的检出难度）。因此无法把节点完全割裂看待，而寻找全局最优配置 $\mathbf{m}^* = (m_1^*, \dots, m_K^*) \in \mathcal{M}^K$ 的搜索空间大小高达 **$M^K$**。即使在中小规模场景下（例如 $M=5$ 个候选模型、$K=8$ 个节点），合法配置组合也高达 $5^8 = 390,625$ 种——在验证集上逐一跑完端到端评估在计算和资金上都是完全不可接受的。

### 2.2 形式化问题定义：预算与延迟约束下的 DAG 模型分配

给定验证数据集 $\mathcal{D}_{\text{val}}$（样本量 $N_{\text{val}}$）、复合系统端到端质量评估指标 $Q(\mathbf{m})$，以及每个节点在选用模型 $m_k$ 时的平均成本 $c_k(m_k)$（美元开销）与执行延迟 $\ell_k(m_k)$，**复合系统模型选择问题（Model Selection Problem, MSP）**可形式化为在严格美元预算 $B$ 与/或端到端关键路径延迟上限 $L_{\max}$ 约束下的离散优化问题：

$$
\max_{\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K} \; Q(m_1, \dots, m_K)
$$

$$
\text{s.t.} \quad \sum_{k=1}^{K} c_k(m_k) \le B, \qquad \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k) \le L_{\max}
$$

其中 $\text{Paths}(G)$ 表示工作流 DAG 从入口到出口的所有有向路径集合。与单纯针对单次 Prompt 的路由器不同，这里的约束与收益必须在**节点间依赖传播与 DAG 关键路径**的联合视角下求解。

### 2.3 LLMSELECTOR 的两大核心洞察

为了攻克 $O(M^K)$ 的组合搜索壁垒，LLMSELECTOR 团队对大量主流复合 AI 系统进行了深入的实证与理论分析，提炼出两项核心规律：

1. **端到端性能关于模块性能的单调性（End-to-End Monotonicity）**
   在固定工作流中其他所有模块的模型分配 $\mathbf{m}_{-k}$ 不变时，整个复合系统的端到端质量 $Q(m_k, \mathbf{m}_{-k})$ 通常是模块 $k$ 自身局部性能 $q_k(m_k \mid \mathbf{m}_{-k})$ 的**单调非减函数**：
   $$
   q_k(m_k' \mid \mathbf{m}_{-k}) \ge q_k(m_k \mid \mathbf{m}_{-k}) \implies Q(m_k', \mathbf{m}_{-k}) \ge Q(m_k, \mathbf{m}_{-k})
   $$
   直观而言，在大多数流水线中，只要审校节点挑错更准、或生成器初稿质量更高，最终端到端结果就不会变差。
2. **基于 LLM 的模块级局部性能诊断（LLM-Based Module Diagnosis）**
   要比较不同候选模型在节点 $k$ 上的局部表现，系统无需每次都把改变 $m_k$ 后的输出重新送入全部下游节点跑完整条 DAG。相反，可以直接使用一个**诊断 LLM（Diagnostic LLM / Judge）**，结合任务语义和上下文，对节点 $k$ 在各候选模型 $m \in \mathcal{M}$ 下的输入-输出切片进行局部打分，从而高保真地估计局部性能 $\hat{q}_k(m \mid \mathbf{m}_{-k})$。

### 2.4 LLMSELECTOR 算法流程：协调迭代、复杂度坍缩与预算/延迟感知路由

基于上述两大洞察，**LLMSELECTOR** 提出了高效的坐标迭代优化（Coordinate Ascent）框架，可在有界模块数 $K$ 的任意复合系统上实现线性时间开销的模型选择：

#### 核心迭代步骤

1. **初始化**：选定初始模型配置 $\mathbf{m}^{(0)} = (m_1^{(0)}, \dots, m_K^{(0)}) \in \mathcal{M}^K$（例如全采用默认基准模型或最低成本模型）。
2. **固定其余模块并诊断候选模型**：在每一轮外层迭代中，依次遍历（或按启发式优先级选取）模块 $k \in \{1, \dots, K\}$。保持其余模块配置 $\mathbf{m}_{-k}$ 固定，提取模块 $k$ 在验证样本上的实际输入上下文，并在该局部切片上运行候选池中的 $M$ 个模型。
3. **LLM 诊断打分与预算/延迟约束筛选**：
   - 利用诊断 LLM 评估各候选模型 $m \in \mathcal{M}$ 的局部质量估计 $\hat{q}_k(m)$；
   - 若存在严格的美元预算 $B$ 或延迟上限 $L_{\max}$，则通过**双层优化（Bilevel Optimization）/ 拉格朗日松弛（Lagrangian Relaxation）**或代理模型引导的（Bayesian / Surrogate-Guided）搜索机制，在可行域内挑选使效用函数 $\hat{q}_k(m) - \lambda c_k(m) - \mu \Delta \text{Latency}_{\text{crit}}(m)$ 最大化的最优模型 $m_k^{\text{new}}$；对于不位于 DAG 关键路径（Critical Path）上的并行分支节点，系统可以充分利用其时间松弛余量（Slack）选用延迟稍高但质量/性价比更优的模型，而关键路径节点则优先分配低 TTFT/高吞吐的模型。
4. **端到端验证与收敛判定**：更新 $\mathbf{m}$ 并验证端到端指标是否提升；重复上述模块级坐标迭代 $T$ 轮（实践中通常 $T = 1 \sim 2$ 轮即迅速收敛），直至无显著端到端增益。

#### 复杂度坍缩

- **穷举搜索（Exhaustive Search）**：总模块调用量随模块数呈指数级爆炸，为 $O(N_{\text{val}} \cdot K \cdot M^K)$。
- **LLMSELECTOR**：每轮仅对 $K$ 个模块各测试 $M$ 个候选模型，总 API 调用量严格按模块数量**线性扩展（Linear Scaling）**：
  $$
  \mathcal{C}_{\text{LLMSELECTOR}} = O(T \cdot K \cdot M \cdot N_{\text{val}})
  $$
  这意味着原本需要数十万次完整流水线运行的搜索任务，被压缩至数千次局部调用即可完成高质量配置收敛。

### 2.5 评测结果与系统局限性

在 **Multi-Agent Debate**、**Self-Refine** 等代表性复合 AI 系统上的实验（涵盖 GPT-4o、Claude 3.5 Sonnet、Gemini 1.5 等商用前沿模型及多款开源模型）表明：

- **显著超越同构最优基线**：相比“所有模块统一使用表现最好的单一 LLM”，LLMSELECTOR 实现了 **5% 至 70% 的端到端准确率提升**。即使在预算受限的条件下，异构组合也能以显著更低的总美元成本超越单一旗舰模型。
- **与单提示词路由的本质差异**：单提示词路由无法捕捉节点之间的错误纠正、格式契约传递与任务专长互补；而 LLMSELECTOR 通过节点级依赖诊断，常常自动发现诸如“弱生成器 + 强反思器”或“专长代码模型生成 + 逻辑强模型审查”的非直觉高效组合。

同时，该框架也存在若干重要的研究局限与边界条件：
1. **非单调耦合场景（Non-Monotonicity）**：当复合系统高度依赖多个并行节点之间的**输出多样性（Diversity）**与**错误去相关（Uncorrelated Errors）**时（例如多个弱代理通过辩论相互纠正盲区），把两个节点同时替换为局部单点分数最高的同一个模型，可能导致同质化错误共振，使整体表现不升反降。
2. **诊断器偏差（Judge Bias）**：作为局部评估器的诊断 LLM 若存在系统性偏好（如偏爱长篇幅回答、特定格式或自身同源模型输出），会扭曲 $\hat{q}_k(m)$ 的排序精度。
3. **静态配置 vs. 动态输入难度**：离线编译得到的固定节点模型分配 $\mathbf{m}^*$ 对所有用户请求使用相同模型组合；将其与按单条请求难度动态降级的在线路由（Online Query-Level Routing）及系统级前置缓存调度（如 Preble）结合，是迈向下一代 AI 推理控制面的关键演进方向。

---

## 三、全栈视角：Lecture 14 在课程技术栈中的位置

把 **Preble** 与 **LLMSELECTOR** 放在整个 CS349D 课程架构中，可以清晰看到推理系统控制面的两层正交协同：

1. **自顶向下的决策流（Orchestration → Cluster Routing）**：
   - 在上层应用编排层，**LLMSELECTOR** 决定工作流 DAG 中每个节点 $v_k$ 应当由**哪一种模型规格**执行，确保在预算与端到端延迟约束下最大化质量；
   - 当节点 $v_k$ 选定目标模型并向底层同构 GPU 推理集群发起请求时，**Preble** 接管集群控制面，利用全局前缀树和 **E2 算法**决定将该请求派往**哪一台物理 GPU 副本**，在 KV Prefix Cache 复用与算力队列均衡之间取得最优折中。
2. **承上启下的课程衔接**：
   - **向后衔接 Lecture 15（Agentic Workflows）**：Preble 主要处理单个请求间的前缀共享与负载均衡；而 Lecture 15 的 **Autellix** 与 **Parrot** 进一步打破请求级边界，将完整多步 Agent 程序视为一等调度对象（消除程序级队头阻塞），并在集群层通过 Semantic Variable 显式暴露跨请求数据流 DAG。
   - **横向衔接 MiniEngine Milestone 3**：学生在 Milestone 3 中实现的单机 `RadixCache`（`radix_cache.py`）与 `/cache_stats` 观测接口（`server.py`），正是构建 Preble 式分布式全局前缀路由器的单副本原子基石。
