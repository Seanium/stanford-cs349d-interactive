---
title: L14–L15：集群路由、模型选择与 Agentic 工作流调度
---

当单机推理引擎通过 PagedAttention、Continuous Batching、RadixAttention 与 PD 分离把单卡算力与显存利用率逼近硬件屋顶后，现代 AI 推理基础设施的性能瓶颈迅速上移至**集群控制面（Cluster Control Plane）**与**应用工作流层（Workflow Layer）**。在生产环境中，请求不再是孤立、无状态的单轮问答，而是演化为两类高复杂度形态：其一是跨多副本 GPU 集群分发、携带超长共享前缀或由异构多模型组成的**复合 AI 系统（Compound AI Systems）**；其二是包含多步顺序推理、并行分支探索与外部工具调用的**通用代理程序（Agentic Programs）**。

本讲整合 Stanford CS349D **Lecture 14（Load Balancing & Routing）**与 **Lecture 15（Agentic Workflows）**的全部 4 篇必读论文与 2 篇选读论文，剖析从分布式 KV 局部性路由、复合系统模型分配，到程序级调度与语义数据流编译的系统设计与数学模型，并与同一周期交付的 **CS349D-MiniEngine Milestone 3** 源码实现直接衔接。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L14 · Preble (2407.00023)</div>
    <p>分布式前缀感知调度：全局前缀树 + E2（利用/探索）算法，协同优化跨 GPU 的 KV 缓存命中率与计算负载均衡。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L14 · LLMSELECTOR (2502.14815)</div>
    <p>复合 AI 系统模型选择：基于模块单调性与 LLM 性能诊断，将 $O(M^K)$ 组合优化坍缩为线性复杂度。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L15 · Autellix (2502.13965)</div>
    <p>将整个 Agent 程序提升为一等调度公民：全局进程表 + PLAS/ATLAS 累计服务调度，实现 4×–15× 吞吐提升。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L15 · Parrot (OSDI '24) + MetaGPT / DSPy</div>
    <p>Semantic Variable 暴露应用层数据流 DAG，打通跨请求前缀去重与调度；结合 SOP 多代理与声明式流水线。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span>分布式前缀感知路由与负载均衡：Preble（L14 必读）

> **核心论文**：Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang (UCSD), *Preble: Efficient Distributed Prompt Scheduling for LLM Serving* (`arXiv:2407.00023`).

### (a) 核心瓶颈：跨副本前缀局部性与负载均衡的根本冲突

在 RAG、工具调用规范、Few-Shot 示例与多轮对话场景下，大量请求共享数千至数万 Token 的长前缀。SGLang 的 RadixAttention 与 vLLM 的 Automatic Prefix Caching（APC）已在**单节点**内通过复用前缀 KV Cache 显著削减了 Prefill 阶段计算量。然而，生产环境必然运行在由 $N$ 个推理副本构成的分布式集群上，此时传统负载均衡策略会陷入两难死锁：

- **只看负载的路由（Round-Robin / Least-Loaded）**：将共享同一长前缀的连续请求均匀打散到 $N$ 台 GPU 上。每台 GPU 只能见到约 $1/N$ 的复用机会，导致分布式 KV 缓存命中率断崖式下跌，集群重复执行大量冗余 Prefill 计算，且每台机器的显存被同一份前缀的 $N$ 份副本塞满。
- **只看缓存的路由（Sticky Hashing / Strict Prefix Affinity）**：将前缀哈希到固定某一台 GPU。一旦某个系统提示词或热门文档成为流量热点（Skewed Workload），该副本的等待队列瞬间堆积产生严重的排队延迟，而集群中其余 $N-1$ 台 GPU 却处于空闲状态。

<div markdown="1" class="intuition-box">
<div class="box-label">系统本质：状态感知路由 vs 无状态负载均衡</div>
传统 Web/RPC 集群的负载均衡器假设节点近似无状态（Stateless），最小化瞬时队列深度即可逼近最优。但在 LLM 推理集群中，每个 GPU 副本的 HBM 中驻留着数十 GB 与历史请求强相关的 **KV Cache 状态（Stateful Cache）**。路由决策本质上是在**“避免重复 Prefill 的计算收益”**与**“集中路由带来的排队/显存驱逐代价”**之间做在线权衡。
</div>

### (b) 系统架构与 E2 调度算法

Preble 提出了面向分布式提示词共享的**两级分层调度架构（Hierarchical Scheduling）**：

1. **全局请求级调度器（Global Request-Level Scheduler）**：维护一棵**全局前缀树（Global Prefix Tree）**，记录各个共享前缀当前驻留在哪些 GPU 副本上、前缀 Token 长度、时间窗口内的访问频次与最近访问时间，以及各 GPU 副本的实时计算负载与队列状态。
2. **本地迭代级调度器（Per-GPU Iteration-Level Scheduler）**：运行在各 GPU 副本本地，负责细粒度的 Continuous Batching 执行、本地 KV Cache 内存管理与驱逐，并将关键缓存变更和负载指标异步反馈给全局调度器。

在此基础上，Preble 的核心调度算法为 **E2（Exploitation + Exploration）**，显式协调**利用（KV 复用）**、**探索（负载均衡与热点复制）**与**缓存驱逐**：

- **Exploitation（利用缓存局部性）**：当新请求到达时，全局调度器在前缀树中查找最长匹配前缀。若命中某 GPU 副本且复用该前缀节省的 Prefill 计算量显著高于将该请求派往该副本所增加的排队/执行开销，则直接将其路由至该副本。
- **Exploration（动态热点分裂与负载探索）**：持续监测各副本的实时负载与执行队列。当某热门前缀导致宿主 GPU 过载，或匹配前缀占比过低（未命中后缀占主导）时，E2 触发探索分支——将请求重定向至负载更低的空闲副本，相当于**按需将该热门前缀动态复制到新副本**，从而在吞吐尖峰下平滑分摊热点压力。
- **Eviction-Aware 协同管理**：避免全局路由与本地 LRU 驱逐“互相打架”（例如刚把请求路由过去，目标前缀却因内存抖动被驱逐）。Preble 结合访问频次与前缀计算价值优先保留高复用前缀，防止缓存颠簸（Cache Thrashing）。

### (c) 数学建模：Prefill 节省与排队延迟的路由代价函数

设集群共有 $N$ 个同构推理副本 $g \in \{1,\dots,N\}$。到达请求 $r$ 的输入总长度为 $L_r$，在副本 $g$ 上通过全局前缀树匹配到的已缓存前缀长度为 $h_{r,g} \in [0, L_r]$，则需补算的未命中 Token 数为 $u_{r,g} = L_r - h_{r,g}$。

在给定 GPU 有效算力吞吐 $\Phi_{\text{prefill}}$（或基于实测 Prefill 延迟模型 $T_{\text{prefill}}(u, h)$，其中线性投影部分随 $u$ 线性增长，注意力部分随 $u(h + u/2)$ 增长）下，将请求 $r$ 分配至副本 $g$ 的**预期增量执行与排队总代价**可建模为：

$$
J(r, g) = \underbrace{W_g(\mathcal{Q}_g)}_{\text{副本 } g \text{ 当前排队与批处理等待延迟}} + \underbrace{T_{\text{prefill}}(L_r - h_{r,g},\, h_{r,g})}_{\text{未命中后缀的 Prefill 计算时间}} + \underbrace{\gamma \cdot C_{\text{evict}}(g, L_r - h_{r,g})}_{\text{新增 KV 引发的预期缓存驱逐惩罚}}
$$

进一步考察**静态粘性路由 vs. 热点前缀动态复制**的临界条件：假设某长度为 $L_p$ 的热门前缀以到达率 $\lambda_p$ 涌入，单请求未命中后缀长为 $L_s$。若全部粘性路由到单一副本 $g_1$，其稳态平均等待延迟 $W(\lambda_p)$ 随利用率 $\rho_1 = \lambda_p \cdot \bar{S}_{\text{hit}} \to 1$ 按 $\frac{\rho_1}{1-\rho_1}$ 发散；而将其分流到空闲副本 $g_2$（利用率 $\rho_2 \ll \rho_1$）虽在首个冷启动请求上支付一次额外 Prefill 惩罚 $\Delta T_{\text{cold}} = T_{\text{prefill}}(L_p + L_s, 0) - T_{\text{prefill}}(L_s, L_p)$，但在后续 $k$ 个到达请求上可复用 $g_2$ 的新缓存。只要在观测时间窗 $\Delta t$ 内满足：

$$
\sum_{i=1}^{k} \Big(W_{g_1}(t_i) - W_{g_2}(t_i)\Big) > \Delta T_{\text{cold}} + \gamma \cdot C_{\text{evict}}(g_2, L_p)
$$

E2 算法即应从 Exploitation 切换为 Exploration，触发热点前缀的跨副本复制，从而同时避免尾延迟爆炸与过度复制带来的显存冗余。

### (d) 实证收益与局限权衡

- **实证结果**：在真实负载与到达模式下，基于两款开源 LLM 的分布式评测表明，Preble 相比现有 SOTA 推理系统实现了 **1.5×–14.5× 的平均延迟降低**以及 **2×–10× 的 p99 尾延迟降低**。
- **局限与权衡**：（1）集中式全局前缀树在极高 QPS（每秒数万请求）与海量细粒度分支下可能成为控制面瓶颈，需采用压缩前缀哈希或分区路由器；（2）全局树与本地 GPU 异步同步存在状态陈旧窗口（Staleness），瞬时驱逐可能导致“预期命中实则未命中”的延迟抖动；（3）在 PD 分离架构下（如 NVIDIA Dynamo / Mooncake），前缀路由需进一步耦合 Prefill 节点池与分布式 DRAM/SSD KV 存储池的迁移代价。

<div markdown="1" class="takeaway">
**L14 Seminar 批判讨论题（Preble）**：如果底层集群已部署类似 Mooncake 或 Strata 的跨节点 RDMA 分层 KV 池（任意节点均可通过 RDMA 拉取共享前缀），Preble 的路由目标函数应如何修改？此时“把计算迁往缓存（Move Compute to KV）”与“把缓存拉往空闲算力（Move KV to Compute）”的分界带宽阈值由哪些参数决定？
</div>

---

## <span class="step-badge">Step 2</span>复合 AI 系统的多模型选择优化：LLMSELECTOR（L14 必读）

> **核心论文**：Lingjiao Chen, Jared Quincy Davis, Boris Hanin, Peter Bailis, Matei Zaharia (Stanford / Databricks), *Optimizing Model Selection for Compound AI Systems* (`arXiv:2502.14815`).

### (a) 核心瓶颈：从单模型路由迈向组合爆炸的复合系统分配

传统推理路由研究关注“同模型多副本选哪台 GPU”（如 Preble）或“单次调用选大模型还是小模型”（如 FrugalGPT / RouteLLM）。然而，现实中的高质量 AI 应用普遍采用**复合 AI 系统（Compound AI Systems）**架构——例如 **Multi-Agent Debate（多代理辩论）**、**Self-Refine（生成-反思-修订）**、**Majority Voting** 或 **检索-生成-校验流水线**。

设一个复合系统由 $K$ 个可调用 LLM 的模块 $v_1, \dots, v_K$ 组成，每个模块可从候选模型池 $\mathcal{M} = \{m^{(1)}, \dots, m^{(M)}\}$ 中独立分配一个模型（如 GPT-4o、Claude 3.5 Sonnet、Gemini 1.5 Pro 或开源 8B/70B 模型）。不同模型在子任务上的能力分布存在显著异构性（某模型擅长代码生成，另一模型擅长逻辑挑错），强行让所有模块共用同一个模型不仅成本高昂，而且往往大幅损失最终准确率。然而，寻找全局最优模型分配 $\mathbf{m}^* = (m_1^*, \dots, m_K^*) \in \mathcal{M}^K$ 面临**组合搜索空间爆炸**：共有 $M^K$ 种配置，即使 $M=5, K=8$ 也高达 $390,625$ 种组合，在验证集上逐一端到端评估完全不可行。

### (b) 核心洞察与 LLMSELECTOR 迭代算法

LLMSELECTOR 通过剖析大量主流复合系统的运行规律，提出了两项关键实证与理论洞察，直接破解 $M^K$ 复杂度墙：

1. **端到端性能对模块性能的单调性（End-to-End Monotonicity）**：固定其他所有模块的模型选择 $\mathbf{m}_{-k}$ 不变时，整个复合系统的端到端质量 $Q(m_k, \mathbf{m}_{-k})$ 通常是模块 $k$ 自身局部性能 $q_k(m_k)$ 的单调非减函数。
2. **基于 LLM 的模块级性能准确诊断（LLM-Based Module Diagnosis）**：无需每次改动都跑完整个下游验证流程，可直接利用诊断 LLM 评估各候选模型在单个模块 $k$ 的输入-输出切片上的局部质量 $\hat{q}_k(m)$。

基于上述两点，**LLMSELECTOR** 构造了类似坐标上升（Coordinate Ascent）的高效迭代选择框架：

1. 初始化复合系统的模型分配 $\mathbf{m}^{(0)} \in \mathcal{M}^K$；
2. 在每轮迭代中，依次（或按边际提升优先级）选取一个模块 $k \in \{1,\dots,K\}$，固定 $\mathbf{m}_{-k}$，利用 LLM 性能诊断器在验证子集上评估候选池中各模型 $m \in \mathcal{M}$ 在模块 $k$ 上的局部表现 $\hat{q}_k(m)$；
3. 将模块 $k$ 更新为局部最优（或预算约束下性价比最优）的模型 $m_k^{\text{new}}$，验证端到端增益；
4. 重复上述模块级迭代，直至不再出现显著端到端性能提升。

### (c) 数学建模：复杂度坍缩与精度-成本 Pareto 分配

在带全局成本或延迟预算 $B$ 的生产部署中，复合系统的**模型选择问题（Model Selection Problem, MSP）**形式化为离散约束优化：

$$
\max_{\mathbf{m} \in \mathcal{M}^K} \; Q(m_1, \dots, m_K) \quad \text{s.t.} \quad \sum_{k=1}^{K} c_k(m_k) \le B
$$

其中 $c_k(m_k)$ 表示模块 $k$ 选用模型 $m_k$ 时的平均美元开销（或端到端关键路径延迟）。在单调性假设 $Q(\mathbf{m}) = F\big(q_1(m_1), \dots, q_K(m_K)\big)$（且 $\frac{\partial F}{\partial q_k} \ge 0$）下，搜索复杂度发生根本性坍缩：

- **穷举搜索 API 调用量**：$O(N_{\text{val}} \cdot K \cdot M^K)$（指数级）。
- **LLMSELECTOR API 调用量**：执行 $T$ 轮坐标迭代（通常 $T=1\sim 2$ 即收敛），每轮对每个模块评估 $M$ 个候选模型，总调用量严格按模块数**线性增长**：

$$
\mathcal{C}_{\text{LLMSELECTOR}} = O(T \cdot K \cdot M \cdot N_{\text{val}})
$$

当进一步引入预算拉格朗日松弛（Lagrangian Relaxation）寻找**精度-成本 Pareto 前沿**时，目标转化为无约束加权效用最大化：

$$
\mathcal{L}(\mathbf{m}; \lambda) = Q(m_1, \dots, m_K) - \lambda \sum_{k=1}^{K} c_k(m_k), \quad \lambda \ge 0
$$

在每个模块 $k$ 的局部更新步中，只需在模块 $k$ 的候选模型凸包（Upper Convex Hull）上挑选使边际质量成本比满足 $\frac{\Delta \hat{q}_k}{\Delta c_k} \ge \lambda$ 的最优模型；扫描拉格朗日乘子 $\lambda$ 即可低开销刻画整个复合系统的最优精度-成本 Pareto 边界。

### (d) 实证收益与局限权衡

- **实证结果**：在 Multi-Agent Debate、Self-Refine 等主流复合系统中，结合 GPT-4o、Claude 3.5 Sonnet、Gemini 1.5 等商用与开源模型进行评测，LLMSELECTOR 相比“所有模块统一使用单一最佳模型”取得了 **5% 至 70% 的端到端准确率提升**，且 API 搜索成本仅随模块数线性扩展。
- **局限与权衡**：（1）**非单调耦合场景失效**：当多代理辩论强依赖模型间的**输出多样性（Diversity）**而非单纯个体最强时，把两个辩手都换成同一个“局部最强模型”可能导致共识盲区，反而低于两个互补模型的组合；（2）**诊断器偏差**：若作为模块评估器的 LLM 存在系统性风格偏好（如偏爱冗长输出或自模型偏置），局部估计 $\hat{q}_k$ 会误导全局分配；（3）静态离线编译出的模型分配未随单条输入难度动态变化（与在线 Query-Level Routing 互补）。

<div markdown="1" class="takeaway">
**L14 Seminar 批判讨论题（LLMSELECTOR）**：当一个复合系统包含动态循环（例如 Self-Refine 直到单元测试通过，循环次数 $R$ 取决于模型能力）时，模块 $k$ 换用更强但单次更贵的模型反而可能大幅减少循环次数 $R$，使总成本 $\mathbb{E}[R] \cdot c_k$ 下降。此时静态预算约束 $\sum_k c_k(m_k) \le B$ 应如何重写为期望随机成本模型？
</div>

---

## <span class="step-badge">Step 3</span>把 Agent 程序提升为一等公民：Autellix（L15 必读）

> **核心论文**：Michael Luo, Xiaoxiang Shi, Colin Cai, Tianjun Zhang, Justin Wong et al. (UC Berkeley), *Autellix: An Efficient Serving Engine for LLM Agents as General Programs* (`arXiv:2502.13965`).

### (a) 核心瓶颈：孤立请求视图引发的双重队头阻塞（HoL Blocking）

现代 AI Agent（如 SWE-Agent、ReAct、Tree-of-Thoughts、多智能体规划）本质上是**通用程序（General Programs）**：它们动态发起数十至上百次顺序或并行的 LLM 调用，并在调用间隙执行代码沙箱、搜索引擎、数据库查询与条件分支。然而，当前主流推理引擎（如 vLLM、SGLang 默认配置）以无状态的单次请求（Request）为单位执行 FCFS 调度，完全丢失了调用之间的程序归属与依赖关系。

Autellix 的系统剖析揭示，这种抽象错位会导致端到端程序完成时间（Program Completion Time, PCT）中充斥着极长的累计等待时间，根源在于**双重队头阻塞（Head-of-Line Blocking）**：

1. **调用级队头阻塞（Call-Level HoL Blocking）**：单次短生成请求在队列中被前方超长推理/长输出的单个 LLM 请求阻塞。
2. **程序级队头阻塞（Program-Level HoL Blocking）**：一个只需 2 步 LLM 调用即可完工的短 Agent 程序，在完成第 1 步并短暂执行本地工具后发起第 2 步请求；由于引擎不认识该程序，第 2 步请求被无情地追加到等待队列最尾部，排在大量刚到达或正在执行第 8/9 步的长 Agent 程序之后。短程序在每一步之间反复重新排队，导致其平均端到端延迟被拉长数倍甚至一个数量级！

### (b) 交互体验：FCFS vs. Autellix 程序级调度模拟

在深入 Autellix 调度算法推导之前，通过下方交互面板直观对比传统请求级 FCFS 与 Autellix 程序级调度在短/长 Agent 混合负载下的完成时间差异：

<div class="interactive-widget" data-widget="cs349d-agent-sched"></div>

### (c) 系统架构：全局进程表、PLAS、ATLAS 与局部性路由

Autellix 借鉴操作系统进程管理的经典思想，将整个 **Agent Program 提升为推理引擎的一等公民（First-Class Citizen）**：

- **有状态会话 API 与全局进程表（Global Process Table, `pt`）**：Agent 程序启动时通过轻量级拦截层与 Autellix 建立会话，无需将整个应用重写为静态图语言。全局进程表动态维护每个活跃程序的进程控制块（PCB 语义）：累计已获得 GPU 服务时间、各线程/调用的父子依赖边、排队等待时间与 KV 缓存所在副本映射。
- **PLAS（Program-Level Attained Service）——面向单线程 Agent 程序**：针对顺序执行的单线程 Agent，PLAS 为每个程序维护其历史上已完成调用的**累计已获服务时间**（Attained Service），并据此将程序的下一次 LLM 调用映射至多级反馈队列（MLFQ）。已消耗服务越少的程序拥有越高优先级（可抢占长程序的低优先级调用），从而无需预知总步数（Non-Clairvoyant）即可让短程序迅速贯穿全部步骤；同时结合反饥饿老化机制（Anti-Starvation）保障超长程序进度。
- **ATLAS（Adaptive Thread-Level Attained Service）——面向多线程 DAG Agent 程序**：对于并行展开多条推理路径或并发工具调用的 DAG 型 Agent，如果盲目按单个线程或全局总和计费，会导致两种病态——要么忽略并行度过度惩罚多线程程序，要么让同一 DAG 的部分分支抢跑而把关键路径上的慢分支留在队尾导致 Join 同步点空等。ATLAS 动态追踪调用之间的父子依赖，计算每个节点到达当前步骤的**关键路径累计服务时间（Critical-Path Attained Service）**作为优先级度量，使同一 DAG 的关键依赖链协同推进，最小化整个并行程序的完工时间。
- **数据局部性路由与 KV 交换优化**：在多副本集群中，Autellix 的有状态路由器结合全局进程表将同一程序/线程的后续调用优先路由至仍持有其多轮历史前缀 KV 的 GPU 副本（兼顾负载均衡阈值），并通过定制化的 KV Block 异步换出/换入（Swapping）降低高优先级程序抢占低优先级程序时的重算与换页开销。

### (d) 数学推导：为什么最小累计服务（LAS / PLAS）在重尾 Agent 负载下最优？

在排队论中，如果预知每个程序的总服务时间 $S_i$，最小化平均程序完成时间（$\text{Avg PCT}$）的理论最优策略是 **SRPT（Shortest Remaining Processing Time）**。但 Agent 程序的执行步数由运行时动态工具反馈决定，系统是**非先知的（Non-Clairvoyant）**——只能观测到程序 $i$ 到目前为止已经消耗的累计服务时间 $a_i$。

考虑 M/G/1 排队模型，设 Agent 程序总服务时间 $S$ 服从分布函数 $F(x)$ 与概率密度 $f(x)$。定义其**失效率（Hazard Rate / Completion Rate）**为：

$$
h(x) = \frac{f(x)}{1 - F(x)}
$$

在真实 Agent 工作负载中，程序总耗时呈典型的**重尾分布（Heavy-Tailed Distribution，如 Pareto / Weibull $k<1$ / 超指数分布）**——少数复杂推理或死循环重试程序消耗巨量算力，大量简单工具调用程序迅速结束。重尾分布满足 **DFR（Decreasing Failure Rate，递减失效率）**性质：$h(x)$ 随 $x$ 单调递减。由此可直接推导出条件期望剩余服务时间 $\mathbb{E}[S - a \mid S > a]$ 的单调性：

$$
\mathbb{E}[S - a \mid S > a] = \int_{0}^{\infty} \frac{1 - F(a + t)}{1 - F(a)}\,dt = \int_{0}^{\infty} \exp\!\left(-\int_{a}^{a+t} h(u)\,du\right) dt
$$

当 $h(u)$ 单调递减时，对任意 $a_1 < a_2$ 与 $t > 0$，必有 $\int_{a_1}^{a_1+t} h(u)\,du > \int_{a_2}^{a_2+t} h(u)\,du$，因此：

$$
a_1 < a_2 \implies \mathbb{E}[S - a_1 \mid S > a_1] < \mathbb{E}[S - a_2 \mid S > a_2]
$$

<div markdown="1" class="formula-card">
<div class="box-label">核心定理：DFR 重尾分布下的 LAS / PLAS 最优性与 ATLAS 关键路径递推</div>
在满足 DFR 性质的重尾 Agent 负载下，**已获服务时间 $a$ 越小，期望剩余服务时间 $\mathbb{E}[S-a \mid S>a]$ 越短**。因此，非先知策略 **LAS（Least Attained Service，即 Autellix 的 PLAS 机制）** 在统计意义上等价于 SRPT，在所有非先知调度器中**最小化平均程序完成时间（Avg PCT）**。

对于多线程 DAG 程序 $G = (V, E)$，设节点 $v \in V$ 的实际 GPU 执行时间为 $s(v)$，ATLAS 维护的关键路径累计服务时间递归定义为：

$$
A_{\text{crit}}(v) = s(v) + \max_{u \in \text{pred}(v)} A_{\text{crit}}(u)
$$

其中 $\text{pred}(v)$ 为 DAG 中已完成的前驱调用集合（入口节点 $\max = 0$）。在执行调用 $v$ 时，ATLAS 以其前驱最大关键路径服务 $\max_{u \in \text{pred}(v)} A_{\text{crit}}(u)$（结合动态负载自适应调整）作为优先级键值，确保并行扇出不会错误叠加非关键路径的算力，同时将调度资源集中于缩短整个 DAG 的最长瓶颈链。
</div>

### (e) 实证收益与局限权衡

- **实证结果**：在多种开源 LLM（如 Llama-3 系列）与多样化 Agent 工作负载（单线程 ReAct、多线程规划/代码修复等）上，Autellix 在相同端到端延迟 SLO 下实现了相比 vLLM 等 SOTA 引擎 **4× 至 15× 的程序吞吐量提升**。
- **局限与权衡**：（1）若工作负载并非重尾分布（例如高度均匀的固定步数批处理任务，满足 IFR 递增失效率），LAS 反而会退化为近似处理器共享（Processor Sharing），不如 FCFS 或先到先完成策略；（2）频繁抢占运行中的长上下文请求会导致 KV Cache 换出或重算开销，要求合理的 MLFQ 时间片量子（Quantum）设计；（3）程序间共享的外部工具延迟（如慢速 Web API）不受 GPU 调度控制，若线程在等待工具时释放了 KV 缓存，重新返回时需权衡重算与 CPU DRAM 换入开销。

<div markdown="1" class="takeaway">
**L15 Seminar 批判讨论题（Autellix）**：若一个恶意租户故意把长 Agent 拆分成几十个独立 `session_id` 提交以逃避 PLAS 的累计服务计费（即 Sybil 攻击重置 $a_i = 0$），服务引擎如何兼顾多租户公平隔离与程序级低尾延迟？这与 Lecture 18 的多租户 GPU 资源管理如何衔接？
</div>

---

## <span class="step-badge">Step 4</span>应用层语义变量与数据流协同优化：Parrot（L15 必读）

> **核心论文**：Chaofan Lin, Zhenhua Han, Chengruidong Zhang, Yuqing Yang, Fan Yang et al. (Microsoft Research & SJTU), *Parrot: Efficient Serving of LLM-based Applications with Semantic Variable* (`arXiv:2405.19888`, **USENIX OSDI 2024**).

### (a) 核心瓶颈：请求级 API 墙导致的应用语义丢失

公共 LLM 服务（如 OpenAI 兼容 API）长期以来只暴露“纯文本进、纯文本出”的请求级接口。对于多步 Agent、文档 Map-Reduce 摘要或 Copilot 而言，这一窄接口构成了一道不透明的抽象墙：

- **冗余存储与带宽浪费**：同一应用向 32 个子任务发送相同的 8K 系统提示与背景文档，但底层引擎只能看到 32 个彼此孤立的 HTTP 字符串，难以主动协同规划共享上下文的常驻与批量计算。
- **跨请求依赖盲区**：请求 B 必须等待请求 A 的输出才能发起，而请求 C 与请求 A 属于批处理低优先级任务；公共服务层因缺乏全局数据流视角，无法自动将同一工作流的请求汇聚到同一副本、也无法按应用端到端目标（延迟优先 vs. 吞吐优先）区分调度。

### (b) 核心抽象与系统机制：Semantic Variable 与数据流分析

Parrot 提出了一套极其优雅的编程与服务层统一抽象——**语义变量（Semantic Variable）**：

1. **Prompt 内的变量标注与隐式 DAG 构建**：开发者在编写 Prompt 模板时，直接将输入片段（如共享文档、角色设定）和待生成的输出占位符声明为 Semantic Variable（类似异步数据流中的 Future / Tensor 句柄）。当下游 LLM 请求引用上游请求的 Output Semantic Variable 时，Parrot 客户端无需立即阻塞等待网络往返，而是把带有变量依赖关系的请求图异步提交给服务端，**自动在推理服务层重建完整的应用级数据流 DAG**。
2. **传统编译器数据流分析赋能推理优化**：拿到 Semantic Variable DAG 后，Parrot 得以施展类似编译器优化的跨请求联合变换：
   - **共享前缀去重与上下文分叉（Context Forking）**：识别多个请求共同引用的只读输入 Semantic Variable，只计算并存储一份共享 KV Cache。
   - **两阶段共享注意力（Two-Phase Attention）**：在 Decode 阶段同时服务 $B$ 个共享同一长前缀的分支请求时，常规 PagedAttention 虽避免了显存重复存储，但每个请求在计算 Attention 时仍需从 HBM 重复读取共享前缀的 KV（总读取量随 $B$ 线性放大）。Parrot 将注意力拆分为共享前缀阶段与私有后缀阶段：在共享前缀阶段把 $B$ 个 Query 向量打包为一个矩阵 $[B, d]$，**仅从 HBM 读取一次共享前缀 KV** 即可通过高算术强度的矩阵乘法（GEMM-like）并行完成全部 $B$ 个分支的共享部分注意力，随后再合并各自私有后缀的注意力结果（利用 FlashAttention 的在线 Softmax 归约公式）。
   - **应用目标感知的 DAG 调度与集群亲和放置**：根据应用声明的性能目标（如交互式低延迟 vs. 离线高吞吐），在多副本集群中将共享同一 Semantic Variable 或位于同一 DAG 关键路径的请求**共置（Co-locate）**到同一 GPU 副本，消除跨节点传递中间输出与重算前缀的代价。

### (c) 数学建模：两阶段共享注意力的 HBM 带宽压缩比

考虑一个包含 $B$ 个并发解码分支的 Agent 工作流（例如树搜索或并行角色评审），它们共享长度为 $L_p$ 的只读前置上下文（如代码库或规范文档），各自拥有长度为 $L_s$ 的私有后缀。设单 Token 在全部层上的 KV Cache 字节数为 $S_{\text{kv}}$，忽略远小于 KV 体积的 Query 向量体积：

- **常规 PagedAttention（仅内存去重、未做计算合并）**：每个解码步骤为 $B$ 个请求各自独立扫描全部 $L_p + L_s$ 个 KV Token，单步 HBM 读取总字节数为：

$$
\text{Bytes}_{\text{naive}} = B \cdot (L_p + L_s) \cdot S_{\text{kv}}
$$

- **Parrot 两阶段共享注意力（内存去重 + 带宽去重）**：共享前缀 $L_p$ 在整个 Batch 内只需从 HBM 加载**一次**，随后各请求分别读取各自长度为 $L_s$ 的私有 KV，单步 HBM 读取总字节数降至：

$$
\text{Bytes}_{\text{two-phase}} = (L_p + B \cdot L_s) \cdot S_{\text{kv}}
$$

由此可得在 Memory-Bound 的 Decode 阶段，共享注意力带宽加速上限为：

$$
\text{Speedup}_{\text{BW}} = \frac{B(L_p + L_s)}{L_p + B L_s} = \frac{1 + L_s / L_p}{\frac{1}{B} + L_s / L_p}
$$

当 $L_p \gg L_s$（例如 $L_p = 8192, L_s = 256, B = 32$）时，带宽读取量可缩减超过 **16×**，直接将共享前缀注意力从 Memory-Bound 推向 Compute-Bound！

### (d) 实证收益与 Autellix vs. Parrot 深度对比

Parrot 在多代理协作、长文档 Map-Reduce 与复杂链式推理等典型 LLM 应用上，实现了高达**一个数量级（Order-of-Magnitude）**的端到端吞吐或延迟提升。在 CS349D 的课程脉络中，**Parrot（OSDI '24）**与 **Autellix（2025）**代表了 Agentic Serving 的两种互补哲学：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Parrot（显式语义数据流 / 编译器视角）</h4>
    <ul>
      <li><strong>编程接口</strong>：引入 <code>Semantic Variable</code>，要求应用声明变量读写关系。</li>
      <li><strong>可见性</strong>：提前暴露完整或局部数据流 DAG 与共享变量拓扑。</li>
      <li><strong>核心绝技</strong>：跨请求两阶段共享注意力带宽去重、DAG 亲和放置、流水线异步执行。</li>
      <li><strong>权衡</strong>：优化上限极高，但对存量黑盒 Agent 代码有一定侵入性改造成本；强动态 Python 控制流（如循环终止条件依赖外部解释器）难以完全静态建图。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Autellix（透明程序感知 / OS 视角）</h4>
    <ul>
      <li><strong>编程接口</strong>：通用程序零改造或极轻会话拦截（<code>session_id</code>），兼容任意控制流与工具调用。</li>
      <li><strong>可见性</strong>：非先知（Non-Clairvoyant），运行时通过全局进程表动态观测历史累计服务与父子调用边。</li>
      <li><strong>核心绝技</strong>：PLAS / ATLAS 消除程序级 HoL 阻塞，在重尾 Agent 负载下逼近 SRPT 最优 Avg PCT。</li>
      <li><strong>权衡</strong>：通用性极强，但无法像 Parrot 那样提前预知尚未提交的下游图结构以做前瞻性批合并或预取。</li>
    </ul>
  </div>
</div>

---

## <span class="step-badge">Step 5</span>上层 Agentic 编程范式选读：MetaGPT 与 DSPy（L15 选读）

Lecture 15 的两篇选读论文从**应用编程框架层**解释了为何现代 AI 工作流会呈现出上述极端特征（重度前缀共享、刚性阶段依赖、异构模块组合），为理解基础设施层的演进提供了上游负载画像：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>MetaGPT (2308.00352) — SOP 驱动的多代理装配线</h4>
    <p><strong>核心思想</strong>：Sirui Hong 等人针对纯自由对话式多代理容易发生“级联幻觉（Cascading Hallucinations）”的痛点，将人类软件工程的<strong>标准化作业流程（SOP）</strong>编码为多角色装配线（产品经理 → 架构师 → 项目经理 → 工程师 → QA），强制各角色通过结构化中间产物（PRD、系统设计文档、接口定义、代码模块）通信并交叉验证。</p>
    <p><strong>对推理基础设施的系统含义</strong>：（1）长共享上下文——所有下游角色（架构、编码、测试）均需将上游生成的完整 PRD/接口规范作为共享前缀，直接制造了 Preble 路由与 Parrot 两阶段注意力的黄金优化场景；（2）同步阶段屏障——并行编码子模块必须全部完工才能进入集成测试，形成典型的 DAG Join 关键路径，正是 Autellix ATLAS 调度的核心目标负载。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>DSPy (2310.03714) — 声明式 LM 流水线编译</h4>
    <p><strong>核心思想</strong>：Stanford NLP（Omar Khattab 等人）摒弃脆弱的手写长字符串 Prompt 模板，将 LM 应用抽象为<strong>声明式文本变换计算图</strong>（<code>Signature</code> 定义输入输出契约，参数化 <code>Module</code> 封装 CoT/ReAct/RAG 策略），并引入<strong>编译器（Optimizer）</strong>自动引导生成高质量示范样例（Demonstrations）或微调权重以最大化端到端指标。在基准上，DSPy 编译出的流水线在 GPT-3.5 与 Llama-2-13B-chat 上较标准 Few-Shot 分别提升超 25% 与 65%，较专家手写示范最高提升 5%–46% 与 16%–40%，甚至让 770M T5 与 13B 开源模型匹敌专家编排的 GPT-3.5 链条。</p>
    <p><strong>对推理基础设施的系统含义</strong>：DSPy 将“程序拓扑结构”与“底层模型/Prompt 参数”彻底解耦，天然产出了清晰的模块化 DAG——这使得 <strong>LLMSELECTOR</strong> 可以直接作为 DSPy 的“后端模型分配编译 Pass”，而 <strong>Parrot</strong> 可以作为其“运行时执行引擎”，实现从声明式程序到异构多模型集群的全栈编译优化。</p>
  </div>
</div>

---

## <span class="step-badge">Step 6</span>贯通 CS349D-MiniEngine（Milestone 3）源码实战映射

值得注意的是，Course Schedule 将 **Milestone 3（Chunked Prefill + Radix Prefix Cache）** 的截止日期正好安排在 **Lecture 15（Mon May 18）**。对照 `upstream-miniengine` 仓库中的真实代码结构，我们可以清晰看到单机教学引擎如何一步步演化为本章的四篇前沿生产系统：

| 源码位置（`miniengine/`） | Milestone 3 当前实现机制 | 扩展至 L14–L15 前沿系统的直接演进路径 |
| :--- | :--- | :--- |
| `radix_cache.py` (`RadixCache`, `RadixNode`, `match_prefix`, `inc_lock_ref`, `evict`) | 单 GPU 页对齐前缀树，通过 `ref_count` 锁定在途请求的共享页，池耗尽时按 `last_access` 执行 LRU 驱逐；对应 `bench_cache.py` 的 `shared`（要求 ≥2× 吞吐/TTFT 收益）与 `multiturn`（要求 ≥50% 收益）基准。 | **→ Preble**：在 $N$ 个 MiniEngine 实例前端增加全局前缀树路由器，采集各实例 `/cache_stats` 与队列深度，按 E2 代价函数在缓存命中与负载探索间路由，并同步热点前缀复制。 |
| `scheduler.py` (`Scheduler._step_paged`, `self.waiting = deque()`) | 严格的请求级 FCFS 队列（每次循环检查 `self.waiting[0]` 并用 `pool.num_free` 准入）；**Bonus 扩展**引入解码期内存耗尽时的 **Retraction（驱逐回退）**机制。 | **→ Autellix**：在 `Request`（`core.py`）中增加 `program_id` 与 `parent_call_id` 字段，将 `self.waiting` 替换为按程序累计服务分层的 MLFQ（PLAS/ATLAS），并复用 Bonus 的 **Retraction / Swap** 原语实现高优先级短程序对长程序的优雅抢占！ |
| `server.py` (`/v1/chat/completions`) | 标准无状态 OpenAI HTTP/SSE 单请求接口，每次请求单独送入 `scheduler.add_request()`。 | **→ Parrot & LLMSELECTOR**：在服务端之上暴露 Semantic Variable DAG 提交端点，将共享前缀的多分支打包执行两阶段注意力（或调用 FlashInfer Cascade Attention），并按模块签名动态路由至不同规格的 MiniEngine 模型池。 |

---

## <span class="step-badge">Step 7</span>Seminar 深度思考与定量推演题

{% details 思考题 1：Preble E2 路由代价与热点前缀动态复制临界点计算 %}
**题目**：某集群包含 2 台同构 GPU（$g_1, g_2$），服务一个长上下文 RAG 应用。共享系统+文档前缀长度 $L_p = 8000$ tokens，每个用户提问后缀长度 $L_s = 500$ tokens。假设该 GPU 的 Prefill 计算速率近似为 $\Phi = 40,000\text{ tokens/s}$（忽略二次项简化模型，即补算 $u$ 个 token 耗时 $u / \Phi$），Decode 耗时固定为每请求 $T_{\text{dec}} = 0.20\text{ s}$（独立估算单请求排队模型简化为串行等效服务时间）。
当前热门前缀 $p$ 仅缓存在 $g_1$ 上，且 $g_2$ 完全空闲（$W_{g_2} = 0$）。当突发流量使 $g_1$ 队列中积压了 $Q_1$ 个共享前缀 $p$ 的等待请求时：
1. 若将新到达的请求 $r$ 路由到 $g_1$（命中前缀）与路由到 $g_2$（冷启动重算全前缀），各自的单请求完成时间（等待 + Prefill + Decode）表达式是什么？
2. 仅看单请求贪心决策，$Q_1$ 至少达到多少时，E2 应选择 Explore 将请求分流到 $g_2$（同时把前缀 $p$ 复制到 $g_2$）？
3. 若随后连续还有 $k=10$ 个共享同一前缀 $p$ 的请求到达，考虑分摊冷启动代价后，探索复制的临界积压阈值会如何变化？

**参考解答**：
1. **单请求耗时分解**：
   - 命中前缀时的单请求 Prefill 时间：$T_{\text{hit}} = \frac{500}{40000} = 0.0125\text{ s}$，单请求总服务时间 $S_{\text{hit}} = 0.0125 + 0.20 = 0.2125\text{ s}$。
   - 冷启动未命中时的单请求 Prefill 时间：$T_{\text{cold}} = \frac{8500}{40000} = 0.2125\text{ s}$，单请求总服务时间 $S_{\text{cold}} = 0.2125 + 0.20 = 0.4125\text{ s}$。
   - 路由到 $g_1$ 的预期完成时间：$T(r \to g_1) = Q_1 \cdot S_{\text{hit}} + S_{\text{hit}} = (Q_1 + 1) \times 0.2125\text{ s}$（若按连续批处理并行分摊 Decode，排队延迟主要由 Prefill 串行积压主导，这里按等效单请求排队基线计算）。
   - 路由到空闲 $g_2$ 的预期完成时间：$T(r \to g_2) = 0 + S_{\text{cold}} = 0.4125\text{ s}$。
2. **单请求贪心探索阈值**：
   令 $T(r \to g_1) > T(r \to g_2)$：
   $$
   Q_1 \cdot 0.2125 > S_{\text{cold}} - S_{\text{hit}} = \Delta T_{\text{cold}} = 0.20\text{ s} \implies Q_1 > \frac{0.20}{0.2125} \approx 0.94
   $$
   即只要 $g_1$ 上积压达到 $Q_1 \ge 1$ 个等效串行请求（排队等待时间超过冷启动额外付出的 $0.20\text{ s}$ Prefill 代价），对单请求而言分流到空闲 $g_2$ 已经更划算。
3. **连续突发流量的分摊效应**：
   若后续还有 $k = 10$ 个相同前缀请求到达，把前缀复制到 $g_2$ 后，后续 10 个请求中有约一半（5 个）可在 $g_2$ 上以 $0.0125\text{ s}$ 命中执行，将双卡总吞吐率翻倍；$0.20\text{ s}$ 的一次性冷启动 Prefill 代价被摊薄至每个分流请求仅 $0.20 / 6 \approx 0.033\text{ s}$。因此只要存在持续高到达率且 $g_2$ 显存驱逐惩罚 $\gamma \cdot C_{\text{evict}}$ 可控，Preble 的 E2 应更早触发热点前缀复制以换取集群级吞吐倍增。
{% enddetails %}

{% details 思考题 2：LLMSELECTOR 组合搜索压缩与单调性失效边界分析 %}
**题目**：某复合代码生成系统由 $K=6$ 个模块组成（需求拆解、检索重排、代码初稿、单测生成、静态审查、终稿修复），候选模型池包含 $M=4$ 个异构 LLM。
1. 对比穷举搜索与执行 $T=2$ 轮坐标迭代的 LLMSELECTOR 在验证集大小 $N_{\text{val}} = 100$ 下的模块调用总次数压缩比。
2. 请构造一个具体的复合系统场景，说明 LLMSELECTOR 依赖的“端到端关于模块局部性能的单调性（Monotonicity）”在什么条件下会被破坏，以及系统设计者应如何规避？

**参考解答**：
1. **调用次数对比**：
   - 穷举搜索需遍历全部 $M^K = 4^6 = 4096$ 种配置，每种配置在 $N_{\text{val}}=100$ 条样本上运行 $K=6$ 个模块，总计 $4096 \times 6 \times 100 = 2.4576 \times 10^6$ 次模块调用。
   - LLMSELECTOR 执行 $T=2$ 轮坐标迭代，每轮遍历 $K=6$ 个模块，每个模块在固定上下文切片上评估 $M=4$ 个候选模型（含诊断开销，按每候选一次模块前向估算），模块调用量为 $2 \times 6 \times 4 \times 100 = 4,800$ 次（另加线性规模的 LLM 诊断调用）。搜索开销下降超过 **500×**，且随 $K$ 增长呈指数级优势扩大。
2. **单调性破坏的反例与缓解**：
   - **反例（相关性与多样性冲突）**：在包含 2 个并行求解器 + 1 个聚合裁判的 **Multi-Agent Debate / Majority Voting** 系统中，假设模型 A 的单模块准确率为 80%，模型 B 为 76%。但两个模型 A 的错误高度相关（相关系数 $\approx 0.95$），导致双 A 辩论的联合正确率仅 81%；而模型 A 与模型 B 在不同题型上错误正交（相关系数 $\approx 0.1$），裁判可以从两者差异中识别正确解，联合正确率达 90%。若 LLMSELECTOR 仅基于“单模块独立最高分”贪心替换，会把 (A, B) 替换成 (A, A)，导致端到端质量反而倒退 9%。
   - **缓解策略**：对并行集成/辩论子图不拆分为独立单模块，而是将“并行辩手组”视为一个耦合超模块（Super-Module），或将模块局部评估目标从单一准确率扩展为“边际条件覆盖增益（给定同组其他模型输出后的互补正确率）”。
{% enddetails %}

{% details 思考题 3：Autellix PLAS 平均完成时间收益与 ATLAS 关键路径计算 %}
**题目**：
1. （PLAS vs. FCFS）假设单台 GPU 串行（单批）处理来自 2 个 Agent 程序的步骤：长程序 $P_L$ 共需 10 步、每步耗时 $2\text{ s}$；短程序 $P_S$ 共需 2 步、每步耗时 $2\text{ s}$。$t=0$ 时 $P_L$ 的第 1 步先到，$t=0.1\text{ s}$ 时 $P_S$ 的第 1 步到达（忽略工具执行间隙，每步完成后立即提交下一步，且步骤间可在步边界抢占）。分别计算 **FCFS**（每步到达即排入队尾交替执行）与 **PLAS**（按程序累计已获服务时间最低优先）下 $P_S$、$P_L$ 的完成时间及平均程序完成时间（Avg PCT）。
2. （ATLAS 关键路径）某多线程 Agent DAG 包含 5 个调用节点：入口 `plan`（耗时 $3\text{ s}$），随后并行扇出两个分支 `branch_A`（$2\text{ s}$）与 `branch_B`（$7\text{ s}$），其中 `branch_A` 之后还串行一个工具摘要调用 `sub_A`（$2\text{ s}$），最终汇总节点 `merge` 依赖 `sub_A` 与 `branch_B` 两者完成后执行。计算 `merge` 就绪时 ATLAS 赋予它的关键路径累计服务时间 $A_{\text{crit}}^{\text{pred}}(\text{merge})$，并解释为什么不用所有已完成节点的总耗时之和？

**参考解答**：
1. **FCFS vs. PLAS 定量对比**：
   - **FCFS**：$t=0$ 启动 $P_L$ 第 1 步（$0\to 2\text{ s}$），此时 $P_S$ 第 1 步已在队首；$t=2\text{ s}$ 启动 $P_S$ 第 1 步（$2\to 4\text{ s}$），$P_L$ 第 2 步排在前面；$t=4\text{ s}$ 启动 $P_L$ 第 2 步（$4\to 6\text{ s}$）；$t=6\text{ s}$ 启动 $P_S$ 第 2 步（$6\to 8\text{ s}$），至此 $P_S$ 完成（$\text{PCT}_S = 8 - 0.1 = 7.9\text{ s}$）；随后 $P_L$ 完成剩余 8 步（$8\to 24\text{ s}$，$\text{PCT}_L = 24\text{ s}$）。$\text{Avg PCT}_{\text{FCFS}} = \frac{7.9 + 24}{2} = 15.95\text{ s}$。（若现实中还有多条长程序同时在队中，$P_S$ 每一步都要重新排在全部长程序队列之后，拖尾呈 $O(N_{\text{long}} \cdot \text{steps}_S)$ 线性恶化！）
   - **PLAS**：$t=0$ 启动 $P_L$ 第 1 步（$0\to 2\text{ s}$），完成后 $a(P_L) = 2\text{ s}$，$a(P_S) = 0\text{ s}$。$t=2\text{ s}$ 调度器选 $a$ 最小的 $P_S$ 执行第 1 步（$2\to 4\text{ s}$），完成后 $a(P_S) = 2\text{ s} = a(P_L)$；若按更早未完成/抢占规则或 $P_S$ 稍晚启动继续优先推进（假设平局优先正在活跃的短程序或 $P_L$ 先一步后再推进 $P_S$），即使保守考虑 $t=4\text{ s}$ 给 $P_S$ 第 2 步，$P_S$ 在 $t=6\text{ s}$ 完工（$\text{PCT}_S = 5.9\text{ s}$），$P_L$ 仍在 $t=24\text{ s}$ 完工，$\text{Avg PCT}_{\text{PLAS}} = 14.95\text{ s}$；推广到 $M=10$ 个并发长程序与 1 个短程序时，FCFS 下短程序需等待两轮全队（约 $42\text{ s}$），而 PLAS 下短程序在 $4\sim 6\text{ s}$ 即完工，尾延迟直接压缩 **7×–10×**。
2. **ATLAS 关键路径计算**：
   - `plan` 完成后：$A_{\text{crit}}(\text{plan}) = 3\text{ s}$。
   - 左分支：`branch_A` 完成后 $3 + 2 = 5\text{ s}$；`sub_A` 完成后 $5 + 2 = 7\text{ s}$。
   - 右分支：`branch_B` 完成后 $3 + 7 = 10\text{ s}$。
   - `merge` 就绪时的前驱关键路径服务时间：
     $$
     A_{\text{crit}}^{\text{pred}}(\text{merge}) = \max\big(A_{\text{crit}}(\text{sub\_A}),\, A_{\text{crit}}(\text{branch\_B})\big) = \max(7, 10) = 10\text{ s}
     $$
   - **原因**：所有已完成节点总算力之和为 $3 + 2 + 2 + 7 = 14\text{ s}$。若用总和计费，并行度高的宽 DAG 会被人为虚高惩罚（即使它的实际端到端关键路径非常短），导致并行探索型 Agent 在多级队列中被过早降级而饿死。使用 $\max$ 关键路径度量既反映了程序真实的串行进度瓶颈，又不会惩罚合法的并行加速。
{% enddetails %}

{% details 思考题 4：Parrot 两阶段注意力带宽收益与 MiniEngine 改造设计 %}
**题目**：
1. 某 MetaGPT 代码生成阶段并发运行 $B=32$ 个子模块编码请求，它们共享同一份 $L_p = 4096$ tokens 的架构与接口规范文档，每个请求当前私有后缀长度平均为 $L_s = 256$ tokens。基于第 4 节的 HBM 流量模型，计算 Parrot 两阶段共享注意力相比常规 PagedAttention 在单步 Decode 中的 HBM KV 读取量缩减倍率。
2. 若要基于 `CS349D-MiniEngine` 的 `miniengine/core.py`、`scheduler.py` 与 `radix_cache.py` 实现一个精简版单机 **Mini-Autellix**，需要修改哪 3 个核心数据结构与控制流钩子？

**参考解答**：
1. **HBM 带宽缩减倍率**：
   代入公式 $\text{Speedup}_{\text{BW}} = \frac{B(L_p + L_s)}{L_p + B L_s}$：
   - 分子（常规 PagedAttention）：$32 \times (4096 + 256) = 32 \times 4352 = 139,264$ token-reads。
   - 分母（Parrot 两阶段注意力）：$4096 + 32 \times 256 = 4096 + 8192 = 12,288$ token-reads。
   - 缩减倍率：$\frac{139264}{12288} \approx \mathbf{11.33\times}$。也就是说，即便底层物理页已经通过 RadixCache 实现零显存复制，若内核层面不做两阶段共享注意力合并，HBM 带宽仍会浪费超过 91%！
2. **Mini-Autellix 三处核心改造**：
   - **`core.py`（请求元数据扩展）**：在 `Request` 数据类增加 `program_id: str`、`parent_request_id: str | None` 与 `arrival_time: float` 字段，由 `server.py` 从 HTTP Header（如 `X-Program-Id`）透传。
   - **`scheduler.py`（进程表与优先队列替换）**：新增全局字典 `process_table: dict[str, ProgramState]` 记录每个 `program_id` 的 `attained_service_sec`（在每次 `step()` 统计前向耗时按批内贡献累加）；将 `self.waiting: deque[Request]` 替换为按 `(priority_bucket, arrival_time)` 排序的最小堆（PLAS 多级反馈队列），并在 `pool.num_free` 不足时允许高优先级程序触发 Bonus 中的 **Retraction** 抢占低优先级长程序的 KV 页。
   - **`radix_cache.py`（程序感知驱逐保护）**：在 `RadixCache.evict()` 中引入程序活跃提示——对处于工具调用短暂休眠中的高优先级 `program_id` 前缀节点赋予额外的 LRU 宽限权重，避免该 Agent 在几百毫秒工具返回前其共享对话前缀刚被驱逐而引发全量重算。
{% enddetails %}

---

<div markdown="1" class="next-section">
下一章预告：[Part 8 · L16–L17：Agent 长期记忆与 RL 后训练推理基础设施](../agent-memory-rl-serving/) — 深入 Cartridges 自学习上下文压缩、Mem0/MemGPT 长期记忆架构，以及 HybridFlow (veRL) 与 RLHFuse 如何重塑大规模 RL 后训练推理栈。
</div>
