在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）课程体系中，第 14 讲（Wed May 13：**Load Balancing & Routing**，位于 Week 8，紧接 Lecture 13 的第二次编程作业研讨会，并直接衔接 [Lecture 15：Agent 工作流基础设施](../lec15-agentic-workflows/) 与 [Milestone 3](../milestone3-chunked-radix/) 提交节点）承接 [Lecture 03：现代推理引擎](../lec03-serving-engines/)、[Lecture 06：Prefill-Decode 分离](../lec06-disaggregation/)、[Lecture 08：SGLang 与 RadixArk 生产架构演进](../lec08-sglang-guest/) 与 [Lecture 09：长上下文缓存管理](../lec09-context-management/)，将系统视野从单机引擎内核与单模型并行执行正式抬升至**集群控制面（Cluster Control Plane）与多模型应用编排层（Multi-Model Orchestration Layer）**。

当单张 GPU 或单实例副本已通过 PagedAttention、Continuous Batching、Chunked Prefill、RadixAttention 与 PD 分离逼近硬件屋顶线之后，大规模生产推理的核心瓶颈迅速转移至两类高层路由决策：（1）在由 $N$ 个同构推理副本组成的分布式集群中，如何面对包含数千至数万共享前缀 Token 的现代提示词负载，同时协调**KV Cache 状态复用局部性**（Cache Locality）与 **GPU 算力负载均衡**（Compute Load Balancing）；（2）在由 $K$ 个相互依赖的大语言模型模块构成的**复合 AI 系统**（Compound AI Systems）有向无环图（DAG）中，如何在严格的美元预算与端到端关键路径延迟约束下，从 $M$ 个异构模型池中求解最优的节点级模型分配方案。

本讲围绕 `schedule.js` 指定的两篇必读核心文献展开完整精研、数学推导与工程综合：系统剖析 UCSD WukLab 的分布式前缀感知调度平台 **Preble**（[`arXiv:2407.00023`](https://arxiv.org/abs/2407.00023)）与 Stanford / Databricks / Microsoft Research 等机构的复合系统模型选择框架 **LLMSELECTOR**（[`arXiv:2502.14815`](https://arxiv.org/abs/2502.14815)），打通跨层控制面耦合机理，并落实到 `CS349D-MiniEngine` [Milestone 3](../milestone3-chunked-radix/) 的分布式路由扩展原型与四道定量系统演练。

---

## 1. 第一性原理：推理控制面的双重路由范式与排队论临界推导

在深入两篇论文的具体算法之前，必须先从状态物理属性与排队论建立严格的第一性原理框架，阐明为何传统 Web 微服务负载均衡器与单模型 Prompt 路由器在现代 LLM 生产集群中会系统性失效。

### 1.1 从无状态 Web 路由到有状态集群路由与复合 DAG 编排

传统分布式 Web/RPC 网关（如 Nginx、Envoy、HAProxy）建立在一条核心假设之上：**后端工作节点是无状态（Stateless）且请求间计算独立的**。因此，路由器只需执行轮询（Round-Robin）、最小连接数（Least-Connections）或最短等待队列（Least-Loaded）即可在同构后端间实现接近最优的尾延迟与吞吐。

现代大规模 AI 推理基础设施在两个正交层面上彻底击穿了这一假设：

1. **同模型多副本层（Intra-Model Distributed Replica Routing —— Preble 问题域）**：每张推理 GPU 的 HBM 中都驻留着数十 GB 与历史 Prompt 高度绑定的有状态 KV Cache。将一条携带 $12{,}000$ Token 共享前缀的请求发往“持有该缓存的忙卡 $R_1$”还是“未缓存该前缀的闲卡 $R_2$”，不仅决定本次请求的 Prefill 计算量（差值可达一个数量级），还决定集群显存池中是否发生重复缓存膨胀以及是否触发高价值前缀驱逐（Eviction）。
2. **多模型复合工作流层（Inter-Model Compound Orchestration —— LLMSELECTOR 问题域）**：真实生产应用不再仅由单次独立 LLM 调用构成，而是由多个相互耦合的 LLM 调用节点组成有向无环图 $G = (V, E)$（如 Self-Refine、Multi-Agent Debate、检索-生成-校验流水线）。传统单提示词路由器（Monolithic Prompt Routing，如 FrugalGPT、RouteLLM）仅针对单次查询在一维模型池 $\mathcal{M}$ 中做阈值分类，既无法捕捉上游错误分布向下游传播的依赖耦合，也无法在 $M^K$ 规模的指数级组合空间与 DAG 关键路径约束下寻找全局最优配置。

下表从优化对象、核心状态、决策算法与典型收益四个维度对五类路由范式进行系统对照：

| 路由范式 | 优化对象 | 核心状态与约束条件 | 代表算法与机制 | 典型失效模式或核心收益 |
| :--- | :--- | :--- | :--- | :--- |
| **传统无状态负载均衡** | 同构无状态后端 Worker | 瞬时连接数、等待队列长度 | Round-Robin / Least-Loaded | 在长前缀共享负载下摧毁缓存局部性，有效 HBM 缓存容量缩水至 $1/N$ |
| **严格前缀粘性路由** | 同模型多副本 GPU 集群 | Prompt 前缀哈希或最长匹配 | Consistent Hashing / Sticky Prefix | 偏斜流量下热点 GPU 队列按 M/G/1 爆炸，其余 $N-1$ 张卡算力饥饿 |
| **单模型 Prompt 路由器** | 单次孤立用户请求 | 单条查询难度预测 vs. API 单价 | 分类器 / 级联阈值（RouteLLM、FrugalGPT） | 搜索空间仅 $O(M)$，无法建模多步 DAG 节点耦合、能力互补与关键路径延迟 |
| **Preble（Lecture 14 必读）** | 同模型 $N$ 个带 KV 状态的 GPU 副本 | 全局前缀树命中分布 + 滑动窗口负载 + 显存驱逐代价 | **E2 算法（Exploitation + Exploration）** + 两级分层协同调度 | **平均延迟降低 $1.5\times \text{–} 14.5\times$**，**p99 尾延迟降低 $2\times \text{–} 10\times$** |
| **LLMSELECTOR（Lecture 14 必读）** | 由 $K$ 个模块构成的复合 AI DAG | 节点依赖分布 + 总美元预算 $B$ + DAG 关键路径延迟上限 $L_{\max}$ | 基于端到端单调性与 LLM 诊断器的**坐标上升迭代** | 搜索开销从 $O(M^K)$ 坍缩为 $O(K M)$，**端到端准确率提升 $5\% \text{–} 70\%$** |

### 1.2 Cache-Affinity 与 Compute-Queue Skew 的严格临界推导

考虑一个由 $N$ 台同构 GPU 推理副本组成的分布式集群。当一条总输入长度为 $L_r$ Token 的请求 $r$ 到达集群入口时，假设存在两台代表性候选副本：

- **忙副本 $R_1$（Cache Hit 节点）**：本地 HBM 中已缓存该请求的长度为 $h = \text{HitTokens} \in [0, L_r]$ 的最长前缀，仅需计算长度为 $u = L_r - h$ 的未命中后缀；当前预计排队等待时间为 $W(R_1)$。
- **闲副本 $R_2$（Cold Miss 节点）**：本地未缓存该前缀（命中长度为 $0$），需重算全部 $L_r = h + u$ 个 Token；当前预计排队等待时间为 $W(R_2) \le W(R_1)$。

定义两台副本之间的**排队等待时间差（Queueing Wait Differential）**：

$$\Delta Q \triangleq W(R_1) - W(R_2)$$

#### 第一步：一阶线性 Prefill 速率临界判据

在以线性投影（QKV/Output Projection）与前馈网络（FFN）矩阵乘为主导的中短上下文区间（$L_r < 12\,d_{\text{model}}$），单张 GPU 的有效 Prefill 吞吐速率近似为常数 $T_{\text{prefill\_rate}}$（单位：$\text{tokens/s}$）。此时两条路由路径的预计首字延迟（TTFT）分别为：

$$\text{TTFT}(r \to R_1) = W(R_1) + \frac{L_r - h}{T_{\text{prefill\_rate}}}, \qquad \text{TTFT}(r \to R_2) = W(R_2) + \frac{L_r}{T_{\text{prefill\_rate}}}$$

令将请求派往持有缓存的忙副本 $R_1$ 严格优于派往空闲冷副本 $R_2$（$\text{TTFT}(r \to R_1) < \text{TTFT}(r \to R_2)$），移项消去 $L_r / T_{\text{prefill\_rate}}$，即得分布式前缀路由的**一阶工程临界不等式**：

$$\Delta Q = W(R_1) - W(R_2) < \frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$$

该不等式的物理含义极为直白：右端项 $\frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$ 正是 KV Cache 命中为 GPU **节省下来的绝对 Prefill 计算时间**。只要忙副本 $R_1$ 多出来的排队等待时间 $\Delta Q$ 小于这笔省下的计算时间，**缓存亲和性（Cache Affinity / Exploitation）胜出**；一旦 $\Delta Q$ 越过这一阈值，继续坚持前缀粘性反而比去闲卡重算一遍冷前缀更慢，路由器必须果断转向 **负载均衡探索（Exploration）**。

#### 第二步：计入 Attention 二次项的精确 Prefill 节省模型

当共享前缀进入长上下文区间（例如 $h = 16\text{K} \text{–} 128\text{K}$ Tokens）时，因果自注意力 $QK^\top V$ 的二次计算复杂度不可忽略。对于已缓存前缀长度为 $h$、未命中后缀长度为 $u = L_r - h$ 的增量 Prefill，每个后缀 Token 需要与全部 $h$ 个历史前缀 Token 以及平均 $u/2$ 个因果后缀 Token 计算注意力，因此单次 Prefill 执行时间精确建模为：

$$T_{\text{prefill}}(u, h) = \alpha \cdot u + \beta \cdot u \left(h + \frac{u}{2}\right)$$

其中 $\alpha$ 表征 QKV 投影与 FFN 层的单 Token 线性计算时间，$\beta$ 表征因果注意力的二次项硬件系数。将其分别代入命中副本 $R_1$（参数 $(u, h)$）与冷启动副本 $R_2$（参数 $(h + u, 0)$），可得命中长度 $h$ 实际节省的计算时间：

$$\Delta T_{\text{save}}(h, u) = T_{\text{prefill}}(h + u, 0) - T_{\text{prefill}}(u, h) = \alpha h + \beta \left[\frac{(h+u)^2}{2} - u\left(h + \frac{u}{2}\right)\right] = \alpha h + \frac{1}{2}\beta h^2$$

注意一个关键的代数消元现象：后缀与前缀的交叉注意力项 $\beta u h$ 在两条路径中完全抵消，因此**命中前缀节省的计算时间 $\Delta T_{\text{save}}(h)$ 严格仅取决于已缓存前缀长度 $h$ 本身**，且随 $h$ 呈二次增长。这意味着在长上下文共享负载中，复用超长前缀带来的计算红利被 $h^2$ 项急剧放大，绝不能用盲目的无状态轮询将其挥霍。

#### 第三步：统一时间维度的综合代价与热点复制分摊准则

在生产 GPU 显存受限条件下，向冷副本 $R_2$ 路由新请求除了支付冷启动计算时间 $T_{\text{prefill}}(h+u, 0)$，还可能因为 HBM 空间不足而迫使 $R_2$ 驱逐本地已有的其他前缀缓存，从而对未来请求造成额外重算开销 $C_{\text{evict}}(R_2, r)$。将排队等待、增量计算与显存驱逐全部折算至**统一时间维度（秒）**，即得单副本综合路由代价函数：

$$J(r, g) = W(g) + T_{\text{prefill}}(L_r - h_{r,g},\, h_{r,g}) + \gamma \cdot C_{\text{evict}}(g, r)$$

更进一步，考虑**多请求时间窗口内的跨请求分摊效应**。严格粘性路由（Consistent Hashing）在偏斜流量下之所以会发生尾延迟爆炸，源于经典 M/G/1 排队模型：当热点前缀的到达率 $\lambda_p$ 逼近单卡服务率 $\mu_1$（利用率 $\rho_1 = \lambda_p / \mu_1 \to 1^-$）时，平均等待时间满足 Pollaczek-Khinchine 公式：

$$\mathbb{E}[W(R_1)] = \frac{\lambda_p \, \mathbb{E}[S^2]}{2(1 - \rho_1)} \xrightarrow{\rho_1 \to 1^-} +\infty$$

然而，如果路由器在检测到持续突发流量时主动将一条请求探索路由至闲副本 $R_2$，尽管该单次请求付出了 $\Delta T_{\text{save}}(h)$ 的冷启动代价，但它同时将这份热门前缀的 KV Cache **按需复制**（On-Demand Replication）进了 $R_2$ 的 HBM。假设接下来时间窗内还将连续到达 $k$ 个共享同一前缀的请求，只要跨卡分流节省的累积排队时间满足：

$$\sum_{i=1}^{k} \Big(W_{R_1}(t_i) - W_{R_2}(t_i)\Big) > \Delta T_{\text{save}}(h) + \gamma \cdot C_{\text{evict}}(R_2, r)$$

一次看似“昂贵”的 Exploration 冷启动就会在后续 $k$ 个请求上实现指数级的排队坍缩——双卡共同承载热点前缀使单卡利用率瞬间从 $\rho_1$ 降至 $\rho_1 / 2$，将系统彻底拉离发散奇点。

---

## 2. 必读论文一：Preble —— 分布式前缀感知协同调度（`arXiv:2407.00023`）

> **核心文献**：Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang（UC San Diego / WukLab），*Preble: Efficient Distributed Prompt Scheduling for LLM Serving*，[`arXiv:2407.00023`](https://arxiv.org/abs/2407.00023)（2024；ICLR 2025）。

**Preble** 是首个专门面向**跨请求提示词共享**（Prompt Sharing）设计的分布式大语言模型推理调度平台。论文指出，现有前缀缓存系统（如单机版 SGLang RadixAttention 与 vLLM Automatic Prefix Caching）均局限于单张 GPU 内部优化，而在真实生产环境中 LLM 推理本质上是分布式多卡服务——若缺乏集群级的协同调度，单机缓存收益在扩展至多 GPU 时会因局部性破坏或负载严重倾斜而被迅速吞噬。

### 2.1 现代共享提示词工作负载画像与基线路由失效分析

Preble 对真实生产与学术代表性 LLM 应用的 Prompt 结构进行了系统刻画，指出以下四类高频负载均具有显著的**长公共前缀**与**高度偏斜的访问分布**：

1. **ToolBench（工具调用与函数规范）**：Agent 在每次调用中必须在系统提示词中注入大量工具 API 文档、参数 Schema 与调用范例，不同并发用户围绕热门工具集产生极高比例的数千 Token 前缀重叠。
2. **LooGLE（长文档问答与检索增强）**：多个用户或子查询针对同一篇长篇技术论文、财报或法律卷宗提出不同问题，共享文档上下文可达数万 Token，而个体提问后缀仅数百 Token。
3. **VideoQA（视频/多模态上下文问答）**：围绕同一批视频帧编码或长篇转写文本执行连续多角度问答，共享前缀极长且存在显著的热门视频聚集效应。
4. **Embodied Agent 与多轮对话（Multi-Turn Chat）**：同一会话或智能体轨迹的第 $t$ 轮请求天然以第 $1 \sim t-1$ 轮的完整上下文及系统指令作为前缀，呈现树状或链状持续增长结构。

在此类工作负载下，三类传统分布式路由基线均陷入不可避免的性能退化：

| 基线路由策略 | 工作机制 | 在分布式长前缀偏斜负载下的具体失效机理 |
| :--- | :--- | :--- |
| **Round-Robin / Least-Loaded**（如 vLLM 默认前端） | 轮询或派往当前活跃请求/队列最短的 GPU | 同一共享前缀的连续请求被均匀打散到 $N$ 张 GPU。每张卡仅见到约 $1/N$ 的复用机会，集群重复执行大量冗余 Prefill 计算；同时每张卡的 HBM 都被相同热门前缀的冗余副本占满，集群有效总缓存容量退化为单卡水平（$1/N$）。 |
| **Consistent Hashing / 严格最大前缀粘性** | 将前缀哈希映射到固定 GPU，或无条件发往持有最长匹配的副本 | 一旦流量出现热点偏斜（如大量用户同时访问同一热门文档或工具组），承载该前缀的少数 GPU 队列深度迅速饱和并触发 M/G/1 延迟雪崩，而集群其余 GPU 处于空闲状态。 |
| **早期朴素缓存感知路由**（如早期 SGLang 简单多副本分发） | 仅按静态前缀匹配长度或简单命中率阈值路由，缺乏统一代价模型与淘汰联动 | 无法定量权衡“前缀复用节省的计算时间”与“热点副本新增排队时间 + 显存淘汰代价”，也无法在热点持续过载时自动触发跨卡复制扩容，且易因本地静默驱逐陷入陈旧路由颠簸。 |

### 2.2 两级分层调度架构（Hierarchical Scheduling Mechanism）

为了既拥有集群级的全局前缀与负载均衡视野，又不将集中式路由器拖入每步 $10\text{–}30\text{ ms}$ 的 GPU 迭代关键路径，Preble 设计了**两级分层调度架构（Hierarchical Scheduling Mechanism）**：

```text
                Incoming Requests (ToolBench / LooGLE / VideoQA / Multi-Turn Agents)
                                                │
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────┐
 │                Tier 1: Global Request-Level Scheduler (Preble E2 Router)                 │
 │                                                                                          │
 │  [1] Global Prefix Tree (Radix Index)          [2] Per-Replica Telemetry & Sliding Win   │
 │      [root]                                        ┌─────────┬────────────┬───────────┐  │
 │        ├── "tool_schema (8K)" ──► {R1}             │ Replica │ Prefill/Dec│ Evictable │  │
 │        │      └── "task_A (4K)" ─► {R1, R2}        │   R1    │  High Load │   8% HBM  │  │
 │        └── "doc_corpus (16K)" ──► {R3}             │   R2    │  Low Load  │  64% HBM  │  │
 │      (Node metadata: token len, hit histogram,     │   R3    │  Med Load  │  40% HBM  │  │
 │       sliding-window freq, replica set, recency)   └─────────┴────────────┴───────────┘  │
 │                                                                                          │
 │  [3] E2 Decision Engine (Algorithm 1):                                                   │
 │      • Classify prompt sharing benefit vs. uncached computation                          │
 │      • Exploitation: route to cached GPU if hit saving > queue skew + eviction cost      │
 │      • Exploration : route to lightest GPU (auto-replicating hot prefix on demand)       │
 └────────────────┬─────────────────────────────┬─────────────────────────────┬─────────────┘
                  │ Dispatch (Exploit)          │ Dispatch (Explore/Replicate)│ Dispatch
                  ▼                             ▼                             ▼
 ┌────────────────────────────┐  ┌────────────────────────────┐  ┌────────────────────────────┐
 │ Tier 2: GPU Replica R1     │  │ Tier 2: GPU Replica R2     │  │ Tier 2: GPU Replica R3     │
 │ ┌────────────────────────┐ │  │ ┌────────────────────────┐ │  │ ┌────────────────────────┐ │
 │ │ Local Iteration Sched. │ │  │ │ Local Iteration Sched. │ │  │ │ Local Iteration Sched. │ │
 │ │ (Continuous Batching,  │ │  │ │ (Continuous Batching,  │ │  │ │ (Continuous Batching,  │ │
 │ │  Prefill/Decode Units) │ │  │ │  Prefill/Decode Units) │ │  │ │  Prefill/Decode Units) │ │
 │ └───────────┬────────────┘ │  │ └───────────┬────────────┘ │  │ └───────────┬────────────┘ │
 │             ▼              │  │             ▼              │  │             ▼              │
 │ ┌────────────────────────┐ │  │ ┌────────────────────────┐ │  │ ┌────────────────────────┐ │
 │ │ Local RadixCache + HBM │ │  │ │ Local RadixCache + HBM │ │  │ │ Local RadixCache + HBM │ │
 │ │ (Eviction-Cost Aware)  │ │  │ │ (Replicates Hot Prefix)│ │  │ │ (Paged KV Memory Pool) │ │
 │ └────────────────────────┘ │  │ └────────────────────────┘ │  │ └────────────────────────┘ │
 └─────────────┬──────────────┘  └─────────────┬──────────────┘  └─────────────┬──────────────┘
               └───────────────────────────────┼───────────────────────────────┘
                 Async State Sync: eviction updates, prefix tree deltas, load metrics
```

两级调度器的职责边界清晰正交：

1. **第一级：全局请求级调度器（Global Request-Level Scheduler）**
   - 驻留在集群入口控制面，维护一棵涵盖所有 GPU 副本缓存拓扑的**全局前缀基数树（Global Prefix Radix Tree）**。
   - 树中每个前缀节点除保存 Token 边序列与分支关系外，还维护五类核心元数据：（a）该前缀当前驻留的 **GPU 副本集合** $\mathcal{G}(v) \subseteq \{1, \dots, N\}$；（b）前缀 Token 长度与预估重算时间；（c）基于**滑动时间窗口**（Sliding Window）统计的访问频次与命中直方图（Histogram）；（d）最近访问时间戳（Recency）；（e）驱逐价值估计。
   - 仅在每个新请求抵达时执行一次微秒至亚毫秒级路由决策，负责跨卡流量分发、热点前缀按需复制（Exploration）以及基于全局视图的负载评估。
2. **第二级：本地 GPU 迭代级调度器（Local Per-GPU Iteration-Level Scheduler）**
   - 运行在每张 GPU 的推理引擎实例内部（如基于 SGLang / vLLM 扩展的后端），保留细粒度的**迭代级连续批处理**（Iteration-Level Continuous Batching）与页式本地 RadixCache。
   - 负责单卡上的微批构造、已分配页的锁引用计数管理与本地 KV 驱逐，并将关键负载统计（排队未计算 Token 数、活跃解码批大小、剩余显存页）及节点驱逐事件异步同步回全局调度器。

### 2.3 E2 调度算法深度解析：Exploitation、Exploration 与驱逐代价统一建模

Preble 的核心创新在于其全局调度算法 **E2（Exploitation + Exploration）**。E2 拒绝把缓存命中率与负载均衡当成两个割裂的启发式规则拼凑，而是将**缓存复用收益、GPU 实时算力负载与显存淘汰损失**全部统一到 **GPU 计算时间**（Computation Time）这一共同物理量纲下进行联合决策。

#### （1）请求计算属性划分与提示词感知负载（Prompt-Aware Load）

传统负载均衡器常以“活跃请求条数”衡量 GPU 负载，但 LLM 推理中两条请求的计算代价可能相差百倍：一条完全命中 $16\text{K}$ 前缀、仅剩 $50$ Token 未命中的请求几乎跳过 Prefill 阶段，等效于纯 Decode 负载；而一条同样长度但完全冷启动（Miss）的请求则会独占 GPU Tensor Core 数百毫秒。

Preble 显式将每张 GPU 副本 $g$ 在滑动时间窗口内的工作负载解耦为两类计算单元：

- **Prefill 计算负载 $L_{\text{prefill}}(g)$**：由当前正在执行及排队的请求中**实际未命中（Uncached）Token** 的预计前向计算耗时累加而成；
- **Decode 计算负载 $L_{\text{decode}}(g)$**：由当前运行批中活跃解码请求的显存访存与迭代步开销决定。

借助这一提示词感知负载模型，全局调度器能够准确分辨“看起来排队很多但全都是极短后缀 Hit 的轻量节点”与“表面只有 2 个请求却塞满超长冷 Prefill 的重度拥堵节点”。

#### （2）显存淘汰代价的统一时间量化（Eviction Cost Modeling）

当副本 $g$ 的 HBM 缓存池已满或接近饱和时，若将请求 $r$ 路由至 $g$ 并写入 $u_{r,g}$ 个新 Token 的 KV Cache，必然会挤出 $g$ 上一批处于淘汰优先队列前端的旧前缀节点集合 $\mathcal{E}(g, r)$。盲目忽略这一代价会导致严重后果：为了省下当前请求 $50\text{ ms}$ 的计算，却把一个在未来 $10$ 秒内会被命中 $30$ 次的超长热门前缀踢出显存，进而引发高达数秒的连锁重算。

Preble 将**淘汰代价（Eviction Cost）**严格量化为被驱逐前缀在未来窗口内引发的**期望重算时间**：

$$C_{\text{evict}}(g, r) = \sum_{v \in \mathcal{E}(g, r)} T_{\text{recomp}}(v) \cdot \hat{f}_{\text{hit}}(v, W_{\text{slide}})$$

其中：
- $T_{\text{recomp}}(v)$ 为重新计算节点 $v$ 所对应 KV 状态所需的 GPU Prefill 时间（正比于节点 Token 长度与所在前缀深度）；
- $\hat{f}_{\text{hit}}(v, W_{\text{slide}})$ 为基于滑动时间窗口直方图估计出的节点 $v$ 未来命中频次权重。

由此，原本难以比较的三个异构指标——队列等待、当前增量计算、显存驱逐副作用——被严密地统一在**时间**（秒）量纲中。

#### （3）Exploitation 与 Exploration 的动态切换（Algorithm 1）

当新请求 $r$（Prompt Token 序列长度为 $L_r$）抵达全局调度器时，E2 执行如下判定流程：

1. **全局最长前缀匹配**：在全局基数树中匹配 $r$，定位持有最长公共前缀的节点 $v^*$（命中长度 $h^*$，未命中后缀 $u^* = L_r - h^*$）及其驻留副本集合 $\mathcal{G}(v^*)$。
2. **复用收益阈值判定（Exploitation vs. Exploration 分流）**：
   - 若请求的共享前缀部分占比极低（例如未命中后缀计算成本远大于复用前缀节省的计算时间，典型判据如 $h^* \le u^*$ 或净节省时间低于触发门槛），此时强行追求缓存亲和收益微乎其微，直接进入 **Exploration 分支**：在全集群所有 GPU 中选择提示词感知综合负载（实时负载 + 驱逐代价）最低的副本 $g_{\text{min}}$，避免无意义地把大计算量后缀堆压到缓存热区节点。
   - 若请求具备显著的前缀共享收益（如 $h^* > u^*$ 且 $\mathcal{G}(v^*) \ne \emptyset$），E2 首先评估 **Exploitation 候选集** $\mathcal{G}(v^*)$ 内的最优持有副本 $g_{\text{hit}}^* = \arg\min_{g \in \mathcal{G}(v^*)} J(r, g)$，同时对比集群中负载最轻的**非持有冷副本** $g_{\text{cold}}^* = \arg\min_{g \notin \mathcal{G}(v^*)} J(r, g)$。
3. **热点过载检测与按需前缀复制（Auto-Scaling Hot Prefixes）**：
   - 只要持有缓存的副本 $g_{\text{hit}}^*$ 满足 $J(r, g_{\text{hit}}^*) \le J(r, g_{\text{cold}}^*)$（即复用节省的 Prefill 计算量仍压过排队倾斜差与局部压力），E2 执行 **Exploitation**，将请求路由至 $g_{\text{hit}}^*$，最大化集群缓存命中率。
   - 一旦偏斜突发流量导致 $g_{\text{hit}}^*$ 队列持续积压、令 $J(r, g_{\text{hit}}^*) > J(r, g_{\text{cold}}^*)$（或窗口内监测到该热点前缀负载已超出当前持有副本集合的总吞吐承载上限），E2 立即触发 **Exploration**：将请求派往负载最轻且淘汰代价最低的副本 $g_{\text{cold}}^*$。
   - $g_{\text{cold}}^*$ 执行完整 Prefill 后，该热门前缀的自然副本便驻留在 $g_{\text{cold}}^*$ 的本地 HBM 中；全局前缀树随即更新节点映射 $\mathcal{G}(v^*) \leftarrow \mathcal{G}(v^*) \cup \{g_{\text{cold}}^*\}$。此后抵达的共享前缀请求自动在扩充后的副本集合 $\mathcal{G}(v^*)$ 中实现**高命中 + 均衡分摊**。当热点流量回落时，多余副本上的前缀会随滑动窗口热度衰减被自然淘汰，实现完全无中心人工干预的**热门前缀弹性扩缩容**。

下面给出贴合 Preble 论文 Algorithm 1 核心控制流的 E2 全局调度伪代码：

```python
def e2_global_schedule(req, global_radix_tree, gpu_replicas, window_stats):
    """Preble E2 (Exploitation + Exploration) 全局请求级调度算法核心逻辑"""
    L = len(req.prompt_tokens)
    # 1. 在全局前缀基数树中执行最长前缀匹配
    match_node, h_max = global_radix_tree.longest_prefix_match(req.prompt_tokens)
    u_min = L - h_max
    cached_gpus = match_node.replica_set if match_node is not None else set()

    # 2. 定义统一时间维度的候选 GPU 综合代价函数 J(req, g)
    def eval_cost(g, hit_len):
        uncached_len = L - hit_len
        wait_t = g.estimate_queue_wait(window_stats)               # 提示词感知排队延迟 W(g)
        prefill_t = g.estimate_prefill_time(uncached_len, hit_len) # 增量 Prefill 耗时
        evict_t = g.estimate_eviction_cost(uncached_len, window_stats)  # 预期重算淘汰代价
        return wait_t + prefill_t + evict_t

    # 3. Exploration 快速通道：无有效共享前缀，或未命中后缀占主导（h_max <= u_min）
    if not cached_gpus or h_max <= u_min:
        best_gpu = min(gpu_replicas, key=lambda g: eval_cost(g, hit_len=g.hit_len(req)))
        global_radix_tree.register_prefix(req.prompt_tokens, best_gpu.id)
        return best_gpu

    # 4. 对比 Exploitation 最优缓存副本 vs. Exploration 最优低负载冷副本
    best_hit_gpu = min(cached_gpus, key=lambda g: eval_cost(g, hit_len=h_max))
    cost_exploit = eval_cost(best_hit_gpu, hit_len=h_max)

    non_cached_gpus = [g for g in gpu_replicas if g not in cached_gpus]
    if not non_cached_gpus:
        return best_hit_gpu

    best_cold_gpu = min(non_cached_gpus, key=lambda g: eval_cost(g, hit_len=g.hit_len(req)))
    cost_explore = eval_cost(best_cold_gpu, hit_len=best_cold_gpu.hit_len(req))

    # 5. 热点按需复制决策：仅当排队倾斜+压力超过冷启动重算+淘汰代价时，向外探索并复制前缀
    if cost_explore < cost_exploit:
        chosen = best_cold_gpu
        # 探索成功后，该热门前缀自动复制到 chosen，扩大其可用副本集
        global_radix_tree.register_prefix(req.prompt_tokens, chosen.id)
    else:
        chosen = best_hit_gpu

    return chosen
```

#### （4）协同淘汰与反缓存颠簸机制（Eviction Coordination & Anti-Thrashing）

分布式有状态路由中最隐蔽的系统级故障是**全局路由与本地淘汰“互相打架”**：全局路由器依据树中记录认为副本 $R_1$ 持有热门前缀 $P$ 而将一批请求发往 $R_1$，但在此间隙 $R_1$ 本地朴素 LRU 淘汰器恰好因为一条刚抵达的一次性超长后缀（One-Shot Long Suffix）把 $P$ 驱逐了。结果本以为“几乎零 Prefill”的请求瞬间变成全量冷启动，引发队列突增与新一轮显存抢占——即**缓存颠簸（Cache Thrashing）**。

Preble 通过三道防线消除协同颠簸：
1. **本地价值感知淘汰**：本地驱逐不再盲目仅看时间顺序（纯 LRU），而是结合前缀长度（重算成本）与滑动窗口访问热度，拒绝让低复用价值的一次性长后缀污染高价值共享前缀；
2. **显存水位前置避让**：全局代价函数中显式包含 $C_{\text{evict}}(g, r)$，当副本 $R_1$ 的可驱逐缓存均为高价值节点时，全局调度器自动提高向 $R_1$ 写入新前缀的代价，提前把新增冷前缀引流至空闲显存充足的副本；
3. **增量状态异步同步与乐观占位**：本地节点发生前缀淘汰后异步上报全局树摘除对应副本标记；同时全局路由器在派发新请求时即乐观更新负载账本，避免在网络/同步 RTT 窗口内将过多突发请求同时砸向同一副本。

### 2.4 实验评测配置、核心结果与工业路由器横向对比

Preble 在多卡 **NVIDIA H100** 与 **NVIDIA A6000** 分布式集群上，覆盖中等规模与超大规模开源模型（**Mistral-7B** 与 **Llama-3-70B**），在 **ToolBench**、**LooGLE**、**VideoQA** 以及多轮/偏斜到达模式真实轨迹上，与当时 SOTA 推理系统（vLLM 分布式部署、SGLang 原生多副本配置、Round-Robin、Least-Loaded 及 Consistent Hashing）进行了全面评测：

- **端到端平均延迟**：相比 SOTA 分布式推理基线实现了 **$1.5\times$ 至 $14.5\times$ 的平均延迟降低**。在前缀共享比例高且请求长度大的 ToolBench / VideoQA 负载中，增益最为显著。
- **尾延迟收敛能力**：实现了 **$2\times$ 至 $10\times$ 的 p99 尾延迟降低**，彻底消除了严格前缀粘性路由在偏斜突发下的长尾雪崩。
- **扩展性与消融验证**：消融实验表明，去掉 E2 的 Exploration 热点复制会导致偏斜负载下尾延迟急剧恶化；去掉 Eviction Cost 建模则会在高显存压力下触发频繁缓存颠簸，使吞吐与延迟双双回退。

将 Preble 置于整个 CS349D 课程已学过的工业级分布式前缀路由器谱系中进行横向对比，可以清晰看到其学术奠基价值与后续工程演化脉络：

| 系统 | 所属课程章节 | 全局索引数据结构 | 负载与缓存折中机制 | 跨节点 KV 传输方式 |
| :--- | :--- | :--- | :--- | :--- |
| **Preble** | **Lecture 14（本讲）** | 全局前缀基数树（Global Prefix Radix Tree） | E2 算法：统一时间量纲（队列等待 + 增量 Prefill + 淘汰重算代价）与热点按需复制 | 无跨卡 KV 搬运，通过 Exploration 在冷卡就地重算完成按需复制 |
| **SGLang Cache-Aware Router** | [Lecture 08](../lec08-sglang-guest/) | 近似全局 Radix 树（Rust 轻量前缀树 + 异步同步） | 缓存匹配度阈值 + 队列负载水位动态切换（Balance-Abs / Balance-Rel 阈值门控） | 依赖路由亲和；配合 Mooncake/HiCache 可选分层拉取 |
| **NVIDIA Dynamo KV-Aware Router** | [Lecture 06](../lec06-disaggregation/) | 分布式 KV Block Hash 重叠索引 | 重叠块收益 + Worker 实时队列深度综合打分，与 SLA Planner 联动扩缩 P/D 池 | 支持通过 **NIXL** 经 NVLink/RDMA 零拷贝跨节点传输 KV 块 |
| **Mooncake Conductor** | [Lecture 09](../lec09-context-management/) | 全局分布式 KVCache 存储池目录 | KVCache-Centric 调度 + 早期拒绝过载预测，直接从远端 CPU/DRAM/SSD 池拉取 | 基于 RDMA 的分布式 KVCache 池异步拉取，解耦算力与缓存存储 |

---

## 3. 必读论文二：LLMSELECTOR —— 复合 AI 系统的节点级模型选择优化（`arXiv:2502.14815`）

> **核心文献**：Lingjiao Chen, Jared Quincy Davis, Boris Hanin, Peter Bailis, Matei Zaharia（Microsoft Research / Stanford / Princeton / UC Berkeley / Databricks），*Optimizing Model Selection for Compound AI Systems*，[`arXiv:2502.14815`](https://arxiv.org/abs/2502.14815)（2025；ICML 2025）。

如果说 Preble 解决了“**同一模型在 $N$ 张物理 GPU 间如何做状态感知负载均衡**”，那么 **LLMSELECTOR** 则将路由问题提升至更高抽象层级：当生产级 AI 应用由多个相互协作的 LLM 模块编排成复杂工作流时，系统应当如何为工作流中的**每一个独立模块**分配最优模型规格？

### 3.1 从单提示词路由向复合 AI 系统（Compound AI Systems）的范式跃迁

近年来的前沿 AI 工程实践反复证明，将多个 LLM 调用与外部工具、验证器、检索器组合成**复合 AI 系统（Compound AI Systems）**，其推理上限远高于单次调用单个庞大单体模型。生产中最常见的复合拓扑范式包括：

- **Self-Refine（生成-反思-修订）**：初稿生成器（Generator）产出候选解答或代码，批评模块（Critic / Feedback）诊断逻辑漏洞或边界缺陷，修订模块（Refiner）综合反馈迭代修正输出。
- **Multi-Agent Debate（多代理辩论）**：多个智能体并行给出独立推理路径，随后在多轮交互中互相质疑反驳，最终由裁判模块（Judge / Aggregator）综合裁决。
- **Majority Vote / Best-of-N 与代码验证流水线**：并行采样多条候选解，结合单元测试执行器、打分裁判或聚合器筛出最终结果。

```text
  [范式 A：传统单提示词路由 (Monolithic Prompt Routing, 如 FrugalGPT / RouteLLM)]
  User Query ──► [ 1D Router ] ──► 选 1 个模型 m ∈ {Small, Large} ──► Final Answer
  • 搜索空间：|M| = M （线性、无跨模块误差耦合）

  [范式 B：复合 AI 系统 DAG 节点级路由 (LLMSELECTOR)]
                                ┌──► [模块 v2: 正方辩手 m2] ──┐
  Input ──► [模块 v1: 问题拆解 m1] ─┤                           ├──► [模块 v4: 终审裁判 m4] ──► Output
                                └──► [模块 v3: 反方质疑 m3] ──┘
  • 搜索空间：|M|^K = M^K （例如 M=5, K=8 时高达 390,625 种配置！）
  • 核心难点：上游模块输出分布直接改变下游模块输入分布，且各模型在不同子任务上专长异构
```

实证研究表明，为复合系统做模型选择面临三大工程现实：

1. **“全节点统一使用最强旗舰模型”并非最优解**：不同模型在子任务维度上存在显著的**能力异构性（Capability Heterogeneity）**。例如，某模型在代码生成语法完整性上占优，另一模型在长程数学漏洞审查上更敏锐，第三款模型则在指令格式遵循与信息聚合上更稳健。把整个工作流所有节点硬编码为同一个所谓“最贵/最强”的单一模型，往往不仅美元成本居高不下，其端到端任务准确率反而大幅落后于“专才混搭”的异构模型配置。
2. **模块间分布耦合（Inter-Module Coupling）**：在 DAG 中，改变上游节点 $v_i$ 的模型会直接改变其输出文本的风格、详细度与错误模式，进而改变下游节点 $v_j$ 实际看到的输入分布。因此不能脱离当前流水线上下文，仅凭外部公开榜单（如单点 MMLU 排名）静态拍脑袋指派模型。
3. **组合空间指数爆炸与计算难解性**：设复合系统包含 $K$ 个可独立配置模型的模块 $V = \{v_1, \dots, v_K\}$，候选模型池为 $\mathcal{M} = \{m^{(1)}, \dots, m^{(M)}\}$。合法模型分配向量 $\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K$ 的总数高达 **$M^K$**。论文在理论上严格证明，一般形式下的复合系统模型选择问题（Model Selection Problem, MSP）在计算上是难解的（Intractable）。即便在中等规模设定（如 $M = 5$ 个候选模型、$K = 8$ 个模块、验证集 $N_{\text{val}} = 200$）下，穷举搜索需要运行 $5^8 \times 8 \times 200 = 6.25 \times 10^8$ 次模块调用，在时间与 API 预算上完全不可行。

### 3.2 形式化建模：Model Selection Problem（MSP）与预算/关键路径约束

给定一个复合 AI 系统有向无环图 $G = (V, E)$（$|V| = K$）、候选模型集合 $\mathcal{M}$（$|\mathcal{M}| = M$）以及规模为 $N_{\text{val}}$ 的验证数据集 $\mathcal{D}_{\text{val}}$。记采用模型分配方案 $\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K$ 时，系统在验证集上的期望端到端质量指标为 $Q(\mathbf{m})$（如精确匹配率、代码单元测试通过率 Pass@1 或人类偏好胜率），节点 $k$ 选用模型 $m_k$ 时的平均单次美元成本为 $c_k(m_k)$，平均执行延迟为 $\ell_k(m_k)$。

- **基础无约束模型选择问题（Quality-Maximizing MSP）**：

$$\mathbf{m}^* = \arg\max_{\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K} \; Q(m_1, \dots, m_K)$$

- **生产级预算与端到端 SLA 联合约束 MSP**：

$$\max_{\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K} \; Q(m_1, \dots, m_K)$$

$$\text{s.t.} \quad \sum_{k=1}^{K} c_k(m_k) \le B, \qquad \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k) \le L_{\max}$$

其中 $B$ 为单次端到端工作流允许的最大美元成本预算，$L_{\max}$ 为端到端延迟 SLA 上限，$\text{Paths}(G)$ 表示从 DAG 入口到出口的所有有向路径集合。与串联线性成本不同，延迟约束由 DAG 的**关键路径**（Critical Path）决定，这为并行分支的异构延迟调度打开了关键的优化空间。

### 3.3 两大核心实证洞察与单调性理论基础

为了打破 $O(M^K)$ 的组合诅咒，LLMSELECTOR 团队对大量主流复合 AI 系统展开了系统的理论分析与实证检验，提炼出两条支撑线性时间优化的核心规律：

#### 洞察一：端到端性能关于单模块性能的单调性（End-to-End Monotonicity）

在绝大多数设计合理的复合 AI 工作流中，当固定其余 $K - 1$ 个模块的模型配置 $\mathbf{m}_{-k}$ 不变时，整个系统的端到端质量 $Q(m_k, \mathbf{m}_{-k})$ 通常是模块 $k$ 自身局部性能 $q_k(m_k \mid \mathbf{m}_{-k})$ 的**单调非减函数**：

$$q_k(m_k' \mid \mathbf{m}_{-k}) \ge q_k(m_k \mid \mathbf{m}_{-k}) \implies Q(m_k', \mathbf{m}_{-k}) \ge Q(m_k, \mathbf{m}_{-k})$$

若将端到端性能表示为各模块在条件输入分布下局部性能的复合映射 $Q(\mathbf{m}) = F\big(q_1(m_1), \dots, q_K(m_K)\big)$，则单调性意味着对于每个坐标维度 $k \in \{1, \dots, K\}$ 均满足偏单调条件 $\frac{\partial F}{\partial q_k} \ge 0$。物理直觉十分清晰：在保持反思器与裁判不变时，生成器初稿质量越高、或者在保持生成器不变时批评器抓 Bug 越精准，最终端到端输出质量通常只增不减。

#### 洞察二：基于 LLM 的模块级局部诊断（LLM-Based Module-Wise Diagnosis）

即便存在单调性，如果每评估一个候选模型 $m \in \mathcal{M}$ 在节点 $k$ 上的表现都必须将其输出传给所有下游节点跑完整个 DAG，开销依然可观，且对于上游中间节点而言，往往缺乏人工标注的中间层真值标签（Intermediate Ground Truth）。

LLMSELECTOR 发现，可以直接利用一个**诊断 LLM（Diagnostic LLM / Evaluator）**，结合全局任务目标与当前工作流切片上下文，对节点 $k$ 在各候选模型 $m \in \mathcal{M}$ 上生成的局部输入-输出对进行精准评估，输出局部性能估计值 $\hat{q}_k(m \mid \mathbf{m}_{-k})$。这种方法无需重跑全部下游链路，也不依赖昂贵的人工中间标注，即可高保真地排序同一模块下不同候选模型的真实优劣。

#### 理论保证与搜索复杂度坍缩

论文在单调性与局部诊断误差有界的假设下给出了严格的理论保证（Monotonicity & Query Complexity Theorems）：

- 当复合系统的端到端性能关于各模块局部性能满足单调性（及可分/弱交互结构条件），且诊断器排序与真实局部性能一致（或误差受限于 $\epsilon$）时，基于模块级坐标上升的贪心迭代能够以极高概率恢复**全局最优（或 $\epsilon$-近最优）模型配置**；
- 更重要的是，优化所需的总模型评估调用量彻底摆脱了关于模块数 $K$ 的指数依赖，严格**线性扩展（Linear Scaling）**：

$$\mathcal{C}_{\text{Exhaustive}} = O\!\left(N_{\text{val}} \cdot K \cdot M^K\right) \quad \Longrightarrow \quad \mathcal{C}_{\text{LLMSELECTOR}} = O\!\left(T \cdot K \cdot M \cdot N_{\text{val}}\right)$$

其中 $T$ 为外层坐标迭代轮数。实证表明，通常仅需 $T = 1 \text{–} 2$ 轮完整扫描即可迅速收敛至高质量配置，从而将数十万次乃至数百万次端到端流水线调用压缩至数千次局部评估。

### 3.4 LLMSELECTOR 算法流程与预算/关键路径 Slack 感知扩展

基于上述两大洞察，**LLMSELECTOR** 构建了通用的坐标上升迭代框架（Algorithm 1），既支持追求极致准确率的无约束模式，也可无缝扩展至生产级预算与延迟双约束场景。

#### （1）核心坐标迭代流程（Algorithm 1）

1. **初始化配置**：选定初始模型分配向量 $\mathbf{m}^{(0)} = (m_1^{(0)}, \dots, m_K^{(0)}) \in \mathcal{M}^K$（如全员默认基准模型或最低成本模型），在验证集 $\mathcal{D}_{\text{val}}$ 上运行初始端到端流水线以缓存各模块的输入上下文切片。
2. **逐模块局部切片诊断**：在第 $t$ 轮外层迭代中，依次遍历模块 $k = 1, \dots, K$：
   - 固定其余所有模块的当前模型分配 $\mathbf{m}_{-k}$；
   - 提取模块 $k$ 在验证样本上的实际输入切片 $\{x_k^{(i)}\}_{i=1}^{N_{\text{val}}}$，并行调用候选模型池中的全部 $M$ 个模型生成局部候选输出；
   - 调用诊断 LLM 评估每个候选模型 $m \in \mathcal{M}$ 在节点 $k$ 上的局部质量得分 $\hat{q}_k(m \mid \mathbf{m}_{-k})$。
3. **节点更新与约束裁决**：
   - **无约束准确率优先模式**：直接贪心选取局部诊断得分最高的模型 $m_k^{\text{new}} = \arg\max_{m \in \mathcal{M}} \hat{q}_k(m \mid \mathbf{m}_{-k})$；
   - **预算与关键路径 SLA 联合约束模式**：引入拉格朗日乘子 $\lambda \ge 0$（成本影子价格）与 $\mu \ge 0$（关键路径延迟影子价格），构造松弛目标函数：

$$\mathcal{L}(\mathbf{m}; \lambda, \mu) = Q(\mathbf{m}) - \lambda \sum_{k=1}^{K} c_k(m_k) - \mu \cdot \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k)$$

   在固定 $\mathbf{m}_{-k}$ 单步更新模块 $k$ 时，计算将模块 $k$ 切换至候选模型 $m$ 引发的**DAG 关键路径边际延迟变化** $\Delta L_{\text{crit}}(k, m) = L_{\text{crit}}(m, \mathbf{m}_{-k}) - L_{\text{crit}}(\mathbf{m}^{\text{cur}})$，并在可行域内选择最大化局部效用 $\hat{q}_k(m \mid \mathbf{m}_{-k}) - \lambda c_k(m) - \mu \Delta L_{\text{crit}}(k, m)$ 的模型。
4. **端到端验证与收敛终止**：若更新后的配置在端到端验证集上带来正增益（或满足预算/延迟可行性提升），则接受更新并刷新受影响的下游输入切片；当整轮扫描完所有 $K$ 个模块后不再产生任何端到端增益时，算法终止并输出最优分配 $\mathbf{m}^*$。

#### （2）DAG 关键路径与并行分支 Slack 的工程红利

上述拉格朗日关键路径项揭示了一项极易被直觉忽视的架构红利——**非关键分支时间松弛余量（Branch Slack）的“零延迟”变现**：

- 若模块 $k$ 位于当前 DAG 的**关键路径**（Critical Path）上，则更换更慢的模型会直接导致 $\Delta L_{\text{crit}} = \ell_k(m) - \ell_k(m_k^{\text{cur}}) > 0$，受到乘子 $\mu$ 的严格惩罚，路由优化器倾向于在此类节点优先配置低 TTFT / 高生成速率的模型；
- 若模块 $k$ 位于某条较快的**非关键并行分支**上（例如 Multi-Agent Debate 中两个并行辩手分支，分支 A 耗时 $2.0\text{ s}$、分支 B 耗时 $0.7\text{ s}$），则分支 B 拥有高达 $1.3\text{ s}$ 的免费 **Slack**。只要给分支 B 升级后的强模型（如长思维链推理模型）延迟满足 $\ell_B(m) \le 2.0\text{ s}$，其关键路径边际延迟增量严格为 **$\Delta L_{\text{crit}} = 0$**！优化器可以在**不增加一毫秒端到端 SLA 延迟**的前提下，用这笔闲置时间白白换取显著的准确率跃升。

```python
def llmselector_optimize(
    dag_modules,          # K 个拓扑有序模块 [v_1, ..., v_K]
    model_pool,           # M 个候选模型 [m^(1), ..., m^(M)]
    val_dataset,          # 验证集 D_val (N_val 条样本)
    diagnostic_llm,       # 模块级诊断 LLM 评估器
    max_rounds=2,         # 典型收敛轮数 T = 1 ~ 2
    lam_cost=0.0,         # 美元预算拉格朗日乘子 λ (无约束时为 0)
    mu_lat=0.0,           # 关键路径延迟拉格朗日乘子 μ (无约束时为 0)
):
    """LLMSELECTOR 坐标上升模型选择算法（含可选预算与关键路径约束）"""
    # 1. 初始化默认模型分配 f_0 = (m_1^(0), ..., m_K^(0))
    alloc = {v.id: model_pool[0] for v in dag_modules}
    best_e2e_score, cached_inputs = run_e2e_dag(dag_modules, alloc, val_dataset)

    for _round in range(max_rounds):
        improved = False
        for v in dag_modules:
            # 固定其余模块 m_{-k}，提取当前模块 v 在验证集上的局部输入切片
            local_inputs = cached_inputs[v.id]
            base_crit_lat = compute_critical_path_latency(dag_modules, alloc)

            best_m = alloc[v.id]
            best_utility = -float("inf")

            # 仅对当前模块评估全部 M 个候选模型（无需每次重跑完整下游 DAG）
            for m in model_pool:
                local_outputs = v.run_batch(m, local_inputs)
                q_hat = diagnostic_llm.score_module(v.spec, local_inputs, local_outputs)

                # 计算关键路径边际延迟增量 ΔL_crit（非关键分支在 Slack 内为 0）
                trial_alloc = {**alloc, v.id: m}
                delta_crit_lat = max(
                    0.0,
                    compute_critical_path_latency(dag_modules, trial_alloc) - base_crit_lat,
                )
                utility = q_hat - lam_cost * v.avg_cost(m) - mu_lat * delta_crit_lat

                if utility > best_utility:
                    best_utility = utility
                    best_m = m

            # 端到端验证是否带来真实增益，确认后更新配置并刷新下游缓存输入
            if best_m != alloc[v.id]:
                cand_alloc = {**alloc, v.id: best_m}
                cand_score, cand_inputs = run_e2e_dag(dag_modules, cand_alloc, val_dataset)
                if cand_score >= best_e2e_score:
                    alloc = cand_alloc
                    best_e2e_score = cand_score
                    cached_inputs = cand_inputs
                    improved = True

        if not improved:
            break

    return alloc, best_e2e_score
```

### 3.5 评测基准、实验结论与三大边界局限

LLMSELECTOR 在多类代表性复合 AI 架构（**Self-Refine**、**Multi-Agent Debate**、**Majority Vote** 等）以及高难度推理与生成基准（涵盖代码执行 **LiveCodeBench**、数学推理 **MATH**、知识问答与综合评测 **MMLU** 系列任务）上进行了广泛评测。候选模型池既包含主流商用通用旗舰模型（**GPT-4o**、**Claude 3.5 Sonnet**、**Gemini 1.5 / 2.0** 系列），也覆盖前沿深度推理模型（如 **`o3-mini`**）与开源模型：

- **大幅超越同构单模型上限**：相比“所有模块统一选用该基准下表现最好的单一模型”，LLMSELECTOR 找到了性能显著更高的异构组合，在通用模型池上实现了 **$5\%$ 至 $70\%$ 的端到端准确率提升**；即便在已高度优化的前沿推理模型池（混合 `o3-mini` 等推理模型）中，仍额外收获了 **$3\%$ 至 $21\%+$ 的准确率增益**。
- **自动发掘反直觉的“专才混搭”模式**：算法频繁自动收敛至人工难以凭直觉猜出的非对称组合——例如在 Self-Refine 中将更擅长代码结构生成的模型置于初稿节点、将对边界条件更敏感的模型置于反馈审查节点，或用低成本高吞吐模型完成初稿再用强推理模型完成最终修订，在降低总美元开销的同时拉高最终正确率。
- **线性搜索效率验证**：实际 API 优化成本与模块数 $K$ 呈严格线性关系，通常在 $1 \text{–} 2$ 轮内达到接近穷举 Oracle 的性能水平。

同时，工程部署 LLMSELECTOR 时必须清醒把握其三大理论与系统边界：

1. **非单调耦合场景（Non-Monotonicity & Error Correlation）**：当复合系统的核心收益来源于多个并行分支之间的**错误去相关（Error Decorrelation）与思维多样性（Diversity）**（如多代理辩论或多数表决集成）时，单调性前提可能局部破缺。若模型 $A$ 单体准确率略高于模型 $B$，但两个 $A$ 实例容易犯完全相同的同源错误（错误相关系数 $\rho_{A,A} \approx 1$），而 $(A, B)$ 组合错误高度正交（$\rho_{A,B} \ll 1$），逐节点单调贪心可能错误地把 $(A, B)$ 替换成 $(A, A)$，导致集成后准确率反而下滑。工程修复方式是将高度依赖多样性的并行组打包为一个**耦合超模块**（Super-Module）联合优化，或在诊断器评分中显式纳入分支间互补度项。
2. **诊断 LLM 评估偏差（Evaluator / Judge Bias）**：局部得分 $\hat{q}_k(m)$ 的排序保真度受制于诊断器本身的系统偏差——包括**长度偏好（Verbosity Bias）**、**特定格式偏好**以及**自同源偏好（Self-Preference Bias，偏袒与诊断器同家族模型生成的输出）**。若偏差导致局部排序反转，坐标迭代可能偏离全局最优点。实践中需采用去偏提示模板、执行验证器（如代码沙箱/形式化校验器）与端到端回退检查兜底。
3. **离线静态编译配置 vs. 在线动态难度路由**：标准 LLMSELECTOR 在验证集上离线编译出一套固定的节点分配向量 $\mathbf{m}^*$，对线上所有难易程度各异的用户查询均执行相同组合。将其作为外层拓扑编译器，与内层按单条输入复杂度动态降级的在线路由器（Online Query-Adaptive Routing）相结合，是进一步压缩生产成本的重要演进方向。

---

## 4. 全栈控制面综合：Preble × LLMSELECTOR 的跨层耦合与课程谱系衔接

把 **LLMSELECTOR** 与 **Preble** 放在同一套生产 AI 推理全栈架构中审视，可以清晰看到自顶向下的两层正交控制面，以及它们在交叉边界处产生的微妙系统耦合：

```text
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Layer 1 · 应用编排与异构模型选型控制面 (LLMSELECTOR)                                   │
  │   输入：复合 AI 工作流 DAG G=(V,E)、模型池 M、美元预算 B、关键路径 SLA L_max           │
  │   输出：节点级最优模型映射 m* = (m_1*, m_2*, ..., m_K*)                                │
  └───────────────────────────────────────────┬───────────────────────────────────────────┘
                                              │ 每个模块 v_k 按指定模型 m_k* 发起推理 RPC
                                              ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Layer 2 · 模型池内分布式前缀感知路由控制面 (Preble E2 Router)                          │
  │   [Model Pool A: 8×GPU]  Global Radix Tree + E2(Exploit/Explore) + Eviction Cost      │
  │   [Model Pool B: 8×GPU]  Global Radix Tree + E2(Exploit/Explore) + Eviction Cost      │
  └───────────────────────────────────────────┬───────────────────────────────────────────┘
                                              │ 选定物理 GPU 副本 g* (最大化命中且避免热区拥堵)
                                              ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │ Layer 3 · 单节点推理执行引擎 (vLLM / SGLang / CS349D-MiniEngine)                       │
  │   Continuous Batching + Chunked Prefill + Paged KV Pool + Local RadixCache + FA/FI    │
  └───────────────────────────────────────────────────────────────────────────────────────┘
```

### 4.1 跨层隐藏权衡：模型异构质量收益 vs. 跨模块前缀共享局部性

当上层 `LLMSELECTOR` 与下层 `Preble` 协同运行时，会出现一个极富系统洞察力的**跨层耦合权衡**：

- 设想一个包含长文档检索上下文（例如 $32\text{K}$ Tokens）的 Self-Refine 工作流：`Generator`（模块 $v_1$）与 `Critic`（模块 $v_2$）在输入头部都需要携带同一份 $32\text{K}$ 检索文档；
- 如果 `LLMSELECTOR` 为 $v_1$ 和 $v_2$ 分配了**同一种模型**（$m_1 = m_2 = M_A$），则当 $v_1$ 在 GPU 副本 $g^*$ 上完成 Prefill 并生成初稿后，下游 $v_2$ 发起请求时会被 `Preble` 精准路由回同一副本 $g^*$，直接**零成本复用全部 $32\text{K}$ 文档 KV Cache**，大幅压低端到端成本与关键路径延迟；
- 反之，如果 `LLMSELECTOR` 为了追逐 $+2\%$ 的单点诊断分数将 $v_1, v_2$ 分配给**不同模型**（$m_1 = M_A \ne m_2 = M_B$），由于异构模型的权重与隐空间完全不兼容，$v_2$ 无法复用 $v_1$ 的 KV Cache，必须在模型池 $M_B$ 上对整份 $32\text{K}$ 文档重新执行昂贵的冷启动 Prefill！

因此在真实全栈生产系统中，节点 $k$ 的延迟 $\ell_k(m_k)$ 与成本 $c_k(m_k)$ 并非孤立常量，而是**与上游共享长上下文节点的模型是否一致耦合相关**（Prefix-Sharing-Aware Cost/Latency）。将跨模块 KV 命中折扣纳入 `LLMSELECTOR` 的延迟/成本函数，是打通编排层与集群路由层的前沿系统设计方向。

### 4.2 承上启下的课程技术栈衔接

Lecture 14 在整个 CS349D 课程中承担着从“单请求引擎优化”迈向“集群与多步 Agent 编排”的枢纽角色：

- **向上承接 [Lecture 03](../lec03-serving-engines/)、[Lecture 06](../lec06-disaggregation/)、[Lecture 08](../lec08-sglang-guest/) 与 [Lecture 09](../lec09-context-management/)**：单机 RadixAttention 提供了节点内前缀复用的数据结构基石，PD 分离与 Mooncake 解决了计算与缓存的物理介质解耦，而 Lecture 14 的 Preble 给出了在分布式多副本同构池上在线决策“**复用 vs. 均衡 vs. 复制**”的严格算法闭环。
- **向下衔接 [Lecture 15：Agent 工作流基础设施](../lec15-agentic-workflows/)**：Preble 依然以**单个请求**（Request）作为调度原子，尚未感知多条请求属于同一个端到端 Agent 程序；Lecture 15 的 **Autellix** 与 **Parrot** 将进一步打破请求级边界，把完整多步 Agent 程序提升为一等调度对象以消除程序级队头阻塞（Program-Level HoL Blocking），并通过语义变量（Semantic Variable）在集群层显式暴露跨请求数据流 DAG。
- **横向衔接 [Lecture 18：GPU 多租户与资源隔离](../lec18-multitenancy/)**：当 `LLMSELECTOR` 要求同一集群同时托管多个异构规格模型时，静态硬切分 GPU 会导致潮汐负载下的严重显存与算力空置；Lecture 18 的 **Prism**（`kvcached` 显存气球）与 **LithOS**（TPC 空间窃取调度）正是为多模型共享集群提供底层弹性隔离保障的关键底座。

---

## 5. 实战工程落地：从 `CS349D-MiniEngine` Milestone 3 扩展至 Preble 分布式路由集群

在课程实战代码库 `CS349D-miniengine` 中，[Milestone 3](../milestone3-chunked-radix/)（对应 `upstream/miniengine/miniengine/` 中的核心模块）已经为学生铺设好了构建单副本前缀缓存引擎的全部接口与可观测性钩子。理解这些单机真实源码符号，即可直接向上搭建一台具备 Preble E2 能力的分布式集群路由器。

### 5.1 MiniEngine Milestone 3 源码符号向分布式 Preble 集群的精确映射

对照 `upstream/miniengine/miniengine/` 真实源码，下表列出单机组件向两级分层分布式架构演进的精准映射：

| `CS349D-MiniEngine` 真实源码文件与符号 | Milestone 3 单机职责（Tier 2 本地副本） | 向 Preble 分布式控制面演进的扩展机制（Tier 1 全局路由器） |
| :--- | :--- | :--- |
| `radix_cache.py`：`RadixCache`、`RadixNode`（`key`, `pages`, `ref_count`, `last_access`）、`MatchResult`、`match_prefix`、`inc_lock_ref` / `dec_lock_ref`、`insert_and_return`、`evict` | 严格**页对齐**（Page-Aligned）的基数树查找（防半页共享）、通过引用计数锁定在途请求借用的页防止中途驱逐、并在池满时对未锁定叶子执行 LRU 淘汰 | 作为每个 GPU Worker 的本地缓存后端。需在 `evict()` 中增加驱逐事件回传钩子（同步给全局树摘除副本记录），并将纯 LRU 升级为结合前缀长度（重算成本）与近期频次的价值感知淘汰 |
| `kv_memory_pool.py`：`KVMemoryPool`（`SCRATCH_PAGE = 0`, `num_free`, `pages_needed`） | 预分配页优先布局 `(num_pages, page_size, num_kv_heads, head_dim)` 显存池；Milestone 3 中 `allocate()` 在空闲页不足时触发 `radix_cache.evict(n)` | 向路由器汇报当前可用免费页 `pool_num_free` 与可驱逐缓存页 `pool_num_evictable`，供全局 E2 代价函数判定本次路由是否会触发驱逐甚至 Retraction / OOM |
| `server.py`：`GET /cache_stats`、`POST /v1/chat/completions`（`usage.cache_hit_tokens`） | 实时暴露 `hit_rate`、`total_lookups`、`total_hit_tokens`、`total_evicted_pages`、`num_cached_pages`、`pool_num_free`、`pool_num_evictable` | 全局路由器通过高频异步心跳轮询或推送订阅各副本 `/cache_stats`，并聚合响应体中的 `usage.cache_hit_tokens` 校准真实命中率与滑动窗口直方图 |
| `scheduler.py`：`Scheduler`（`self.waiting`, `self.running`, `max_running`, `_step_paged`）与 `--prefill-chunk-size` | 维护单卡等待队列与活跃解码批，执行分块预填充（控制激活峰值显存）及 Bonus 阶段的解码期 OOM 抢占恢复（Retraction） | 新增 `GET /queue_stats` 端点，暴露 `waiting_uncached_tokens`（排队未命中总 Token 数）与当前 `running_decode_batch_size`，使全局调度器能精确计算提示词感知排队延迟 $W(g)$ |

### 5.2 基于 Milestone 3 接口的 Preble 风格 E2 路由器参考实现

基于上述真实的 `CS349D-MiniEngine` 接口规范（页对齐粒度 `page_size = 32`、`/cache_stats` 遥测字段与提示词感知队列统计），下面给出可直接挂接在多台 MiniEngine 实例前端的 **Preble-Style E2 分布式路由器**完整核心实现：

```python
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class ReplicaTelemetry:
    """单个 CS349D-MiniEngine Worker 的实时遥测状态（来自 /cache_stats 与 /queue_stats）"""

    replica_id: str
    base_url: str
    page_size: int = 32
    waiting_uncached_tokens: int = 0   # scheduler.waiting 中待计算的未命中 Prefill Token 总数
    running_decode_reqs: int = 0       # len(scheduler.running) 当前活跃解码批大小
    pool_num_free: int = 0             # GET /cache_stats -> pool_num_free
    pool_num_evictable: int = 0        # GET /cache_stats -> pool_num_evictable
    # 离线标定的单卡线性/二次 Prefill 耗时系数及单步 Decode 排队系数（单位：秒）
    alpha_prefill_s_per_tok: float = 1.8e-5   # 例：L4 运行 Qwen3-8B 近似 ~55K tok/s 线性项
    beta_attn_s_per_tok2: float = 2.0e-10     # 二次注意力系数
    decode_step_overhead_s: float = 0.004     # 每个在途 Decode 请求贡献的排队等待权重


@dataclass
class GlobalPrefixNode:
    """全局前缀索引节点：追踪副本集合与滑动时间窗口命中直方图"""

    token_len: int
    replicas: set[str] = field(default_factory=set)
    hit_timestamps: deque[float] = field(default_factory=deque)

    def window_hit_count(self, now: float, window_s: float = 60.0) -> int:
        while self.hit_timestamps and now - self.hit_timestamps[0] > window_s:
            self.hit_timestamps.popleft()
        return len(self.hit_timestamps)


class PrebleStyleE2Router:
    """挂接在多台 CS349D-MiniEngine Milestone 3 实例前端的 E2 状态感知路由器"""

    def __init__(
        self,
        replicas: list[ReplicaTelemetry],
        page_size: int = 32,
        window_s: float = 60.0,
        evict_weight: float = 1.0,
    ) -> None:
        self.replicas: dict[str, ReplicaTelemetry] = {r.replica_id: r for r in replicas}
        self.page_size = page_size
        self.window_s = window_s
        self.evict_weight = evict_weight
        # 与 MiniEngine radix_cache.py 对齐：按 page_size 整数倍前缀元组索引全局前缀节点
        self.prefix_index: dict[tuple[int, ...], GlobalPrefixNode] = {}
        # 追踪每张 GPU 当前驻留的前缀键集合，用于估算淘汰代价
        self.replica_prefixes: dict[str, set[tuple[int, ...]]] = {
            r.replica_id: set() for r in replicas
        }

    def estimate_prefill_time(self, rep: ReplicaTelemetry, u: int, h: int) -> float:
        """精确计入 Attention 二次项的增量 Prefill 耗时 T_prefill(u, h)"""
        if u <= 0:
            return 0.0
        return rep.alpha_prefill_s_per_tok * u + rep.beta_attn_s_per_tok2 * u * (h + 0.5 * u)

    def estimate_queue_wait(self, rep: ReplicaTelemetry) -> float:
        """提示词感知排队延迟 W(g)：叠加未命中 Prefill 积压与活跃 Decode 负担"""
        prefill_backlog = rep.waiting_uncached_tokens * rep.alpha_prefill_s_per_tok
        decode_backlog = rep.running_decode_reqs * rep.decode_step_overhead_s
        return prefill_backlog + decode_backlog

    def match_replica_prefix(self, tokens: list[int], replica_id: str) -> int:
        """沿用 MiniEngine 页对齐不变式，查询指定副本上的最长命中前缀 Token 数"""
        matched = 0
        limit = (len(tokens) // self.page_size) * self.page_size
        for end in range(self.page_size, limit + 1, self.page_size):
            key = tuple(tokens[:end])
            node = self.prefix_index.get(key)
            if node is not None and replica_id in node.replicas:
                matched = end
            else:
                break
        return matched

    def estimate_eviction_cost(
        self, rep: ReplicaTelemetry, needed_pages: int, now: float
    ) -> float:
        """将驱逐损失折算为统一时间量纲：sum(RecompTime(v) * window_hit_freq(v))"""
        if needed_pages <= rep.pool_num_free:
            return 0.0
        shortfall = needed_pages - rep.pool_num_free
        if shortfall > rep.pool_num_evictable:
            # 超过可驱逐上限，极高概率触发 Milestone 3 Bonus 的 Decode Retraction 或 OOM
            return 100.0

        # 按“单位页重算价值 × 窗口频次”升序模拟即将被淘汰的冷前缀集合
        candidates: list[tuple[float, int, float]] = []
        for key in self.replica_prefixes[rep.replica_id]:
            node = self.prefix_index.get(key)
            if node is None:
                continue
            pages_v = max(1, node.token_len // self.page_size)
            recomp_t = self.estimate_prefill_time(rep, node.token_len, 0)
            freq_v = max(0.1, float(node.window_hit_count(now, self.window_s)))
            evict_val = recomp_t * freq_v
            candidates.append((evict_val / pages_v, pages_v, evict_val))

        candidates.sort(key=lambda x: x[0])
        freed, total_evict_t = 0, 0.0
        for _, pages_v, evict_val in candidates:
            total_evict_t += evict_val
            freed += pages_v
            if freed >= shortfall:
                break
        return self.evict_weight * total_evict_t

    def route(self, prompt_tokens: list[int]) -> str:
        """执行 E2 全局路由决策，并乐观更新全局前缀树与排队账本"""
        now = time.monotonic()
        L = len(prompt_tokens)
        best_id: str | None = None
        best_cost = float("inf")
        best_uncached = L

        for rid, rep in self.replicas.items():
            h = self.match_replica_prefix(prompt_tokens, rid)
            u = L - h
            needed_pages = math.ceil(u / self.page_size)

            w_g = self.estimate_queue_wait(rep)
            t_prefill = self.estimate_prefill_time(rep, u, h)
            c_evict = self.estimate_eviction_cost(rep, needed_pages, now)
            total_cost = w_g + t_prefill + c_evict

            if total_cost < best_cost:
                best_cost = total_cost
                best_id = rid
                best_uncached = u

        assert best_id is not None
        chosen = self.replicas[best_id]

        # 乐观更新排队账本与全局前缀索引（若选中冷卡，自动完成热点前缀按需复制注册）
        chosen.waiting_uncached_tokens += best_uncached
        limit = (L // self.page_size) * self.page_size
        for end in range(self.page_size, limit + 1, self.page_size):
            key = tuple(prompt_tokens[:end])
            node = self.prefix_index.get(key)
            if node is None:
                node = GlobalPrefixNode(token_len=end)
                self.prefix_index[key] = node
            node.replicas.add(best_id)
            node.hit_timestamps.append(now)
            self.replica_prefixes[best_id].add(key)

        return chosen.base_url

    def on_replica_evict(self, replica_id: str, evicted_prefix_tokens: list[int]) -> None:
        """接收 Worker 异步驱逐通知，立即摘除陈旧路由映射以防缓存颠簸"""
        key = tuple(evicted_prefix_tokens)
        node = self.prefix_index.get(key)
        if node is not None:
            node.replicas.discard(replica_id)
        self.replica_prefixes[replica_id].discard(key)
```

### 5.3 从单卡到 4×L4 集群的 `bench_cache.py` 扩展现象预判

在 Milestone 3 官方评测脚本 `benchmark/bench_cache.py` 提供的两类标准共享前缀负载上，将 `Qwen/Qwen3-8B` 从单张 NVIDIA L4 扩展至 **4 张 L4 分布式副本**时，不同路由策略的表现将呈现出鲜明分化：

- **`shared` 负载**（例如 $K = 10$ 组共享前缀 × 每组 $N = 10$ 个问题，`--shared-prefix-len 2000`）：
  - 若采用 **Round-Robin**，每组共享前缀的 $10$ 条请求被打散至 4 张卡，单卡每组仅收到 $2.5$ 次请求，首轮冷启动重复执行 $4$ 遍，缓存命中率上限从单卡的 $90\%$ 暴跌至 $60\%$，且 4 卡总显存被同一批前缀的 $4\times$ 副本占满；
  - 若某 $1$ 个热点分组占据了 $70\%$ 的并发流量，采用 **Consistent Hashing** 会导致承载该分组的 1 张 L4 持续满载排队、触发 `KVMemoryPool` 紧张与 Retraction，而其余 3 张 L4 算力利用率不足 $15\%$；
  - 采用 **Preble E2 Router** 后，常规分组各自聚拢在单张卡上维持接近 $90\%$ 的命中率，而承载 $70\%$ 流量的热点分组一旦触发 $\Delta Q \ge \Delta T_{\text{save}}$，E2 会自动将其复制到第 2、第 3 张 L4 上，实现**既保高命中率、又把 4 卡算力吃满**的帕累托最优。
- **`multiturn` 负载**（$N$ 条多轮会话 × $M$ 轮对话）：由于同一会话第 $t$ 轮必然以第 $1 \sim t-1$ 轮的 Prompt 与历史回复作为前缀，E2 会天然保持同一会话在同一副本上的粘性亲和，使每轮命中率随轮次持续攀升；仅当某副本发生严重过载时才通过 Exploration 将超长冷会话迁移至低负载副本。

---

## 6. 定量工程演练与研讨课思考题

### 思考题 1：Cache-Affinity vs. Compute-Queue Skew 临界点与热点复制分摊推导

**题目**：考虑一个由 2 台同构 GPU 副本 $R_1, R_2$ 组成的分布式推理集群。实测单卡 Prefill 耗时满足二次精确模型 $T_{\text{prefill}}(u, h) = \alpha u + \beta u(h + u/2)$，其中线性系数 $\alpha = 2.0 \times 10^{-5}\text{ s/token}$（对应无二次项时 $T_{\text{prefill\_rate}} = 50{,}000\text{ tokens/s}$），二次注意力系数 $\beta = 4.0 \times 10^{-10}\text{ s/token}^2$。

现有一批 ToolBench 请求携带长度为 $h = 10{,}000\text{ tokens}$ 的共享工具文档前缀与 $u = 1{,}000\text{ tokens}$ 的用户提问后缀（总输入长度 $L = 11{,}000\text{ tokens}$）。初始时刻该前缀仅缓存在 $R_1$ 上，$R_2$ 完全空闲（$W(R_2) = 0$）且 HBM 充裕（$C_{\text{evict}} = 0$）：
1. 分别利用**一阶线性判据**与**计入 Attention 二次项的精确公式**，计算命中该前缀实际节省的 Prefill 计算时间 $\Delta T_{\text{save}}$，说明为何长上下文下忽视二次项会系统性低估缓存亲和价值；
2. 假设在 $R_1$ 上每积压 $1$ 个已命中同类请求会增加 $0.12\text{ s}$ 的等效排队等待时间，在**精确二次模型**下，当 $R_1$ 排队深度 $q$ 达到几个请求时，单请求贪心决策会从 Exploitation 切换到 Exploration（派往冷副本 $R_2$）？
3. 假设此时检测到持续突发流量（接下来还将连续到达 $k = 20$ 个共享同一前缀的请求），解释为何 E2 算法应当在比第 2 问更小的排队阈值下就提前触发 Exploration 完成按需前缀复制，并定量计算冷启动成本被摊薄后的单请求等效开销。

**解析与推导**：

1. **一阶线性模型 vs. 二次精确模型的计算节省对比**：
   - **一阶线性模型**（忽略 $\beta$ 项）：

$$\Delta T_{\text{save}}^{\text{lin}} = \alpha h = \frac{10{,}000}{50{,}000} = \mathbf{0.200\text{ s}}\;(200\text{ ms})$$

   - **二次精确模型**：利用 $\Delta T_{\text{save}}(h) = \alpha h + \frac{1}{2}\beta h^2$：

$$\Delta T_{\text{save}}^{\text{quad}} = 2.0 \times 10^{-5} \times 10^4 + \frac{1}{2} \times 4.0 \times 10^{-10} \times (10^4)^2 = 0.200 + 0.020 = \mathbf{0.220\text{ s}}\;(220\text{ ms})$$

   核验具体两端耗时：在 $R_1$ 上增量 Prefill 为 $2\times 10^{-5}\times 1000 + 4\times 10^{-10}\times 1000\times 10500 = 0.020 + 0.0042 = 0.0242\text{ s}$；在 $R_2$ 上冷启动全量 Prefill 为 $2\times 10^{-5}\times 11000 + 4\times 10^{-10}\times 11000\times 5500 = 0.220 + 0.0242 = 0.2442\text{ s}$，二者差值精确为 $0.2442 - 0.0242 = 0.220\text{ s}$。可见在 $h = 10\text{K}$ 时二次项已额外贡献 $10\%$ 收益；若共享前缀扩至 $h = 50\text{K}$，线性项为 $1.0\text{ s}$ 而二次项高达 $\frac{1}{2} \times 4\times 10^{-10} \times 2.5\times 10^9 = 0.5\text{ s}$（占比跃升至 $33.3\%$），忽略二次项将严重低估前缀复用价值。

2. **单请求贪心切换的排队深度临界值**：
   设 $R_1$ 当前积压 $q$ 个同类请求，则排队时间差 $\Delta Q = W(R_1) - W(R_2) = 0.12\,q\text{ s}$。切换到 Exploration 的临界条件为 $\Delta Q \ge \Delta T_{\text{save}}^{\text{quad}} = 0.220\text{ s}$：

$$0.12\,q \ge 0.220 \implies q \ge \frac{0.220}{0.12} \approx 1.833 \implies q^* = \mathbf{2\text{ 个积压请求}}$$

   因此当 $R_1$ 积压 $0$ 或 $1$ 个请求时应坚持 Exploitation 复用 $R_1$ 缓存；一旦 $R_1$ 积压达到 $2$ 个请求，单请求派往 $R_2$ 冷启动重算的 TTFT 反而更低。

3. **持续突发流量的提前复制分摊效应**：
   对于单条孤立请求，去 $R_2$ 必须独自承担全部 $0.220\text{ s}$ 的冷启动成本。但在接下来将连续到达 $k = 20$ 个共享同前缀请求的突发场景下，只要第 $1$ 个探索请求在 $R_2$ 完成冷启动，该 $10\text{K}$ 前缀即常驻于 $R_2$ 显存池，后续约一半（$10$ 个）请求可直接以 $0.0242\text{ s}$ 的全命中速度在 $R_2$ 并行执行。一次性冷启动惩罚分摊到在 $R_2$ 上服务的全部 $11$ 个请求上，单请求等效冷启动摊销成本骤降至：

$$\bar{T}_{\text{amort}} = \frac{0.220\text{ s}}{11} = \mathbf{0.020\text{ s}}\;(20\text{ ms})$$

   远低于单次积压带来的 $0.120\text{ s}$ 排队延迟！因此当滑动窗口直方图检测到该前缀呈现高持续到达率且 $R_2$ 淘汰代价极低时，Preble 只需观测到 $R_1$ 出现轻度排队（甚至 $q = 1$）即可提前触发 Exploration 完成双卡热点复制，将双卡有效吞吐瞬间翻倍。

---

### 思考题 2：Preble 统一时间量纲综合代价与驱逐代价（Eviction Cost）决策计算

**题目**：某 3 卡分布式集群（$R_1, R_2, R_3$）运行 Preble E2 调度器，单卡线性 Prefill 速率 $T_{\text{prefill\_rate}} = 40{,}000\text{ tokens/s}$（本问采用一阶线性近似，$\gamma = 1.0$）。现有一条总长度 $L = 12{,}000\text{ tokens}$ 的新请求 $r$ 到达，其共享前缀 $P_{\text{new}}$ 长度为 $h = 8{,}000\text{ tokens}$（未命中后缀 $u = 4{,}000\text{ tokens}$）。三张 GPU 的瞬时遥测如下：

- **$R_1$（缓存命中卡）**：持有 $P_{\text{new}}$（命中 $8{,}000$ tokens），当前排队等待时间 $W(R_1) = 0.28\text{ s}$，空闲显存足以容纳 $4{,}000$ 个新后缀 Token（$C_{\text{evict}} = 0$）；
- **$R_2$（低排队满缓存卡）**：未持有 $P_{\text{new}}$（命中 $0$），当前排队极短 $W(R_2) = 0.04\text{ s}$，但 HBM 已满——接纳 $12{,}000$ 个新 Token 必须驱逐本地一个长度为 $12{,}000\text{ tokens}$ 的旧前缀 $P_{\text{old}}$，该旧前缀在滑动时间窗口内预计还将再被命中 $\hat{f}_{\text{hit}} = 2.5$ 次；
- **$R_3$（中排队空缓存卡）**：未持有 $P_{\text{new}}$（命中 $0$），当前排队等待时间 $W(R_3) = 0.14\text{ s}$，但 HBM 空闲充裕，接纳 $12{,}000$ 个新 Token 无需驱逐任何缓存（$C_{\text{evict}} = 0$）。

求：
1. 若路由器**忽略驱逐代价**（仅计算 $W(g) + T_{\text{prefill}}$），它会选中哪张卡？写出三张卡的得分；
2. 若启用 **Preble 完整统一时间量纲代价函数** $J(r, g) = W(g) + T_{\text{prefill}} + C_{\text{evict}}$，三张卡的综合代价分别是多少？最终选定哪张卡？并说明忽略驱逐代价为何会损害整个集群的后续吞吐。

**解析与推导**：

1. **忽略驱逐代价时的错误决策**：
   - $R_1$（命中 $8\text{K}$，需算 $4\text{K}$）：$W(R_1) + \frac{4{,}000}{40{,}000} = 0.28 + 0.10 = \mathbf{0.38\text{ s}}$；
   - $R_2$（未命中，需算 $12\text{K}$）：$W(R_2) + \frac{12{,}000}{40{,}000} = 0.04 + 0.30 = \mathbf{0.34\text{ s}}$；
   - $R_3$（未命中，需算 $12\text{K}$）：$W(R_3) + \frac{12{,}000}{40{,}000} = 0.14 + 0.30 = \mathbf{0.44\text{ s}}$。

   忽略驱逐代价时，路由器贪心地选择了表面延迟最低的 **$R_2$**（$0.34\text{ s}$），误以为能比 $R_1$ 省下 $40\text{ ms}$。

2. **计入 Preble 驱逐代价后的全局最优决策**：
   计算在 $R_2$ 上驱逐旧前缀 $P_{\text{old}}$ 引发的期望重算时间：

$$T_{\text{recomp}}(P_{\text{old}}) = \frac{12{,}000}{40{,}000} = 0.30\text{ s}$$

$$C_{\text{evict}}(R_2, r) = T_{\text{recomp}}(P_{\text{old}}) \cdot \hat{f}_{\text{hit}} = 0.30 \times 2.5 = \mathbf{0.75\text{ s}}$$

   代入完整代价函数 $J(r, g) = W(g) + T_{\text{prefill}}(g) + C_{\text{evict}}(g)$：
   - $J(r, R_1) = 0.28 + 0.10 + 0 = \mathbf{0.38\text{ s}}$；
   - $J(r, R_2) = 0.04 + 0.30 + 0.75 = \mathbf{1.09\text{ s}}$；
   - $J(r, R_3) = 0.14 + 0.30 + 0 = \mathbf{0.44\text{ s}}$。

   此时 **$R_1$ 以 $0.38\text{ s}$ 胜出**（甚至连排队更长的空卡 $R_3$ 也以 $0.44\text{ s}$ 远优于满缓存的 $R_2$）。若按无驱逐感知策略把请求塞给 $R_2$，虽然当前请求局部省了 $40\text{ ms}$，却以挤掉高复用前缀 $P_{\text{old}}$ 为代价，给集群在紧接着的滑动窗口内制造了高达 **$750\text{ ms}$ 的净重算浪费**，净亏 $710\text{ ms}$ 的有效 GPU 算力。这就是 Preble 将驱逐代价严格折算为计算时间的系统价值所在。

---

### 思考题 3：异步全局前缀树的状态陈旧窗口（Staleness）与缓存颠簸（Cache Thrashing）分析

**题目**：在两级分层路由架构中，全局路由器依赖各 Worker 副本异步上报本地 `RadixCache` 驱逐事件（例如通过扩展 MiniEngine 的 `/cache_stats` 或异步心跳消息）。设一次状态同步的平均端到端延迟为 $\tau = 50\text{ ms}$，集群总请求到达率为 $\lambda = 200\text{ req/s}$，其中指向某个超长 $16\text{K}$ Token 热门前缀 $P$ 的流量占比为 $p_{\text{hot}} = 0.4$（该前缀此前仅驻留在副本 $R_1$ 上，用户提问后缀长度 $u = 500\text{ tokens}$，单卡 Prefill 速率 $T_{\text{prefill\_rate}} = 40{,}000\text{ tokens/s}$）。
1. 当副本 $R_1$ 因本地 HBM 耗尽按朴素 LRU 静默驱逐了 $P$ 时，在全局树收到同步通知前的 $\tau = 50\text{ ms}$ 陈旧窗口内，期望有多少条请求会被全局路由器**误判为命中 $P$** 并继续发往 $R_1$？
2. 计算这批误判请求导致 $R_1$ 实际产生的 Prefill 总计算时间，相比全局路由器原本预期的计算时间放大了多少倍？
3. 从**本地队列雪崩**与**二次驱逐 / Decode Retraction 连锁反应**两个维度解释缓存颠簸如何扩大，并给出两项工程级根治方案。

**解析与推导**：

1. **陈旧窗口内的误判请求数**：
   热门前缀 $P$ 的到达率为 $\lambda_P = \lambda \cdot p_{\text{hot}} = 200 \times 0.4 = 80\text{ req/s}$。在异步同步延迟窗口 $\tau = 0.05\text{ s}$ 内，继续被错误派发至已丢失缓存的 $R_1$ 的请求期望数量为：

$$N_{\text{stale}} = \lambda_P \cdot \tau = 80 \times 0.05 = \mathbf{4\text{ 条请求}}$$

2. **计算负载突发放大倍数**：
   - **全局路由器预期计算量**（以为命中 $16\text{K}$ 前缀，每条仅算 $u = 500\text{ tokens}$）：

$$T_{\text{expected}} = 4 \times \frac{500}{40{,}000} = 4 \times 0.0125 = \mathbf{0.050\text{ s}}\;(50\text{ ms})$$

   - **副本 $R_1$ 实际计算量**（假定这 $4$ 条请求在 $50\text{ ms}$ 内并发抵达，在第一条完成重算写回缓存前均遭遇 Cold Miss，需全量计算 $L = 16{,}500\text{ tokens}$；即便按最乐观的仅首条冷启动 + 其余等待，首条也需 $0.4125\text{ s}$；若并发一起入批则全部重算）：
     - 并发同时 Miss 场景（最坏情形）：$T_{\text{actual}}^{\text{worst}} = 4 \times \frac{16{,}500}{40{,}000} = \mathbf{1.650\text{ s}}$，计算量瞬间放大 **$\frac{1.650}{0.050} = \mathbf{33\times}$**！
     - 即使本地引擎具备单卡在途去重（In-Flight Prefix Deduplication，仅首条重算 $16\text{K}$、后三条等待首条完成后复用），总耗时仍达 $\frac{16{,}500 + 3 \times 500}{40{,}000} = \mathbf{0.450\text{ s}}$，依然较预期暴涨 **$9\times$**。

3. **缓存颠簸连锁扩散机理与根治方案**：
   - **本地队列雪崩**：路由器原按 $50\text{ ms}$ 预算向 $R_1$ 分配配额，但实发负载瞬间膨胀 $9\times \text{–} 33\times$，使 $R_1$ 正在运行的连续批处理与等待队列全面拥堵，TTFT 与 TPOT 双双击穿 SLO。
   - **二次驱逐与 Retraction 风暴**：为重算这 $16\text{K}$ 前缀，副本 $R_1$ 必须立即向 `KVMemoryPool` 申请大量新物理页（以 `page_size = 32` 计高达 $516$ 页）。由于 $R_1$ 本就处于 HBM 枯竭边缘，新申请会强制驱逐本卡上**其余仍在服役的高频前缀**，甚至耗尽空闲页触发 Milestone 3 Bonus 中的 **Decode Retraction**（强行踢出正在解码的活跃请求并重算），从而将一次单点同步陈旧故障放大为跨多个前缀的全局 Cache Thrashing 风暴。
   - **工程根治方案**：（a）**价值感知防污染保护**：本地淘汰器按重算价值与窗口频次排序，严禁一次性长后缀将高价值热点前缀挤出显存；（b）**预驱逐通告与事件驱动推送（Pre-Eviction Advisory）**：当本地节点的水位逼近淘汰阈值、决定淘汰某个高权重节点时，先通过高优先级控制通道发送“预摘除通知”令全局路由器停止向其导流，待在途请求清空后再实际释放物理页，从源头将陈旧窗口压缩至零。

---

### 思考题 4：LLMSELECTOR 复杂度坍缩、DAG 关键路径 Slack 变现与非单调性反例

**题目**：某企业级文档深度分析复合 AI 系统由 $K = 5$ 个独立模块构成如下 DAG：
- 入口节点 $v_1$（文档切分与意图拆解）；
- 随后并行扇出两条路径：**分支 A** 为串行两节点 $v_2$（技术细节抽取）$\to v_3$（代码片段验证）；**分支 B** 为单节点 $v_4$（合规风险独立审查）；
- 最终汇聚节点 $v_5$（综合报告生成）等待 $v_3$ 与 $v_4$ 二者均完成后启动。

候选模型池包含 $M = 4$ 个模型 $\{m_S, m_M, m_L, m_F\}$，验证集规模 $N_{\text{val}} = 200$：
1. 计算**穷举搜索**与执行 $T = 2$ 轮坐标迭代的 **LLMSELECTOR** 在模块前向调用总次数上的精确压缩倍数；若将系统规模扩展至 $K = 8$ 个模块，重新计算压缩倍数以展示指数坍缩效应；
2. 设当前配置下各节点平均延迟为 $\ell(v_1) = 0.5\text{ s}$、$\ell(v_2) = 1.2\text{ s}$、$\ell(v_3) = 0.8\text{ s}$、$\ell(v_4) = 0.7\text{ s}$、$\ell(v_5) = 0.6\text{ s}$。计算当前 DAG 的关键路径延迟 $L_{\text{crit}}$；在严格维持 $L_{\text{crit}}$ 一毫秒都不增加的前提下，哪个节点具备最大的延迟松弛余量（Slack）可用于升级为更慢但更精准的深度推理模型？升级后的节点延迟上限是多少？
3. 构造一个精确的概率反例：假设将 $v_2$ 与 $v_4$ 改造为并行双代理独立求解同一是非题（只要至少一个代理答对，终审验证器即可准确挑出正确答案）。已知最强模型 $m_F$ 单体正确率 $p_F = 0.85$，次强模型 $m_L$ 单体正确率 $p_L = 0.82$；两个 $m_F$ 实例的错误高度同源，联合双错概率为 $0.13$（错误条件重合率高达 $86.7\%$），而 $(m_F, m_L)$ 异构组合错误近似独立，联合双错概率为 $(1 - 0.85)(1 - 0.82) = 0.027$。定量证明为何 LLMSELECTOR 的逐节点单调贪心会在此场景下导致端到端性能倒退，并说明标准工程修复方法。

**解析与推导**：

1. **搜索复杂度精确压缩倍数**：
   - **当 $K = 5,\; M = 4,\; N_{\text{val}} = 200$ 时**：
     - 穷举搜索合法配置数为 $M^K = 4^5 = 1{,}024$ 种，每种配置需完整跑完 $K = 5$ 个模块遍历 $200$ 条样本，总模块调用量为：

$$\mathcal{C}_{\text{Exhaustive}}(5) = 4^5 \times 5 \times 200 = \mathbf{1{,}024{,}000\text{ 次}}$$

     - LLMSELECTOR 执行 $T = 2$ 轮坐标迭代，总模块调用量为：

$$\mathcal{C}_{\text{LLMSELECTOR}}(5) = T \cdot K \cdot M \cdot N_{\text{val}} = 2 \times 5 \times 4 \times 200 = \mathbf{8{,}000\text{ 次}}$$

     - 压缩倍数：$\frac{1{,}024{,}000}{8{,}000} = \mathbf{128\times}$。

   - **当系统扩展至 $K = 8,\; M = 4,\; N_{\text{val}} = 200$ 时**：
     - 穷举搜索调用量暴涨至 $4^8 \times 8 \times 200 = 65{,}536 \times 1{,}600 = \mathbf{104{,}857{,}600\text{ 次}}$（破亿次调用）；
     - LLMSELECTOR 调用量仅线性增长至 $2 \times 8 \times 4 \times 200 = \mathbf{12{,}800\text{ 次}}$；
     - 压缩倍数跃升至 $\frac{104{,}857{,}600}{12{,}800} = \mathbf{8{,}192\times}$。

2. **DAG 关键路径与非关键分支免费 Slack 计算**：
   从入口到出口共有两条有向路径：
   - 路径 $P_A = (v_1 \to v_2 \to v_3 \to v_5)$，总耗时 $0.5 + (1.2 + 0.8) + 0.6 = \mathbf{3.1\text{ s}}$；
   - 路径 $P_B = (v_1 \to v_4 \to v_5)$，总耗时 $0.5 + 0.7 + 0.6 = \mathbf{1.8\text{ s}}$。

   因此当前 DAG 的关键路径为 $P_A$，端到端关键路径延迟 $L_{\text{crit}} = \mathbf{3.1\text{ s}}$。非关键路径上的合规审查节点 **$v_4$** 拥有高达：

$$\text{Slack}(v_4) = (1.2 + 0.8) - 0.7 = \mathbf{1.3\text{ s}}$$

   的免费时间松弛余量。只要将 $v_4$ 升级为平均延迟不超过 $0.7 + 1.3 = \mathbf{2.0\text{ s}}$ 的更强推理模型，关键路径延迟边际增量严格保持 $\Delta L_{\text{crit}} = 0$，整条 DAG 依然在 $3.1\text{ s}$ 内完成，却无痛收获了合规审查质量跃升。

3. **非单调性错误共振定量反例与工程修复**：
   - **异构互补配置 $(m_F, m_L)$ 的端到端准确率**：至少一个代理答对的概率为

$$Q(m_F, m_L) = 1 - \mathbb{P}(\text{双错}) = 1 - 0.027 = \mathbf{97.3\%}$$

   - **同构最强配置 $(m_F, m_F)$ 的端到端准确率**：虽然单体模型上 $p_F = 0.85 > p_L = 0.82$，但由于两个 $m_F$ 实例共享相同的训练盲区（联合双错率高达 $0.13$），其端到端准确率反而暴跌至：

$$Q(m_F, m_F) = 1 - 0.13 = \mathbf{87.0\%}$$

   - **失效机理与修复**：在 $(m_F, m_L)$ 状态下，若逐节点独立诊断 $v_4$，局部诊断器看到 $q_4(m_F) = 0.85 > q_4(m_L) = 0.82$，便会提议把 $v_4$ 从 $m_L$ 升级为 $m_F$，导致全局准确率从 $97.3\%$ 骤降 **$10.3$ 个百分点**至 $87.0\%$！工程上可通过两重机制根治：（1）**端到端回退门控**（如 3.4 节伪代码所示，仅当端到端验证分数 `cand_score >= best_e2e_score` 时才提交更新，直接拦下此次劣质替换）；（2）**超模块打包（Super-Module Grouping）**，在构建优化图时将依赖错误正交性的并行辩论/投票子图 $\{v_2, v_4\}$ 合并为一个联合超节点，在联合输出空间上直接评估“多样性与互补覆盖率”。
