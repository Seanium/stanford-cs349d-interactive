---
title: Lecture 14 交互精学：推理路由、缓存亲和与复合系统优化
---

在 CS349D 的前 12 讲中，我们把注意力集中在**单引擎 / 单模型集群的内部物理执行**：如何通过 PagedAttention 消除显存碎片、用 Continuous Batching 消除填充气泡、用 PD 分离解耦 TTFT 与 TPOT、用 FlashAttention / FlashInfer 逼近 HBM 与 Tensor Core 硬件屋顶。从 **Lecture 14（Load Balancing & Routing）**开始，课程正式进入**集群控制面与多模型编排层（Cluster Control Plane & Compound Orchestration）**：当底层已经有 $N$ 个高性能推理引擎副本、且上层应用由多个异构模型协同完成时，请求该如何路由、负载该如何均衡？

本精学版深入展开 Lecture 14 两篇必读论文——**Preble**（`arXiv:2407.00023`）与 **LLMSELECTOR**（`arXiv:2502.14815`）——背后的**排队论临界推导、硬件级系统架构图解、DAG 组合优化数学模型**，并给出直接对接 **CS349D-MiniEngine Milestone 3** 的多副本缓存感知路由器工程设计。

---

## 一、全栈定位与学习地图：为什么需要状态感知路由与 DAG 模型分配？

在传统的 Web 微服务架构中，负载均衡器（如 Nginx / Envoy）假设后端实例是**无状态（Stateless）**的，只需跟踪每个后端的活跃连接数或请求队列深度即可逼近最优。但在大模型推理集群中，这一假设被彻底打破：

1. **同模型多副本层（Preble 所解决的问题）**：每台 GPU 副本的 HBM 中都缓存了高达数十 GB 的前缀 KV Cache。路由选择不再仅仅是“找最闲的卡”，而是在**“复用已缓存前缀省下的 Prefill 算力”**与**“集中路由引发的排队延迟和显存驱逐”**之间寻找动态平衡点。
2. **多模型复合工作流层（LLMSELECTOR 所解决的问题）**：现代 AI 应用不再是一条孤立 Prompt 换一次回答，而是包含规划、检索、生成、反思、辩论、校验的 **DAG 工作流**。单模型路由只解决“单次调用选大模型还是小模型”，而复合系统面临 **$M^K$ 指数级组合爆炸**以及节点间误差传播的耦合依赖。

| 决策维度 | 传统无状态负载均衡 | 单模型 Prompt 路由器（如 RouteLLM） | **Preble（L14 必读）** | **LLMSELECTOR（L14 必读）** |
| :--- | :--- | :--- | :--- | :--- |
| **优化对象** | 同构无状态 Worker | 单次独立 LLM 请求 | 同模型 $N$ 个带 KV 状态的 GPU 副本 | 由 $K$ 个异构节点组成的复合 AI DAG |
| **核心状态/约束** | 瞬时队列深度 | 单次输入难度 vs. 成本 | 全局前缀树命中分布 + 副本排队倾斜 + HBM 驱逐 | 节点依赖耦合 + 总美元预算 $B$ + DAG 关键路径延迟 $L_{\max}$ |
| **核心算法** | Round-Robin / Least-Loaded | 二分类/阈值预测器 | **E2（Exploitation + Exploration）** + 协同淘汰 | 基于单调性与 LLM 诊断的**坐标迭代优化** |
| **主要收益** | 均匀 CPU/IO 占用 | 单次调用降本 | **1.5×–14.5× 平均延迟降低，2×–10× p99 降低** | **5%–70% 端到端准确率提升**（线性搜索开销） |

---

## 二、Preble 核心推导：Cache-Affinity 与 Compute-Queue Skew 的数学博弈

### 2.1 直观矛盾：为什么“全打散”和“全粘性”都会崩溃？

假设集群共有 $N = 8$ 台同构 GPU，系统正在处理 ToolBench 或 VideoQA 负载——所有请求都在头部携带长度为 $h = 12,000$ Tokens 的相同工具文档/视频上下文，尾部附带 $u = 500$ Tokens 的用户提问：

- **极端 A：轮询 / 最短队列（Round-Robin / Least-Loaded）**：8 台 GPU 各自都要完整计算一遍 12,000 Tokens 的前缀。原本只需计算 1 次并常驻 1 份 KV Cache 的前缀，被硬生生算了 8 次、在 HBM 中存了 8 份，集群有效前缀算力与显存缓存效率同时退化至 $1/N$。
- **极端 B：严格一致性哈希 / 严格前缀粘性（Sticky Prefix Affinity）**：所有命中该热门前缀的请求全被送往副本 $R_1$。当该前缀的到达率 $\lambda_p$ 略微超过单卡吞吐上限时，$R_1$ 的队列按 M/G/1 排队模型以 $\frac{\rho_1}{1 - \rho_1}$ 发散，p99 尾延迟暴涨；而旁边的 $R_2, \dots, R_8$ 算力完全闲置。

### 2.2 临界条件推导：何时“排长队等缓存”优于“去闲卡重算冷前缀”？

下面我们在精确的系统参数下推导 **Cache-Affinity vs. Compute-Queue Skew** 的数学临界点。

设新到达请求 $r$ 的总输入长度为 $L_r$。当前有两个代表性候选 GPU 副本：
- **忙副本 $R_1$（Cache Hit）**：本地 HBM 中已缓存 $r$ 的最长匹配前缀，命中长度为 $h = \text{HitTokens} \in [0, L_r]$，未命中后缀长度为 $u = L_r - h$；当前排队等待耗时为 $W(R_1)$。
- **闲副本 $R_2$（Cold Miss）**：本地未缓存该前缀（命中长度为 $0$），需重算全部 $L_r = h + u$ 个 Token；当前排队等待耗时为 $W(R_2) \le W(R_1)$。

定义两台副本之间的**排队等待时间差（Queueing Wait Differential）**：

$$
\Delta Q \triangleq W(R_1) - W(R_2)
$$

#### （1）一阶线性 Prefill 速率模型（工程速算边界）

在以矩阵乘（GEMM）投影和 FFN 计算为主导的中短上下文区间，GPU 的有效 Prefill 吞吐速率近似为常数 $T_{\text{prefill\_rate}}$（单位：Tokens/s）。则：
- 路由至 $R_1$ 的 TTFT 估计为：$W(R_1) + \frac{L_r - h}{T_{\text{prefill\_rate}}}$
- 路由至 $R_2$ 的 TTFT 估计为：$W(R_2) + \frac{L_r}{T_{\text{prefill\_rate}}}$

令将请求派往**忙副本 $R_1$（利用前缀缓存）**严格优于派往**闲副本 $R_2$（冷启动重算）**：

$$
W(R_1) + \frac{L_r - h}{T_{\text{prefill\_rate}}} < W(R_2) + \frac{L_r}{T_{\text{prefill\_rate}}}
$$

移项化简，得到核心工程判据：

$$
\Delta Q = W(R_1) - W(R_2) < \frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}
$$

这一不等式具有极其清晰的物理意义：$\frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$ 正是前缀命中帮 GPU **节省下来的绝对计算时间**。只要忙副本 $R_1$ 的额外排队等待时间 $\Delta Q$ 小于这笔省下的计算时间，**Cache-Affinity 获胜（Exploitation）**；一旦排队倾斜 $\Delta Q$ 突破该阈值，去闲副本 $R_2$ 硬算一遍冷前缀反而更快，此时应触发 **Exploration（分流与前缀复制）**。

#### （2）计入 Attention 二次项的精确模型与局部代价惩罚

当上下文极长（如 $h > 16\text{K}$）时，Prefill 阶段的自注意力计算不再呈纯线性，而是受后缀与历史前缀交叉项支配。设未命中后缀长度为 $u = L_r - h$、已命中前缀长度为 $h$，单次 Prefill 耗时可建模为：

$$
T_{\text{prefill}}(u, h) = \alpha \cdot u + \beta \cdot u \left(h + \frac{u}{2}\right)
$$

其中 $\alpha$ 反映线性投影与 MLP 的每 Token 成本，$\beta$ 反映 Attention $QK^T V$ 计算的二次项系数。对比 $R_1$（输入 $(u, h)$）与 $R_2$（输入 $(h + u, 0)$），命中前缀省下的真实计算时间为：

$$
\Delta T_{\text{save}}(h, u) = T_{\text{prefill}}(h+u, 0) - T_{\text{prefill}}(u, h) = \alpha h + \beta \left[\frac{(h+u)^2}{2} - u\left(h + \frac{u}{2}\right)\right] = \alpha h + \frac{1}{2}\beta h^2
$$

若进一步计入在 $R_2$ 上冷启动新增 $h$ 个前缀 Token 的 KV Cache 对其它低频前缀造成的**预期驱逐惩罚** $\gamma \cdot C_{\text{evict}}(R_2, h)$，Preble 的 E2 综合路由代价函数为：

$$
J(r, g) = W(g) + T_{\text{prefill}}(L_r - h_{r,g},\, h_{r,g}) + \gamma \cdot C_{\text{evict}}(g, L_r - h_{r,g})
$$

#### （3）从单请求决策到“按需前缀复制（Migration/Replication）”的分摊准则

如果仅仅把一次请求分流到 $R_2$，$R_2$ 在这次请求上虽然多花了 $\Delta T_{\text{save}}(h, u)$ 的冷启动 Prefill，但它随后就把这份热门前缀的 KV Cache 留在了自己的 HBM 中！假设未来时间窗内还将持续到达 $k$ 个共享同一前缀的请求，只要分摊至这批请求的累积排队收益满足：

$$
\sum_{i=1}^{k} \Big(W_{R_1}(t_i) - W_{R_2}(t_i)\Big) > \Delta T_{\text{save}}(h, u) + \gamma \cdot C_{\text{evict}}(R_2, h)
$$

在 $R_2$ 上执行一次“昂贵的 Exploration 冷启动”就能将后续请求全部转化为“零排队 + 高命中”的跨卡并发服务。这就是 Preble **自动扩展热门前缀副本数（Elastic Prefix Replication）**的数学根基。

<div class="callout" markdown="1">
**核心工程直觉：从“算力均衡”升级为“计算+状态联合均衡”**
- 当流量温和且前缀极长时，$\frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$ 很大，Preble 几乎纯走 **Exploitation**，将相似请求高密度聚拢在持有缓存的少数副本上，释放出其余副本去服务冷门或短前缀请求。
- 当单个热门前缀引发瞬时突发流量，使 $\Delta Q$ 突破 $\frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$ 时，Preble 自动激活 **Exploration**，把请求溢出到空闲副本并顺势完成“热点前缀复制”，在几十毫秒内动态扩容该前缀的服务算力。
</div>

---

## 三、Preble 系统架构图解：Global Radix Index + E2 Router

下面的硬件与控制面拓扑图展示了 Preble 如何在全局请求级路由器与各 GPU 本地迭代调度器之间闭环协同：

```text
                     Incoming Requests (ToolBench / VideoQA / Multi-Turn)
                                              │
                                              ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │                       Global Request-Level Scheduler (Preble Router)                  │
  │                                                                                       │
  │  1. Global Prefix Tree (Radix Index)            2. Replica Load & Health Table        │
  │     [root]                                         ┌─────────┬──────────┬──────────┐  │
  │       ├── "sys_tool_schema (8K)" ──► {R1}          │ Replica │ Queue W  │ Free KV  │  │
  │       │      └── "user_ctx_A (4K)" ─► {R1, R2}     │   R1    │  420 ms  │   8%     │  │
  │       └── "video_frame_X (16K)" ───► {R3}          │   R2    │   15 ms  │  64%     │  │
  │     (+ access freq, token len, eviction value)     │   R3    │   90 ms  │  40%     │  │
  │                                                    └─────────┴──────────┴──────────┘  │
  │  3. E2 Decision Gate:                                                                 │
  │     • Exploitation: ΔQ < HitTokens / T_prefill_rate  ──► Route to cached R_hit        │
  │     • Exploration : ΔQ ≥ Threshold OR high uncached  ──► Route to idle R_idle         │
  │                                                          (On-Demand Prefix Replicate) │
  └───────────────┬─────────────────────────────┬─────────────────────────────┬───────────┘
                  │ Route (Hit / Replicate)     │ Route (Explore)             │
                  ▼                             ▼                             ▼
  ┌───────────────────────────┐ ┌───────────────────────────┐ ┌───────────────────────────┐
  │ GPU Replica R1            │ │ GPU Replica R2            │ │ GPU Replica R3            │
  │ ┌───────────────────────┐ │ │ ┌───────────────────────┐ │ │ ┌───────────────────────┐ │
  │ │ Iteration Scheduler   │ │ │ │ Iteration Scheduler   │ │ │ │ Iteration Scheduler   │ │
  │ │ (Continuous Batching) │ │ │ │ (Continuous Batching) │ │ │ │ (Continuous Batching) │ │
  │ └───────────┬───────────┘ │ │ └───────────┬───────────┘ │ │ └───────────┬───────────┘ │
  │             ▼             │ │             ▼             │ │             ▼             │
  │ ┌───────────────────────┐ │ │ ┌───────────────────────┐ │ │ ┌───────────────────────┐ │
  │ │ Local RadixCache+HBM  │ │ │ │ Local RadixCache+HBM  │ │ │ │ Local RadixCache+HBM  │ │
  │ │ (Value-Aware Eviction)│ │ │ │ (Newly Replicated KV) │ │ │ │ (Value-Aware Eviction)│ │
  │ └───────────────────────┘ │ │ └───────────────────────┘ │ │ └───────────────────────┘ │
  └─────────────┬─────────────┘ └─────────────┬─────────────┘ └─────────────┬─────────────┘
                └─────────────────────────────┼─────────────────────────────┘
                   Async Telemetry & Eviction Sync (/cache_stats, queue depth)
```

### 为什么需要“Eviction-Aware（淘汰感知）”协同？

观察图中最下方的异步反馈回路：若本地 GPU 只按朴素 LRU 驱逐页，一个刚刚流过的一次性长请求（Low-Reuse Long Suffix）可能会把高复用价值的 `sys_tool_schema (8K)` 挤出显存；此时全局树若未及时获知该淘汰事件，就会继续把请求发给 $R_1$，导致“预期命中 $\to$ 实则冷启动 $\to$ 排队更加雪上加霜”的**缓存颠簸（Cache Thrashing）**。因此，Preble 在本地驱逐策略中结合了前缀访问频次与重算长度（计算价值），并通过异步增量同步修正全局树上的副本集合。

---

## 四、LLMSELECTOR 核心推导：Compound AI DAG 路由优化数学

当视角从“同一模型的 $N$ 张 GPU 副本”上升到“由 $K$ 个不同能力节点构成的复合 AI 工作流”时，路由问题从**缓存-负载均衡**转变为**离散组合优化**。

### 4.1 单提示词路由 vs. 复合 AI DAG 节点路由

```text
  [模式 A: 单提示词路由 (Monolithic Prompt Routing)]
  User Prompt ──► [ Router ] ──► 选 1 个模型 m ∈ {Small, Large} ──► Output
  搜索空间大小: M （仅一维选择，忽略多步误差耦合）

  [模式 B: 复合 AI 系统 DAG 路由 (LLMSELECTOR)]
                                ┌──► [Node 2a: 正方推理 m_2a] ──┐
  Input ──► [Node 1: 拆解 m_1] ─┤                               ├──► [Node 3: 裁判 m_3] ──► Output
                                └──► [Node 2b: 反方质疑 m_2b] ──┘
  搜索空间大小: M^K （例如 M=5, K=8 时高达 390,625 种配置！）
```

在模式 B 中，每个节点 $v_k$ 可从候选池 $\mathcal{M} = \{m^{(1)}, \dots, m^{(M)}\}$ 中独立选型，其代价向量不仅包含**单次调用美元成本 $c_k(m_k)$**，还包含**节点执行延迟 $\ell_k(m_k)$**。

### 4.2 复杂度坍缩：单调性定理与坐标迭代

LLMSELECTOR 证明了在满足以下两项条件时，无需枚举指数级的 $M^K$ 组合：

1. **端到端单调性（End-to-End Monotonicity）**：记端到端系统质量为 $Q(\mathbf{m}) = F\big(q_1(m_1), \dots, q_K(m_K)\big)$，其中 $q_k(m_k)$ 为节点 $k$ 在上游输入分布下的局部性能，且对任意 $k$ 满足 $\frac{\partial F}{\partial q_k} \ge 0$。
2. **LLM 模块级诊断器（Diagnostic LLM）**：给定验证子集 $\mathcal{D}_{\text{val}}$（大小 $N_{\text{val}}$）上固定其余节点 $\mathbf{m}_{-k}$ 产生的输入切片，诊断器能直接输出节点 $k$ 候选模型的局部估计分数 $\hat{q}_k(m \mid \mathbf{m}_{-k})$，而无需重跑后续节点。

在此条件下，将优化过程转化为 $T$ 轮坐标上升（Coordinate Ascent）：
- **穷举搜索总调用量**：$O(N_{\text{val}} \cdot K \cdot M^K)$
- **LLMSELECTOR 总调用量**：每轮对 $K$ 个节点依次评估 $M$ 个候选模型，总量为：

$$
\mathcal{C}_{\text{LLMSELECTOR}} = O(T \cdot K \cdot M \cdot N_{\text{val}})
$$

实证中通常 $T = 1 \sim 2$ 轮即收敛，搜索复杂度从 $M$ 的指数级直接坍缩为线性级。

### 4.3 严格美元预算与 DAG 关键路径延迟的双重约束优化

在真实生产部署中，复合 AI 系统同时受限于**总美元预算 $B$**与**端到端 SLA 延迟上限 $L_{\max}$**。设 DAG $G = (V, E)$ 的所有从源到汇的路径为 $\text{Paths}(G)$，完整约束优化为：

$$
\max_{\mathbf{m} \in \mathcal{M}^K} \; Q(\mathbf{m}) \quad \text{s.t.} \quad \sum_{k=1}^{K} c_k(m_k) \le B, \qquad \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k) \le L_{\max}
$$

借助**双层优化 / 拉格朗日松弛（Lagrangian Relaxation）**，引入成本乘子 $\lambda \ge 0$ 与延迟乘子 $\mu \ge 0$，将全局问题分解为节点级局部效用最大化：

$$
\mathcal{L}(\mathbf{m}; \lambda, \mu) = Q(\mathbf{m}) - \lambda \sum_{k=1}^{K} c_k(m_k) - \mu \cdot \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k)
$$

在单步更新节点 $k$（固定 $\mathbf{m}_{-k}$）时，记移除节点 $k$ 前后 DAG 关键路径延迟的边际变化为 $\Delta L_{\text{crit}}(k, m_k)$：
- **若节点 $k$ 位于当前关键路径上**（如上图中较慢的 `Node 2b`）：任何延迟增加都会直接推高整条 DAG 的完成时间（$\Delta L_{\text{crit}} = \ell_k(m_k) - \ell_k(m_k^{\text{cur}})$），此时局部决策 $\hat{q}_k(m_k) - \lambda c_k(m_k) - \mu \Delta L_{\text{crit}}$ 会强烈惩罚高延迟大模型；
- **若节点 $k$ 位于存在富裕时间余量（Slack）的非关键并行分支上**（如快速分支 `Node 2a`）：只要 $\ell_{2a}(m_{2a}) \le \ell_{2b}(m_{2b})$，则 $\Delta L_{\text{crit}} = 0$！此时路由优化器可以**“免费”利用并行分支的 Slack**，给 `Node 2a` 分配准确率更高但推理略慢的模型（如强推理模型），完全不拖累端到端 SLA。

通过对候选模型绘制**质量-成本上凸包（Upper Convex Hull）**并采用贝叶斯/代理模型辅助调节 $(\lambda, \mu)$，系统能以极低搜索成本精确追踪复合 AI 系统的 Pareto 最优前沿。

<div class="callout" markdown="1">
**工程陷阱提示：DAG 关键路径上的“均匀分配错觉”**
很多人直觉上认为并行多分支（如 Multi-Agent Debate 的两个并行辩手）应该分配相同规格的模型。事实上，受异构延迟与不同模型擅长领域影响，让一个快模型和一个慢模型并行时，快模型分支的延迟余量（Slack）本质上是被白白浪费的；在预算允许下，把慢但高精度的强模型或长思维链模型放在有 Slack 的非关键分支上，往往能在不增加任何端到端延迟的前提下大幅推高整体准确率。
</div>

---

## 五、实战衔接：将 MiniEngine Milestone 3 扩展为 Preble 分布式路由集群

在 `upstream-miniengine/miniengine/` 中，Milestone 3 已经为单机 GPU 引擎铺设好了全部核心观测与缓存基础设施：

| MiniEngine 真实源码文件与符号 | Milestone 3 单机职责 | 向 Preble 分布式集群演进的接口复用 |
| :--- | :--- | :--- |
| `radix_cache.py` (`RadixCache`, `RadixNode`, `MatchResult`, `CacheMetrics`, `match_prefix`) | 页对齐前缀树查找、锁定在途页（`inc_lock_ref` / `dec_lock_ref`）与 LRU 淘汰（`evict`） | 作为每个 Worker 节点的本地缓存后端；全局路由器需同步其写入与淘汰事件以维护 Global Radix Index |
| `server.py` (`GET /cache_stats`, `POST /v1/chat/completions`) | 暴露 `hit_rate`、`num_cached_pages`、`pool_num_free`、`pool_num_evictable` 等实时指标 | 全局路由器通过定期轮询或心跳订阅各 Worker 的 `/cache_stats` 获取显存水位与驱逐压力 |
| `scheduler.py` (`Scheduler`, `self.waiting`, `self.running`, `add_request`, `step`) | 维护单卡等待队列与正在运行批，执行连续批处理与 chunked prefill | 扩展 `/queue_stats` 暴露 `waiting_tokens` 与当前预估排队延迟 $W(g)$，供全局 E2 代价函数评估 $\Delta Q$ |

下面展示一个基于 Milestone 3 接口设计的精简版 **Preble-Style E2 集群路由器**核心控制流原型（仅作架构演示）：

```python
import time
from dataclasses import dataclass

@dataclass
class ReplicaTelemetry:
    url: str
    waiting_tokens: int        # 来自 scheduler.waiting 的未处理 Prefill/Decode 积压
    pool_num_free: int         # 来自 GET /cache_stats
    pool_num_evictable: int    # 来自 GET /cache_stats
    prefill_rate_tok_s: float  # 标定后的单卡 Prefill 速率 T_prefill_rate
    dec_overhead_s: float      # 当前运行批带来的排队估时 W(g)

class PrebleStyleE2Router:
    """位于多个 CS349D-MiniEngine 实例前端的状态感知路由器"""

    def __init__(self, replicas: list[ReplicaTelemetry], evict_penalty: float = 0.05):
        self.replicas = {r.url: r for r in replicas}
        # 全局简版前缀索引: prefix_chunk_hash -> set[replica_url]
        self.global_prefix_index: dict[tuple[int, ...], set[str]] = {}
        self.evict_penalty = evict_penalty

    def estimate_queue_wait(self, r: ReplicaTelemetry) -> float:
        # 近似当前排队等待延迟 W(g)
        return r.dec_overhead_s + (r.waiting_tokens / max(r.prefill_rate_tok_s, 1.0))

    def match_longest_prefix_tokens(self, tokens: list[int], url: str, page_size: int = 16) -> int:
        # 沿用 MiniEngine radix_cache.py 的页对齐粒度查询全局前缀索引
        matched = 0
        for end in range(page_size, len(tokens) + 1, page_size):
            key = tuple(tokens[:end])
            if url in self.global_prefix_index.get(key, ()):
                matched = end
            else:
                break
        return matched

    def route_request(self, prompt_tokens: list[int], page_size: int = 16) -> str:
        L = len(prompt_tokens)
        best_url = None
        best_cost = float("inf")

        for url, rep in self.replicas.items():
            hit_tokens = self.match_longest_prefix_tokens(prompt_tokens, url, page_size)
            uncached_tokens = L - hit_tokens

            # 1. 排队等待时间 W(g)
            w_g = self.estimate_queue_wait(rep)
            # 2. 剩余 Prefill 计算耗时 T_prefill(L - h)
            t_prefill = uncached_tokens / rep.prefill_rate_tok_s
            # 3. 显存压力与驱逐惩罚 C_evict(g, uncached_tokens)
            needed_pages = (uncached_tokens + page_size - 1) // page_size
            avail_pages = rep.pool_num_free + rep.pool_num_evictable
            evict_cost = self.evict_penalty if needed_pages > rep.pool_num_free else 0.0
            if needed_pages > avail_pages:
                evict_cost += 10.0  # 严厉惩罚可能触发 Retraction / OOM 的副本

            total_cost = w_g + t_prefill + evict_cost
            if total_cost < best_cost:
                best_cost = total_cost
                best_url = url

        # 路由确认后，将新前缀映射注册至选中副本（若为 Exploration，则完成按需复制）
        assert best_url is not None
        for end in range(page_size, L + 1, page_size):
            self.global_prefix_index.setdefault(tuple(prompt_tokens[:end]), set()).add(best_url)
        return best_url
```

仔细对照上述代码中的 `total_cost = w_g + t_prefill + evict_cost`：如果比较忙副本 $R_1$（`hit_tokens = h`）和闲副本 $R_2$（`hit_tokens = 0`），忽略驱逐惩罚时，$R_1$ 胜出的条件恰恰就是 $W(R_1) + \frac{L-h}{T_{\text{prefill\_rate}}} < W(R_2) + \frac{L}{T_{\text{prefill\_rate}}}$，即 $\Delta Q < \frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$！

---

## 六、深度推导与自测思考题

{% details 思考题 1：Cache-Affinity vs. Compute-Queue Skew 临界点与热点复制量化计算 %}
**题目**：某分布式推理集群由 2 个同构 GPU 副本 $R_1, R_2$ 组成，单卡实测线性 Prefill 吞吐速率为 $T_{\text{prefill\_rate}} = 50,000\text{ tokens/s}$。当前某个 ToolBench 请求携带长度为 $h = 10,000\text{ tokens}$ 的共享工具文档前缀，以及 $u = 1,000\text{ tokens}$ 的用户问题后缀（总长度 $L = 11,000\text{ tokens}$）。当前该前缀仅缓存在 $R_1$ 上，$R_2$ 完全空闲（$W(R_2) = 0$）。
1. 利用一阶临界不等式 $\Delta Q < \text{HitTokens} / T_{\text{prefill\_rate}}$，计算排队时间差 $\Delta Q = W(R_1) - W(R_2)$ 处于什么范围时应继续走 Exploitation 将请求发给 $R_1$？
2. 若在 $R_1$ 上每个已命中同前缀请求需耗费 $0.02\text{ s}$ Prefill 加上串行等效排队增量 $0.10\text{ s}$（即每积压 1 个同类请求增加 $0.12\text{ s}$ 等待），$R_1$ 排队深度达到几个请求时，单请求贪心决策会切换到 Exploration（派往 $R_2$）？
3. 假设此时出现持续突发流量（接下来还将连续到达 $k = 20$ 个共享同一前缀的请求），考虑 $R_2$ 冷启动后形成双卡热点复制，解释为什么 E2 算法应该在比第 2 问更小的排队阈值下就提前触发 Exploration？

**完整解答**：
1. **一阶临界等待差计算**：
   直接代入公式：
   $$
   \Delta Q_{\text{thresh}} = \frac{\text{HitTokens}}{T_{\text{prefill\_rate}}} = \frac{10,000}{50,000\text{ tokens/s}} = 0.20\text{ s}\; (200\text{ ms})
   $$
   因此，只要忙副本 $R_1$ 相对空闲副本 $R_2$ 的额外排队等待时间 $\Delta Q < 200\text{ ms}$，路由到 $R_1$ 复用 KV 缓存总 TTFT 更低（Exploitation 胜出）；一旦 $\Delta Q \ge 200\text{ ms}$，在 $R_2$ 重算冷前缀反而更快。
2. **单请求排队深度临界值**：
   设 $R_1$ 当前积压 $q$ 个同类请求，$W(R_1) = 0.12\,q\text{ s}$，$W(R_2) = 0$。令 $\Delta Q = 0.12\,q \ge 0.20\text{ s}$：
   $$
   q \ge \frac{0.20}{0.12} \approx 1.67 \implies q \ge 2\text{ 个请求}
   $$
   即单请求贪心视角下，当 $R_1$ 已有至少 2 个积压请求时，新请求发往 $R_2$ 做冷启动能获得更低单次延迟。
3. **持续突发流量的提前复制分摊效应**：
   对于单个请求，发往 $R_2$ 需要自付全部 $0.20\text{ s}$ 的冷启动前缀 Prefill 成本。但如果未来还有 $k = 20$ 个同前缀请求到达，一旦第一个探索请求在 $R_2$ 上完成了该 10K 前缀的计算，该前缀就已**按需复制到 $R_2$**。随后约一半（10 个）请求可以直接在 $R_2$ 上以 $0.02\text{ s}$ 命中执行，将双卡总服务能力翻倍。$0.20\text{ s}$ 的一次性冷启动惩罚被摊薄到 11 个在 $R_2$ 执行的请求上，每个请求仅分摊 $\approx 0.018\text{ s}$。只要确认持续到达率存在且 $R_2$ 显存驱逐惩罚 $\gamma C_{\text{evict}}$ 较低，Preble 在观测到 $R_1$ 利用率持续攀升（甚至 $q=1$）时即可尽早执行 Exploration 完成复制，防止后续队列呈指数发散。
{% enddetails %}

{% details 思考题 2：全局前缀树状态陈旧窗口（Staleness）与缓存颠簸（Cache Thrashing）分析 %}
**题目**：在 Preble 的两级分层调度架构中，全局路由器依赖各 GPU 副本异步上报缓存变更事件（如通过类似 MiniEngine 的 `/cache_stats` 或异步消息总线）。设一次异步状态同步的平均延迟为 $\tau = 50\text{ ms}$，集群请求到达率为 $\lambda = 200\text{ req/s}$。
1. 当副本 $R_1$ 因本地 HBM 耗尽突然按 LRU 驱逐了一个 16K Token 的热门前缀 $P$ 时，在同步完成前的 $\tau = 50\text{ ms}$ 窗口内，平均会有多少个被全局路由器“误判为仍命中 $P$”的请求继续被发往 $R_1$？
2. 这种“预期命中实则 Miss”的误判为何比单纯一次未命中更危险？请从**本地队列雪崩**与**二次驱逐连锁反应**两个角度分析，并说明 Preble 的价值感知淘汰如何缓解这一问题。

**完整解答**：
1. **陈旧窗口内的误判请求数**：
   在同步延迟窗口 $\tau = 0.05\text{ s}$ 内，以全部或部分流量（假设热门前缀占总流量比 $p_{\text{hot}}$，若全部命中 $P$ 则 $p_{\text{hot}}=1$）估算，被错误路由至 $R_1$ 的请求数量期望为：
   $$
   N_{\text{stale}} = \lambda \cdot p_{\text{hot}} \cdot \tau = 200 \times p_{\text{hot}} \times 0.05 = 10 \cdot p_{\text{hot}}\text{ 个请求}
   $$
   在全热点突发场景下，多达约 10 个请求会在全球树刷新前连续撞向已失去缓存的 $R_1$。
2. **雪崩与连锁颠簸机理及缓解**：
   - **本地队列瞬间过载**：全局路由器按“仅需算极短后缀”给 $R_1$ 分配配额，但 $R_1$ 实际不得不重算完整 16K 前缀，导致 $R_1$ 实际 Prefill 算力耗时瞬间暴涨数倍至十数倍，队列延迟 $W(R_1)$ 急剧突破临界值；
   - **二次驱逐连锁反应（Cache Thrashing）**：这批误判请求为了重算 16K 前缀，需要紧急申请大量 KV Pages，迫使 $R_1$ 进一步驱逐本地其它正在被利用的前缀，从而把同步陈旧故障扩散成大面积的 Cache Miss 风暴。
   - **Preble 的缓解措施**：（a）在本地采用**价值与频次感知淘汰**（优先保留高计算节省量、高访问密度的长共享前缀，拒绝让一次性长后缀把它挤出显存）；（b）将重要前缀的淘汰事件设为高优先级同步（甚至在“即将驱逐前”预先通知全局调度器摘除路由权重），从源头切断陈旧路由窗口。
{% enddetails %}

{% details 思考题 3：LLMSELECTOR 复杂度坍缩、DAG 关键路径优化与非单调性反例 %}
**题目**：某企业级文档分析复合 AI 系统由 $K = 5$ 个节点构成如下 DAG：
- 入口节点 $v_1$（文档切分与意图识别）；
- 随后并行扇出两个分支：分支 A 为 $v_2$（技术细节抽取）串行连接 $v_3$（代码片段验证）；分支 B 为单节点 $v_4$（合规风险独立审查）；
- 最终汇总节点 $v_5$（综合报告生成）依赖 $v_3$ 和 $v_4$ 两者均完成后触发。

候选模型池包含 $M = 4$ 个模型 $\{m_S, m_M, m_L, m_F\}$（延迟与单次成本递增）。验证集大小 $N_{\text{val}} = 200$。
1. 计算穷举搜索与执行 $T = 2$ 轮坐标迭代的 LLMSELECTOR 在模块前向调用次数上的压缩倍数。
2. 若当前分支 A 的耗时 $\ell(v_2) + \ell(v_3) = 1.2\text{ s} + 0.8\text{ s} = 2.0\text{ s}$，而分支 B 的耗时 $\ell(v_4) = 0.7\text{ s}$。在不增加整个 DAG 端到端关键路径延迟（固定 $L_{\max}$ 不变）且美元预算充裕的约束下，哪个节点存在最大的延迟松弛余量（Slack）可以用来升级为更慢但更精准的推理模型？最大可用 Slack 是多少？
3. 解释如果节点 $v_2, v_4$ 构成一个对称的双代理互相校验结构（依赖错误正交性），LLMSELECTOR 的单调性假设会如何失效，以及应当如何改造工作流分组来修复？

**完整解答**：
1. **搜索复杂度压缩倍数**：
   - 穷举搜索共有 $M^K = 4^5 = 1,024$ 种完整配置，每次配置需运行 $K = 5$ 个模块遍历 $N_{\text{val}} = 200$ 条样本，共需：
     $$
     1,024 \times 5 \times 200 = 1,024,000\text{ 次模块调用}
     $$
   - LLMSELECTOR 执行 $T = 2$ 轮坐标更新，总模块调用量为：
     $$
     T \cdot K \cdot M \cdot N_{\text{val}} = 2 \times 5 \times 4 \times 200 = 8,000\text{ 次模块调用}
     $$
   - 压缩倍数为 $\frac{1,024,000}{8,000} = \mathbf{128\times}$（若 $K$ 增至 8，该压缩比将扩大到 $39,000\times$ 以上）。
2. **DAG 关键路径与 Slack 分配**：
   - 从入口到汇聚点共有两条并行路径：$P_A: v_1 \to v_2 \to v_3 \to v_5$ 与 $P_B: v_1 \to v_4 \to v_5$。
   - 排除共享首尾 $v_1, v_5$，分支 A 耗时 $2.0\text{ s}$ 为当前瓶颈关键路径，分支 B 耗时仅 $0.7\text{ s}$。
   - 因此，非关键路径节点 **$v_4$** 拥有高达：
     $$
     \text{Slack}(v_4) = 2.0\text{ s} - 0.7\text{ s} = \mathbf{1.3\text{ s}}
     $$
     的延迟松弛余量！只要将 $v_4$ 升级为延迟不超过 $0.7 + 1.3 = 2.0\text{ s}$ 的更强模型（如强逻辑推理大模型），端到端关键路径总延迟完全不会增加（$\Delta L_{\text{crit}} = 0$），却能白白换取合规审查准确率提升。
3. **非单调性反例与修复策略**：
   - **失效机理**：若两个独立并行节点通过互检/投票互补，端到端准确率不仅取决于个体准确率 $q_2, q_4$，还取决于两者的错误相关性 $\rho_{2,4}$。假设模型 $m_F$ 单体准确率 85%，模型 $m_L$ 为 82%，但两个 $m_F$ 实例的错误高度同源（$\rho \approx 0.9$），而 $(m_F, m_L)$ 错误接近正交（$\rho \approx 0.1$），导致组合 $(m_F, m_L)$ 在汇聚裁判后的准确率高于 $(m_F, m_F)$。此时逐节点单调贪心会把 $(m_F, m_L)$ 误替换为 $(m_F, m_F)$，造成全局质量倒退。
   - **工程修复**：在建图阶段将高度耦合的并行集成/辩论组（如 $\{v_2, v_4\}$）合并为一个**耦合超模块（Super-Module）**共同评估其联合输出质量，或在诊断器打分中显式加入“与对偶分支输出差异度/互补覆盖率”的联合评估指标。
{% enddetails %}
