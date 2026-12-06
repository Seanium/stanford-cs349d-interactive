Stanford CS349D（Spring 2026）前 12 讲聚焦单引擎与单模型池的物理执行——以 PagedAttention 消除显存碎片（[Lecture 03](../lec03-serving-engines/)）、以 Continuous Batching 压缩迭代气泡（[Lecture 05](../lec05-batching/)）、以 PD 分离解耦 TTFT 与 TPOT（[Lecture 06](../lec06-disaggregation/)）、以分层上下文缓存与高效注意力逼近硬件屋顶（[Lecture 09](../lec09-context-management/)、[Lecture 10](../lec10-efficient-attention/)）。从 **Lecture 14: Load Balancing & Routing**（Wed May 13，紧邻 [Milestone 3](../milestone3-chunked-radix/) 交付节点）起，课程上移至**集群控制面**（Cluster Control Plane）与**多模型编排层**（Multi-Model Orchestration）：当底层部署 $N$ 个有状态 GPU 推理副本、上层应用由 $K$ 个异构模型节点组成 DAG 时，如何联合求解请求路由、负载平衡与模型分配？

本精学版系统拆解本讲两篇必读论文——**[Preble](https://arxiv.org/abs/2407.00023)**（UCSD, 2024）与 **[LLMSELECTOR](https://arxiv.org/abs/2502.14815)**（Stanford / Databricks, 2025）——完整补全 M/G/1 热点队列发散、含二次注意力项的 E2 临界推导、弹性前缀复制分摊界、价值感知驱逐权重、坐标上升单调性收敛证明、DAG 关键路径 Slack 升级定理与错误相关性非单调反例，并直接映射到 `CS349D-MiniEngine` Milestone 3 的真实源码接口。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 无状态路由失效</div>
    <p>共享前缀负载下，Round-Robin 令集群有效缓存容量与复用率坍缩至 $1/N$；严格粘性哈希则触发 M/G/1 热点队尾发散，其余 $N-1$ 卡算力空转。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. Preble · E2 协同调度</div>
    <p>以全局前缀树 + 两级分层调度量化 $\Delta Q$ 与省算时间 $\Delta T_{\text{save}}(h)$，动态切换 Exploitation 与按需复制 Exploration，平均延迟降 <strong>1.5×–14.5×</strong>，p99 降 <strong>2×–10×</strong>。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. LLMSELECTOR · DAG 优化</div>
    <p>利用端到端单调性与 LLM 模块诊断器执行坐标上升，将 $O(M^K)$ 组合爆炸压缩至 $O(T K M N_{\text{val}})$，并借非关键路径 Slack 实现零延迟增量升级，准确率提升 <strong>5%–70%</strong>。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. MiniEngine M3 集群扩展</div>
    <p>复用 <code>radix_cache.py</code>、<code>GET /cache_stats</code> 与 <code>scheduler.py</code> 队列指标，构建可落地的 Preble 式多副本状态感知路由器。</p>
  </div>
</div>

---

## 一、全栈定位：为什么无状态负载均衡在 LLM 集群中失效？

传统 Web/RPC 微服务负载均衡器（如 Nginx、Envoy）隐含一项根本前提：后端副本是**无状态**（Stateless）的，请求派往任意副本的单次服务时间分布相同，因此仅追踪瞬时活跃连接数或队列深度即可逼近最优调度。现代 LLM 推理集群在两个正交层面上彻底打破了这一前提：

1. **同模型多副本层（Preble 解决的问题）**：每台 GPU 副本的 HBM 中都驻留数十 GB 与历史 Prompt 强绑定的前缀 KV Cache（ToolBench 工具规范、VideoQA 视频帧特征、RepoQA 代码库上下文、多轮对话历史）。同一请求路由到“持有缓存的忙卡”与“无缓存的闲卡”，实际计算量可相差一个数量级。
2. **异构多模型编排层（LLMSELECTOR 解决的问题）**：生产级 AI 应用已从单次孤立 Prompt 演进为由 $K$ 个相互依赖的 LLM 调用构成的**复合 AI 系统**（Compound AI System，如 Multi-Agent Debate、Self-Refine、检索-重排-生成-校验流水线）。决策维度从“选哪张物理卡”扩展为在预算与 SLA 约束下为每个 DAG 节点挑选最优模型规格。

| 决策维度 | 传统无状态负载均衡 | 单提示词路由器（RouteLLM / FrugalGPT） | Preble（L14 必读） | LLMSELECTOR（L14 必读） |
| :--- | :--- | :--- | :--- | :--- |
| **优化对象** | 同构无状态 Worker | 单次独立 LLM 调用 | 同模型 $N$ 个带 KV 状态的 GPU 副本 | 由 $K$ 个异构节点组成的复合 AI DAG |
| **核心状态与约束** | 瞬时队列深度 / 连接数 | 单次输入难度 vs. 单次调用成本 | 全局前缀树命中分布 + 排队倾斜 $\Delta Q$ + HBM 驱逐压力 | 节点间误差传播耦合 + 美元预算 $B$ + DAG 关键路径延迟 $L_{\max}$ |
| **搜索 / 调度算法** | Round-Robin / Least-Loaded | 二分类器 / 置信度级联阈值 | **E2 算法**（Exploitation + Exploration）+ 价值感知协同淘汰 | 基于单调性与 LLM 诊断器的**坐标上升** + 拉格朗日松弛 |
| **核心收益** | 均匀 CPU/IO 吞吐 | 单次调用降本 | **1.5×–14.5× 平均延迟降低，2×–10× p99 尾延迟降低** | **5%–70% 端到端准确率提升**（线性搜索开销） |

### 1.1 同模型多副本的两极失衡：1/N 缓存坍塌 vs. M/G/1 队列发散

设集群有 $N$ 张同构 GPU，处理高前缀共享负载（例如 ToolBench 共享前缀 $h = 12{,}000$ tokens、用户后缀 $u = 500$ tokens）。观察两种经典无状态/静态路由策略在物理层面如何失效：

<div class="formula-card">

<div class="box-label">第一性原理定量分析 · 两种极端路由的物理退化界</div>

**极端 A：无状态轮询 / 最短队列（Round-Robin / Least-Loaded）**

假设某共享前缀 $P$ 的 KV 占用显存为 $M(P)$，在热点时间窗内连续到达 $K$ 条共享该前缀的请求，均匀打散至 $N$ 张 GPU（每卡约 $K/N$ 条）：
- **冗余 Prefill 膨胀**：每张 GPU 都必须独立执行至少 $1$ 次完整的冷前缀 Prefill，全集群重复计算前缀的次数从最优的 $1$ 次膨胀至 $\min(K, N)$ 次；当 $K \approx N$ 时，缓存命中率跌至 $0$，单卡命中机会缩水至 $1/N$。
- **有效 HBM 容量缩水**：同一份热门前缀 $P$ 在全集群 HBM 中被冗余保存 $N$ 份，集群不重复前缀总容量从 $N \cdot C_{\text{HBM}}$ 坍塌至 $C_{\text{HBM}}$（缩水至 $1/N$），迫使冷门前缀提前被驱逐。

**极端 B：严格一致性哈希 / 严格前缀粘性（Consistent Hashing / Sticky Prefix Affinity）**

将所有命中前缀 $P$ 的请求强制固定路由到单一持有副本 $R_1$。设前缀 $P$ 的请求到达率为 $\lambda_p$，副本 $R_1$ 在缓存命中模式下的服务时间随机变量为 $S_{\text{hit}}$（均值 $\mathbb{E}[S_{\text{hit}}] = 1/\mu_1$，二阶矩 $\mathbb{E}[S_{\text{hit}}^2]$），利用率 $\rho_1 = \lambda_p / \mu_1$。由 **Pollaczek–Khinchine 公式**（M/G/1 排队模型），副本 $R_1$ 的期望排队等待时间为：

$$W_q(R_1) = \frac{\lambda_p \, \mathbb{E}[S_{\text{hit}}^2]}{2(1 - \rho_1)} = \frac{\rho_1}{1 - \rho_1} \cdot \frac{1 + C_S^2}{2 \mu_1}$$

其中 $C_S^2 = \text{Var}(S_{\text{hit}}) / \mathbb{E}[S_{\text{hit}}]^2$ 为服务时间变异系数平方。当突发热点流量令 $\rho_1 \to 1^-$ 时：
- 分母 $1 - \rho_1 \to 0^+$，副本 $R_1$ 的排队延迟与 p99 尾延迟呈双曲线发散至无穷大；
- 与此同时，其余 $N - 1$ 张 GPU 若无其他流量，利用率保持 $\rho_2 = \dots = \rho_N \approx 0$，集群出现严重算力搁浅。

</div>

### 1.2 CS349D 课程路由谱系横向对照

本讲的 Preble 并非孤立设计，而是整个 CS349D 集群控制面演进的关键节点，与前后章节中的生产级路由器形成清晰的技术继承关系：

| 集群路由器 / 系统 | 所属课程 | 核心状态视图 | 解决的主要矛盾 |
| :--- | :--- | :--- | :--- |
| **Preble** | 本讲（L14） | 全局前缀树（Radix Index）+ 每卡排队估时与驱逐价值 | 同模型多副本下的 **Cache-Affinity vs. Compute-Queue Skew**，引入 E2 动态分流与按需复制 |
| **SGLang Cache-Aware Router** | [Lecture 08](../lec08-sglang-guest/) | 近似前缀树（Approximate Radix Tree）+ 负载阈值切换 | 工程极简化：低负载走前缀匹配、负载失衡超阈值时切回最短队列，亚毫秒控制面开销 |
| **NVIDIA Dynamo KV-Aware Router** | [Lecture 06](../lec06-disaggregation/) | 块哈希重叠计数（Block Overlap Hash）+ PD 分离池负载 | 面向分离式集群（Prefill 池与 Decode 池），联合评估本地 KV 重叠、排队与 NIXL 传输代价 |
| **Mooncake Conductor** | [Lecture 09](../lec09-context-management/) | 全局分布式 DRAM/SSD KVCache 池 + Prefill 队列预测 | 当热点前缀过载时，不再在闲卡从头重算，而是通过 **RDMA Direct** 拉取远端 KV 实现迁移 |
| **Autellix / Parrot** | [Lecture 15](../lec15-agentic-workflows/) | 跨请求的完整 Agent 程序进度（MLFQ）+ 语义变量 DAG | 将调度单元从单条请求提升为多步 Agent 程序，消除程序级队头阻塞（Program-Level HoL） |

---

## 二、必读论文一：Preble（分布式前缀感知调度）

**文献出处**：Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang（UCSD），*Preble: Efficient Distributed Prompt Scheduling for LLM Serving*，2024 年 5 月，[`arXiv:2407.00023`](https://arxiv.org/abs/2407.00023)。

### 2.1 问题背景与两级分层调度架构

单机引擎的 RadixAttention（SGLang）与 Automatic Prefix Caching（vLLM）将前缀 KV Cache 组织为基数树或哈希块表，解决了单卡内的重复 Prefill 问题。但扩展至 $N$ 节点分布式集群时，控制面面临时间尺度冲突：**跨卡路由需要全局前缀分布与负载视图**，而**卡内连续批处理需要在毫秒级迭代周期内动态组批与分页分配**。若把两层揉进单一中心调度器，网络往返（RTT）与全局锁会彻底拖垮单卡迭代速率。

Preble 因此提出**两级分层协同调度架构**（Hierarchical Scheduling Mechanism）：

1. **全局请求级调度器（Global Request-Level Scheduler）**：位于集群入口，维护一棵轻量级**全局前缀树**（Global Prefix Tree / Global Radix Index）。树节点仅存储 Token 序列拓扑、持有该前缀的 GPU 副本集合、前缀长度、访问频次、近期时间戳与重算价值，**不存储任何实际 KV 张量**。它在请求到达时以微秒级开销完成最长前缀匹配（Longest Prefix Match）与 E2 决策。
2. **本地迭代级调度器（Per-GPU Iteration-Level Scheduler）**：运行在每台 GPU 引擎内部，独立执行 Continuous Batching、PagedAttention 与本地 RadixCache 分配/驱逐，并异步将关键状态增量（新写入前缀、淘汰事件、当前等待队列 Token 积压、可用/可驱逐页水位）回传给全局调度器。

```text
                     Incoming Requests (ToolBench / VideoQA / Multi-Turn)
                                              │
                                              ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────┐
  │                       Global Request-Level Scheduler (Preble Router)                  │
  │                                                                                       │
  │  1. Global Prefix Tree (Radix Index)            2. Replica Load & Memory Telemetry    │
  │     [root]                                         ┌─────────┬──────────┬──────────┐  │
  │       ├── "sys_tool_schema (8K)" ──► {R1}          │ Replica │ Queue W  │ Free KV  │  │
  │       │      └── "user_ctx_A (4K)" ─► {R1, R2}     │   R1    │  420 ms  │    8%    │  │
  │       └── "video_frame_X (16K)" ───► {R3}          │   R2    │   15 ms  │   64%    │  │
  │     (+ access freq, token len, compute value)      │   R3    │   90 ms  │   40%    │  │
  │                                                    └─────────┴──────────┴──────────┘  │
  │  3. E2 Decision Gate:                                                                 │
  │     • Exploitation: ΔQ < ΔT_save(h) - γ·ΔC_evict   ──► Route to cached replica R_hit  │
  │     • Exploration : ΔQ ≥ Threshold OR short hit    ──► Route to idle replica R_idle   │
  │                                                        (Triggers On-Demand Replicate) │
  └───────────────┬─────────────────────────────┬─────────────────────────────┬───────────┘
                  │ Route (Hit / Exploit)       │ Route (Cold / Explore)      │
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

---

### 2.2 核心推导：Cache-Affinity 与 Compute-Queue Skew 的临界方程

Preble 的核心调度算法为 **E2**（Exploitation + Exploration）。其物理本质是把“前缀命中长度”折算为**绝对节省的 GPU 计算时间**，再与“排队等待时间差”和“显存驱逐惩罚”放在同一时间量纲（秒）下直接做减法决策。

<div class="formula-card">

<div class="box-label">公式推导 1 · 一阶线性边界、因果二次注意力消除与完整 E2 代价函数</div>

设新到达请求 $r$ 的输入总长度为 $L_r$。比较两台代表性同构 GPU 副本：
- **忙副本 $R_1$（Cache Hit）**：本地 HBM 命中前缀长度 $h = \text{HitTokens} \in [0, L_r]$，未命中后缀 $u = L_r - h$，当前排队等待估时为 $W(R_1)$；
- **闲副本 $R_2$（Cold Miss）**：命中长度为 $0$，需重算全部 $L_r = h + u$ 个 token，当前排队等待估时为 $W(R_2) \le W(R_1)$。

定义两台副本之间的**排队等待时间差**（Queueing Wait Differential）：

$$\Delta Q \triangleq W(R_1) - W(R_2)$$

**Step 1：一阶线性 Prefill 模型（中短上下文工程速算边界）**

在 GEMM 投影（QKV/O 投影与 MLP）主导的中短上下文区间，单卡有效 Prefill 吞吐近似为常数 $T_{\text{prefill\_rate}}$（tokens/s）。路由至 $R_1$ 与 $R_2$ 的预估 TTFT 分别为：

$$\text{TTFT}(R_1) = W(R_1) + \frac{L_r - h}{T_{\text{prefill\_rate}}}, \qquad \text{TTFT}(R_2) = W(R_2) + \frac{L_r}{T_{\text{prefill\_rate}}}$$

令利用缓存（$R_1$）严格优于冷启动重算（$R_2$），即 $\text{TTFT}(R_1) < \text{TTFT}(R_2)$：

$$W(R_1) + \frac{L_r - h}{T_{\text{prefill\_rate}}} < W(R_2) + \frac{L_r}{T_{\text{prefill\_rate}}}$$

左右消去 $\frac{L_r}{T_{\text{prefill\_rate}}}$ 并移项，得到一阶核心临界判据：

$$\Delta Q = W(R_1) - W(R_2) < \frac{h}{T_{\text{prefill\_rate}}} = \frac{\text{HitTokens}}{T_{\text{prefill\_rate}}}$$

- 当 $\Delta Q < h / T_{\text{prefill\_rate}}$：缓存省算收益超过额外排队损耗，**Exploitation 胜出**（发往 $R_1$）；
- 当 $\Delta Q \ge h / T_{\text{prefill\_rate}}$：排队倾斜吞噬了全部缓存收益，**Exploration 胜出**（发往 $R_2$ 冷算并顺势复制前缀）。

**Step 2：计入因果自注意力二次项的精确模型（长上下文区间）**

当 $h$ 达到数万 token 时，自注意力 $QK^T V$ 的 $O(L^2)$ 项不可忽略。在因果掩码（Causal Mask）下，计算第 $h+1$ 至 $h+u$ 个未命中后缀 token 时，第 $h+j$ 个 token（$j = 1, \dots, u$）需与前 $h + j$ 个历史 token 计算注意力点积。因此后缀阶段的总注意力交互对数为精确梯形求和：

$$N_{\text{attn}}(u, h) = \sum_{j=1}^{u} (h + j) = u h + \frac{u(u + 1)}{2} \approx u \left(h + \frac{u}{2}\right)$$

结合每 token 线性投影与 MLP 计算耗时系数 $\alpha$（$\text{s/token}$），以及每对注意力点积的计算耗时系数 $\beta$（$\text{s/token}^2$），从已缓存前缀 $h$ 出发计算 $u$ 个后缀 token 的精确 Prefill 耗时为：

$$T_{\text{prefill}}(u, h) = \alpha \cdot u + \beta \cdot u \left(h + \frac{u}{2}\right)$$

**Step 3：省算时间 $\Delta T_{\text{save}}(h, u)$ 的代数化简（交叉项精确抵消）**

在冷启动副本 $R_2$ 上，$h = 0$ 且需重算全部 $h + u$ 个 token，耗时为：

$$T_{\text{prefill}}(h + u, 0) = \alpha(h + u) + \frac{1}{2}\beta (h + u)^2 = \alpha h + \alpha u + \frac{1}{2}\beta h^2 + \beta u h + \frac{1}{2}\beta u^2$$

在命中副本 $R_1$ 上，耗时为：

$$T_{\text{prefill}}(u, h) = \alpha u + \beta u h + \frac{1}{2}\beta u^2$$

两式相减，注意后缀内部项 $\alpha u + \frac{1}{2}\beta u^2$ **以及后缀-前缀交叉注意力项 $\beta u h$ 全部精确抵消**：

$$\Delta T_{\text{save}}(h, u) = T_{\text{prefill}}(h + u, 0) - T_{\text{prefill}}(u, h) = \alpha h + \frac{1}{2}\beta h^2$$

这一简洁结果揭示了一个反直觉的系统规律：**缓存前缀 $h$ 所节省的绝对 Prefill 时间仅取决于前缀长度 $h$ 自身（线性项 + 二次项），而与当前请求附带的未命中后缀长度 $u$ 完全无关**（因为后缀 $u$ 无论在 $R_1$ 还是 $R_2$ 上都必须与前 $h$ 个前缀 token 执行完全相同的交叉注意力 $\beta u h$）。随着 $h$ 增大，二次项 $\frac{1}{2}\beta h^2$ 使缓存亲和力的时间护城河呈超线性加宽。

**Step 4：纳入显存驱逐惩罚的完整 E2 路由代价函数**

在冷启动副本 $R_2$ 上新增未命中后缀（或完整前缀）的 KV Cache，可能挤出 $R_2$ HBM 中其他低频但仍有复用价值的前缀。设该预期驱逐代价为 $C_{\text{evict}}(g, u_{r,g})$（权重 $\gamma \ge 0$），则 Preble 对所有候选副本 $g \in \{1, \dots, N\}$ 最小化综合代价：

$$g^* = \arg\min_{g \in \{1, \dots, N\}} J(r, g), \qquad J(r, g) = W(g) + T_{\text{prefill}}(L_r - h_{r,g},\, h_{r,g}) + \gamma \cdot C_{\text{evict}}(g, L_r - h_{r,g})$$

</div>

---

### 2.3 弹性热点复制（Elastic Prefix Replication）与分摊盈亏推导

单请求贪心视角会低估 Exploration 的长期收益：当一个探索请求被派往空闲副本 $R_2$ 并完成冷启动 Prefill 后，热门前缀 $P$ 的 KV 状态便已**按需复制**（On-Demand Replication）并常驻在 $R_2$ 的本地 HBM 中，后续所有共享 $P$ 的请求立即获得双卡并发命中能力。

<div class="formula-card">

<div class="box-label">公式推导 2 · 多请求分摊盈亏条件与稳态热点副本数 $r^*(P)$</div>

**1. 有限时间窗分摊准则**

假设未来窗口内还将有 $k$ 条共享前缀 $P$ 的请求在时刻 $t_1, \dots, t_k$ 到达。若第 $1$ 条请求选择在 $R_2$ 触发 Exploration，需一次性支付冷启动与驱逐成本 $\Delta T_{\text{save}}(h) + \gamma C_{\text{evict}}(R_2, h)$；但此后到达的请求将均摊到 $\{R_1, R_2\}$ 两卡上，令每次请求的排队等待从 $W_{R_1}(t_i)$ 降至 $W_{R_2}(t_i)$。因此只要累积排队节省超越一次性复制成本，即可提前触发复制：

$$\sum_{i=1}^{k} \Big(W_{R_1}(t_i) - W_{R_2}(t_i)\Big) \;>\; \Delta T_{\text{save}}(h) + \gamma \cdot C_{\text{evict}}(R_2, h)$$

对比单请求临界条件（$k = 1$）：持续突发流量（$k \gg 1$）将冷启动成本摊薄为原来的 $1/k$，因此当全局调度器监测到前缀 $P$ 的到达率 $\lambda_p$ 持续攀升时，应在 $\Delta Q$ 远未达到单请求阈值前就主动触发 Exploration 扩容副本。

**2. 稳态弹性副本数下界**

设单张 GPU 在前缀 $P$ 命中状态下的服务速率为 $\mu_{\text{hit}}(P)$（req/s），生产 SLO 要求单卡最高安全利用率不超过 $\rho_{\max} < 1$（例如 $\rho_{\max} = 0.8$ 以避免 M/G/1 尾延迟发散）。则维持热点前缀 $P$ 稳定服务所需的最小持有副本数为：

$$r^*(P) = \min\!\left(N,\; \left\lceil \frac{\lambda_p}{\rho_{\max} \cdot \mu_{\text{hit}}(P)} \right\rceil\right)$$

- 当 $\lambda_p$ 较低时，$r^*(P) = 1$：Preble 将该前缀高密度收拢在 $1$ 张卡上，避免在其余 $N-1$ 张卡中浪费 HBM；
- 当 $\lambda_p$ 突增时，E2 自动将 $P$ 弹性复制到 $r^*(P)$ 张卡，使每卡利用率回落至 $\rho_g = \frac{\lambda_p}{r^*(P) \mu_{\text{hit}}(P)} \le \rho_{\max}$，随后停止继续扩散，精准兼顾缓存容量与集群尾延迟。

</div>

---

### 2.4 交互实验：冷重算代价 vs. 跨节点 KV 迁移的物理边界

Preble 的 Exploration 分支通过**在空闲副本上从头重算**（Compute-based Exploration）完成前缀复制，避免占用跨节点网络带宽；而 [Lecture 09](../lec09-context-management/) 的 Mooncake 与 [Lecture 06](../lec06-disaggregation/) 的 Dynamo NIXL 则倾向于通过高速 RDMA/PCIe 直接**拉取已有 KV Cache**（Transfer-based Exploration）。两者孰优孰劣，完全取决于前缀长度 $h$ 下的二次重算代价 $\Delta T_{\text{save}}(h) = \alpha h + \frac{1}{2}\beta h^2$ 与互联传输耗时 $T_{\text{xfer}}(h) = \frac{h \cdot m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}}$ 的大小关系。

<div class="interactive-widget" data-widget="cs349d-hicache-tier"></div>

<div class="intuition-box">

<div class="box-label">交互实验指导 · 扫描前缀长度 $L$ 与压缩率，定量定位 Preble Exploration 的物理边界</div>

在上方交互面板中依次执行以下两组参数扫描（以 8B GQA 模型、$128\text{ KiB/token}$ KV 与 H100 约 $450\text{ TFLOPS}$ 有效算力为基准）：

1. **观察二次项主导的相变（固定压缩 `1×`，将 $L$ 从 `4 K` → `32 K` → `128 K` 拖动）**：
   - **`L = 4 K`**：H100 重算仅需 **`155 ms`**，PCIe5 DRAM 拉取 `10 ms`，200Gb RDMA 拉取 `20 ms`。在千兆/万兆低速以太网集群下，Preble 的“闲卡冷重算 Exploration”延迟极低且不消耗网络带宽，非常高效。
   - **`L = 32 K`**：H100 重算飙升至 **`1791 ms`**（增长 $11.6\times$），而 RDMA 仅线性增长 $8\times$ 至 `160 ms`。此时 Preble 的 $\Delta Q$ 容忍阈值被拉宽到约 $1.8$ 秒——只要热点副本排队低于 $1.8$ 秒，Preble 会死守 Exploitation。
   - **`L = 128 K`**：由于 $O(L^2)$ 注意力项彻底支配，H100 重算暴增至 **`14668 ms`**（接近 15 秒！），而 200Gb RDMA 传输仅需 `640 ms`（快 $22.9\times$）。**核心工程结论**：当共享前缀进入超长上下文区（$h \ge 32\text{K}$）且集群具备高速 RDMA 时，单纯靠 Preble 的“冷重算复制”会支付无法接受的尾延迟尖峰，现代集群必须将 Preble 路由与 Mooncake/NIXL 的**跨机 RDMA KV 复制**结合。
2. **观察压缩杠杆（固定 `L = 128 K`，将压缩倍率从 `1×` 滑至 `4×`）**：
   - KV 传输体积从 `16.00 GB` 缩至 `4.00 GB`，RDMA 拉取压低至 `160 ms`、NVMe SSD 降至 `571 ms`，大幅降低了跨副本迁移与弹性扩容的物理门槛。

</div>

---

### 2.5 协同淘汰与反颠簸机制：为什么朴素 LRU 会摧毁分布式路由？

分布式前缀路由中最隐蔽的系统退化来自**全局路由视图与本地驱逐决策脱节**。假设本地 GPU 副本仅执行朴素 LRU（Least Recently Used）淘汰：

1. **缓存污染（Cache Pollution）**：一批一次性超长独立请求（无后续复用）涌入副本 $R_1$，占据大量 KV 页并将刚刚静默了几秒的高价值共享前缀 `sys_tool_schema (8K)` 驱逐出 HBM。
2. **陈旧窗口引发的缓存颠簸（Stale-Route Thrashing）**：全局路由器依赖异步心跳或统计轮询同步副本缓存状态。设状态同步延迟为 $\tau$，集群总到达率为 $\lambda$，热点前缀占比为 $p_{\text{hot}}$，则在驱逐已发生但全局树尚未更新的陈旧窗口内，期望会有：

$$N_{\text{stale}} = \lambda \cdot p_{\text{hot}} \cdot \tau$$

条请求被全局路由器误判为“命中 $R_1$”而继续派往 $R_1$。这些请求在 $R_1$ 上全部遭遇意外 Cache Miss，被迫触发全量重算，导致 $R_1$ 排队延迟骤增并紧急抢占更多 KV 页，进而驱逐其他活跃前缀，形成级联雪崩。

<div class="formula-card">

<div class="box-label">公式推导 3 · 价值感知淘汰（Value-Aware Eviction）的单位显存省算密度</div>

淘汰决策的本质是**单位 HBM 容量所能挽回的未来总 Prefill 计算时间最大化**（经典的加权背包性价比准则）。对一个长度为 $h_p$、近期访问频率估计为 $f_p$（次/秒）的前缀节点 $p$：
- 其在本地 HBM 中占用的物理显存为 $M_{\text{KV}}(h_p) = m_{\text{KV}} \cdot h_p$（$m_{\text{KV}}$ 为单 token KV 字节数）；
- 保留该前缀在单位时间内节省的期望 GPU 计算时间为 $f_p \cdot \Delta T_{\text{save}}(h_p) = f_p \left(\alpha h_p + \frac{1}{2}\beta h_p^2\right)$。

两者相除，得到前缀节点 $p$ 的**单位显存计算保护价值密度**：

$$V_{\text{density}}(p) = \frac{f_p \cdot \Delta T_{\text{save}}(h_p)}{M_{\text{KV}}(h_p)} = \frac{f_p}{m_{\text{KV}}} \left(\alpha + \frac{1}{2}\beta h_p\right)$$

该公式直接解释了 Preble 淘汰策略的设计依据：
- 即使访问频次 $f_p$ 相同，**更长的共享前缀 $h_p$ 在单位显存上具有严格更高的省算价值**（因线性项被 $h_p$ 约去后，二次注意力项仍保留了随 $h_p$ 线性增长的 $\frac{1}{2}\beta h_p$ 溢价）；
- 一次性长后缀由于 $f_p \to 0$，其保护价值 $V_{\text{density}} \to 0$，应被最先回收，绝不允许驱逐高频共享前缀；
- 当高价值共享前缀确因容量耗尽必须被淘汰时，本地副本需主动向全局路由器发送高优先级注销事件（或提前摘除该副本的路由权重），将陈旧窗口 $\tau$ 压缩至最低。

</div>

### 2.6 Preble 评测汇总与基线对照

论文在 **ToolBench**（高频共享工具文档前缀）、**VideoQA**（超长多模态共享上下文）、多轮对话及混合偏斜到达模式（Skewed Arrival Patterns）下，于 Mistral-7B 与 Llama-2-70B 等开源大模型分布式集群上完成了端到端评测：

| 对比基线 | 核心瓶颈 | Preble 实测优势 |
| :--- | :--- | :--- |
| **Round-Robin / Least-Loaded**（vLLM 无状态路由） | 打散前缀导致 $>80\%$ 冗余 Prefill 与 $1/N$ HBM 容量缩水 | 高共享率负载下消除绝大部分冗余计算，避免算力提前饱和 |
| **Consistent Hashing / 严格粘性路由** | 偏斜热点导致单卡 M/G/1 排队发散，其余 GPU 空转 | 通过 E2 Exploration 按需复制热点前缀，动态打平队列倾斜 |
| **SGLang 早期朴素多副本路由** | 缺乏定量时间折算与淘汰协同，易发生过载与缓存颠簸 | 综合对比 SOTA 基线实现 **1.5×–14.5× 平均延迟降低** 与 **2×–10× p99 尾延迟降低** |

---

## 三、必读论文二：LLMSELECTOR（复合 AI 系统节点级路由）

**文献出处**：Lingjiao Chen, Jared Quincy Davis, Boris Hanin, Peter Bailis, Matei Zaharia（Stanford / Databricks），*Optimizing Model Selection for Compound AI Systems*，2025 年 2 月，[`arXiv:2502.14815`](https://arxiv.org/abs/2502.14815)。

### 3.1 从单提示词路由到复合 AI DAG 组合爆炸

单模型路由（Monolithic Prompt Routing，如 FrugalGPT、RouteLLM）只处理孤立请求：面对一条输入，在大小模型池中执行一维分类或级联决策，搜索空间大小为 $M$。但前沿生产应用普遍采用**复合 AI 系统**（Compound AI Systems），将 $K$ 个异构 LLM 模块组织为有向无环图（DAG）：

```text
  [模式 A: 单提示词路由 (Monolithic Prompt Routing)]
  User Prompt ──► [ Router ] ──► 选 1 个模型 m ∈ {Small, ..., Frontier} ──► Output
  搜索空间大小: M （一维独立决策，无跨步误差耦合）

  [模式 B: 复合 AI 系统 DAG 节点级路由 (LLMSELECTOR)]
                                ┌──► [Node 2a: 正方推理 m_2a] ──┐
  Input ──► [Node 1: 拆解 m_1] ─┤                               ├──► [Node 3: 裁判 m_3] ──► Output
                                └──► [Node 2b: 反方质疑 m_2b] ──┘
  搜索空间大小: M^K （例如 M = 5, K = 8 时高达 5^8 = 390,625 种配置！）
```

复合系统的模型选择面临两重根本障碍：
1. **能力异构性打破“全用最强模型”直觉**：不同模型在子任务上专长迥异（代码生成、长文信息抽取、严格逻辑审校、结构化格式遵循）。将所有节点统一绑定到单一旗舰模型不仅成本高昂，实证中端到端准确率往往远低于“专才组合”的异构配置。
2. **上游分布漂移与 $M^K$ 组合爆炸**：节点 $v_i$ 的模型选择会改变其输出分布与错误模式，从而改变下游节点 $v_j$ 的输入难度（例如生成器的幻觉类型直接决定审校器能否检出）。因此不能将各节点完全独立评测，而穷举全部 $\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K$ 在验证集 $\mathcal{D}_{\text{val}}$（大小 $N_{\text{val}}$）上运行端到端评测的总前向调用量高达 $N_{\text{val}} \cdot K \cdot M^K$，在资金与时间上完全不可行。

---

### 3.2 核心推导：单调性定理、坐标上升收敛与复杂度坍缩

给定工作流 DAG $G = (V, E)$（$|V| = K$）、候选模型池 $\mathcal{M} = \{m^{(1)}, \dots, m^{(M)}\}$、验证集 $\mathcal{D}_{\text{val}}$（样本量 $N_{\text{val}}$）、每节点平均美元成本 $c_k(m_k)$ 与平均执行延迟 $\ell_k(m_k)$，**复合系统模型选择问题**（Model Selection Problem, MSP）形式化为：

$$\max_{\mathbf{m} = (m_1, \dots, m_K) \in \mathcal{M}^K} \; Q(m_1, \dots, m_K)$$

$$\text{s.t.} \quad \sum_{k=1}^{K} c_k(m_k) \le B, \qquad \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k) \le L_{\max}$$

其中 $\text{Paths}(G)$ 为 DAG 从源节点到汇节点的全部有向路径集合。LLMSELECTOR 依托两项实证与理论洞察击穿 $O(M^K)$ 壁垒：

1. **端到端单调性（End-to-End Monotonicity）**：固定其余节点的模型配置 $\mathbf{m}_{-k}$ 时，系统端到端质量 $Q(m_k, \mathbf{m}_{-k})$ 通常是模块 $k$ 在当前上游输入分布下的局部性能 $q_k(m_k \mid \mathbf{m}_{-k})$ 的单调非减函数。
2. **基于 LLM 的模块级诊断器（Diagnostic LLM）**：无需把模块 $k$ 的每个候选输出送入全部下游节点重跑整条 DAG，直接利用诊断 LLM（Judge）对模块 $k$ 的局部输入-输出切片打分，以极低开销获得高保真局部估计 $\hat{q}_k(m \mid \mathbf{m}_{-k})$。

<div class="formula-card">

<div class="box-label">公式推导 4 · 坐标上升单调收敛证明与 $O(M^K) \to O(T K M)$ 复杂度压缩比</div>

**Step 1：坐标上升更新规则与单调收敛保证**

设系统端到端质量可表示为 $Q(\mathbf{m}) = F\big(q_1(m_1 \mid \mathbf{m}_{-1}), \dots, q_K(m_K \mid \mathbf{m}_{-K})\big)$，满足模块级单调性：对任意 $k \in \{1, \dots, K\}$，

$$q_k(m_k' \mid \mathbf{m}_{-k}) \ge q_k(m_k \mid \mathbf{m}_{-k}) \implies Q(m_k', \mathbf{m}_{-k}) \ge Q(m_k, \mathbf{m}_{-k})$$

LLMSELECTOR 从初始配置 $\mathbf{m}^{(0)}$ 出发，在第 $t$ 轮迭代中依次扫描节点 $k = 1, \dots, K$。记更新节点 $k$ 前的当前配置为 $\mathbf{m}_{\text{cur}}$，固定其余 $K-1$ 个节点 $\mathbf{m}_{-k}$，在本地切片上评测所有 $M$ 个候选模型并更新：

$$m_k^{\text{new}} = \arg\max_{m \in \mathcal{M}} \; \hat{q}_k(m \mid \mathbf{m}_{-k})$$

若局部诊断器保持序一致性（即 $\hat{q}_k(m_k^{\text{new}}) \ge \hat{q}_k(m_k^{\text{cur}}) \iff q_k(m_k^{\text{new}}) \ge q_k(m_k^{\text{cur}})$），则每一步坐标更新严格满足：

$$Q(\mathbf{m}^{(t, k)}) = Q(m_k^{\text{new}}, \mathbf{m}_{-k}) \ge Q(m_k^{\text{cur}}, \mathbf{m}_{-k}) = Q(\mathbf{m}^{(t, k-1)})$$

由于离散配置空间 $\mathcal{M}^K$ 有限且有上界 $Q_{\max} \le 1$，单调非减序列 $\{Q(\mathbf{m}^{(t, k)})\}$ 必然在有限步内收敛至坐标级驻点（局部 Nash 最优）；若进一步满足跨节点性能解耦（$q_k$ 仅依赖 $m_k$），则 $T = 1$ 轮即可精确抵达全局最优 $\mathbf{m}^*$。在真实耦合工作流中，实证表明 $T = 1 \sim 2$ 轮即可充分收敛。

**Step 2：模块前向调用复杂度精确压缩比**

- **穷举搜索**：遍历全部 $M^K$ 种配置，每种配置需执行 $K$ 个模块处理 $N_{\text{val}}$ 条验证样本：

  $$\mathcal{C}_{\text{exhaust}} = N_{\text{val}} \cdot K \cdot M^K$$

- **LLMSELECTOR 坐标上升**：每轮对 $K$ 个模块各仅测试 $M$ 个候选模型在 $N_{\text{val}}$ 条缓存输入切片上的输出，迭代 $T$ 轮：

  $$\mathcal{C}_{\text{LLMSELECTOR}} = T \cdot K \cdot M \cdot N_{\text{val}}$$

- **理论加速 / 压缩倍数**：

  $$\text{Compression}(M, K, T) = \frac{\mathcal{C}_{\text{exhaust}}}{\mathcal{C}_{\text{LLMSELECTOR}}} = \frac{M^{K-1}}{T}$$

| 工作流规模 $(M, K, T)$ | 穷举配置数 $M^K$ | 穷举模块调用（$N_{\text{val}} = 200$） | LLMSELECTOR 调用量 | 复杂度压缩倍数 $M^{K-1}/T$ |
| :--- | :--- | :--- | :--- | :--- |
| $M=4, K=3, T=2$ | $64$ | $38{,}400$ | $4{,}800$ | **$8\times$** |
| $M=4, K=5, T=2$ | $1{,}024$ | $1{,}024{,}000$ | $8{,}000$ | **$128\times$** |
| $M=5, K=8, T=2$ | $390{,}625$ | $625{,}000{,}000$ | $16{,}000$ | **$39{,}062.5\times$** |

</div>

---

### 3.3 核心推导：拉格朗日松弛与 DAG 关键路径 Slack 免费升级定理

在真实线上部署中，必须同时满足总美元预算 $\sum_k c_k(m_k) \le B$ 与端到端关键路径延迟 $\max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k) \le L_{\max}$。通过引入非负对偶乘子 $\lambda \ge 0$（成本影子价格）与 $\mu \ge 0$（延迟影子价格），构造拉格朗日松弛目标：

$$\mathcal{L}(\mathbf{m}; \lambda, \mu) = Q(\mathbf{m}) - \lambda \sum_{k=1}^{K} c_k(m_k) - \mu \cdot L_{\text{crit}}(\mathbf{m})$$

其中 $L_{\text{crit}}(\mathbf{m}) = \max_{P \in \text{Paths}(G)} \sum_{k \in P} \ell_k(m_k)$。在坐标上升更新单个节点 $v_k$（固定其余节点 $\mathbf{m}_{-k}$）时，关键路径延迟并非线性随 $\ell_k(m_k)$ 变化，而是呈现显著的**分段线性相变**（Piecewise-Linear Regime Change）。

<div class="formula-card">

<div class="box-label">公式推导 5 · DAG 节点松弛余量（Slack）与零延迟增量升级边界</div>

给定当前配置 $\mathbf{m}^{\text{cur}}$，对 DAG 执行一次 $O(|V| + |E|)$ 正向与反向拓扑动态规划，计算每个节点 $v_k$ 的四个关键时间量：
- **最早开始时间**（Earliest Start Time）：$\text{EST}(v_k) = \max_{u \in \text{Pred}(v_k)} \text{EFT}(u)$（入口节点为 $0$）；
- **最早完成时间**（Earliest Finish Time）：$\text{EFT}(v_k) = \text{EST}(v_k) + \ell_k(m_k^{\text{cur}})$；全图关键路径时长 $L_{\text{crit}}^{\text{cur}} = \max_{v \in V} \text{EFT}(v)$；
- **最晚完成时间**（Latest Finish Time）：$\text{LFT}(v_k) = \min_{w \in \text{Succ}(v_k)} \text{LST}(w)$（出口节点为 $L_{\text{crit}}^{\text{cur}}$），且 $\text{LST}(v_k) = \text{LFT}(v_k) - \ell_k(m_k^{\text{cur}})$；
- **节点延迟松弛余量（Total Slack）**：

$$\text{Slack}(v_k) = \text{LFT}(v_k) - \text{EFT}(v_k) \ge 0$$

现将节点 $v_k$ 的模型从 $m_k^{\text{cur}}$ 替换为候选模型 $m_k$，记其单节点延迟增量为 $\Delta \ell_k = \ell_k(m_k) - \ell_k(m_k^{\text{cur}})$。整个 DAG 关键路径的边际延迟变化为：

$$\Delta L_{\text{crit}}(k, m_k) = \max\!\Big(0,\; \Delta \ell_k - \text{Slack}(v_k)\Big)$$

代入节点 $v_k$ 的局部拉格朗日最大化目标：

$$m_k^{\text{new}} = \arg\max_{m \in \mathcal{M}} \Big[\hat{q}_k(m \mid \mathbf{m}_{-k}) - \lambda \cdot c_k(m) - \mu \cdot \max\!\big(0,\; \ell_k(m) - \ell_k(m_k^{\text{cur}}) - \text{Slack}(v_k)\big)\Big]$$

由此立即得到两个截然不同的工程区间：
1. **关键路径节点（$\text{Slack}(v_k) = 0$）**：任意正向延迟增量 $\Delta \ell_k > 0$ 都会直接等额推高整条 DAG 的端到端延迟（$\Delta L_{\text{crit}} = \Delta \ell_k$），受 $-\mu \Delta \ell_k$ 强惩罚，优化器偏好高吞吐、低 TTFT 的轻量或中等规格模型。
2. **非关键并行分支节点（$\text{Slack}(v_k) > 0$）**：只要替换后的新模型延迟满足 $\ell_k(m_k) \le \ell_k(m_k^{\text{cur}}) + \text{Slack}(v_k)$，则 $\Delta L_{\text{crit}} = 0$，**延迟惩罚项完全为零**！优化器可以在不增加任何端到端 SLA 延迟的前提下，把更慢但高精度的强推理模型“免费”塞入该分支，最大化全局质量。

在离线搜索阶段，还可先对每个节点的候选模型构造**质量-成本上凸包**（Upper Convex Hull），直接剪除严格被支配的劣质候选，再结合贝叶斯/代理模型（Surrogate Model）调整对偶乘子 $(\lambda, \mu)$，以极低查询预算追踪完整 Pareto 前沿。

</div>

---

### 3.4 实证结论、错误相关性非单调反例与工程边界

在 **Multi-Agent Debate**、**Self-Refine** 等代表性复合 AI 系统上（模型池涵盖 GPT-4o、Claude 3.5 Sonnet、Gemini 1.5 及开源模型），LLMSELECTOR 验证了以下核心结论：

- **大幅超越同构最优单一模型**：相比“所有节点均使用表现最好的单一旗舰 LLM”，LLMSELECTOR 带来 **5% 至 70% 的端到端准确率提升**；在严格美元预算约束下，异构组合以更低成本击败同构旗舰配置。
- **自动发现反直觉的异构专长分工**：节点级诊断器常自动收敛到“廉价快速生成器 + 强逻辑反思/审校器”或“代码专长模型生成 + 强推理模型裁判”的非均匀配置，精准契合子任务瓶颈。

同时，在生产落地时必须清晰识别 LLMSELECTOR 的三大边界条件：

<div class="intuition-box">

<div class="box-label">理论边界 · 并行集成中的非单调性反例（错误相关性证明）与三项工程局限</div>

**1. 非单调性失效（Non-Monotonicity via Correlated Errors）**

假设某并行分支包含两个独立生成器 $v_a, v_b$，随后由一个理想校验器（只要至少一个生成器答对即可选出正确答案）汇聚。设候选模型 $m_1$ 单体错误率 $e_1 = 0.15$（准确率 $85\%$），候选模型 $m_2$ 单体错误率 $e_2 = 0.18$（准确率 $82\%$）。记两个并行节点同时犯错的指示变量为 $I_a, I_b \in \{0, 1\}$，皮尔逊相关系数为 $\rho_{a,b}$。由协方差定义 $\text{Cov}(I_a, I_b) = \mathbb{E}[I_a I_b] - e_a e_b = \rho_{a,b} \sqrt{e_a(1-e_a)e_b(1-e_b)}$，两者**同时犯错**（导致系统失败）的概率为：

$$P_{\text{fail}}(v_a, v_b) = e_a e_b + \rho_{a,b} \sqrt{e_a(1 - e_a)\, e_b(1 - e_b)}$$

- **同质配置 $(m_1, m_1)$**：若两个同源旗舰模型在难题上的错误高度正相关（$\rho = 0.90$），则 $P_{\text{fail}}(m_1, m_1) = 0.15^2 + 0.90 \times 0.15 \times 0.85 = 0.0225 + 0.11475 = \mathbf{13.73\%}$（端到端准确率 $86.27\%$）；
- **异构配置 $(m_1, m_2)$**：若不同家族模型的错误接近正交（$\rho = 0.10$），则 $P_{\text{fail}}(m_1, m_2) = 0.15 \times 0.18 + 0.10 \sqrt{0.1275 \times 0.1476} = 0.0270 + 0.0137 = \mathbf{4.07\%}$（端到端准确率 **$95.93\%$**！）。

此时若执行逐节点贪心坐标上升，节点 $v_b$ 在局部打分下会把 $m_2$（$82\%$）替换为 $m_1$（$85\%$），结果反而令端到端准确率暴跌近 $10$ 个百分点！**工程修复**：在建图阶段将强互补的并行辩论/采样组打包为**耦合超模块**（Super-Module）联合评估，或在诊断器打分中显式加入与对偶分支输出的错误差异度惩罚。

**2. 诊断 LLM 偏差（Judge Bias）**

局部诊断器若存在长度偏爱（Verbosity Bias）、位置偏爱或自亲和偏差（Self-Preference，偏爱与自身同源的模型输出），会系统性扭曲 $\hat{q}_k(m)$ 的排序，破坏坐标上升的序一致性前提。工程上常采用轻量级验证器、单元测试/规则校验或跨家族多裁判集成来抑制偏差。

**3. 离线静态配置 vs. 在线难度自适应**

LLMSELECTOR 离线产出全局静态节点映射 $\mathbf{m}^*$，对简单样本与极端困难样本执行同一套模型组合。将其与在线请求难度感知路由（动态降级/早退）结合，可进一步释放尾部成本空间。

</div>

---

## 四、双层正交协同与向 Lecture 15 的演进边界

将 **LLMSELECTOR** 与 **Preble** 叠放在完整推理控制面栈中，二者构成清晰的**自顶向下正交分工**：

```text
  [应用编排层 · LLMSELECTOR]
  输入复合 DAG ──► 为每个节点 v_k 选择目标模型规格 m_k* ∈ M（满足预算 B 与关键路径 L_max）
                                          │
                                          ▼ (发出针对目标模型 m_k* 的具体推理请求 r)
  [集群控制面 · Preble E2 Router]
  查询模型 m_k* 集群的 Global Radix Index ──► 在 N 个同构副本中选出最优 GPU 副本 g*
                                          │
                                          ▼ (Exploitation 复用 KV / Exploration 按需复制)
  [单机执行层 · MiniEngine / vLLM / SGLang]
  Iteration Scheduler (Continuous Batching + Chunked Prefill) + Local RadixCache + PagedAttention
```

### 为什么还需要 Lecture 15（Agentic Workflows）？

即便同时部署了 LLMSELECTOR 与 Preble，集群控制面仍停留在**单请求粒度**（Request-Level）：每当一个多步 Agent 程序发起一次工具调用（例如代码执行、数据库检索），推理引擎就会认为该请求已经结束；工具返回后发起的下一次 LLM 调用会被视为一条全新孤立请求，重新排在 FCFS 队列末尾。

这导致严重的**程序级队头阻塞**（Program-Level Head-of-Line Blocking）：一个只需 2 步就能结束的短 Agent 程序，在每次工具返回后都要排在长达 12 步的重型 Agent 后面苦等，拉爆全集群的平均程序完成时间（Average Program Completion Time, Avg PCT）。

<div class="interactive-widget" data-widget="cs349d-agent-sched"></div>

<div class="intuition-box">

<div class="box-label">交互实验指导 · 从 L14 请求级路由迈向 L15 程序级调度（Autellix）</div>

点击上方组件顶部的两个切换按钮，对比请求级 FCFS 与程序级调度在混合 Agent 负载下的端到端相变：
1. 在 `传统 FCFS (vLLM)` 模式下，短 Agent（2 步）被长 Agent（12 步）反复穿插阻塞，端到端耗时高达 **`26.0 s`**，几乎与 12 步长 Agent（`28.0 s`）无异，平均完成时间（Avg PCT）劣化至 `27.0 s`。
2. 切至 `Autellix 程序级调度` 后，调度器将整个多步 Agent 提升为一等公民并追踪累计服务时间（类似 OS 的 MLFQ / LAS），短 Agent 耗时骤降至 **`4.2 s`**（加速 $6.2\times$），长 Agent 几乎无损（`28.5 s`），整体 Avg PCT 直降 **`40%`**——这正是 [Lecture 15: Agentic Workflows](../lec15-agentic-workflows/) 中 **Autellix** 与 **Parrot** 的核心出发点。

</div>

---

## 五、实战衔接：基于 CS349D-MiniEngine Milestone 3 构建 Preble 路由器

在 `CS349D-MiniEngine` 源码中（详见 [Milestone 3](../milestone3-chunked-radix/)），单副本引擎已经暴露了向 Preble 分布式路由集群演进所需的全部底层原语与观测指标：

| MiniEngine 真实源码文件与符号 | Milestone 3 单机职责 | 向 Preble 分布式集群扩展的接口映射 |
| :--- | :--- | :--- |
| `miniengine/radix_cache.py`：`RadixCache`、`RadixNode`（`key` / `pages` / `ref_count` / `last_access`）、`MatchResult`、`CacheMetrics`、`match_prefix`、`inc_lock_ref`、`dec_lock_ref`、`insert_and_return`、`evict` | 页对齐基数树查找、保护在途请求的引用计数锁以及 LRU 淘汰 | 作为每台 Worker 副本的本地 KV 缓存后端；若升级为 Preble 价值感知淘汰，只需将 `evict()` 的叶节点排序键从纯 `last_access` 替换为 $V_{\text{density}}(p)$，并在淘汰时推送注销事件 |
| `miniengine/server.py`：`GET /cache_stats`、`POST /v1/chat/completions`（含 `usage.cache_hit_tokens`） | 实时返回 `hit_rate`、`total_lookups`、`total_hit_tokens`、`total_evicted_pages`、`num_cached_pages`、`pool_num_free`、`pool_num_evictable` | 全局路由器通过异步心跳轮询各副本 `/cache_stats`，感知空闲页与可驱逐页水位，并校验预期命中与实测 `cache_hit_tokens` 偏差以检测陈旧视图 |
| `miniengine/scheduler.py`：`Scheduler`（`self.waiting`、`self.running`、`max_running`、`add_request`、`_step_paged`） | 维护等待队列与运行批，执行分页准入与连续批处理 | 扩展只读端点 `GET /queue_stats`，暴露 `waiting_tokens`、在途 `running_count` 与预估队列排队延迟 $W(g)$，供全局 E2 代价函数实时评估 $\Delta Q$ |

下面给出一个直接对接 Milestone 3 接口的 **Preble-Style E2 集群路由器**核心控制流原型。注意代码中引入了**链式页哈希索引**（避免直接用 `tuple(tokens[:end])` 作为字典键引发 $O(L^2)$ 内存爆炸），并同时支持一阶线性与二阶因果注意力 Prefill 代价模型：

```python
from dataclasses import dataclass


@dataclass
class ReplicaTelemetry:
    """聚合自单个 MiniEngine 实例的 /cache_stats 与 /queue_stats"""

    url: str
    waiting_tokens: int        # 来自 scheduler.waiting 尚未 Prefill 的积压 token 数
    running_decode_reqs: int   # 来自 len(scheduler.running)
    pool_num_free: int         # 来自 GET /cache_stats["pool_num_free"]
    pool_num_evictable: int    # 来自 GET /cache_stats["pool_num_evictable"]
    alpha_s_per_tok: float     # 标定的线性 Prefill 耗时系数 α (如 2e-5 s/tok 对应 50K tok/s)
    beta_s_per_tok2: float     # 标定的二次注意力耗时系数 β (如 5.8e-10 s/tok^2)
    decode_step_s: float       # 当前运行批单步 Decode 抢占带来的排队基线 W_base


class PrebleStyleE2Router:
    """位于 N 个 CS349D-MiniEngine 实例前端的状态感知 E2 路由器"""

    def __init__(
        self,
        replicas: list[ReplicaTelemetry],
        page_size: int = 16,
        evict_penalty_s: float = 0.05,
        retraction_penalty_s: float = 10.0,
    ) -> None:
        self.replicas: dict[str, ReplicaTelemetry] = {r.url: r for r in replicas}
        self.page_size = page_size
        self.evict_penalty_s = evict_penalty_s
        self.retraction_penalty_s = retraction_penalty_s
        # 链式块哈希索引: (parent_hash, page_tokens_tuple) -> (block_hash, set[replica_url])
        # 空间复杂度与总页数线性 O(TotalPages)，消除 O(L^2) 前缀拷贝内存开销
        self.global_prefix_index: dict[int, set[str]] = {}

    def _page_hashes(self, tokens: list[int]) -> list[int]:
        """按 MiniEngine radix_cache.py 的 page_size 粒度生成链式前缀块哈希"""
        hashes: list[int] = []
        h = 0
        ps = self.page_size
        aligned_len = (len(tokens) // ps) * ps
        for start in range(0, aligned_len, ps):
            page_chunk = tuple(tokens[start : start + ps])
            h = hash((h, page_chunk))
            hashes.append(h)
        return hashes

    def estimate_queue_wait(self, rep: ReplicaTelemetry) -> float:
        """估计副本当前排队等待时间 W(g)"""
        waiting_prefill = rep.waiting_tokens * rep.alpha_s_per_tok
        return rep.decode_step_s * rep.running_decode_reqs + waiting_prefill

    def estimate_prefill_time(self, rep: ReplicaTelemetry, uncached_u: int, hit_h: int) -> float:
        """精确 Prefill 耗时模型: T_prefill(u, h) = α·u + β·u·(h + u/2)"""
        return rep.alpha_s_per_tok * uncached_u + rep.beta_s_per_tok2 * uncached_u * (
            hit_h + 0.5 * uncached_u
        )

    def match_longest_prefix_tokens(self, page_hashes: list[int], url: str) -> int:
        """在全局前缀索引中执行页对齐最长前缀匹配，返回命中 token 数"""
        matched_pages = 0
        for bh in page_hashes:
            if url in self.global_prefix_index.get(bh, ()):
                matched_pages += 1
            else:
                break
        return matched_pages * self.page_size

    def route_request(self, prompt_tokens: list[int]) -> tuple[str, int]:
        """执行 E2 综合代价最小化: J(r, g) = W(g) + T_prefill(L - h, h) + γ·C_evict(g)"""
        L = len(prompt_tokens)
        page_hashes = self._page_hashes(prompt_tokens)
        best_url: str | None = None
        best_hit = 0
        best_cost = float("inf")

        for url, rep in self.replicas.items():
            hit_h = self.match_longest_prefix_tokens(page_hashes, url)
            uncached_u = L - hit_h

            w_g = self.estimate_queue_wait(rep)
            t_prefill = self.estimate_prefill_time(rep, uncached_u, hit_h)

            # 显存压力与驱逐/重算惩罚项 γ·C_evict
            needed_pages = (uncached_u + self.page_size - 1) // self.page_size
            avail_pages = rep.pool_num_free + rep.pool_num_evictable
            evict_cost = 0.0
            if needed_pages > rep.pool_num_free:
                # 触发本地 LRU 驱逐时的边际压力惩罚
                pressure = (needed_pages - rep.pool_num_free) / max(rep.pool_num_evictable, 1)
                evict_cost += self.evict_penalty_s * min(pressure, 2.0)
            if needed_pages > avail_pages:
                # 严厉规避即将触发 Decode Retraction / OOM 的过载副本
                evict_cost += self.retraction_penalty_s

            total_cost = w_g + t_prefill + evict_cost
            if total_cost < best_cost:
                best_cost = total_cost
                best_url = url
                best_hit = hit_h

        assert best_url is not None
        # 注册选中副本的前缀映射：若 best_hit == 0 则完成一次 Exploration 按需热点复制
        for bh in page_hashes:
            self.global_prefix_index.setdefault(bh, set()).add(best_url)
        # 乐观更新在途积压，防止高并发下连续请求瞬间打爆同一副本
        self.replicas[best_url].waiting_tokens += L - best_hit
        return best_url, best_hit

    def on_eviction_event(self, url: str, evicted_block_hashes: list[int]) -> None:
        """接收副本异步淘汰通知，即时清理全局前缀索引以切断陈旧路由窗口"""
        for bh in evicted_block_hashes:
            holders = self.global_prefix_index.get(bh)
            if holders is not None:
                holders.discard(url)
                if not holders:
                    del self.global_prefix_index[bh]
```

观察代码中的两个关键工程细节：
1. **乐观负载记账（Optimistic In-Flight Accounting）**：路由决策返回前立即执行 `waiting_tokens += L - best_hit`，防止异步遥测周期 $\tau$ 内连续到达的并发请求在心跳更新前全部撞向同一张“看似空闲”的副本（消除群聚效应 / Thundering Herd）。
2. **闭环陈旧校准**：当客户端收到 MiniEngine `/v1/chat/completions` 返回的 `usage.cache_hit_tokens` 远低于路由器预期的 `best_hit` 时，即使尚未收到异步 `on_eviction_event`，路由器也可立即检测到该副本上的前缀已被驱逐并触发局部索引失效。

---

## 六、深度推导与工程自测演练

{% details 演练 1：Cache-Affinity vs. Compute-Queue Skew 临界点、排队深度阈值与热点复制分摊计算 %}

**题目**：某分布式推理集群包含 $2$ 个同构 GPU 副本 $R_1, R_2$，单卡实测线性 Prefill 速率为 $T_{\text{prefill\_rate}} = 50{,}000\text{ tokens/s}$。当前 ToolBench 请求携带长度 $h = 10{,}000\text{ tokens}$ 的共享工具文档前缀与 $u = 1{,}000\text{ tokens}$ 的用户后缀（总长 $L = 11{,}000\text{ tokens}$）。目前该前缀仅缓存在 $R_1$ 上，$R_2$ 完全空闲（$W(R_2) = 0$）。

1. 利用一阶临界不等式 $\Delta Q < \text{HitTokens} / T_{\text{prefill\_rate}}$，计算排队时间差 $\Delta Q = W(R_1) - W(R_2)$ 处于什么区间时应继续走 Exploitation 发往 $R_1$？
2. 若在 $R_1$ 上每个命中同前缀请求需耗费 $0.02\text{ s}$ 后缀 Prefill 加上 $0.10\text{ s}$ 串行等效排队增量（即每积压 $1$ 个同类请求增加 $0.12\text{ s}$ 等待），$R_1$ 积压到几个请求时，单请求贪心决策会切换到 Exploration（发往 $R_2$）？
3. 假设此时出现持续突发流量（接下来将连续到达 $k = 20$ 个共享同一前缀的请求），定量解释为何 E2 算法应在比第 2 问更低的排队深度下提前触发 Exploration 完成双卡热点复制？

**完整解答**：

1. **一阶临界等待差**：
   $$\Delta Q_{\text{thresh}} = \frac{h}{T_{\text{prefill\_rate}}} = \frac{10{,}000}{50{,}000\text{ tokens/s}} = 0.20\text{ s}\; (200\text{ ms})$$
   当 $\Delta Q < 200\text{ ms}$ 时，路由至 $R_1$ 复用 KV Cache 总 TTFT 更低（Exploitation 胜出）；一旦 $\Delta Q \ge 200\text{ ms}$，去 $R_2$ 重算冷前缀反而更快。

2. **单请求贪心排队深度阈值**：
   设 $R_1$ 当前积压 $q$ 个同类请求，$W(R_1) = 0.12\, q\text{ s}$，$W(R_2) = 0$。令 $\Delta Q = 0.12\, q \ge 0.20\text{ s}$：
   $$q \ge \frac{0.20}{0.12} \approx 1.67 \implies q \ge 2\text{ 个请求}$$
   即从单请求贪心视角看，当 $R_1$ 积压至少 $2$ 个同类请求时，新请求发往 $R_2$ 冷启动的 TTFT 更优。

3. **突发流量下的分摊复制效应**：
   单个请求发往 $R_2$ 时，需独自承担全部 $0.20\text{ s}$ 的冷前缀重算成本。但在后续连续到达 $k = 20$ 条共享前缀请求的突发窗口内，第 $1$ 条发往 $R_2$ 的探索请求完成后，该 10K 前缀已常驻 $R_2$ HBM；随后约一半（$10$ 条）请求直接在 $R_2$ 上以 $0.02\text{ s}$ 命中执行，集群针对该前缀的服务吞吐直接翻倍。一次性 $0.20\text{ s}$ 复制成本摊薄至 $R_2$ 承接的 $11$ 条请求上，单条仅分摊：
   $$\frac{0.20\text{ s}}{11} \approx 0.0182\text{ s}\; (18.2\text{ ms})$$
   远低于单条积压在 $R_1$ 上产生的 $120\text{ ms}$ 排队增量。因此只要监测到持续到达率 $\lambda_p$ 逼近单卡上限且 $R_2$ 驱逐惩罚 $\gamma C_{\text{evict}}$ 较低，在 $q = 1$ 时提前触发 Exploration 即可防止队列进入 M/G/1 发散区。

{% enddetails %}

{% details 演练 2：全局前缀树状态陈旧窗口（Staleness）与缓存颠簸（Cache Thrashing）定量分析 %}

**题目**：在 Preble 两级分层调度架构中，全局路由器依赖各 GPU 副本异步上报缓存变更事件（如轮询 `/cache_stats` 或异步消息队列）。设异步状态同步平均延迟为 $\tau = 50\text{ ms}$，集群请求到达率为 $\lambda = 200\text{ req/s}$。

1. 当副本 $R_1$ 因本地 HBM 耗尽突然按朴素 LRU 驱逐了一个 16K Token 的热门前缀 $P$（占总流量比例为 $p_{\text{hot}}$）时，在同步完成前的 $\tau = 50\text{ ms}$ 窗口内，期望有多少个被全局路由器误判为“仍命中 $P$”的请求继续被发往 $R_1$？
2. 从**本地算力雪崩**与**二次驱逐连锁反应**两个维度说明为何此类误判比一次普通冷启动危险得多，并结合价值密度公式 $V_{\text{density}}(p)$ 说明 Preble 的工程缓解路径。

**完整解答**：

1. **陈旧窗口内的误判请求期望**：
   $$N_{\text{stale}} = \lambda \cdot p_{\text{hot}} \cdot \tau = 200 \times p_{\text{hot}} \times 0.05 = 10 \cdot p_{\text{hot}}\text{ 个请求}$$
   若处于全热点突发场景（$p_{\text{hot}} = 1$），全局前缀树刷新前平均会有高达 **$10$ 个连续请求** 撞向已经失去缓存的 $R_1$。

2. **级联颠簸机理与 Preble 缓解方案**：
   - **本地算力队列雪崩**：全局路由器按“命中 16K、仅需算短后缀”的极低耗时给 $R_1$ 分配配额，但 $R_1$ 实际必须为这批请求重算完整 16K 前缀，单请求实际 Prefill 耗时暴涨数倍至十余倍，直接把 $R_1$ 推入排队发散区。
   - **二次驱逐连锁反应**：这批误判请求同时重算 16K 前缀需要紧急申请大量 KV 页，迫使已处高水位的 $R_1$ 进一步驱逐其他活跃前缀，将局部陈旧故障放大为全卡 Cache Thrashing。
   - **缓解路径**：（a）采用价值感知驱逐 $V_{\text{density}}(p) = \frac{f_p}{m_{\text{KV}}}(\alpha + \frac{1}{2}\beta h_p)$，高频且长前缀获得超线性保护权重，禁止被一次性长后缀挤出；（b）对高价值前缀引入**预驱逐通告**（先从全局路由器摘除 $R_1$ 路由权重，待在途请求排空后再释放物理页），从根源上将陈旧误判窗口清零。

{% enddetails %}

{% details 演练 3：LLMSELECTOR 复杂度坍缩、DAG 关键路径 Slack 分配与错误相关性非单调反例 %}

**题目**：某企业级文档分析复合 AI 系统由 $K = 5$ 个节点构成如下 DAG：
- 入口节点 $v_1$（文档切分与意图识别）；
- 并行扇出两条分支：分支 A 为 $v_2$（技术细节抽取）串行连接 $v_3$（代码片段验证）；分支 B 为单节点 $v_4$（合规风险独立审查）；
- 汇聚节点 $v_5$（综合报告生成）等待 $v_3$ 与 $v_4$ 全部完成后触发。

候选模型池有 $M = 4$ 个模型 $\{m_S, m_M, m_L, m_F\}$，验证集规模 $N_{\text{val}} = 200$。

1. 计算穷举搜索与执行 $T = 2$ 轮坐标上升的 LLMSELECTOR 在模块前向调用总量上的压缩倍数；
2. 设当前分支 A 耗时 $\ell(v_2) + \ell(v_3) = 1.2\text{ s} + 0.8\text{ s} = 2.0\text{ s}$，分支 B 耗时 $\ell(v_4) = 0.7\text{ s}$。在严格固定端到端关键路径延迟 $L_{\max}$ 不变且预算充裕的前提下，哪个节点拥有最大延迟松弛余量（Slack）？最大可承受的新模型执行耗时是多少？
3. 若将 $v_2$ 与 $v_4$ 改造为对称双代理互补校验结构，证明为何单节点准确率更高的同质配置可能劣于异构配置，并给出图改造方案。

**完整解答**：

1. **搜索复杂度压缩倍数**：
   - 穷举搜索配置总数为 $M^K = 4^5 = 1{,}024$，总模块前向调用量：
     $$\mathcal{C}_{\text{exhaust}} = 1{,}024 \times 5 \times 200 = 1{,}024{,}000\text{ 次}$$
   - LLMSELECTOR 执行 $T = 2$ 轮坐标更新的总模块调用量：
     $$\mathcal{C}_{\text{LLMSELECTOR}} = T \cdot K \cdot M \cdot N_{\text{val}} = 2 \times 5 \times 4 \times 200 = 8{,}000\text{ 次}$$
   - 压缩倍数：
     $$\frac{1{,}024{,}000}{8{,}000} = \frac{4^{5-1}}{2} = \mathbf{128\times}$$

2. **关键路径与最大 Slack 节点**：
   - 全图有两条端到端路径：$P_A: v_1 \to v_2 \to v_3 \to v_5$ 与 $P_B: v_1 \to v_4 \to v_5$。
   - 剔除共享节点 $v_1, v_5$ 后，分支 A 耗时 $2.0\text{ s}$ 构成当前关键路径（$\text{Slack}(v_2) = \text{Slack}(v_3) = 0$）；分支 B 耗时 $0.7\text{ s}$。
   - 因此非关键路径节点 **$v_4$** 拥有最大松弛余量：
     $$\text{Slack}(v_4) = 2.0\text{ s} - 0.7\text{ s} = \mathbf{1.3\text{ s}}$$
   - 只要将 $v_4$ 升级为单次执行延迟不超过 $0.7 + 1.3 = \mathbf{2.0\text{ s}}$ 的高精度强推理模型，$\Delta L_{\text{crit}} = \max(0, \Delta \ell_4 - 1.3) = 0$，端到端 SLA 延迟零增加却能显著拉高合规审查准确率。

3. **非单调性反例与修复**：
   - 并行互补结构的联合失败率满足 $P_{\text{fail}} = e_a e_b + \rho_{a,b}\sqrt{e_a(1-e_a)e_b(1-e_b)}$。若最强模型 $m_F$ 单体准确率 $85\%$（$e = 0.15$）、次强模型 $m_L$ 为 $82\%$（$e = 0.18$），但双 $m_F$ 同源错误相关系数 $\rho = 0.90$，而 $(m_F, m_L)$ 错误接近正交（$\rho = 0.10$），则 $(m_F, m_F)$ 联合失败率高达 $13.73\%$，反而不如 $(m_F, m_L)$ 的 $4.07\%$。逐节点贪心坐标上升会把 $(m_F, m_L)$ 误替换为 $(m_F, m_F)$ 导致质量倒退。
   - **修复策略**：将强依赖互补多样性的并行子图 $\{v_2, v_4\}$ 折叠为单个**耦合超模块**（Super-Module）联合搜索其模型对，或在诊断打分中纳入跨分支输出分歧覆盖率。

{% enddetails %}

{% details 演练 4：长上下文二次项下的 E2 临界漂移与“冷重算 vs. RDMA 迁移”抉择 %}

**题目**：沿用 8B GQA 模型在 H100（$450\text{ TFLOPS}$ 有效算力）上的物理标定参数：线性系数 $\alpha = 35.56\,\mu\text{s/token}$，二次注意力系数 $\beta = 1.165 \times 10^{-3}\,\mu\text{s/token}^2$（即 $\frac{1}{2}\beta = 5.825 \times 10^{-4}\,\mu\text{s/token}^2$），单 token KV 体积 $m_{\text{KV}} = 128\text{ KiB}$（$131{,}072\text{ B}$）。集群配备 $200\text{ Gb}$ RDMA（有效单向传输带宽 $B_{\text{RDMA}} = 25\text{ GB/s}$）。

1. 分别计算共享前缀长度为 $h_1 = 4{,}096$（$4\text{K}$）与 $h_2 = 65{,}536$（$64\text{K}$）时，Preble 忽略驱逐惩罚的精确排队临界阈值 $\Delta Q_{\text{thresh}}(h) = \alpha h + \frac{1}{2}\beta h^2$；
2. 对比这两个长度下“在闲卡 $R_2$ 从头冷重算”与“通过 RDMA 直接将前缀 KV 从 $R_1$ 迁移至 $R_2$”的时间开销，给出混合集群的工程路由切换准则。

**完整解答**：

1. **精确排队临界阈值 $\Delta Q_{\text{thresh}}(h)$**：
   - 当 $h_1 = 4{,}096$ 时：
     $$\Delta T_{\text{save}}(4\text{K}) = 35.56 \times 10^{-6} \times 4{,}096 + 5.825 \times 10^{-10} \times 4{,}096^2 \approx 0.1457 + 0.0098 = \mathbf{155.5\text{ ms}}$$
     此时线性投影项占 $93.7\%$，一阶近似误差极小。
   - 当 $h_2 = 65{,}536$（$16\times$ 长度）时：
     $$\Delta T_{\text{save}}(64\text{K}) = 35.56 \times 10^{-6} \times 65{,}536 + 5.825 \times 10^{-10} \times 65{,}536^2 \approx 2.330 + 2.502 = \mathbf{4{,}832\text{ ms}\; (4.83\text{ s})}$$
     前缀长度放大 $16\times$，但省算护城河因二次项超越线性项而放大 **$31.1\times$**。

2. **冷重算 vs. RDMA 迁移对比与工程切换准则**：
   - $h_1 = 4\text{K}$ 的 KV 体积为 $4{,}096 \times 128\text{ KiB} = 512\text{ MiB} \approx 0.537\text{ GB}$，RDMA 传输耗时 $\frac{0.537}{25} \approx \mathbf{21.5\text{ ms}}$（比冷重算快 $7.2\times$）。
   - $h_2 = 64\text{K}$ 的 KV 体积为 $8\text{ GiB} \approx 8.59\text{ GB}$，RDMA 传输耗时 $\frac{8.59}{25} \approx \mathbf{343.6\text{ ms}}$（比冷重算快 **$14.1\times$**，直接将跨卡复制开销从 $4.83\text{ s}$ 压回亚秒级）。
   - **工程切换准则**：若部署于无高速 RDMA 的通用以太网环境，仅能执行 Preble 的冷重算 Exploration，需接受长前缀下较宽的 $\Delta Q$ 容忍窗口；若集群具备 200Gb/400Gb IB/RoCE RDMA（如 Mooncake / NVIDIA Dynamo），则将 E2 目标中的探索分支替换为 $\min\big(T_{\text{prefill}}(L_r, 0),\; T_{\text{RDMA}}(h) + T_{\text{prefill}}(u, h)\big)$，当 $\Delta Q$ 仅超过 $T_{\text{RDMA}}(h) \approx 344\text{ ms}$ 时即可零重算完成跨卡热点迁移。

{% enddetails %}

---

<div class="takeaway">

**本讲核心工程法则（Key Takeaways）**

1. **有状态集群的路由第一定律**：当每张 GPU 持有数十 GB 前缀 KV Cache 时，无状态轮询将缓存效率压至 $1/N$，严格粘性哈希将热点队列推入 M/G/1 发散。Preble 通过 $\Delta Q < \alpha h + \frac{1}{2}\beta h^2$ 将缓存亲和与队列倾斜统一到单一时间标尺下，并以多请求分摊驱动弹性热点复制（$r^*(P) = \lceil \lambda_p / (\rho_{\max}\mu_{\text{hit}}) \rceil$）。
2. **保护长共享前缀必须采用价值密度淘汰**：由 $V_{\text{density}}(p) = \frac{f_p}{m_{\text{KV}}}(\alpha + \frac{1}{2}\beta h_p)$ 可知，长且高频的共享前缀在单位 HBM 上的省算价值呈超线性增长；必须用价值感知驱逐与预驱逐异步同步消灭陈旧路由引发的缓存颠簸。
3. **复合 AI 优化的核心杠杆是单调性坍缩与非关键路径 Slack**：LLMSELECTOR 依靠端到端单调性与 LLM 模块诊断器将 $O(M^K)$ 搜索压缩至 $O(T K M N_{\text{val}})$，并利用 DAG 非关键分支的延迟余量 $\text{Slack}(v_k)$ 免费插入高精度慢模型；但遇到依赖错误正交性的并行集成结构时，必须折叠为耦合超模块以防贪心退化。
4. **双层正交控制面闭环**：LLMSELECTOR 负责应用编排层的**模型规格分配**（Which Model），Preble 负责同模型集群控制面的**物理副本路由**（Which Replica），两者共同向下对接单机 `RadixCache` 与连续批处理引擎，并向上自然过渡到 Lecture 15 的程序级 Agent 工作流调度。

</div>
