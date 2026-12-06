在 Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）课程体系中，第 15 讲（Mon May 18：**Agentic Workflows**，位于 Week 8，同期对应 **Milestone 3 提交截止节点**）承接 [Lecture 03：现代推理引擎](../lec03-serving-engines/)、[Lecture 05：连续批处理](../lec05-batching/)、[Lecture 10：高效注意力内核](../lec10-efficient-attention/) 与 [Lecture 14：推理路由与负载均衡](../lec14-routing-balancing/)，将推理基础设施的优化视角从单次文本补全与集群前缀路由，整体上移至**多步代理程序（Agentic Programs）的端到端工作流执行层**。当单卡引擎已通过 PagedAttention、Continuous Batching、Chunked Prefill 与 RadixAttention 逼近底层显存与算力边界后，生产环境中的 SWE-Agent、ReAct、Tree-of-Thoughts 与多角色协同系统暴露出全新的结构性瓶颈：它们以动态有向无环图（DAG）、条件循环、并行扇出（Fan-out）与外部工具停顿（Tool Stalls）的形式编排数十至上百次强关联的 LLM 调用，而传统引擎仍把每一次调用当成彼此孤立、无状态的单次 HTTP 请求处理。

本讲围绕 `schedule.js` 指定的四篇核心文献展开系统精研与工程综合：必读系统论文 **Autellix**（UC Berkeley 等，[`arXiv:2502.13965`](https://arxiv.org/abs/2502.13965)）与 **Parrot**（Microsoft Research / 上海交通大学，USENIX OSDI 2024，[`arXiv:2405.19888`](https://arxiv.org/abs/2405.19888)），以及揭示上游真实工作负载来源的选读编程范式论文 **MetaGPT**（[`arXiv:2308.00352`](https://arxiv.org/abs/2308.00352)）与 **DSPy**（Stanford NLP，[`arXiv:2310.03714`](https://arxiv.org/abs/2310.03714)）；全文贯通排队论重尾 DFR 最优性证明、DAG 关键路径调度、GPU HBM 带宽去重与两阶段共享注意力推导、PCIe 连续缓冲 Swap 硬件建模，并紧密衔接同一节点交付的 `CS349D-MiniEngine` [Milestone 3](../milestone3-chunked-radix/) 真实源码改造与四道定量工程演练，为后续 [Lecture 16：Agent 长期记忆](../lec16-memory/) 与 [Lecture 18：GPU 多租户隔离](../lec18-multitenancy/) 建立系统底座。

---

## 1. 第一性原理：请求级抽象墙与 Agentic 工作流的系统失配

以 OpenAI `/v1/chat/completions` 接口与默认 vLLM / SGLang 调度器为代表的传统服务架构，构建在一条隐含假设之上：**每一次推理请求都是自包含、无前驱后继、以自身完成即宣告任务结束的孤立单元**。当负载从单轮聊天切换为多步 Agentic 程序时，这堵“请求级抽象墙”（Request-Level Abstraction Wall）在时间调度、显存访存与网络通信三个维度上同时引发严重退化。

### 1.1 Agentic 程序的执行拓扑与统计特征

现代 LLM Agent（如代码修复代理 SWE-Agent、检索推理循环 ReAct、树搜索 ToT / MCTS、多智能体软件开发流水线）在系统层呈现出四项与常规聊天截然不同的工作负载特征：

1. **强状态累积与重度前缀共享**：在串行多轮反思或工具调用循环中，第 $t$ 步调用的 Prompt 通常包含第 $1 \dots t-1$ 步的完整历史轨迹与工具返回值；而在并行分支探索（如同时生成 $B$ 个候选补丁或并行评审同一份代码库）中，所有分支共享长达数千至数万 Token 的公共上下文前缀。
2. **交替的 GPU 计算与外部工具停顿**（Interleaved Tool Stalls）：相邻两次 LLM 调用之间往往穿插着数十毫秒至数秒不等的外部环境执行（代码沙箱单元测试、编译器诊断、向量检索或 Web API 调用）。在此期间，该 Agent 暂时没有活跃请求停留在 GPU 批处理队列中，但其历史上下文仍等待下一步继续推进。
3. **动态条件分支与 Fork-Join 同步屏障**：许多 Agent 在运行时根据中间结果动态扇出 $k$ 个并行子调用（Fork），随后在聚合节点（Join / Aggregation Barrier）等待全部或多数分支返回后再执行决策归并。整个程序的端到端**程序完成时间**（Program Completion Time, PCT）并非各调用耗时的平均值，而是由整张 DAG 的**最长关键路径**（Critical Path）决定。
4. **显著的重尾总算力分布**（Heavy-Tailed Service Distribution）：在线集群同时承载大量仅需 1–3 步即可结束的简单工具查询与少数需要数十步深度探索、多轮代码调试的重型 Agent。大量任务极短、少数任务极长的混合流量构成典型的重尾分布（如 Pareto 或形状参数 $k < 1$ 的 Weibull 分布）。

### 1.2 时间维失配：双重队头阻塞与 Join 长尾放大

在请求级先来先服务（FCFS）调度器下，上述工作负载特征直接触发**双重队头阻塞**（Dual Head-of-Line Blocking）与并行长尾放大：

1. **调用级队头阻塞**（Call-Level HoL Blocking）：单次短生成请求（例如仅输出 20 个 Token 的工具参数抽取调用）在等待队列中被前方超长上下文 Prefill 或超长思维链生成（数千输出 Token）的单个调用阻塞。
2. **程序级队头阻塞**（Program-Level HoL Blocking）：设有一个仅需 2 步 LLM 调用即可完工的短 Agent 程序 $P_S$，与 $M$ 个各需 12 步的重型长 Agent 程序 $P_{L,1 \dots M}$ 并发竞争同一推理引擎。当 $P_S$ 完成第 1 步并花费 $150\text{ ms}$ 执行本地工具后提交第 2 步请求时，请求级调度器对 $P_S$ 的历史一无所知，将其第 2 步视为一个全新请求冷酷地排至队列最尾部——排在全部 $M$ 个长程序当前轮次的请求之后。短程序在每一步工具间隙返回后都被反复打回队尾，导致其平均与 P99 端到端 PCT 随 $M$ 呈线性恶化。
3. **并行扇出 DAG 的 Join 同步放大**（Straggler Amplification）：假设某 Agent 在规划节点后并行扇出 $k$ 个兄弟子调用 $b_1, b_2, \dots, b_k$，下游汇总节点 `merge` 必须等待全部 $k$ 个分支返回后才能启动：

$$T_{\text{join}} = \max_{j \in \{1, \dots, k\}} T(b_j)$$

设单个独立分支在拥塞引擎中的排队加执行时间服从累积分布函数 $F_T(t)$，则在相互独立近似下，$k$ 路并发分支的汇总完成时间不超过 $t$ 的概率急剧衰减为 $F_{T_{\text{join}}}(t) = \big[F_T(t)\big]^k$。哪怕单次调用的 P90 延迟看似可控（$F_T(t_{90}) = 0.90$），当并行度 $k = 8$ 时，全部 8 条分支都能在 $t_{90}$ 内完工的概率仅剩 $0.90^8 \approx \mathbf{43.0\%}$——只要其中**任意 1 条分支**在请求级队列中被长任务阻塞，其余 $k - 1$ 条已算完的分支只能整段空等，将局部尾延迟 100% 放大为全局关键路径延迟。

### 1.3 空间与通信维失配：带宽冗余、RTT 气泡与 SLO 失明

窄小的纯文本请求级接口同时遮蔽了应用端原本确切掌握的数据流语义，造成三类底层硬件浪费：

1. **显存容量去重 $\neq$ HBM 带宽去重**：以 [Lecture 03](../lec03-serving-engines/) 中的 PagedAttention 与 RadixAttention 为代表的前缀缓存虽然通过物理页共享消除了重复显存**容量**占用，但在自回归 Decode 阶段，常规注意力内核依然按每个请求独立扫描其完整 KV 页表。当 $B$ 个并行分支共享长达 $L_p$ 的公共上下文时，GPU 每生成一个 Token 都要把同一份共享 KV 从 HBM 重复读取 $B$ 遍，浪费超过 $90\%$ 的显存带宽。
2. **客户端同步往返引发的 RTT 与重填气泡**：在串行链式工作流（节点 $A \to$ 节点 $B$）中，由于服务端不知晓 $A$ 的输出正是 $B$ 的输入片段，客户端必须阻塞等待 $A$ 全部解码完毕、经由网络传回客户端拼接好新 Prompt 字符串，再通过 HTTP 发回服务端重新分词并执行 Prefill，白白引入跨网络往返时延（RTT）与中间状态断层。
3. **应用级 SLO 目标彻底失明**：同一 GPU 集群往往混跑着交互式 Copilot（延迟敏感，要求极低端到端 PCT）与后台批量文档摘要（吞吐优先，可容忍高单步延迟以换取大 Batch）。请求级接口剥离了任务归属与应用级性能契约，使调度器无法差异化编排批大小与副本放置。

### 1.4 两大破壁范式全景对照

针对请求级抽象墙引发的时间与空间失配，Lecture 15 的两篇必读系统论文 **Autellix** 与 **Parrot** 分别从**操作系统进程调度**与**编译器数据流分析**两条正交路径重构了推理服务架构：

| 对比维度 | 传统单请求引擎（默认 vLLM / SGLang） | Autellix（OS 进程调度视角） | Parrot（编译器数据流视角） |
| :--- | :--- | :--- | :--- |
| **一等调度与优化单元** | 孤立的单次 HTTP 请求 | 整个 **Agent Program**（有状态会话进程） | 应用级 **Semantic Variable DAG** |
| **工作流图可见性** | 无（完全黑盒） | **非先知**（Non-Clairvoyant），通过全局进程表 `pt` 运行时动态观测 | **显式暴露**输入/输出变量依赖与性能契约 |
| **应用代码改造成本** | 无需改造，标准 Chat API | 极轻会话拦截（透传 `program_id` / `parent_call_id`），兼容任意动态 Python 控制流 | 在 Prompt 模板中声明 `Semantic Variable` 与 `Semantic Function` |
| **核心调度与优化原语** | 请求级 FCFS + 单请求 PagedAttention | PLAS / ATLAS 累计服务调度、有状态局部性路由、连续缓冲批量 Swap、多步调度 | Semantic Fork、两阶段共享注意力、DAG 融合与跨调用流水线、目标反向推导调度 |
| **最擅长的工作负载** | 独立单轮对话与固定模板问答 | 高度动态、含外部非确定性工具与循环的黑盒通用 Agent（SWE-Agent / ReAct / MCTS） | 显式流水线、重度并行扇出共享前缀与多租户混合 SLO 应用（Map-Reduce / Copilot / MetaGPT / DSPy） |

---

## 2. 必读论文一：Autellix —— 将通用 Agent 程序提升为一等调度公民（`arXiv:2502.13965`）

**必读文献**：Michael Luo、Xiaoxiang Shi、Colin Cai、Tianjun Zhang、Justin Wong、Yichuan Wang、Chi Wang、Yanping Huang、Zhifeng Chen、Joseph E. Gonzalez、Ion Stoica（UC Berkeley / Google DeepMind / 上海交通大学），*Autellix: An Efficient Serving Engine for LLM Agents as General Programs*，2025 年 2 月，[`arXiv:2502.13965`](https://arxiv.org/abs/2502.13965)。

### 2.1 设计哲学：面向“通用程序”的非先知拦截

尽管基于静态计算图或领域特定语言（DSL）的框架能提前暴露调用拓扑，但生产中绝大多数 Agent（如基于任意 Python 异步协程编写的软件修复代理、动态深度树搜索与复杂递归工具调用系统）本质上是**图灵完备的通用程序**（General Programs）：下一次是否继续循环、调用哪一个外部工具、并行展开多少候选分支，完全取决于 LLM 的随机输出与外部环境（编译器、单元测试、搜索引擎）的运行时反馈。

Autellix 的核心洞察在于：与其强迫所有应用开发者重写控制流去迁就静态图引擎，不如借鉴**操作系统内核管理通用进程**的经典抽象——在不假设程序未来行为（Non-Clairvoyant）的前提下，把整个 **Agent Program** 提升为推理服务系统的一等公民。

### 2.2 系统架构：轻量级有状态拦截与全局进程表（`pt`）

Autellix 在应用层与底层推理执行器（Engine Replicas，如基于 vLLM 改造的后端工作节点）之间引入了极薄的有状态会话控制面：

```text
  [Agent Program A (单线程 ReAct)]         [Agent Program B (多线程 DAG)]
   │  program_id=A, parent=call_1           │  program_id=B, parent=plan_0 (3 并行分支)
   ▼                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                 Autellix Stateful Interception & Control Plane               │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │ Global Process Table (pt) — 类操作系统内核 PCB 表                        │  │
│  │  • program_id -> attained_service (a_i)          [PLAS 单线程累计服务]   │  │
│  │  • call_id    -> (parent_ids, A_crit(v))         [ATLAS DAG 关键路径]    │  │
│  │  • waiting_time (w_i) & starvation_ratio         [反饥饿老化提升]        │  │
│  │  • kv_replica_affinity (replica_id, prefix_len)  [有状态局部性路由]       │  │
│  └──────────────────────────┬─────────────────────────────┬───────────────┘  │
│                             ▼                             ▼                  │
│          [Data-Locality-Aware Load Balancer]     [PLAS / ATLAS Scheduler]    │
│          • 长前缀有状态调用 → Pin 原 KV 副本       • MLFQ 按最小服务优先出队    │
│          • 短前缀/新入口   → 负载均衡至空闲副本    • 多步调度 (每 N 步重排)     │
└─────────────────────────────┬─────────────────────────────┬──────────────────┘
                              ▼                             ▼
             ┌──────────────────────────────┐  ┌──────────────────────────────┐
             │ Engine Replica 0 (GPU HBM)   │  │ Engine Replica 1 (GPU HBM)   │
             │ • Paged KV + Contiguous Swap │  │ • Paged KV + Contiguous Swap │
             │   (GPU Gather → Bulk PCIe)   │  │   (GPU Gather → Bulk PCIe)   │
             └──────────────────────────────┘  └──────────────────────────────┘
```

各核心组件的职责如下：

- **有状态会话拦截层**（Stateful Interception）：Agent 程序继续沿用标准异步 OpenAI / Python 接口编写循环与并发，只需在会话创建时分配唯一 `program_id`，并在发起子调用时自动附带因果前驱标识 `parent_call_id`（单线程下隐式串联上一步，多线程下由线程上下文自动继承父调用 ID）。拦截层透明捕获每次 LLM 调用的提交、开始执行与完成事件。
- **全局进程表**（Global Process Table, `pt`）：类比操作系统内核的进程控制块（Process Control Block, PCB）表，`pt` 在控制面为每个活跃程序实时维护四项关键状态：
  1. **累计已获服务时间**（Attained Service）：该程序历史所有已完成与正在执行的 LLM 调用在 GPU 执行器上消耗的累计计算时间；
  2. **调用因果依赖拓扑与关键路径进度**：并行线程之间的父子边与各节点已观测到的关键路径累计时间；
  3. **累计排队等待时间**（Waiting Time）：用于计算饥饿指标并触发反饥饿优先级晋升；
  4. **KV 状态亲和记录**（Replica Affinity）：记录该程序最近执行的引擎副本 ID 与上下文长度，驱动数据局部性路由。

### 2.3 数学推导：为什么非先知 PLAS（LAS）在重尾负载下逼近最优 SRPT？

在经典排队论中，对于单服务器系统，如果调度器提前知晓每个程序的精确总服务时间 $S_i$（先知调度，Clairvoyant），那么最小化**平均程序完成时间**（Average Program Completion Time, $\text{Avg PCT}$）的理论最优策略是 **SRPT**（Shortest Remaining Processing Time，最短剩余处理时间优先）。但 Agent 程序的未来步数与生成长度由外部工具反馈决定，调度器必然是**非先知**（Non-Clairvoyant）的——在任意时刻，系统唯一确知的是程序 $i$ 截至目前已消耗的累计 GPU 服务时间 $a_i$。

针对顺序执行的单线程 Agent，Autellix 设计了 **PLAS**（Program-Level Attained Service）：在全局进程表中累加程序 $i$ 历史上每一次 LLM 调用消耗的 GPU 服务时间 $a_i$，并据此将程序的新到达调用映射至**多级反馈队列**（Multi-Level Feedback Queue, MLFQ）——累计服务时间 $a_i$ 越小的程序处于越高的优先级队列。新程序初始 $a_i = 0$，享有最高优先级；即使它在第 1 步与第 2 步之间暂停去执行本地工具，返回时其 $a_i$ 依然远小于已运行多步的长程序，从而直接插队至长程序之前迅速完工。

PLAS 能够在不知晓未来长度的情况下大幅逼近 SRPT，背后有严格的排队论定理支撑。考虑 M/G/1 排队模型，设 Agent 程序的总 GPU 服务时间 $S$ 为非负连续随机变量，累积分布函数为 $F(x) = \mathbb{P}(S \le x)$，生存函数为 $\bar{F}(x) = 1 - F(x)$，概率密度函数为 $f(x) = F'(x)$。定义程序在累计服务达到 $x$ 时的**失效率**（Hazard Rate / Completion Rate）为：

$$h(x) = \frac{f(x)}{1 - F(x)} = -\frac{d}{dx}\ln \bar{F}(x)$$

物理上，$h(x)\,dx$ 表示“一个已经消耗了 $x$ 单位服务时间但尚未结束的程序，在紧接着的无穷小区间 $[x, x + dx]$ 内完工的条件概率”。对 $\bar{F}(x)$ 积分可得生存函数的失效率表示：

$$\bar{F}(x) = \exp\!\left(-\int_{0}^{x} h(u)\,du\right)$$

进而，给定程序已消耗累计服务时间 $a$ 且尚未结束（$S > a$），其**条件期望剩余服务时间**（Mean Residual Life）为：

$$\mathbb{E}[S - a \mid S > a] = \int_{0}^{\infty} \mathbb{P}(S - a > t \mid S > a)\,dt = \int_{0}^{\infty} \frac{\bar{F}(a + t)}{\bar{F}(a)}\,dt = \int_{0}^{\infty} \exp\!\left(-\int_{a}^{a+t} h(u)\,du\right) dt$$

Autellix 对真实 Agent 工作负载的统计剖析表明，Agent 程序的总计算时间呈现显著的**重尾分布**（如 Pareto 分布 $f(x) = \alpha x_m^\alpha / x^{\alpha+1}$，其失效率 $h(x) = \alpha / x$ 严格递减；或形状参数 $k < 1$ 的 Weibull 分布，或混合多模态超指数分布）。这类分布共同满足**递减失效率**（Decreasing Failure Rate, **DFR**）性质：即 $h(u)$ 随 $u$ 单调递减——程序已经运行得越久，下一刻立刻结束的条件概率反而越低。

当 $h(u)$ 单调递减时，对任意两个累计已获服务时间 $a_1 < a_2$ 与任意增量 $t > 0$，区间 $[a_1, a_1 + t]$ 上的积分严格大于向右平移后的区间 $[a_2, a_2 + t]$：

$$\int_{a_1}^{a_1 + t} h(u)\,du > \int_{a_2}^{a_2 + t} h(u)\,du \implies \exp\!\left(-\int_{a_1}^{a_1+t} h(u)\,du\right) < \exp\!\left(-\int_{a_2}^{a_2+t} h(u)\,du\right)$$

对 $t \in (0, \infty)$ 逐点积分即证得核心单调性定理：

$$a_1 < a_2 \implies \mathbb{E}[S - a_1 \mid S > a_1] < \mathbb{E}[S - a_2 \mid S > a_2]$$

> **定理（DFR 重尾负载下 LAS / PLAS 的统计最优性）**：在服从递减失效率（DFR）分布的工作负载上，累计已获服务时间 $a$ 越小的程序，其条件期望剩余服务时间严格越短。因此，非先知策略**最少已获服务优先**（Least Attained Service, LAS，即 Autellix 在程序级实现的 PLAS）在期望意义上严格等价于先知最优策略 SRPT，能够在所有非先知调度策略中最小化平均程序完成时间（$\text{Avg PCT}$）。

**反饥饿保护与理论边界**：
1. **反饥饿老化提升**（Anti-Starvation Aging）：在持续高到达率的短程序洪峰下，纯 LAS 会使已消耗较大服务时间的长程序长期滞留于低优先级队列而饿死。为此，`pt` 为每个程序实时累计排队等待时间 $w_i$；一旦某程序的饥饿比（例如等待时间相对已获服务时间之比 $w_i / \max(a_i, \epsilon)$ 或绝对等待时长）超过预设阈值，调度器自动将其提升至高优先级队列，确保超长 Agent 在有界延迟内持续推进。
2. **分布失效边界**（IFR 退化）：若集群运行的是步数与长度高度均一的离线批处理作业（服从**递增失效率** Increasing Failure Rate, IFR，如正态分布或确定性固定步长分布），则已运行越久的作业剩余时间反而越短，此时 LAS 不仅不再等价于 SRPT，还会退化为近似处理器共享（Processor Sharing），平均完成时间反而不如先到先服务（FCFS）。

### 2.4 多线程与分布式 DAG 调度：ATLAS 关键路径算法

当 Agent 程序从单线程 ReAct 演进为具备并发扇出的多线程或分布式 DAG（如 Tree-of-Thoughts 树搜索、并行多补丁代码采样、MetaGPT 并行编码阶段）时，直接沿用 PLAS 的“全程序总服务求和”会立即遭遇严重失真：

- **失真一（过度惩罚合法并行度）**：假设程序 $P_{\text{wide}}$ 在根节点后并行扇出 8 个极短分支，每条分支仅耗时 $1\text{ s}$，其真实端到端关键路径长度只有 $2\text{ s}$。若按全程序累计总 GPU 耗时计费，其服务值会瞬间暴涨至 $8\text{ s}$ 以上，在 MLFQ 中被错误打入低优先级队列，反而不如一个串行 5 步、关键路径更长的单线程程序。
- **失真二（独立计费引发的 Join 长尾空等）**：反之，如果放任每个并行线程各自从 $a = 0$ 独立计费，不仅会令大量低价值的并行探索枝叶挤垮系统中的短单线程程序，更会破坏同一 DAG 内部各分支的进度协同——部分短枝叶抢跑完成，而位于关键路径上的慢分支却被降级滞留在队列后端，拖垮整个 Join 汇总屏障。

为此，Autellix 提出 **ATLAS**（Adaptive Thread-Level Attained Service）。利用拦截层捕获的父子调用因果边，控制面为每个多线程程序的执行 DAG $G = (V, E)$ 动态维护各调用节点 $v \in V$ 的**关键路径累计服务时间**（Critical-Path Attained Service）：

$$A_{\text{crit}}(v) = s(v) + \max_{u \in \text{pred}(v)} A_{\text{crit}}(u)$$

其中 $s(v)$ 为节点 $v$ 实际消耗的 GPU 服务时间，$\text{pred}(v)$ 为其直接前置依赖调用集合（入口根节点满足 $\max_{u \in \emptyset} A_{\text{crit}}(u) = 0$）。当某个节点 $v$ 就绪入队时，ATLAS 以其前驱最大关键路径值（并与程序内当前活跃分支的最大关键路径进度及系统负载自适应对齐）作为优先级排序键：

- **并行展开不加罚**：从同一父节点 $p$ 同时扇出的 $k$ 个兄弟分支均继承相同的基准 $A_{\text{crit}}(p)$，合法并行度不再互相累加惩罚；
- **关键链条协同推进**：在同一程序的并行分支与后续聚合链中，ATLAS 以程序级关键路径进度同步调度优先级，防止关键分支落后于非关键枝叶，将全局算力精准聚焦于缩短 DAG 的最长瓶颈链；
- **向单线程自然退化**：当程序为单线程顺序链时，每个节点仅有唯一前驱，递归式精确退化为 $A_{\text{crit}}(v) = \sum_{u \preceq v} s(u) = a_i$，即 ATLAS 严格包含了 PLAS 作为特例。

下面给出 **Autellix 全局进程表、PLAS/ATLAS 关键路径优先级计算与反饥饿 MLFQ 调度器**的完整可运行 Python 参考实现：

```python
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field


@dataclass
class AgentCall:
    """被 Autellix 拦截层捕获的单次 LLM 调用节点。"""

    call_id: str
    program_id: str
    parent_call_ids: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    arrival_time: float = field(default_factory=time.monotonic)
    service_time_sec: float = 0.0
    # 调度器动态写入的优先级指标
    priority_service_key: float = 0.0
    mlfq_level: int = 0


@dataclass
class ProgramState:
    """全局进程表 (pt) 中的单程序控制块（PCB 语义）。"""

    program_id: str
    is_multithreaded: bool = False
    # PLAS: 单线程累计服务时间
    attained_service_sec: float = 0.0
    # ATLAS: 每个已完成/运行中节点 v 的关键路径服务 A_crit(v)
    node_crit_service: dict[str, float] = field(default_factory=dict)
    # 当前程序观测到的最大关键路径深度（用于多分支对齐）
    max_crit_service_sec: float = 0.0
    # 反饥饿统计
    cumulative_wait_sec: float = 0.0
    # 局部性路由记录：最近驻留 KV 的副本 ID 与前缀长度
    last_replica_id: int | None = None
    last_context_len: int = 0


class AutellixProcessTableScheduler:
    """
    Autellix 核心控制面参考实现：
      - 全局进程表 (pt) 维护每个 Agent Program 的运行时状态；
      - 单线程程序采用 PLAS（累计服务时间 a_i）；
      - 多线程 DAG 程序采用 ATLAS（关键路径累计服务时间 A_crit）；
      - 基于多级反馈队列 (MLFQ) 分桶并带反饥饿老化晋升。
    """

    def __init__(
        self,
        mlfq_quantums: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0),
        starvation_ratio_threshold: float = 4.0,
        max_wait_sec_before_boost: float = 15.0,
        locality_prefix_threshold: int = 512,
    ) -> None:
        self.mlfq_quantums = mlfq_quantums
        self.starvation_ratio_threshold = starvation_ratio_threshold
        self.max_wait_sec_before_boost = max_wait_sec_before_boost
        self.locality_prefix_threshold = locality_prefix_threshold

        # Global Process Table (pt)
        self.pt: dict[str, ProgramState] = {}
        # MLFQ 最小堆：按 (effective_level, priority_service_key, arrival_time, seq, call) 排序
        self._ready_heap: list[tuple[int, float, float, int, AgentCall]] = []
        self._seq: int = 0

    def _service_to_level(self, svc_sec: float) -> int:
        """将累计服务时间映射为 MLFQ 优先级层级（0 最高）。"""
        for lvl, q in enumerate(self.mlfq_quantums):
            if svc_sec < q:
                return lvl
        return len(self.mlfq_quantums)

    def submit_call(self, call: AgentCall, is_multithreaded: bool = False) -> None:
        """拦截器收到新调用时，更新全局进程表并计算 PLAS / ATLAS 初始优先级。"""
        prog = self.pt.get(call.program_id)
        if prog is None:
            prog = ProgramState(
                program_id=call.program_id,
                is_multithreaded=is_multithreaded or len(call.parent_call_ids) > 1,
            )
            self.pt[call.program_id] = prog
        elif is_multithreaded or len(call.parent_call_ids) > 1:
            prog.is_multithreaded = True

        if not prog.is_multithreaded:
            # PLAS: 使用整个程序的累计已获 GPU 服务时间 a_i
            key = prog.attained_service_sec
        else:
            # ATLAS: 使用前驱最大关键路径服务时间 max_{u in pred(v)} A_crit(u)
            pred_crit = max(
                (prog.node_crit_service.get(pid, 0.0) for pid in call.parent_call_ids),
                default=0.0,
            )
            key = pred_crit

        call.priority_service_key = key
        call.mlfq_level = self._service_to_level(key)
        self._seq += 1
        heapq.heappush(
            self._ready_heap,
            (call.mlfq_level, call.priority_service_key, call.arrival_time, self._seq, call),
        )

    def refresh_anti_starvation(self, now: float | None = None) -> None:
        """扫描等待队列，对超过饥饿阈值或最大等待上限的调用执行老化晋升。"""
        now = time.monotonic() if now is None else now
        rebuilt: list[tuple[int, float, float, int, AgentCall]] = []
        for lvl, key, arr, seq, call in self._ready_heap:
            wait = max(0.0, now - arr)
            prog = self.pt[call.program_id]
            denom = max(prog.attained_service_sec, 0.1)
            if (
                wait / denom >= self.starvation_ratio_threshold
                or wait >= self.max_wait_sec_before_boost
            ):
                # 触发反饥饿提升至最高优先队列 Q0
                new_lvl = 0
                new_key = min(key, 0.0)
            else:
                new_lvl, new_key = lvl, key
            rebuilt.append((new_lvl, new_key, arr, seq, call))
        heapq.heapify(rebuilt)
        self._ready_heap = rebuilt

    def pop_next_call(self, now: float | None = None) -> AgentCall | None:
        """弹出当前优先级最高的就绪调用（先刷新反饥饿状态）。"""
        if not self._ready_heap:
            return None
        self.refresh_anti_starvation(now)
        _, _, _, _, call = heapq.heappop(self._ready_heap)
        now_t = time.monotonic() if now is None else now
        self.pt[call.program_id].cumulative_wait_sec += max(0.0, now_t - call.arrival_time)
        return call

    def record_execution_step(
        self,
        call: AgentCall,
        step_gpu_time_sec: float,
        replica_id: int,
        is_call_finished: bool = False,
    ) -> None:
        """在执行一步（或多步调度周期）后回写 GPU 服务时间与 DAG 关键路径进度。"""
        call.service_time_sec += step_gpu_time_sec
        prog = self.pt[call.program_id]
        prog.attained_service_sec += step_gpu_time_sec
        prog.last_replica_id = replica_id
        prog.last_context_len = max(prog.last_context_len, call.prompt_tokens)

        # 更新 ATLAS 递归公式：A_crit(v) = s(v) + max_{u in pred(v)} A_crit(u)
        pred_crit = max(
            (prog.node_crit_service.get(pid, 0.0) for pid in call.parent_call_ids),
            default=0.0,
        )
        crit_v = pred_crit + call.service_time_sec
        prog.node_crit_service[call.call_id] = crit_v
        if crit_v > prog.max_crit_service_sec:
            prog.max_crit_service_sec = crit_v

        # 若未结束且发生时间片抢占，重新按更新后的服务键值入队
        if not is_call_finished:
            call.priority_service_key = (
                crit_v if prog.is_multithreaded else prog.attained_service_sec
            )
            call.mlfq_level = self._service_to_level(call.priority_service_key)

    def select_replica(
        self,
        call: AgentCall,
        replica_loads: dict[int, float],
        overload_ratio: float = 1.5,
    ) -> int:
        """
        数据局部性感知路由（Stateful Pinning vs. Stateless Load Balancing）：
        - 长上下文后续调用优先 Pin 回持有历史 KV 的原副本（除非该副本显著过载）；
        - 短前缀或新入口调用直接发往最空闲副本。
        """
        least_loaded = min(replica_loads, key=lambda r: replica_loads[r])
        prog = self.pt.get(call.program_id)
        if (
            prog is not None
            and prog.last_replica_id is not None
            and prog.last_replica_id in replica_loads
            and call.prompt_tokens >= self.locality_prefix_threshold
        ):
            pinned = prog.last_replica_id
            min_load = max(replica_loads[least_loaded], 1e-6)
            if replica_loads[pinned] <= overload_ratio * min_load:
                return pinned
        return least_loaded
```

### 2.5 硬件级系统优化：有状态路由、连续 KV 交换内核与多步调度

如果仅在控制面引入程序级优先队列而不改造底层路由与显存管理，频繁抢占和高并发多轮会话会瞬间引爆两大硬件瓶颈：**跨副本缓存失效重算**与 **PCIe 离散块换页风暴**。Autellix 为此配套了三项协同机制：

1. **数据局部性感知的负载均衡**（Data-Locality-Aware Load Balancing）：
   多轮 Agent 对话往往在步骤间复用数千至数万 Token 的历史前缀。无状态轮询路由会把相邻两步打散至不同 GPU 副本，导致昂贵的 KV Cache 全量重算。Autellix 路由器查询 `pt` 的亲和记录，将请求分为两类区别路由：
   - **有状态长前缀调用**（Stateful Calls）：当该程序存在历史驻留副本且上下文超过局部性阈值时，优先固定路由（Pin）至原副本复用历史 KV；仅当原副本队列负载相对最空闲副本超过过载阈值时，才溢出至空闲节点重算以防止单机热点拥塞；
   - **无状态或短前缀新调用**（Stateless Calls）：直接均衡分发至当前负载最低的副本。
   与 [Lecture 14](../lec14-routing-balancing/) 中的 **Preble**（通过全局基数树感知跨用户公共系统提示词的 E2 路由）相比，Autellix 路由器更侧重**程序会话级状态亲和**与**程序优先级感知**，二者在多租户生产集群中天然互补。

2. **连续缓冲批量 KV 交换内核**（Contiguous Batch-Gathered Swap Kernel）：
   当高优先级短程序抢占低优先级长程序的 GPU 显存时，推理引擎面临两种选择：直接丢弃 KV 并在恢复时全量重算 Prefill（Recomputation / Retraction），或将其异步换出（Swap Out）至主机 CPU DRAM 并在恢复时换入（Swap In）。

   在标准 vLLM 等基于 PagedAttention 的引擎中，单个请求的 KV Cache 分散在数十至上千个非连续物理块（Block，典型每块 16 个 Token，约数百 KB 至 2 MB）中。传统实现逐块调用 `cudaMemcpyAsync`，产生严重的双倍硬件损耗：
   - **主机端驱动发射税**（Launch Overhead）：$N_{\text{blk}}$ 个块对应 $N_{\text{blk}}$ 次异步 DMA 描述符提交与流同步；
   - **PCIe TLP 传输碎片化**：小粒度非连续传输难以填满 PCIe Gen4/Gen5 的有效载荷流水线，实测有效带宽常跌至物理峰值的 $20\% \sim 40\%$。

   Autellix 的 Swap 引擎利用“GPU HBM 带宽（$3.35\text{ TB/s}$）远高于 PCIe 单向带宽（$32 \sim 64\text{ GB/s}$）近两个数量级”的物理不对称性，将一次换出重构为两步硬件流水线：
   - **Step 1（GPU 片内高并发 Gather）**：启动单一定制 CUDA 内核，在 GPU 内部以接近 HBM 峰值的带宽把待换出程序的全部离散物理块并行聚拢（Gather）至一块预分配的**连续 GPU 暂存缓冲区**（Contiguous Staging Buffer）；
   - **Step 2（单次大粒度 Bulk DMA）**：发起**仅 1 次**大块连续 `cudaMemcpyAsync`，打满 PCIe 总线有效带宽直达 CPU Pinned Memory（换入时逆向执行 1 次 Bulk H2D DMA + 1 次 GPU 侧并行 Scatter 写回物理页池）。

   记单程序待换出总字节量为 $V_{\text{kv}} = N_{\text{blk}} \cdot B_{\text{blk}}$，逐块发射固定延迟为 $t_{\text{launch}}$，小块碎片带宽为 $\text{BW}_{\text{frag}}$，大块连续 PCIe 带宽为 $\text{BW}_{\text{bulk}}$，GPU HBM 带宽为 $\text{BW}_{\text{HBM}}$，则两种策略的端到端 Swap 延迟模型分别为：

$$T_{\text{swap}}^{\text{naive}} = N_{\text{blk}} \cdot t_{\text{launch}} + \frac{V_{\text{kv}}}{\text{BW}_{\text{frag}}}$$

$$T_{\text{swap}}^{\text{contiguous}} = \underbrace{\frac{2 V_{\text{kv}}}{\text{BW}_{\text{HBM}}} + t_{\text{kernel}}}_{\text{GPU 侧 Gather (1 读 + 1 写)}} + \underbrace{t_{\text{launch}} + \frac{V_{\text{kv}}}{\text{BW}_{\text{bulk}}}}_{\text{单次大块连续 DMA}}$$

   由于 $\text{BW}_{\text{HBM}} \approx 60\times \text{BW}_{\text{bulk}}$，片内 Gather 仅增加约 $1\text{ ms}$ 级微弱开销，却彻底消除了 $N_{\text{blk}} \cdot t_{\text{launch}}$ 的发射税与 PCIe 碎片惩罚，实测将 GPU-CPU 交换延迟降低了 **$3\times \sim 7\times$**。

3. **多步调度与显存适度超配**（Multi-Step Scheduling & Overprovisioning）：
   传统引擎在每一个 Decode 步（每生成一个 Token）都执行一次完整调度循环，不仅产生可观的 CPU 调度税，而且在允许抢占的优先级调度器下，微小的到达波动极易触发高频的“换出后立刻又换入”乒乓抖动（Swap Thrashing）。Autellix 采用**多步调度**（每 $N$ 个解码步运行一次全局调度决策），并在单副本活跃批中保持适度的显存安全冗余与排布超配，既摊薄了调度控制面开销，又平滑吸收了短时请求起落，显著压低了抢占 Swap 频率。

### 2.6 实证表现、工程局限与安全边界

- **端到端实验收益**：在 Llama-3 系列（如 Llama-3-8B / 70B）及涵盖单线程 ReAct（HotpotQA）、多步规划、代码修复与并行 Map-Reduce / 树搜索的多样化 Agentic 基准上，Autellix 在维持相同端到端程序延迟 SLO 的前提下，相比 vLLM 等 SOTA 引擎实现了 **$4\times \sim 15\times$ 的程序吞吐量提升**，同时显著压缩短程序及多线程关键路径的 P99 完成时间。
- **三大工程局限与安全边界**：
  1. **分布假设敏感性**：如第 2.3 节所证，PLAS 的理论最优性依赖 DFR 重尾特征；面对步数与长度均一的 IFR 负载时需通过自适应策略平滑回退；
  2. **长工具停顿期的缓存驻留两难**：若某 Agent 在两步之间调用耗时长达数十秒的外部慢速 Web API，将其历史 KV 长期锁在 GPU HBM 会浪费宝贵显存，直接丢弃又会触发返回后的全量重算——必须在“HBM 宽限保留、Swap Out 至 CPU DRAM、直接释放重算”三者之间按预测停顿时长做动态成本权衡（详见第 7 节思考题 3）；
  3. **多租户 Sybil 攻击风险**：若恶意租户知晓引擎采用 PLAS，便可能把一个超长 Agent 恶意拆分成几十个独立 `program_id` 提交，每次重置 $a_i = 0$ 以持续霸占 Q0 最高优先级。在公有云多租户场景下，必须把累计服务时间按**租户身份（Tenant ID）+ 令牌桶配额**做双层记账，并与 [Lecture 18](../lec18-multitenancy/) 中的 LithOS / Prism 租户资源隔离机制协同防御。

---

## 3. 必读论文二：Parrot —— 基于语义变量的 LLM 应用数据流服务引擎（USENIX OSDI 2024，`arXiv:2405.19888`）

**必读文献**：Chaofan Lin、Zhenhua Han、Chengruidong Zhang、Yuqing Yang、Fan Yang、Chen Chen、Lili Qiu（上海交通大学 / Microsoft Research），*Parrot: Efficient Serving of LLM-based Applications with Semantic Variable*，**USENIX OSDI 2024**，[`arXiv:2405.19888`](https://arxiv.org/abs/2405.19888)。

### 3.1 核心思想：用 Semantic Variable 击穿应用-服务语义鸿沟

Autellix 选择尊重应用的黑盒动态性，在运行时非先知地观测并调度进程；而早一年发表于 OSDI 2024 的 **Parrot** 则提出了另一条极具编译器美学的路径：**重塑公有 LLM 服务 API 的编程抽象，让应用显式向服务端暴露跨请求的数据流关系与端到端性能目标**。

Parrot 将 LLM 应用中每一次模型调用视作一个用自然语言编写的**语义函数**（Semantic Function），其核心抽象是 **语义变量**（Semantic Variable）：

- **Prompt 模板中的变量契约**：开发者不再把请求拼接成一坨扁平的纯文本字符串发送给服务端，而是在 Prompt 模板中将共享输入片段（如长背景文档、系统规范、代码库上下文）和待由 LLM 填充的输出槽位显式声明为 `Semantic Variable`——在语义上等价于异步数据流图中的 `Future` 或深度学习框架里的符号张量句柄（Symbolic Tensor Handle）。
- **非阻塞提交与服务端数据流重建**：当请求 B 的 Prompt 模板引用了请求 A 的输出变量 `var_out` 时，客户端无需阻塞等待 A 执行完毕并传回文本，而是立即把包含变量读写标注的请求图异步提交给 Parrot 服务端。Parrot 运行时像传统编译器分析变量定义-使用链（Def-Use Chain）一样执行**数据流分析**（Data Flow Analysis），在服务端自动重建出完整的应用级**请求依赖 DAG**。

以下示例直观展示了传统同步客户端与 Parrot Semantic Variable 异步数据流编程模型的本质区别：

```python
# === 方式 A：传统请求级同步 API（服务端完全失明，存在客户端 RTT 气泡与重复前缀传输） ===
# doc_text 为 8192 tokens 的共享架构规范
plan = client.chat(f"{doc_text}\n请制定 4 个模块的并行实现计划：")  # 阻塞等待全部解码 + 网络 RTT
modules = []
for i in range(4):
    # 每次 HTTP 重新上传完整 doc_text + plan，服务端视为 4 个孤立请求
    code = client.chat(f"{doc_text}\n总体计划：{plan}\n请实现模块 {i}：")
    modules.append(code)

# === 方式 B：Parrot Semantic Variable 抽象（异步暴露 DAG + 显式共享边界 + 端到端 SLO） ===
with parrot.session(criteria=parrot.LATENCY_FIRST) as sess:
    # 1. 声明只读共享输入语义变量（仅传输与预填充一次）
    sv_doc = sess.input_var(doc_text)

    # 2. 定义 Semantic Function 并异步提交节点 A（立即返回输出语义变量句柄 sv_plan）
    sv_plan = sess.semantic_func(
        template="{{doc}}\n请制定 4 个模块的并行实现计划：{{out}}",
        inputs={"doc": sv_doc},
        output_name="out",
    )

    # 3. 无需等待 sv_plan 完成，直接异步扇出 4 个依赖 sv_doc 与 sv_plan 的子调用
    #    服务端通过 Def-Use 分析自动构建 1-to-4 Semantic Fork DAG！
    sv_modules = [
        sess.semantic_func(
            template="{{doc}}\n总体计划：{{plan}}\n请实现模块 " + str(i) + "：{{code}}",
            inputs={"doc": sv_doc, "plan": sv_plan},
            output_name="code",
        )
        for i in range(4)
    ]

    # 4. 仅在最终需要结果时物化取值，触发全图融合与两阶段共享注意力协同执行
    results = [sv.get() for sv in sv_modules]
```

### 3.2 编译器式跨请求联合优化体系

一旦服务端掌握了完整的 Semantic Variable DAG，Parrot 即可实施四项传统单请求引擎无法企及的跨调用协同优化。

#### （1）语义分叉（Semantic Fork / Context Forking）与动态输出零拷贝共享

标准的前缀缓存（如 vLLM APC）主要面向重复出现的静态前缀，对“上游刚动态生成、立刻被下游多个分支并发消费”的中间文本缺乏显式拓扑感知。在 Parrot 中，当数据流分析识别出某个只读输入变量 `sv_doc` 或上游动态输出变量 `sv_plan` 存在 $1\text{-to-}N$ 扇出引用时：

- 引擎在计算 `sv_doc` 或生成 `sv_plan` 的过程中直接将其 KV Cache 注册为共享只读上下文树节点；
- 抵达下游扇出边界时，Parrot 执行**上下文分叉**（Context Forking）：所有 $N$ 个下游分支以类似操作系统 `fork()` 写时复制（Copy-on-Write）的零拷贝方式共享同一组物理 KV 页，彻底消除动态中间产物的重复 Prefill 计算与重复显存占用。

#### （2）两阶段共享注意力（Two-Phase Shared Attention）：从容量去重迈向 HBM 带宽去重

这是 Parrot 最具硬件深度的核心贡献。即便 PagedAttention 与 RadixAttention 已经把多分支共享前缀的物理显存容量压缩为单份，**常规 Decode 注意力内核在计算时仍为 Batch 内每个请求独立遍历整条逻辑序列的 KV 页表**，导致严重的 HBM 内存带宽浪费。

下面从 GPU 屋顶线（Roofline）第一性原理严格推导该现象与 Parrot 的突破。考虑一个包含 $B$ 个并发解码分支的共享前缀组（例如 MetaGPT 并行编码或树搜索的 $B$ 个候选分支），它们共享长度为 $L_p$ 的公共前置上下文，各自拥有长度为 $L_s$ 的私有生成后缀。设模型共有 $N_L$ 层，查询头数为 $H_q$，KV 头数为 $H_{kv}$（GQA 分组比 $G = H_q / H_{kv}$），单头维度为 $d_h$，元素字节宽度为 $b$（FP16/BF16 时 $b = 2\text{ B}$）。全模型单个 Token 的 KV Cache 字节体积为：

$$S_{\text{kv}} = N_L \cdot 2 H_{kv} d_h b$$

1. **常规 PagedAttention（仅显存去重，未做带宽去重）**：
   每个解码步，内核对 $b \in \{1, \dots, B\}$ 逐一读取全部 $L_p + L_s$ 个 Token 的 KV，单步总 HBM 读取字节数为：

$$\text{Bytes}_{\text{naive}} = B \cdot (L_p + L_s) \cdot S_{\text{kv}}$$

   考察单层单组 KV Head 对应的计算访存比（算术强度，Arithmetic Intensity）：每从 HBM 读取 1 个 Token 的 $(K, V)$ 向量（共 $2 d_h b$ 字节），需要与该请求当前步的 $G$ 个 Query 向量各执行一次 $QK^\top$ 点积与一次 $PV$ 加权累加（共 $4 G d_h$ FLOPs）。因此常规单请求解码的算术强度被死死钉在：

$$\text{AI}_{\text{naive}} = \frac{4 G d_h}{2 d_h b} = \frac{2 G}{b}$$

   对于主流 GQA 模型（如 $G = 4,\; b = 2\text{ B}$），$\text{AI}_{\text{naive}} = \mathbf{4\text{ FLOPs/Byte}}$；而 NVIDIA H100 SXM（BF16 峰值 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$）的屋顶线脊点高达 **$295\text{ FLOPs/Byte}$**——常规内核的算力利用率不足 $1.4\%$，完全陷入内存带宽泥潭。

2. **Parrot 两阶段共享注意力（Two-Phase Shared Attention）**：
   借助 Semantic Variable 显式标定的共享前缀边界 $L_p$，Parrot 将单步解码注意力精确拆分为两个协同阶段：
   - **Phase 1（共享前缀 GEMM 化合并读取）**：将同组 $B$ 个分支当前步的 Query 向量聚合成紧凑矩阵 $Q_{\text{shared}} \in \mathbb{R}^{B \times H_q \times d_h}$，在 FlashAttention 分块矩阵乘内核中执行**类 Prefill 的高算术强度矩阵乘（GEMM）**。由于共享前缀对所有 $B$ 个分支完全一致，**长度为 $L_p$ 的共享 KV 整批仅需从 HBM 读取一次**！Phase 1 对共享前缀的算术强度瞬间放大 $B$ 倍：

$$\text{AI}_{\text{shared}} = \frac{B \cdot 4 G d_h}{2 d_h b} = \frac{2 B G}{b} = B \cdot \text{AI}_{\text{naive}}$$

     当 $B = 64,\; G = 4,\; b = 2\text{ B}$ 时，$\text{AI}_{\text{shared}} = \mathbf{256\text{ FLOPs/Byte}}$，一举逼近 H100 屋顶线拐点，把原本受限于带宽的向量-矩阵乘（GEMV）转化为充分利用 Tensor Core 的矩阵-矩阵乘（GEMM）！该阶段为每个分支输出局部注意力结果与对数求和指数统计量 $(O_{\text{shared}}, m_{\text{shared}}, \ell_{\text{shared}})$（或等价的 $(O_{\text{shared}}, \text{LSE}_{\text{shared}})$）。
   - **Phase 2（私有后缀独立扫描 + Online Softmax 无损归约）**：每个分支各自通过 PagedAttention 扫描长度为 $L_s$ 的私有后缀 KV，得到 $(O_{\text{priv}}, m_{\text{priv}}, \ell_{\text{priv}})$，随后按 [Lecture 10](../lec10-efficient-attention/) 中 FlashAttention 的**在线 Softmax**（Online Softmax）数值稳定公式精确合并两阶段结果，数学上与全序列单遍注意力零误差等价：

$$m_{\text{new}} = \max(m_{\text{shared}},\, m_{\text{priv}})$$

$$\ell_{\text{new}} = e^{m_{\text{shared}} - m_{\text{new}}} \ell_{\text{shared}} + e^{m_{\text{priv}} - m_{\text{new}}} \ell_{\text{priv}}$$

$$O_{\text{final}} = \frac{e^{m_{\text{shared}} - m_{\text{new}}} \ell_{\text{shared}} \cdot O_{\text{shared}} + e^{m_{\text{priv}} - m_{\text{new}}} \ell_{\text{priv}} \cdot O_{\text{priv}}}{\ell_{\text{new}}}$$

   合并后，单步 Decode 的全层 HBM KV 读取总量骤降至：

$$\text{Bytes}_{\text{two-phase}} = (L_p + B \cdot L_s) \cdot S_{\text{kv}}$$

   由此得出 HBM 带宽流量缩减倍率（在 Memory-Bound 区间即解码注意力加速上限）：

$$\text{Speedup}_{\text{BW}} = \frac{\text{Bytes}_{\text{naive}}}{\text{Bytes}_{\text{two-phase}}} = \frac{B (L_p + L_s)}{L_p + B L_s} = \frac{1 + L_s / L_p}{\frac{1}{B} + L_s / L_p}$$

   不难看出，当 $L_p \gg L_s$ 且 $B$ 较大时，$\text{Speedup}_{\text{BW}} \to \min\!\big(B,\, \frac{L_p}{L_s}\big)$。例如 $L_p = 8192,\; L_s = 256,\; B = 32$ 时，HBM 读取量直降 **$16.5\times$**；这一硬件思想亦被现代推理内核库 **FlashInfer Cascade Attention**（见 [Lecture 10](../lec10-efficient-attention/)）与 SGLang 泛化为任意多级前缀树的级联共享注意力。

下面给出 **Parrot 两阶段共享注意力与 Online Softmax 精确归约**的完整可验证 PyTorch 参考实现（包含与全序列标准注意力的数值零误差校验）：

```python
import math
import torch
import torch.nn.functional as F


def two_phase_shared_prefix_attention(
    q: torch.Tensor,          # (B, H, D) — B 个共享分支当前步的 Query
    k_shared: torch.Tensor,   # (H, L_p, D) — 仅存一份的共享前缀 Key
    v_shared: torch.Tensor,   # (H, L_p, D) — 仅存一份的共享前缀 Value
    k_priv: torch.Tensor,     # (B, H, L_s, D) — 各分支私有后缀 Key
    v_priv: torch.Tensor,     # (B, H, L_s, D) — 各分支私有后缀 Value
) -> torch.Tensor:
    """
    Parrot Two-Phase Shared Attention 参考实现：
      - Phase 1: 将 B 个分支 Query 打包执行 GEMM 化共享前缀注意力（共享 KV 仅读一次）；
      - Phase 2: 各分支独立计算私有后缀注意力；
      - Reduce : 使用数值稳定的 Online Softmax 公式精确融合两阶段结果。
    """
    B, H, D = q.shape
    scale = 1.0 / math.sqrt(D)

    # ── Phase 1: 共享前缀阶段（B 个 Query 合并为矩阵，单次读取 k_shared / v_shared） ──
    # q_t: (H, B, D), k_shared: (H, L_p, D) -> scores_shared: (H, B, L_p)
    q_t = q.transpose(0, 1)
    scores_shared = torch.bmm(q_t, k_shared.transpose(1, 2)) * scale  # (H, B, L_p)
    m_shared = scores_shared.max(dim=-1, keepdim=True).values         # (H, B, 1)
    exp_shared = torch.exp(scores_shared - m_shared)                  # (H, B, L_p)
    l_shared = exp_shared.sum(dim=-1, keepdim=True)                   # (H, B, 1)
    # 未归一化加权和或归一化局部输出 o_shared: (H, B, D)
    o_shared = torch.bmm(exp_shared, v_shared) / l_shared
    # 转回 (B, H, ...) 布局
    o_shared = o_shared.transpose(0, 1)    # (B, H, D)
    m_shared = m_shared.transpose(0, 1)    # (B, H, 1)
    l_shared = l_shared.transpose(0, 1)    # (B, H, 1)

    # ── Phase 2: 私有后缀阶段（各分支独立扫描各自的 k_priv / v_priv） ──
    # scores_priv: (B, H, 1, L_s) -> (B, H, L_s)
    scores_priv = torch.matmul(q.unsqueeze(2), k_priv.transpose(-1, -2)).squeeze(2) * scale
    m_priv = scores_priv.max(dim=-1, keepdim=True).values             # (B, H, 1)
    exp_priv = torch.exp(scores_priv - m_priv)                        # (B, H, L_s)
    l_priv = exp_priv.sum(dim=-1, keepdim=True)                       # (B, H, 1)
    o_priv = torch.matmul(exp_priv.unsqueeze(2), v_priv).squeeze(2) / l_priv  # (B, H, D)

    # ── Online Softmax 精确归约 ──
    m_new = torch.maximum(m_shared, m_priv)
    alpha_shared = torch.exp(m_shared - m_new) * l_shared
    alpha_priv = torch.exp(m_priv - m_new) * l_priv
    l_new = alpha_shared + alpha_priv
    o_final = (alpha_shared * o_shared + alpha_priv * o_priv) / l_new
    return o_final


def verify_two_phase_equivalence() -> float:
    """数值验证两阶段共享注意力与朴素拼接注意力的最大绝对误差。"""
    torch.manual_seed(42)
    B, H, D, L_p, L_s = 16, 8, 64, 512, 32
    q = torch.randn(B, H, D)
    k_shared = torch.randn(H, L_p, D)
    v_shared = torch.randn(H, L_p, D)
    k_priv = torch.randn(B, H, L_s, D)
    v_priv = torch.randn(B, H, L_s, D)

    out_two_phase = two_phase_shared_prefix_attention(q, k_shared, v_shared, k_priv, v_priv)

    # 朴素全序列拼接基线（显式复制 B 份共享 KV）
    k_full = torch.cat([k_shared.unsqueeze(0).expand(B, -1, -1, -1), k_priv], dim=2)
    v_full = torch.cat([v_shared.unsqueeze(0).expand(B, -1, -1, -1), v_priv], dim=2)
    out_naive = F.scaled_dot_product_attention(q.unsqueeze(2), k_full, v_full).squeeze(2)
    return float((out_two_phase - out_naive).abs().max().item())
```

#### （3）DAG 融合与跨调用流水线（DAG Fusion & Cross-Call Pipelining）

对于生产者-消费者串行边（例如节点 A 生成大纲 `sv_plan` $\to$ 节点 B 将 `sv_plan` 拼入模板扩写正文），Parrot 直接在推理引擎服务端完成数据接力：

- **消除客户端 RTT 与重复序列化**：上游节点 A 产出输出语义变量后，服务端直接原地将其 Token 序列（乃至在模板位置允许时直接复用的上下文状态）注入下游节点 B 的输入槽位，彻底消除 `Server → Client → Server` 网络往返与客户端字符串重组开销；
- **跨调用流式流水线**：当依赖边的消费模板结构允许增量输入时，下游节点无需苦等上游节点输出终止符（EOS）才开始准备，从而大幅压缩链式工作流的级联气泡。

#### （4）性能目标反向推导与多租户应用中心调度（Performance Criteria Deduction）

公有云推理服务长期面临**吞吐-延迟矛盾**：大 Batch 提升 GPU 算力利用率（Throughput），却拉长单步解码时延（TPOT）从而恶化交互式应用体验。传统请求级调度器只能一刀切地把所有租户的请求混批处理。

Parrot 允许应用在最终输出语义变量上声明端到端的**性能准则**（Performance Criteria，如 `Latency-First` 交互低延迟或 `Throughput-First` 离线高吞吐），并执行**自顶向下的目标反向推导**（Performance Objective Deduction）：

1. **沿 DAG 反向传播优先级与目标**：如果某个终端输出变量被标记为 `Latency-First`，其依赖路径上的所有上游前驱节点与并行关键分支自动继承高优先级与低批延迟约束；反之，属于 `Throughput-First` 批处理作业的 Map 子任务则向调度器显式暴露其高延迟容忍度；
2. **数据局部性共置**（Co-location）：在多副本分布式引擎集群中，Parrot 调度器依据 Semantic Variable 的共享拓扑与边权重，自动将共享同一变量或存在强串行依赖的 DAG 节点**共置到同一 GPU 副本**，避免跨节点 KV 传输或重复预填充；
3. **混合负载协同批处理**：在同一集群上，延迟敏感型应用享有抢占优先权与低排队延迟保障，而吞吐导向型应用则在后台自动聚合为高密度共享前缀批次，充分填满 GPU 剩余算力槽位。

### 3.3 实证表现与架构边界

- **端到端实验收益**：在 USENIX OSDI 2024 评估中，Parrot 在多智能体协同编程（如类 MetaGPT 流水线）、文档分片 Map-Reduce 摘要、Bing Copilot 风格多步链式推理以及多租户混合工作负载上，实现了最高达**一个数量级**（Order-of-Magnitude）的性能跃升——其中在多智能体编程工作流上取得高达 **$11.7\times$** 端到端加速，在混合并发批处理与复杂链式应用中达到最高 **$12\times$** 的吞吐与效率提升。
- **架构权衡与历史衔接**：Parrot 的强大优化能力以**显式数据流标注**为前提。当应用具备清晰的静态或半静态工作流结构（如 Map-Reduce、模板化多角色流水线、DSPy 编译图）时，Parrot 能够释放出两阶段共享注意力、服务端 DAG 融合与前瞻共置等极高上限的优化；但面对高度动态、循环终止条件与分支结构完全隐藏在黑盒 Python 解释器中的通用自主 Agent，静态建图覆盖受限——这也正是 2025 年 **Autellix** 回归操作系统非先知进程抽象的根本动机。

---

## 4. 上层 Agentic 编程范式选读：MetaGPT 与 DSPy 的工作负载画像

Lecture 15 的两篇选读论文站在应用编程框架层，精准揭示了现代生产级 Agent 工作流为何必然演化出“超长共享前缀扇出”、“刚性 Fork-Join 关键路径”与“声明式批量编译评估”三大底层硬件压力特征。

### 4.1 MetaGPT：SOP 驱动的多代理装配线（选读 1，`arXiv:2308.00352`）

**选读文献**：Sirui Hong、Mingchen Zhuge、Jiaqi Chen、Xiawu Zheng、Yuheng Cheng 等，*MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework*，2023 年 8 月（ICLR 2024），[`arXiv:2308.00352`](https://arxiv.org/abs/2308.00352)。

#### 核心机制：以标准化作业流程（SOP）根治级联幻觉

早期基于自由自然语言对话的多智能体系统（Chat-Based Multi-Agent）在解决软件工程等复杂长程任务时极易陷入**级联幻觉**（Cascading Hallucinations）与逻辑漂移：上游智能体一句略显含糊的口语化描述，经过数轮自由问答后被不断曲解放大，最终产出的模块接口互相冲突、代码无法通过编译。

MetaGPT 将人类成熟软件工程团队的**标准化作业流程**（Standardized Operating Procedures, SOPs）以元编程方式固化为多角色协同框架：

1. **装配线式专业角色分工**（Assembly Line Paradigm）：严格划分岗位职责边界——**产品经理**（Product Manager）$\to$ **架构师**（Architect）$\to$ **项目经理**（Project Manager）$\to$ **工程师**（Engineer）$\to$ **QA 测试工程师**；
2. **结构化中间产物与共享消息池**（Structured Artifacts & Publish-Subscribe Pool）：禁止无约束闲聊式点对点传递，强制各角色输出具备严格 Schema 的工程文档与代码契约——产品经理交付标准化 PRD（产品需求文档）与用户故事；架构师据此交付系统架构图、文件目录树、数据结构与 API 接口定义；项目经理拆解依赖任务清单；多名工程师严格遵照统一接口并行实现各模块源码；QA 角色编写并运行自动化单元测试，通过**可执行反馈**（Executable Feedback）闭环验证与修复缺陷。

#### 对 AI 推理基础设施的两大系统负载画像

MetaGPT 的架构直接映射为底层推理集群最具挑战性的两类典型负载：

- **负载特征 1 · 重度共享前缀扇出风暴**（Fan-Out Prefix Bursts）：当流水线步入架构设计与并行编码阶段，多个工程师 Agent 或并行文件生成调用会在极短时间窗口内并发启动，且全部携带同一份数千至数万 Token 的全局 PRD、系统架构文档与统一接口规范作为共享前缀。此类负载既是 [Lecture 14](../lec14-routing-balancing/) **Preble** 热点前缀动态复制的试金石，更是 **Parrot Semantic Fork + 两阶段共享注意力** 斩获超过 $10\times$ HBM 带宽加速的黄金战场。
- **负载特征 2 · 刚性同步阶段屏障**（Fork-Join Synchronization Barriers）：装配线中并发编写的 $k$ 个代码模块必须全部完成并通过静态检查，才能跨越 Join 屏障进入下一阶段的集成测试。在请求级 FCFS 引擎下，任意单个编码子任务的排队阻塞都会让整条 MetaGPT 流水线停摆——这正是 **Autellix ATLAS** 关键路径优先调度与 **Parrot DAG 共置调度** 所要解决的核心痛点。

### 4.2 DSPy：声明式 LM 计算图与自优化编译器（选读 2，`arXiv:2310.03714`）

**选读文献**：Omar Khattab、Arnav Singhvi、Paridhi Maheshwari、Zhiyuan Zhang、Keshav Santhanam、Sri Vardhamanan、Saiful Haq、Ashutosh Sharma、Thomas T. Joshi、Hanna Moazam、Heather Miller、Matei Zaharia、Christopher Potts（Stanford NLP），*DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines*，2023 年 10 月（ICLR 2024），[`arXiv:2310.03714`](https://arxiv.org/abs/2310.03714)。

#### 核心机制：从脆弱提示词工程到声明式流水线编译

传统 LLM 应用深度依赖开发者通过人工试错拼凑冗长脆弱的**硬编码提示词模板字符串**（Hard-coded Prompt Templates）。一旦底层模型升级替换（例如从 GPT-3.5 切换至开源 Llama 系列）或下游数据分布微调，整套提示词工程往往全线失效。

借鉴 PyTorch 将神经网络结构与可学习权重参数分离的设计哲学，DSPy 将复杂 LM 流水线抽象为**声明式文本变换计算图**（Declarative Computational Graph），由三大核心原语构成：

1. **签名**（`Signature`）：以简洁的输入/输出语义契约（如 `"context, question -> answer"`）声明某个子步骤应当完成什么语义变换，彻底解耦高层意图与具体提示词措辞；
2. **参数化模块**（Parameterized `Module`）：封装可复用的推理与检索原语（如 `dspy.Predict`、`dspy.ChainOfThought`、`dspy.ReAct`、`dspy.Retrieve`），每个模块内部保存可学习的提示参数（指令文本、示范样例 Few-Shot Demonstrations，乃至微调后的小模型权重）；
3. **编译器 / 优化器**（Compiler / Teleprompter）：给定一个端到端评估指标（Metric，如精确匹配 EM 或单元测试通过率）与少量训练验证样本，DSPy 编译器自动执行程序轨迹追踪（Tracing）、从正确推理路径中自举筛选高质量示范样例（Bootstrap Few-Shot）、搜索最优指令组合，甚至自动蒸馏并微调本地小模型权重，端到端最大化整条流水线的质量指标。

以下展示一个简洁的 DSPy 多跳检索问答（Multi-Hop RAG）声明式程序及其编译优化流程：

```python
import dspy


class GenerateSearchQuery(dspy.Signature):
    """根据已有上下文与原问题，生成下一跳检索查询语句。"""
    context = dspy.InputField(desc="已检索到的相关事实片段")
    question = dspy.InputField()
    query = dspy.OutputField()


class GenerateAnswer(dspy.Signature):
    """严格基于给定上下文给出简明准确的最终答案。"""
    context = dspy.InputField(desc="多跳汇总后的完整证据上下文")
    question = dspy.InputField()
    answer = dspy.OutputField(desc="1 到 5 个词的精确回答")


class SimplifiedBaleen(dspy.Module):
    """声明式多跳 RAG 流水线：将程序拓扑与具体提示词文本彻底解耦。"""

    def __init__(self, passages_per_hop: int = 3, max_hops: int = 2):
        super().__init__()
        self.generate_query = [
            dspy.ChainOfThought(GenerateSearchQuery) for _ in range(max_hops)
        ]
        self.retrieve = dspy.Retrieve(k=passages_per_hop)
        self.generate_answer = dspy.ChainOfThought(GenerateAnswer)
        self.max_hops = max_hops

    def forward(self, question: str):
        context: list[str] = []
        for hop in range(self.max_hops):
            query = self.generate_query[hop](context=context, question=question).query
            passages = self.retrieve(query).passages
            context = list(dict.fromkeys(context + passages))
        return self.generate_answer(context=context, question=question)


# 编译器（Teleprompter）自动引导示范样例并端到端优化多跳流水线参数
# teleprompter = dspy.BootstrapFewShot(metric=validate_context_and_answer)
# compiled_rag = teleprompter.compile(SimplifiedBaleen(), trainset=trainset)
```

#### 实证突破与对推理基础设施的深远影响

- **实证结果**：仅用数行声明式代码与几分钟自动编译，DSPy 编译出的流水线在数学应用题（GSM8K）、多跳复杂检索问答（HotPotQA）与 Agent 控制循环上，在 GPT-3.5 与 `llama2-13b-chat` 上分别比标准 Few-Shot 提示提升超过 **$25\%$** 与 **$65\%$**，较人类专家精心手写的示范链最高提升 **$5\% \sim 46\%$** 与 **$16\% \sim 40\%$**；经过编译微调的 **770M T5** 与 **13B 开源小模型** 甚至能匹敌依赖专家提示词链的闭源 GPT-3.5 系统。
- **对 AI 推理基础设施的双重系统启示**：
  1. **全栈编译器感知协同**（Compiler-Aware Full-Stack Serving）：DSPy 首次将“应用逻辑 DAG”与“底层模型及提示词参数”彻底解耦。这意味着系统栈可以贯通三层自动优化——上层由 **DSPy** 定义声明式模块图，中层由 [Lecture 14](../lec14-routing-balancing/) 的 **LLMSELECTOR** 充当“异构多模型分配编译 Pass”为各模块挑选性价比最优的大小模型，底层再由 **Parrot**（针对显式数据流图）或 **Autellix**（针对含动态循环的 ReAct 节点）执行高吞吐低延迟服务；
  2. **离线/在线批量提示优化突发负载**（Batch Prompt Optimization Bursts）：DSPy 编译器在搜寻最优指令与示范样例时，会在验证集上批量并发评测数十组**共享相同任务描述、检索文档库或部分示范前缀、仅少数候选样例不同**的推理流水线——这天然制造出极高密度的共享前缀树结构，高度依赖 `RadixCache`、两阶段共享注意力与高吞吐后台批调度。

---

## 5. 全栈全景对比与架构选型决策矩阵

### 5.1 Lecture 15 四篇文献系统定位全景表

| 论文 / 系统 | 系统层次与角色 | 核心抽象与核心算法 | 解决的根本瓶颈 | 代表性实证收益 | 主要局限与前置假设 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Autellix** (`2502.13965`) | **推理引擎调度与内核层**（OS 进程视角） | 全局进程表 `pt`、PLAS（单线程 LAS/MLFQ）、ATLAS（DAG 关键路径 $A_{\text{crit}}$）、局部性路由、连续缓冲批量 Swap | 通用动态 Agent 程序的双重 HoL 阻塞、并行 Join 长尾放大、PCIe 离散块换页碎片 | 相同延迟 SLO 下较 vLLM 提升 **$4\times \sim 15\times$** 程序吞吐量；Swap 延迟降 **$3\times \sim 7\times$** | 依赖重尾 DFR 分布；无法提前预知未提交下游图以做前瞻合并；多租户需防 Sybil 重置 $a_i$ |
| **Parrot** (OSDI '24) | **应用-引擎协同数据流层**（编译器视角） | `Semantic Function`、`Semantic Variable`、Semantic Fork、两阶段共享注意力、DAG 融合与性能目标反向推导 | 请求级窄接口盲区引发的 HBM $B$ 倍带宽浪费、客户端 RTT 气泡与混合租户 SLO 失配 | 多智能体编程最高 **$11.7\times$** 加速；复杂链式/混合应用达 **$12\times$** 级提升 | 需在模板层声明语义变量；高度依赖外部解释器分支的黑盒动态循环难以完整静态建图 |
| **MetaGPT** (`2308.00352`) | **多智能体应用编排层**（选读 · 负载源） | SOP 编码角色装配线（PM $\to$ 架构师 $\to$ 工程师 $\to$ QA）、结构化文档契约与可执行测试反馈 | 自由对话多代理的级联幻觉、接口漂移与逻辑不一致 | 在协作软件工程基准上代码完整性与可执行率大幅超越自由对话多代理 | 产生高密度共享 PRD/架构前缀扇出风暴与刚性 Fork-Join 阶段屏障 |
| **DSPy** (`2310.03714`) | **声明式 LM 流水线编译层**（选读 · 负载源） | `Signature`、参数化 `Module`、自动优化编译器（Teleprompter 自举示范与权重微调） | 手写硬编码 Prompt 脆弱、模型迁移成本高、人工调优难以扩展 | 较标准 Few-Shot 提升超 **$25\%$**（GPT-3.5）与 **$65\%$**（Llama-2-13B）；小模型匹敌闭源链 | 编译期与验证期制造高并发多候选批量前缀共享与异构模型路由需求 |

### 5.2 生产架构选型决策指南

在实际构建 Agentic 推理基础设施时，Autellix 与 Parrot 并非二选一的互斥方案，而是沿着“图可见性”与“硬件瓶颈类型”构成清晰的互补决策空间：

1. **何时优先落地 Autellix 范式（OS 透明调度层）？**
   - 平台需要服务大量外部不可控的黑盒 Agent 框架（任意 Python 异步循环、LangGraph、OpenHands、SWE-Agent），无法要求用户改写 Prompt 模板协议；
   - 线上工作负载服务时间呈明显重尾（短工具调用与超长自主探索混跑），端到端 P99 PCT 主要消耗在跨步重复排队与并行分支尾延迟上。
2. **何时优先落地 Parrot 范式（语义变量 + 两阶段共享注意力）？**
   - 核心业务为平台可控的内部工作流（文档 Map-Reduce、结构化代码生成、DSPy 编译流水线、MetaGPT 类装配线），具备极高的并行前缀共享度（$B \ge 8$ 且 $L_p / L_s \ge 4$）；
   - 性能剖析显示 GPU 瓶颈已从“排队等待”转移至“Decode 阶段重复读取共享 KV 造成的 HBM 带宽饱和”或“多跳短链路的客户端 RTT 空泡”。
3. **终极融合形态（Hybrid Agentic Serving Stack）**：
   - 在现代工业级引擎（如 SGLang + 集群路由 + 程序级调度器）中，最佳实践是**内核层采用 Parrot / FlashInfer 级联两阶段共享注意力**消除共享前缀 HBM 带宽冗余，**控制面采用 Autellix 全局进程表与 PLAS/ATLAS 调度器**消除跨步与关键路径队头阻塞，并在应用具备显式变量依赖时自动启用服务端异步 DAG 融合。

---

## 6. 衔接 CS349D-MiniEngine（Milestone 3 交付节点）源码剖析与演进蓝图

Stanford CS349D 课程表将 **Milestone 3（Chunked Prefill + Radix Prefix Cache + Bonus Retraction）** 的交付截止日明确安排在 **Lecture 15（Mon May 18）**。这绝非巧合：Milestone 3 所构建的分块预填充、页对齐前缀树与解码期 OOM 驱逐回退机制，正是单机推理引擎向 Autellix / Parrot 演进的最后一块基础设施基石。

### 6.1 Milestone 3 官方规格、CLI 契约与量化验收基准

依据 `upstream/miniengine/milestones/milestone3.md` 官方文档，学生须在 GCP **NVIDIA L4 GPU（24 GB）** 上针对 **`Qwen/Qwen3-8B`** 模型，在 Milestone 2 的 PagedAttention 引擎之上顺序叠加两项正交优化及一项高阶 Bonus：

| Milestone 3 模块 | 必选 CLI 参数 | 核心设计不变式与架构要求 | 官方量化验收目标（L4 + `Qwen/Qwen3-8B`） |
| :--- | :--- | :--- | :--- |
| **Part A · Chunked Prefill** | `--prefill-chunk-size N`（`0` 表示关闭分块，回退至 M2 单次打包预填充） | 将单步打包 Prefill 的总 Q-Token 数严格封顶于预算 $N$，使激活中间张量显存（Attention Scores、MLP 中间态）随 $N$ 而非整条 Prompt 长度缩放，同时为 Part B 提供渐进准入内存背压。 | 1. 构造 `--prefill-chunk-size 0` 触发 CUDA OOM 而分块版成功通过的 `bench_serving` 负载；<br>2. 在分块实际生效区间（如 `chunk_size=512, input_len=4096`，约 8 块/请求）验证吞吐、TTFT p50/p99、TPOT（并发 1/4/16）及 MMLU 精度均在噪声范围内无回归；定量阐明 `chunk_size` 过小引发核发射开销 vs. 过大丧失防 OOM 作用的权衡。 |
| **Part B · Radix Prefix Cache** | `--disable-radix-cache`（默认开启前缀缓存） | 补全 `miniengine/radix_cache.py` 并贯通 `Engine` / `Scheduler` / `KVMemoryPool`：<br>• 严格**页对齐**（Page-Aligned）匹配，杜绝不安全的部分页共享；<br>• 缓存 **Prompt + Generation** 全程，使多轮对话命中上一轮生成输出；<br>• 与 `KVMemoryPool` 空闲链表共存，`allocate` 耗尽时先调用 `cache.evict(n)` 再报 OOM；<br>• 通过 `inc_lock_ref` / `dec_lock_ref` 锁定在途请求的借用页防止中途被驱逐。 | 1. `bench_cache.py --workload shared`（如 10 组 × 10 题，`--shared-prefix-len 2000`）：达成 **$\ge 2\times$ 吞吐提升**与 **$\ge 2\times$ TTFT 缩减**，并在 `{200, 500, 2000, 4000}` 上扫描证明加速随前缀长度单调扩展；<br>2. `--workload multiturn`：第 0 轮命中率 $0\%$、后续轮次逐轮攀升，跨轮聚合达成 **$\ge 50\%$ 吞吐提升**与 **$\ge 50\%$ TTFT 缩减**；<br>3. 默认 WildChat 风格 `bench_serving` 无性能回归；`/cache_stats` 与响应 `usage.cache_hit_tokens` 计数准确。 |
| **Bonus · Retraction** | （架构级容错机制） | 应对 Decode 阶段不可预测的渐进页增长引发的内存池耗尽：挑选活跃牺牲请求（如最年轻或剩余工作量最大者），释放其全部 KV 页回内存池并将其压回 `waiting` 队列等待后续重准入与重预填充。 | 构造默认无 Retraction 触发 Decode OOM 的负载，展示开启 Retraction 后完整通过，并剖析在途 Chunked Prefill 与锁定缓存页的边界处理。 |

基准启动命令对照：

```bash
# Milestone-2 对照基线（单次全量 Varlen Prefill，无前缀缓存）
python -m miniengine --model Qwen/Qwen3-8B --mode paged --mem-fraction-static 0.85 --page-size 32

# Milestone-3（Part A 分块预填充 + Part B 默认开启 Radix Prefix Cache）
python -m miniengine --model Qwen/Qwen3-8B --mode paged --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512
```

### 6.2 `CS349D-MiniEngine` 核心源码锚点剖析

直接审视 `upstream/miniengine/miniengine/` 中的四份真实骨架源码，可以精准定位请求级抽象墙在教学引擎中的物理落点：

1. **`miniengine/core.py`（无程序归属的单请求抽象）**：

```python
# upstream/miniengine/miniengine/core.py (L41-L69 关键字段)
@dataclass
class Request:
    request_id: str
    input_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)
    kv_cache: Any = None
    token_queue: queue.Queue = field(default_factory=queue.Queue)
    cache_hit_tokens: int = 0
```

2. **`miniengine/scheduler.py`（严格请求级 FCFS 队列与单步推进）**：

```python
# upstream/miniengine/miniengine/scheduler.py (L51-L54, L196-L207 关键路径)
self.waiting: deque[Request] = deque()
self.running: list[Request] = []

# Phase 1: admit + batched paged prefill
with self._lock:
    to_prefill: list[Request] = []
    while (
        self.waiting
        and len(self.running) + len(to_prefill) < self.max_running
    ):
        req = self.waiting[0]
        if pool.num_free < pool.pages_needed(len(req.input_ids)):
            break  # 严格队头阻塞：即使队列后方有极短请求可放下也会被卡死
        to_prefill.append(self.waiting.popleft())
```

3. **`miniengine/radix_cache.py`（页对齐前缀树与引用计数锁定）**：

```python
# upstream/miniengine/miniengine/radix_cache.py (L62-L71, L117-L159 骨架接口)
class RadixNode:
    __slots__ = ("parent", "children", "key", "pages", "ref_count", "last_access")

class RadixCache:
    def match_prefix(self, tokens: list[int]) -> MatchResult: ...
    def inc_lock_ref(self, node: RadixNode | None) -> None: ...
    def dec_lock_ref(self, node: RadixNode | None) -> None: ...
    def insert_and_return(self, tokens: list[int], pages: list[int]) -> tuple[RadixNode, list[int]]: ...
    def evict(self, n_pages_needed: int) -> int: ...
```

4. **`miniengine/server.py`（无状态单请求 HTTP/SSE 入口与 `/cache_stats` 观测点）**：
   `POST /v1/chat/completions` 仅接收扁平 `messages` 列表并构造独立的 `Request(request_id=str(uuid.uuid4()), ...)` 提交至 `scheduler.add_request(req)`，同时通过 `GET /cache_stats` 暴露全服 `hit_rate`、`total_evicted_pages` 与 `pool_num_free`。

### 6.3 从 Milestone 3 演进为 Mini-Autellix / Mini-Parrot 的四处核心改造

对照上述真实代码接口，只需四处结构清晰的工程改造即可将 `CS349D-MiniEngine` 升级为具备工作流感知能力的 Agentic 推理原型：

| 源码文件 | Milestone 3 现有形态 | 面向 Agentic Workflows 的演进改造 |
| :--- | :--- | :--- |
| **`core.py` + `server.py`** | 无状态单请求 `Request` 与标准 `/v1/chat/completions` | 在 `Request` 新增 `program_id: str`、`parent_call_id: str \| None` 与 `semantic_deps: list[str]`；在 `server.py` 从 HTTP Header（`X-Program-Id` / `X-Parent-Call-Id`）透传会话上下文，或新增 `/v1/dag_submit` 异步变量图提交端点。 |
| **`scheduler.py`** | 请求级 `deque()` FCFS + Bonus `Retraction` | 引入 `AutellixProcessTableScheduler` 替换 `self.waiting = deque()`，每完成一步 `step()` 统计批内 GPU 耗时累加至 `process_table[program_id]`；复用并改造 Bonus **Retraction**（进阶可接入 GPU 连续缓冲 Swap 内核），当高优先级短程序到达且 `pool.num_free` 不足时，主动抢占低优先级长程序的 KV 页，而非死等 `waiting[0]`。 |
| **`radix_cache.py`** | 纯按 `last_access` 驱逐 `ref_count == 0` 叶子节点 | **修复工具休眠期过早驱逐陷阱**：在 `RadixNode` 关联最近活跃的 `program_id` 与工具宽限租约时间戳 `lease_until`；在 `evict()` 中对处于短工具休眠宽限期（如 $\le 2\text{ s}$）且累计服务 $a_i$ 较低的活跃程序前缀赋予保护权重，避免后台长程序抢先驱逐短程序的对话前缀；同时在 `insert_and_return` 中支持 Parrot `Semantic Fork` 动态输出前缀的原子共享注册。 |
| **`engine.py` + `model.py`** | 单步 `paged_batched_decode` 对每条请求独立遍历整段页表 | 按共享前缀节点 `last_node` 将 `running` 批内的请求分组；对组内共享深度 $L_p$ 显著且分支数 $B \ge 4$ 的同源分支，接入 **Parrot 两阶段共享注意力**（或 FlashInfer Cascade Attention），将物理页去重升级为 HBM 访存带宽去重；多副本部署时借助 `/cache_stats` 与 `program_id` 亲和表搭建有状态局部性路由器。 |

---

## 7. 定量工程演练与研讨课思考题

### 思考题 1：串行跨步队头阻塞（FCFS vs. PLAS）与并行 DAG 关键路径（ATLAS）定量对比

**题目**：
1. **串行多步程序对比（请求级 FCFS vs. Autellix PLAS）**：假设单台 GPU 以固定单请求等效串行方式处理并发 Agent 的每一步调用。系统内已有 $M = 5$ 个长 Agent 程序 $P_{L,1 \dots 5}$ 正在运行：每个长程序共需 $10$ 步、每步消耗 GPU 时间 $2.0\text{ s}$，在 $t = 0$ 时它们的第 1 步已按序排在队列中（$P_{L,1}$ 立即于 $t = 0$ 开始执行第 1 步）。在 $t = 0.1\text{ s}$ 时，一个短 Agent 程序 $P_S$ 到达，它共需 $2$ 步、每步消耗 GPU 时间 $1.0\text{ s}$（忽略工具调用延迟，每步完工后立即提交下一步；步骤边界允许发生程序级优先抢占）。
   - 计算**请求级 FCFS** 调度下 $P_S$ 的端到端程序完成时间（$\text{PCT}_{\text{FCFS}}$）；
   - 计算 **Autellix PLAS**（累计已获服务时间 $a_i$ 最小优先；平局时先到达者优先，或比较 $P_{L,1 \dots 5}$ 此前已消耗 $1$ 步前缀 $a > 0$ 的稳态场景）下 $P_S$ 的端到端完成时间（$\text{PCT}_{\text{PLAS}}$），量化加速倍率。
2. **多线程并行 DAG 关键路径计算（ATLAS）**：一个多分支代码修复 Agent DAG 包含 6 个 LLM 调用节点：入口规划 `plan`（$2\text{ s}$），随后并行扇出三条分支：分支 1 为 `branch_1`（$3\text{ s}$）串接 `verify_1`（$4\text{ s}$）；分支 2 为 `branch_2`（$8\text{ s}$）；分支 3 为 `branch_3`（$1\text{ s}$）串接 `verify_3`（$2\text{ s}$）；最终汇总节点 `merge` 依赖 `verify_1`、`branch_2`、`verify_3` 全部完成。
   - 计算 `merge` 就绪时 ATLAS 赋予它的前驱关键路径累计服务时间 $A_{\text{crit}}^{\text{pred}}(\text{merge})$，并与误用“全图已完成节点总算力求和”得到的虚高键值对比；
   - 若请求级 FCFS 将 `branch_2` 错误排在若干长任务之后而额外延误 $12\text{ s}$，整张 DAG 的完工时间会恶化多少？

**解析与推导**：

1. **请求级 FCFS vs. Autellix PLAS 定量对比**：
   - **请求级 FCFS**：
     - $t \in [0, 10]\text{ s}$：引擎按到达顺序依次执行全部 5 个长程序的第 1 步（$5 \times 2.0 = 10.0\text{ s}$），每完成一个便将其第 2 步追加到队尾（排在 $P_S$ 第 1 步之后）；
     - $t \in [10, 11]\text{ s}$：$P_S$ 执行第 1 步并立即提交第 2 步——此时队尾之前已经排满了全部 5 个长程序的第 2 步！
     - $t \in [11, 21]\text{ s}$：引擎被迫再次执行全部 5 个长程序的第 2 步（$5 \times 2.0 = 10.0\text{ s}$）；
     - $t \in [21, 22]\text{ s}$：$P_S$ 终于执行完第 2 步并结束。
     - 因此，请求级 FCFS 下短程序的端到端完成时间为：

$$\text{PCT}_{\text{FCFS}}(P_S) = 22.0 - 0.1 = \mathbf{21.9\text{ s}}$$

   - **Autellix PLAS**：
     - **情形 A（全部长程序在 $t = 0$ 刚起步，初始 $a(P_{L,2\dots 5}) = 0$ 且平局先到先服务）**：$t \in [0, 10]\text{ s}$ 内 $P_{L,1\dots 5}$ 完成各自第 1 步，此时全部长程序的累计服务均升至 $a(P_{L,j}) = 2.0\text{ s}$；$t \in [10, 11]\text{ s}$ 执行 $P_S$ 第 1 步，结束后 $a(P_S) = \mathbf{1.0\text{ s}} < 2.0\text{ s}$。因此 $P_S$ 的第 2 步**立即抢占全部 5 个长程序的第 2 步**，于 $t \in [11, 12]\text{ s}$ 连续完成！$\text{PCT}_{\text{PLAS}}^{(A)}(P_S) = 12.0 - 0.1 = \mathbf{11.9\text{ s}}$（避免第二轮重排，加速 $1.84\times$）。
     - **情形 B（真实生产稳态：后台长程序已各自执行过至少 1 步，$a(P_{L,1\dots 5}) \ge 2.0\text{ s}$）**：$P_S$ 在 $t = 0.1\text{ s}$ 到达时拥有唯一最低累计服务 $a(P_S) = 0$。等待当前正在运行的 $P_{L,1}$ 步骤于 $t = 2.0\text{ s}$ 结束后，$P_S$ 立即连续抢占执行第 1 步（$t \in [2, 3]\text{ s}$，完成后 $a = 1.0\text{ s}$）与第 2 步（$t \in [3, 4]\text{ s}$），于 $t = 4.0\text{ s}$ 极速完工：

$$\text{PCT}_{\text{PLAS}}^{(B)}(P_S) = 4.0 - 0.1 = \mathbf{3.9\text{ s}} \quad \text{（相对 FCFS 端到端延迟直降 } \mathbf{5.62\times}\text{！）}$$

2. **ATLAS 关键路径计算与 Join 长尾放大**：
   - 依据递推式 $A_{\text{crit}}(v) = s(v) + \max_{u \in \text{pred}(v)} A_{\text{crit}}(u)$ 逐节点计算：
     - `plan`：$A_{\text{crit}}(\text{plan}) = 2\text{ s}$；
     - 分支 1：`branch_1` $= 2 + 3 = 5\text{ s} \to$ `verify_1` $= 5 + 4 = 9\text{ s}$；
     - 分支 2：`branch_2` $= 2 + 8 = 10\text{ s}$；
     - 分支 3：`branch_3` $= 2 + 1 = 3\text{ s} \to$ `verify_3` $= 3 + 2 = 5\text{ s}$。
   - 因此 `merge` 就绪时的前驱关键路径服务时间为：

$$A_{\text{crit}}^{\text{pred}}(\text{merge}) = \max(9,\, 10,\, 5) = \mathbf{10\text{ s}}$$

   - 若误用全图已完成节点总算力求和，则计费值会虚高至 $2 + 3 + 4 + 8 + 1 + 2 = \mathbf{20\text{ s}}$（膨胀 **$2.0\times$**），导致该并行 DAG 在 MLFQ 中被无端降级。
   - 若请求级 FCFS 使关键路径上的 `branch_2` 额外排队延误 $12\text{ s}$，尽管分支 1（$9\text{ s}$）与分支 3（$5\text{ s}$）早已完工，`merge` 的最早启动时刻仍被迫从 $t = 10\text{ s}$ 推迟至 $t = 22\text{ s}$，整个程序完工时间精确恶化整整 **$12\text{ s}$**（局部分支排队延迟 100% 转化为全局 PCT 尾延迟）。

---

### 思考题 2：Parrot 两阶段共享注意力的 HBM 流量压缩与 GPU 屋顶线跃迁测算

**题目**：某 DSPy / MetaGPT 并发编码与评估流水线在同一 GPU 上运行 $B = 64$ 个共享前缀解码分支，它们通过 Semantic Fork 共享长度为 $L_p = 12{,}288$ tokens 的架构规范与代码库上下文，各自当前的私有后缀长度为 $L_s = 192$ tokens。模型为 $N_L = 32$ 层 GQA 架构（查询头数 $H_q = 32$，KV 头数 $H_{kv} = 8$，分组比 $G = 4$，单头维度 $d_h = 128$，FP16 精度 $b = 2\text{ B}$），部署于单张 **NVIDIA H100 SXM**（FP16/BF16 Tensor Core 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 有效带宽 $M_{\text{bw}} = 3.35\text{ TB/s}$，屋顶线脊点 $I^*_{\text{hw}} \approx 295\text{ FLOPs/Byte}$）。
1. 计算单 Token 全层 KV 体积 $S_{\text{kv}}$，对比常规 PagedAttention 与 Parrot 两阶段共享注意力在**单步 Decode** 中的总 HBM KV 读取字节数、带宽缩减倍率以及纯 KV 读取理论耗时下界；
2. 分别计算共享前缀阶段在常规内核与 Parrot 合并 Query 批处理下的算术强度（FLOPs/Byte），定量解释为何 Parrot 能够打破 H100 的 Memory-Bound 瓶颈。

**解析与推导**：

1. **单 Token KV 体积、单步 HBM 流量与访存时间对比**：
   - 每层每 Token 存储 K 与 V 两个张量，占用字节数为 $2 \times H_{kv} \times d_h \times b = 2 \times 8 \times 128 \times 2 = 4{,}096\text{ B} = 4\text{ KiB}$；跨 $N_L = 32$ 层总计：

$$S_{\text{kv}} = 32 \times 4\text{ KiB} = \mathbf{128\text{ KiB/token}}\; (131{,}072\text{ B})$$

   - **常规 PagedAttention（仅显存容量去重）**：单步读取 $B \cdot (L_p + L_s) = 64 \times (12{,}288 + 192) = 798{,}720$ Token-reads：

$$\text{Bytes}_{\text{naive}} = 798{,}720 \times 128\text{ KiB} = 97.5\text{ GiB} \approx \mathbf{104.69\text{ GB/step}}$$

     在 H100（$3.35\text{ TB/s}$）上仅读取 KV 的理论时间下界已高达 $\frac{104.69\text{ GB}}{3350\text{ GB/s}} \approx \mathbf{31.25\text{ ms}}$（接近实时 TPOT SLO 红线）。
   - **Parrot 两阶段共享注意力（容量 + 带宽双去重）**：单步读取 $L_p + B \cdot L_s = 12{,}288 + 64 \times 192 = 24{,}576$ Token-reads：

$$\text{Bytes}_{\text{two-phase}} = 24{,}576 \times 128\text{ KiB} = 3.0\text{ GiB} \approx \mathbf{3.22\text{ GB/step}}$$

   - **HBM 带宽缩减倍率与耗时降幅**：

$$\text{Speedup}_{\text{BW}} = \frac{798{,}720}{24{,}576} = \mathbf{32.5\times}$$

     纯 KV HBM 读取耗时从 **$31.25\text{ ms}$** 暴跌至 $\frac{3.22\text{ GB}}{3350\text{ GB/s}} \approx \mathbf{0.96\text{ ms}}$！

2. **算术强度跃迁与屋顶线位置分析**：
   - 在每组 KV Head 内，每从 HBM 读取 1 个 Token 的 $(K, V)$（字节数 $2 d_h b = 4 d_h$ B），对应 $G = 4$ 个 Query Head 的 $QK^\top$ 与 $PV$ 计算共产生 $4 G d_h = 16 d_h$ FLOPs：
     - **常规 PagedAttention**：单请求独立扫描，算术强度为：

$$\text{AI}_{\text{naive}} = \frac{4 G d_h}{2 d_h b} = \frac{2 \times 4}{2} = \mathbf{4\text{ FLOPs/Byte}}$$

       距离 H100 屋顶线脊点 $295\text{ FLOPs/Byte}$ 相差超过 $73\times$，Tensor Core 算力利用率上限仅 **$1.36\%$**。
     - **Parrot Phase 1（共享前缀合并 $B = 64$ 个 Query）**：同一份读取的共享 KV 同时服务 $B \cdot G = 256$ 个 Query 向量，算术强度跃升 $64\times$：

$$\text{AI}_{\text{shared}} = \frac{2 B G}{b} = 64 \times 4 = \mathbf{256\text{ FLOPs/Byte}}$$

       已达到 H100 脊点（$295\text{ FLOPs/Byte}$）的 **$86.8\%$**，使占全序列 $98.5\%$ 长度的共享前缀阶段彻底脱离 Memory-Bound 泥潭，以接近 Tensor Core 峰值算力的效率高速完成。

---

### 思考题 3：Autellix 连续 KV 交换内核的 PCIe 延迟建模与外部慢工具驻留决策

**题目**：
1. **PCIe Swap 延迟对比**：某低优先级长 Agent 程序当前占用 $L = 16{,}384$ tokens 的 KV Cache，在 PagedAttention 中按每页 16 tokens 切分，共 $N_{\text{blk}} = 1{,}024$ 个离散物理页；已知 $S_{\text{kv}} = 128\text{ KiB/token}$，故每页体积 $B_{\text{blk}} = 2\text{ MiB}$，总搬运体积 $V_{\text{kv}} = 2\text{ GiB}$（约 $2.147\text{ GB}$）。在 PCIe Gen5 x16 平台上，大块连续 DMA 有效单向带宽为 $\text{BW}_{\text{bulk}} = 50\text{ GB/s}$；若逐页调用 `cudaMemcpyAsync`，每次发射固定税为 $t_{\text{launch}} = 80\ \mu\text{s}$，且小页碎片有效带宽降至 $\text{BW}_{\text{frag}} = 25\text{ GB/s}$。已知 GPU HBM 有效带宽 $\text{BW}_{\text{HBM}} = 3{,}000\text{ GB/s}$，单次 Gather 内核启动税 $t_{\text{kernel}} = 10\ \mu\text{s}$。对比传统逐块 Swap 与 **Autellix Contiguous Gather + Bulk Swap** 的端到端换出耗时与加速比。
2. **外部慢工具停顿期的三难决策阈值**：承接第 1 问，设该 Agent 完成当前步骤后进入时长为 $T_{\text{tool}}$ 的外部工具调用停顿。若释放 KV 并在返回后重算全量 $L = 16{,}384$ tokens Prefill，耗时为 $T_{\text{recomp}} = 380\text{ ms}$；若在显存紧张时把该 2 GiB KV 换出至 CPU DRAM 并在返回前换入（往返总耗时 $2 T_{\text{swap}}^{\text{contiguous}}$），则无须重算；若留在 HBM 中锁定不动，则占用 $2\text{ GiB}$ 显存产生机会成本（设高并发下每 $\text{GiB} \cdot \text{s}$ HBM 驻留机会成本折算等效吞吐损失为 $c_{\text{mem}} = 0.08\text{ s/(GiB}\cdot\text{s)}$，即每驻留 $1\text{ s}$ 造成的等效延迟惩罚为 $2 \times 0.08 = 0.16\text{ s}$）。分别求“**直接 HBM 保留 vs. Swap**”与“**Swap vs. 释放重算**”的临界工具停顿阈值。

**解析与推导**：

1. **逐块 `cudaMemcpyAsync` vs. Autellix Contiguous Swap 耗时对比**：
   - **传统逐块异步拷贝**：
     - 1,024 次 DMA 发射固定开销：$1024 \times 80\ \mu\text{s} = 81.92\text{ ms}$；
     - 碎片带宽传输耗时：$\frac{2.147\text{ GB}}{25\text{ GB/s}} \approx 85.90\text{ ms}$；
     - 端到端换出耗时：$T_{\text{swap}}^{\text{naive}} = 81.92 + 85.90 = \mathbf{167.82\text{ ms}}$（等效带宽仅 $12.8\text{ GB/s}$）。
   - **Autellix Contiguous Gather + Bulk Swap**：
     - GPU 侧片内 Gather（1 读 + 1 写共 $4.295\text{ GB}$ HBM 流量）：$\frac{4.295\text{ GB}}{3000\text{ GB/s}} + 0.01\text{ ms} \approx \mathbf{1.44\text{ ms}}$；
     - 单次连续大块 PCIe Gen5 DMA：$\frac{2.147\text{ GB}}{50\text{ GB/s}} + 0.08\text{ ms} \approx \mathbf{43.03\text{ ms}}$；
     - 端到端换出耗时：

$$T_{\text{swap}}^{\text{contiguous}} = 1.44 + 43.03 = \mathbf{44.47\text{ ms}}$$

   - **加速倍率**：$\frac{167.82}{44.47} \approx \mathbf{3.77\times}$（在更小物理页或更高并发压力下可达论文实测的 $3\times \sim 7\times$）。

2. **慢工具停顿期策略切换阈值**：
   - **Swap vs. 释放重算比较**：
     - 启用 Contiguous Swap 的一次往返（Out + In）总耗时为 $2 \times 44.47 = \mathbf{88.94\text{ ms}}$，远小于全量重算 Prefill 的 $T_{\text{recomp}} = \mathbf{380\text{ ms}}$（快 $4.27\times$）！反观若未做连续优化，传统逐块 Swap 往返耗时高达 $2 \times 167.82 = 335.64\text{ ms}$，几乎与直接重算无异——这定量印证了 Contiguous Swap 内核为何是抢占式 Agent 引擎得以成立的硬件前提。
     - 当且仅当主机 CPU DRAM 容量亦告急、或前缀较短使得 $T_{\text{recomp}} < 2 T_{\text{swap}}^{\text{contiguous}}$ 时，才应退回直接释放重算（Retraction）。
   - **HBM 原地保留 vs. Swap Out 的临界工具停顿时长 $T_{\text{tool}}^*$**：
     令原地保留 $T_{\text{tool}}$ 秒的显存机会成本等于一次 Swap 往返耗时：

$$0.16 \cdot T_{\text{tool}}^* = 0.08894\text{ s} \implies T_{\text{tool}}^* \approx \mathbf{556\text{ ms}}$$

     工程结论：对于耗时低于约 $550\text{ ms}$ 的快速本地工具（如向量检索、轻量 Python 校验），应通过带 TTL 租约的宽限机制将 KV 保留在 HBM；一旦预测外部工具耗时超过 $550\text{ ms}$（如重型单元测试编译或慢速外部 Web API），则应立即触发 Contiguous Swap Out 腾出 HBM 服务其他活跃请求，待工具返回时再高速 Swap In。

---

### 思考题 4：MiniEngine Milestone 3 改造陷阱与多租户 PLAS 安全防御

**题目**：
1. **MiniEngine 工具等待与 `RadixCache` LRU 驱逐冲突**：在基于 `CS349D-MiniEngine` Milestone 3 搭建单机 Mini-Autellix 时，若开发者仅把 `scheduler.py` 中的 `self.waiting` 替换为按 `program.attained_service` 排序的最小堆，却未修改 `radix_cache.py` 的驱逐策略，请分析在“高优先级短 Agent 夹带 $300\text{ ms}$ 沙箱工具停顿 + 大量低优先级长 Agent 后台并发解码”场景下会发生什么隐蔽退化，并给出代码级修复不变式。
2. **多租户 Sybil 攻击分析与跨层防御**：在公有云多租户推理集群上运行 Autellix PLAS 时，假设恶意租户把原本需 20 步的重型长 Agent 故意拆解为 20 次各自携带全新随机 `program_id` 的请求，企图每步重置 $a_i = 0$ 以永久霸占 Q0 最高优先级。请分析该攻击对合法短程序 SLO 的破坏机理，并设计一套兼顾“诚实短程序低尾延迟”与“多租户抗 Sybil 公平隔离”的防御架构（说明如何衔接 [Lecture 18](../lec18-multitenancy/) 的多租户 GPU 资源管理）。

**解析与推导**：

1. **MiniEngine `RadixCache` 过早驱逐退化（Premature Prefix Thrashing）与修复**：
   - **退化机理**：依据 `radix_cache.py` 的生命周期契约，当高优先级短程序 $P_S$ 完成第 1 步进入 $300\text{ ms}$ 工具执行期时，其第 1 步 `Request` 已走完 `_finish_request()` 并调用 `dec_lock_ref()`，使缓存其多轮上下文前缀的叶子 `RadixNode` 引用计数归零（`ref_count == 0`）。在这 $300\text{ ms}$ 内，后台低优先级长程序持续解码分配新页撑满 `KVMemoryPool`，触发 `cache.evict()`。由于传统 LRU 对程序优先级一无所知，极易将刚完成第 1 步的 $P_S$ 前缀页作为牺牲者驱逐出树。结果 $P_S$ 在 $300\text{ ms}$ 后返回发起第 2 步时，尽管凭借 PLAS 抢占了高优先级队列，却因前缀缓存命中率归零而被迫全量重算 Prefill，抵消了程序级调度的延迟红利。
   - **代码级修复不变式**：
     1. 在 `RadixNode` 新增 `owner_program_id: str | None` 与 `grace_until: float = 0.0` 字段；
     2. 当活跃会话的某步请求结束、预计仍有后续步骤时，释放硬锁定（`dec_lock_ref` 避免永久死锁显存），但赋予一个短时软保护租约 `grace_until = now + T_grace`（如 $T_{\text{grace}} = 0.5\text{ s}$，与思考题 3 的 $T_{\text{tool}}^*$ 物理阈值吻合）；
     3. 在 `RadixCache.evict(n)` 选择 `ref_count == 0` 的可驱逐叶子节点时，将堆排序键从纯 `last_access` 升级为二元组 `(is_in_grace_and_low_service, last_access)`——优先驱逐已过租约期或属于高累计服务 $a_i$ 长程序的无引用页（或结合 Contiguous Swap 降级至 CPU DRAM），确保“调度优先级”与“缓存留存优先级”同向对齐。

2. **多租户 PLAS Sybil 攻击剖析与双层防御架构**：
   - **破坏机理**：PLAS 依赖单个程序内部真实的累计已获服务时间 $a_i$ 作为剩余工作量的无偏统计代理。恶意租户通过每步伪造新 `program_id`（Sybil 攻击），强行把其长程工作流伪装成持续涌入的 $a = 0$ 短程序流，不仅完全绕过 MLFQ 降级惩罚，还会把 Q0 队列塞满，令诚实租户的真实短 Agent 再次陷入队头阻塞。
   - **双层跨层防御架构**：
     1. **控制面 · 租户级-程序级分层公平队列**（Hierarchical Fair Queuing, HFQ）：在 `Global Process Table` 之上增加经由鉴权不可伪造的 `tenant_id` 层级。**租户之间**执行基于加权公平共享（Weighted Fair Sharing / Deficit Round Robin）或令牌桶速率配额的算力隔离——无论恶意租户伪造多少个 `program_id`，其所有调用消耗的 GPU 服务时间均统一计入该租户的全局配额与赤字计数；仅在**单个租户内部**（或租户未超额的合法突发额度内），再运行 PLAS / ATLAS 优化该租户自身短程序与关键路径的端到端 PCT。
     2. **语义指纹辅助关联**（Prefix Hash Affinity）：对于通过重复粘贴前序历史发起伪造新会话的攻击，路由器可结合 Radix 前缀哈希识别出与同一租户近期会话高度重叠的长前缀请求，在内部继承前序历史的部分累计服务计费，阻断“换壳重置 $a_i$”漏洞。
     3. **执行层 · 硬件空间与显存隔离衔接**：在 [Lecture 18](../lec18-multitenancy/) 中，结合 **LithOS** 的 TPC 空间切片与核函数原子化抢占、以及 **Prism（`kvcached`）** 的租户级弹性显存气球上限，即使恶意租户发起超长 Prefill 突发或显存耗尽攻击，也能在微秒级算力与显存硬边界内被完全隔离，保障高优先级诚实工作流的严格尾延迟 SLO。
