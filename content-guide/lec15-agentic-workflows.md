在单节点引擎通过 PagedAttention（[Lecture 03](../lec03-serving-engines/)）、连续批处理（[Lecture 05](../lec05-batching/)）与分块预填充将单请求吞吐推近硬件边界，且集群前缀路由（[Lecture 14](../lec14-routing-balancing/)）解决多副本静态局部性之后，推理基础设施的上层结构性矛盾全面显现：**传统推理引擎以无状态单次请求作为调度与访存单元，而真实生产中的 Agent 应用是包含条件循环、并行扇出（Fan-out）、同步汇聚（Join）与外部工具停顿（Tool Stalls）的通用程序计算图**。

本精学指南对应 Stanford CS349D Spring 2026 第 15 讲（Mon May 18: *Agentic Workflows*，同步交付 [Milestone 3](../milestone3-chunked-radix/)），从排队论非先知调度证明、DAG 关键路径建模、HBM 算术强度 Roofline 与 PCIe DMA 物理传输第一性原理出发，系统剖析两篇必读引擎论文 **[Autellix](https://arxiv.org/abs/2502.13965)**（UC Berkeley, 2025）与 **[Parrot](https://arxiv.org/abs/2405.19888)**（MSR & SJTU, OSDI 2024），以及塑造上层工作流特征的两篇选读范式论文 **[MetaGPT](https://arxiv.org/abs/2308.00352)** 与 **[DSPy](https://arxiv.org/abs/2310.03714)**，最终落脚到 `CS349D-MiniEngine` Milestone 3 的源码改造路径。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. OS 进程调度 · Autellix</div>
    <p>将通用 Agent Program 提升为一等公民：全局进程表 <code>pt</code> + PLAS/ATLAS 关键路径调度 + 连续 KV 交换，在同延迟下提升吞吐 <strong>4×–15×</strong>。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 编译器数据流 · Parrot</div>
    <p>以 <code>Semantic Variable</code> 穿透窄 API 墙：Semantic Fork 动态分叉、两阶段共享注意力消除 HBM 带宽冗余与跨调用流水线，提速可达 <strong>10×+</strong>。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 多代理负载源 · MetaGPT</div>
    <p>将软件工程 SOP 固化为结构化角色装配线，在底层制造高并发长前缀扇出风暴与刚性 Fork-Join 同步屏障。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 声明式编译源 · DSPy</div>
    <p>用 <code>Signature</code>、参数化 <code>Module</code> 与优化编译器解耦计算图与提示/模型参数，驱动编译器感知服务与批量提示词评测。</p>
  </div>
</div>

---

## 一、抽象错位的数学根源：为什么请求级 FCFS 在 Agent 工作流上雪崩？

在单轮对话服务中，一次 HTTP 请求对应一次完整的 Prefill + Decode，核心 SLO 指标是单请求的 TTFT 与 TPOT。但在 SWE-Agent、ReAct、Tree-of-Thoughts 与多代理协作系统中，单个用户任务是一个动态展开的程序有向无环图 $G_i = (V_i, E_i)$：
- 每个节点 $v \in V_i$ 是一次 LLM 推理调用，消耗 GPU 服务时间 $s(v)$；
- 每条有向边 $(u, v) \in E_i$ 承载数据依赖与外部工具停顿 $d(u, v) \ge 0$（如代码沙箱测试、检索查询或数据库调用）；
- 用户感知的真实延迟不再是孤立单次调用耗时，而是整张程序图的**端到端程序完成时间**（Program Completion Time, PCT）。

当此类工作流落入默认采用请求级先来先服务（FCFS）与无状态 HTTP API 的推理引擎时，抽象错位会同时摧毁**时间维度的排队延迟**与**空间维度的 HBM 访存效率**。

### 1.1 双重队头阻塞与 Join 长尾放大的定量推导

<div class="formula-card">

<div class="box-label">公式推导 · 串行跨步重排税（Program-Level HoL）与并行 Join 阶统计量长尾放大</div>

**1. 串行循环中的跨步反复重排（Program-Level HoL Blocking）**

设系统内有 $M$ 个长程 Agent 程序 $P_{L,1}, \dots, P_{L,M}$（每个需 $K_L$ 步，单步等效 GPU 耗时 $s_L$）与 $1$ 个短 Agent 程序 $P_S$（仅需 $K_S \ll K_L$ 步，单步耗时 $s_S$，相邻两步间存在外部工具停顿 $d_{\text{tool}} > 0$）。在稳态拥塞的请求级 FCFS 队列中：
- **调用级队头阻塞**（Call-Level HoL）：$P_S$ 的单步短调用排在前方超长 Prefill 或长输出请求之后；
- **程序级队头阻塞**（Program-Level HoL）：$P_S$ 完成第 $j$ 步后离开引擎执行工具调用，经过 $d_{\text{tool}}$ 返回提交第 $j+1$ 步时，无状态引擎无法识别其归属，只能将其追加到队列末尾——被迫再次等待全部 $M$ 个长程序当前轮次的请求执行完毕。

在单步串行化下界模型中，$P_S$ 每一步均承受约 $M \cdot s_L$ 的额外排队等待，其端到端程序完成时间膨胀为：

$$\text{PCT}_{\text{FCFS}}(P_S) \approx K_S \cdot \left(M \cdot s_L + s_S\right) + (K_S - 1) d_{\text{tool}}$$

而在能够识别程序累计服务并给予短程序高优先级的调度器下，$P_S$ 仅在首步（或当前步边界）承受至多 $O(s_L)$ 的非抢占残余等待，后续 $K_S - 1$ 步工具返回后直接插队执行：

$$\text{PCT}_{\text{prog}}(P_S) \approx s_{\text{rem}} + K_S \cdot s_S + (K_S - 1) d_{\text{tool}}, \qquad s_{\text{rem}} \in [0, s_L]$$

当 $M = 10, K_S = 2, s_L = 2\text{ s}, s_S = 1\text{ s}$ 时，请求级 FCFS 令 $P_S$ 的纯粹等待税高达 $2 \times 20 = 40\text{ s}$，而程序级调度将其压缩至 $1\text{–}2\text{ s}$，跨步拖尾直接相差一个数量级。

**2. 并行扇出 DAG 中的 Join 长尾放大（Straggler Amplification）**

假设某并行分支型 Agent 在根节点 `plan` 后并发扇出 $k$ 个独立兄弟分支 $b_1, b_2, \dots, b_k$，下游汇总节点 `merge` 必须等待全部 $k$ 个分支完工才能启动：

$$T_{\text{join}} = \max_{j \in \{1, \dots, k\}} T(b_j)$$

若在请求级无感知调度下，各分支完成时间 $T(b_j)$ 近似独立同分布且具有累积分布函数 $F_T(t) = \mathbb{P}(T \le t)$，则最大阶统计量 $T_{\text{join}}$ 的分布函数为：

$$F_{\text{join}}(t) = \mathbb{P}\!\left(\max_{1 \le j \le k} T(b_j) \le t\right) = \prod_{j=1}^{k} \mathbb{P}\!\left(T(b_j) \le t\right) = \big[F_T(t)\big]^k$$

设单次调用的 P99 延迟阈值为 $t_{99}$（即 $F_T(t_{99}) = 0.99$）。那么整组并行扇出在 Join 处超过 $t_{99}$ 的违约概率急剧放大为：

$$\mathbb{P}(T_{\text{join}} > t_{99}) = 1 - (0.99)^k \approx k \cdot 0.01$$

当 $k = 8$ 时违约概率升至 $7.7\%$；当 $k = 16$ 时高达 $14.9\%$。反过来，若要求端到端 Join 延迟维持 P99 达标（$F_{\text{join}}(t^*) = 0.99$），则每个独立分支必须达到的尾部标准被强行收紧为：

$$F_T(t^*) = (0.99)^{1/k} \approx 1 - \frac{0.01}{k}$$

对于 $k = 16$ 的并行代码采样或树搜索，单次调用必须死守 **P99.94** 延迟线——只要 $k$ 个兄弟请求中任意 $1$ 个被误排至长任务队尾或遭遇缓存失配，其余 $k-1$ 个已完成分支全部白白空等。

</div>

### 1.2 交互模拟：请求级 FCFS vs. Autellix 程序级调度

在下方交互面板中切换 **传统 FCFS (vLLM)** 与 **Autellix 程序级调度** 两种模式，重点观察三个指标的变化规律：
1. 短 Agent（2 步）端到端完成时间从 `26.0 s` 骤降至 `4.2 s`（缩短 **6.2×**），说明跨步重排税被彻底消除；
2. 长 Agent（12 步）端到端完成时间仅从 `28.0 s` 微增至 `28.5 s`（代价不足 `2%`），因为短程序消耗的总 GPU 算力微乎其微；
3. 混合负载的平均程序完成时间（Avg PCT）从 `27.0 s` 降至 `16.3 s`（下降 **40%**），呈现出近乎帕累托占优的系统收益。

<div data-widget="cs349d-agent-sched"></div>

### 1.3 击穿抽象墙的两条正交技术路线

请求级无状态接口（`"text in, text out"`）同时割裂了**控制面的程序进度感知**与**数据面的跨调用张量依赖**。本讲两篇必读论文分别从操作系统与编译器两个维度正面破解这堵墙：

| 对比维度 | 传统单请求引擎（vLLM / SGLang 默认） | Autellix（OS 进程抽象） | Parrot（编译器数据流抽象） |
| :--- | :--- | :--- | :--- |
| **一等调度对象** | 孤立单次 HTTP 请求 | 整个 **Agent Program**（会话级进程） | 应用级 **Semantic Variable DAG** |
| **拓扑可见性** | 无（Black-box） | **非先知**（Non-Clairvoyant），运行时通过 `pt` 动态观测 | **显式暴露**输入/输出变量依赖图 |
| **应用代码改造成本** | 零改造，标准 Chat API | 极轻量拦截（传递 `program_id` / `parent_call_id`），兼容任意 Python 控制流 | 需在 Prompt 模板中标注 `Semantic Variable` |
| **时间调度机制** | 请求级 FCFS | PLAS（单线程 MLFQ）与 ATLAS（DAG 关键路径对齐） | 性能目标导向调度（SLO 传播与分支对齐） |
| **空间访存与传输** | 单请求 PagedAttention（仅显存容量去重） | 有状态亲和路由 + 批量连续 KV Swap（降 PCIe 延迟 3×–7×） | Semantic Fork 零拷贝 + 两阶段共享注意力（HBM 带宽去重）+ 服务端流水线 |

---

## 二、Autellix 深度解析：OS 进程表、重尾排队最优性与硬件级优化（必读 1）

**文献出处**：Michael Luo, Xiaoxiang Shi, Colin Cai, Tianjun Zhang, Justin Wong 等（UC Berkeley），*Autellix: An Efficient Serving Engine for LLM Agents as General Programs*，[`arXiv:2502.13965`](https://arxiv.org/abs/2502.13965)（2025）。

### 2.1 系统架构：轻量有状态拦截与全局进程表（`pt`）

真实生产中的 Agent（如 SWE-Agent 根据单元测试报错决定继续修补还是回滚）包含高度动态的 Python 控制流、第三方工具调用与不可预知的循环终止条件，强迫开发者用静态图 DSL 重写应用极不现实。Autellix 采用操作系统内核管理进程的经典思路：

1. **轻量级有状态拦截层**（Stateful Interception）：开发者沿用标准异步客户端，仅在会话初始化时携带程序标识 `program_id` 及父子因果边标识 `parent_call_id`。拦截层自动捕获每次 LLM 调用的提交、执行与返回事件，无需修改应用逻辑。
2. **全局进程表**（Global Process Table, `pt`）：类似于 OS 内核的进程控制块（PCB）数组，`pt` 在控制面为每个活跃程序维护四类实时元数据：
   - **累计已获服务时间** $a_i$：该程序历史已完成及在途 LLM 调用累计消耗的 GPU 计算时间（驱动单线程 PLAS）；
   - **调用依赖图与关键路径进度** $A_{\text{crit}}$：记录并行调用的父子边关系，实时计算关键路径累计服务（驱动多线程 ATLAS）；
   - **累计排队等待时长** $w_i$：用于触发反饥饿老化提升（Anti-Starvation Aging）；
   - **KV 缓存副本亲和映射**：记录该程序历史多轮前缀 KV Cache 驻留的推理副本 ID，驱动有状态局部性路由。

### 2.2 完整数学证明：为什么非先知 PLAS（LAS）在重尾负载下逼近理论最优 SRPT？

在排队论中，如果预知每个作业的总 GPU 服务时间 $S_i$，最小化平均完成时间的理论最优策略是 **SRPT**（Shortest Remaining Processing Time）。然而 Agent 程序下一步是否触发重试、将生成多少 Token 取决于运行时外部工具反馈，引擎必然是**非先知的**（Non-Clairvoyant）——调度器只能观测到程序 $i$ 截至目前已经消耗的累计服务时间 $a_i$。

Autellix 的 **PLAS**（Program-Level Attained Service）将单线程程序按累计服务时间 $a_i$ 映射进**多级反馈队列**（MLFQ），始终优先调度 $a_i$ 最小的程序。这一策略看似简单，其背后有严格的排队论定理支撑。

<div class="formula-card">

<div class="box-label">公式推导 · 递减失效率（DFR）下条件期望剩余服务时间的单调性证明</div>

设单程序总 GPU 服务时间 $S > 0$ 为连续随机变量，累积分布函数为 $F(x) = \mathbb{P}(S \le x)$，概率密度函数为 $f(x) = F'(x)$，定义**生存函数**（Survival Function）与**失效率**（Hazard Rate / Completion Rate）分别为：

$$R(x) = 1 - F(x) = \mathbb{P}(S > x), \qquad h(x) = \frac{f(x)}{1 - F(x)} = -\frac{R'(x)}{R(x)} = -\frac{d}{dx}\ln R(x)$$

**Step 1：由失效率积分恢复条件生存概率**

对 $-\frac{d}{du}\ln R(u) = h(u)$ 在区间 $[a, a+t]$（其中 $a \ge 0,\; t \ge 0$）上定积分：

$$-\big(\ln R(a+t) - \ln R(a)\big) = \int_{a}^{a+t} h(u)\,du \implies \frac{R(a+t)}{R(a)} = \exp\!\left(-\int_{a}^{a+t} h(u)\,du\right)$$

由条件概率定义，在程序已消耗服务 $a$ 且尚未结束（$S > a$）的条件下，其剩余服务时间超过 $t$ 的概率恰好等于上式：

$$\mathbb{P}(S - a > t \mid S > a) = \frac{\mathbb{P}(S > a + t)}{\mathbb{P}(S > a)} = \frac{R(a+t)}{R(a)} = \exp\!\left(-\int_{a}^{a+t} h(u)\,du\right)$$

**Step 2：非负随机变量的尾部积分恒等式**

对任意非负随机变量 $Y \ge 0$，利用指示函数与 Fubini 积分交换次序，有 $\mathbb{E}[Y] = \mathbb{E}\!\left[\int_0^{\infty} \mathbb{I}(Y > t)\,dt\right] = \int_0^{\infty} \mathbb{P}(Y > t)\,dt$。代入条件剩余服务时间 $Y = (S - a) \mid (S > a)$，得到精确闭式表达式：

$$\mathbb{E}[S - a \mid S > a] = \int_{0}^{\infty} \frac{R(a+t)}{R(a)}\,dt = \int_{0}^{\infty} \exp\!\left(-\int_{a}^{a+t} h(u)\,du\right) dt$$

**Step 3：代入重尾分布的 DFR 性质**

生产级 Agent 工作负载（混合了 1–2 步简单检索/工具查询与数十步复杂代码修复/树搜索规划）的服务时间服从典型的**重尾分布**（如 Pareto、超指数或形状参数 $k < 1$ 的 Weibull 分布），满足 **DFR**（Decreasing Failure Rate，递减失效率）性质：即 $h(u)$ 随 $u$ 严格单调递减——程序运行得越久，下一瞬结束的概率反而越低。

取任意两个已获服务时间 $0 \le a_1 < a_2$。对任意 $t > 0$ 与 $v \in [0, t]$，因 $a_1 + v < a_2 + v$ 且 $h$ 严格递减，有 $h(a_1 + v) > h(a_2 + v)$。两边对 $v$ 从 $0$ 到 $t$ 积分：

$$\int_{a_1}^{a_1 + t} h(u)\,du > \int_{a_2}^{a_2 + t} h(u)\,du \implies \exp\!\left(-\int_{a_1}^{a_1 + t} h(u)\,du\right) < \exp\!\left(-\int_{a_2}^{a_2 + t} h(u)\,du\right)$$

对 $t \in (0, \infty)$ 积分保持严格不等号，证毕：

$$a_1 < a_2 \implies \mathbb{E}[S - a_1 \mid S > a_1] < \mathbb{E}[S - a_2 \mid S > a_2]$$

**Step 4：典型分布显式校验（为什么 DFR 是必要前提？）**

- **重尾 Pareto 分布（DFR）**：设 $R(x) = (x_m / x)^{\alpha}$（$x \ge x_m > 0,\; \alpha > 1$），则 $h(x) = \frac{\alpha}{x}$ 严格递减。代入尾部积分得：

$$\mathbb{E}[S - a \mid S > a] = \int_{0}^{\infty} \left(\frac{a}{a + t}\right)^{\alpha} dt = \frac{a}{\alpha - 1}$$

  期望剩余时间严格正比于已获服务 $a$！因此按最小 $a_i$ 排序的 **PLAS（即程序级 LAS）在期望意义下严格等价于 SRPT**，在所有非先知策略中最小化 $\text{Avg PCT}$。
- **指数分布（无记忆边界）**：$h(x) \equiv \lambda$ 为常数，$\mathbb{E}[S - a \mid S > a] = 1/\lambda$ 与 $a$ 无关，LAS 不优于 FCFS。
- **均匀/轻尾分布（IFR，递增失效率）**：例如固定步数与固定长度的离线批处理任务，$h(x)$ 单调递增，反而是已执行最久的程序最接近完工；此时 LAS 退化为处理器共享（Processor Sharing），平均完成时间劣于 FCFS。

</div>

**反饥饿老化保护**（Anti-Starvation）：在持续涌入的新短程序洪峰下，纯 LAS 会令累计服务 $a_i$ 较大的超长程 Agent 长期得不到调度。Autellix 在 `pt` 中持续追踪每个程序的排队等待时长 $w_i$，当等待-服务比 $w_i / \max(a_i, \epsilon)$（或等待时长）越过预设阈值时自动将其提升至高优先级队列，为长程序提供确定性进度下界。

### 2.3 从单线程到并行 DAG：ATLAS 关键路径调度

面对并行展开多条推理路径或并发工具调用的分布式/多线程 Agent DAG $G = (V, E)$，直接套用单线程 PLAS 会陷入两难病态：
- **病态 1（总服务求和过度惩罚并行度）**：把整张 DAG 所有节点的 GPU 耗时直接求和 $\sum_{v \in V} s(v)$ 作为优先级键值，会使一个 2 步深、8 路并发的宽 DAG 计费膨胀为单线程程序的 8 倍，惨遭 MLFQ 降级；
- **病态 2（各线程独立按 $a=0$ 计费引发 Join 失步）**：若每个子线程独立计费，非关键短分支可能抢跑并挤占算力，而决定 `merge` 汇聚时刻的最长瓶颈分支却被遗留在队尾，放大 $T_{\text{join}}$ 尾延迟。

Autellix 的 **ATLAS**（Adaptive Thread-Level Attained Service）利用 `pt` 记录的父子调用边，为 DAG 中每个节点 $v \in V$ 递归维护**关键路径累计服务时间**：

$$A_{\text{crit}}(v) = s(v) + \max_{u \in \text{pred}(v)} A_{\text{crit}}(u)$$

其中 $s(v)$ 为调用 $v$ 的 GPU 执行时间，$\text{pred}(v)$ 为其已完成的前驱父调用集合（入口节点的前驱最大值为 $0$）。在调度决策时刻，ATLAS 以程序当前观测到的关键路径进度作为同一 DAG 活跃分支的对齐优先级键值（并结合集群实时负载动态调节），同时兑现两项核心收益：
1. **并行不加罚**：从同一父节点并发扇出的 $k$ 个兄弟分支共享相同的 $\max_{u} A_{\text{crit}}(u)$，合法并发度不再招致优先级惩罚；
2. **压缩 Join 关键链尾延迟**：同一 DAG 的活跃线程沿关键路径保持对齐推进，避免部分枝叶分支无意义抢跑而把瓶颈分支拖入队列深处。

### 2.4 硬件级系统协同：状态亲和路由、连续 KV 交换内核与多步调度

如果程序级抢占脱离了显存层次结构与 PCIe 总线的物理现实，频繁驱逐或跨副本迁移带来的 Prefill 重算与换页开销将反噬调度收益。Autellix 为此构建了三项硬核底层机制：

#### （1）数据局部性感知的负载均衡（Stateful Affinity vs. Load Balancing）

多轮 Agent 调用往往携带数千至上万 Token 的历史对话与工具返回前缀。Autellix 路由器查询 `pt` 中记录的 KV 驻留副本表：
- 对**长前缀、有状态**（Stateful）的后续调用，优先通过亲和规则固定路由（Pin）回原副本以复用历史 KV Cache（前提是该副本排队延迟未突破过载阈值）；
- 对**无状态或短前缀**的新程序入口调用，自由分散至当前最空闲的副本执行算力均衡。
这一机制与 [Lecture 14](../lec14-routing-balancing/) 的 Preble 形成直接呼应：前者围绕“程序会话状态表 `pt`”做动态亲和绑定，后者围绕“全局前缀树 E2 代价函数”做热点前缀复制与分流。

#### （2）批量连续 KV 交换内核（Contiguous Batch-Gathered Swap Kernel）

当高优先级短程序抢占显存、迫使低优先级长程序将 KV Cache 从 GPU HBM 换出（Swap Out）至主机 CPU DRAM 时，PagedAttention 的离散物理块（如每块 16 Token，体积仅数百 KB）暴露出严重的 PCIe 碎片化税。逐块调用 `cudaMemcpyAsync` 时，每块都要承担主机端 CUDA 驱动发射/描述符同步延迟 $t_{\text{launch}}$，且小粒度传输无法打满 PCIe 事务层包（TLP）有效载荷，实测带宽常跌至物理峰值的 $20\%$ 以下。

<div class="formula-card">

<div class="box-label">公式推导 · 离散逐块 Swap vs. Autellix 连续聚集（Gather + Bulk DMA）延迟对比</div>

设待换出的低优先级程序 KV Cache 总字节数为 $V_{\text{kv}}$，切分为 $N_{\text{blk}}$ 个离散物理页块。设单次 `cudaMemcpyAsync` 固定发射开销为 $t_{\text{launch}}$，小块碎片化 PCIe 有效带宽为 $BW_{\text{frag}}$，大块连续 PCIe DMA 有效带宽为 $BW_{\text{bulk}}$，GPU 片内 HBM 带宽为 $BW_{\text{HBM}}$。

- **传统逐块异步拷贝**（vLLM 默认路径）：

$$T_{\text{frag}} = N_{\text{blk}} \cdot t_{\text{launch}} + \frac{V_{\text{kv}}}{BW_{\text{frag}}}$$

- **Autellix Contiguous Swap**：先启动单次高并发 GPU CUDA Kernel，以 $BW_{\text{HBM}} \approx 3{,}000\text{ GB/s}$ 将 $N_{\text{blk}}$ 个离散块读出并紧致写入（Gather，共 $2 V_{\text{kv}}$ 字节 HBM 读写）到一块连续的 GPU 暂存缓冲，再发起**单次大粒度异步 DMA** 跨越 PCIe 总线（换入时逆向 Bulk DMA + GPU Scatter 回离散页池）：

$$T_{\text{contig}} = \underbrace{\frac{2 V_{\text{kv}}}{BW_{\text{HBM}}}}_{\text{GPU 片内 Gather}} + \underbrace{t_{\text{launch}} + \frac{V_{\text{kv}}}{BW_{\text{bulk}}}}_{\text{单次连续 PCIe DMA}}$$

由于 $BW_{\text{HBM}}$ 比 PCIe Gen5 x16 带宽（约 $50\text{ GB/s}$）高出约 **$60\times$**，片内 Gather 耗时几乎可以忽略（仅占总耗时约 $3\%$），却彻底消灭了 $(N_{\text{blk}} - 1) \cdot t_{\text{launch}}$ 的主机驱动发射税并将 PCIe 带宽恢复至 $BW_{\text{bulk}}$，实测端到端 Swap 延迟降低 **3×–7×**。

</div>

#### （3）多步调度与显存适度超配（Multi-Step Scheduling & Overprovisioning）

每生成 1 个 Token 就执行一次全局优先级重排与显存抢占，既消耗 CPU 控制面周期，又会因瞬时批大小抖动触发乒乓换页（Swap Thrashing）。Autellix 将调度器周期放宽至每 $N$ 个 Decode 步运行一次，并在 GPU KV 池中保留适度缓冲冗余，平滑吸收新到达与刚退出的短程序，大幅降低 Swap 触发频率。

### 2.5 实证表现与适用边界

- **端到端收益**：在 Llama-3 系列等多种开源 LLM 及覆盖单线程 ReAct、多线程规划与代码修复的 Agent 基准上，Autellix 在维持相同端到端 PCT 延迟 SLO 的前提下，相比 vLLM 等 SOTA 引擎取得 **4×–15× 的程序吞吐量提升**。
- **工程边界**：（1）在步长高度均一（IFR 分布）的批处理任务上，LAS 的统计优势消失；（2）极高抢占压力下需谨慎标定 MLFQ 时间片量子与 Swap 阈值；（3）若存在恶意多租户通过不断重置 `program_id` 逃避累计服务计费（Sybil 攻击），必须与租户级配额隔离（见 [Lecture 18](../lec18-multitenancy/)）联合治理。

---

## 三、Parrot 深度解析：Semantic Variable、数据流编译与两阶段共享注意力（必读 2）

**文献出处**：Chaofan Lin, Zhenhua Han, Chengruidong Zhang, Yuqing Yang, Fan Yang 等（Microsoft Research & 上海交通大学），*Parrot: Efficient Serving of LLM-based Applications with Semantic Variable*，[`arXiv:2405.19888`](https://arxiv.org/abs/2405.19888)（**USENIX OSDI 2024**）。

### 3.1 从孤立文本请求到 Semantic Variable 数据流图

Autellix 在**黑盒非先知**假设下把 OS 调度做到极致；**Parrot** 则直接打开应用层与推理引擎之间的信息黑盒。在传统公共 LLM API 下，客户端编排的多步管道被切碎为孤立的纯文本 HTTP 请求，引发三大损失：
1. **跨请求共享上下文不透明**：32 个子任务各自携带同一份 8K Token 规范文档，引擎收到的只是 32 段扁平字符串；
2. **客户端阻塞往返 RTT 气泡**：下游请求 B 必须等待上游请求 A 解码完毕并传回客户端，由客户端拼接字符串后再发回服务端重做 Prefill；
3. **端到端性能目标不可见**：服务端无法区分“交互式关键路径任务”与“离线高吞吐 Map 批任务”。

Parrot 引入统一抽象 **语义变量**（Semantic Variable）：开发者在 Prompt 模板中将共享输入片段和待生成的输出槽位显式声明为 `Semantic Variable`（语义上等价于异步计算图中的 `Future` 或张量句柄）。当下游 Prompt 引用上游的 Output Semantic Variable 时，客户端无需阻塞等待，直接异步批量提交所有含变量引用的请求；Parrot 服务端执行经典编译器的**定义-使用链（Def-Use Chain）数据流分析**，自动重建完整的应用级 **Dataflow DAG**，进而解锁四项跨请求协同优化：

1. **语义分叉**（Semantic Fork / Context Forking）：不仅静态系统提示词，连上游节点**动态生成**的 Output Semantic Variable 被 $N$ 个下游分支消费时，也只保留一份只读 KV Cache 并以零拷贝（Copy-on-Write 语义）分叉给全部分支，彻底消除重复 Prefill 与重复显存占用；
2. **DAG 融合与跨调用流水线**（DAG Fusion & Cross-Call Pipelining）：生产者节点生成 Output Semantic Variable 后在服务端原地注入下游槽位并直接触发执行，消灭 `Server -> Client -> Server` 网络 RTT 与重编码气泡；对可流式消费的依赖边提前启动下游算子；
3. **性能目标导向调度与共置放置**（Performance-Oriented Scheduling & Co-location）：将应用声明的 SLO 目标（低延迟 vs. 高吞吐）沿 DAG 向下传播；在多副本集群中将共享同一 Semantic Variable 或存在强前后依赖的节点共置到同一 GPU，避免跨机搬运 KV；
4. **两阶段共享注意力**（Two-Phase Shared Attention）：将显存容量去重进一步升级为 **HBM 访存带宽去重**。

### 3.2 第一性原理推导：为什么 PagedAttention 显存去重还不够？

<div class="intuition-box">

<div class="box-label">硬件核心洞察 · 显存容量去重 $\neq$ HBM 带宽去重</div>

PagedAttention 与 RadixAttention（[Lecture 03](../lec03-serving-engines/)、[Lecture 08](../lec08-sglang-guest/)）通过让多个请求的页表指向同一组物理 KV 页，解决了 **HBM 容量**冗余；但在标准 Decode Attention 内核中，每个请求仍独立启动一次向量-矩阵乘（GEMV）遍历其完整 KV 序列——这意味着同一份物理共享前缀被从 HBM 重复搬入 SRAM 高达 $B$ 遍！在 Decode 阶段被 HBM 带宽死死卡住的物理现实下，**带宽冗余直接等同于延迟放大**。

</div>

<div class="formula-card">

<div class="box-label">公式推导 · 两阶段共享注意力的 HBM 流量压缩、Roofline 算术强度跃迁与 Online Softmax 归约</div>

考虑 $B$ 个并发解码分支共享长度为 $L_p$ 的前置上下文（如架构文档或检索段落），各自拥有长度为 $L_s$ 的私有后缀。设模型有 $L$ 层，采用 GQA（$H_q$ 个 Query 头、$H_{\text{kv}}$ 个 KV 头，分组比 $g = H_q / H_{\text{kv}}$，单头维度 $d_h$），KV 精度为每元素 $b_{\text{kv}}$ 字节（FP16/BF16 取 $b_{\text{kv}} = 2$）。

**Step 1：单 Token 全层 KV 体积与常规 PagedAttention 带宽开销**

每层每 Token 需存储 $K$ 和 $V$ 两个张量，共 $2 H_{\text{kv}} d_h b_{\text{kv}}$ 字节；跨越 $L$ 层：

$$S_{\text{kv}} = 2 L H_{\text{kv}} d_h b_{\text{kv}}$$

常规 PagedAttention 在单步 Decode 中为 $B$ 个分支各自扫描完整 $L_p + L_s$ 个 Token，总 HBM 读取量与单 KV 头组算术强度（忽略极小的 Query 访存）为：

$$\text{Bytes}_{\text{naive}} = B \cdot (L_p + L_s) \cdot S_{\text{kv}}$$

对单个 KV 头及任意 $1$ 个 Token 的 $(K, V)$ 向量，读取字节数为 $2 d_h b_{\text{kv}}$，而对应 $g$ 个 Query 头执行的 $Q K^\top$ 与 $P V$ 两次乘加共产生 $g \cdot 2 \cdot (2 d_h) = 4 g d_h$ 次 FLOPs，故常规 Decode 算术强度被锁死在：

$$\text{AI}_{\text{naive}} = \frac{4 g d_h}{2 d_h b_{\text{kv}}} = \frac{2 g}{b_{\text{kv}}} \quad \xrightarrow{\text{FP16 } (b_{\text{kv}} = 2)} \quad \text{AI}_{\text{naive}} = g\text{ FLOPs/Byte}$$

以 H100 SXM（BF16 峰值 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$，Roofline 拐点 $I^*_{\text{hw}} \approx 295\text{ FLOPs/Byte}$）为例，即便 GQA 分组比 $g = 4$，常规 Decode 的 Tensor Core 利用率仍低至 $4 / 295 \approx 1.36\%$，深陷 Memory-Bound 泥潭。

**Step 2：Parrot 两阶段共享注意力与算术强度 $B$ 倍跃迁**

利用 Semantic Variable 暴露的共享前缀边界，Parrot 将单步 Decode Attention 拆分为两阶段：

1. **Phase 1（共享前缀 GEMM 化合并读取）**：将 $B$ 个分支的当前步 Query 向量聚合成紧凑矩阵 $Q_{\text{shared}} \in \mathbb{R}^{B \times d_h}$（单头视角），与长度为 $L_p$ 的共享前缀 KV 执行矩阵-矩阵乘（GEMM）。**共享前缀 $L_p$ 只需从 HBM 读取一次**，供全部 $B$ 个分支复用！共享阶段算术强度瞬间乘以 $B$ 倍：

$$\text{AI}_{\text{shared}} = \frac{4 B g d_h}{2 d_h b_{\text{kv}}} = \frac{2 B g}{b_{\text{kv}}} \quad \xrightarrow{\text{FP16 } (b_{\text{kv}} = 2)} \quad \text{AI}_{\text{shared}} = B \cdot g\text{ FLOPs/Byte}$$

当 $B = 64, g = 4$ 时，$\text{AI}_{\text{shared}} = 256\text{ FLOPs/Byte}$，一举跨近 H100 SXM 屋顶线拐点，充分释放 Tensor Core 算力。

2. **Phase 2（私有后缀独立读取 + Online Softmax 精确归约）**：各分支独立读取长度为 $L_s$ 的私有 KV。对任意分支 $b$，设 Phase 1（共享段 $j \in \mathcal{S}$）与 Phase 2（私有段 $j \in \mathcal{P}$）分别计算局部注意力统计量（其中 $s_j = q^\top k_j / \sqrt{d_h}$）：

$$m_c = \max_{j \in c} s_j, \qquad \ell_c = \sum_{j \in c} e^{s_j - m_c}, \qquad O_c = \frac{1}{\ell_c} \sum_{j \in c} e^{s_j - m_c} v_j, \qquad c \in \{\mathcal{S}, \mathcal{P}\}$$

为验证两段合并与全序列单次 Softmax 代数等价，令全局最大值 $m_{\text{new}} = \max(m_{\mathcal{S}}, m_{\mathcal{P}})$。将全序列指数和拆为两段并提取各自局部缩放因子 $e^{m_c - m_{\text{new}}} \le 1$（保证无上溢）：

$$\ell_{\text{new}} = \sum_{j \in \mathcal{S} \cup \mathcal{P}} e^{s_j - m_{\text{new}}} = e^{m_{\mathcal{S}} - m_{\text{new}}}\underbrace{\sum_{j \in \mathcal{S}} e^{s_j - m_{\mathcal{S}}}}_{\ell_{\mathcal{S}}} + e^{m_{\mathcal{P}} - m_{\text{new}}}\underbrace{\sum_{j \in \mathcal{P}} e^{s_j - m_{\mathcal{P}}}}_{\ell_{\mathcal{P}}}$$

同理对加权值向量分子展开，直接得到精确归约公式（与 FlashAttention / FlashInfer Cascade Attention 一致，见 [Lecture 10](../lec10-efficient-attention/)）：

$$O_{\text{final}} = \frac{\sum_{j \in \mathcal{S} \cup \mathcal{P}} e^{s_j - m_{\text{new}}} v_j}{\ell_{\text{new}}} = \frac{e^{m_{\mathcal{S}} - m_{\text{new}}} \ell_{\mathcal{S}} \cdot O_{\mathcal{S}} + e^{m_{\mathcal{P}} - m_{\text{new}}} \ell_{\mathcal{P}} \cdot O_{\mathcal{P}}}{\ell_{\text{new}}}$$

**Step 3：总 HBM 带宽缩减比与物理渐近区间**

合并两阶段访存量，单步 Decode 总 HBM 流量与带宽加速比为：

$$\text{Bytes}_{\text{two-phase}} = (L_p + B \cdot L_s) \cdot S_{\text{kv}}, \qquad \text{Speedup}_{\text{BW}} = \frac{B(L_p + L_s)}{L_p + B L_s} = \frac{1 + L_s / L_p}{\frac{1}{B} + L_s / L_p}$$

观察两个物理渐近区：
- **长共享前缀主导区**（$L_s / L_p \ll 1/B$）：私有后缀访存可忽略，$\text{Speedup}_{\text{BW}} \to B$，带宽收益随并发分支数线性扩张；
- **私有后缀渐显区**（$L_s / L_p \gg 1/B$）：私有段成为新的带宽地板，$\text{Speedup}_{\text{BW}} \to 1 + L_p / L_s$（例如 $L_p = 8{,}192,\; L_s = 256,\; B = 32$ 时，$\text{Speedup}_{\text{BW}} = \frac{32 \times 8{,}448}{8{,}192 + 8{,}192} = \mathbf{16.5\times}$）。

</div>

### 3.3 全景架构对照图：请求级 FCFS vs. Autellix vs. Parrot

```text
[1] 传统请求级 FCFS (vLLM 默认) —— 程序归属与数据流拓扑完全丢失:
  Waiting Queue: [Long_A_s1] -> [Long_B_s1] -> [Short_S_s1] -> [Long_A_s2] -> [Short_S_s2 (工具返回被打回队尾!)]
  并行 DAG:      branch_1 ──(早完工, 挂起空等)────────────────────────────┐
                 branch_2 ──(被 Long 阻塞)──► [局部尾延迟拖垮整个 Join!] ──► merge
  Decode 访存:   B 个分支各自从 HBM 重复读取 L_p 共享前缀 ──► 带宽浪费 B 倍, AI 锁死在 g FLOPs/Byte

[2] Autellix (OS 进程调度视角: Global Process Table + PLAS / ATLAS):
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Global Process Table (pt): {prog_id, attained_svc a_i, pred_edges, kv}  │
  └──────────┬──────────────────────────────────────┬───────────────────────┘
             ▼ (PLAS: 单线程 MLFQ, 最小 a_i 优先)      ▼ (ATLAS: DAG 关键路径对齐)
  Q0 (a=0..2s):  [Short_S_s1] ─(工具返回)─► [Short_S_s2] ──► 极速完工!
  Q1 (a=2..8s):  [DAG critical branches: A_crit 同步对齐推进] ──► 消除 Join 长尾
  Q2 (a>8s):     [Long_A / Long_B 后台填满剩余批容量 + 防饥饿老化]
  ──► 底层协同: 有状态长前缀 Pin 回原副本; 抢占时 GPU Gather + Bulk DMA 压低 Swap 延迟 3×–7×

[3] Parrot (编译器数据流视角: Semantic Variable + Two-Phase Attention):
  Prompt 标注: prefix_doc = SemanticVar(input), draft = SemanticVar(output)
       │ (客户端异步批量提交变量依赖图, 消除同步等待 RTT)
       ▼
  Server DAG ──► Semantic Fork (静态与动态 Output 变量零拷贝共享 KV)
             ──► Two-Phase Attention: [Q_1..Q_B] 合并 GEMM 仅读一次 L_p + Online Softmax 合并 L_s
             ──► DAG Fusion & Pipelining (服务端原地注入输出, 按应用 SLO 共置放置)
```

### 3.4 实证表现与 Autellix / Parrot 互补边界

Parrot 在多代理辩论协作、长文档 Map-Reduce 摘要与复杂链式推理上，取得最高达**一个数量级**（10×+）的延迟降低或吞吐提升。把两篇必读论文放在一起审视，它们构成完美的**互补闭环**而非互相替代：
- **Parrot 擅长“显式静态/半静态数据流”**：只要应用通过 `Semantic Variable` 声明共享与依赖关系，就能在计算核层实现 $B\times$ HBM 带宽压缩与服务端零 RTT 流水线；但在循环步数和分支结构完全由外部 Python 解释器动态决定的通用黑盒 Agent 上，静态建图覆盖面受限。
- **Autellix 擅长“任意动态控制流调度”**：无需重写 DSL，仅凭会话级进程表即可在重尾负载下逼近 SRPT 理论最优并消除 Join 长尾；但它无法提前洞察未提交的下游依赖边来做前瞻性算子融合。
- **现代生产收敛形态**：在控制面运行 Autellix 式的程序感知优先级调度与有状态亲和路由，在数据面以 Parrot 式的共享变量/前缀树驱动 FlashInfer Cascade Attention（两阶段共享注意力内核），实现“调度无阻塞 + 访存无冗余”的双重最优。

---

## 四、上层 Agentic 编程范式选读：MetaGPT 与 DSPy 的底层负载画像

Lecture 15 的两篇选读论文分别站在**多代理工程协作**与**声明式流水线编译**的高层视角，解释了为何现代 AI 应用必然演化出“重度前缀共享 + 刚性 Fork-Join + 批量编译评估”的极端推理负载特征。

### 4.1 MetaGPT：SOP 驱动的多代理装配线（选读 1）

**文献出处**：Sirui Hong, Mingchen Zhuge, Jiaqi Chen, Xiawu Zheng, Yuheng Cheng 等，*MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework*，[`arXiv:2308.00352`](https://arxiv.org/abs/2308.00352)（2023）。

#### 核心机制
早期基于自由自然语言对话的多智能体系统在复杂软件工程任务中极易陷入**级联幻觉**（Cascading Hallucinations）——上游角色一句含糊的自然语言表述经多轮闲聊传递后被不断扭曲放大，导致最终产出代码无法编译运行。MetaGPT 将人类软件工程团队的**标准化作业流程**（Standardized Operating Procedures, SOPs）显式编码为元编程框架：
1. **装配线角色分工**（Assembly Line Paradigm）：划分严格职责边界——产品经理（Product Manager）$\to$ 架构师（Architect）$\to$ 项目经理（Project Manager）$\to$ 工程师（Engineer）$\to$ QA 测试工程师；
2. **结构化中间产物与交叉验证**：禁止无约束自由对话，强制各角色输出标准化契约产物——PRD、用户故事、系统设计图、文件目录树、API 数据结构定义、模块化代码文件与单元测试报告，下游角色严格依据上游结构化产物执行验证与开发。

#### 对推理基础设施的系统含义
- **长共享前缀扇出风暴**（Fan-Out Prefix Bursts）：进入并行编码阶段后，多个工程师角色并发生成不同模块代码，但几乎共享同一份长达数千 Token 的全局 PRD、架构图与接口规范前缀——这正是 **Parrot Semantic Fork + 两阶段共享注意力**及 [Lecture 14](../lec14-routing-balancing/) **Preble 前缀路由**收益最大的黄金负载。
- **刚性 Fork-Join 同步屏障**（Synchronization Barriers）：所有并行开发子模块必须全部通过单元测试后才能汇聚进入集成 QA。任意 1 个工程师分支在请求级 FCFS 队列中遭遇长尾阻塞，都会拖垮整条装配线——直接呼唤 **Autellix ATLAS** 的关键路径对齐调度。

### 4.2 DSPy：声明式 LM 流水线与自优化编译（选读 2）

**文献出处**：Omar Khattab, Arnav Singhvi, Paridhi Maheshwari, Zhiyuan Zhang, Keshav Santhanam 等（Stanford NLP），*DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines*，[`arXiv:2310.03714`](https://arxiv.org/abs/2310.03714)（2023）。

#### 核心机制与实证突破
传统 LM 流水线依赖开发者试错手写脆弱的硬编码 Prompt 字符串，模型一换版本整套提示词便全线失效。DSPy 引入类 PyTorch 的**声明式文本变换计算图**（Declarative Computational Graph）：
1. **签名**（`Signature`）：以简洁输入输出语义契约（如 `"context, question -> answer"`）声明“做什么”，彻底解耦任务意图与提示词格式；
2. **参数化模块**（Parameterized `Module`）：封装 `dspy.Predict`、`dspy.ChainOfThought`、`dspy.ReAct`、`dspy.Retrieve` 等可复用推理原语，内部持有可学习的提示参数（指令文本、Few-Shot 示范样例或模型权重）；
3. **编译器 / 优化器**（Compiler / Teleprompter）：给定端到端评估指标（Metric）与少量训练/验证样本，编译器自动追踪正确推理轨迹以自举示范样例（Bootstrap Few-Shot）、搜索提示或蒸馏微调权重，端到端最大化目标指标。

**论文实证数据**：在数学应用题、多跳检索问答（Multi-Hop RAG）与 Agent 控制循环基准上，仅数行 DSPy 代码在几分钟编译内即可令 GPT-3.5 与 `llama2-13b-chat` 分别超越标准 Few-Shot 提示超过 **25%** 与 **65%**，超越专家手写示范链最高 **5%–46%** 与 **16%–40%**；经编译优化的 **770M 参数 T5** 与 **13B 开源模型**甚至可匹敌依赖专家提示词链的闭源 GPT-3.5 系统。

#### 对推理基础设施的系统含义
- **编译器感知的端到端服务协同**（Compiler-Aware Serving）：DSPy 首次将“逻辑流水线 DAG”与“具体模型/示范参数”彻底解耦——**Parrot** 可直接充当 DSPy 图的运行时数据流引擎，而 [Lecture 14](../lec14-routing-balancing/) 的 **LLMSELECTOR** 则可直接作为 DSPy 的异构多模型分配编译 Pass。
- **批量提示优化突发负载**（Batch Prompt Optimization Bursts）：DSPy 编译阶段在验证集上批量并发评测数十组候选流水线，这些评测请求**共享同一批检索文档与任务描述、仅少数 Few-Shot 示范样例不同**，制造出极高密度的共享前缀批处理流量。

### 4.3 Lecture 15 四篇论文全栈定位总览

| 论文 / 系统 | 系统层次 | 核心抽象与核心机制 | 攻克的瓶颈 | 全栈上下游衔接 |
| :--- | :--- | :--- | :--- | :--- |
| **Autellix** (`2502.13965`) | 推理调度与运行时内核（OS 层） | 全局进程表 `pt`、PLAS / ATLAS 调度、亲和路由、Contiguous Swap | 动态 Agent 双重 HoL 阻塞、Join 长尾、PCIe Swap 碎片 | 零重写托底任意黑盒 Python / MetaGPT / DSPy 负载 |
| **Parrot** (OSDI '24) | 应用-引擎协同数据流层（编译器层） | `Semantic Variable`、Semantic Fork、两阶段注意力、DAG 融合流水线 | 窄 API 导致的 HBM 带宽冗余、RTT 气泡与目标盲区 | 直接作为 DSPy / MetaGPT 显式计算图的高性能执行后端 |
| **MetaGPT** (`2308.00352`) | 多智能体工程框架（选读） | SOP 编码角色装配线、结构化中间契约产物 | 自由对话多代理级联幻觉与逻辑不一致 | 产生长共享前缀扇出风暴与刚性 Fork-Join 关键路径 |
| **DSPy** (`2310.03714`) | 声明式流水线编译框架（选读） | `Signature` + 参数化 `Module` + Teleprompter 编译器 | 硬编码 Prompt 脆弱性与跨模型迁移失效 | 输出标准化模块 DAG 并产生批量提示编译评估负载 |

---

## 五、贯通实战：将 CS349D-MiniEngine（Milestone 3）演进为 Agentic Serving 引擎

课程将 **[Milestone 3](../milestone3-chunked-radix/)**（Chunked Prefill + Radix Prefix Cache + Bonus Retraction）的截止时间正好设在 Lecture 15 当天。对照 `CS349D-miniengine` 仓库源码，单机教学引擎已具备演进为 Mini-Autellix / Mini-Parrot 的全部核心积木：

| 源码模块（`miniengine/`） | Milestone 3 现有实现 | 升级为 Agentic Serving 引擎的工程改造 |
| :--- | :--- | :--- |
| **`core.py`** | `Request` 仅维护 `request_id`、`input_ids`、`output_ids`、`sampling_params`、`cache_hit_tokens` | 扩展 `program_id: str`、`parent_call_id: str \| None`（用于构建 DAG 边）及 `semantic_var_deps` 变量依赖句柄。 |
| **`scheduler.py`** | `Scheduler._step_paged` 使用请求级 FCFS `self.waiting = deque()`；Bonus 实现解码期 OOM 驱逐重排 **Retraction** | 新增进程表 `process_table: dict[str, ProgramState]` 实时累计 `attained_service` / $A_{\text{crit}}$ 与等待时间 $w_i$；将 `deque` 替换为 PLAS/ATLAS 优先队列；复用 **Retraction**（或扩展连续暂存缓冲 Swap）实现短程序对长程序的低开销抢占。 |
| **`radix_cache.py`** | `RadixCache`（`RadixNode`、`match_prefix`、`inc_lock_ref`、`dec_lock_ref`、`insert_and_return`、`evict`）提供页对齐前缀树与 LRU 驱逐 | （1）在 `insert_and_return` 中支持动态生成的中间输出前缀原子注册（实现 `Semantic Fork`）；（2）在 `evict()` 中对处于**工具等待休眠期**的低 $a_i$ 活跃程序节点赋予 TTL 宽限保护，防止前缀刚释放锁就被后台长程序驱逐。 |
| **`server.py`** | 标准无状态 `/v1/chat/completions` HTTP/SSE 接口与 `/cache_stats` 观测端点 | 解析并透传 `X-Program-Id` / `X-Parent-Call-Id` HTTP Header；新增 `/v1/dag_submit` 异步变量图提交端点，并结合 FlashInfer Cascade 内核打通两阶段共享注意力。 |

<div class="intuition-box">

<div class="box-label">工程衔接 · 从单机 RadixCache 到全栈 Agent 基础设施</div>

在 Milestone 3 之后，沿着 CS349D 课程脉络可以清晰看到单机引擎向生产集群的三条延展线：向 **L14 Preble** 延展，通过暴露 `/cache_stats` 构建多实例全局前缀树路由器；向 **L15 Autellix / Parrot** 延展，打通程序进程表与两阶段共享注意力；向 **[Lecture 16](../lec16-memory/)**（Agent 长期记忆与压缩）及 **[Lecture 18](../lec18-multitenancy/)**（多租户 GPU 显存气球 `kvcached` 与 TPC 隔离）延展，解决跨会话超长上下文驻留与多租户防 Sybil 公平调度。

</div>

---

## 六、定量推导与工程自测演练

{% details 演练 1：串行 PLAS 抗跨步队头阻塞与并行 ATLAS 关键路径定量计算 %}

**题目**：

1. **串行步对比（FCFS vs. PLAS）**：单台 GPU 串行处理来自并发程序的调用步骤。系统内已有 $M = 5$ 个长 Agent 程序 $P_{L,1 \dots 5}$ 在队列中按序等待执行第 1 步（每个长程序共需 10 步，每步 GPU 耗时 $2\text{ s}$，队列中 $P_{L,1}$ 于 $t = 0$ 启动）。在 $t = 0.1\text{ s}$ 时，一个短 Agent 程序 $P_S$ 到达，共需 2 步、每步 GPU 耗时 $1\text{ s}$（忽略工具延迟，每步结束立即提交下一步，步骤边界可发生程序级优先级切换）。分别计算 **请求级 FCFS** 与 **Autellix PLAS** 下 $P_S$ 的端到端程序完成时间（PCT）。
2. **并行 DAG 关键路径（ATLAS）**：一个代码修复 Agent DAG 包含 6 个节点：入口 `plan`（$2\text{ s}$）并发扇出三条分支——分支 1 为 `branch_1`（$3\text{ s}$）接续 `verify_1`（$4\text{ s}$）；分支 2 为 `branch_2`（$8\text{ s}$）；分支 3 为 `branch_3`（$1\text{ s}$）接续 `verify_3`（$2\text{ s}$）；最终汇总节点 `merge` 依赖 `verify_1`、`branch_2`、`verify_3` 全部完成。
   - 计算 `merge` 就绪时 ATLAS 赋予它的前驱关键路径累计服务时间 $A_{\text{crit}}^{\text{pred}}(\text{merge})$，并对比误用“整图总耗时求和”得到的虚高数值；
   - 若请求级 FCFS 将 `branch_2` 错误排到长任务之后额外延误 $12\text{ s}$，`merge` 的就绪时刻会恶化多少？

**完整解答**：

1. **FCFS vs. PLAS 逐步时间线推演**：
   - **请求级 FCFS**：
     - $t \in [0, 10]\text{ s}$：依次执行 $P_{L,1 \dots 5}$ 的第 1 步（共 $5 \times 2 = 10\text{ s}$），每完成一步其第 2 步立刻排入队尾；
     - $t \in [10, 11]\text{ s}$：执行 $P_S$ 第 1 步（$1\text{ s}$），结束后 $P_S$ 第 2 步被追加到全部 5 个长程序第 2 步之后；
     - $t \in [11, 21]\text{ s}$：依次执行 $P_{L,1 \dots 5}$ 的第 2 步（$10\text{ s}$）；
     - $t \in [21, 22]\text{ s}$：执行 $P_S$ 第 2 步并完工。
     - 因此：

$$\text{PCT}_{\text{FCFS}}(P_S) = 22.0 - 0.1 = 21.9\text{ s}$$

   - **Autellix PLAS**：
     - **情形 A（最坏同起点：$P_{L,2 \dots 5}$ 与 $P_S$ 均处于 $a = 0$，按先到先排）**：$t \in [0, 10]\text{ s}$ 期间 $P_{L,1 \dots 5}$ 完成第 1 步，累计服务全部升至 $a(P_{L,i}) = 2\text{ s}$；$t \in [10, 11]\text{ s}$ 时 $P_S$（$a = 0$）执行第 1 步，结束后 $a(P_S) = 1\text{ s} < 2\text{ s}$！因此在 $t = 11\text{ s}$ 调度点，$P_S$ 严格优先于全部 $a = 2\text{ s}$ 的长程序直接连跑第 2 步，于 $t = 12\text{ s}$ 完工，$\text{PCT} = 11.9\text{ s}$（直接砍去整轮 $10\text{ s}$ 跨步重排税）。
     - **情形 B（典型稳态：$P_{L,1 \dots 5}$ 已运行过前序步骤，$a(P_{L,i}) \ge 2\text{ s}$）**：$t = 2\text{ s}$ 当前步边界一到，$a(P_S) = 0$ 立即抢占最高队列并在 $t \in [2, 3]\text{ s}$ 完成第 1 步；此时 $a(P_S) = 1\text{ s} < a(P_{L,i})$，继续保持最高优先级在 $t \in [3, 4]\text{ s}$ 完成第 2 步，端到端完成时间骤降至：

$$\text{PCT}_{\text{PLAS}}(P_S) = 4.0 - 0.1 = 3.9\text{ s} \quad (\text{较 FCFS 降低 } 5.6\times)$$

2. **ATLAS 关键路径计算**：
   - 按递推式 $A_{\text{crit}}(v) = s(v) + \max_{u \in \text{pred}(v)} A_{\text{crit}}(u)$ 逐层求解：
     - `plan`: $2\text{ s}$；
     - 分支 1：`branch_1` $= 2 + 3 = 5\text{ s}$ $\to$ `verify_1` $= 5 + 4 = 9\text{ s}$；
     - 分支 2：`branch_2` $= 2 + 8 = 10\text{ s}$；
     - 分支 3：`branch_3` $= 2 + 1 = 3\text{ s}$ $\to$ `verify_3` $= 3 + 2 = 5\text{ s}$。
   - `merge` 就绪时的前驱关键路径值与错误总和对比：

$$A_{\text{crit}}^{\text{pred}}(\text{merge}) = \max(9,\; 10,\; 5) = 10\text{ s}$$

$$A_{\text{sum}}^{\text{wrong}}(\text{merge}) = 2 + 3 + 4 + 8 + 1 + 2 = 20\text{ s} \quad (\text{虚高 } 2.0\times\text{，导致宽 DAG 被错误降级})$$

   - 因 `branch_2` 恰好位于唯一关键路径上，若被请求级 FCFS 额外延误 $12\text{ s}$，尽管分支 1 与分支 3 分别在 $t = 9\text{ s}$ 和 $t = 5\text{ s}$ 早已完工，`merge` 仍被迫从 $t = 10\text{ s}$ 推迟至 $t = 22\text{ s}$——**单条分支的 $12\text{ s}$ 队头阻塞 100% 传导为整张 DAG 的端到端尾延迟恶化**。

{% enddetails %}

{% details 演练 2：Parrot 两阶段共享注意力的 HBM 流量、延迟与 Roofline 算术强度跃迁 %}

**题目**：某 DSPy / MetaGPT 并发工作流同时运行 $B = 64$ 个解码分支，共享上游生成的长度 $L_p = 12{,}288$ tokens 规范文档（通过 Semantic Fork 共享物理 KV 页），各分支私有后缀当前长度 $L_s = 192$ tokens。模型为 $L = 32$ 层 GQA（$H_q = 32,\; H_{\text{kv}} = 8,\; d_h = 128$，FP16 精度 $b_{\text{kv}} = 2\text{ Bytes}$），部署在单张 NVIDIA H100 SXM（HBM3 带宽 $3.35\text{ TB/s}$，FP16 Tensor Core 峰值 $989\text{ TFLOPS}$，Roofline 拐点 $I^*_{\text{hw}} \approx 295\text{ FLOPs/Byte}$）。

1. 计算单 Token 全层 KV 体积 $S_{\text{kv}}$，对比常规 PagedAttention 与 Parrot 两阶段共享注意力在**单步 Decode** 中的 HBM 总读取量、理论带宽耗时与带宽加速比；
2. 计算共享前缀段在常规执行 vs. Parrot 合并 Query 批处理下的算术强度（FLOPs/Byte），判断硬件瓶颈区切换。

**完整解答**：

1. **单 Token KV 体积与单步 HBM 流量账本**：
   - 每层每 Token KV 字节数：$2 \times H_{\text{kv}} \times d_h \times b_{\text{kv}} = 2 \times 8 \times 128 \times 2 = 4{,}096\text{ Bytes} = 4\text{ KiB}$；
   - 跨越 32 层：

$$S_{\text{kv}} = 32 \times 4\text{ KiB} = 128\text{ KiB/token} = 131{,}072\text{ Bytes/token}$$

   - **常规 PagedAttention 单步 HBM 读量与理论带宽耗时**：

$$\text{Bytes}_{\text{naive}} = 64 \times (12{,}288 + 192) \times 128\text{ KiB} = 102{,}236{,}160\text{ KiB} = 97.5\text{ GiB} \approx 104.69\text{ GB}$$

$$T_{\text{HBM}}^{\text{naive}} = \frac{104.69\text{ GB}}{3{,}350\text{ GB/s}} \approx 31.25\text{ ms/step}$$

   - **Parrot 两阶段共享注意力单步 HBM 读量与理论带宽耗时**：

$$\text{Bytes}_{\text{two-phase}} = (12{,}288 + 64 \times 192) \times 128\text{ KiB} = 24{,}576 \times 128\text{ KiB} = 3.0\text{ GiB} \approx 3.22\text{ GB}$$

$$T_{\text{HBM}}^{\text{two-phase}} = \frac{3.22\text{ GB}}{3{,}350\text{ GB/s}} \approx 0.96\text{ ms/step}$$

   - **HBM 带宽加速比**：

$$\text{Speedup}_{\text{BW}} = \frac{97.5\text{ GiB}}{3.0\text{ GiB}} = 32.5\times$$

2. **Roofline 算术强度跃迁**：
   - GQA 分组比 $g = H_q / H_{\text{kv}} = 32 / 8 = 4$。
   - **常规单请求遍历（$B_{\text{eff}} = 1$）**：Tensor Core 算力利用率上限仅 $4 / 295 \approx 1.36\%$，彻底被 HBM 带宽锁死：

$$\text{AI}_{\text{naive}} = \frac{2 g}{b_{\text{kv}}} = \frac{2 \times 4}{2} = 4\text{ FLOPs/Byte} \ll 295\text{ FLOPs/Byte}$$

   - **Parrot Phase 1 共享前缀合并（$B = 64$）**：算术强度跃升 $64\times$，使共享前缀段脱离极端 Memory-Bound，以接近 H100 Tensor Core 峰值算力的效率执行矩阵乘：

$$\text{AI}_{\text{shared}} = \frac{2 B g}{b_{\text{kv}}} = 64 \times 4 = 256\text{ FLOPs/Byte} \approx 0.87 \, I^*_{\text{hw}}$$

{% enddetails %}

{% details 演练 3：Autellix Contiguous Swap 的 PCIe Gen5 延迟账本与 MiniEngine 工具休眠驱逐陷阱 %}

**题目**：

1. **PCIe Swap 延迟建模**：某低优先级长 Agent 占用 $16{,}384$ Token 的 KV Cache，在 PagedAttention 中按每块 16 Token 切分为 $N_{\text{blk}} = 1{,}024$ 个离散物理块；单 Token KV 体积 $S_{\text{kv}} = 128\text{ KB}$（十进制近似），单块 $2\text{ MB}$，总搬运体积 $V_{\text{kv}} = 2\text{ GB}$。在 PCIe Gen5 x16 平台上，大块连续 DMA 有效单向带宽 $BW_{\text{bulk}} = 50\text{ GB/s}$；若逐块发起 `cudaMemcpyAsync`，每次发射与同步固定延迟 $t_{\text{launch}} = 80\ \mu\text{s}$，小块碎片有效带宽降至 $BW_{\text{frag}} = 25\text{ GB/s}$；GPU 片内 HBM 带宽 $BW_{\text{HBM}} = 3{,}000\text{ GB/s}$。定量对比“逐块异步 Swap”与“Autellix 片内 Gather + 单次 Bulk DMA Swap”的端到端耗时。
2. **MiniEngine Milestone 3 改造陷阱**：将 `scheduler.py` 的 `self.waiting` 改造为按程序 `attained_service` 排序的 PLAS 最小堆后，若沿用原版 `radix_cache.py` 的纯 LRU `evict()`，在高负载多工具调用场景下会出现什么隐蔽性能退化？如何修复？

**完整解答**：

1. **Swap 端到端耗时定量对比**：
   - **传统逐块 `cudaMemcpyAsync`**：等效 PCIe 带宽仅 $\frac{2\text{ GB}}{0.16192\text{ s}} \approx 12.35\text{ GB/s}$（不足物理极限的 $25\%$）：

$$T_{\text{frag}} = 1{,}024 \times 80\ \mu\text{s} + \frac{2\text{ GB}}{25\text{ GB/s}} = 81.92\text{ ms} + 80.00\text{ ms} = 161.92\text{ ms}$$

   - **Autellix 片内 Gather + 单次 Bulk DMA**：
     - GPU 显存内 Gather（读离散块 $2\text{ GB}$ + 写连续缓冲 $2\text{ GB}$，共 $4\text{ GB}$ HBM 流量，单次核发射约 $5\ \mu\text{s}$）：$\frac{4\text{ GB}}{3{,}000\text{ GB/s}} + 0.005\text{ ms} \approx 1.34\text{ ms}$；
     - 单次 $2\text{ GB}$ 连续 PCIe DMA：$\frac{2\text{ GB}}{50\text{ GB/s}} + 0.08\text{ ms} = 40.08\text{ ms}$；
     - 合计（若物理块更小，例如 $B_{\text{size}} = 256\text{ KB}\text{–}512\text{ KB}$ 对应 $N_{\text{blk}} = 4{,}096\text{–}8{,}192$，发射税进一步主导，提速比直接落入论文实测的 **3×–7×** 区间）：

$$T_{\text{contig}} = 1.34 + 40.08 = 41.42\text{ ms} \quad \implies \quad \text{提速比} = \frac{161.92}{41.42} \approx 3.91\times$$

2. **工具休眠期提前驱逐陷阱（Premature Prefix Thrashing）与修复**：
   - **根因**：高优先级短 Agent $P_S$ 完成第 1 步后进入 $300\text{ ms}$ 的本地代码沙箱调用。此时第 1 步的 `Request` 已退出 `scheduler.running` 并调用 `dec_lock_ref` 释放锁，其前缀节点在 `RadixCache` 中变为 `ref_count == 0` 的可驱逐页。如果后台低优先级长程序 $P_L$ 在 GPU 上连续生成新 Token 撑满 `KVMemoryPool`，触发 `cache.evict()` 时，纯 LRU 策略会抢在 $P_S$ 工具返回前把 $P_S$ 的历史前缀驱逐掉——结果 $P_S$ 第 2 步虽享受到 PLAS 优先插队，却因前缀缓存丢失被迫全量重算 Prefill！
   - **修复方案**：在 `RadixNode` 中挂载活跃会话标签 `owner_program_id` 与工具等待租约时间戳 `grace_until`；在 `evict()` 选择牺牲页时，对处于工具等待宽限期内且累计服务 $a_i$ 较小的活跃程序前缀节点降低驱逐优先级（优先驱逐已结束会话或高 $a_i$ 长程序的无引用页，必要时先将低优先级长程序整块 Swap 至 CPU DRAM），使**缓存留存优先级**与**计算调度优先级**同向对齐。

{% enddetails %}

{% details 演练 4：DFR 假设失效反例（IFR 批处理）与多租户 Sybil 逃逸攻击防御 %}

**题目**：

1. **DFR 失效定量验证**：假设某离线数据清洗流水线提交的所有 Agent 程序，其总 GPU 服务时间严格服从区间 $[0, T]$ 上的均匀分布 $S \sim \text{Uniform}(0, T)$。请推导其失效率 $h(x)$ 与条件期望剩余服务时间 $\mathbb{E}[S - a \mid S > a]$，并说明为何在此类负载上部署纯 PLAS（LAS）反而会损害平均完成时间？
2. **多租户 Sybil 攻击分析**：若公共多租户推理集群直接按客户端上报的 `program_id` 执行 PLAS，恶意租户如何构造攻击永久霸占最高优先级队列？应如何与 [Lecture 18](../lec18-multitenancy/) 的多租户隔离机制联合防御？

**完整解答**：

1. **均匀分布下的 IFR 推导与 LAS 退化**：
   - 对 $S \sim \text{Uniform}(0, T)$，在 $x \in [0, T)$ 上有 $F(x) = \frac{x}{T},\; f(x) = \frac{1}{T},\; R(x) = 1 - \frac{x}{T}$。
   - 失效率如下，可见 $h(x)$ 随 $x$ **严格单调递增**（属于 IFR 分布——运行越久越接近终点 $T$）：

$$h(x) = \frac{f(x)}{1 - F(x)} = \frac{1}{T - x}$$
   - 条件期望剩余服务时间为：

$$\mathbb{E}[S - a \mid S > a] = \int_{0}^{T - a} \frac{1 - (a+t)/T}{1 - a/T}\,dt = \int_{0}^{T - a} \left(1 - \frac{t}{T - a}\right) dt = \frac{T - a}{2}$$

   - 与 Pareto 重尾分布截然相反，这里 $a_1 < a_2 \implies \mathbb{E}[S - a_1 \mid S > a_1] > \mathbb{E}[S - a_2 \mid S > a_2]$！如果调度器仍盲目优先服务最小 $a$ 的新程序，会把最接近完工的老程序搁置在队列中，强迫所有并发程序齐头并进（退化为处理器共享），导致整体 $\text{Avg PCT}$ 显著劣于简单的 FCFS（在 IFR 负载下，优先完成已执行最久程序的策略才更接近 SRPT）。

2. **多租户 Sybil 逃逸与防御架构**：
   - **攻击方式**：恶意租户将一个 20 步的长程 Agent 在客户端拆分为 20 个携带全新 `program_id` 的独立会话（每次把历史对话作为新 Prompt 传入），使其每一步的累计服务时间都被强行归零（$a_i = 0$），永久停留在 MLFQ 最高优先级队列，饿死合规提交多步长程序的正常租户。
   - **联合防御**：（a）在控制面执行**分层公平调度**（Hierarchical Fair Queuing）——先按认证后的 `tenant_id` 分配算力份额与并发配额（或统计租户级累计服务时间），再在单一租户内部按 `program_id` 运行 PLAS / ATLAS；（b）利用前缀哈希指纹检测“新 `program_id` 却复用旧会话超长前缀”的伪装行为并继承累计服务计费；（c）在微架构与显存层引入 [Lecture 18](../lec18-multitenancy/) 的 **LithOS**（TPC 算力配额隔离）与 **Prism / `kvcached`**（租户显存气球硬上界），防止单一租户无论采用何种会话拆分手段都无法越界挤占邻租户 SLA。

{% enddetails %}

---

<div class="takeaway">

**本讲核心工程法则（Key Takeaways）**

1. **请求级抽象是 Agentic 工作流的结构性天花板**：当任务演化为含工具停顿与 Fork-Join 屏障的程序 DAG，无状态 FCFS 会同时制造 $O(K_S \cdot M)$ 的跨步队头重排税与 $1 - (1-\epsilon)^k$ 的 Join 阶统计量尾延迟放大，必须将抽象单元上移至 **Program** 或 **Semantic Variable DAG**。
2. **OS 透明调度与编译器数据流构成正交双引擎**：**Autellix** 借助重尾负载的 DFR 定理以非先知 PLAS/ATLAS 逼近 SRPT 最优，辅以有状态亲和路由与片内 Gather 连续 Swap（3×–7× 提速），无需改写动态控制流；**Parrot** 通过 `Semantic Variable` 显式暴露依赖图，以 Semantic Fork 与两阶段共享注意力将显存容量去重升级为 $B\times$ HBM 带宽去重（算术强度由 $g$ 跃升至 $B \cdot g$）。
3. **调度优先级、缓存留存与多租户隔离必须同向对齐**：面向 MetaGPT 长前缀扇出与 DSPy 批量编译评估负载，在 `CS349D-MiniEngine` Milestone 3 上演进 Agent 引擎时，不仅要以程序进度表替换 FCFS 队列，还必须在 `RadixCache` 驱逐策略中保护工具休眠期高优程序的前缀，并在多租户场景下以租户分层配额封堵 `program_id` Sybil 逃逸。

</div>
