当单节点引擎通过 PagedAttention、Continuous Batching 与 RadixAttention 将单次请求的显存与算力利用率推向硬件边界，集群路由器（L14）解决了多副本前缀局部性问题之后，Stanford CS349D **Lecture 15（Agentic Workflows）**将目光投向 AI 推理全栈中最上层的结构性瓶颈：**推理引擎与多步 Agentic 工作流之间的抽象错位**。现实生产中的 ReAct、SWE-Agent、Tree-of-Thoughts 与多代理协同系统并非彼此孤立的文本补全，而是包含条件循环、并发扇出（Fan-out）、同步汇聚（Join）与外部工具停顿（Tool Stalls）的通用程序图。本精学指南带你从排队论证明、关键路径图调度、HBM 访存带宽模型与 PCIe DMA 硬件视角，彻底掌握 **Autellix**、**Parrot**、**MetaGPT** 与 **DSPy** 的核心机制与设计权衡。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">OS 调度视角 · Autellix</div>
    <p>将 Agent Program 提升为一等公民：全局进程表 + PLAS/ATLAS 累计服务关键路径调度，消除双重队头阻塞。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">编译器数据流视角 · Parrot</div>
    <p>Semantic Variable 暴露应用依赖 DAG：Semantic Fork 去重、两阶段共享注意力压缩 HBM 流量与跨调用流水线。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">多代理负载源 · MetaGPT</div>
    <p>SOP 角色装配线制造高并发共享前缀扇出风暴（Fan-out）与刚性 Fork-Join 同步屏障。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">声明式编译源 · DSPy</div>
    <p>Signature 与优化编译器解耦程序图与模型/提示参数，驱动编译器感知服务与批量提示词评估。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span>核心痛点透视：为什么请求级 FCFS 在 Agent 工作流上雪崩？

在常规单轮对话中，每次请求到达即执行一次 Prefill + Decode，完成后会话结束，请求级先来先服务（FCFS）足以保持直观的公平性。但一旦负载切换为**多步顺序推理 + 并行分支 DAG + 工具调用**，请求级 FCFS 会瞬间触发两类灾难性退化：

1. **串行循环中的跨步反复队尾重排（Program-Level HoL Blocking）**：
   假设 1 个只需 2 步即可完工的短 Agent $P_S$，与 $M=10$ 个各需 12 步的长 Agent $P_L$ 混跑。$P_S$ 完成第 1 步后进入 150 ms 的沙箱/检索工具等待，随后提交第 2 步。在请求级 FCFS 引擎看来，$P_S$ 的第 2 步是一个“毫无历史的全新请求”，直接被丢到队列最末端，被迫再次等待前方 10 个长 Agent 当前轮次的全部请求执行完毕。每经历一次工具停顿，短程序就被重新惩罚一轮！
2. **并行扇出 DAG 中的 Join 同步放大效应（Straggler Amplification）**：
   更致命的是并行分支型 Agent（如代码多方案采样、树搜索或 MetaGPT 并行模块开发）。假设某程序在根节点 `plan` 后并发扇出 $k$ 个独立子调用 $b_1, b_2, \dots, b_k$，下游汇总节点 `merge` 必须等待**全部 $k$ 个分支**完成后才能启动：

$$
T_{\text{join}} = \max_{j \in \{1,\dots,k\}} T(b_j)
$$

在请求级 FCFS 或不区分分支归属的随机调度下，只要这 $k$ 个兄弟请求中**哪怕只有 1 个分支**排在若干超长请求后面（或被发往高负载副本/丢失 KV 缓存），就会成为整个 DAG 的木桶短板：其余 $k-1$ 个已经算完的分支结果只能干等，直接把单次调用的局部尾延迟（P99）等比例放大为整个 Agent 程序的端到端 P99 延迟。

<div class="callout" markdown="1">
**工程核心洞察 1 · 抽象墙的双重代价**：
请求级无状态 API（"text in, text out"）同时毁掉了**时间调度**与**空间访存**两件事：在调度器眼里，程序变成了互相割裂的碎片（引发调用级 + 程序级双重 HoL 阻塞与 Join 长尾放大）；在执行引擎眼里，同一工作流的共享前缀与前后继依赖变得不可见（引发客户端往返 RTT 气泡与 Decode 阶段 HBM 带宽的 $B$ 倍重复读取）。**Autellix** 与 **Parrot** 分别从“操作系统进程表”与“编译器数据流图”两条技术路线击穿这堵抽象墙。
</div>

### 交互直观对比：FCFS vs. Autellix 程序级调度

通过下方交互模拟器切换调度模式，观察短 Agent（2 步）与长 Agent（12 步）混合负载下，端到端程序完成时间（PCT）的剧烈分化：

<div data-widget="cs349d-agent-sched"></div>

---

## <span class="step-badge">Step 2</span>Autellix 深度解析：队列数学推导、关键路径调度与硬件级优化

> **核心论文**：Michael Luo 等（UC Berkeley），*Autellix: An Efficient Serving Engine for LLM Agents as General Programs*（`arXiv:2502.13965`）。

### 2.1 架构核心：全局进程表（Global Process Table, `pt`）

Autellix 不要求开发者用特定 DSL 重写 Agent 代码，而是通过极轻量的会话拦截层（传递 `program_id` 与父子调用边 `parent_call_id`），在控制面维护一张类似 OS 内核 PCB 表的**全局进程表（`pt`）**。每条表项实时记录：
- 程序的累计已获 GPU 服务时间 $a_i$（用于单线程 PLAS）；
- 各活跃线程的前驱关键路径进度 $A_{\text{crit}}$（用于多线程 ATLAS）；
- 排队等待时长 $w_i$（用于反饥饿老化）；
- 历史前缀 KV Cache 所在的推理副本 ID（用于有状态局部性路由与置换）。

### 2.2 数学推导：为什么非先知的 PLAS（LAS）能逼近理论最优 SRPT？

在排队论中，如果预知每个程序的总 GPU 服务时间 $S_i$，最小化平均程序完成时间（$\text{Avg PCT}$）的最优策略是 **SRPT（Shortest Remaining Processing Time）**。但 Agent 程序下一步会生成多少 Token、是否触发重试循环完全取决于外部工具返回值，系统必然是**非先知的（Non-Clairvoyant）**。

Autellix 能够绕开先知假设的关键在于真实 Agent 工作负载的服务时间分布特性：设单程序总服务时间 $S$ 服从概率分布函数 $F(x)$ 与密度函数 $f(x)$，定义其在时刻 $x$ 的**失效率（Hazard Rate / Completion Rate）**为：

$$
h(x) = \frac{f(x)}{1 - F(x)}
$$

在单轮简单工具与长程多步规划混合的 Agent 流量中，程序总服务时间呈典型的**重尾分布（Heavy-Tailed Distribution，如 Pareto 或 $k<1$ 的 Weibull 分布）**。这类分布满足 **DFR（Decreasing Failure Rate，递减失效率）** 性质——即程序已经运行得越久，下一瞬间立刻结束的概率反而越低（$h(x)$ 单调递减）。由此写出条件期望剩余服务时间的积分表达式：

$$
\mathbb{E}[S - a \mid S > a] = \int_{0}^{\infty} \frac{1 - F(a + t)}{1 - F(a)}\,dt = \int_{0}^{\infty} \exp\!\left(-\int_{a}^{a+t} h(u)\,du\right) dt
$$

当 $h(u)$ 单调递减时，对任意两个已获服务时间 $a_1 < a_2$ 与任意增量 $t > 0$，区间 $[a_1, a_1 + t]$ 上的平均失效率严格大于 $[a_2, a_2 + t]$：

$$
\int_{a_1}^{a_1 + t} h(u)\,du > \int_{a_2}^{a_2 + t} h(u)\,du \implies \mathbb{E}[S - a_1 \mid S > a_1] < \mathbb{E}[S - a_2 \mid S > a_2]
$$

<div markdown="1" class="formula-card">
<div class="box-label">核心定理：DFR 负载下的 PLAS 最优性与反饥饿保护</div>
在满足 DFR 性质的重尾 Agent 负载下，**程序历史累计已获服务时间 $a$ 越小，其期望剩余服务时间 $\mathbb{E}[S - a \mid S > a]$ 就越短**。因此，Autellix 的 **PLAS（Program-Level Attained Service）** 将所有待执行调用按其所属程序的累计服务时间 $a_i$ 投入多级反馈队列（MLFQ）优先调度最小 $a_i$，在统计意义上等价于 SRPT，从而在所有非先知调度器中最小化 $\text{Avg PCT}$。同时，`pt` 通过监控累计等待时间触发老化提升（Anti-Starvation），防止超长程 Agent 在持续短请求洪峰下饿死。
</div>

### 2.3 从单线程到并行 DAG：ATLAS 关键路径调度

面对多线程并行展开的 Agent DAG $G=(V, E)$，直接把整张图的所有节点 GPU 耗时求和作为优先级键值会引发严重偏差——一条并行展开 8 个分支的 2 步宽 DAG 会被误算成 16 步长程序而惨遭降级。反之，如果所有线程各自独立按 $0$ 起步计费，又会放任非关键枝叶线程抢跑而延迟真正的 Join 关键节点。

Autellix 的 **ATLAS（Adaptive Thread-Level Attained Service）** 为 DAG 中每个节点 $v \in V$ 递归计算**关键路径累计服务时间**：

$$
A_{\text{crit}}(v) = s(v) + \max_{u \in \text{pred}(v)} A_{\text{crit}}(u)
$$

其中 $s(v)$ 是调用 $v$ 的 GPU 执行时间，$\text{pred}(v)$ 是其已完成的前驱父调用集合。在运行时，ATLAS 以程序的当前最大关键路径服务进度作为同程序活跃分支的基准优先级键值（并根据集群负载动态调整），带来两大决定性收益：
1. **并行不加罚**：$k$ 个并行分支从同一父节点分叉时共享相同的 $\max_{u} A_{\text{crit}}(u)$，合法并发度不受惩罚；
2. **消除 Join 长尾空等**：关键路径链上的慢分支与兄弟分支保持对齐的高优先级，确保决定下游聚合时刻的最长依赖链率先推进，从而大幅压低多线程 DAG 的端到端 P99 完工延迟。

### 2.4 架构对比图：请求级 FCFS vs. Autellix 关键路径调度 vs. Parrot 数据流图

```text
[1] 传统请求级 FCFS (vLLM 默认) —— 程序归属与拓扑完全丢失:
  Waiting Queue: [Long_A_s1] -> [Long_B_s1] -> [Short_S_s1] -> [Long_A_s2] -> [Short_S_s2 (重排至队尾!)]
  并行 DAG:      branch_1 ──(早完成, 空等)──────────────────────────┐
                 branch_2 ──(排在 Long 后被阻塞)──> [延迟拖垮整个 Join!] ──> merge

[2] Autellix 程序级调度 (OS 视角: Global Process Table + PLAS / ATLAS):
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Global Process Table (pt): {prog_id, attained_svc a_i, pred_edges}  │
  └──────────┬───────────────────────────────────┬──────────────────────┘
             ▼ (PLAS: 单线程 MLFQ, 最小 a_i 优先)   ▼ (ATLAS: DAG 关键路径对齐)
  Q0 (a=0..2s):  [Short_S_s1] ─(工具返回)─> [Short_S_s2] ──> 极速完工!
  Q1 (a=2..8s):  [DAG critical branches: A_crit 同步对齐推进] ──> 无 Join 长尾
  Q2 (a>8s):     [Long_A / Long_B 后台填满剩余批容量]
  ──► 路由与显存: 有状态调用 Pin 回驻留 KV 的副本; 抢占时批量 Contiguous Swap 降 PCIe 碎片 3–7×

[3] Parrot 语义变量引擎 (编译器视角: Semantic Variable + Two-Phase Attention):
  Prompt 标注: prefix_doc = SemanticVar(read_only), mid = SemanticVar(output)
       │ (异步一次性提交变量依赖图，无需等待 Client RTT)
       ▼
  Server DAG ──► Semantic Fork (Copy-on-Write 共享 prefix_doc 与 mid KV)
             ──► Two-Phase Attention: [Q_1..Q_B] 合并乘一次 HBM 读 L_p + 各自私有 L_s
             ──► DAG Fusion & Cross-Call Pipelining (服务端原地注入输出并流式触发下游)
```

### 2.5 硬件级系统细节：有状态 KV 局部性路由、Contiguous Swap 与多步调度

在多副本与高抢占负载下，调度优先级如果脱离显存与 PCIe 物理现实，反而可能引发严重的换页抖动与重算开销。Autellix 为此配套了三项硬核系统优化：

1. **有状态局部性路由（Stateful Affinity / Pinning vs. Load Balancing）**：
   多轮 Agent 对话往往累计携带上万 Token 历史上下文。Autellix 的分布式路由器通过 `pt` 感知各程序历史 KV Cache 驻留的 GPU 副本：对**长前缀、有状态（Stateful）**的后续调用优先固定路由（Pin）回原副本以复用 Radix/Paged KV（在排队延迟不越过过载阈值的前提下）；对**短前缀或无状态（Stateless）**的新入口调用则分散至最空闲副本，实现“缓存复用”与“算力均衡”的精准解耦。
2. **批量连续 KV 交换内核（Contiguous Swap Kernel）**：
   当高优先级短程序抢占显存而迫使低优先级长程序暂时换出（Swap Out）到 CPU DRAM 时，PagedAttention 的离散物理块（通常每块仅 16 个 Token，约数百 KB）若逐块调用 `cudaMemcpyAsync`，每次拷贝都要承担微秒级的 CUDA 驱动发射开销与 PCIe 事务层包（TLP）碎片损耗，实测有效带宽往往不足物理峰值的 $20\%$。Autellix 在 GPU 显存内先启动一个高并发 Gather CUDA Kernel，把属于目标程序的数十上百个离散 KV 物理块**紧致拷贝（Gather）至一块连续的 GPU 暂存缓冲区**，随后触发**单次大块 DMA 异步传输**跨越 PCIe（换入时逆向 DMA + Scatter 回物理页池），将端到端 Swap 延迟压低 **3×–7×**。
3. **多步调度与显存适度超配（Multi-Step Scheduling & Overprovisioning）**：
   每生成一个 Token 就跑一次全局调度不仅浪费 CPU 周期，还会因瞬时显存波动诱发频繁的乒乓换页（Swap Thrashing）。Autellix 将调度周期拉长至每 $N$ 个 Decode 步执行一次，并在活跃批中保留适度的显存安全冗余缓冲，既消除了单步调度开销，又显著降低了触发 Swap 的次数。

---

## <span class="step-badge">Step 3</span>Parrot 深度解析：Semantic Variable、数据流编译与两阶段注意力带宽推导

> **核心论文**：Chaofan Lin 等（Microsoft Research & SJTU），*Parrot: Efficient Serving of LLM-based Applications with Semantic Variable*（`arXiv:2405.19888`, **USENIX OSDI 2024**）。

### 3.1 从“纯文本请求”到“Semantic Variable 数据流图”

如果说 Autellix 是在**不知晓未来图结构（Non-Clairvoyant）**的前提下把 OS 进程调度做到极致，那么 **Parrot** 则走上了另一条路线——打开应用与服务端之间的信息黑盒。开发者在编写 Prompt 模板时，将输入共享内容与待生成输出分别标注为 **Semantic Variable**：

- 客户端通过异步提交把引用同一 `Semantic Variable` 的多条请求一次性推送给服务端；
- 服务端构建应用级 **Dataflow DAG**，直接打通四项跨调用编译器优化：
  1. **Semantic Fork（语义分叉 / Context Forking）**：不仅静态系统提示词，连上游节点**动态生成**的 Output Semantic Variable 被多个下游分支引用时，也能只算一次 KV 并零拷贝分叉给全部消费者；
  2. **DAG Fusion & Cross-Call Pipelining（图融合与跨调用流水线）**：生产者节点生成 Output Semantic Variable 后在服务端原地触发下游节点，彻底消灭 `Server -> Client -> Server` 网络 RTT 与重编码开销；
  3. **Performance-Oriented Request Scheduling（目标导向调度）**：根据应用声明的端到端 SLO（交互低延迟 vs. 离线高吞吐），为关键路径任务分配高优先级并共置（Co-locate）相关节点到同一 GPU；
  4. **Two-Phase Shared Attention（两阶段共享注意力）**：在内核层消除共享前缀的重复 HBM 读取。

### 3.2 硬件级带宽与算术强度推导：为什么 PagedAttention 显存去重还不够？

这是极易被初学者忽略的硬件真相：**PagedAttention 实现了物理显存容量的去重（Memory Deduplication），但常规 Decode 内核并未实现 HBM 内存带宽的去重（Bandwidth Deduplication）！**

考虑一个在 MetaGPT 编码阶段或树搜索中极常见的场景：$B$ 个并行解码分支共享长度为 $L_p$ 的前置上下文（如架构规范或检索文档），各自拥有长度为 $L_s$ 的私有推理后缀。设模型每 Token 跨全部层存储的 KV Cache 总字节数为 $S_{\text{kv}}$，隐藏维度为 $d$（为清晰展示主导项，假设单层/等效维度下每 Token 每 Query 执行 $2d$ 次乘加 FLOPs，或每 Token KV 读取 $S_{\text{kv}}$ 字节对应的注意力乘加计算量为 $C_{\text{tok}}$ FLOPs，用 FP16/BF16 表示每个元素占 2 字节）。

1. **常规 PagedAttention（每请求独立遍历全序列）**：
   即使 $B$ 个分支的页表指向同一组 $L_p$ 物理页，常规 Attention Kernel 仍对 $b=1,\dots,B$ 分别加载全部 $L_p + L_s$ 个 Token 的 KV：
   - 总 HBM 读取量：$\text{Bytes}_{\text{naive}} = B \cdot (L_p + L_s) \cdot S_{\text{kv}}$
   - 总有效算术强度（Arithmetic Intensity, AI）：对于单个请求，Query 只有 1 个向量（批维度为 1），每读入 $1$ 个 Token 的 K 和 V 向量（共 $2 d \times 2 = 4d$ 字节，单层单头组视角），仅做约 $4d$ 次 FLOPs，因此 $\text{AI}_{\text{naive}} \approx 1\text{ FLOP/Byte}$——死死卡在 **Memory-Bound（显存带宽受限）** 泥潭中！

2. **Parrot 两阶段共享注意力（Two-Phase Attention）**：
   利用 Semantic Variable 暴露的共享前缀边界，Parrot 将单个 Decode 步拆分计算：
   - **Phase 1（共享前缀 GEMM 化合并读取）**：把 $B$ 个分支当前步的 Query 向量聚合成矩阵 $Q \in \mathbb{R}^{B \times d}$，与长度为 $L_p$ 的共享前缀 KV 相乘。由于共享前缀对所有 $B$ 个 Query 完全一致，**长度 $L_p$ 的 KV 只需从 HBM 读入 SRAM 一次**！共享部分 HBM 读量降至 $L_p \cdot S_{\text{kv}}$，而计算量仍为 $B$ 份，其算术强度直接乘以 $B$ 倍（$\text{AI}_{\text{shared}} \approx B\text{ FLOPs/Byte}$），在 $B=32\sim 128$ 时跨过 GPU 屋顶线拐点转为 **Compute-Bound（Tensor Core 高效执行）**！
   - **Phase 2（私有后缀独立读取 + Online Softmax 精确合并）**：每个分支各自读取长度为 $L_s$ 的私有 KV（共 $B \cdot L_s \cdot S_{\text{kv}}$ 字节），得到局部注意力输出 $(O_{\text{priv}}, m_{\text{priv}}, \ell_{\text{priv}})$，再与 Phase 1 产出的 $(O_{\text{shared}}, m_{\text{shared}}, \ell_{\text{shared}})$ 按 FlashAttention 在线 Softmax 公式精确归约：

$$
m_{\text{new}} = \max(m_{\text{shared}}, m_{\text{priv}}), \quad \ell_{\text{new}} = e^{m_{\text{shared}} - m_{\text{new}}}\ell_{\text{shared}} + e^{m_{\text{priv}} - m_{\text{new}}}\ell_{\text{priv}}
$$

$$
O_{\text{final}} = \frac{e^{m_{\text{shared}} - m_{\text{new}}}\ell_{\text{shared}} \cdot O_{\text{shared}} + e^{m_{\text{priv}} - m_{\text{new}}}\ell_{\text{priv}} \cdot O_{\text{priv}}}{\ell_{\text{new}}}
$$

   - **总 HBM 带宽压缩比**：

$$
\text{Bytes}_{\text{two-phase}} = (L_p + B \cdot L_s) \cdot S_{\text{kv}}, \qquad \text{Speedup}_{\text{BW}} = \frac{B(L_p + L_s)}{L_p + B L_s} = \frac{1 + L_s / L_p}{\frac{1}{B} + L_s / L_p}
$$

<div class="callout" markdown="1">
**工程核心洞察 2 · 显存容量去重 $\neq$ HBM 带宽去重**：
当 $L_p = 8192,\, L_s = 256,\, B = 32$ 时，尽管普通 PagedAttention 已经把显存占用降到了单份 $L_p$，它在每个 Decode 步仍要从 HBM 重复搬运 $32 \times 8192$ 个共享 Token 的 KV；而 Parrot 两阶段注意力将单步 HBM 总读量从 $270,336$ Token-reads 骤降至 $16,384$ Token-reads（**削减 16.5×**），并把共享段计算从 1 FLOP/Byte 的向量-矩阵乘（GEMV）一举升级为可充分压榨 Tensor Core 的矩阵-矩阵乘（GEMM）。这一思想也是现代推理内核（如 FlashInfer Cascade Attention / SGLang Radix + Cascade）共同遵循的硬件黄金准则。
</div>

---

## <span class="step-badge">Step 4</span>上层范式与 MiniEngine M3 实战衔接：MetaGPT、DSPy 与代码改造路径

### 4.1 MetaGPT 与 DSPy 如何塑造底层推理负载特征？

两篇选读论文解释了为何现代 AI 服务必须同时具备 Autellix 的“透明图调度”与 Parrot 的“显式数据流编译”能力：

- **MetaGPT (`arXiv:2308.00352`) — SOP 装配线与 Fan-Out / Join 负载**：
  针对自由对话式多代理易产生“级联幻觉”的缺陷，MetaGPT 将软件工程标准化作业流程（SOP）固化为 `产品经理 → 架构师 → 项目经理 → 工程师 → QA` 装配线，强制角色间通过 PRD、系统接口图、代码文件与测试报告等结构化产物交叉验证。在系统层，这直接制造了两类极端负载：**（1）长前缀扇出风暴**（多个工程师并行写模块时共享同一份数千 Token 的 PRD 与架构接口前缀，完美契合 Parrot Semantic Fork 与两阶段注意力）；**（2）刚性同步 Join 屏障**（所有并行编码子模块必须全部通过才进入集成 QA，极度敏感于 Autellix ATLAS 关键路径对齐）。
- **DSPy (`arXiv:2310.03714`) — 声明式计算图与编译器协同服务**：
  DSPy 用声明式 `Signature`（输入输出契约）和参数化 `Module`（CoT/ReAct/RAG）取代脆弱的硬编码提示词字符串，并引入编译器（Teleprompter）自动引导示范样例或微调模型权重以最大化端到端评估指标（在 GPT-3.5 与 `llama2-13b-chat` 上较标准 Few-Shot 分别提升超 25% 与 65%）。从系统工程视角看，DSPy 让“逻辑流水线 DAG”首次独立于具体模型与提示文本：**Parrot** 可直接充当 DSPy 图的执行后端，**LLMSELECTOR（L14）** 可作为其异构模型选型编译 Pass，而 DSPy 编译期在验证集上批量并发评测数十组共享任务文档与少量不同 Few-Shot 样例的候选流水线，正是典型的**批量提示优化（Batch Prompt Optimization）前缀共享突发负载**。

### 4.2 将 CS349D-MiniEngine（Milestone 3）演进为 Mini-Autellix / Mini-Parrot

结合与 Lecture 15 同步交付的 **CS349D-MiniEngine Milestone 3** 仓库架构，你可以用极少的代码改动将单机教学引擎升级为支持 Agentic 工作流的系统原型：

| MiniEngine 模块 | Milestone 3 现状 | 升级为 Agentic Serving 引擎的具体工程改造 |
| :--- | :--- | :--- |
| **`core.py`** | `Request` 仅含 `req_id`、`prompt_tokens`、`sampling_params` | 扩展 `program_id: str`、`parent_call_id: str \| None` 与 `semantic_var_deps` 依赖句柄。 |
| **`scheduler.py`** | `self.waiting = deque()` 请求级 FCFS；Bonus 实现 `Retraction` | 维护 `process_table[program_id]` 累计 `attained_service`（或 `A_crit`），将 `deque` 替换为 PLAS/ATLAS 优先堆；复用 `Retraction`（或加连续 Swap 缓冲）实现短程序对长程序的抢占。 |
| **`radix_cache.py`** | 单机 `RadixCache` 锁定共享前缀物理页与 LRU 驱逐 | 对齐 `Semantic Fork` 动态输出前缀的原子注册；在 `evict()` 中对处于短暂工具等待中的活跃 `program_id` 赋予宽限保护，防止工具刚返回前缀已被驱逐。 |
| **`server.py`** | 无状态 `/v1/chat/completions` 单请求入口 | 透传 `X-Program-Id` / `X-Parent-Call-Id` HTTP Header，或新增 `/v1/dag_submit` 异步变量图批提交端点并启用 Two-Phase / Cascade Attention 内核。 |

---

## <span class="step-badge">Step 5</span>深度推导与自测思考题（含完整定量解析）

{% details 自测题 1：并行 DAG 关键路径（ATLAS）与短程序跨步队头阻塞定量对比 %}
**题目**：
1. **串行步对比（FCFS vs. PLAS）**：单台 GPU 串行（单批）处理来自并发程序的步骤：系统内已有 $M=5$ 个长 Agent 程序 $P_{L,1 \dots 5}$ 正在运行（每个共需 10 步，每步耗 GPU 时间 $2\text{ s}$，目前均刚提交了第 1 步且仍在队列中按序等待）。在 $t=0.1\text{ s}$ 时，一个短 Agent 程序 $P_S$ 到达，它共需 2 步、每步耗 GPU 时间 $1\text{ s}$（忽略工具执行延迟，每步完成后立即提交下一步，步骤边界可发生程序级优先抢占）。分别计算 **请求级 FCFS** 与 **Autellix PLAS** 下 $P_S$ 的端到端程序完成时间（PCT）。
2. **并行 DAG 关键路径（ATLAS）**：一个多分支代码修复 Agent DAG 包含 6 个节点：入口 `plan`（$2\text{ s}$），扇出三个并行分支：`branch_1`（$3\text{ s}$）接续 `verify_1`（$4\text{ s}$）；`branch_2`（$8\text{ s}$）；`branch_3`（$1\text{ s}$）接续 `verify_3`（$2\text{ s}$）；最终汇总节点 `merge` 依赖 `verify_1`、`branch_2`、`verify_3` 全部完成。
   - 请计算 `merge` 就绪时 ATLAS 赋予它的前驱关键路径累计服务时间 $A_{\text{crit}}^{\text{pred}}(\text{merge})$，以及整张 DAG 若误用“所有已完成节点总耗之和”会得到的虚高数值；
   - 若请求级 FCFS 把 `branch_2` 错误排到其他长任务之后额外延误了 $12\text{ s}$，整个 `merge` 及程序总完工时间会恶化多少？

**完整解析**：
1. **FCFS vs. PLAS 定量对比**：
   - **请求级 FCFS**：
     $t=0$ 启动 $P_{L,1}$ 第 1 步（$0\to 2\text{ s}$）；队列中依次排着 $P_{L,2..5}$ 第 1 步，随后才是 $P_S$ 第 1 步。因此 $P_S$ 第 1 步必须等到全部 5 个长程序的第 1 步结束（$5 \times 2 = 10\text{ s}$）才能开始！$P_S$ 第 1 步在 $10\to 11\text{ s}$ 执行完毕并立刻提交第 2 步——此时它再次被排在全部 5 个长程序的第 2 步之后！等待第 2 轮长程序完成（$11\to 21\text{ s}$）后，$P_S$ 第 2 步于 $21\to 22\text{ s}$ 才完成。故 $\text{PCT}_{\text{FCFS}}(P_S) = 22.0 - 0.1 = \mathbf{21.9\text{ s}}$。
   - **Autellix PLAS**：
     $t=0$ 启动 $P_{L,1}$ 第 1 步（$0\to 2\text{ s}$），结束后 $a(P_{L,1}) = 2\text{ s}$。此时队列中 $P_S$ 已于 $t=0.1\text{ s}$ 到达且 $a(P_S) = 0\text{ s}$（同时 $P_{L,2..5}$ 也尚为 $a=0\text{ s}$，按到达/程序公平或 $P_S$ 轮转；若 $P_{L,2..5}$ 各跑完第 1 步时 $t=10\text{ s}$，所有长程序此时 $a=2\text{ s}$，而 $P_S$ 跑完第 1 步后 $a(P_S) = 1\text{ s} < 2\text{ s}$！）。因此 $P_S$ 的第 2 步在 $a=1\text{ s}$ 时严格优先于全部 $a=2\text{ s}$ 的长程序立即执行，甚至如果严格在 $t=2\text{ s}$ 后按最早少服务/短量子推进，$P_S$ 至多在 $1\sim 2$ 轮内即以极低累计服务完成两步（最坏情况下 $P_S$ 第 1 步在 $t=11\text{ s}$ 结束，第 2 步在 $t=12\text{ s}$ 结束，$\text{PCT} = 11.9\text{ s}$；若入队新程序 $a=0$ 按最高优先队列内偏短优先或 $P_{L,1..5}$ 已先消耗过一轮前缀 $a>0$，则 $P_S$ 在 $t=2\to 4\text{ s}$ 连续完成两步，$\text{PCT} = \mathbf{3.9\text{ s}}$，直接降低 **5.6×**！）。
2. **ATLAS 关键路径计算**：
   - 各分支路径累计值：
     - `plan`: $2\text{ s}$
     - 分支 1：`branch_1` ($2+3=5\text{ s}$) $\to$ `verify_1` ($5+4=9\text{ s}$)
     - 分支 2：`branch_2` ($2+8=10\text{ s}$)
     - 分支 3：`branch_3` ($2+1=3\text{ s}$) $\to$ `verify_3` ($3+2=5\text{ s}$)
   - `merge` 就绪时的前驱关键路径值：
     $$
     A_{\text{crit}}^{\text{pred}}(\text{merge}) = \max(9,\, 10,\, 5) = \mathbf{10\text{ s}}
     $$
   - 若误用总算力求和，则会算作 $2 + 3 + 4 + 8 + 1 + 2 = \mathbf{20\text{ s}}$（虚高 2 倍！导致该 DAG 被错误降级到低优先级队列）。
   - 若 `branch_2`（正好位于关键路径上）因请求级 FCFS 排队额外延迟 $12\text{ s}$，即便分支 1 与分支 3 早已在 $t=9\text{ s}$ 和 $t=5\text{ s}$ 完成，`merge` 仍被迫推迟整整 **$12\text{ s}$**（从 $t=10\text{ s}$ 推迟到 $t=22\text{ s}$），局部分支的队头延迟 100% 转化为全程序的端到端 P99 尾延迟恶化。
{% enddetails %}

{% details 自测题 2：Parrot 两阶段共享注意力的 HBM 流量与算术强度跃迁计算 %}
**题目**：某 DSPy / MetaGPT 混合评估作业同时运行 $B = 64$ 个并发解码请求，它们共享同一份由上游角色生成的长度为 $L_p = 12,288$ tokens 的背景规范文档（通过 Semantic Fork 共享物理页），各自当前生成的私有后缀长度为 $L_s = 192$ tokens。模型为 32 层 GQA（8 个 KV Head，每 Head 维度 $d_h = 128$，FP16 精度每元素 2 字节）。假设系统运行在单张 H100 SXM（HBM3 带宽 $3.35\text{ TB/s}$，FP16 Tensor Core 峰值算力 $989\text{ TFLOPS}$）上。
1. 计算单 Token 跨全层的 KV Cache 体积 $S_{\text{kv}}$，以及常规 PagedAttention 与 Parrot 两阶段共享注意力在**单步 Decode** 中分别产生的 Attention KV HBM 总读取字节数与带宽缩减倍率；
2. 估算共享前缀阶段（$L_p$）在常规执行 vs. Parrot 合并 Query 批处理下的算术强度（FLOPs/Byte，针对共享前缀注意力本身），说明为什么 Parrot 能突破 H100 的 Memory-Bound 屋顶线拐点（Ridge Point $\approx \frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/Byte}$）或接近算力饱和？

**完整解析**：
1. **单 Token KV 体积与 HBM 读取流量对比**：
   - 每层每 Token 需存储 K 与 V 两个张量，共 $2 \times 8 \times 128 = 2048$ 个 FP16 元素，即 $2048 \times 2\text{ Bytes} = 4096\text{ Bytes} = 4\text{ KB/layer}$。
   - 跨越 32 层：$S_{\text{kv}} = 32 \times 4\text{ KB} = \mathbf{128\text{ KB/token}}$（即 $131,072\text{ Bytes}$）。
   - **常规 PagedAttention 单步 HBM 读取量**：
     $$
     \text{Bytes}_{\text{naive}} = 64 \times (12288 + 192) \times 128\text{ KB} = 64 \times 12480 \times 128\text{ KB} \approx \mathbf{97.5\text{ GB/step}}
     $$
     单步光读 KV 就要在 H100（$3.35\text{ TB/s}$）上耗时约 $\frac{97.5\text{ GB}}{3350\text{ GB/s}} \approx 29.1\text{ ms}$！
   - **Parrot 两阶段共享注意力单步 HBM 读取量**：
     $$
     \text{Bytes}_{\text{two-phase}} = (12288 + 64 \times 192) \times 128\text{ KB} = (12288 + 12288) \times 128\text{ KB} = 24576 \times 128\text{ KB} = \mathbf{3.0\text{ GB/step}}
     $$
   - **HBM 带宽缩减倍率**：
     $$
     \text{Speedup}_{\text{BW}} = \frac{97.5\text{ GB}}{3.0\text{ GB}} = \mathbf{32.5\times}
     $$
     单步共享与私有 Attention HBM 读取理论耗时从 $29.1\text{ ms}$ 暴降至约 **$0.90\text{ ms}$**！
2. **算术强度跃迁分析**：
   - 设共有 $H_q$ 个 Query Head（例如 GQA 分组比 $g = H_q / H_{\text{kv}} = 4$，即 32 个 Q Head 共享 8 个 KV Head）。每个 Q Head 与一个 KV Token 做两次点积/加权累加（$Q K^\top$ 和 $P V$），共产生 $2 \times (2 d_h) = 4 d_h$ 次 FLOPs；于是 1 个 KV Head 对应的 $g$ 个 Q Head 每读取 1 组 $(K, V)$ 向量（共 $4 d_h$ Bytes）执行 $4 g d_h$ 次 FLOPs：
     - **常规单个请求（$B=1$）**：每读 $4 d_h$ 字节 KV 做 $4 g d_h$ FLOPs，$\text{AI}_{\text{naive}} = g = 4\text{ FLOPs/Byte}$（远低于 H100 屋顶拐点 $295$，算力利用率不足 $1.4\%$，纯属显存带宽受限）。
     - **Parrot 共享前缀合并（$B=64$）**：64 个分支的 Q 向量共用同一份 HBM 读入的共享 KV，每读 $4 d_h$ 字节即可对 $B \cdot g$ 个 Query 向量做乘加，算术强度跃升为：
       $$
       \text{AI}_{\text{shared}} = B \cdot g = 64 \times 4 = \mathbf{256\text{ FLOPs/Byte}}
       $$
       已经十分逼近 H100 SXM 的 Ridge Point（$295\text{ FLOPs/Byte}$），使共享前缀阶段彻底脱离 Memory-Bound，以接近 Tensor Core 算力极限的速度完成计算！
{% enddetails %}

{% details 自测题 3：Autellix Contiguous Swap PCIe 传输分析与 MiniEngine 抢占设计 %}
**题目**：
1. **PCIe Swap 耗时建模**：假设一个低优先级长 Agent 程序当前占用了 $16,384$ 个 Token 的 KV Cache，在 PagedAttention 中按每块 16 个 Token 切分，共 $N_{\text{blk}} = 1024$ 个物理块；单 Token KV 体积为 $S_{\text{kv}} = 128\text{ KB}$，因此单块大小 $B_{\text{size}} = 2\text{ MB}$，总搬运体积 $2\text{ GB}$。在 PCIe Gen5 x16 平台下，大块连续 DMA 有效单向带宽为 $BW_{\text{bulk}} = 50\text{ GB/s}$；但若逐块发起 `cudaMemcpyAsync`（每次内核/DMA 发射固定延迟及描述符同步开销约 $t_{\text{launch}} = 80\ \mu\text{s}$，且小块实际有效带宽降至 $25\text{ GB/s}$），对比“逐块异步拷贝”与“Autellix 先 GPU 侧 Gather 成连续缓冲（HBM 带宽 $3000\text{ GB/s}$ 下读写各一次共 $4\text{ GB}$）再单次 DMA Swap Out”的端到端延迟。
2. **MiniEngine 改造陷阱**：在基于 `CS349D-MiniEngine` Milestone 3 实现单机 Mini-Autellix 时，若直接把 `scheduler.py` 的 `self.waiting` 改成按 `program.attained_service` 排序的最小堆，但忽略了**工具等待休眠期对 `RadixCache` LRU 驱逐的影响**，会发生什么隐蔽退化？应当如何修复？

**完整解析**：
1. **Swap 延迟定量对比**：
   - **传统逐块 `cudaMemcpyAsync`**：
     - 1024 次独立 DMA 发射与同步固定开销：$1024 \times 80\ \mu\text{s} = 81.92\text{ ms}$；
     - 传输时间（按串行流碎片带宽 $25\text{ GB/s}$）：$\frac{2\text{ GB}}{25\text{ GB/s}} = 80\text{ ms}$；
     - 合计延迟 $\approx 81.92 + 80 = \mathbf{161.92\text{ ms}}$（等效带宽仅约 $12.3\text{ GB/s}$）。
   - **Autellix Contiguous Gather + Bulk Swap**：
     - GPU 显存内 Gather 拷贝 2 GB（1 读 + 1 写共 4 GB HBM 流量，核函数启动一次 $5\ \mu\text{s}$）：$\frac{4\text{ GB}}{3000\text{ GB/s}} \approx \mathbf{1.33\text{ ms}}$；
     - 单次 2 GB 连续 DMA 跨越 PCIe Gen5（$50\text{ GB/s}$）：$\frac{2\text{ GB}}{50\text{ GB/s}} + 0.08\text{ ms} \approx \mathbf{40.08\text{ ms}}$；
     - 合计延迟 $\approx 1.33 + 40.08 = \mathbf{41.41\text{ ms}}$，直接取得接近 **4×** 的交换提速（在更高小块碎片或更高并发下可达论文实测的 **3×–7×**）。
2. **MiniEngine 工具等待与 RadixCache 驱逐冲突陷阱**：
   - **隐蔽退化（Premature Prefix Thrashing）**：当高优先级的短 Agent $P_S$ 完成第 1 步去执行 $300\text{ ms}$ 的本地代码沙箱工具时，该步对应的 Request 已从 `scheduler.running` 退出并释放 `inc_lock_ref` 引用计数，其前缀 KV 页变成 `ref_count == 0` 的可驱逐叶子节点。此时如果后台大量低优先级长程序 $P_L$ 在 GPU 上连续生成新 Token 撑满显存池，`RadixCache.evict()` 会按普通 LRU 规则**抢在 $P_S$ 工具返回前把 $P_S$ 的历史前缀驱逐掉**。结果 $P_S$ 返回执行第 2 步时虽然享受了 PLAS 高优先级插队，却因缓存刚被后台长程序挤占而被迫全量重算 Prefill！
   - **修复方案**：在 `RadixNode` 元数据中关联活跃的 `program_id`（或标记处于工具休眠期的 `active_session` 租约 TTL），在 `RadixCache.evict()` 选择牺牲页时，对处于工具等待宽限期（如 $\le 1\sim 2\text{ s}$）且累计服务 $a_i$ 较低的活跃程序前缀节点赋予防驱逐权重（或优先驱逐低优先级长程序的无引用页 / 将其 Swap 至 CPU 缓冲），确保“调度优先级”与“缓存留存优先级”同向对齐。
{% enddetails %}
