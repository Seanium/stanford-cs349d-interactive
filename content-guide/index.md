**Stanford CS349D（Spring 2026）：AI Inference Infrastructure** 是一门聚焦大规模大模型与 Agentic AI 生产级推理基础设施的研究生研讨与系统构建课程。课程以“单卡物理屋脊点 → 单实例引擎调度 → 分布式集群分离与多租户”为主线，通过 **19 讲（共 48 篇前沿论文、1 场工业界特邀报告、2 次作业辅导与 1 场项目答辩）** 与递增式实战引擎 **CS349D-MiniEngine**（4 个全量向后兼容的工程里程碑），系统拆解推理服务的吞吐、尾延迟（TTFT / TPOT / TBT）与成本帕累托边界。

<div class="intuition-box">

<div class="box-label">课程核心机制 · Research Seminar × Mini Serving Engine</div>

CS349D 不设纸质教材，全部教学围绕顶会原论文（OSDI / SOSP / NSDI / ASPLOS / MLSys / ICML / NeurIPS）与可运行的推理引擎代码库展开：

- **课前与课堂闭环**：多数讲次用于必读论文（Required Readings）的深度研讨。学生须在每讲课前精读论文并在 **Gradescope** 提交简短摘要；每讲指派 **2 名学生**引入论文并主持讨论，另指派 **2 名学生**负责整理课堂技术笔记。
- **工业界视角**：课程穿插一线工业界专家特邀报告（第 8 讲由 RadixArk 创始人 **Ying Sheng** 主讲 SGLang 生产架构演进）。
- **暂定评分构成**：工程作业（MiniEngine Coursework）**50%** + 领读一讲论文（Leading a lecture）**25%** + 课堂参与讨论（In-class participation）**25%**。
- **兼容式工程约束**：MiniEngine 提供起始代码框架、基准压测脚本与共享实验环境，后续里程碑必须在保留全部前置特性且不引入精度退化的前提下叠加新机制。

</div>

## 一、教学团队与开课安排（Staff & Logistics）

- **授课时间**：每周一、周三（Mon/Wed）**1:30 PM – 2:50 PM**（Spring 2026：2026 年 3 月 30 日 – 6 月 3 日，共 10 周；5 月 25 日 Memorial Day 停课）
- **上课地点**：Stanford **[Building 160, Room 124 (160-124)](https://campus-map.stanford.edu/?srch=160-124#)**

| 角色 | 姓名 | 主页链接 | 答疑时间（Office Hours）与地点 |
| :--- | :--- | :--- | :--- |
| **主讲教师**（Instructor） | **Christos Kozyrakis** | [web.stanford.edu/~kozyraki](https://web.stanford.edu/~kozyraki/) | 周一（Mon）4:30 PM – 5:30 PM · Gates Hall 444 |
| **助教**（Teaching Assistant） | **Zhiqiang Xie** | [zhiqiangxie.com](https://zhiqiangxie.com/) | 周三（Wed）3:00 PM – 4:00 PM · Gates 418 |
| **助教**（Teaching Assistant） | **Swapnil Gandhi** | [swapnilgandhi.com](https://swapnilgandhi.com/) | 周五（Fri）2:00 PM – 3:00 PM · Gates 418 |

---

## 二、现代 AI 推理六层系统栈与交互研究地图

生产级 LLM 推理集群并非孤立的 `model.forward()` 循环，而是横跨**程序级控制流、全局路由、迭代级调度、分层显存面、底层算子与跨节点隔离**的六层系统栈。CS349D 的全部 19 讲与 4 个 MiniEngine 里程碑精确落在这六个架构界面上：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. Client, Agentic Control Flow & RL Rollout Layer (应用与程序级控制流)         │
│    OpenAI SSE 流式接口 · 多轮会话 · 工具调用 DAG · RL 异步 Rollout 循环          │
│    ──▶ L15 (Autellix/Parrot/MetaGPT/DSPy) · L16 (Cartridges/mem0/MemGPT/ACE) │
│    ──▶ L17 (HybridFlow veRL / RLHFuse / DeepSeek-R1)                         │
├──────────────────────────────────────────────────────────────────────────────┤
│ 2. Global Routing & Admission Layer (集群前缀感知路由与 SLO 准入)               │
│    前缀亲和调度 · 多模型成本-准确率路由 · 确定性延迟边界准入控制                  │
│    ──▶ L01 (Clockwork 确定性准入) · L14 (Preble E2 路由 / LLMSELECTOR)         │
├──────────────────────────────────────────────────────────────────────────────┤
│ 3. Engine Scheduler & Speculation Layer (单实例调度核心 — MiniEngine 靶点)     │
│    Iteration-Level 连续批 · Chunked Prefill · 投机验证 · 抢占恢复 Retraction    │
│    ──▶ L03 (vLLM/SGLang) · L05 (Orca/Clipper) · L07 (Speculative/SpecInfer)  │
│    ──▶ L08 (SGLang/RadixArk 零开销 CPU 调度) · M1 / M3 (scheduler.py)          │
├──────────────────────────────────────────────────────────────────────────────┤
│ 4. KV Cache & Tiered Memory Plane (分页虚拟化 / Radix / 分层存储面)            │
│    虚拟分页块表 · Radix 前缀树 · GPU HBM ⇄ Host DRAM ⇄ SSD/RDMA 缓存池         │
│    ──▶ L03 (PagedAttention/RadixAttention) · L09 (Mooncake/CacheGen/Strata)  │
│    ──▶ L11 (Marconi 混合态缓存) · M2 (kv_memory_pool.py) · M3 (radix_cache)    │
│    ──▶ M4 Track 1 (HiCache GPU+CPU 分层缓存)                                  │
├──────────────────────────────────────────────────────────────────────────────┤
│ 5. Attention, MoE & Graph Execution Kernels (算子内核与编译执行层)             │
│    IO-Aware Tiling · Ragged/Paged 内核 · MLA+DSA 稀疏 · 常驻 MoE 融合核        │
│    ──▶ L10 (FlashAttention 1–4 / FlashInfer) · L11 (DeepSeek-V3.2 / Mamba)   │
│    ──▶ L12 (MegaScale-Infer / Helix / FlashMoE) · M2 (torch.compile/Graph)   │
├──────────────────────────────────────────────────────────────────────────────┤
│ 6. Parallelism, PD Disaggregation & GPU OS Multi-Tenancy (跨卡互联与多租户)    │
│    DP/TP/PP/SP 动态切换 · Prefill/Decode 物理分离 (NIXL) · TPC/显存气球        │
│    ──▶ L02 (FlexFlow/Alpa/LoongServe/Arctic) · L06 (DistServe/Splitwise/     │
│        SarathiServe/Dynamo) · L18 (LithOS / Prism kvcached / Fork in Road)   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 交互操作指南：按系统层次筛选课程模块

使用下方交互研究地图顶部的 **5 组过滤标签**，观察推理瓶颈如何沿系统栈逐层传导并切换至对应章节：

- 切换至 **引擎与分离 (L1–6)**：聚焦单机与集群的基本执行范式（并行切分、连续批处理、PagedAttention 与 PD 物理分离）；
- 切换至 **解码/访存/MoE (L7–12)**：聚焦突破 HBM 带宽墙与长上下文容量的核心机制（投机解码、跨层缓存、FA1–4 内核、混合架构与 MoE 解耦）；
- 切换至 **路由/Agent/RL/多租户 (L14–18)**：聚焦请求之上与多模型之间的全局编排（前缀路由、程序级调度、长期记忆、RL Rollout 与 GPU 虚拟化）；
- 切换至 **MiniEngine (M1–4)**：直达四个递增式工程里程碑的源码拆解与基准调优指南。

<div data-widget="cs349d-roadmap"></div>

### 三条定向攻克路径（Learning Tracks）

依据工程或研究方向，全站 20 个独立章节可拆为三条并行的精学路径：

<div class="guide-hero-grid">
<div class="guide-card accent-blue">

<div class="guide-card-title">Track A · Inference Engine（推理引擎内核）</div>

聚焦单卡/单实例访存带宽、显存利用率与内核启动开销：

1. [L01 导论与论文阅读法](lec01-introduction/) → [L05 Orca 迭代级批处理](lec05-batching/)
2. [L03 vLLM & SGLang](lec03-serving-engines/) → [L08 SGLang 工业演进](lec08-sglang-guest/)
3. [L07 投机解码与 SpecInfer](lec07-speculative-decoding/) → [L10 FlashAttention 1–4 & FlashInfer](lec10-efficient-attention/)
4. [L11 混合架构与 DeepSeek DSA](lec11-hybrid-llms/)
5. 工程闭环：[M1](milestone1-batching/) → [M2](milestone2-paged-kv/) → [M3](milestone3-chunked-radix/) → [M4](milestone4-advanced/)

</div>
<div class="guide-card accent-green">

<div class="guide-card-title">Track B · Distributed Systems（分布式集群与多租户）</div>

聚焦跨节点并行切分、Prefill-Decode 池化分离与多租户隔离：

1. [L02 多维并行与 Arctic 动态切换](lec02-parallelism/)
2. [L06 DistServe / Splitwise / Dynamo PD 分离](lec06-disaggregation/)
3. [L09 Mooncake / CacheGen / Strata 分层缓存](lec09-context-management/)
4. [L12 MegaScale-Infer / Helix / FlashMoE](lec12-moe-serving/)
5. [L14 Preble 前缀路由](lec14-routing-balancing/) → [L18 LithOS & Prism 多租户](lec18-multitenancy/)

</div>
<div class="guide-card accent-amber">

<div class="guide-card-title">Track C · Agent & RL Infra（Agentic 工作流与 RL 底座）</div>

聚焦多步程序级调度、长期上下文压缩与强化学习后训练底座：

1. [L03 SGLang 前端编程与 Radix 复用](lec03-serving-engines/)
2. [L14 LLMSELECTOR 路由](lec14-routing-balancing/) → [L15 Autellix & Parrot 调度](lec15-agentic-workflows/)
3. [L16 Cartridges / mem0 / MemGPT / ACE 记忆体系](lec16-memory/)
4. [L17 HybridFlow (veRL) / RLHFuse / DeepSeek-R1](lec17-rl-serving/)
5. 实操进阶：[M3 Radix 前缀复用](milestone3-chunked-radix/) + [M4 HiCache / 投机解码](milestone4-advanced/)

</div>
</div>

---

## 三、第一性原理数学底座：SLA、Roofline 推导与两阶段物理墙

传统静态 DNN 服务引擎（如 L01 选读的 Clockwork）针对固定输入输出形状与无跨步持久状态的单次前向推理设计；而自回归大语言模型将单次请求撕裂为物理特性截然相反的 **Prefill** 与 **Decode** 两阶段，且输出长度 $L_{\text{out}}$ 在采样出 `EOS` 前未知。全课程所有算法与系统设计，都可以直接还原为以下一组硬件第一性原理方程。

<div class="formula-card">

<div class="box-label">Core Equations · 服务 SLA 指标、硬件屋脊点与两阶段算术强度</div>

**1. 延迟分解与有效吞吐（输入长度 $L_{\text{in}}$，输出长度 $L_{\text{out}}$，第 $k$ 个输出 token 生成时刻 $t_k$）：**

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r), \qquad T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}, \qquad T_{\text{TBT}, k}(r) = t_k - t_{k-1} \;\; (k \ge 2)$$

$$T_{\text{E2E}}(r) = T_{\text{TTFT}}(r) + \sum_{k=2}^{L_{\text{out}}} T_{\text{TBT}, k}(r), \qquad \text{Goodput} = \frac{1}{\Delta t} \sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]$$

**2. GPU 硬件屋脊点（Ridge Point）与单 Token KV Cache 体积：**

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}} \quad \left(\text{H100 SXM5 BF16: } \frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/B};\;\; \text{GCP L4 FP16: } \frac{121\text{ TFLOPS}}{300\text{ GB/s}} \approx 403\text{ FLOPs/B}\right)$$

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

**3. 两阶段算术强度对比（参数量 $P$，BF16 权重体积 $2P$ 字节，批大小 $B$，平均历史上下文长度 $S$）：**

$$I_{\text{prefill}} \approx \frac{2 P L_{\text{in}}}{2P + \text{Activations}} \approx L_{\text{in}} \qquad \text{vs.} \qquad I_{\text{decode}}(B, S) \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

**4. 临界批大小 $B^*$、临界上下文长度 $S_{\text{crit}}$ 与显存容量硬边界：**

$$B^* = \frac{2 P \cdot I^*}{2P - I^* \cdot S \cdot C_{\text{KV}}}, \qquad S_{\text{crit}} = \frac{2P}{I^* \cdot C_{\text{KV}}}, \qquad \lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2 P}{S \cdot C_{\text{KV}}}, \qquad 2P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$$

</div>

{% details 完整公式推导：从矩阵乘 FLOPs 与 HBM 访存量导出两阶段 Roofline、临界边界与全课程优化映射 %}

**Step 1 · 线性层与注意力计算量（FLOPs）拆分**

对参数量为 $P$ 的密集 Transformer 模型（忽略嵌入表与归一化等小项），每个权重参数在一次矩阵乘-累加（MAC）中贡献 $2$ FLOPs（$1$ 次乘法 + $1$ 次加法）。因此每处理 $1$ 个 token，QKV/O 投影与 FFN 线性层的总计算量约为 $2P$ FLOPs：

- **Prefill 阶段**（单请求并行输入 $L_{\text{in}}$ 个 token，因果掩码保留下三角一半元素）：
  $$\text{FLOPs}_{\text{prefill}} \approx 2 P L_{\text{in}} + 2 \cdot n_{\text{layers}} \cdot d_{\text{model}} \cdot L_{\text{in}}^2$$
  在中等长度（如 $L_{\text{in}} \le 8\text{K}$）下，线性层 $2PL_{\text{in}}$ 主导；当 $L_{\text{in}}$ 增至数十万时，$O(L_{\text{in}}^2)$ 注意力项开始反超线性层，这也是 L02 序列并行与 L10/L11 稀疏注意力的直接诱因。
- **Decode 阶段**（批大小 $B$，每个请求历史长度为 $S$，每步生成 $B$ 个新 token）：
  $$\text{FLOPs}_{\text{decode}}(B, S) \approx 2 P B + 4 \cdot n_{\text{layers}} \cdot d_{\text{model}} \cdot B \cdot S$$
  线性层权重复用次数等于批大小 $B$；注意力部分每个新 Query 仅需与自身请求的 $S$ 个历史 Key/Value 做向量-矩阵乘（无法跨请求复用 KV）。

**Step 2 · HBM 访存字节数（Bytes）与单步耗时方程**

假设 BF16/FP16 精度（每参数 $2$ 字节，权重总重 $2P$ 字节）：

- **Prefill 访存**：权重从 HBM 载入一次（$2P$ 字节），激活张量写回量相对远小于 $2P$（配合 L10 FlashAttention 在片上 SRAM 融合 $O(L_{\text{in}}^2)$ 注意力矩阵，避免写回 HBM），故：
  $$I_{\text{prefill}} = \frac{\text{FLOPs}_{\text{prefill}}}{\text{Bytes}_{\text{prefill}}} \approx \frac{2 P L_{\text{in}}}{2P + \text{Activations}} \approx L_{\text{in}}$$
  只要 $L_{\text{in}} > I^*$（H100 上仅需约 $295$ 个 token），即便 $B = 1$ 也已饱和 Tensor Core。
- **Decode 访存**：每步须完整流式读取 $2P$ 字节权重，并读取全部 $B$ 个请求的历史 KV Cache（$B \cdot S \cdot C_{\text{KV}}$ 字节）外加写回 $B \cdot C_{\text{KV}}$ 字节新 KV（在 $S \gg 1$ 时可忽略写入项），因此线性层主导的解码算术强度与 Roofline 单步耗时下界为：
  $$I_{\text{decode}}(B, S) \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}, \qquad T_{\text{step}}(B, S) \approx \max\!\left(\frac{2PB}{\Pi_{\text{peak}}},\; \frac{2P + B \cdot S \cdot C_{\text{KV}}}{\beta_{\text{HBM}}}\right)$$
  当 $B = 1$ 时，$I_{\text{decode}}(1, S) < 1\text{ FLOP/B}$，H100 的 Tensor Core 理论利用率上限为：
  $$\eta_{\text{H100}}(B=1) = \frac{I_{\text{decode}}(1, S)}{I^*_{\text{H100}}} < \frac{1}{295} \approx 0.34\%$$

**Step 3 · 求解临界批大小 $B^*$ 与临界上下文长度 $S_{\text{crit}}$**

令 $I_{\text{decode}}(B^*, S) = I^*$（计算时间恰好等于显存读取时间）：

$$\frac{2 P B^*}{2 P + B^* \cdot S \cdot C_{\text{KV}}} = I^* \implies 2 P B^* = 2 P I^* + B^* I^* S C_{\text{KV}}$$

移项合并含 $B^*$ 项：

$$B^* \left(2P - I^* \cdot S \cdot C_{\text{KV}}\right) = 2 P I^* \implies B^* = \frac{2 P I^*}{2P - I^* \cdot S \cdot C_{\text{KV}}}$$

要使有限正整数批大小 $B^* > 0$ 存在，分母必须严格大于 $0$，即上下文长度必须严格小于临界长度 $S_{\text{crit}}$：

$$2P - I^* \cdot S \cdot C_{\text{KV}} > 0 \iff S < S_{\text{crit}} \equiv \frac{2P}{I^* \cdot C_{\text{KV}}}$$

当 $S \ge S_{\text{crit}}$ 时，将 $I_{\text{decode}}(B, S)$ 分子分母同除以 $B$：

$$I_{\text{decode}}(B, S) = \frac{2P}{\frac{2P}{B} + S \cdot C_{\text{KV}}} \xrightarrow{B \to \infty} \frac{2P}{S \cdot C_{\text{KV}}} \le I^*$$

这意味着在长上下文区，**单纯靠增大批大小 $B$ 在数学上永远无法使 Decode 跨过屋脊点**——因为每增加一个请求，权重读取虽然被分摊了，但该请求自带的 $S \cdot C_{\text{KV}}$ 字节历史 KV 读取量与计算量同步线性增长。

**Step 4 · 方程各项与 CS349D 全课程机制的一一映射**

| 公式物理项 | 瓶颈含义 | 课程对应的核心系统与算法武器 |
| :--- | :--- | :--- |
| 增大有效批大小 $B$ | 摊薄每步 $2P$ 权重读取成本 | **L05** Orca 连续批、**L03/M2** PagedAttention、**L07/M4** 投机解码（用单步验证 $K$ 个草稿 token 等效抬升 $B$） |
| 压缩单 token KV 体积 $C_{\text{KV}}$ | 抬高临界上下文 $S_{\text{crit}}$ 与显存容量 $B_{\max}$ | **L09** CacheGen 压缩、**L11** DeepSeek MLA 低秩投影 & 线性状态 SSM、**L16** Cartridges KV 压缩 |
| 削减有效历史长度 $S_{\text{eff}}$ | 跳过冗余前缀计算与非活跃 KV 读取 | **L03/M3** RadixAttention、**L09/M4** Mooncake/HiCache、**L11** DeepSeek DSA 细粒度稀疏、**L14** Preble 前缀路由 |
| 降低每步激活权重 $P_{\text{active}}$ | 削减单步必读权重量 | **L12** MoE 稀疏专家（MegaScale-Infer / Helix / FlashMoE） |
| 隔离 $I_{\text{prefill}}$ 与 $I_{\text{decode}}$ | 避免算力密集型 Prefill 堵塞带宽受限型 Decode | **L06** DistServe / Splitwise / Dynamo PD 分离、**L06/M3** Chunked Prefill、**L02** Arctic 动态并行切换 |

{% enddetails %}

<div class="compare-grid">
<div class="compare-card">

#### Prefill 阶段 · Compute-Bound（计算受限）

- **硬件特征**：单个长提示词（$L_{\text{in}} > I^*$）即可形成大型 GEMM，权重读取一次可被数百至数万 token 复用，算力易饱和。
- **指标压力**：直接主导 **TTFT**。若与在跑 Decode 请求无约束同卡混批，一次长 Prefill 会独占全部 SM，给所有同卡 Decode 请求注入数百毫秒的 **TBT 尖峰**。
- **核心优化**：Prefix / Radix Cache 跳过重复前缀计算（L03, L09, M3）、Chunked Prefill 切块稳态混批（L06, M3）、序列并行压缩超长上下文延迟（L02）。

</div>
<div class="compare-card">

#### Decode 阶段 · Memory-Bandwidth & Capacity Wall（双显存墙）

- **硬件特征**：每步仅产出 $B$ 个新 token（GEMV / 瘦矩阵乘），却每步必须流式扫描全部 $2P$ 权重与 $B \cdot S \cdot C_{\text{KV}}$ 历史缓存；$B=1$ 时 H100 算力利用率不足 **0.34%**。
- **指标压力**：直接主导 **TPOT / TBT** 与单节点最大并发容量 $B_{\max}$。
- **核心优化**：Continuous Batching + PagedAttention 扩大 $B$（L03, L05, M1/M2）、投机解码变相抬高单步复用度（L07, M4）、PD 分离独占带宽池（L06）、MLA/DSA/CacheGen/MoE 削减每步访存字节（L09, L11, L12）。

</div>
</div>

<div class="intuition-box">

<div class="box-label">核心权衡 · 为什么 Raw Throughput 最大化不等于 Goodput 最优？</div>

增大批大小 $B$ 会同时沿着两个相反方向推动系统状态：一方面抬高 $I_{\text{decode}}(B, S)$、拉升 GPU 原始输出 tokens/s；另一方面拉长准入排队耗时 $T_{\text{queue}}$ 并增加每步 KV 扫描时间 $T_{\text{TPOT}}$。一旦任一指标越过 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$ 边界，违约请求对有效吞吐的贡献直接归零（$\text{Goodput} \to 0$）。从 L01 Clockwork 到 L18 Prism，整门课程的统一目标都是在**严格尾延迟 SLO 约束内最大化单位硬件成本的 Goodput**。

</div>

---

## 四、Spring 2026 完整 19 讲日程、48 篇论文与双版本章节索引

下表完整保留 Stanford CS349D Spring 2026 官方日程（`schedule.js`）的全部 **19 讲**（含 5 月 25 日 Memorial Day 停课日）、**29 篇必读论文（Required）**、**19 篇选读论文（Optional）**、**4 大里程碑截止时间**，并直连全站 **20 个独立章节**的**交互精学版**（当前版本）与**完整精译版**。

| 模块 | 讲次与日期 | 课程主题（Topic） | 必读（Required, 29 篇）与选读（Optional, 19 篇） | 截止日期 | 精学版 / 精译版 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **模块 I**<br>并行与引擎 | **L01**<br>Mon Mar 30 | **Introduction**<br>推理导论与论文阅读法 | **必读**：[How to Read a Paper](https://dl.acm.org/doi/10.1145/1273445.1273458)<br>**选读**：[Efficient LLM Serving Survey](https://dl.acm.org/doi/full/10.1145/3754448), [Clockwork](https://www.usenix.org/conference/osdi20/presentation/gujarati) | — | [L01 精学版](lec01-introduction/)<br>[L01 精译版](../lec01-introduction/) |
| **模块 I** | **L02**<br>Wed Apr 1 | **Parallelism**<br>分布式推理并行 | **必读**：[FlexFlow](https://arxiv.org/abs/1807.05358), [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)<br>**选读**：[LoongServe](https://dl.acm.org/doi/10.1145/3694715.3695948), [Alpa](https://arxiv.org/pdf/2201.12023), [Arctic](https://arxiv.org/abs/2507.11830) | — | [L02 精学版](lec02-parallelism/)<br>[L02 精译版](../lec02-parallelism/) |
| **模块 I** | **L03**<br>Mon Apr 6 | **Serving Engines**<br>现代推理服务引擎 | **必读**：[PagedAttention](https://arxiv.org/abs/2309.06180), [SGLang](https://arxiv.org/abs/2312.07104) | — | [L03 精学版](lec03-serving-engines/)<br>[L03 精译版](../lec03-serving-engines/) |
| **模块 IV**<br>作业辅导 | **L04**<br>Wed Apr 8 | **Programming Assignment Meeting 1**<br>工程作业辅导课 1 | *MiniEngine M1 架构对齐与基准评测辅导* | — | [M1 精学版](milestone1-batching/)<br>[M1 精译版](../milestone1-batching/) |
| **模块 I** | **L05**<br>Mon Apr 13 | **Batching**<br>批处理与迭代级调度 | **必读**：[Orca](https://www.usenix.org/conference/osdi22/presentation/yu), [Clipper](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw) | — | [L05 精学版](lec05-batching/)<br>[L05 精译版](../lec05-batching/) |
| **模块 I** | **L06**<br>Wed Apr 15 | **Disaggregation**<br>Prefill-Decode 分离与混批 | **必读**：[DistServe](https://arxiv.org/abs/2401.09670), [Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)<br>**选读**：[SplitWise](https://arxiv.org/abs/2311.18677), [SarathiServe](https://www.usenix.org/conference/osdi24/presentation/agrawal) | — | [L06 精学版](lec06-disaggregation/)<br>[L06 精译版](../lec06-disaggregation/) |
| **模块 II**<br>解码与访存 | **L07**<br>Mon Apr 20 | **Speculative Decoding**<br>投机解码与树并行验证 | **必读**：[Speculative Decoding](https://arxiv.org/abs/2211.17192), [SpecInfer](https://arxiv.org/abs/2305.09781) | **Milestone 1 due** | [L07 精学版](lec07-speculative-decoding/)<br>[L07 精译版](../lec07-speculative-decoding/) |
| **模块 II** | **L08**<br>Wed Apr 22 | **SGLang (Ying Sheng, founder of RadixArk)**<br>工业界特邀报告 | *Guest Lecture（无课前必读论文）* | — | [L08 精学版](lec08-sglang-guest/)<br>[L08 精译版](../lec08-sglang-guest/) |
| **模块 II** | **L09**<br>Mon Apr 27 | **Context Management**<br>长上下文 KV 缓存管理 | **必读**：[MoonCake](https://arxiv.org/abs/2407.00079), [CacheGen](https://arxiv.org/abs/2310.07240)<br>**选读**：[Strata](https://arxiv.org/abs/2508.18572) | — | [L09 精学版](lec09-context-management/)<br>[L09 精译版](../lec09-context-management/) |
| **模块 II** | **L10**<br>Wed Apr 29 | **Efficient Attention**<br>高效注意力内核 | **必读**：[FlashAttention](https://arxiv.org/abs/2205.14135), [FlashInfer](https://arxiv.org/abs/2501.01005)<br>**选读**：[FA3](https://arxiv.org/abs/2407.08608), [FA4](https://arxiv.org/abs/2603.05451) | — | [L10 精学版](lec10-efficient-attention/)<br>[L10 精译版](../lec10-efficient-attention/) |
| **模块 II** | **L11**<br>Mon May 4 | **Hybrid LLMs**<br>混合架构与稀疏注意力 | **必读**：[Marconi](https://mlsys.org/virtual/2025/poster/3260), [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)<br>**选读**：[Mamba](https://arxiv.org/abs/2312.00752) | **Milestone 2 due** | [L11 精学版](lec11-hybrid-llms/) · [M2 精学版](milestone2-paged-kv/)<br>[L11 精译版](../lec11-hybrid-llms/) · [M2 精译版](../milestone2-paged-kv/) |
| **模块 II** | **L12**<br>Wed May 6 | **Mixture of Experts**<br>大规模 MoE 推理 | **必读**：[MegaScale-Infer](https://arxiv.org/abs/2504.02263), [Helix Parallelism](https://arxiv.org/abs/2507.07120)<br>**选读**：[Original MoE paper](https://arxiv.org/abs/1701.06538), [FlashMoE](https://arxiv.org/abs/2506.04667) | — | [L12 精学版](lec12-moe-serving/)<br>[L12 精译版](../lec12-moe-serving/) |
| **模块 IV**<br>作业辅导 | **L13**<br>Mon May 11 | **Programming Assignment Meeting 2**<br>工程作业辅导课 2 | *MiniEngine M3 分块预填充、Radix 缓存与抢占恢复辅导* | — | [M3 精学版](milestone3-chunked-radix/)<br>[M3 精译版](../milestone3-chunked-radix/) |
| **模块 III**<br>路由与 Agent | **L14**<br>Wed May 13 | **Load Balancing & Routing**<br>前缀感知路由与负载均衡 | **必读**：[Preble](https://arxiv.org/abs/2407.00023), [LLMSELECTOR](https://arxiv.org/abs/2502.14815) | — | [L14 精学版](lec14-routing-balancing/)<br>[L14 精译版](../lec14-routing-balancing/) |
| **模块 III** | **L15**<br>Mon May 18 | **Agentic Workflows**<br>Agentic 工作流编排与调度 | **必读**：[Autellix](https://arxiv.org/abs/2502.13965), [Parrot](https://arxiv.org/abs/2405.19888)<br>**选读**：[MetaGPT](https://arxiv.org/abs/2308.00352), [DSPy](https://arxiv.org/abs/2310.03714) | **Milestone 3 due** | [L15 精学版](lec15-agentic-workflows/) · [M3 精学版](milestone3-chunked-radix/)<br>[L15 精译版](../lec15-agentic-workflows/) · [M3 精译版](../milestone3-chunked-radix/) |
| **模块 III** | **L16**<br>Wed May 20 | **Memory**<br>Agent 长期记忆与压缩 | **必读**：[Cartridges](https://arxiv.org/abs/2506.06266), [mem0](https://arxiv.org/abs/2504.19413)<br>**选读**：[MemGPT](https://arxiv.org/abs/2310.08560), [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) | — | [L16 精学版](lec16-memory/)<br>[L16 精译版](../lec16-memory/) |
| *休假* | *—*<br>Mon May 25 | *Memorial Day — No Class*<br>阵亡将士纪念日停课 | — | — | — |
| **模块 III** | **L17**<br>Wed May 27 | **Reinforcement Learning**<br>大规模 RL 推理底座 | **必读**：[HybridFlow](https://arxiv.org/abs/2409.19256), [RLHFuse](https://arxiv.org/abs/2409.13221)<br>**选读**：[DeepSeek R1 Technical Report](https://arxiv.org/abs/2501.12948) | — | [L17 精学版](lec17-rl-serving/)<br>[L17 精译版](../lec17-rl-serving/) |
| **模块 III** | **L18**<br>Mon Jun 1 | **Multi-tenancy**<br>GPU 多租户与资源隔离 | **必读**：[LithOS](https://arxiv.org/abs/2504.15465), [Prism](https://arxiv.org/abs/2505.04021)<br>**选读**：[Fork in the Road](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu) | **Milestone 4 due** | [L18 精学版](lec18-multitenancy/) · [M4 精学版](milestone4-advanced/)<br>[L18 精译版](../lec18-multitenancy/) · [M4 精译版](../milestone4-advanced/) |
| **模块 IV**<br>期末答辩 | **L19**<br>Wed Jun 3 | **Project Presentations**<br>期末项目展示与答辩 | *学生 M4 高阶特性与自主提案成果汇报* | — | [M4 & L19 精学版](milestone4-advanced/)<br>[M4 & L19 精译版](../milestone4-advanced/) |

> **官方日程说明**：课程官网标注 *Readings may be updated closer to each class date*；L04 与 L13 两次编程作业辅导课及 L19 期末展示已并入对应 MiniEngine 里程碑实战章节深度展开。

---

## 五、CS349D-MiniEngine 实战工程体系（Coursework & 4 Milestones）

Mini Serving Engine 实战项目的核心目标是让学生在理解前沿论文的同时，亲手在共享 GPU 环境中构建出一个在真实负载下具备良好吞吐与尾延迟表现的最小可行推理引擎。**所有里程碑在同一份代码库上递增叠加，后续特性必须与前置特性保持全量兼容**。

### 课程主页暂定规划 vs Spring 2026 MiniEngine 实战落地对照

| 里程碑 | 截止与配套讲次 | 课程官网大纲暂定方向（Tentative） | Spring 2026 `CS349D-miniengine` 实战核心与章节入口 |
| :--- | :--- | :--- | :--- |
| **Milestone 1** | L04 辅导<br>L07 (Apr 20) 截止 | Data parallelism and tensor parallelism — 提升吞吐并支持更大模型 | GCP L4 环境部署、`miniengine/` 全源码拆解、将单请求 `baseline` 升级为 `batched` 连续批处理 → [M1 精学版](milestone1-batching/) |
| **Milestone 2** | L11 (May 4) 截止 | Continuous batching and PagedAttention — 提升显存与算力利用率 | 预分配静态分页池 `kv_memory_pool.py`（含 Page 0 Scratch Sink）、Packed Varlen Prefill、PagedAttention、`torch.compile` 与 CUDA Graphs → [M2 精学版](milestone2-paged-kv/) |
| **Milestone 3** | L13 辅导<br>L15 (May 18) 截止 | Context caching and chunked prefill — 降低延迟并提升吞吐 | `--prefill-chunk-size` 分块预填充压制激活峰与 TBT 尖峰、`radix_cache.py` 基数树前缀复用、Decode OOM Retraction 抢占恢复 → [M3 精学版](milestone3-chunked-radix/) |
| **Milestone 4** | L18 (Jun 1) 截止<br>L19 (Jun 3) 展示 | Advanced feature — 投机解码、分层上下文缓存、PD 分离或自主提案 | 三选一高阶挑战：Track 1 GPU+CPU 分层缓存（HiCache）、Track 2 投机解码（Qwen3-0.6B / EAGLE-3）、Track 3 自主提案（含 PD 分离等） → [M4 精学版](milestone4-advanced/) |

### MiniEngine 端到端数据流与三轨基准评测

默认以纯 PyTorch 手写的 `Qwen/Qwen3-4B-Instruct-2507`（36 层、GQA 8 KV Heads、$d_{\text{head}} = 128$）对外暴露 OpenAI `/v1/chat/completions` SSE 流式接口：

```text
Client (curl / benchmark) ──▶ FastAPI Server (miniengine/server.py)
                                       │
                                       ▼
                              Scheduler Thread (miniengine/scheduler.py)  ◀── 调度与批处理核心
                                       │
                                       ▼
                Engine (engine.py) ──▶ Qwen3 Model (model.py) + Sampler (sampler.py)
                       │
                       ├──▶ KVMemoryPool (kv_memory_pool.py, M2+: 静态分页池 + Page 0 Sink)
                       └──▶ RadixCache   (radix_cache.py, M3+: 基数树前缀复用 + LRU 淘汰)
```

| 评测基准脚本 | 负载来源与测试维度 | 验证目标 |
| :--- | :--- | :--- |
| `benchmark/bench_serving.py` | WildChat-1M 采样（默认 `--input-len 1024 --output-len 512 --randomness 0.5`），支持闭环并发扫描（`1,2,4,8,16,32`）与开环泊松到达（`--request-rate`） | 输出 TTFT p50/p99、TPOT p50/p99、Completion Latency 与 Generation Throughput (tok/s) |
| `benchmark/bench_accuracy.py` | 异步 HTTP 发送 **MMLU**（默认 200 题）与 **GSM8K**（默认 100 题） | 回归校验批处理、分页、分块、缓存与投机解码均无数值或精度退化 |
| `benchmark/bench_cache.py` | `shared`（共享长系统提示词 + 独立尾部）与 `multiturn`（多轮对话历史累积）双模式 | 量化开启 Radix / HiCache 后的 Hit Rate、TTFT 降幅与端到端 Wall Time 加速比 |

---

## 六、第一性原理定量自测（Worked Engineering Exercises）

进入第 1 讲和 MiniEngine 源码前，建议先独立完成以下三道紧扣 Roofline、Goodput 与显存容量的定量推导，再展开参考解答核对中间步骤。

{% details 自测题 1：临界批大小 $B^*$ 与临界上下文长度 $S_{\text{crit}}$ —— Decode 何时永久陷入带宽墙？ %}

**问题设定**

在 **NVIDIA H100 SXM5**（BF16 峰值 $\Pi_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $\beta_{\text{HBM}} = 3.35\text{ TB/s}$，屋脊点 $I^* \approx 295\text{ FLOPs/Byte}$）上，忽略跨卡通信开销，对比部署以下两种 BF16 模型：

1. **Qwen3-4B（MiniEngine 默认模型）**：$P = 4 \times 10^9$（权重 $2P = 8 \times 10^9\text{ B}$），$n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$b_{\text{dtype}} = 2\text{ B}$。
2. **Llama-3 70B（4×H100 TP=4 理想无通信参考）**：$P = 70 \times 10^9$（总权重 $2P = 140 \times 10^9\text{ B}$），$n_{\text{layers}} = 80$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$b_{\text{dtype}} = 2\text{ B}$。

求：（1）两模型的单 token KV 体积 $C_{\text{KV}}$ 与临界上下文长度 $S_{\text{crit}}$；（2）在短上下文 $S = 512$ 与长上下文 $S = 32{,}768$ 下各自的临界批大小 $B^*$（若不存在有限解，求算术强度渐近上限 $\lim_{B \to \infty} I_{\text{decode}}$）。

**完整推导与解答**

1. **单 Token KV 体积 $C_{\text{KV}}$（精确字节）**：
   - Qwen3-4B：
     $$C_{\text{KV}}^{(4\text{B})} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$
   - Llama-3 70B：
     $$C_{\text{KV}}^{(70\text{B})} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$

2. **临界上下文长度 $S_{\text{crit}} = \frac{2P}{I^* \cdot C_{\text{KV}}}$**：
   - Qwen3-4B：
     $$S_{\text{crit}}^{(4\text{B})} = \frac{8 \times 10^9\text{ B}}{295 \times 147{,}456\text{ B}} = \frac{8 \times 10^9}{43{,}499{,}520} \approx 184\text{ tokens}$$
   - Llama-3 70B：
     $$S_{\text{crit}}^{(70\text{B})} = \frac{140 \times 10^9\text{ B}}{295 \times 327{,}680\text{ B}} = \frac{140 \times 10^9}{96{,}665{,}600} \approx 1{,}448\text{ tokens}$$

3. **$S = 512$ 与 $S = 32{,}768$ 下的 $B^*$ 与渐近天花板**：
   - **Qwen3-4B**：因为 $512 > 184$ 且 $32{,}768 > 184$，两种场景下分母 $2P - I^* \cdot S \cdot C_{\text{KV}} < 0$，**均不存在有限 $B^*$**。其算术强度渐近上限分别为：
     - $S = 512$（单请求 KV 体积 $512 \times 147{,}456 = 75{,}497{,}472\text{ B} = 72\text{ MiB}$）：
       $$\lim_{B\to\infty} I_{\text{decode}}(B, 512) = \frac{8 \times 10^9}{75{,}497{,}472} \approx 106.0\text{ FLOPs/B} < 295$$
     - $S = 32{,}768$（单请求 KV 体积 $32{,}768 \times 147{,}456 = 4{,}831{,}838{,}208\text{ B} = 4.5\text{ GiB}$）：
       $$\lim_{B\to\infty} I_{\text{decode}}(B, 32{,}768) = \frac{8 \times 10^9}{4{,}831{,}838{,}208} \approx 1.66\text{ FLOPs/B} \ll 295$$
   - **Llama-3 70B**：
     - $S = 512 < 1{,}448$（单请求 KV 体积 $512 \times 327{,}680 = 167{,}772{,}160\text{ B} = 160\text{ MiB}$）：
       $$B^*(512) = \frac{140 \times 10^9 \times 295}{140 \times 10^9 - 295 \times 167{,}772{,}160} = \frac{4.13 \times 10^{13}}{9.0507 \times 10^{10}} \approx 456.3 \implies B^* = 457$$
     - $S = 32{,}768 > 1{,}448$（单请求 KV 体积 $32{,}768 \times 327{,}680 = 10{,}737{,}418{,}240\text{ B} = 10\text{ GiB}$），无有限解，渐近天花板为：
       $$\lim_{B\to\infty} I_{\text{decode}}(B, 32{,}768) = \frac{140 \times 10^9}{10{,}737{,}418{,}240} \approx 13.04\text{ FLOPs/B} \ll 295$$

**系统结论**：参数量更小的模型（如 4B）因 $2P$ 更小，反而比 70B 模型更早（$184$ tokens vs $1{,}448$ tokens）被 KV 带宽锁死在 Memory-Bound 区域。因此，降低每 token KV 访存量的技术（PagedAttention、MLA/DSA、CacheGen、Radix 共享）并非超大模型专属，而是全尺度推理引擎的刚性基础设施。

{% enddetails %}

{% details 自测题 2：Prefill 混批阻塞如何摧毁 Goodput —— Chunked Prefill 与 PD 分离的边界 %}

**问题设定**

单张 GPU 正稳态服务 $B = 16$ 个 Decode 阶段请求（纯 Decode 单步耗时 $T_{\text{TPOT}}^{\text{base}} = 18\text{ ms/token}$，每个请求剩余待生成 $L_{\text{rem}} = 20$ 个 token）。此时新到达 $1$ 个长度 $L_{\text{in}} = 8{,}192$ tokens 的长提示词请求 $r_{\text{new}}$，单卡完整执行该 Prefill 耗时 $T_{\text{prefill}} = 320\text{ ms}$。系统 SLO 设定为：

$$\text{SLO}_{\text{TTFT}} = 500\text{ ms}, \qquad \text{SLO}_{\text{TPOT}} = 30\text{ ms/token}, \qquad \max_k T_{\text{TBT}, k} \le 80\text{ ms}$$

对比以下两种策略在该 20 步窗口内对全部 $17$ 个请求（$16$ Decode + $1$ 新请求）的 SLA 达成率与 Goodput 影响：

1. **策略 A（全量 Prefill 优先）**：先独占 GPU 一次性完成 $r_{\text{new}}$ 的 $8{,}192$ tokens Prefill（$320\text{ ms}$），再恢复 $16$ 个请求的 $20$ 步 Decode。
2. **策略 B（Chunked Prefill，`chunk_size = 512`）**：将 $8{,}192$ tokens 切为 $16$ 块，每步将 $1$ 个 Prefill 块与 $16$ 个 Decode 请求混批执行（单步混批耗时 $28\text{ ms}$），后 $4$ 步恢复纯 Decode（$18\text{ ms}$）。

**完整推导与解答**

1. **策略 A（全量 Prefill 阻塞）**：
   - 新请求首字延迟：$T_{\text{TTFT}}(r_{\text{new}}) = 320\text{ ms} \le 500\text{ ms}$（达标）。
   - 在跑 $16$ 个 Decode 请求在下一输出步被迫停顿 $320\text{ ms}$，单步尖峰达到：
     $$T_{\text{TBT}}^{\max} = 320 + 18 = 338\text{ ms} \gg 80\text{ ms}$$
   - 20 步窗口平均字间延迟被拉升至：
     $$T_{\text{TPOT}} = \frac{320 + 20 \times 18}{20} = \frac{680}{20} = 34\text{ ms/token} > 30\text{ ms/token}$$
   - **结果**：全部 $16$ 个在跑请求同时违约，仅有 $1$ 个新请求达标，SLA 达成率跌至 $1/17 \approx 5.9\%$。

2. **策略 B（Chunked Prefill，对应 L06 Sarathi-Serve / M3）**：
   - 新请求须经过 $16$ 个块才能输出首字：
     $$T_{\text{TTFT}}(r_{\text{new}}) = 16 \times 28 = 448\text{ ms} \le 500\text{ ms}$$
   - 在跑 $16$ 个 Decode 请求最大单步延迟 $T_{\text{TBT}}^{\max} = 28\text{ ms} \le 80\text{ ms}$，窗口平均字间延迟：
     $$T_{\text{TPOT}} = \frac{16 \times 28 + 4 \times 18}{20} = \frac{448 + 72}{20} = 26\text{ ms/token} \le 30\text{ ms/token}$$
   - **结果**：全部 $17$ 个请求同时满足三项 SLO，SLA 达成率由 **5.9% 跃升至 100%**，有效 Goodput 提升 **17 倍**。

3. **边界分析（何时必须升级到 L06 PD 分离？）**：
   若突发到达多个 $32\text{K}$ 超长提示词（单请求需 $64$ 个 $512$-token 块），使用小块会将 $T_{\text{TTFT}}$ 推高至 $64 \times 28 = 1{,}792\text{ ms} \gg 500\text{ ms}$；调大 `chunk_size` 又会击穿 $T_{\text{TPOT}}$ 上限。当单卡时间片无法同时容纳两阶段 SLO 约束时，必须转向 **DistServe / Splitwise / Dynamo** 的集群级 Prefill-Decode 物理分离。

{% enddetails %}

{% details 自测题 3：GCP L4 24 GiB 上 MiniEngine 的静态分页池容量与并发度边界 %}

**问题设定**

在 MiniEngine 默认实验硬件 **NVIDIA L4（$M_{\text{HBM}} = 24\text{ GiB}$）** 上以 BF16 部署 `Qwen/Qwen3-4B-Instruct-2507`（保守计入模型权重与常驻缓冲区 $8.0\text{ GiB}$；$n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$b_{\text{dtype}} = 2\text{ B}$）。启动参数为 Milestone 2 典型配置：`--mode paged --mem-fraction-static 0.85 --page-size 16`（且 `kv_memory_pool.py` 保留 **Page 0** 作为 CUDA Graph 越界写隔离槽 Scratch Sink）。

求：（1）静态 KV 池 `KVMemoryPool` 的可用容量、总页数 `num_pages` 与有效可用页数；（2）在 `bench_serving.py` 默认长度（$S_{\max} = 1{,}024 + 512 = 1{,}536$ tokens）下的最大无抢占并发度 $B_{\max}$；（3）在 $S_{\max} = 8{,}192$ tokens 下，Paged KV 相比产生 35% 内部/外部碎片的连续预分配基线的并发增益。

**完整推导与解答**

1. **静态 KV 显存池页数预算（统一以 $1\text{ GiB} = 1{,}024\text{ MiB}$ 计算）**：
   - 静态显存配额：$M_{\text{static}} = 24 \times 0.85 = 20.4\text{ GiB}$。
   - 扣除权重占用 $8.0\text{ GiB}$ 后，KV 池可用显存：
     $$M_{\text{KV}} = 20.4 - 8.0 = 12.4\text{ GiB} = 12{,}697.6\text{ MiB}$$
   - 单 token 全 36 层 KV 体积为 $C_{\text{KV}} = 144\text{ KiB}$，单页（`page_size = 16`）体积：
     $$C_{\text{page}} = 16 \times 144\text{ KiB} = 2{,}304\text{ KiB} = 2.25\text{ MiB/page}$$
   - 总分配页数与有效可用页数：
     $$\text{num\_pages} = \left\lfloor \frac{12{,}697.6\text{ MiB}}{2.25\text{ MiB}} \right\rfloor = 5{,}643\text{ pages} \implies \text{有效可用页数} = 5{,}643 - 1 = 5{,}642\text{ pages}$$
     对应全局可缓存 token 上限为 $5{,}642 \times 16 = 90{,}272$ tokens。

2. **默认压测长度（$S_{\max} = 1{,}536$ tokens）下的最大并发度**：
   $$\text{pages\_per\_req} = \left\lceil \frac{1{,}536}{16} \right\rceil = 96\text{ pages} \implies B_{\max} = \left\lfloor \frac{5{,}642}{96} \right\rfloor = 58$$
   因此 `bench_serving.py` 默认扫描的最高并发 `32` 可全部稳健驻留显存；一旦并发突破 $58$，调度器必须依赖 M3 实现的 **Decode Retraction** 抢占恢复逻辑防止 OOM。

3. **长上下文（$S_{\max} = 8{,}192$ tokens）下非分页 vs 分页并发度对比**：
   - **PagedAttention（M2，`page_size = 16`）**：单请求占用 $\lceil 8{,}192 / 16 \rceil = 512$ 页（尾页期望浪费仅 $8$ tokens，碎片率 $< 0.1\%$）：
     $$B_{\max}^{\text{paged}} = \left\lfloor \frac{5{,}642}{512} \right\rfloor = 11$$
   - **连续静态预分配基线（35% 碎片浪费）**：有效容量缩减为 $90{,}272 \times (1 - 0.35) \approx 58{,}677$ tokens：
     $$B_{\max}^{\text{naive}} = \left\lfloor \frac{58{,}677}{8{,}192} \right\rfloor = 7$$
   - **结论**：仅消除 KV 显存碎片即可将同卡长上下文并发上限从 $7$ 提升至 $11$（**+57.1%**）；若在 M3 开启 Radix 前缀复用，共享系统提示词或多轮历史后并发上限可进一步倍增。

{% enddetails %}

---

<div class="takeaway">

**下一步出发**：建议先进入 [Lecture 01：AI 推理基础设施导论、系统综述与 Clockwork](lec01-introduction/) 建立 48 篇论文的阅读坐标系，并同步打开 [MiniEngine Milestone 1：基础引擎源码与连续批处理](milestone1-batching/) 搭建压测基准环境；如需对照完整原样精译内容，可切换至 [完整精译版总览](../index.html)。

</div>
