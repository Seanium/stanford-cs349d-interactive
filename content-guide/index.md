大语言模型（LLM）与 Agentic AI 的规模化落地，已经把 AI 系统工程的决定性矛盾从“离线如何训出大模型”全面推向**“在线如何低成本、低尾延迟地稳定服务海量推理请求（AI Inference at Scale）”**。本交互精学版依托 **Stanford CS349D（Spring 2026，主讲：Christos Kozyrakis，助教：Zhiqiang Xie、Swapnil Gandhi）** 的全部 19 讲 48 篇前沿论文与 **CS349D-MiniEngine** 四大实战里程碑，用第一性原理、硬件级架构图解与可交互路线图，带你一站式掌握现代 AI 推理基础设施全景。

<div data-widget="cs349d-roadmap"></div>

<div class="callout" markdown="1">
<strong>课程核心方法论：论文三遍法 × 递增式系统构建（Seminar + MiniEngine）</strong><br />
CS349D 是一门高强度的研究生级研究研讨与系统工程课（课程成绩：**MiniEngine 作业 50% + 领读一讲论文 25% + 课堂参与 25%**）。每讲课前须精读必读论文并在 Gradescope 提交摘要，课堂由 2 名学生领读主持、2 名学生做笔记；其中 **L04 / L13** 为官方编程作业辅导课（PA Meetings），**L08** 为 RadixArk 创始人 Ying Sheng 主讲的 SGLang 工业界特邀报告，**L19** 为期末 Project Presentations。MiniEngine 要求后续 4 个里程碑全部兼容前置功能，倒逼你在动手实践中真正理解“论文机制如何落地为无 Bug、无精度退化的调度器代码”。
</div>

---

## 一、现代 LLM 推理基础设施全栈架构图（End-to-End Stack）

现代生产级推理集群绝不是单一的 `model.forward()` 循环，而是一个跨越**网络路由、状态调度、显存虚拟化、硬件算子与多租户隔离**的六层系统栈。CS349D Spring 2026 的全部 19 讲与 4 个 MiniEngine 里程碑精确落在这六层架构的各个关键关节上：

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Client & Agentic Workflow Layer (应用与程序级控制流)                        │
│    OpenAI SSE API · 多轮会话 · 工具调用 DAG · RL Rollout 循环               │
│    ──▶ L15 (Autellix/Parrot/MetaGPT/DSPy) · L16 (MemGPT/mem0/Cartridges)    │
│    ──▶ L17 (HybridFlow veRL / RLHFuse / DeepSeek-R1)                        │
├─────────────────────────────────────────────────────────────────────────────┤
│ 2. Global Routing & Load Balancing Layer (集群前缀感知路由与准入)             │
│    全局 Request 调度 · 前缀亲和哈希 · 异构模型成本-准确率路由 · SLO 准入控制   │
│    ──▶ L01 (Clockwork 确定性准入) · L14 (Preble E2 路由 / LLMSELECTOR)       │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3. Engine Scheduler & Batching Layer (单实例/节点调度核心 — MiniEngine 靶点)  │
│    Iteration-Level 连续批 · Chunked Prefill · 抢占恢复 (Retraction)         │
│    ──▶ L03 (vLLM/SGLang) · L05 (Orca/Clipper) · L07 (Speculative/SpecInfer) │
│    ──▶ L08 (SGLang/RadixArk 零开销 CPU 调度) · M1 / M3 (scheduler.py)       │
├─────────────────────────────────────────────────────────────────────────────┤
│ 4. KV Cache & Tiered Memory Plane (Paged / Radix / HiCache 分层显存面)      │
│    虚拟分页块表 · Radix 前缀树 · GPU HBM ⇄ Host DRAM ⇄ SSD/NVMe/RDMA 缓存池 │
│    ──▶ L03 (PagedAttention/RadixAttention) · L09 (Mooncake/CacheGen/Strata) │
│    ──▶ L11 (Marconi 混合态缓存) · M2 (kv_memory_pool.py) · M3 (radix_cache) │
│    ──▶ M4 Track 1 (HiCache GPU+CPU 分层缓存)                                │
├─────────────────────────────────────────────────────────────────────────────┤
│ 5. Attention, MoE & Graph Execution Kernels (底层硬件算子与编译层)           │
│    IO-Aware Tiling · Ragged/Paged 内核 · MLA+DSA 稀疏 · 常驻 MoE 融合核     │
│    ──▶ L10 (FlashAttention 1–4 / FlashInfer) · L11 (DeepSeek-V3.2 / Mamba)  │
│    ──▶ L12 (MegaScale-Infer / Helix / FlashMoE) · M2 (torch.compile/Graph)  │
├─────────────────────────────────────────────────────────────────────────────┤
│ 6. Parallelism, PD Disaggregation & GPU OS Multi-Tenancy (跨卡互联与多租户) │
│    DP/TP/PP/SP 动态切换 · Prefill/Decode 池物理分离 (NIXL) · TPC/显存气球   │
│    ──▶ L02 (FlexFlow/Alpa/LoongServe/Arctic) · L06 (DistServe/Splitwise/    │
│        Sarathi/Dynamo) · L18 (LithOS / Prism kvcached / Fork in the Road)   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、按职业/研究方向定制的三条学习路径（Learning Tracks）

无论你的目标岗位是推理引擎内核工程师、分布式 AI 系统架构师，还是 Agent 平台与后训练基础设施开发者，都可以沿以下三条主线有序攻克全书 20 个独立章节：

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">Track A · Inference Engine（推理引擎内核）</div>
    聚焦单机/单实例极致的访存带宽、显存利用率与内核启动效率：<br />
    1. <a href="lec01-introduction/">L01 导论与三遍阅读法</a> → <a href="lec05-batching/">L05 Orca 迭代级批处理</a><br />
    2. <a href="lec03-serving-engines/">L03 vLLM PagedAttention &amp; SGLang</a> → <a href="lec08-sglang-guest/">L08 SGLang 工程演进</a><br />
    3. <a href="lec07-speculative-decoding/">L07 投机解码与 SpecInfer</a> → <a href="lec10-efficient-attention/">L10 FlashAttention 1–4 &amp; FlashInfer</a><br />
    4. <a href="lec11-hybrid-llms/">L11 混合架构与 DeepSeek DSA</a><br />
    5. 工程闭环：<a href="milestone1-batching/">M1</a> → <a href="milestone2-paged-kv/">M2</a> → <a href="milestone3-chunked-radix/">M3</a> → <a href="milestone4-advanced/">M4</a>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">Track B · Distributed Systems（分布式集群与多租户）</div>
    聚焦跨节点并行切分、Prefill-Decode 池化分离与多租户资源隔离：<br />
    1. <a href="lec02-parallelism/">L02 多维并行与 Arctic 自适应切换</a><br />
    2. <a href="lec06-disaggregation/">L06 DistServe / Splitwise / Dynamo PD 分离</a><br />
    3. <a href="lec09-context-management/">L09 Mooncake / CacheGen / Strata 分层池</a><br />
    4. <a href="lec12-moe-serving/">L12 MegaScale-Infer / Helix / FlashMoE</a><br />
    5. <a href="lec14-routing-balancing/">L14 Preble 前缀感知路由</a> → <a href="lec18-multitenancy/">L18 LithOS &amp; Prism 多租户</a>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">Track C · Agent &amp; RL Infra（Agentic 工作流与 RL 底座）</div>
    聚焦多步程序级调度、长期上下文压缩与强化学习后训练底座：<br />
    1. <a href="lec03-serving-engines/">L03 SGLang 前端结构化编程与 Radix 复用</a><br />
    2. <a href="lec14-routing-balancing/">L14 LLMSELECTOR 路由</a> → <a href="lec15-agentic-workflows/">L15 Autellix &amp; Parrot 程序级调度</a><br />
    3. <a href="lec16-memory/">L16 Cartridges / mem0 / MemGPT / ACE 记忆体系</a><br />
    4. <a href="lec17-rl-serving/">L17 HybridFlow (veRL) / RLHFuse / DeepSeek-R1 RL 推理</a><br />
    5. 实操进阶：<a href="milestone3-chunked-radix/">M3 Radix 前缀复用</a> + <a href="milestone4-advanced/">M4 HiCache / 投机解码</a>
  </div>
</div>

---

## 三、第一性原理速查卡：Prefill vs Decode Roofline 与显存墙

LLM 推理基础设施之所以无法直接沿用传统 DNN 服务引擎（如 L01 选读的 Clockwork），根本物理原因在于**自回归生成的两阶段硬件特性出现剧烈割裂**。下卡浓缩了全课程所有性能推导的共用符号与核心公式：

<div markdown="1" class="formula-card">
  <div class="box-label">Core Cheat Card · 服务 SLA 指标、Roofline 屋脊点与两阶段算术强度</div>

**1. 延迟与有效吞吐定义（输入长度 $L_{\text{in}}$，输出长度 $L_{\text{out}}$）：**

$$T_{\text{TTFT}} = T_{\text{queue}} + T_{\text{prefill}}, \qquad T_{\text{TPOT}} = \frac{T_{\text{E2E}} - T_{\text{TTFT}}}{L_{\text{out}} - 1}, \qquad T_{\text{TBT}, k} = t_k - t_{k-1}$$

$$\text{Goodput} = \frac{1}{\Delta t} \sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]$$

**2. 硬件屋脊点（Ridge Point）与单 Token KV 显存体积：**

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}} \quad \left(\text{H100 SXM5 BF16: } \frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/B};\;\; \text{GCP L4 FP16: } \frac{121\text{ TFLOPS}}{300\text{ GB/s}} \approx 403\text{ FLOPs/B}\right)$$

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

**3. 两阶段算术强度对比（模型参数量 $P$，BF16 权重 $2P$ 字节，批大小 $B$，平均上下文长度 $S$）：**

$$I_{\text{prefill}} \approx \frac{2 P L_{\text{in}}}{2P + \text{Activations}} \approx L_{\text{in}} \qquad \text{vs.} \qquad I_{\text{decode}}(B, S) \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

**4. 临界批大小 $B^*$ 与长上下文异步渐近天花板：**

$$B^* = \frac{2 P \cdot I^*}{2P - I^* \cdot S \cdot C_{\text{KV}}}, \qquad \lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2 P}{S \cdot C_{\text{KV}}}, \qquad 2P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$$

</div>

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Prefill 阶段 · Compute-Bound（算力受限）</h4>
    - **并发特征**：单个长提示词（$L_{\text{in}} > I^*$）即蕴含高度并行的矩阵乘-矩阵乘（GEMM），权重从 HBM 加载一次即可被数百至数万 token 复用。<br />
    - **主要指标压力**：决定 **TTFT**。如果盲目与高并发 Decode 同卡混跑，长 Prefill 会抢占全部 SM 并导致同卡 Decode 请求出现数百毫秒的 **TBT 尖峰**。<br />
    - **典型优化武器**：Prefix / Radix Cache 跳过重复计算（L03, L09, M3）、Chunked Prefill 切块稳态混批（L06, M3）、Sequence Parallelism 降长上下文延迟（L02）。
  </div>
  <div markdown="1" class="compare-card">
    <h4>Decode 阶段 · Memory-Bandwidth &amp; Capacity Wall（双显存墙）</h4>
    - **并发特征**：每步仅生成 $B$ 个新 token（GEMV/小矩阵乘），却每步必须完整流式读取 $2P$ 权重 + $B \cdot S \cdot C_{\text{KV}}$ 历史缓存；$B=1$ 时 H100 利用率不足 **0.34%**。<br />
    - **主要指标压力**：决定 **TPOT / TBT** 与单节点最大并发容量 $B_{\max}$。<br />
    - **典型优化武器**：Continuous Batching + PagedAttention 扩充 $B$（L03, L05, M1/M2）、Speculative Decoding 变相提升单步有效 $B$（L07, M4）、PD Disaggregation 隔离带宽池（L06）、MLA/DSA/CacheGen/MoE 削减每步访存字节数（L09, L11, L12）。
  </div>
</div>

<div class="callout" markdown="1">
<strong>避坑核心：为什么“单卡 Raw Throughput 最大化”不等于“集群 Goodput 最优”？</strong><br />
增大批大小 $B$ 虽然能让 $I_{\text{decode}}(B, S)$ 向上爬坡、推高 GPU 原始输出 tokens/s，但同时会线性拉长排队延迟 $T_{\text{queue}}$ 并增加每步 KV 读取耗时 $T_{\text{TPOT}}$；一旦超过 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$ 阈值，超标请求的工程价值直接归零（$\text{Goodput} \to 0$）。全课程从 L01 Clockwork 到 L18 Prism 的核心主线，都是<strong>在严格尾延迟 SLO 边界内最大化单位美元算力的有效 Goodput</strong>。
</div>

---

## 四、全站 20 个独立章节双版本索引表

下表列出全书 **16 讲课程章节 + 4 个 MiniEngine 实战里程碑章节**的直达入口（当前页面位于 `guide/` 下，点击章节链接默认进入**交互精学版**，右侧同时提供**完整精译版**对照）：

| 模块分组 | 章节编号与主题 | 交互精学版 | 完整精译版 |
| :--- | :--- | :--- | :--- |
| **模块 I**<br />并行、引擎与批处理 | **L01** · 推理导论、Keshav 阅读法、综述与 Clockwork | [L01 精学版](lec01-introduction/) | [L01 精译版](../lec01-introduction/) |
| **模块 I** | **L02** · 分布式并行（FlexFlow / Scaling / Alpa / LoongServe / Arctic） | [L02 精学版](lec02-parallelism/) | [L02 精译版](../lec02-parallelism/) |
| **模块 I** | **L03** · 现代推理引擎（vLLM PagedAttention &amp; SGLang） | [L03 精学版](lec03-serving-engines/) | [L03 精译版](../lec03-serving-engines/) |
| **模块 I** | **L05** · 批处理演进（Clipper 自适应批与 Orca 迭代级调度） | [L05 精学版](lec05-batching/) | [L05 精译版](../lec05-batching/) |
| **模块 I** | **L06** · Prefill-Decode 分离（DistServe / Splitwise / Sarathi / Dynamo） | [L06 精学版](lec06-disaggregation/) | [L06 精译版](../lec06-disaggregation/) |
| **模块 II**<br />解码、访存与混合架构 | **L07** · 投机解码与树并行验证（Leviathan / SpecInfer / EAGLE-3） | [L07 精学版](lec07-speculative-decoding/) | [L07 精译版](../lec07-speculative-decoding/) |
| **模块 II** | **L08** · 特邀报告：SGLang 与 RadixArk 生产架构（Ying Sheng） | [L08 精学版](lec08-sglang-guest/) | [L08 精译版](../lec08-sglang-guest/) |
| **模块 II** | **L09** · 分层上下文缓存管理（Mooncake / CacheGen / Strata） | [L09 精学版](lec09-context-management/) | [L09 精译版](../lec09-context-management/) |
| **模块 II** | **L10** · 高效注意力内核（FlashAttention 1–4 与 FlashInfer） | [L10 精学版](lec10-efficient-attention/) | [L10 精译版](../lec10-efficient-attention/) |
| **模块 II** | **L11** · 混合 LLM 与稀疏注意力（Marconi / Mamba / DeepSeek-V3.2） | [L11 精学版](lec11-hybrid-llms/) | [L11 精译版](../lec11-hybrid-llms/) |
| **模块 II** | **L12** · 大规模 MoE 推理（MegaScale-Infer / Helix / FlashMoE） | [L12 精学版](lec12-moe-serving/) | [L12 精译版](../lec12-moe-serving/) |
| **模块 III**<br />路由、Agent 与多租户 RL | **L14** · 前缀感知路由与负载均衡（Preble &amp; LLMSELECTOR） | [L14 精学版](lec14-routing-balancing/) | [L14 精译版](../lec14-routing-balancing/) |
| **模块 III** | **L15** · Agentic 工作流调度（Autellix / Parrot / MetaGPT / DSPy） | [L15 精学版](lec15-agentic-workflows/) | [L15 精译版](../lec15-agentic-workflows/) |
| **模块 III** | **L16** · Agent 长期记忆与压缩（Cartridges / mem0 / MemGPT / ACE） | [L16 精学版](lec16-memory/) | [L16 精译版](../lec16-memory/) |
| **模块 III** | **L17** · RL 推理底座（HybridFlow veRL / RLHFuse / DeepSeek-R1） | [L17 精学版](lec17-rl-serving/) | [L17 精译版](../lec17-rl-serving/) |
| **模块 III** | **L18** · GPU 多租户与资源隔离（LithOS / Prism / Fork in the Road） | [L18 精学版](lec18-multitenancy/) | [L18 精译版](../lec18-multitenancy/) |
| **模块 IV**<br />MiniEngine 官方实战 | **M1 (L04)** · GCP L4 部署、MiniEngine 源码拆解与连续批处理 | [M1 精学版](milestone1-batching/) | [M1 精译版](../milestone1-batching/) |
| **模块 IV** | **M2** · 预分配 Paged KV 池、PagedAttention 与编译/CUDA Graph | [M2 精学版](milestone2-paged-kv/) | [M2 精译版](../milestone2-paged-kv/) |
| **模块 IV** | **M3 (L13)** · Chunked Prefill、Radix 前缀缓存与 Decode Retraction | [M3 精学版](milestone3-chunked-radix/) | [M3 精译版](../milestone3-chunked-radix/) |
| **模块 IV** | **M4 (L19)** · 高阶三选一（HiCache / 投机解码 / 开放提案）与期末展示 | [M4 精学版](milestone4-advanced/) | [M4 精译版](../milestone4-advanced/) |

---

## 五、入门定量自测（Worked Orientation Exercises）

在深入第 1 讲和 MiniEngine 源码之前，请先独立推导以下三道紧扣 Roofline、Goodput 与 KV 容量的工程自测题，再展开参考解答核对计算过程。

{% details 自测题 1：临界批大小 $B^*$ 的推导——何时才能让 Decode 跨过屋脊点进入 Compute-Bound？ %}

**问题设定**：
在 **NVIDIA H100 SXM5（BF16 峰值 $\Pi_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $\beta_{\text{HBM}} = 3.35\text{ TB/s}$，屋脊点 $I^* \approx 295\text{ FLOPs/Byte}$）** 上单卡（或理想无通信开销多卡合并算力与带宽，屋脊点仍为 $295$）部署以下两种 BF16 模型：
1. **Qwen3-4B（MiniEngine 默认模型参考）**：参数量 $P = 4 \times 10^9$（权重 $2P = 8\text{ GB}$），GQA 配置 $n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$b_{\text{dtype}} = 2\text{ B}$。
2. **Llama-3 70B（4×H100 TP=4 部署）**：总参数量 $P = 70 \times 10^9$（总权重 $2P = 140\text{ GB}$），GQA 配置 $n_{\text{layers}} = 80$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$b_{\text{dtype}} = 2\text{ B}$。

请完成以下推导与计算：
1. 推导从 $I_{\text{decode}}(B, S) = \frac{2PB}{2P + B \cdot S \cdot C_{\text{KV}}} = I^*$ 解出临界批大小 $B^*$ 的一般公式，并给出其存在的充要条件。
2. 分别计算在短上下文（$S = 512$）与长上下文（$S = 32{,}768$）下，两个模型的 $C_{\text{KV}}$ 及 $B^*$（若无法达到屋脊点，求算术强度渐近上限 $\lim_{B \to \infty} I_{\text{decode}}$）。

**完整推导与解答**：

1. **临界批大小 $B^*$ 闭式推导**：
   令解码算术强度等于屋脊点 $I^*$：
   $$\frac{2PB}{2P + B \cdot S \cdot C_{\text{KV}}} = I^* \implies 2PB = 2P \cdot I^* + B \cdot I^* \cdot S \cdot C_{\text{KV}}$$
   移项合并含 $B$ 项：
   $$B \cdot \left(2P - I^* \cdot S \cdot C_{\text{KV}}\right) = 2P \cdot I^* \implies B^* = \frac{2P \cdot I^*}{2P - I^* \cdot S \cdot C_{\text{KV}}}$$
   显然，存在有限正数解 $B^* > 0$ 的充要条件是分母严格为正，即单个请求的 KV 读取量满足：
   $$S \cdot C_{\text{KV}} < \frac{2P}{I^*}$$

2. **单 Token KV 体积 $C_{\text{KV}}$ 计算**：
   - **Qwen3-4B**：
     $$C_{\text{KV}}^{(4\text{B})} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KB/token}$$
   - **Llama-3 70B**：
     $$C_{\text{KV}}^{(70\text{B})} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KB/token}$$

3. **临界上下文阈值 $S_{\text{crit}} = \frac{2P}{I^* \cdot C_{\text{KV}}}$ 与 $B^*$ 数值对比**：
   - **Qwen3-4B（$2P = 8\text{ GB} \approx 8 \times 10^9\text{ B}$，$I^* = 295$）**：
     $$\frac{2P}{I^*} = \frac{8 \times 10^9}{295} \approx 27.12\text{ MB} \implies S_{\text{crit}}^{(4\text{B})} \approx \frac{27.12 \times 1024\text{ KB}}{144\text{ KB}} \approx 193\text{ tokens}$$
     - 惊人结论：由于 Qwen3-4B 权重只有 $8\text{ GB}$，只要上下文长度 $S \ge 193$ tokens，**即使是在 $S = 512$ 下，单请求 KV 体积（$512 \times 144\text{ KB} = 72\text{ MB} > 27.12\text{ MB}$）就已经超过了屋脊临界阈值！**
     - 因此无论 $S = 512$ 还是 $S = 32{,}768$，Qwen3-4B 在 H100 上都**不存在**有限的 $B^*$，其算术强度渐近上限分别仅为：
       $$\lim_{B\to\infty} I_{\text{decode}}(B, 512) = \frac{8\text{ GB}}{72\text{ MB}} \approx 114\text{ FLOPs/B} < 295, \qquad \lim_{B\to\infty} I_{\text{decode}}(B, 32\text{K}) = \frac{8\text{ GB}}{4.5\text{ GB}} \approx 1.78\text{ FLOPs/B}$$
   - **Llama-3 70B（$2P = 140\text{ GB}$，$I^* = 295$）**：
     $$\frac{2P}{I^*} = \frac{140\text{ GB}}{295} \approx 474.6\text{ MB} \implies S_{\text{crit}}^{(70\text{B})} \approx \frac{474.6 \times 1024\text{ KB}}{320\text{ KB}} \approx 1{,}519\text{ tokens}$$
     - 当 $S = 512 < 1{,}519$ 时（单请求 KV 体积 $512 \times 320\text{ KB} = 160\text{ MB}$）：
       $$B^*(512) = \frac{140\text{ GB} \times 295}{140\text{ GB} - 295 \times 160\text{ MB}} \approx \frac{41{,}300}{140 - 46.1} \approx 440$$
       （70B 在短上下文下需凑足约 **440** 并发才能跨过 H100 屋脊点！）
     - 当 $S = 32{,}768 > 1{,}519$ 时（单请求 KV 体积 $10\text{ GB}$），同样无法跨过屋脊点，渐近天花板仅为 $\frac{140\text{ GB}}{10\text{ GB}} = 14\text{ FLOPs/Byte} \ll 295$。

**工程洞察**：小参数量高频复用模型（如 Qwen3-4B）在长上下文场景下比大模型更早撞上“KV 带宽墙”，因此 M2 PagedAttention、M3 Radix 缓存与 L11 MLA/稀疏注意力几乎是所有尺度模型绕不开的共性基建。

{% enddetails %}

{% details 自测题 2：TTFT / TPOT Goodput 权衡——混批阻塞如何摧毁有效吞吐，Chunked Prefill 与 PD 分离如何挽救？ %}

**问题设定**：
某单机推理引擎部署在 1 张 GPU 上，同时服务一批已进入 Decode 阶段的稳态请求（$B = 16$ 个并发请求，当前平均 TPOT 为 $T_{\text{TPOT}}^{\text{base}} = 18\text{ ms/token}$）。此时新到达 1 个长度为 $L_{\text{in}} = 8{,}192$ tokens 的长文档摘要请求 $r_{\text{new}}$，单卡完整执行该 8K Prefill 需要 $T_{\text{prefill}} = 320\text{ ms}$。
假设系统的服务等级目标（SLO）为：
$$\text{SLO}_{\text{TTFT}} = 500\text{ ms}, \qquad \text{SLO}_{\text{TPOT}} = 30\text{ ms/token} \;\; (\text{同时严格要求任一生成步 } T_{\text{TBT}} \le 80\text{ ms})$$
这 16 个在跑 Decode 请求各还要继续生成 $L_{\text{rem}} = 20$ 个输出 token（此前各自已用时与首字时间忽略不计，只考察接下来这 $20$ 步窗口）。

请对比以下两种调度策略下，这 $16$ 个 Decode 请求 + $1$ 个新到达请求对 **Goodput** 的影响：
1. **策略 A（传统连续批处理，无 Chunked Prefill）**：调度器优先将新请求 $r_{\text{new}}$ 整段 $8{,}192$ tokens 一次性做完 Prefill（耗时 $320\text{ ms}$），期间暂停所有 $16$ 个 Decode 请求，随后再继续跑完 20 步 Decode。
2. **策略 B（Chunked Prefill，块大小 `chunk_size = 512`）**：将 $8{,}192$ tokens 切分为 $16$ 个块（每块耗时约 $320 / 16 = 20\text{ ms}$），每步将 1 个 Prefill 块与 16 个 Decode 请求搭便车混批（假设混批后单步合计耗时约 $28\text{ ms}$）。

**完整推导与解答**：

1. **策略 A（全量 Prefill 阻塞）定量评估**：
   - 新请求 $r_{\text{new}}$ 的 TTFT 为 $320\text{ ms} \le 500\text{ ms}$（满足 TTFT SLO）。
   - 但正在解码的 $16$ 个请求在第 1 步被迫等待整个 Prefill 完成，单步字间延迟激增至：
     $$T_{\text{TBT}}^{\max} = 320\text{ ms} + 18\text{ ms} = 338\text{ ms} \gg 80\text{ ms}$$
   - 更严重的是，在剩余 $20$ 个生成步的窗口内，这 $16$ 个请求的平均 TPOT 被拉高至：
     $$T_{\text{TPOT}} = \frac{320 + 20 \times 18}{20} = \frac{680}{20} = 34\text{ ms/token} > \text{SLO}_{\text{TPOT}} (30\text{ ms})$$
   - **结果**：为了接纳 **1 个**新请求，导致 **全部 16 个**在跑的 Decode 请求同时违约（TPOT 与 TBT 双双爆表），系统该窗口的合法 Goodput 骤降至仅 **1 个请求**（SLA 达成率 $1/17 \approx 5.9\%$）！

2. **策略 B（Chunked Prefill，与 M3 / Sarathi-Serve 同理）定量评估**：
   - 新请求 $r_{\text{new}}$ 须经过 $16$ 个 Chunk 才能输出第 1 个 token，因此其首字延迟为：
     $$T_{\text{TTFT}}(r_{\text{new}}) \approx 16 \times 28\text{ ms} = 448\text{ ms} \le 500\text{ ms}$$
   - 对于 $16$ 个在跑 Decode 请求，前 $16$ 步与 Prefill 块混批（每步 $28\text{ ms}$），后 $4$ 步恢复纯 Decode（每步 $18\text{ ms}$）：
     - 最大单步尖峰 $T_{\text{TBT}}^{\max} = 28\text{ ms} \le 80\text{ ms}$；
     - 平均字间延迟 $T_{\text{TPOT}} = \frac{16 \times 28 + 4 \times 18}{20} = \frac{448 + 72}{20} = 26\text{ ms/token} \le 30\text{ ms}$。
   - **结果**：全部 $16 + 1 = 17$ 个请求同时满足 TTFT 与 TPOT/TBT SLO，**SLA 达成率从 5.9% 跃升至 100%，有效 Goodput 提升 17 倍**！
   - **延伸边界（何时仍需 L06 PD 分离？）**：如果新请求不是 $8\text{K}$ 而是 $32\text{K}$ 且同时有多个长 Prompt 突增到达，Chunked Prefill 要么把 $r_{\text{new}}$ 的 TTFT 拖超 $500\text{ ms}$，要么把 `chunk_size` 调大到摧毁 Decode TPOT——此时就必须在集群级采用 **DistServe / Dynamo PD Disaggregation** 将 Compute-Bound 池与 Bandwidth-Bound 池物理分离。

{% enddetails %}

{% details 自测题 3：KV 显存容量边界（KV Capacity Math）——GCP L4 24GB 上的 MiniEngine 能容纳多少并发？ %}

**问题设定**：
在 `CS349D-miniengine` 默认实验环境 **NVIDIA L4（$M_{\text{HBM}} = 24\text{ GB}$ 显存）** 上部署 FP16/BF16 精度的 `Qwen/Qwen3-4B-Instruct-2507`（参数量 $P = 4 \times 10^9$，权重体积 $2P = 8\text{ GB}$；$n_{\text{layers}} = 36$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$b_{\text{dtype}} = 2\text{ B}$）。
启动参数设置为 Milestone 2 典型配置：`--mode paged --mem-fraction-static 0.85 --page-size 16`（预留 15% 显存即 $3.6\text{ GB}$ 给 PyTorch 运行时上下文、前向临时激活与 CUDA Graph 缓冲区，并注意 `kv_memory_pool.py` 会将 **Page 0** 保留为 CUDA Graph 越界写隔离槽 Scratch Sink）。

请计算：
1. 静态显存池 `KVMemoryPool` 实际可用于存放 KV Cache 的字节数 $M_{\text{KV}}$、总分配页数 `num_pages` 以及扣除 Page 0 后的有效可用页数。
2. 在 `bench_serving.py` 默认配置（`--input-len 1024 --output-len 512`，即单请求峰值长度 $S_{\max} = 1{,}536$ tokens）下，L4 单卡最多能同时容纳多少个并发请求的完整 KV Cache（$B_{\max}$）？
3. 如果将平均上下文拉长至 $S_{\max} = 8{,}192$ tokens，且对比 Milestone 1 的连续静态预分配（每个请求按最坏上限直接分配连续张量，产生平均 35% 内部/外部碎片浪费）与 Milestone 2 PagedAttention（仅最后一页平均浪费 $\text{page\_size}/2 = 8$ tokens），两者最大并发度相差多少？

**完整推导与解答**：

1. **可用 KV 池总容量与页数计算**：
   - 按 `--mem-fraction-static 0.85`，框架与权重总占用上限为：
     $$M_{\text{static}} = 24\text{ GB} \times 0.85 = 20.4\text{ GB}$$
     （这里假定 `1 GB = 1024^3 B` 或按十进制近似一致估算；为精确对齐显存字节，取 $24 \times 1024^3 \times 0.85 \approx 21{,}904.3\text{ MB}$。扣除模型权重 $8\text{ GB}$（约 $8{,}192\text{ MB}$，实际 `4B` 含 tied embedding 约 $8.0\text{ GB}$），剩余 KV 池空间约为：
     $$M_{\text{KV}} \approx 20.4\text{ GB} - 8.0\text{ GB} = 12.4\text{ GB} \approx 12{,}697.6\text{ MB}$$
   - 单 Token KV 体积（全 36 层）：
     $$C_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KB/token}$$
   - 单页（`page_size = 16` tokens）跨所有 36 层的 KV 占用：
     $$C_{\text{page}} = 16 \times 144\text{ KB} = 2{,}304\text{ KB} = 2.25\text{ MB/page}$$
   - 总页数 `num_pages`：
     $$\text{num\_pages} = \left\lfloor \frac{12{,}697.6\text{ MB}}{2.25\text{ MB}} \right\rfloor \approx 5{,}643\text{ pages}$$
     扣除 Page 0（CUDA Graph Scratch Sink）后，有效可用页数为 **$5{,}642$ 页**（可存储约 $5{,}642 \times 16 = 90{,}272$ 个 tokens 的 KV Cache）。

2. **默认压测长度（$S_{\max} = 1{,}536$ tokens）下的最大并发度 $B_{\max}$**：
   - 每个请求满载 1,536 tokens 所需页数（无跨请求前缀复用时）：
     $$\text{pages\_per\_req} = \left\lceil \frac{1{,}536}{16} \right\rceil = 96\text{ pages}$$
   - 最大并发请求数：
     $$B_{\max} = \left\lfloor \frac{5{,}642}{96} \right\rfloor = 58\text{ 并发请求}$$
     这意味着 `bench_serving.py` 默认扫描的最高并发 `--concurrencies 1,2,4,8,16,32` 可以全部稳健驻留在显存内而不触发 OOM Retraction；但若并发继续推到 64 以上，就会触发 M3 必须实现的 Decode Retraction 抢占逻辑！

3. **长上下文（$S_{\max} = 8{,}192$ tokens）下非分页 vs 分页的并发度对比**：
   - **Milestone 2（Paged KV，`page_size = 16`）**：
     单请求平均分配 $\lceil 8{,}192 / 16 \rceil = 512$ 页（含最后一页平均仅 $8$ tokens 浪费，碎片率仅 $8/8{,}192 \approx 0.1\%$）：
     $$B_{\max}^{\text{paged}} = \left\lfloor \frac{5{,}642}{512} \right\rfloor = 11\text{ 并发请求}$$
   - **无分页预分配基线（平均浪费 35% 显存）**：
     有效可用容量降至 $90{,}272 \times (1 - 0.35) \approx 58{,}677$ tokens：
     $$B_{\max}^{\text{naive}} = \left\lfloor \frac{58{,}677}{8{,}192} \right\rfloor = 7\text{ 并发请求}$$
   - **结论**：PagedAttention 仅靠消除显存碎片即可将同一张 L4 的长上下文并发上限从 $7$ 提升到 $11$（**+57% 有效并发度**），而若在 M3 开启 Radix 前缀复用（共享系统提示词/多轮历史），有效并发还能进一步倍增。

{% enddetails %}

---

<div markdown="1" class="takeaway">
  <strong>出发指南（Next Step）</strong>：如果你是第一次接触本课程，建议按顺序先精读 [Lecture 1：AI 推理基础设施导论、Keshav 阅读法与 Clockwork](lec01-introduction/)（掌握 48 篇论文的高效攻克节奏与系统分类学），再平行推进 [MiniEngine Milestone 1](milestone1-batching/) 搭建可观测的推理基准实验台。
</div>
