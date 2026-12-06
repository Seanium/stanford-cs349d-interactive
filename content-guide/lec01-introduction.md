Stanford CS349D（Spring 2026）**Lecture 01：AI 推理基础设施导论**确立全课程 10 周、19 讲、48 篇前沿论文与 `CS349D-MiniEngine` 实战项目的统一坐标系。本讲围绕一篇必读方法论论文（S. Keshav *How to Read a Paper*）与两篇选读系统基石（*Efficient LLM Serving Survey*、*Clockwork*），自底向上建立三大核心武器：**分层论文审计方法论**、**GPU Roofline 与 Goodput 相变定量模型**，以及**从静态 DNN 确定性服务到自回归 LLM 动态统计复用的系统范式断代**。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. Keshav 三遍法与论文审计</div>

    将 Five Cs 与虚拟重实现锚定到 AI 推理硬件瓶颈，把 48 篇论文的阅读成本从 $271.2\text{ h}$ 压缩至 $63.2\text{ h}$（降幅 $76.7\%$）。

  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">2. Roofline 与 Goodput 相变</div>

    从矩阵维度严格推导 Prefill $O(S^2)$ 交叉点、Decode 注意力算术强度上限 $2 g_{\text{GQA}}/b_{\text{kv}}$、临界上下文墙 $S_{\text{wall}}$ 与 SLO 断崖阈值 $B_{\text{SLO}}$。

  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">3. ACM 四层优化分类学</div>

    把模型、算子、引擎、集群四层优化精确映射到 Roofline 方程变量、CS349D 全部 19 讲以及 MiniEngine 四大里程碑。

  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. Clockwork 范式断代与基因</div>

    剖析前 LLM 时代“自底向上消除方差”如何达成 $99.999\%$ 微秒级 SLO，以及自回归 LLM 为何击碎该假设又继承了其哪些核心基因。

  </div>
</div>

---

## 一、课程架构、研讨规范与 MiniEngine 实战闭环

Stanford CS349D（Spring 2026）由 **Christos Kozyrakis** 主讲（Office Hours：周一 16:30–17:30，Gates Hall 444），助教为 **Zhiqiang Xie**（周三 15:00–16:00，Gates 418）与 **Swapnil Gandhi**（周五 14:00–15:00，Gates 418）。授课时间为每周一/三 13:30–14:50（地点 160-124），采用“高密度论文研讨 + 递增式推理引擎工程”双轨推进：

- **研讨机制与评分权重**：课前需精读必读论文并在 Gradescope 提交简短摘要；每讲指派 2 名学生领读并主持讨论、2 名学生记录笔记。暂定总评构成为 **MiniEngine 工程作业 50%** + **领读一讲论文 25%** + **课堂参与 25%**。
- **文献密度与时间线**：全学期覆盖 **29 篇必读**（Required）与 **19 篇选读**（Optional）论文，穿插 2 次编程作业辅导课（L04、L13）、1 次工业界特邀报告（L08：RadixArk 创始人 Ying Sheng 讲授 SGLang）以及期末项目展示（L19）。

### 1.1 10 周 19 讲完整课程地图与里程碑排期

| 周次 | 讲次与日期 | 主题与交互精学入口 | 核心文献（必读 / 选读） | 里程碑节点 |
| :--- | :--- | :--- | :--- | :--- |
| **W1** | L01 · Mon Mar 30 | **Introduction**（本讲） | **必**：How to Read a Paper；**选**：Efficient LLM Serving Survey, Clockwork | — |
| **W1** | L02 · Wed Apr 1 | [Parallelism](../lec02-parallelism/) | **必**：FlexFlow, Efficiently Scaling Transformer Inference；**选**：LoongServe, Alpa, Arctic | — |
| **W2** | L03 · Mon Apr 6 | [Serving Engines](../lec03-serving-engines/) | **必**：PagedAttention, SGLang | — |
| **W2** | L04 · Wed Apr 8 | [PA Meeting 1](../milestone1-batching/) | MiniEngine 架构拆解与连续批处理实战 | — |
| **W3** | L05 · Mon Apr 13 | [Batching](../lec05-batching/) | **必**：Orca, Clipper | — |
| **W3** | L06 · Wed Apr 15 | [Disaggregation](../lec06-disaggregation/) | **必**：DistServe, Dynamo；**选**：Splitwise, Sarathi-Serve | — |
| **W4** | L07 · Mon Apr 20 | [Speculative Decoding](../lec07-speculative-decoding/) | **必**：Speculative Decoding, SpecInfer | **Milestone 1 Due** |
| **W5** | L08 · Wed Apr 22 | [SGLang 特邀报告](../lec08-sglang-guest/) | Guest Lecture：Ying Sheng（Founder of RadixArk） | — |
| **W5** | L09 · Mon Apr 27 | [Context Management](../lec09-context-management/) | **必**：Mooncake, CacheGen；**选**：Strata | — |
| **W6** | L10 · Wed Apr 29 | [Efficient Attention](../lec10-efficient-attention/) | **必**：FlashAttention, FlashInfer；**选**：FA3, FA4 | — |
| **W6** | L11 · Mon May 4 | [Hybrid LLMs](../lec11-hybrid-llms/) | **必**：Marconi, DeepSeek-V3.2；**选**：Mamba | **Milestone 2 Due** |
| **W7** | L12 · Wed May 6 | [Mixture of Experts](../lec12-moe-serving/) | **必**：MegaScale-Infer, Helix Parallelism；**选**：Original MoE, FlashMoE | — |
| **W7** | L13 · Mon May 11 | [PA Meeting 2](../milestone3-chunked-radix/) | Chunked Prefill、Radix 缓存与 Retraction 实战 | — |
| **W8** | L14 · Wed May 13 | [Load Balancing & Routing](../lec14-routing-balancing/) | **必**：Preble, LLMSELECTOR | — |
| **W8** | L15 · Mon May 18 | [Agentic Workflows](../lec15-agentic-workflows/) | **必**：Autellix, Parrot；**选**：MetaGPT, DSPy | **Milestone 3 Due** |
| **W8** | L16 · Wed May 20 | [Memory](../lec16-memory/) | **必**：Cartridges, mem0；**选**：MemGPT, Agentic Context Engineering | — |
| — | Mon May 25 | Memorial Day — No Class | 节假日停课 | — |
| **W9** | L17 · Wed May 27 | [Reinforcement Learning](../lec17-rl-serving/) | **必**：HybridFlow (veRL), RLHFuse；**选**：DeepSeek-R1 Technical Report | — |
| **W9** | L18 · Mon Jun 1 | [Multi-tenancy](../lec18-multitenancy/) | **必**：LithOS, Prism；**选**：Fork in the Road | **Milestone 4 Due** |
| **W10** | L19 · Wed Jun 3 | [Project Presentations](../milestone4-advanced/) | 期末高阶特性工程展示 | 结课展示 |

### 1.2 CS349D-MiniEngine 架构与双轨评测体系

课程实战项目 `CS349D-miniengine`（受 `mini-sglang` 启发）围绕 `Qwen/Qwen3-4B-Instruct-2507` 提供了一个无黑盒封装的 OpenAI 兼容推理服务引擎。所有后续里程碑必须在兼容前置特性的前提下递增叠加，核心优化靶点集中在 `scheduler.py` 与显存池：

```text
Client (curl / bench_serving.py / bench_accuracy.py)
        │  HTTP + SSE Streaming (/v1/chat/completions)
        ▼
FastAPI Server (miniengine/server.py)
        │  Request / SamplingParams / TokenOutput (miniengine/core.py)
        ▼
Scheduler Thread (miniengine/scheduler.py)  ◀── 调度优化核心靶点（M1–M4）
        │
        ▼
Engine (miniengine/engine.py) ──▶ Qwen3 Pure PyTorch (miniengine/model.py: GQA + RoPE + SwiGLU)
        │                     ──▶ Sampler (miniengine/sampler.py: top-k / top-p / temp / rep-penalty)
        ▼
[M2/M3 显存扩展] kv_memory_pool.py (Paged KV 静态池) + radix_cache.py (Radix 前缀复用树)
```

| 维度 | 课程大纲暂定路线（Syllabus Tentative） | 实际代码仓里程碑落地（MiniEngine M1–M4） |
| :--- | :--- | :--- |
| **Milestone 1** | 数据并行（DP）与张量并行（TP） | [基础引擎源码、Padded Batched 与连续批处理](../milestone1-batching/) |
| **Milestone 2** | 连续批处理与 PagedAttention | [预分配 Paged KV 池、PagedAttention 与 `torch.compile` / CUDA Graphs](../milestone2-paged-kv/) |
| **Milestone 3** | 上下文缓存与 Chunked Prefill | [分块预填充、`radix_cache.py` 前缀复用与 Decode OOM Retraction](../milestone3-chunked-radix/) |
| **Milestone 4** | 高阶特性（投机解码 / 分层缓存 / PD 分离 / 自拟） | [Track 1 GPU+CPU HiCache / Track 2 投机解码（Qwen3-0.6B/EAGLE-3）/ Track 3 开放赛道](../milestone4-advanced/) |

- **性能压测轨道（`benchmark/bench_serving.py`）**：从 `allenai/WildChat-1M` 采样真实提示词并截断/填充至目标长度；默认参数 `--input-len 1024 --output-len 512 --randomness 0.5`（`randomness = 1.0` 表示固定目标长度，`0.0` 表示 $[1, L]$ 均匀随机，`0.5` 表示 $[L/2, L]$ 均匀随机），默认扫描并发度 `--concurrencies 1,2,4,8,16,32`（每档请求数默认 `max(conc*2, 8)`），同步输出 **TTFT p50/p99**、**Completion Latency p50/p99**、**TPOT p50/p99** 与 **Generation Throughput (tok/s)**。
- **精度保真轨道（`benchmark/bench_accuracy.py`）**：在 **MMLU**（默认 200 题，短输出多选）与 **GSM8K**（默认 100 题，多步数学推理）上执行回归测试，确保任何系统加速均不引入静默数值退化。

---

## 二、必读论文精研：S. Keshav《How to Read a Paper》与 AI 推理论文审计

S. Keshav 在 *ACM SIGCOMM CCR*（2007）中指出，研究者阅读论文的常见失效模式是从摘要到结论**逐字线性通读**（Linear Pass）——尚未定位论文解决的物理瓶颈，就已陷入局部推导与工程细枝末节。针对高密度研讨课，必须以**三遍阅读法**（The Three-Pass Approach）构建分层过滤门控。

### 2.1 三遍阅读法执行协议与决策门控

| 阶段 | 耗时预算 | 核心操作步骤 | 阶段目标与决策门控 |
| :--- | :--- | :--- | :--- |
| **Pass 1：鸟瞰扫描** | **5–10 分钟** | 1. 精读标题、摘要与引言；<br>2. 通览全部章节与小节标题，刻意忽略正文；<br>3. 扫视数学理论框架（跳过证明）；<br>4. 读结论；<br>5. 浏览参考文献，勾选已读工作以定位谱系。 | 必须准确回答 **Five Cs**。若超出兴趣范围、方向不相关或前提假设存在硬伤，**立即停止**。 |
| **Pass 2：主干与证据审计** | **约 1 小时** | 1. 精读全文主干，**跳过逐行数学证明**；<br>2. 记录页边批注（系统不变量、疑问）；<br>3. **严格审视全部图表**（坐标轴单位、线性/对数刻度、误差棒/分位数、基线强度）；<br>4. 圈出关键未读前置文献。 | 能用自己的话向他人复述逻辑链条与实验证据。满足**跨子领域追踪**与 CS349D **课前 Gradescope 摘要**要求。若理解受阻（陌生术语、缺背景知识或写作晦涩），可选择：搁置、先补前置文献，或转入 Pass 3。 |
| **Pass 3：虚拟重实现** | **4–5 小时**（初学者）<br>**~1 小时**（专家） | 显式采纳与作者相同的初始假设，合上原论文细节，靠自己在纸面/脑中/代码原型中**从头重新设计并推演整套系统（Virtual Re-implementation）**，再与原文逐项比对。 | 精准暴露论文的**真实创新**（True innovations）、**隐含假设**（Hidden assumptions）、**隐藏缺陷**（Hidden failings）与 **Future work**。对应**领读一讲**（25%）与 **MiniEngine 工程落地**（50%）。 |

### 2.2 将 Five Cs 直接锚定到 AI 推理硬件瓶颈

| Keshav Five Cs | 原始核心问题 | AI 推理基础设施专项审视映射 |
| :--- | :--- | :--- |
| **1. Category（类别）** | 测量论文、系统分析还是原型设计？ | 属于**算子内核层（Kernel）**、**单实例引擎层（Engine）**、**分布式集群层（Cluster）**，还是**模型-系统协同层（Co-design）**？ |
| **2. Context（上下文）** | 建立在哪些前序工作与基石之上？ | 假设基线处于哪一代技术栈？是否已包含 Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）或 FlashAttention？ |
| **3. Correctness（正确性）** | 前提假设是否合理且与物理现实自洽？ | **硬件拓扑**：依赖 900 GB/s NVLink 还是 PCIe/IB？<br>**负载分布**：定长合成数据还是 WildChat/Agent 重尾轨迹？<br>**精度保真**：是否存在隐藏的 GSM8K/长文检索掉点？ |
| **4. Contributions（贡献）** | 实质性的系统创新在哪里？ | 收益是源于击穿某项物理墙（压低 HBM 访存、消除 PD 干扰、隐藏通信），还是仅来自未对齐的旧基线或更快的内核库？ |
| **5. Clarity（清晰度）** | 组织、图表与实验是否清晰可复现？ | 是否同时披露 **p99 TTFT / p99 TPOT** 与 **Goodput**？是否存在严格逐项消融证明各子模块的独立贡献？ |

<div class="formula-card">
<div class="box-label">定量时间模型 · 为何必须执行 Pass 1 / 2 / 3 分级分流</div>

设全学期需消化 $N_{\text{req}} = 29$ 篇必读论文与 $N_{\text{opt}} = 19$ 篇选读论文（合计 48 篇），其中作为领读任务与 `CS349D-MiniEngine` 核心底座需进入 **Pass 3 虚拟重实现**的论文为 $N_{\text{deep}} = 6$ 篇。取三遍平均耗时 $t_1 = 0.15\text{ h}$（9 分钟）、$t_2 = 1.0\text{ h}$、$t_3 = 4.5\text{ h}$：

1. **无差别全精读总耗时**：
   $$T_{\text{uniform}} = (N_{\text{req}} + N_{\text{opt}}) \cdot (t_1 + t_2 + t_3) = 48 \times (0.15 + 1.0 + 4.5)\text{ h} = 48 \times 5.65\text{ h} = 271.2\text{ h}$$
   折合 10 周每星期 **27.1 小时**，在叠加编码作业的情况下完全不可持续。

2. **分级三遍法总耗时**（选读做 Pass 1，常规必读做 Pass 1+2，核心枢纽做 Pass 1+2+3）：
   $$\begin{aligned}
   T_{\text{tiered}} &= N_{\text{opt}} \cdot t_1 + (N_{\text{req}} - N_{\text{deep}}) \cdot (t_1 + t_2) + N_{\text{deep}} \cdot (t_1 + t_2 + t_3) \\
   &= 19 \times 0.15 + 23 \times 1.15 + 6 \times 5.65 \\
   &= 2.85 + 26.45 + 33.90 = 63.2\text{ h}
   \end{aligned}$$
   折合每周 **6.3 小时**，节省时间比例为 $\frac{271.2 - 63.2}{271.2} \approx \mathbf{76.7\%}$，同时保证 100% 论文谱系覆盖与核心机制的重实现深度。

</div>

### 2.3 三阶段文献综述流与 AI 系统论文 5 项硬核审计清单

当首次切入一个陌生子领域（例如 MoE 分离部署或 Agent 程序调度）时，Keshav 的文献综述流程分为三步：

1. **检索与 Pass 1 定位**：在 Google Scholar、CiteSeer、ACM DL 或 IEEE Xplore 检索关键词，挑选近期 3–5 篇高影响力论文执行 Pass 1，重点精读其 **Related Work** 小节（若发现近期权威 Survey 可直接大幅压缩探索成本）。
2. **共引图谱与活跃团队追踪**：扫描参考文献列表，提取**被多篇论文反复共同引用的共享文献**（Shared citations）与高频关键作者；下载奠基论文，并直接访问关键作者主页查看其最新预印本与课题组动态。
3. **顶会近期会议录扫描**：根据权威作者的发表去向锁定顶会（AI 推理系统核心顶会：**OSDI、SOSP、NSDI、ASPLOS、ISCA、MLSys、SC、ICML、NeurIPS**），浏览近 1–2 年会议录以捕获尚未积累高引用量但代表前沿拐点的工作，合并执行 Pass 1/2/3。

在 Pass 2 图表审计与 Pass 3 虚拟重实现中，任何 AI 推理系统论文都必须接受以下 **5 项硬核审视**：

1. **工作负载代表性（Workloads & Traces）**：测试是采用固定长度合成请求，还是真实生产轨迹（**WildChat、ShareGPT、Azure LLM Inference Trace**、多轮工具调用 Agent 轨迹）？输入/输出长度分布、到达过程（泊松 vs 突发脉冲）与前缀重叠度是否与宣称场景匹配？
2. **基线公平性与代际对齐（Baseline Fairness）**：对比引擎（vLLM、SGLang、TensorRT-LLM）是否处于同一版本代际并开启同等标准优化（Continuous Batching、PagedAttention、Chunked Prefill、Prefix Caching、CUDA Graphs、FlashInfer、同精度量化）？硬件互联（H100 SXM NVLink 900 GB/s vs PCIe）是否在所有对比组间严格一致？
3. **尾延迟与有效吞吐（Tail Latency & Goodput）**：只报 Mean Latency 或离线 Raw Throughput（tok/s）在在线服务中极易造假；必须同时核验 **p95/p99 TTFT**、**p95/p99 TPOT (ITL)** 以及给定 SLO 下的 **Goodput**。
4. **消融实验归因（Ablation Validity）**：对打包提出多模块的系统（路由器 + 显存池 + 定制内核 + 压缩协议），必须检查逐项消融，防止“更换更快内核库”掩盖调度算法本身并无实质收益。
5. **输出质量保真度（Quality & Numerical Fidelity）**：凡涉及量化、稀疏注意力、KV 驱逐/压缩或近似投机的系统，必须在长上下文检索（Needle-in-a-Haystack / RULER）与复杂推理基准（**MMLU、GSM8K、LiveCodeBench**）上验证精度，不能仅用 WikiText-2 困惑度敷衍。

<div class="intuition-box">
<div class="box-label">硬件非对称缩放与“过时基线陷阱”</div>

AI 基础设施的硬件瓶颈每 18–24 个月发生一次结构性迁移。以 **Ampere A100 / Hopper H100** 迈向 **Blackwell B200 (`sm_100`)** 为例：BF16 Tensor Core 算力翻倍，但片上共享内存（SMEM）带宽与超越函数单元（SFU，执行 `exp2`）几乎未同比缩放，导致原先在 H100 上均衡的注意力内核在 B200 上瞬间被 SFU 与 SMEM 卡死（这正是 [Lecture 10](../lec10-efficient-attention/) FlashAttention-4 采用 FMA 多项式软件仿真 `exp2` 的根源）。阅读论文时，务必把结论绑定到具体的 GPU 微架构与软件基线代际，切勿把旧硬件的局部最优当成普适定律。

</div>

---

## 三、第一性原理定量推导：Roofline、双阶段物理墙与 Goodput 相变

贯穿 CS349D 全课程 19 讲的一切系统权衡，都源于自回归 Transformer 在 GPU **Roofline 算术强度模型**与 **SLO 有效吞吐方程**中的定量规律。以下从矩阵维度出发，不跳步推导每一条核心公式。

### 3.1 GPU 硬件屋脊点（Hardware Ridge Point）

<div class="formula-card">
<div class="box-label">推导 1 · GPU 执行时间下界与硬件屋脊点 $I^*$</div>

设单张 GPU 的稠密矩阵计算峰值为 $\Pi_{\text{peak}}$（FLOP/s），高带宽显存（HBM）持续带宽为 $\beta_{\text{HBM}}$（Byte/s）。对于任意需执行 $\text{FLOPs}$ 次浮点运算且必须从 HBM 读写 $\text{Bytes}_{\text{HBM}}$ 字节的算子，即使计算与访存完全重叠，其理论耗时下界仍受限于两者最大值：

$$T_{\text{kernel}} \ge \max\!\left(\frac{\text{FLOPs}}{\Pi_{\text{peak}}},\; \frac{\text{Bytes}_{\text{HBM}}}{\beta_{\text{HBM}}}\right)$$

定义算子的**算术强度**（Arithmetic Intensity）为每搬运 1 字节 HBM 数据所执行的浮点运算数：

$$I \triangleq \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} \quad (\text{FLOPs/Byte})$$

令计算时间项与访存时间项相等，解得两区交界的硬件**屋脊点（Ridge Point）** $I^*$：

$$\frac{\text{FLOPs}}{\Pi_{\text{peak}}} = \frac{\text{Bytes}_{\text{HBM}}}{\beta_{\text{HBM}}} \iff I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}}$$

代入课程两款核心参考 GPU 的硬件参数：

- **数据中心主力 · NVIDIA H100 SXM5（80 GB HBM3，BF16 稠密）**：
  $$I^*_{\text{H100, BF16}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx \mathbf{295.2}\text{ FLOPs/Byte}$$
- **MiniEngine 实验卡 · GCP NVIDIA L4（24 GB GDDR6，FP16/BF16 稠密）**：
  $$I^*_{\text{L4, FP16}} = \frac{121 \times 10^{12}\text{ FLOP/s}}{300 \times 10^{9}\text{ Byte/s}} \approx \mathbf{403.3}\text{ FLOPs/Byte}$$

由此决定算子所处的物理区间：
- **$I > I^*$（Compute-Bound，计算受限）**：算力饱和，优化方向是削减 FLOPs 或换用更高算力格式（如 FP8 Tensor Core）；
- **$I < I^*$（Memory-Bandwidth-Bound，访存带宽受限）**：Tensor Core 大量空转，理论模型算力利用率上界为 $\text{MFU}_{\max} = I / I^*$，优化方向只能是**压低 HBM 读写字节数**或**提高数据复用批大小**。

</div>

### 3.2 线性投影层通用推导与 Prefill $O(S^2)$ 交叉点

考虑一个参数量为 $P$ 的稠密 Decoder-Only Transformer：含 $n_{\text{layers}}$ 层、隐藏维度 $d_{\text{model}} = n_{\text{heads}} d_{\text{head}}$、Query 头数 $n_{\text{heads}}$、KV 头数 $n_{\text{kv\_heads}}$（GQA 分组比 $g_{\text{GQA}} = n_{\text{heads}} / n_{\text{kv\_heads}}$）、单头维度 $d_{\text{head}}$；权重存储位宽为 $b_w$ 字节/元素（BF16 为 $2\text{ B}$，FP8/INT8 为 $1\text{ B}$），激活与 KV Cache 位宽分别为 $b_a$ 与 $b_{\text{kv}}$。

<div class="formula-card">
<div class="box-label">推导 2 · 线性投影层算术强度 $I_{\text{linear}}(T)$ 与量化杠杆</div>

设当前前向步批内共包含 $T$ 个并发 Token。对任意线性层（$Q/K/V/O$ 与 FFN 的 `gate/up/down` 投影），输入激活 $X \in \mathbb{R}^{T \times d_{\text{in}}}$，权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，输出 $Y = X W \in \mathbb{R}^{T \times d_{\text{out}}}$：

1. **浮点运算量**：输出矩阵有 $T \cdot d_{\text{out}}$ 个元素，每个元素由长度为 $d_{\text{in}}$ 的向量内积得到，需 $d_{\text{in}}$ 次乘加（1 MAC = 2 FLOPs）。单层 FLOPs 为 $2 T d_{\text{in}} d_{\text{out}}$；对全模型总参数量 $P = \sum d_{\text{in}} d_{\text{out}}$ 求和得：
   $$\text{FLOPs}_{\text{linear}}(T) = 2 P T$$

2. **HBM 读写字节数**：权重 $W$ 只需从 HBM 读取一次（$b_w d_{\text{in}} d_{\text{out}}$ 字节），输入 $X$ 读一次、输出 $Y$ 写一次（共 $b_a T (d_{\text{in}} + d_{\text{out}})$ 字节）。激活访存与权重访存之比为：
   $$\frac{\text{Bytes}_{\text{act}}}{\text{Bytes}_{\text{weight}}} = \frac{b_a}{b_w} \cdot T \left(\frac{1}{d_{\text{in}}} + \frac{1}{d_{\text{out}}}\right)$$
   当 $d_{\text{in}}, d_{\text{out}} \sim 10^3\text{–}10^4$ 且 $T \ll d_{\text{model}}$ 时，该比值远小于 $1$，全模型线性层 HBM 访存由权重主导（$\approx b_w P$）。

3. **线性层算术强度闭式解**：
   $$I_{\text{linear}}(T) = \frac{2 P T}{b_w P + \text{Bytes}_{\text{act}}} \approx \frac{2 T}{b_w}$$
   - 在 **BF16**（$b_w = 2$）下，$I_{\text{linear}}(T) \approx T$；
   - 在 **W8/FP8 权重量化**（$b_w = 1$）下，$I_{\text{linear}}(T) \approx 2 T$——在相同算力峰值下，仅压缩权重位宽就能把算术强度翻倍，直接减半单步访存时间！

</div>

**Prefill 阶段（单请求处理长度 $S = L_{\text{in}}$ 的提示词，即 $T = S$）**：

1. **线性层天然 Compute-Bound**：在 BF16 下，只要单条输入 $S \ge 512$，就有 $I_{\text{prefill, linear}} \approx 512 > I^*_{\text{H100}} \approx 295.2$，即便批大小 $B = 1$ 也已稳居计算受限区。
2. **Self-Attention $O(S^2)$ 算力与交叉上下文长度 $S_{\text{cross}}$**：
   每层每个头执行 $Q K^\top$（$[S, d_{\text{head}}] \times [d_{\text{head}}, S]$，耗时 $2 d_{\text{head}} S^2$ FLOPs）与 $A V$（$[S, S] \times [S, d_{\text{head}}]$，耗时 $2 d_{\text{head}} S^2$ FLOPs）。对 $n_{\text{heads}}$ 个头与 $n_{\text{layers}}$ 层求和（利用 $n_{\text{heads}} d_{\text{head}} = d_{\text{model}}$）：
   $$\text{FLOPs}_{\text{attn, prefill}}(S) = 4 \, n_{\text{layers}} \, d_{\text{model}} \, S^2 \quad \xrightarrow{\text{因果下三角掩码跳过上三角}} \quad 2 \, n_{\text{layers}} \, d_{\text{model}} \, S^2$$
   全模型因果 Prefill 总计算量为 $\text{FLOPs}_{\text{prefill}}(S) = 2 P S + 2 n_{\text{layers}} d_{\text{model}} S^2$。令二次注意力项等于线性投影项，解得**二次项反超线性项的精确交叉长度**：
   $$2 n_{\text{layers}} d_{\text{model}} S_{\text{cross}}^2 = 2 P S_{\text{cross}} \implies S_{\text{cross}} = \frac{P}{n_{\text{layers}} \, d_{\text{model}}}$$
   代入 **Llama-3 70B**（$P = 70 \times 10^9,\, n_{\text{layers}} = 80,\, d_{\text{model}} = 8{,}192$）得 $S_{\text{cross}} \approx 106.8\text{K}$ tokens；一旦进入十万级上下文，二次注意力即主宰 TTFT（这是 [Lecture 11](../lec11-hybrid-llms/) DeepSeek-V3.2 引入 $O(S \cdot k)$ 稀疏注意力 DSA 的根本驱动力）。
3. **为何朴素实现会撞上访存墙？** 朴素注意力将尺寸为 $S \times S$ 的中间矩阵写回 HBM 再读出做 Softmax，引入 $O(n_{\text{layers}} n_{\text{heads}} S^2)$ 额外访存字节；**FlashAttention**（[Lecture 10](../lec10-efficient-attention/)）利用分块与 Online Softmax 将中间结果驻留片上 SRAM，把 HBM 读写降至仅读写 $Q, K, V, O$ 的 $O(n_{\text{layers}} d_{\text{model}} S)$，从而把长序列 Prefill 锁定在纯正的 Compute-Bound 区域（MFU 可达 $60\%\text{–}76\%$）。

### 3.3 Decode 阶段精确推导与两堵物理高墙

在 Decode 阶段，批大小 $B$ 的每个请求每步仅生成 $1$ 个新 Token（$T = B$），同时必须读取全模型权重与批内全部 $B$ 个请求各自长达 $S$ 的历史 KV Cache。

<div class="formula-card">
<div class="box-label">推导 3 · Decode 注意力算术强度消去律、临界批大小 $B^*$ 与上下文墙 $S_{\text{wall}}$</div>

1. **单 Token KV Cache 体积**：
   每层缓存 $K, V$ 两个张量（系数 $2$），每个张量含 $n_{\text{kv\_heads}} \cdot d_{\text{head}}$ 个元素：
   $$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{kv}}$$
   以 **Llama-3 70B（BF16）**（$n_{\text{layers}} = 80,\, n_{\text{kv\_heads}} = 8,\, d_{\text{head}} = 128,\, b_{\text{kv}} = 2\text{ B}$）为例：
   $$C_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$

2. **Decode Attention 算术强度的变量消去律**：
   单步中每个请求的 $1$ 个新 Query 向量与 $S$ 个历史 Key 做内积（$2 n_{\text{heads}} d_{\text{head}} S$ FLOPs），再与 $S$ 个历史 Value 加权求和（$2 n_{\text{heads}} d_{\text{head}} S$ FLOPs），整模型 $B$ 个请求总注意力计算量为 $4 n_{\text{layers}} n_{\text{heads}} d_{\text{head}} B S$；而从 HBM 读取历史 KV 的总字节数为 $B \cdot S \cdot C_{\text{KV}}$。两者相除：
   $$I_{\text{decode, attn}} = \frac{4 \, n_{\text{layers}} \, n_{\text{heads}} \, d_{\text{head}} \, B \, S}{2 \, n_{\text{layers}} \, n_{\text{kv\_heads}} \, d_{\text{head}} \, b_{\text{kv}} \, B \, S} = \frac{2}{b_{\text{kv}}} \cdot \frac{n_{\text{heads}}}{n_{\text{kv\_heads}}} = \frac{2 \, g_{\text{GQA}}}{b_{\text{kv}}}$$
   注意 **$B$、$S$、$n_{\text{layers}}$、$d_{\text{head}}$ 全部精确约掉**！在 BF16（$b_{\text{kv}} = 2$）下，$I_{\text{decode, attn}} = g_{\text{GQA}}$：标准 MHA 恒为 $1\text{ FLOP/Byte}$，Llama-3 70B（8:1 GQA）也仅有 $8\text{ FLOPs/Byte} \ll 295.2$。**只要请求间不共享前缀 KV，单纯增大批大小 $B$ 对提升 Decode Attention 算术强度毫无作用。**

3. **Decode 单步全局算术强度与临界批大小 $B^*(S)$**：
   合并线性层与注意力层：
   $$I_{\text{decode}}(B, S) = \frac{2 P B + 4 n_{\text{layers}} d_{\text{model}} B S}{b_w P + B \cdot S \cdot C_{\text{KV}}}$$
   令 $I_{\text{decode}}(B^*, S) = I^*$（将分子中的 $4 n_{\text{layers}} d_{\text{model}}$ 改写为 $I_{\text{decode, attn}} \cdot C_{\text{KV}}$），逐步求解 $B^*$：
   $$\begin{aligned}
   B^* \left(2 P + I_{\text{decode, attn}} \, S \, C_{\text{KV}}\right) &= I^* \left(b_w P + B^* S C_{\text{KV}}\right) \\
   B^* \left[2 P - S C_{\text{KV}} \left(I^* - I_{\text{decode, attn}}\right)\right] &= I^* b_w P \\
   \Longrightarrow \quad B^*(S) &= \frac{I^* b_w P}{2 P - S C_{\text{KV}} \left(I^* - I_{\text{decode, attn}}\right)}
   \end{aligned}$$
   当分母归零时，出现**不可逾越的临界上下文墙 $S_{\text{wall}}$**：
   $$S_{\text{wall}} = \frac{2 P}{C_{\text{KV}} \left(I^* - I_{\text{decode, attn}}\right)}$$
   代入 Llama-3 70B BF16 on H100（$2P = 1.4 \times 10^{11},\, C_{\text{KV}} = 327{,}680\text{ B},\, I^* = 295.2,\, I_{\text{decode, attn}} = 8$）：
   $$S_{\text{wall}} = \frac{1.4 \times 10^{11}}{327{,}680 \times (295.2 - 8)} \approx \mathbf{1{,}488\text{ tokens}}$$
   只要平均上下文超过约 **1.5K tokens**，哪怕拥有无限显存、把批大小推到无穷大，Decode 全局算术强度也**永远不可能触及 H100 的计算屋脊**！

</div>

上述推导将所有 LLM 推理引擎面临的 Decode 困境归结为**两堵物理高墙**：

- **第一堵墙：小批权重带宽墙（$B \cdot S \cdot C_{\text{KV}} \ll b_w P$）**
  此时 $I_{\text{decode}} \approx \frac{2B}{b_w}$。在单请求交互（$B = 1$, BF16）下，$I_{\text{decode}} \approx 1\text{ FLOP/Byte}$，H100 理论 MFU 暴跌至 $\frac{1}{295.2} \approx 0.34\%$——超过 $99.6\%$ 的算力周期都在空等 HBM 搬运权重，单步延迟被死锁在 $T_{\text{step}}^{\min} \ge \frac{b_w P}{\beta_{\text{HBM}}}$。
- **第二堵墙：长上下文 KV 带宽与容量墙（$B \cdot S \cdot C_{\text{KV}} \gtrsim b_w P$）**
  一方面算术强度的渐近天花板被压低为 $\lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2P}{S C_{\text{KV}}} + I_{\text{decode, attn}}$；另一方面单机 HBM 容量硬约束 $b_w P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$ 会在 $B$ 尚很小时就截断并发度。

### 3.4 Tail Latency、SLO Goodput 与临界相变规律

<div class="formula-card">
<div class="box-label">推导 4 · Raw Throughput 单调增长与 Goodput 断崖归零相变</div>

对于输入 $L_{\text{in}}$ tokens、输出 $L_{\text{out}}$ tokens 的请求 $r$，延迟拆解为：

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r), \qquad T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}$$

给定双指标服务等级目标 $(\text{SLO}_{\text{TTFT}},\, \text{SLO}_{\text{TPOT}})$，窗口 $\Delta t$ 内的**原始吞吐**与**有效吞吐**（Goodput）分别为：

$$\text{Raw Throughput} = \frac{\sum_{r \in \mathcal{R}_{\Delta t}} L_{\text{out}}(r)}{\Delta t}\; (\text{tok/s}), \qquad \text{Goodput} = \frac{1}{\Delta t}\sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]\; (\text{req/s})$$

在访存带宽受限区，单步 Decode 耗时 $T_{\text{step}}(B)$ 随批大小 $B$ 线性递增：

$$T_{\text{TPOT}}(B) \approx T_{\text{step}}(B) \approx \frac{b_w P + B \cdot S \cdot C_{\text{KV}}}{\beta_{\text{HBM}}}$$

由此得到输出 Token 原始吞吐率：

$$\Theta(B) = \frac{B}{T_{\text{step}}(B)} = \frac{\beta_{\text{HBM}}}{\dfrac{b_w P}{B} + S \cdot C_{\text{KV}}}$$

对 $B$ 求导可知 $\frac{d\Theta}{dB} > 0$，即 **Raw Throughput 随 $B$ 严格单调递增**；但 $T_{\text{TPOT}}(B)$ 同样随 $B$ 严格递增。解不等式 $T_{\text{TPOT}}(B) \le \text{SLO}_{\text{TPOT}}$，得 **SLO 允许的最大安全批大小**：

$$b_w P + B \cdot S \cdot C_{\text{KV}} \le \text{SLO}_{\text{TPOT}} \cdot \beta_{\text{HBM}} \implies B_{\text{SLO}} = \left\lfloor \frac{\text{SLO}_{\text{TPOT}} \cdot \beta_{\text{HBM}} - b_w P}{S \cdot C_{\text{KV}}} \right\rfloor$$

- 一旦调度器令 $B > B_{\text{SLO}}$，批内所有并发请求的 $T_{\text{TPOT}}$ 同步击穿 $\text{SLO}_{\text{TPOT}}$，出现 **Raw Throughput 触顶而 Goodput 断崖归零的相变**；
- 在队列入口侧，由 M/M/1 排队模型，当到达率 $\lambda$ 逼近最大服务率 $\mu$（利用率 $\rho = \lambda / \mu \to 1$）时，平均排队延迟 $T_{\text{queue}} = \frac{\rho}{\mu(1 - \rho)} \propto \frac{1}{1 - \rho}$ 呈双曲线发散，瞬间击穿 $\text{SLO}_{\text{TTFT}}$。

</div>

<div class="intuition-box">
<div class="box-label">工程警觉 · Raw Throughput 幻觉与 Clockwork 的现代回响</div>

在运行 `benchmark/bench_serving.py` 时，如果只盯着最后一行 `generation throughput (tok/s)`，靠无限放大并发度或关闭抢占把队列塞满，总能“刷出”漂亮的吞吐数字，但在真实在线服务中毫无意义。无论是 Clockwork 的“集中式时间表 + 早期拒收”，还是现代 LLM 集群（DistServe / Mooncake / Dynamo）优化的“在 90%–99% SLA Attainment 约束下的最大 Goodput per GPU”，核心都是在**主动约束并发与队列深度，防止系统越过 $B_{\text{SLO}}$ 与 $\rho \to 1$ 的相变悬崖**。

</div>

---

## 四、选读论文 1 精研：《Efficient LLM Serving Survey》四层优化全景

*A Survey on Efficient Inference for Large Language Models*（ACM Computing Surveys, 2025, DOI: `10.1145/3754448`）将 LLM 推理优化系统划分为**模型级**（Model-Level）与**系统级**（System-Level）两大正交维度，共同瞄准计算墙、HBM 带宽墙、显存容量墙与集群通信墙。

### 4.1 模型级优化（Model-Level Optimizations）：从算法源头改写 $P$、$C_{\text{KV}}$ 与 $O(S^2)$

| 优化子方向 | 核心机制与训练范式 | 代表方法与 Roofline 物理影响 |
| :--- | :--- | :--- |
| **模型量化（Quantization）** | 将 FP16/BF16 权重、激活或 KV 映射至 FP8/INT8/INT4 等低比特表示，通过 Scaling Factor 与 Zero-Point 控制误差；分为**训练后量化（PTQ）**与**量化感知训练（QAT）**。 | • **Weight-Only（GPTQ / AWQ）**：直接将 $b_w$ 减半或缩至 $1/4$，压低 Decode 权重搬运字节。<br>• **W8A8 / FP8（SmoothQuant）**：平滑激活异常值（Outliers），启用翻倍低比特 Tensor Core 加速 Prefill。<br>• **KV Cache 量化**：压低 $b_{\text{kv}}$，直接缩小 $C_{\text{KV}}$ 并按比例提升 $B_{\max}$ 与 $I_{\text{decode, attn}}$。 |
| **模型剪枝（Pruning）** | 移除冗余权重连接或网络结构单元，直接降低有效参数量 $P$。 | • **非结构化/半结构化剪枝（SparseGPT, Wanda）**：免重训练识别低重要度权重，结合 GPU 硬件 **$2:4$ 结构化稀疏**实现矩阵乘翻倍。<br>• **结构化剪枝**：直接裁剪注意力头、FFN 中间维度或整层网络，直接缩减稠密矩阵尺寸。 |
| **知识蒸馏（Knowledge Distillation）** | 利用大教师模型的 Logits、中间特征或合成数据训练紧凑学生模型。 | • **白盒与黑盒蒸馏**：将百亿/千亿级能力迁移至 4B–8B 高并发模型。<br>• **上下文蒸馏（Context Distillation）**：将静态长语料离线压缩进紧凑 KV 表示（对应 [L16 Cartridges](../lec16-memory/)，省 $38.6\times$ KV 显存）。 |
| **高效架构设计（Efficient Architectures）** | 从计算图拓扑重构注意力与前馈网络，根除 $O(S^2)$ 与线性增长的 KV 副本。 | • **KV 共享与压缩**：MHA $\to$ MQA $\to$ GQA $\to$ DeepSeek **MLA**（低秩联合投影压缩 KV）；滑动窗口与分块稀疏注意力（如 [L11 DeepSeek-V3.2 DSA](../lec11-hybrid-llms/)）。<br>• **线性/混合架构**：线性注意力、SSM / Mamba 用固定尺寸隐状态取代随长度增长的 KV Cache。<br>• **混合专家（MoE）**：Top-$k$ 门控稀疏激活，仅加载少量专家权重以解耦总参数量与单步算力/访存。 |
| **动态推理与投机解码（Dynamic Inference）** | 按样本或 Token 难度动态调整单步计算路径，打破严格串行解码。 | • **早退（Early Exiting）与 Token 裁剪**：简单样本浅层退出或丢弃冗余上下文 Token。<br>• **投机解码（Speculative Decoding）**：轻量草稿模型连猜 $\gamma$ 步，目标大模型单次并行验证并执行无损拒绝采样，把 $B=1$ GEMV 转化为 $B=\gamma+1$ 批量验证以拉升算术强度（[L07](../lec07-speculative-decoding/)）。 |

### 4.2 系统级优化（System-Level Optimizations）：不改数学语义压榨硬件极限

1. **内存管理（Memory Management）**：
   - **虚拟分页显存（PagedAttention）**：针对自回归 KV Cache 动态增长与连续预分配导致的严重内外碎片，借鉴 OS 分页机制将 KV 切分为固定物理块，以块表映射非连续逻辑序列，将显存浪费压至单块尾以内，显著抬升 $B_{\max}$。
   - **分层与弹性显存池**：打通 GPU HBM $\leftrightarrow$ CPU DRAM $\leftrightarrow$ NVMe SSD 三级存储（如 [L09 Strata](../lec09-context-management/)、[M4 HiCache](../milestone4-advanced/)），以及多模型共享 GPU 时的显存气球弹性伸缩（[L18 Prism `kvcached`](../lec18-multitenancy/)）。
2. **批处理与调度策略（Batching & Request Scheduling）**：
   - **迭代级连续批处理（Orca）**：在每个单 Token 迭代边界即时回收完成请求并接入新请求，消除请求级静态批处理气泡（[L05](../lec05-batching/)）。
   - **分块预填充（Chunked Prefill，如 Sarathi-Serve）**：将长 Prompt 切分为固定 Token 预算的微块，把 Decode Token 搭便车混批进 Compute-Bound 预填充块中实现无停顿流水（[L06](../lec06-disaggregation/)、[M3](../milestone3-chunked-radix/)）。
   - **前缀缓存复用（Prefix Caching）**：通过 Radix Tree（如 SGLang RadixAttention）在多轮对话、Few-shot 与 Agent 工作流间自动共享公共前缀 KV，跳过重复 Prefill（[L03](../lec03-serving-engines/)、[M3](../milestone3-chunked-radix/)）。
3. **算子内核与编译层（Kernel-Level & Hardware Co-Design）**：
   - **IO-Aware 算子融合**：FlashAttention 1–4 消除 $O(S^2)$ 中间注意力矩阵往返 HBM 访存；FlashInfer 以统一 Block-Sparse 抽象支持 Paged KV、Ragged Prefill 与 Cascade 前缀树（[L10](../lec10-efficient-attention/)）。
   - **消除软件启动气泡**：CUDA Graphs 录制并整图下发固定形状 Decode 步，消灭 CPU/Python Kernel Launch 微秒气泡；反量化融合 GEMM 消除权重解压中间写回（[M2](../milestone2-paged-kv/)）。
4. **分布式与集群服务（Distributed & Cluster-Level Serving）**：
   - **多维与动态并行**：组合编排 TP、PP、SP/CP、EP，并在运行期按并发与上下文长度动态切换（Arctic Shift Parallelism、Helix 时分重切分，见 [L02](../lec02-parallelism/)、[L12](../lec12-moe-serving/)）。
   - **PD 物理分离（Prefill-Decode Disaggregation）**：DistServe、Splitwise、Mooncake 与 NVIDIA Dynamo 将算力密集型 Prefill 与带宽/容量密集型 Decode 拆至独立节点池，经 NVLink/RDMA（NIXL）高速传递 KV，根除两阶段互扰（[L06](../lec06-disaggregation/)）。
   - **语义感知路由与 GPU OS 隔离**：前缀亲和路由（Preble，[L14](../lec14-routing-balancing/)）、多步 Agent 程序级调度（Autellix / Parrot，[L15](../lec15-agentic-workflows/)）、RL 后训练混合推理底座（HybridFlow / RLHFuse，[L17](../lec17-rl-serving/)）与微架构 TPC 强隔离（LithOS，[L18](../lec18-multitenancy/)）。

### 4.3 全栈四层坐标 $\to$ Roofline 变量 $\to$ CS349D 讲次映射表

| 系统层级 | 改写的 Roofline 核心变量 | 代表技术原语 | CS349D 对应讲次与 MiniEngine 里程碑 |
| :--- | :--- | :--- | :--- |
| **Model-Level** | 缩减 $P, b_w, C_{\text{KV}}$；将 $O(S^2)$ 降至 $O(S \cdot k)$ | FP8/INT4 量化、$2:4$ 剪枝、Cartridges 蒸馏、GQA/MLA、DSA、Mamba 混合态、MoE、投机解码 | [L07](../lec07-speculative-decoding/)、[L11](../lec11-hybrid-llms/)、[L12](../lec12-moe-serving/)、[L16](../lec16-memory/)<br>[MiniEngine M4 Track 2](../milestone4-advanced/) |
| **Kernel-Level** | 消除中间激活 HBM 访存，逼近 $\Pi_{\text{peak}}$ 与 $\beta_{\text{HBM}}$ | FlashAttention 1–4、FlashInfer、FlashMoE 常驻融合核、CUDA Graph / `torch.compile` | [L10](../lec10-efficient-attention/)、[L12](../lec12-moe-serving/)<br>[MiniEngine M2](../milestone2-paged-kv/) |
| **Engine-Level** | 消除显存碎片抬升 $B_{\max}$、跳过重复 Prefill、消除气泡 | Continuous Batching、PagedAttention、RadixAttention、Chunked Prefill、分层 KV 池（Strata/CacheGen） | [L03](../lec03-serving-engines/)、[L05](../lec05-batching/)、[L08](../lec08-sglang-guest/)、[L09](../lec09-context-management/)<br>[M1](../milestone1-batching/)、[M2](../milestone2-paged-kv/)、[M3](../milestone3-chunked-radix/)、[M4 Track 1](../milestone4-advanced/) |
| **Cluster-Level** | 聚合多卡 $\beta_{\text{HBM}}$、物理隔离 P/D 干扰、跨节点亲和 | TP/PP/SP/EP & Arctic/Helix、PD 分离（DistServe/Dynamo）、Preble 路由、Autellix、veRL、LithOS/Prism | [L02](../lec02-parallelism/)、[L06](../lec06-disaggregation/)、[L14](../lec14-routing-balancing/)–[L15](../lec15-agentic-workflows/)、[L17](../lec17-rl-serving/)–[L18](../lec18-multitenancy/) |

---

## 五、选读论文 2 精研：《Clockwork》确定性服务基线与范式断代

在进入动态复杂的自回归引擎前，**Arpan Gujarati et al.（USENIX OSDI '20）《Serving DNNs like Clockwork: Performance Predictability from the Bottom Up》** 提供了前 LLM 时代追求极致可预测尾延迟的黄金参照系。

### 5.1 传统 DNN 推理尾延迟不可预测的三大根源

单次前向传播（如 ResNet / BERT）本质上是固定计算图，但 TensorFlow Serving、Clipper 等系统在共享 GPU 集群托管成百上千个模型时，仍频繁击穿毫秒级 p99 SLO（如 $\le 100\text{ ms}$）。Clockwork 剖析发现，尾延迟毛刺源于软硬件栈各层叠加的**合并非确定性干扰（Coalesced Interference）**：

1. **硬件并发争抢与缓存驱逐**：同一 GPU 上多推理流并发执行时，SM 时间片、L2 Cache、显存控制器与 PCIe 总线隐式竞争，缓存行频繁被驱逐，造成单次推理耗时剧烈抖动。
2. **动态内存分配与运行时 GC 停顿**：框架在请求期动态 `malloc/free` 张量显存与主机内存，触发分配器锁竞争、碎片整理以及宿主运行时（JVM/Python/C++）随机垃圾回收（GC）停顿，制造数十毫秒长尾。
3. **不可控动态批处理与隐藏异步队列**：框架与驱动内部多级异步队列、自适应等待窗与 GPU 上下文切换使排队与执行时间相互耦合，上层调度器无法回答“某批次在某张 GPU 上究竟何时会结束”。

### 5.2 自底向上的确定性架构（Bottom-Up Determinism）

Clockwork 放弃“在不可预测的 Worker 上用概率统计边界 + 大量冗余资源（Over-provisioning）兜底 SLO”的旧思路，转而自底向上彻底清除方差，把分布式 GPU 集群变成精确到微秒级的“发条时钟”：

1. **底层 · 确定性 Worker 执行层（Deterministic Workers）**：
   - **无抢占独占串行执行**：每张 GPU 严格按串行队列一次只执行来自控制器的单个原子命令（四类原子动作：`LoadWeights`、`EvictWeights`、`Infer`（含 H2D + 前向 + D2H）以及对应缓存管理），**严禁同卡并发执行多流竞争 SM/L2**。
   - **全静态预分配内存池**：启动时一次性划定全部锁页主机内存（Pinned Host Memory）与 GPU 显存，预分配固定权重槽位与激活缓冲区，运行期**零动态 `malloc/free`、零 GC**。
   - **微秒级紧致时间画像**：消除抖动源后，任意 `(Model m, BatchSize b)` 的执行耗时 $T_{\text{exec}}(m, b)$ 与权重加载耗时 $T_{\text{load}}(m)$ 高度确定，**相对方差收敛至 $1\%\text{–}2\%$ 以内**，上线前离线标定即可精确复现。

2. **上层 · 集中式全局控制器（Centralized Controller）**：
   - **全知全局时间轴**：维护集群每张 GPU 当前驻留的热模型表，以及任务队列排期结束的精确未来时间戳 $t_{\text{avail}}(g)$。
   - **精确 SLO 准入控制**：面对携带截止期限 $D_r = t_{\text{arrival}} + \text{SLO}$ 的请求 $r$，控制器精确推算将其调度到 GPU $g$ 组成批大小 $b$ 时的预计完成时间：
     $$t_{\text{finish}}(r, g, b) = \max\bigl(t_{\text{now}},\, t_{\text{avail}}(g)\bigr) + T_{\text{load\_if\_cold}}(m, g) + T_{\text{exec}}(m, b) \le D_r$$
     优先复用热权重并合并批次，下发命令时附带严格的**最早/最晚执行时间窗**。
   - **主动早拒绝（Proactive Early Rejection）**：若全集群无任何 GPU 能在 $D_r$ 前完成该请求，控制器在**入队前直接拒绝**，阻断注定违约的请求占用 GPU 周期，像防火墙一样保护所有已承诺请求的 SLO。
   - **高密度多模型整合**：借助精确的 CPU $\leftrightarrow$ GPU 权重换入换出排期，在共享集群上整合**数千个总显存远超 GPU 容量的独立模型**，在高负载下仍维持 **$99.999\%$ 级 SLO 达成率**。

### 5.3 架构对照图解：Determinism-First vs 动态统计复用

```text
========================================================================================
范式 A：Clockwork（OSDI '20）—— Determinism-First（前 LLM 静态 DNN 推理）
========================================================================================
  [Requests w/ Deadline D_r]
             │
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ Centralized Controller（全知全局控制器）                                         │
  │  • 维护每张 GPU 的精确空闲时间戳 t_avail(g) 与显存热模型表                       │
  │  • 离线标定微秒级执行画像：T_exec(m, b) [方差 < 1–2%]                            │
  │  • 精确准入：t_finish = max(t_now, t_avail(g)) + T_load + T_exec(m, b) <= D_r ?  │
  │      ├── NO  ──▶ Proactive Early Rejection（入队前丢弃，隔离保护已承诺 SLO）     │
  │      └── YES ──▶ 下发带时间窗约束的原子命令（LoadWeights / Evict / Infer）       │
  └──────────────────────────────────────────────────────────────────────────────────┘
             │ (Strict Serial Command Queue)
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ Isolated Worker GPU（无抢占、全静态隔离执行器）                                  │
  │  [Static Pinned Host Pool] ═══(Zero malloc / Zero GC)═══▶ [Static GPU VRAM Pool] │
  │  • 单卡同一时刻仅执行 1 个独占 Kernel 图（零 SM / L2 竞争，零上下文切换）        │
  │  • 请求间完全无状态；推理完毕立即释放激活缓冲，无动态膨胀 Cache                  │
  └──────────────────────────────────────────────────────────────────────────────────┘


========================================================================================
范式 B：现代 LLM 推理系统（2022–2026）—— Dynamic Statistical Multiplexing（自回归生成）
========================================================================================
  [Requests: L_in 已知, L_out 直到采样出 EOS 前完全未知]
             │
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ Iteration-Level Continuous Scheduler（迭代级连续调度 + PD 分离 / 前缀感知路由）  │
  │  • 每生成 1 个 Token 边界即时接纳新请求、回收完成请求，打破整批同步等待          │
  │  • 冲突消解：Chunked Prefill（混批搭便车）或 PD Disaggregation（物理池隔离）     │
  │  • 过载防火墙（承袭 Clockwork）：预测式早期拒绝 / 显存满载 Decode 抢占重算       │
  └──────────────────────────────────────────────────────────────────────────────────┘
             │ (Dynamic Irregular Batches: Prefill GEMM + Decode GEMV)
             ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │ GPU Execution + Virtualized Memory Engine（分页显存池 + 融合算子内核）           │
  │  [Static Weights] + [Paged KV Cache Pool (随 L_out 动态增长, RadixTree 共享)]    │
  │  • Prefill：Compute-Bound（GEMM + O(S^2) FlashAttention）──▶ 主导 TTFT          │
  │  • Decode ：Memory-BW-Bound（GEMV + 扫描 Weights + 全量 KV）──▶ 主导 TPOT       │
  └──────────────────────────────────────────────────────────────────────────────────┘
```

| 对比维度 | Clockwork（OSDI '20，静态 DNN 时代） | 现代 LLM 推理引擎（2022–2026，自回归时代） |
| :--- | :--- | :--- |
| **计算图与步数确定性** | 单次前向传播（1-shot），计算量由 `(m, b)` 事前唯一确定。 | 双阶段异构（1 次 Prefill + $L_{\text{out}}$ 次串行 Decode），$L_{\text{out}}$ 依赖运行期采样，事前未知。 |
| **请求状态与显存模型** | **完全无状态**；启动全静态预分配权重槽与激活缓冲，零动态分配。 | **强有状态**；KV Cache 随生成线性增长，跨请求体积相差 $100\times$ 以上，必须依赖 **PagedAttention** 分页虚拟化。 |
| **核心尾延迟干扰源** | 并发流争抢 SM/L2、动态分配器锁与 GC 停顿、驱动上下文切换。 | **队头阻塞（HoL Blocking）**、**长 Prefill 阻塞在跑 Decode（Generation Stalls）**、KV 满载触发的抢占重算（Retraction）。 |
| **SLO 保障核心手段** | 底层消除方差 $\to$ 集中式确定性排期与早期拒收。 | 迭代级连续批处理（Orca）、PD 物理分离（DistServe/Dynamo）、Chunked Prefill（Sarathi）、预测式早拒收（Mooncake）与硬件 TPC 隔离（LithOS）。 |

### 5.4 为何自回归 LLM 击碎 Clockwork，又继承了哪些系统基因？

**无法直接照搬的三重结构性冲突**：
1. **步数不可预知**：输出长度 $L_{\text{out}}$ 在采样出 `EOS` 前为随机变量，单请求的精确完成时间 $T_{\text{exec}}(m, b)$ 不复存在；
2. **状态跨步膨胀**：长短跨越 $100\text{–}100{,}000$ tokens 的持久 KV Cache 无法用静态固定槽位高效承载，否则会产生灾难性内部碎片；
3. **单请求独占致算力归零**：若像 Clockwork 那样禁止跨请求动态拼批，Decode 在 $B=1$ 时 MFU 跌至 $<1\%$，集群成本完全不可接受。

**一脉相承的三条 Clockwork 系统基因**：
- **底层隔离重建可控延迟** $\to$ [Lecture 06 DistServe / Splitwise](../lec06-disaggregation/) 通过 Prefill–Decode 物理分离消除两阶段混跑干扰；
- **过载保护的早期准入拒绝** $\to$ [Lecture 09 Mooncake](../lec09-context-management/) 直接承袭 Proactive Early Rejection，基于队列与前缀命中预测提前拒收注定违约 TTFT SLO 的请求；
- **微秒级硬件确定性执行** $\to$ [Lecture 18 LithOS](../lec18-multitenancy/) 通过 **Kernel Atomizer**（内核原子化切分）与 **TPC 空间窃取**在 GPU 底层重拾 Clockwork 的确定性多租户隔离。

---

## 六、研讨课推导演练与工程自测（Worked Seminar Exercises）

{% details 研讨题 1：Roofline 交叉点与容量墙 vs 带宽墙诊断（Llama-3 70B on 4×H100） %}

**问题设定**：在 **4 张 NVIDIA H100 SXM5（80 GiB HBM3/卡）** 上以张量并行 $\text{TP} = 4$ 部署 BF16 精度的 Llama-3 70B（$P = 70 \times 10^9$，$n_{\text{layers}} = 80$，$d_{\text{model}} = 8{,}192$，$C_{\text{KV}} = 320\text{ KiB/token}$）。为统一二进制显存口径，计 4 卡权重（含嵌入与对齐）共占 $140\text{ GiB}$（每卡 $35\text{ GiB}$），每卡另留 $10\text{ GiB}$ 给激活、CUDA Graph 与框架开销，则 4 卡可用于存储 KV Cache 的显存总预算为 $M_{\text{KV}} = 4 \times (80 - 35 - 10) = 140\text{ GiB}$。已知单卡 H100 BF16 屋脊点 $I^* = 295.2\text{ FLOPs/Byte}$，4 卡总算力 $3{,}956\text{ TFLOPS}$，总 HBM3 带宽 $\beta_{\text{total}} = 4 \times 3.35 = 13.4\text{ TB/s}$（暂忽略 TP 通信以求理论上限）。

1. 分别计算平均上下文长度 $S = 1\text{K}$（$1{,}024$ tokens）与 $S = 32\text{K}$（$32{,}768$ tokens）时的**显存容量最大批大小** $B_{\max}$。
2. 利用完整 Decode 算术强度公式，计算两种场景在 $B = B_{\max}$ 时的 $I_{\text{decode}}(B_{\max}, S)$ 与理论 MFU 上限。
3. 在 $S = 1\text{K}$ 下，分别求 $\text{SLO}_{\text{TPOT}} = 25\text{ ms}$ 与 $15\text{ ms}$ 时的带宽受限最大批大小 $B_{\text{SLO}}$，对比 $B_{\max}$ 诊断系统瓶颈。

**完整逐步推导**：

1. **显存容量上限 $B_{\max}$**：
   - $S = 1{,}024$ 时，单请求 KV 体积：
     $$V_{\text{KV}}(1\text{K}) = 1{,}024 \times 320\text{ KiB} = 320\text{ MiB} = 0.3125\text{ GiB}$$
     $$B_{\max}(1\text{K}) = \left\lfloor \frac{140\text{ GiB}}{0.3125\text{ GiB}} \right\rfloor = 448$$
   - $S = 32{,}768$ 时，单请求 KV 体积为 $32 \times 0.3125\text{ GiB} = 10\text{ GiB}$：
     $$B_{\max}(32\text{K}) = \left\lfloor \frac{140\text{ GiB}}{10\text{ GiB}} \right\rfloor = 14$$

2. **对应算术强度与理论 MFU 上限**：
   当 $B = B_{\max}$ 时，KV Cache 恰好占满 $140\text{ GiB}$，与权重合计每步需从 4 卡 HBM 读取 $280\text{ GiB} = 280 \times 2^{30}\text{ B} \approx 3.0065 \times 10^{11}\text{ B}$。注意力计算系数 $4 n_{\text{layers}} d_{\text{model}} = 4 \times 80 \times 8{,}192 = 2{,}621{,}440$。
   - **$S = 1\text{K},\, B_{\max} = 448$**：
     - 线性层 FLOPs $= 2 \times 70 \times 10^9 \times 448 = 6.272 \times 10^{13}$；
     - 注意力 FLOPs $= 2{,}621{,}440 \times 448 \times 1{,}024 \approx 1.203 \times 10^{12}$（占线性层 $< 2\%$）；
     - 全局算术强度与 MFU：
       $$I_{\text{decode}}(448, 1\text{K}) = \frac{6.392 \times 10^{13}}{3.0065 \times 10^{11}} \approx \mathbf{212.6}\text{ FLOPs/Byte} < 295.2, \qquad \text{MFU}_{\max} = \frac{212.6}{295.2} \approx \mathbf{72.0\%}$$
   - **$S = 32\text{K},\, B_{\max} = 14$**：
     - 线性层 FLOPs $= 2 \times 70 \times 10^9 \times 14 = 1.960 \times 10^{12}$；
     - 注意力 FLOPs $= 2{,}621{,}440 \times 14 \times 32{,}768 \approx 1.203 \times 10^{12}$（已高达线性层的 $61.4\%$！）；
     - 全局算术强度与 MFU：
       $$I_{\text{decode}}(14, 32\text{K}) = \frac{3.163 \times 10^{12}}{3.0065 \times 10^{11}} \approx \mathbf{10.5}\text{ FLOPs/Byte} \ll 295.2, \qquad \text{MFU}_{\max} = \frac{10.5}{295.2} \approx \mathbf{3.56\%}$$
     即便假设显存无限令 $B \to \infty$，渐近算术强度极限仍仅为 $\frac{1.4 \times 10^{11}}{32{,}768 \times 327{,}680} + 8 \approx 21.0\text{ FLOPs/Byte}$（不足屋脊点 $7.2\%$）。

3. **SLO 带宽天花板 $B_{\text{SLO}}$（$S = 1\text{K}$）**：
   因为 $I_{\text{decode}} < I^*$，单步耗时受总 HBM 带宽 $\beta_{\text{total}} = 13.4 \times 10^{12}\text{ B/s}$ 约束：
   - **当 $\text{SLO}_{\text{TPOT}} = 25\text{ ms}$**：单步最大可搬运字节数为 $13.4 \times 10^{12} \times 0.025 = 3.35 \times 10^{11}\text{ B} \approx 312.0\text{ GiB}$。扣除 $140\text{ GiB}$ 权重后余 $172.0\text{ GiB}$ 给 KV：
     $$B_{\text{SLO}}(25\text{ ms}) = \left\lfloor \frac{172.0}{0.3125} \right\rfloor = 550 > B_{\max}(448)$$
     此时系统**先撞上显存容量墙**，优化优先级是 PagedAttention 与 KV 压缩/量化。
   - **当 $\text{SLO}_{\text{TPOT}} = 15\text{ ms}$**：单步最大可搬运字节数为 $13.4 \times 10^{12} \times 0.015 = 2.01 \times 10^{11}\text{ B} \approx 187.2\text{ GiB}$。扣除 $140\text{ GiB}$ 权重后仅余 $47.2\text{ GiB}$ 给 KV：
     $$B_{\text{SLO}}(15\text{ ms}) = \left\lfloor \frac{47.2}{0.3125} \right\rfloor = 151 < B_{\max}(448)$$
     此时系统反转为**先撞上 HBM 带宽墙**，显存尚大量闲置，优化优先级转为 FP8 权重量化、投机解码或更大 TP / PD 分离。

{% enddetails %}

{% details 研讨题 2：顺序统计量气泡推导——为何 Clockwork 准入控制在 `--randomness 0.5` 负载下崩塌？ %}

**问题设定**：在 `CS349D-miniengine` 默认压测 `python -m benchmark.bench_serving --input-len 1024 --output-len 512 --randomness 0.5` 中，每个请求的输入长度 $L_{\text{in}} \sim \text{Uniform}[512, 1024]$，输出长度 $L_{\text{out}} \sim \text{Uniform}[256, 512]$。

1. 假设采用传统**请求级静态批处理**，批大小 $B = 16$，整批必须等待最长请求采样出 `EOS` 后才整体释放并接纳新批。从分布函数（CDF）出发，严格推导批内最大步数期望 $\mathbb{E}[L_{\max}]$ 及平均槽位气泡率 $\eta_{\text{waste}}$，并分析其对 p99 TTFT 的破坏。
2. 说明 Clockwork 集中式静态计时模型失效的根因，以及其哪项核心机制被现代系统继承。

**完整逐步推导**：

1. **最大值顺序统计量期望的严格证明**：
   设批内 $B$ 个独立请求的输出长度 $L_1, \dots, L_B \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}[a, b]$，其中 $a = 256,\, b = 512$，令 $M = \max_{1 \le i \le B} L_i$。
   - **第一步（求累积分布函数 CDF）**：最大值不超过 $x$ 当且仅当所有样本均不超过 $x$：
     $$F_M(x) = P(M \le x) = \prod_{i=1}^{B} P(L_i \le x) = \left(\frac{x - a}{b - a}\right)^{B}, \qquad x \in [a, b]$$
   - **第二步（求概率密度函数 PDF）**：对 $x$ 求导：
     $$f_M(x) = \frac{d}{dx} F_M(x) = \frac{B}{b - a} \left(\frac{x - a}{b - a}\right)^{B - 1}$$
   - **第三步（换元积分求期望）**：令 $u = \frac{x - a}{b - a} \in [0, 1]$，则 $x = a + (b - a)u$，$dx = (b - a)\,du$：
     $$\begin{aligned}
     \mathbb{E}[M] &= \int_{a}^{b} x \, f_M(x)\,dx = \int_{0}^{1} \bigl(a + (b - a)u\bigr) B u^{B - 1}\,du \\
     &= a \left[u^B\right]_{0}^{1} + (b - a) B \left[\frac{u^{B + 1}}{B + 1}\right]_{0}^{1} = a + (b - a)\frac{B}{B + 1}
     \end{aligned}$$
   - **第四步（代入数值求气泡率）**：代入 $a = 256,\, b = 512,\, B = 16$：
     $$\mathbb{E}[L_{\max}] = 256 + 256 \times \frac{16}{17} \approx 496.94\text{ 步}, \qquad \mathbb{E}[L_i] = \frac{256 + 512}{2} = 384\text{ 步}$$
     $$\eta_{\text{waste}} = 1 - \frac{\mathbb{E}[L_i]}{\mathbb{E}[L_{\max}]} = 1 - \frac{384}{496.94} \approx \mathbf{22.7\%}$$
   - **p99 TTFT 恶化机理**：整批在近 500 步的解码期内，早已结束的短请求持续霸占 KV 显存槽位，而所有新到达请求被锁死在等待队列外无法启动 Prefill，形成严重**队头阻塞（Head-of-Line Blocking）**，直接拉爆 p99 TTFT。

2. **Clockwork 失效根源与思想继承**：
   - **失效根源**：Clockwork 依赖启动前即知晓窄方差的 $T_{\text{exec}}(m, b)$；自回归采样使 $L_i$ 在 `EOS` 之前不可知，单批耗时分布变宽、KV 显存需求动态膨胀，迫使引擎演进为 **Orca 迭代级连续批处理**（[L05](../lec05-batching/)）与 **PagedAttention**（[L03](../lec03-serving-engines/)）。
   - **思想继承**：Clockwork 的**主动早拒绝**（Proactive Early Rejection）被 **Mooncake**（[L09](../lec09-context-management/)）直接继承——当调度器结合队列深度与前缀命中率预测新请求注定违背 TTFT SLO 时，在接入前即早期拒收，保护已承接请求的尾延迟与有效 Goodput。

{% enddetails %}

{% details 研讨题 3：Keshav Pass 2/3 审稿实战——解剖声称“吞吐提升 4.2×”的论文 FastServeX %}

**问题设定**：假设你在研讨课领读一篇投稿论文 *FastServeX*，其核心摘要宣称：
> “我们提出了一种自适应静态批处理与轻量级 KV 剪枝框架 *FastServeX*。在 1 张 A100（40 GB）上运行 Llama-2 7B，使用固定输入 512 tokens、固定输出 128 tokens 的合成数据集，相比原生 HuggingFace `transformers` 取得 **$4.2\times$ 生成吞吐提升**，同时 WikiText-2 困惑度仅上升 0.3。”

请依据 **Keshav Five Cs** 与 **AI 推理系统 5 项硬核审计清单**，指出至少 4 处致命漏洞并给出 Pass 3 公平复现方案。

**审稿意见与复现方案**：

1. **基线代际严重失真（违反 Context & Baseline Fairness）**：对比未做推理系统优化的原生 `transformers.generate()`（无 Continuous Batching、PagedAttention、FlashInfer 与 CUDA Graphs）属于稻草人基线；$4.2\times$ 提速极可能仅来自基础批处理与融合注意力，而非宣称的新调度算法。必须与同版本且开启全套标准优化的 **vLLM / SGLang / TensorRT-LLM** 对比。
2. **定长合成负载刻意隐藏核心短板（违反 Correctness — Workloads）**：固定 512/128 负载使批内所有请求同步结束，人为消除了静态批处理在变长重尾流量（WildChat / ShareGPT）下 $20\%\text{–}40\%$ 的气泡与队头阻塞，也完全无法压测 KV 剪枝在长上下文（8K–32K）下的真实压力。
3. **只报 Raw Throughput 隐匿尾延迟与 Goodput（违反 Correctness — Tail Latency）**：访存受限的 Decode 只要无视延迟强行攒大 Batch 就能推高离线 tok/s，但极易击穿交互式服务的 p99 TTFT 与 p99 TPOT SLO。
4. **质量指标失真且缺少逐项消融（违反 Clarity & Ablation Validity）**：
   - 仅报 WikiText-2 困惑度无法反映 KV 剪枝对长文检索（Needle-in-a-Haystack / RULER）与多步推理（**GSM8K / MMLU / LiveCodeBench**）的断崖式破坏；
   - 将“自适应批处理”与“KV 剪枝”打包评测却不做逐项消融，无法归因两者各自的净收益。

**Pass 3 公平复现协议**：在同一 A100/H100 上以开启 Continuous Batching + PagedAttention 的现代引擎作基线；切换至 `--randomness 0.5` 及真实 WildChat/长上下文（8K–32K）轨迹；绘制 **Throughput vs p99 TTFT / p99 TPOT 帕累托前沿**与 **SLO Goodput 曲线**；逐项拆开批处理与 KV 剪枝做消融，并以 `bench_accuracy.py`（MMLU / GSM8K）+ 长文检索检验输出保真度。

{% enddetails %}

{% details 研讨题 4：MiniEngine 实验卡（GCP L4）屋脊点与量化杠杆的精确边界 %}

**问题设定**：`CS349D-MiniEngine` 默认在单张 **GCP NVIDIA L4**（$24\text{ GB}$ GDDR6，FP16 稠密峰值 $\Pi_{\text{peak}} = 121\text{ TFLOPS}$，显存带宽 $\beta_{\text{HBM}} = 300\text{ GB/s}$）上部署 BF16 的 `Qwen3-4B`（参数量 $P \approx 4 \times 10^9$）。

1. 对比 L4 与 H100 的硬件屋脊点 $I^*$，说明在相同模型和批大小下，L4 相比 H100 更容易卡在计算墙还是显存带宽墙？
2. 若仅对权重做 **W8A16 量化**（$b_w: 2 \to 1\text{ B}$，$b_{\text{kv}}$ 保持 $2\text{ B}$），分别分析短上下文低并发（$B = 8, S = 256$）与超长上下文（$B = 8, S = 32\text{K}$）下的 Decode 单步提速差异。

**完整分析**：

1. **屋脊点对比**：$I^*_{\text{L4}} = \frac{121 \times 10^{12}}{300 \times 10^9} \approx \mathbf{403.3}\text{ FLOPs/Byte} > I^*_{\text{H100}} \approx \mathbf{295.2}\text{ FLOPs/Byte}$。由于 L4 的算力带宽比更高（GDDR6 带宽相对算力更窄），达到计算受限所需的有效批大小 $B^*$ 比 H100 高出约 $36.6\%$，因此 **L4 上的 Decode 比 H100 更顽固地处于显存带宽受限区**。
2. **W8A16 权重量化的双区间表现**：
   - **短上下文（$S = 256$）**：权重体积 $2P \approx 8\text{ GB}$ 远大于批内总 KV 体积，单步访存时间由权重主导；将 $b_w$ 减半可直接把 HBM 权重读取时间缩短近 **$2\times$**，TPOT 接近翻倍提速。
   - **超长上下文（$S = 32\text{K}$）**：批内总 KV 读取字节 $B \cdot S \cdot C_{\text{KV}}$ 反超权重体积，成为 HBM 带宽主宰；此时仅压缩权重 $b_w$ 收益急剧衰减，必须同步压缩 $b_{\text{kv}}$（KV Cache 量化）、引入 GQA/MLA 或前缀复用才能有效降低 TPOT。

{% enddetails %}

---

<div class="takeaway">

**本章核心带走（Key Takeaway）**：AI 推理基础设施的全部复杂性，源于自回归生成同时击碎了传统 DNN 服务（Clockwork）的两项前提——**步数静态确定性**与**请求无状态性**。穿透后续 18 讲论文包装的通用工具只有两件：用 **Keshav 三遍法**直击隐含假设与实验公平性，用 **Roofline 算术强度与 Goodput 相变方程**定位每一项技术究竟改写了哪个物理项。下一步请进入 [Lecture 02：分布式推理并行](../lec02-parallelism/)，将单卡 Roofline 扩展至多卡互联与通信账本，或直接着手 [MiniEngine Milestone 1](../milestone1-batching/) 拆解调度器源码。

</div>
