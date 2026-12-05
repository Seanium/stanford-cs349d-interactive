---
title: Stanford CS349D (Spring 2026)：AI 推理基础设施
---

大语言模型（LLM）与 Agentic AI 的规模化部署，已将 AI 系统工程的核心瓶颈从离线预训练全面推向**在线推理基础设施（AI Inference Infrastructure）**。本交互精学版全面整合 **Stanford CS349D（Spring 2026，主讲：Christos Kozyrakis）** 的全部 19 讲课程、29 篇必读与 19 篇选读共 48 篇前沿论文，以及 **CS349D-MiniEngine** 四大系统实战里程碑，构建从单卡 Roofline 第一性原理到千卡集群多租户调度的完整知识体系。

<div class="interactive-widget" data-widget="cs349d-roadmap"></div>

## <span class="step-badge">Step 1</span> 课程定位、教学体系与 CS349D-MiniEngine 实战架构

Stanford CS349D 是一门高强度的研究生级**前沿论文研讨 + 系统从零构建（Seminar + Systems Building）**混合课程。由于研讨课本身不提供官方教材讲义，本指南旨在充当课程的结构化深度教科书与论文精读手册。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">教学团队与日程</div>
    主讲教师：**Christos Kozyrakis**（Mon 4:30–5:30 PM, Gates 444）；助教：**Zhiqiang Xie**（Wed 3:00–4:00 PM, Gates 418）与 **Swapnil Gandhi**（Fri 2:00–3:00 PM, Gates 418）。授课时间为每周一/三 1:30–2:50 PM（教室 160-124）。
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">研讨课评分结构</div>
    总评构成：**MiniEngine 工程作业 50%**、**领读一讲论文 25%**、**课堂参与与讨论 25%**。每讲指派 2 名学生主讲并主持论文讨论、2 名学生负责课堂记录；所有学生须在课前于 Gradescope 提交必读论文摘要。
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">工业界前沿接轨</div>
    覆盖 2017–2026 年跨代际代表作（最晚至 2026 年 3 月 Blackwell 架构的 FlashAttention-4），并在第 8 讲引入工业界特邀讲座（**Ying Sheng**, founder of RadixArk，主讲 SGLang 生产架构）。
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">递增式引擎构建</div>
    MiniEngine 以 **scheduler** 为核心优化靶点，围绕 `Qwen/Qwen3-4B-Instruct-2507` 跨越 4 个里程碑持续叠加特性——**所有后续里程碑必须与前置功能保持全量兼容**，工程复杂度逐级攀升。
  </div>
</div>

### CS349D-MiniEngine 工程基座与评测闭环

课程配套项目 `CS349D-miniengine` 受到 `mini-sglang` 启发，提供 OpenAI 兼容的流式 HTTP 接口（FastAPI + SSE）与纯 PyTorch 实现的 Qwen3 模型（含 GQA、RoPE 与 SwiGLU，直接加载 HuggingFace Safetensors 权重）。其基础请求执行链路为：

```text
Client (curl / bench_serving.py) ──▶ FastAPI Server (server.py)
                                           │
                                           ▼
                                  Scheduler Thread (scheduler.py)  ◀── 核心优化目标
                                           │
                                           ▼
                       Engine (engine.py) ──▶ Qwen3 Model (model.py) + Sampler (sampler.py)
```

- **核心模块分工**：`core.py` 定义 `Request`、`SamplingParams` 与 `TokenOutput`；`model.py` 实现无封装依赖的 Qwen3 前向计算；`engine.py` 封装分词、Prefill 与逐请求/批处理 Decode；`sampler.py` 实现 Top-k、Top-p、Temperature 与重复惩罚采样；`scheduler.py` 承载主调度循环；完整扩展形态进一步纳入 `kv_memory_pool.py` 与 `radix_cache.py` 支撑分页显存与前缀树缓存。
- **双轨验证基准**：
  - **性能压测（`benchmark/bench_serving.py`）**：从 `WildChat` 采样真实提示词并截断/填充至目标长度（默认 `--input-len 1024 --output-len 512 --randomness 0.5`，扫描并发度 `1,2,4,8,16,32`），按并发度输出 **TTFT p50/p99**、**Completion Latency p50/p99**、**TPOT p50/p99** 与 **Generation Throughput (tok/s)**。
  - **精度回归（`benchmark/bench_accuracy.py`）**：在 **MMLU**（200 题短输出）与 **GSM8K**（100 题数学推理）上校验所有系统优化（并行切分、分页 KV、分块预填充、前缀缓存、投机解码等）是否严格保真，防止“提速降质”。
- **四大官方里程碑（Milestones）**：
  1. **Milestone 1（L7 截止，Apr 20）**：数据并行（DP）与张量并行（TP）——提升集群吞吐并支持更大参数量模型。
  2. **Milestone 2（L11 截止，May 4）**：连续批处理（Continuous Batching）与 PagedAttention——消除显存碎片与批处理气泡，提高 GPU 利用率。
  3. **Milestone 3（L15 截止，May 18）**：上下文缓存（Context Caching）与分块预填充（Chunked Prefill）——降低长前缀 TTFT 并消除 Prefill 导致的解码停顿。
  4. **Milestone 4（L18 截止，Jun 1）**：前沿高级特性——投机解码（Speculative Decoding）、分层上下文缓存（Hierarchical Context Caching）、Prefill-Decode 分离（PD Disaggregation）或自选研究方向。完整源码精读与实现设计见 [Part 10：MiniEngine 实战全解](miniengine-labs/)。

```bash
# 1. 安装并启动基于 Qwen3-4B 的本地 OpenAI 兼容推理服务
pip install -e .
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# 2. 性能基准测试（默认 1024 in / 512 out, randomness 0.5, 并发度 1→32）
python -m benchmark.bench_serving --input-len 1024 --output-len 512 --randomness 0.5

# 3. 精度回归校验（验证系统优化不损害模型生成质量）
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100
```

---

## <span class="step-badge">Step 2</span> Lecture 1 必读精讲：S. Keshav《How to Read a Paper》与 AI 系统论文审视法

第 1 讲（Introduction）的唯一必读论文是 **S. Keshav, *How to Read a Paper*（ACM SIGCOMM Computer Communication Review, 2007）**。在 10 周 48 篇系统论文的高密度研讨节奏下，论文阅读本身就是一项需要算法化管理的系统工程。

### (a) 核心问题：线性通读的认知吞吐瓶颈

研究者阅读系统论文的常见失效模式是从 Abstract 到 Conclusion 逐字线性通读（Linear Pass）：在尚未建立问题边界与核心假设之前，就被陷入局部实现细节或数学符号中，不仅单篇耗时失控，且难以区分论文的**本质架构创新**与**工程包装细节**。Keshav 指出，高效的论文阅读必须采用**分层渐进的多遍过滤机制（Iterative Multi-Pass Reading）**，在每一遍结束时主动决策是否深化投入。

### (b) 核心机制：三遍阅读法（Three-Pass Method）与 AI 推理系统版 Five Cs

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Pass 1 · 鸟瞰扫描（5–10 分钟）</h4>
    精读标题、摘要、引言、各节标题与结论，快速扫视参考文献列表以定位学术谱系。完成后必须能回答 **Five Cs**：
    1. **Category**：属于算子内核、单机引擎、分布式调度还是硬件协同设计？
    2. **Context**：建立在哪些前序系统之上（如 vLLM、Orca、FlashAttention）？
    3. **Correctness**：系统假设在目标硬件与负载下是否自洽？
    4. **Contributions**：核心机制创新（非调参增益）是什么？
    5. **Clarity**：架构与评测表述是否清晰可复现？
  </div>
  <div markdown="1" class="compare-card">
    <h4>Pass 2 · 脉络精读（约 1 小时）</h4>
    通读全文但**暂跳过复杂数学证明的逐行推导**，重点剖析系统架构图、关键伪代码与所有实验图表（审视坐标轴单位、误差棒、Baseline 选型与消融实验）。在页边标注关键未读引用，完成 Pass 2 后应能向同行准确复述论文核心思路与实验证据链——这正是 CS349D 课前提交 Gradescope 摘要与参与课堂讨论的最低门槛。
  </div>
  <div markdown="1" class="compare-card">
    <h4>Pass 3 · 虚拟重实现（4–5 小时）</h4>
    以论文作者的身份在脑中**从零重构该系统（Virtual Re-implementation）**：在相同硬件约束下，自己会如何设计内存布局、调度策略与通信原语？通过比对“你的设计”与“论文设计”，精准暴露隐含假设、未报告的开销与失效边界。这是 CS349D **领读一讲（25%）**与 **MiniEngine 里程碑实现（50%）**必需达到的深度。
  </div>
</div>

<div markdown="1" class="intuition-box">
  <div class="box-label">CS349D 专项适配 · 审视 AI 推理系统论文的 5 个硬核拷问</div>
  将 Keshav 的 *Correctness* 与 *Pass 3* 落实到本课程的 LLM Inference 论文时，每次精读必须额外核验以下 5 项系统真相：
  1. **硬件与互联假设**：加速比是在高带宽 NVLink（如 H100 SXM 900 GB/s）还是 PCIe/IB 网络下测得？跨卡通信开销是否随集群规模恶化？
  2. **Baseline 公平性**：对比基线（如 vLLM、TensorRT-LLM、SGLang）是否处于同一版本代际？是否同样开启了 Continuous Batching、CUDA Graph、FP8 量化与 Prefix Caching？
  3. **Workload Trace 代表性**：评测采用的是定长合成负载，还是真实生产分布（如 WildChat、ShareGPT、Azure LLM Trace、多轮 Agent 长前缀负载）？输入输出比（$L_{\text{in}} / L_{\text{out}}$）如何主导结论？
  4. **吞吐 vs Goodput**：声称的“$N\times$ 吞吐提升”是否以牺牲尾延迟（p99 TTFT / p99 TPOT）为代价？在严格 SLO 约束下的有效吞吐（Goodput）增益是多少？
  5. **数值与质量保真度**：涉及 KV 压缩、稀疏注意力、量化或近似缓存时，是否在长上下文检索（Needle-in-a-Haystack）与复杂推理（GSM8K/MMLU/LiveCodeBench）上无明显掉点？
</div>

### (c) 数学与时间代价模型：为何 48 篇论文必须分级调度

设一学期共需处理 $N_{\text{req}} = 29$ 篇必读论文与 $N_{\text{opt}} = 19$ 篇选读论文，其中作为领读者与 MiniEngine 深度参考需做 Pass 3 虚拟重实现的论文为 $N_{\text{deep}} = 6$ 篇。设三遍阅读的单位耗时分别为 $t_1 \approx 0.15\text{ h}$（9 分钟）、$t_2 \approx 1.0\text{ h}$、$t_3 \approx 4.5\text{ h}$。

<div markdown="1" class="formula-card">
  <div class="box-label">阅读时间复杂度与分级收益模型</div>

$$T_{\text{uniform}} = (N_{\text{req}} + N_{\text{opt}}) \cdot (t_1 + t_2 + t_3) = 48 \times 5.65\text{ h} \approx 271.2\text{ h}$$

$$T_{\text{tiered}} = N_{\text{opt}} \cdot t_1 + (N_{\text{req}} - N_{\text{deep}}) \cdot (t_1 + t_2) + N_{\text{deep}} \cdot (t_1 + t_2 + t_3)$$

代入 CS349D Spring 2026 课程规模：

$$T_{\text{tiered}} = 19 \times 0.15 + 23 \times 1.15 + 6 \times 5.65 = 2.85 + 26.45 + 33.90 = 63.2\text{ h}$$

</div>

在 10 周学期内，分级三遍法将总阅读时间从不可行的 **27.1 小时/周** 压缩至可持续的 **6.3 小时/周**（节省 **76.7%** 时间），同时保证了全部 48 篇论文的谱系覆盖（Pass 1）、全部 29 篇必读论文的机制与实验把控（Pass 2），以及核心领读与工程论文的深度重实现（Pass 3）。

### (d) 实证收益与权衡边界

- **收益**：在文献调研（Literature Survey）阶段，配合 Keshav 的引用图扩张法（先选 3–5 篇领域枢纽论文做 Pass 1，再追踪高频共引论文与顶会 OSDI/SOSP/NSDI/ASPLOS/MLSys/ICML 最新录用），可在数小时内定位整个子领域的演进主线。
- **权衡与陷阱**：若过度依赖 Pass 1，极易落入系统论文的“摘要幻觉”——许多论文的瓶颈假设仅在特定老旧 GPU 或小批大小下成立（例如在 H100 上 Compute-Bound 的算子在 B200 上可能因非对称缩放重新变为 SFU/SMEM 瓶颈，参见 L10 FlashAttention-4）。因此，**凡是决定引入生产引擎或作为基准对比的论文，必须进入 Pass 2/Pass 3 核验实验设定与硬件代际**。

### (e) 研讨课批判性讨论题

1. 在 AI 基础设施领域，论文实验高度依赖闭源集群、专有 CUDA 内核与迅速过时的硬件型号，Keshav 提出的“Pass 3 虚拟重实现”应如何结合开源代码仓（如 vLLM、SGLang、MiniEngine）与微基准测试（Microbenchmarks）落地？
2. 当一篇系统论文同时提出多个耦合组件（例如调度器 + 自定义通信库 + 压缩编码器）但缺乏严格消融实验时，如何在 Pass 2 中辨别究竟是哪一层贡献了主要加速比？

---

## <span class="step-badge">Step 3</span> Lecture 1 选读合成：LLM 推理优化分类学与 Clockwork 确定性基线

Lecture 1 的两篇选读论文分别从**横向全景分类（Taxonomy）**与**纵向历史演进（Pre-LLM vs LLM Serving）**为全课程建立坐标系。

### 选读 1：*Efficient LLM Serving Survey*（ACM Computing Surveys, 2025）

该综述（DOI `10.1145/3754448`）将现代 LLM 推理系统的优化空间划分为四个正交且相互制约的系统层级，恰好对应 CS349D Spring 2026 的课程骨架：

| 优化层级 | 核心瓶颈靶点 | 代表技术原语 | CS349D 对应讲次与章节 |
| :--- | :--- | :--- | :--- |
| **Model-Level（模型与算法层）** | 参数量 $P$、KV 维度 $C_{\text{KV}}$、注意力 $O(L^2)$ | 量化、剪枝、GQA/MLA、稀疏注意力（DSA）、混合 SSM/Mamba、MoE、离线 KV 蒸馏（Cartridges） | L11–L12, L16 → [Part 5](efficient-attention-hybrid/)、[Part 6](moe-serving/)、[Part 8](agent-memory-rl-serving/) |
| **Kernel-Level（算子与硬件层）** | HBM 访存带宽、SRAM/TMEM 利用率、通信-计算重叠 | IO-Aware Tiling（FlashAttention 1–4）、Paged/Ragged 统一内核（FlashInfer）、单核融合 MoE（FlashMoE） | L10, L12 → [Part 5](efficient-attention-hybrid/)、[Part 6](moe-serving/) |
| **Engine-Level（单机/单实例引擎层）** | 显存碎片、队列头阻塞、解码低算术强度 | Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）、Chunked Prefill（Sarathi）、Speculative Decoding、分层 KV 缓存（Strata/CacheGen） | L3, L5, L7, L9 → [Part 1](parallelism-engines/)、[Part 2](batching-disaggregation/)、[Part 3](speculative-decoding/)、[Part 4](context-kv-caching/) |
| **Cluster-Level（集群与多租户层）** | Prefill-Decode 干扰、跨节点 KV 亲和、多模型显存孤岛、Agent 工作流延迟 | 多维并行（FlexFlow/Alpa/Arctic/Helix）、PD 分离（DistServe/Splitwise/Dynamo/Mooncake）、前缀感知路由（Preble）、程序级调度（Autellix/Parrot）、RL 混合引擎（HybridFlow）、GPU OS 与显存气球（LithOS/Prism） | L2, L6, L9, L12, L14–L18 → [Part 1](parallelism-engines/)、[Part 2](batching-disaggregation/)、[Part 7](routing-agentic-workflows/)、[Part 8](agent-memory-rl-serving/)、[Part 9](gpu-multitenancy/) |

### 选读 2：*Clockwork*（Gujarati et al., OSDI 2020）

**Clockwork** 是前 LLM 时代 DNN 推理服务系统的里程碑作品，旨在解决多模型共享 GPU 集群时的**可预测毫秒级尾延迟（Predictable Tail Latency）**难题。

- **核心洞察（Bottom-Up Determinism）**：传统推理系统的尾延迟爆炸并非源于模型计算本身，而是由软件栈各层叠加的**非确定性（Non-determinism）**引起——包括操作系统线程抢占、GPU 驱动上下文切换、动态显存分配器抖动、非确定性并发 Kernel 执行以及不可控的动态批处理。Clockwork 选择**自底向上消除所有不确定性**：
  1. **确定性 Worker 层**：关闭并发 Kernel 竞争、采用静态预分配显存与固定执行图，对每个 `(Model, BatchSize)` 组合离线标定极窄的确定性执行时间边界 $T_{\text{exec}}(m, b)$（微秒级方差）。
  2. **集中式 SLO 准入控制器（Centralized Controller）**：基于底层确定性画像，控制器精确维护每张 GPU 的待执行时间队列；仅当新请求预计完成时间满足 $t_{\text{now}} + T_{\text{wait}} + T_{\text{exec}}(m, b) \le \text{Deadline}$ 时才予放行，否则提前拒绝以保护已承诺请求的尾延迟。
  3. **跨层设计启示**：Clockwork 证明了“**底层执行方差收敛是上层 SLO 调度可解的前提**”。尽管自回归 LLM 打破了其静态单次前向假设，但这一系统哲学直接延续到 **Mooncake 的预测式早期拒绝（L9）**、**DistServe 的两阶段物理隔离（L6）** 与 **LithOS 的微秒级内核原子化调度（L18）**。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Clockwork 范式（静态 DNN 推理，2020）</h4>
    - **执行模型**：单次前向传播（如 ResNet、BERT），计算量与显存占用由 `(Model, BatchSize)` 完全静态决定。
    - **状态管理**：无跨步持久激活状态，请求间完全无状态隔离。
    - **延迟指标**：单一端到端延迟（E2E Latency）。
    - **调度可行性**：静态精确时长预测 $\Rightarrow$ 集中式确定性调度即可严格锁死 p99 SLO。
  </div>
  <div markdown="1" class="compare-card">
    <h4>现代 LLM 推理范式（自回归生成，2022–2026）</h4>
    - **执行模型**：多步自回归循环，输出长度 $L_{\text{out}}$ 直到采样出 `EOS` 前完全未知。
    - **状态管理**：每个请求携带随长度线性增长的巨量动态 KV Cache，成为显存容量与带宽主瓶颈。
    - **延迟指标**：分裂为首字延迟（TTFT）与字间延迟（TPOT），且 Prefill 与 Decode 相互干扰。
    - **演进启示**：Clockwork “消除底层干扰以换取上层 SLO 可预测性”的思想直接演化为 **PD 分离（L6）**、**缓存感知调度（L9）** 与 **GPU 核原子化隔离（L18 LithOS）**。
  </div>
</div>

---

## <span class="step-badge">Step 4</span> 第一性原理参考卡：核心指标与 Prefill/Decode Roofline 模型

贯穿 CS349D 全部 19 讲论文的核心物理规律，均可归约到**延迟/有效吞吐指标体系**与**硬件 Roofline 算术强度模型**这两组基本方程。

### 1. LLM 推理服务核心指标（Service-Level Metrics）

<div markdown="1" class="formula-card">
  <div class="box-label">延迟分解、有效吞吐（Goodput）与 SLA 达成率</div>

对于单个包含 $L_{\text{in}}$ 个输入 token、生成 $L_{\text{out}}$ 个输出 token 的请求 $r$：

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r)$$

$$T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}, \qquad T_{\text{E2E}}(r) = T_{\text{TTFT}}(r) + (L_{\text{out}} - 1)\cdot T_{\text{TPOT}}(r)$$

设在观测窗口 $\Delta t$ 内到达的请求集合为 $\mathcal{R}_{\Delta t}$，给定严格的 TTFT 与 TPOT 服务等级目标 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$，**有效吞吐（Goodput）**与 **SLA 达成率（SLA Attainment）**定义为：

$$\text{Goodput} = \frac{1}{\Delta t}\sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]$$

$$\text{SLA Attainment} = \frac{\sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]}{|\mathcal{R}_{\Delta t}|}$$

</div>

- **TTFT（Time to First Token）**决定用户感知的初始响应速度，主导因素是**队列等待**与 **Prefill 计算量**（含长上下文 KV 加载 I/O）。
- **TPOT / ITL（Time Per Output Token / Inter-Token Latency）**决定流式输出的平滑度（通常要求 $\le 30\text{–}100\text{ ms/token}$ 以匹配人类阅读速率或 Agent 工具调用节奏），主导因素是 **Decode 阶段的 HBM 带宽读取**与**跨卡通信延迟**。
- **Throughput vs Goodput**：单纯调大 Batch Size 总能推高原始吞吐（tokens/s），但会拉长 TTFT 和 TPOT；现代系统论文（如 DistServe、Mooncake、Preble）的核心优化目标均是在给定 SLA 达成率（如 $\ge 90\%$ 或 $99\%$）下最大化 **Goodput per GPU**。这与 `bench_serving.py` 同时汇报 `TTFT p50/p99`、`TPOT p50/p99` 与 `generation throughput` 完全一致。

### 2. 第一性原理 Roofline 模型：为什么 Prefill 与 Decode 存在本质硬件割裂？

任一算子在 GPU 上的执行性能受限于计算峰值 $\Pi_{\text{peak}}$（FLOP/s）与显存带宽 $\beta_{\text{HBM}}$（Byte/s），其转折点称为硬件**屋脊点（Ridge Point / Operational Intensity Threshold）**：

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}}$$

以 **NVIDIA H100 SXM5** 为基准参照（BF16 Tensor Core 稠密算力 $\Pi_{\text{peak}} \approx 989\text{ TFLOPS}$，HBM3 带宽 $\beta_{\text{HBM}} \approx 3.35\text{ TB/s}$），硬件屋脊点为：

$$I^*_{\text{H100, BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/Byte}$$

当算子的**算术强度（Arithmetic Intensity）** $I = \frac{\text{FLOPs}}{\text{Bytes}}$ 满足 $I > I^*$ 时，处于**计算受限区（Compute-Bound）**；当 $I < I^*$ 时，处于**访存带宽受限区（Memory-Bandwidth-Bound）**。

<div markdown="1" class="formula-card">
  <div class="box-label">稠密 Transformer（参数量 $P$，精度 $b_{\text{dtype}}=2\text{ B}$）的 KV 体积与两阶段算术强度推导</div>

**（1）单 Token KV Cache 显存占用（GQA 架构）：**

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

例如 Llama-3 70B（$n_{\text{layers}}=80$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，BF16 $b_{\text{dtype}}=2\text{ B}$）：

$$C_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KB/token}$$

**（2）Prefill 阶段（单请求并行处理 $L_{\text{in}}$ 个输入 token）：**

每层线性投影（QKV/O/FFN）需约 $2 P L_{\text{in}}$ 次浮点运算（若计入注意力得分矩阵，另加 $4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}^2$ 次运算），而模型权重只需从 HBM 读取一次（$2P$ 字节），因此线性层算术强度为：

$$I_{\text{prefill}} \approx \frac{2 P L_{\text{in}}}{2 P + \text{Activations}} \approx L_{\text{in}}$$

当 $L_{\text{in}} \ge 512 > I^* \approx 295$ 时，Prefill 即使在 $B=1$ 时也稳居 **Compute-Bound**，Tensor Core 利用率（MFU）可轻松逼近 60%–76%。

**（3）Decode 阶段（批大小 $B$，平均上下文长度 $S$，每步生成 $B$ 个 token）：**

每步线性层总计算量约 $2 P B$ FLOPs（外加注意力 $4 n_{\text{layers}} d_{\text{model}} B S$ FLOPs），但每步都必须重新从 HBM 完整读取一遍模型权重（$2P$ 字节）以及全部 $B$ 个请求的历史 KV Cache（$B \cdot S \cdot C_{\text{KV}}$ 字节）。忽略相对微小的注意力 FLOPs 占比，全局算术强度为：

$$I_{\text{decode}}(B, S) \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

</div>

从 $I_{\text{decode}}(B, S)$ 的闭式解可以直接推导出 LLM 推理基础设施的**两大物理天花板**：

1. **小批权重带宽墙（$B \cdot S \cdot C_{\text{KV}} \ll 2P$）**：此时 $I_{\text{decode}} \approx B \ll I^*$。在 $B=1$ 时，算术强度仅约 $1\text{ FLOP/Byte}$，GPU 的 Tensor Core 利用率不足 **0.34%**，绝大部分时间都在空等 HBM 搬运权重。单步最低延迟被硬锁在 $T_{\text{step}}^{\min} = \frac{2P}{\beta_{\text{HBM}}}$。
2. **长上下文 KV 带宽与容量墙（$B \cdot S \cdot C_{\text{KV}} \gtrsim 2P$）**：增大批大小 $B$ 虽能分摊权重读取，却会线性放大 KV Cache 读取量 $B \cdot S \cdot C_{\text{KV}}$，使 $I_{\text{decode}}$ 趋近于渐近上限 $\frac{2P}{S \cdot C_{\text{KV}}}$；同时 HBM 总容量约束 $2P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$ 会提前锁死最大批大小 $B_{\max}$。

<div markdown="1" class="intuition-box">
  <div class="box-label">用 Roofline 方程统一俯瞰 CS349D 全课程 19 讲</div>
  本课程的几乎每一项里程碑技术，都在精准改写上述 Roofline 方程中的某一项：
  - **压缩权重读取 $2P$**：张量并行 TP（聚合多卡 $\beta_{\text{HBM}}$，L2）、MoE 稀疏激活（仅读取激活专家权重，L12）、权重整型量化（FP8/INT4）。
  - **突破有效批大小 $B$**：Continuous Batching（L5）、PagedAttention（消除碎片以扩大 $B_{\max}$，L3）、Speculative Decoding（单请求并行验证 $\gamma$ 个草稿 token，等效将 $B$ 乘以 $\gamma$，L7）。
  - **削减 KV 体积 $S \cdot C_{\text{KV}}$ 与重复预填充**：GQA/MLA 与稀疏注意力 DSA（L11）、RadixAttention/Strata/Mooncake/CacheGen 分层缓存与压缩（L3, L9）、Marconi 混合模型缓存（L11）、Cartridges 离线 KV 蒸馏（L16）。
  - **消除两阶段硬件冲突**：Chunked Prefill（将 Decode 搭便车混入 Prefill 块，L6）与 Prefill-Decode Disaggregation（物理隔离计算密集池与带宽密集池，L6）。
  - **贴近硬件屋脊极限**：FlashAttention 1–4 与 FlashInfer 消除中间 $O(L^2)$ HBM 读写（L10），Helix 与 FlashMoE 消除集群通信暴露（L12），LithOS 与 Prism 压榨多租户碎片算力与空闲显存（L18）。
</div>

---

## <span class="step-badge">Step 5</span> Spring 2026 完整 19 讲 & 48 篇论文总览表

下表完整映射 Stanford CS349D Spring 2026 官方日程（`schedule.js`）中的**全部 19 讲（含特邀讲座与作业讨论课）、29 篇必读论文、19 篇选读论文、4 大 MiniEngine 里程碑截止节点**及本精学版的直达章节链接：

| 讲次 & 日期 | 课程主题 | 必读论文（Required, 29 篇） | 选读论文（Optional, 19 篇） | 里程碑 & 精学章节 |
| :--- | :--- | :--- | :--- | :--- |
| **L1** · Mar 30 | Introduction | How to Read a Paper | Efficient LLM Serving Survey, Clockwork | 本章（Part 0） |
| **L2** · Apr 1 | Parallelism | FlexFlow, Efficiently Scaling Transformer Inference | LoongServe, Alpa, Arctic | [Part 1：并行与引擎](parallelism-engines/) |
| **L3** · Apr 6 | Serving Engines | PagedAttention, SGLang | — | [Part 1：并行与引擎](parallelism-engines/) |
| **L4** · Apr 8 | Programming Assignment Meeting 1 | — | — | [Part 10：MiniEngine 实战](miniengine-labs/) |
| **L5** · Apr 13 | Batching | Orca, Clipper | — | [Part 2：批处理与 PD 分离](batching-disaggregation/) |
| **L6** · Apr 15 | Disaggregation | DistServe, Dynamo | SplitWise, SarathiServe | [Part 2：批处理与 PD 分离](batching-disaggregation/) |
| **L7** · Apr 20 | Speculative Decoding | Speculative Decoding, SpecInfer | — | **Milestone 1 Due** · [Part 3：投机解码](speculative-decoding/) |
| **L8** · Apr 22 | *Guest Lecture*: SGLang（Ying Sheng, RadixArk） | — | — | [Part 1：并行与引擎](parallelism-engines/) |
| **L9** · Apr 27 | Context Management | MoonCake, CacheGen | Strata | [Part 4：分层上下文缓存](context-kv-caching/) |
| **L10** · Apr 29 | Efficient Attention | FlashAttention, FlashInfer | FA3, FA4 | [Part 5：注意力与混合模型](efficient-attention-hybrid/) |
| **L11** · May 4 | Hybrid LLMs | Marconi, DeepSeek-V3.2 | Mamba | **Milestone 2 Due** · [Part 5：注意力与混合模型](efficient-attention-hybrid/) |
| **L12** · May 6 | Mixture of Experts | MegaScale-Infer, Helix Parallelism | Original MoE paper, FlashMoE | [Part 6：大规模 MoE 推理](moe-serving/) |
| **L13** · May 11 | Programming Assignment Meeting 2 | — | — | [Part 10：MiniEngine 实战](miniengine-labs/) |
| **L14** · May 13 | Load Balancing & Routing | Preble, LLMSELECTOR | — | [Part 7：路由与 Agent 调度](routing-agentic-workflows/) |
| **L15** · May 18 | Agentic Workflows | Autellix, Parrot | MetaGPT, DSPy | **Milestone 3 Due** · [Part 7：路由与 Agent 调度](routing-agentic-workflows/) |
| **L16** · May 20 | Memory | Cartridges, mem0 | MemGPT, Agentic Context Engineering | [Part 8：记忆与 RL 推理](agent-memory-rl-serving/) |
| *— · May 25* | *Memorial Day — No Class* | — | — | 放假无课 |
| **L17** · May 27 | Reinforcement Learning | HybridFlow, RLHFuse | DeepSeek R1 Technical Report | [Part 8：记忆与 RL 推理](agent-memory-rl-serving/) |
| **L18** · Jun 1 | Multi-tenancy | LithOS, Prism | Fork in the Road | **Milestone 4 Due** · [Part 9：GPU OS 与多租户](gpu-multitenancy/) |
| **L19** · Jun 3 | Project Presentations | — | — | [Part 10：MiniEngine 实战](miniengine-labs/) |

---

## <span class="step-badge">Step 6</span> 导学思考与定量练习（Orientation Exercises）

{% details 思考题 1：长上下文场景下，增大 Batch Size 能否让 Llama-3 70B 的 Decode 阶段进入 Compute-Bound？ %}

**问题设定**：考虑在 **4 张 NVIDIA H100 SXM5（80 GB HBM3/卡）** 上以张量并行 $\text{TP}=4$ 部署 BF16 精度的 Llama-3 70B（参数量 $P = 70 \times 10^9$，总权重 $2P = 140\text{ GB}$，每卡权重 $35\text{ GB}$；单 token KV Cache 体积 $C_{\text{KV}} = 320\text{ KB/token}$）。假设每卡预留 $10\text{ GB}$ 用于激活、CUDA Graph 与框架开销，因此 4 卡可用于存储 KV Cache 的总显存预算为 $M_{\text{KV}} = 4 \times (80 - 35 - 10) = 140\text{ GB}$。已知 H100 BF16 屋脊点 $I^* \approx 295\text{ FLOPs/Byte}$。

1. 分别计算平均上下文长度 $S = 1\text{K}$ 与 $S = 32\text{K}$ 时的**显存容量最大批大小** $B_{\max}$。
2. 将 $B_{\max}$ 代入解码算术强度公式 $I_{\text{decode}}(B, S) = \frac{2PB}{2P + B \cdot S \cdot C_{\text{KV}}}$，判断两种场景是否能达到 $I^* \approx 295$。
3. 结合结果说明为何长上下文 Decode 必须引入 MLA/DSA（L11）、KV 压缩（L9/L16）或 Helix 并行（L12）。

**解析与推导**：

1. **最大批大小 $B_{\max}$**：
   - 当 $S = 1\text{K} = 1{,}024\text{ tokens}$ 时，单请求 KV 体积为 $1{,}024 \times 320\text{ KB} = 320\text{ MB} \approx 0.3125\text{ GB}$。
     $$B_{\max}(1\text{K}) = \left\lfloor \frac{140\text{ GB}}{0.3125\text{ GB}} \right\rfloor = 448$$
   - 当 $S = 32\text{K} = 32{,}768\text{ tokens}$ 时，单请求 KV 体积为 $32 \times 0.3125\text{ GB} = 10\text{ GB}$。
     $$B_{\max}(32\text{K}) = \left\lfloor \frac{140\text{ GB}}{10\text{ GB}} \right\rfloor = 14$$

2. **对应最大算术强度 $I_{\text{decode}}(B_{\max}, S)$**：
   注意在 $B = B_{\max}$ 时，KV Cache 恰好占满 $140\text{ GB}$，与模型权重体积 $2P = 140\text{ GB}$ 相等，因此分母 $2P + B_{\max} S C_{\text{KV}} = 280\text{ GB} = 2 \cdot (2P)$，故有简洁关系 $I_{\text{decode}}(B_{\max}, S) \approx \frac{B_{\max}}{2}$：
   - 当 $S = 1\text{K}$，$B_{\max} = 448$ 时：
     $$I_{\text{decode}}(448, 1\text{K}) \approx \frac{140 \times 448}{140 + 140} = 224\text{ FLOPs/Byte} < 295$$
     已接近屋脊点，继续采用 FP8 权重/KV 量化或更大集群即可触及计算受限区。
   - 当 $S = 32\text{K}$，$B_{\max} = 14$ 时：
     $$I_{\text{decode}}(14, 32\text{K}) \approx \frac{140 \times 14}{140 + 140} = 7\text{ FLOPs/Byte} \ll 295$$
     即便不考虑显存容量限制，令 $B \to \infty$ 得到的渐近算术强度天花板也仅为：
     $$\lim_{B \to \infty} I_{\text{decode}}(B, 32\text{K}) = \frac{2P}{S \cdot C_{\text{KV}}} = \frac{140\text{ GB}}{10\text{ GB}} = 14\text{ FLOPs/Byte} \ll 295$$

3. **系统启示**：在长上下文解码中，KV Cache 读取量成为不可绕过的物理瓶颈，单纯增大 Batch 永远无法跨越屋脊点（且 $B_{\max}$ 被显存容量硬锁在 14）。因此必须双管齐下：一方面通过 **MLA / 稀疏注意力 DSA / CacheGen / Cartridges** 压缩有效 $S \cdot C_{\text{KV}}$，另一方面通过 **Helix Parallelism** 在注意力阶段跨卡切分 KV 带宽，突破单池显存与带宽双重枷锁。

{% enddetails %}

{% details 思考题 2：从 Clockwork 确定性原则与 Keshav Five Cs 视角，剖析 MiniEngine 评测负载（`--randomness 0.5`）对尾延迟的破坏机制 %}

**问题设定**：在 `CS349D-miniengine` 的默认基准命令 `python -m benchmark.bench_serving --input-len 1024 --output-len 512 --randomness 0.5` 中，每个请求的输入长度在 $[512, 1024]$ 内均匀采样，输出长度在 $[256, 512]$ 内均匀采样。

1. 若基线调度器采用类似传统静态批处理（Request-Level Batching，整批等待最长请求生成完 `EOS` 后才释放并接纳新批次），说明为何 `--randomness 0.5` 比 `--randomness 1.0` 会产生显著更高的 **p99 TTFT** 与 **GPU 算力浪费**，以及为何 Clockwork 的静态确定性调度器在此负载下会直接失效。
2. 若某篇 LLM Serving 论文声称在 `--randomness 1.0`（全定长输入输出）上实现 $3\times$ 吞吐加速，用 Keshav 的 *Correctness* 原则指出至少两项最关键的评测盲区。

**解析与推导**：

1. **变长负载下的尾延迟与空转机制**：
   - 在 Request-Level 静态批处理中，设批大小为 $B$，批内各请求输出长度 $L_i \sim \text{Uniform}[256, 512]$，则整批的完成步数由顺序统计量最大值 $L_{\max} = \max_{1 \le i \le B} L_i$ 决定。其期望为 $\mathbb{E}[L_{\max}] = 256 + 256 \cdot \frac{B}{B+1}$。当 $B=16$ 时，$\mathbb{E}[L_{\max}] \approx 497$ 步，而平均有效生成长度仅 $\mathbb{E}[L_i] = 384$ 步——这意味着短请求早早输出 `EOS` 后仍占据批槽位与 KV 显存，造成约 **22.7%** 的无用解码计算与显存滞留（气泡），且队列中等待进入下一批的新请求被迫经历长达近 500 步解码周期的头阻塞（Head-of-Line Blocking），导致 **p99 TTFT 飙升**。
   - **Clockwork 失效原因**：Clockwork 依赖“执行前即精确已知单请求固定耗时”来实现集中式准入与无抢占调度；但在 LLM 中，单请求最终输出步数 $L_i$ 是运行期依语义概率采样的随机变量，调度器无法在请求到达时预知其总执行时间与峰值 KV 占用，从而倒逼系统演化出 **Orca 迭代级连续批处理（L5）** 与 **PagedAttention 动态按需分页（L3）**。
2. **基于 Keshav *Correctness* 的评测审视盲区**：
   - **掩盖批内碎片与调度器开销**：全定长（`--randomness 1.0`）使所有请求同步结束，人为消除了静态批处理的气泡与 PagedAttention/Continuous Batching 的真实优势，也无法暴露显存碎片与抢占（Preemption/Recomputation）抖动。
   - **隐藏 Prefill-Decode 抢占干扰与前缀局部性**：定长且无公共前缀的合成测试无法反映真实 WildChat/Agent 负载中的长短输入混跑（长 Prefill 阻塞短请求 Decode 导致 p99 TPOT 尖峰）以及跨请求共享前缀（RadixAttention/Strata 的真实命中率）。

{% enddetails %}

<div markdown="1" class="takeaway">
  <strong>本章核心带走（Key Takeaway）</strong>：AI 推理基础设施的一切复杂性，都源于自回归 LLM 打破了传统 DNN 服务（如 Clockwork）的“静态无状态确定性”假设——计算密集的 Prefill 与带宽/容量双受限的 Decode 共处同一套 GPU 硬件，且状态（KV Cache）随不可预知的生成长度动态膨胀。带着 Keshav 的三遍批判框架与 Roofline 第一性原理，我们将在下一章进入 [Part 1：推理并行策略与现代服务引擎架构（L2–L3 & L8）](parallelism-engines/)。
</div>
