**Stanford CS349D**（Spring 2026，[官方课程主页](https://web.stanford.edu/class/cs349d/)）聚焦大语言模型（LLM）与智能体人工智能（Agentic AI）大规模部署中的**推理基础设施与系统工程**（AI Inference Infrastructure）。本研究生研讨与实战课程围绕生产环境中高效、低成本服务大语言模型所需的核心算法、系统架构与工程决策展开，由 19 讲论文研讨与专题课（涵盖 29 篇必读论文与 19 篇选读论文）以及递增式推理引擎工程项目 [CS349D-miniengine](https://github.com/stanford-mast/CS349D-miniengine)（四大官方里程碑）构成。

> **双版本章节导航**：本页汇总课程教学安排、Spring 2026 完整日程与 48 篇论文索引、课程知识体系主线、MiniEngine 架构与里程碑规范，以及贯穿全课程的推理性能第一性原理参考公式。各讲论文精讲与里程碑实验源码解析均独立成章，支持**精译版**与**交互精学版**双轨阅读——例如从第 1 讲开始阅读：[Lecture 01：推理导论、系统综述与 Clockwork](lec01-introduction/)（[交互精学版](guide/lec01-introduction/)）。

---

## 课程基本情况、教学团队与考核机制

根据官方课程大纲，CS349D 以高密度一线论文研讨（Research Seminar）搭配端到端系统构建（Mini Serving Engine）推进，不设固定纸质教材，全部技术讨论锚定 OSDI、SOSP、NSDI、ASPLOS、MLSys、ICML、NeurIPS 等系统与机器学习顶会论文及工业界开源推理引擎实践。

### 教学团队与答疑安排

| 角色 | 姓名 | 个人主页 | 答疑时间（Office Hours）与地点 |
| :--- | :--- | :--- | :--- |
| **主讲教师**（Instructor） | **Christos Kozyrakis** | [web.stanford.edu/~kozyraki](https://web.stanford.edu/~kozyraki/) | 周一（Mon）4:30 PM – 5:30 PM · Gates Hall 444 |
| **助教**（Teaching Assistant） | **Zhiqiang Xie** | [zhiqiangxie.com](https://zhiqiangxie.com/) | 周三（Wed）3:00 PM – 4:00 PM · Gates 418 |
| **助教**（Teaching Assistant） | **Swapnil Gandhi** | [swapnilgandhi.com](https://swapnilgandhi.com/) | 周五（Fri）2:00 PM – 3:00 PM · Gates 418 |

### 授课时间与地点

- **授课时间**（Lectures）：每周一、周三（Mon/Wed）1:30 PM – 2:50 PM
- **授课教室**（Location）：Stanford [Building 160, Room 124 (160-124)](https://campus-map.stanford.edu/?srch=160-124#)
- **学期周期**（Term）：Stanford Spring 2026（2026 年 3 月 30 日 – 2026 年 6 月 3 日，共 10 周）

### 研讨课组织形式与评分构成

- **课前精读与摘要提交**：绝大多数讲次用于必读论文（Required Readings）的课堂深度研讨。学生须在每讲课前完成论文阅读，并在 Gradescope 提交一份简短的论文摘要（Paper Summary）。
- **轮值领读与笔记分工**：每讲指派 **2 名学生**负责介绍论文并主持课堂讨论（introduce the papers and manage the discussion），另指派 **2 名学生**负责记录课堂技术笔记（keep notes）。
- **工业界特邀报告**（Guest Lectures）：部分讲次邀请一线工业界专家主讲（如第 8 讲邀请 RadixArk 创始人 Ying Sheng 分享 SGLang 架构演进）。
- **暂定评分构成**（Tentative Grading Breakdown）：
  - **工程作业**（Coursework / MiniEngine 里程碑）：50%
  - **领读一讲论文**（Leading a lecture）：25%
  - **课堂参与和讨论**（In-class participation）：25%

---

## Spring 2026 完整课程日程与 48 篇论文索引

下表严格对应官方 `schedule.js` 全部 20 条日程记录（第 1–19 讲及 5 月 25 日 Memorial Day 停课日），保留全部 **29 篇必读论文**（Required）与 **19 篇选读论文**（Optional）的英文原题与上游链接、四大里程碑截止日期，以及本站 20 个独立章节的直达入口。

| 讲次与日期 | 课程主题（Topic） | 必读论文（Required）与选读论文（Optional） | 截止日期（Deadlines） | 本站独立章节（精译版 / 精学版） |
| :--- | :--- | :--- | :--- | :--- |
| **L01** · Mon Mar 30 | **Introduction**（推理导论与论文阅读法） | **必读**：[How to Read a Paper](https://dl.acm.org/doi/10.1145/1273445.1273458)<br>**选读**：[Efficient LLM Serving Survey](https://dl.acm.org/doi/full/10.1145/3754448), [Clockwork](https://www.usenix.org/conference/osdi20/presentation/gujarati) | — | [L01 精译版](lec01-introduction/) · [L01 精学版](guide/lec01-introduction/) |
| **L02** · Wed Apr 1 | **Parallelism**（分布式推理并行） | **必读**：[FlexFlow](https://arxiv.org/abs/1807.05358), [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)<br>**选读**：[LoongServe](https://dl.acm.org/doi/10.1145/3694715.3695948), [Alpa](https://arxiv.org/pdf/2201.12023), [Arctic](https://arxiv.org/abs/2507.11830) | — | [L02 精译版](lec02-parallelism/) · [L02 精学版](guide/lec02-parallelism/) |
| **L03** · Mon Apr 6 | **Serving Engines**（现代推理服务引擎） | **必读**：[PagedAttention](https://arxiv.org/abs/2309.06180), [SGLang](https://arxiv.org/abs/2312.07104) | — | [L03 精译版](lec03-serving-engines/) · [L03 精学版](guide/lec03-serving-engines/) |
| **L04** · Wed Apr 8 | **Programming Assignment Meeting 1**（工程作业辅导课 1） | — | — | [M1 精译版](milestone1-batching/) · [M1 精学版](guide/milestone1-batching/) |
| **L05** · Mon Apr 13 | **Batching**（批处理与迭代级调度） | **必读**：[Orca](https://www.usenix.org/conference/osdi22/presentation/yu), [Clipper](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw) | — | [L05 精译版](lec05-batching/) · [L05 精学版](guide/lec05-batching/) |
| **L06** · Wed Apr 15 | **Disaggregation**（Prefill-Decode 分离与混批） | **必读**：[DistServe](https://arxiv.org/abs/2401.09670), [Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)<br>**选读**：[SplitWise](https://arxiv.org/abs/2311.18677), [SarathiServe](https://www.usenix.org/conference/osdi24/presentation/agrawal) | — | [L06 精译版](lec06-disaggregation/) · [L06 精学版](guide/lec06-disaggregation/) |
| **L07** · Mon Apr 20 | **Speculative Decoding**（投机解码） | **必读**：[Speculative Decoding](https://arxiv.org/abs/2211.17192), [SpecInfer](https://arxiv.org/abs/2305.09781) | **Milestone 1 due** | [L07 精译版](lec07-speculative-decoding/) · [L07 精学版](guide/lec07-speculative-decoding/)<br>[M1 源码与连续批处理](milestone1-batching/) |
| **L08** · Wed Apr 22 | **SGLang**（特邀报告：Ying Sheng, founder of RadixArk） | *工业界特邀讲座（Guest Lecture）* | — | [L08 精译版](lec08-sglang-guest/) · [L08 精学版](guide/lec08-sglang-guest/) |
| **L09** · Mon Apr 27 | **Context Management**（长上下文 KV 缓存管理） | **必读**：[MoonCake](https://arxiv.org/abs/2407.00079), [CacheGen](https://arxiv.org/abs/2310.07240)<br>**选读**：[Strata](https://arxiv.org/abs/2508.18572) | — | [L09 精译版](lec09-context-management/) · [L09 精学版](guide/lec09-context-management/) |
| **L10** · Wed Apr 29 | **Efficient Attention**（高效注意力内核） | **必读**：[FlashAttention](https://arxiv.org/abs/2205.14135), [FlashInfer](https://arxiv.org/abs/2501.01005)<br>**选读**：[FA3](https://arxiv.org/abs/2407.08608), [FA4](https://arxiv.org/abs/2603.05451) | — | [L10 精译版](lec10-efficient-attention/) · [L10 精学版](guide/lec10-efficient-attention/) |
| **L11** · Mon May 4 | **Hybrid LLMs**（混合架构与稀疏注意力） | **必读**：[Marconi](https://mlsys.org/virtual/2025/poster/3260), [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)<br>**选读**：[Mamba](https://arxiv.org/abs/2312.00752) | **Milestone 2 due** | [L11 精译版](lec11-hybrid-llms/) · [L11 精学版](guide/lec11-hybrid-llms/)<br>[M2 Paged KV 与 CUDA Graph](milestone2-paged-kv/) · [M2 精学版](guide/milestone2-paged-kv/) |
| **L12** · Wed May 6 | **Mixture of Experts**（大规模 MoE 推理） | **必读**：[MegaScale-Infer](https://arxiv.org/abs/2504.02263), [Helix Parallelism](https://arxiv.org/abs/2507.07120)<br>**选读**：[Original MoE paper](https://arxiv.org/abs/1701.06538), [FlashMoE](https://arxiv.org/abs/2506.04667) | — | [L12 精译版](lec12-moe-serving/) · [L12 精学版](guide/lec12-moe-serving/) |
| **L13** · Mon May 11 | **Programming Assignment Meeting 2**（工程作业辅导课 2） | — | — | [M3 精译版](milestone3-chunked-radix/) · [M3 精学版](guide/milestone3-chunked-radix/) |
| **L14** · Wed May 13 | **Load Balancing & Routing**（前缀感知路由与负载均衡） | **必读**：[Preble](https://arxiv.org/abs/2407.00023), [LLMSELECTOR](https://arxiv.org/abs/2502.14815) | — | [L14 精译版](lec14-routing-balancing/) · [L14 精学版](guide/lec14-routing-balancing/) |
| **L15** · Mon May 18 | **Agentic Workflows**（Agentic 工作流编排与调度） | **必读**：[Autellix](https://arxiv.org/abs/2502.13965), [Parrot](https://arxiv.org/abs/2405.19888)<br>**选读**：[MetaGPT](https://arxiv.org/abs/2308.00352), [DSPy](https://arxiv.org/abs/2310.03714) | **Milestone 3 due** | [L15 精译版](lec15-agentic-workflows/) · [L15 精学版](guide/lec15-agentic-workflows/)<br>[M3 Chunked & Radix](milestone3-chunked-radix/) · [M3 精学版](guide/milestone3-chunked-radix/) |
| **L16** · Wed May 20 | **Memory**（Agent 长期记忆与上下文压缩） | **必读**：[Cartridges](https://arxiv.org/abs/2506.06266), [mem0](https://arxiv.org/abs/2504.19413)<br>**选读**：[MemGPT](https://arxiv.org/abs/2310.08560), [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) | — | [L16 精译版](lec16-memory/) · [L16 精学版](guide/lec16-memory/) |
| — · Mon May 25 | *Memorial Day — No Class*（美国阵亡将士纪念日停课） | — | — | — |
| **L17** · Wed May 27 | **Reinforcement Learning**（大规模 RL 推理底座） | **必读**：[HybridFlow](https://arxiv.org/abs/2409.19256), [RLHFuse](https://arxiv.org/abs/2409.13221)<br>**选读**：[DeepSeek R1 Technical Report](https://arxiv.org/abs/2501.12948) | — | [L17 精译版](lec17-rl-serving/) · [L17 精学版](guide/lec17-rl-serving/) |
| **L18** · Mon Jun 1 | **Multi-tenancy**（GPU 多租户与资源隔离） | **必读**：[LithOS](https://arxiv.org/abs/2504.15465), [Prism](https://arxiv.org/abs/2505.04021)<br>**选读**：[Fork in the Road](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu) | **Milestone 4 due** | [L18 精译版](lec18-multitenancy/) · [L18 精学版](guide/lec18-multitenancy/)<br>[M4 高阶三选一](milestone4-advanced/) · [M4 精学版](guide/milestone4-advanced/) |
| **L19** · Wed Jun 3 | **Project Presentations**（期末项目展示与答辩） | *期末工程成果展示（Presentation）* | — | [M4 & L19 精译版](milestone4-advanced/) · [M4 & L19 精学版](guide/milestone4-advanced/) |

> **官方日程脚注**：*Readings may be updated closer to each class date.*（具体阅读书目可能在临近开课时微调；上表完整收录 Spring 2026 官方 `schedule.js` 发布的全部 19 讲 48 篇论文与 4 项里程碑节点。L04、L13 两次编程作业辅导课及 L19 期末展示已分别并入对应的 MiniEngine 里程碑章节展开。）

---

## 课程技术主线：从单卡算子到集群多租户

CS349D 的 19 讲并非松散的论文拼盘，而是沿着**瓶颈转移与系统层级上移**的严格因果脉络组织的三个递进模块：

### 模块 I：并行策略、推理引擎、批处理与 PD 分离（L01–L06）

解决经典单模型自回归推理中**计算与显存带宽失配**、**KV 碎片化**以及 **Prefill/Decode 相互干扰**的基础问题：

- **[L01 推理导论与系统基线](lec01-introduction/)**：建立系统论文三遍精读法（Keshav），以 *Efficient LLM Serving Survey* 梳理 LLM 推理系统分类学，并通过 *Clockwork* 确立以确定性执行和可预测尾延迟为核心的服务设计哲学。
- **[L02 分布式推理并行](lec02-parallelism/)**：从 *FlexFlow* 的 SOAP 搜索空间与 *Alpa* 的层间/层内两级自动并行出发，结合 *Efficiently Scaling Transformer Inference* 定量刻画延迟-吞吐帕累托前沿，再延伸至长上下文弹性序列并行 *LoongServe* 与面向生产负载的自适应并行 *Arctic*。
- **[L03 现代推理服务引擎](lec03-serving-engines/)**：对比两大现代引擎基石——vLLM（*PagedAttention*）借鉴操作系统虚拟内存消除 KV Cache 内外碎片，*SGLang* 通过 RadixAttention 与前端编程原语联合设计实现多轮/树状结构化生成的前缀自动复用。
- **[L05 批处理演进](lec05-batching/)**：从多框架预测服务 *Clipper* 的延迟约束自适应批处理，演进到 *Orca* 的迭代级调度（Iteration-Level Scheduling）与选择性批处理（Selective Batching），消除静态批处理的队头阻塞与空槽浪费。
- **[L06 Prefill-Decode 分离与混批](lec06-disaggregation/)**：剖析 Prefill 计算密集型与 Decode 访存密集型共置引发的 TTFT/TPOT 互相抢占，系统对照 *DistServe*、*SplitWise* 与 NVIDIA *Dynamo*（NIXL 跨节点 KV 传输）的分离式架构，以及 *SarathiServe* 基于 Chunked Prefill 的混批路线。

### 模块 II：解码加速、长上下文缓存、注意力内核与稀疏/混合架构（L07–L12）

在现代引擎成型后，进一步向**突破自回归串行墙**、**跨层级 KV 池化**、**硬件微架构内核优化**以及**非稠密模型服务化**纵深推进：

- **[L07 投机解码](lec07-speculative-decoding/)**：推导 *Speculative Decoding* 无损拒绝采样的数学等价性与加速条件，并解析 *SpecInfer* 如何以树状并行草稿验证（Tree-based Parallel Verification）进一步提升单次目标模型前向的期望接受长度。
- **[L08 特邀报告：SGLang 与 RadixArk](lec08-sglang-guest/)**：由 RadixArk 创始人 Ying Sheng 深度剖析 SGLang 工业级演进——零开销 CPU 调度器重叠、RadixCache 工程落地、Cache-Aware 路由与大规模推理栈演进。
- **[L09 长上下文 KV 缓存管理](lec09-context-management/)**：从单机 HBM 走向跨节点分级存储与网络流式传输——*MoonCake* 提出以 KVCache 为中心的分离式架构，*CacheGen* 通过流式张量压缩对抗网络带宽瓶颈，*Strata* 探索 GPU 辅助的分层 KV I/O 管线。
- **[L10 高效注意力内核](lec10-efficient-attention/)**：剖析 *FlashAttention* 的 IO 感知分块与 Online Softmax，追踪 Hopper 与 Blackwell 时代 *FA3* / *FA4* 对异步 WGMMA/TMA 与低精度流水线的硬件协同设计，以及 *FlashInfer* 面向异构 KV 布局与动态批处理的统一内核抽象。
- **[L11 混合架构与稀疏注意力](lec11-hybrid-llms/)**：研究状态空间模型（*Mamba*）与 Transformer 混合后的推理新瓶颈——*Marconi* 解决混合模型循环状态无法按任意前缀切片的缓存复用难题，*DeepSeek-V3.2* 展示面向超长上下文的细粒度稀疏注意力与 MLA 推理协同。
- **[L12 大规模 MoE 推理](lec12-moe-serving/)**：从 *Original MoE paper* 的稀疏门控出发，剖析现代超大 MoE 模型的显存与 All-to-All 通信瓶颈——*MegaScale-Infer* 的 Attention/FFN 分离与微批 Ping-Pong 掩蔽、*Helix Parallelism* 的超长上下文并行重切分，以及 *FlashMoE* 的常驻融合内核设计。

### 模块 III：集群路由、Agent 工作流、长期记忆、RL 推理与多租户隔离（L14–L18）

面向多实例集群、多步 Agentic AI、推理时强化学习后训练与云原生多租户等前沿系统场景：

- **[L14 前缀感知路由与负载均衡](lec14-routing-balancing/)**：剖析 *Preble* 在分布式实例间平衡前缀缓存局部性与计算负载的 E2 协同调度，以及 *LLMSELECTOR* 面向多模型组合的成本-准确率最优路由策略。
- **[L15 Agentic 工作流调度](lec15-agentic-workflows/)**：结合 *MetaGPT* 与 *DSPy* 的多步程序结构，分析 *Autellix* 将完整 Agent 程序提升为一等调度对象以降低端到端任务延迟，以及 *Parrot* 通过语义变量与数据流图挖掘跨请求共享与优化机会。
- **[L16 Agent 长期记忆与上下文压缩](lec16-memory/)**：系统比较四类上下文与记忆架构——通过自学习将语料压缩为紧凑 KV 状态的参数化缓存 *Cartridges*、动态图结构外部记忆 *mem0*、类操作系统分层上下文分页 *MemGPT*，以及 *Agentic Context Engineering*。
- **[L17 大规模强化学习推理底座](lec17-rl-serving/)**：结合 *DeepSeek R1 Technical Report* 揭示的长思维链 Rollout 瓶颈，解析 *HybridFlow*（veRL）的混合控制流与 3D-HybridEngine 权重重切分，以及 *RLHFuse* 消除多阶段生成与训练气泡的流水融合技术。
- **[L18 GPU 多租户与资源隔离](lec18-multitenancy/)**：剖析云端多租户共享 GPU 的底层隔离机制——*LithOS* 在 TPC 粒度实现微架构级空间窃取与调度，*Prism* 通过跨模型共享虚拟显存气球池（kvcached）消除静态显存割裂，*Fork in the Road* 探讨 Serverless 推理快速冷启动与状态分叉。

---

## Coursework：CS349D-MiniEngine 实战体系与四大里程碑

课程主页对工程项目（Mini Serving Engine）的核心定位如下：本课程不仅提供 LLM 服务系统的全面视角，更要求学生亲手构建一个最小化但性能达标的推理引擎。课程提供起始代码库（[CS349D-miniengine](https://github.com/stanford-mast/CS349D-miniengine)，受 [mini-sglang](https://github.com/sgl-project/mini-sglang) 启发）、基准评测脚本与共享 GPU 实验环境（GCP NVIDIA L4 24GB VM）。学生需在四个里程碑中基于同一代码底座持续叠加新特性，且**所有特性必须向后保持全量兼容**（all features must remain compatible），工程复杂度随里程碑递进上升。

> **大纲初稿与 Spring 2026 实际发布的对应说明**：课程官网 `course_index.html` 中最初暂定（tentative）的四个演进主题为：（1）Data parallelism and tensor parallelism；（2）Continuous batching and PagedAttention；（3）Context caching and chunked prefill；（4）Advanced feature（speculative decoding、hierarchical context caching、prefill-decode disaggregation 或学生自主提案）。Spring 2026 在单卡 L4 共享环境下最终发布的 `CS349D-miniengine` 四个正式里程碑将并行研讨集中在 L02/L12，而将工程实战聚焦于单机高吞吐核心链路，具体规格如下表所示。

### 系统架构与完整模块清单

MiniEngine 对外提供 OpenAI 兼容的 `/v1/chat/completions`（SSE 流式）接口，并以**调度器**（`scheduler.py`）作为贯穿全学期的核心优化靶点：

```text
┌──────────┐     ┌─────────────┐     ┌───────────┐
│  Client   │────▶│  HTTP Server │────▶│ Scheduler  │
│ (curl/py) │◀────│  (FastAPI)   │◀────│  (Thread)  │
└──────────┘     └─────────────┘     └─────┬─────┘
                                           │
                                     ┌─────▼─────┐
                                     │   Engine   │
                                     │ (HF Model) │
                                     └───────────┘
```

在 Milestone 2 与 Milestone 3 中，`Engine` 与 `Scheduler` 之下进一步挂接静态分页显存池 `KVMemoryPool`（`kv_memory_pool.py`）与基数树前缀缓存 `RadixCache`（`radix_cache.py`）。全部源码模块与评测脚本职责如下：

| 模块 / 文件路径 | 核心职责与技术细节 | 对应里程碑 |
| :--- | :--- | :--- |
| `miniengine/__main__.py` | CLI 启动入口：解析 `--model`、`--dtype`、`--max-running`、`--mode`（`baseline` / `batched` / `paged`）、`--attention-backend`（`flashinfer` / `flash_attn`）、`--page-size`、`--mem-fraction-static`、`--kv-pool-gb`、`--torch-compile`、`--cuda-graph` 等参数 | 全里程碑 |
| `miniengine/core.py` | 核心数据结构：`RequestStatus`（`WAITING` / `RUNNING` / `FINISHED`）、`SamplingParams`、`Request`（含 M3 `cache_hit_tokens` 记账字段）与流式输出单元 `TokenOutput` | M1+ |
| `miniengine/model.py` | 纯 PyTorch 裸金属 Qwen3 实现（无 HuggingFace 模型类封装），直接加载 Safetensors 权重；以 Qwen3-4B 为参考：`Embedding(151936, 2560)`、36 层 `TransformerBlock`（`RMSNorm -> Attention(GQA + QK-Norm + RoPE) -> RMSNorm -> SwiGLU MLP`）与共享权重 LM Head，并定义 `FlashInferContext` 分页后端封装 | M1+ |
| `miniengine/engine.py` | 封装 `CausalLM` 的执行引擎：负责分词、Chat Template 编码、Prefill 与 Decode 前向（涵盖 M1 `batched_decode` 填充解码及 M2+ Packed Varlen Prefill / PagedAttention Decode） | M1–M4 |
| `miniengine/sampler.py` | Token 采样器：支持 Greedy、Temperature、Top-k、Top-p（Nucleus）与重复惩罚（Repetition Penalty） | M1+ |
| `miniengine/scheduler.py` | 独立后台调度线程与 `step()` 主循环（核心优化靶点）：管理请求准入、Prefill/Decode 迭代协同、完成回收与流式 `token_queue` 推送 | M1–M4 |
| `miniengine/server.py` | OpenAI 兼容 FastAPI 服务层：提供 `POST /v1/chat/completions`（含 SSE 流式与 `usage.cache_hit_tokens`）、`GET /v1/models`、`GET /health` 及 M3 缓存观测端点 `GET /cache_stats` | M1+ |
| `miniengine/kv_memory_pool.py` | **M2 静态分页 KV 池**（`KVMemoryPool`）：每层预分配 Page-Major 张量 `K, V: (num_pages, page_size, num_kv_heads, head_dim)`，保留 `SCRATCH_PAGE = 0` 作为 CUDA Graph 填充写入隔离槽（防止越界污染有效请求 KV），维护空闲页表并对接 M3 驱逐回调 | M2+ |
| `miniengine/radix_cache.py` | **M3 基数树前缀缓存**（`RadixCache` / `RadixNode` / `MatchResult` / `CacheMetrics`）：按页粒度（`page_size` 对齐）索引 Prompt + Generation KV 页，采用 `inc_lock_ref` / `dec_lock_ref` 保护在途请求并支持 LRU 淘汰 | M3+ |
| `benchmark/bench_serving.py` | 吞吐与延迟压测脚本：从 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 采样提示词，支持闭环并发扫描（`--concurrencies`）与开环泊松到达（`--request-rate` / `--request-rates`），汇报 TTFT p50/p99、Completion Latency p50/p99、TPOT p50/p99 与 Generation Throughput | M1–M4 |
| `benchmark/bench_accuracy.py` | 精度回归评测脚本：向运行中的服务发送 MMLU（选择题，默认 200 题，支持 `--subjects` 过滤）与 GSM8K（数学应用题，默认 100 题），校验各阶段优化无精度退化 | M1–M4 |
| `benchmark/bench_cache.py` | 前缀缓存专项基准（默认连接 `http://localhost:8001`）：提供 `shared`（K 组共享前缀 × N 独立问题）与 `multiturn`（N 会话 × M 轮对话历史累积）双负载，对比开启缓存与 `--disable-radix-cache` 时的 Wall Time、TTFT 与逐轮 Hit Rate | M3–M4 |

### 四大官方里程碑规格与定量验收标准

所有里程碑报告均须在统一实验平台 **NVIDIA L4 GPU** 上使用 **`Qwen/Qwen3-8B`** 完成评测并提交 PDF 报告至 Gradescope（快速入门默认示例亦支持 `Qwen/Qwen3-4B-Instruct-2507`）：

| 里程碑（节点与辅导） | 核心工程任务 | 必选 CLI 标志 | 定量验收门槛与加分项（Bonus） | 实战章节入口 |
| :--- | :--- | :--- | :--- | :--- |
| **Milestone 1**<br>L04 PA Meeting 1 辅导<br>L07 Apr 20 截止 | **Part A**：实现 `batched_decode()`，对齐填充 KV、构建 `(batch, 1, 1, max_len+1)` 注意力掩码、保持各请求独立 RoPE `position_ids` 并在前向后剔除中段 Padding<br>**Part B**：重写 `scheduler.step()` 为两阶段连续批处理（Phase 1 逐个 Prefill 新准入请求，Phase 2 合并 Decode 全部运行中请求），完成请求立即释放槽位 | `--mode batched`、`--max-running` | 并发度 `16` 下生成吞吐较单请求 `baseline` 提升 **5–7×**；完成延迟显著下降且 TTFT p50 不劣化 | [M1 精译版](milestone1-batching/)<br>[M1 精学版](guide/milestone1-batching/) |
| **Milestone 2**<br>L11 May 4 截止 | **Part A**：实现预分配 `KVMemoryPool` 与空闲页表<br>**Part B**：集成 PagedAttention（`flashinfer` 或 `flash_attn`）与无填充 Packed Varlen 批处理 Prefill<br>**Part C**：对稳定形状子模块（如单层 MLP / RMSNorm）启用 `torch.compile` 融合小算子 | `--mode paged`、`--mem-fraction-static`、`--page-size`、`--torch-compile`；加分：`--cuda-graph`、`--cuda-graph-batch-sizes` | Paged + Packed Prefill 较 M1 `batched` 吞吐 **≥ 2×**；`torch.compile` 较 `paged` 吞吐与延迟均提升 **≥ 10%**；需对比两组 `--page-size`（如 16 vs 128）且 MMLU/GSM8K 精度持平。<br>**加分项**：手动分桶捕获 `CudaGraphRunner`（采样留在图外），较 `paged + torch.compile` 再提速 **≥ 20%** | [M2 精译版](milestone2-paged-kv/)<br>[M2 精学版](guide/milestone2-paged-kv/) |
| **Milestone 3**<br>L13 PA Meeting 2 辅导<br>L15 May 18 截止 | **Part A**：实现 Chunked Prefill 限制单步 q-token 激活显存峰值，避免长提示高并发 CUDA OOM<br>**Part B**：补全 `radix_cache.py` 页粒度基数树前缀缓存（匹配 Prompt + Generation、支持 `allocate` 触发 LRU 淘汰与在途页加锁） | `--prefill-chunk-size N`（`0` 关闭）、`--disable-radix-cache`（默认开启） | **Part A**：复现 `--prefill-chunk-size 0` OOM 而分块配置成功的负载；在分块实际触发的配置（如 `chunk=512, input=4096`）下吞吐/延迟/MMLU 均无回归。<br>**Part B**：`shared`（如前缀 2000）吞吐 **≥ 2×** 且 TTFT **降低 ≥ 2×**；`multiturn` 跨轮命中率攀升且整体吞吐/TTFT 改善 **≥ 50%**；默认 WildChat 负载无回归。<br>**加分项**：实现 Decode 阶段 OOM 抢占恢复（**Retraction**） | [M3 精译版](milestone3-chunked-radix/)<br>[M3 精学版](guide/milestone3-chunked-radix/) |
| **Milestone 4**<br>L18 Jun 1 截止<br>L19 Jun 3 现场展示 | 在 M3 默认基线上三选一端到端落地高阶特性：<br>**Track 1 HiCache**：GPU + 锁页 CPU 内存分层 `HiRadixTree`（D2H 降级 / H2D 提升 / CPU LRU 淘汰）<br>**Track 2 投机解码**：`Qwen/Qwen3-8B` 目标模型 + `Qwen/Qwen3-0.6B` 草稿模型解码与 KV 回滚<br>**Track 3 自主提案**：调度、内核、量化、约束解码、多 LoRA 等开放课题 | **T1**：`--cpu-cache-size-gb N`、`--hicache-overlap`<br>**T2**：`--speculative-draft-model`、`--speculative-num-draft-tokens K`<br>**T3**：自定义一致风格 CLI | **T1**：在 `multiturn` 复现 GPU 独占缓存命中率悬崖（如第 1 轮 ≥70% 跌至末轮 <20%）并以 ≥10× 容量 CPU 池恢复稳定高命中率（加分：独立 CUDA Stream 异步重叠或 >20% 端到端收益）。<br>**T2**：MMLU 偏差 ±1 pp 内，conc=1 平均接受长度 **> 2.0** 且每 token 目标前向次数降至 $1/\mathbb{E}[\tau]$（加分三选一：树并行验证、`AngelSlim/Qwen3-8B_eagle3` EAGLE-3 头、或 conc=1 TPOT 降低 ≥20%）。<br>**T3**：场景定量论证 + 目标负载提升 **≥ 20%** + 非目标负载回归分析 | [M4 & L19 精译版](milestone4-advanced/)<br>[M4 & L19 精学版](guide/milestone4-advanced/) |

### 快速启动与基准评测命令参考

以下命令直接对应 `upstream/miniengine` 官方 README 与四大里程碑规范：

```bash
# 1. 以可编辑模式安装 MiniEngine 及依赖（要求 Python >= 3.10）
pip install -e .

# 2. 启动基础服务（首次运行自动拉取 HuggingFace 权重）
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# 3. 使用 curl 验证 OpenAI 兼容 SSE 流式对话接口
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'

# 4. 各里程碑典型启动配置（L4 + Qwen/Qwen3-8B 统一评测基线）
# Milestone 1: 连续批处理
python -m miniengine --model Qwen/Qwen3-8B --mode batched
# Milestone 2: Paged KV + torch.compile + CUDA Graphs（加分）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32 --torch-compile \
  --cuda-graph --cuda-graph-batch-sizes 1,2,4,8,16,32
# Milestone 3: Chunked Prefill + Radix Prefix Cache（默认开启）
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512
# Milestone 4 Track 1 (HiCache) 与 Track 2 (Speculative Decoding)
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512 \
  --cpu-cache-size-gb 32
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
  --mem-fraction-static 0.85 --page-size 32 --prefill-chunk-size 512 \
  --speculative-draft-model Qwen/Qwen3-0.6B --speculative-num-draft-tokens 5

# 5. 服务性能压测（闭环并发扫描与开环泊松到达）
python -m benchmark.bench_serving
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50
python -m benchmark.bench_serving --request-rate 8 --num-requests 200

# 6. 精度回归评测（MMLU / GSM8K）
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# 7. 前缀缓存专项压测（M3–M4，注意 --base-url 需与服务端端口一致）
python -m benchmark.bench_cache --base-url http://localhost:8000 --workload shared --shared-prefix-len 2000 --concurrency 4
python -m benchmark.bench_cache --base-url http://localhost:8000 --workload multiturn --num-sessions 16 --turns-per-session 5
```

`bench_serving.py` 核心参数速查：

| 参数 | 默认值 | 含义说明 |
| :--- | :--- | :--- |
| `--input-len` | `1024` | 目标输入提示长度（tokens），采样自 WildChat-1M 后截断或填充 |
| `--output-len` | `512` | 目标输出生成长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` 为严格固定长度；`0.0` 在 `[1, target]` 内均匀采样；`0.5` 在 `[target/2, target]` 内均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环模式并发工作协程数扫描列表（指定 `--request-rate` 或 `--request-rates` 时忽略） |
| `--num-requests` | `max(conc*2, 8)` | 每个并发或到达率档位下发送的总请求数 |
| `--request-rate` / `--request-rates` | `None`（闭环） | 开环泊松到达模式：指定单一到达率或逗号分隔扫描列表（单位 req/s，两者互斥） |

---

## 第一性原理参考：推理指标体系与 Roofline 数学模型

贯穿 CS349D 全 19 讲论文与四大工程里程碑的性能归因框架，建立在**服务等级指标体系**、**硬件 Roofline 算术强度模型**以及**并行通信与投机解码一阶延迟方程**三组基石公式之上。

### 1. 服务延迟与有效吞吐指标

对于输入长度为 $L_{\text{in}}$ tokens、输出长度为 $L_{\text{out}}$ tokens 的自回归请求 $r$，令第 $k$ 个输出 token 的产出时刻为 $t_k$（$k = 1, \dots, L_{\text{out}}$）：

- **首字延迟**（TTFT, Time To First Token）：从请求到达系统至首个输出 token 生成的总耗时，由排队延迟与预填充计算延迟组成：

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r)$$

- **字间延迟**（TPOT / TBT, Time Per Output Token / Time Between Tokens）：分别刻画解码阶段的平均单 token 生成耗时与任意相邻两 token 之间的瞬时抖动：

$$T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}, \qquad T_{\text{TBT}, k}(r) = t_k - t_{k-1} \quad (k \ge 2)$$

- **端到端完成延迟**（E2E / Completion Latency）：

$$T_{\text{E2E}}(r) = T_{\text{TTFT}}(r) + \sum_{k=2}^{L_{\text{out}}} T_{\text{TBT}, k}(r) = T_{\text{TTFT}}(r) + (L_{\text{out}} - 1) \cdot T_{\text{TPOT}}(r)$$

- **有效吞吐**（Goodput）与 **SLA 达成率**（SLA Attainment）：在观测窗口 $\Delta t$ 内到达请求集合 $\mathcal{R}_{\Delta t}$，给定双边服务等级目标 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$（部分分离式系统如 DistServe / SplitWise 采用逐跳约束 $\max_k T_{\text{TBT}, k} \le \text{SLO}_{\text{TBT}}$），仅同时满足全部 SLO 约束的请求计入有效吞吐：

$$\text{Goodput} = \frac{1}{\Delta t} \sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]$$

$$\text{SLA Attainment} = \frac{\sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]}{|\mathcal{R}_{\Delta t}|}$$

### 2. Roofline 屋脊点、KV 缓存体积与 Prefill vs Decode 算术强度

任一 GPU 算子的实际吞吐同时受限于硬件峰值算力 $\Pi_{\text{peak}}$（FLOP/s）与显存带宽 $\beta_{\text{HBM}}$（Byte/s），二者之比定义为硬件**屋脊点**（Ridge Point）：

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}}$$

当算子算术强度 $I = \frac{\text{FLOPs}}{\text{Bytes}} < I^*$ 时处于**显存带宽受限区**（Memory-Bandwidth-Bound）；当 $I \ge I^*$ 时进入**计算受限区**（Compute-Bound）。两款典型数据中心与课程实验 GPU 的一阶 Roofline 参数如下：

| GPU 型号 | 典型精度 | 峰值算力 $\Pi_{\text{peak}}$ | 显存容量与带宽 $\beta$ | 屋脊点 $I^*$ | 课程场景定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM5** | BF16 Tensor Core | $\approx 989\text{ TFLOPS}$ | $80\text{ GB}$ HBM3 · $3.35\text{ TB/s}$ | $\approx 295\text{ FLOPs/Byte}$ | L02–L18 论文集群主力基准卡 |
| **NVIDIA L4** | BF16/FP16 Tensor Core | $\approx 121\text{ TFLOPS}$ | $24\text{ GB}$ GDDR6 · $300\text{ GB/s}$ | $\approx 403\text{ FLOPs/Byte}$ | GCP MiniEngine 统一实验评测卡 |

对于参数量为 $P$、层数为 $n_{\text{layers}}$、KV 头数为 $n_{\text{kv\_heads}}$、单头维度为 $d_{\text{head}}$、权重与 KV 精度字节数为 $b_{\text{dtype}}$（BF16/FP16 为 $2\text{ B}$）的 GQA Transformer，单 token 的全层 KV Cache 显存占用为：

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

以 `miniengine/model.py` 中 `Qwen3-4B` 配置（$n_{\text{layers}} = 36, n_{\text{kv\_heads}} = 8, d_{\text{head}} = 128, b_{\text{dtype}} = 2\text{ B}$）为例，单 token KV 占用精确为 $C_{\text{KV}} = 147{,}456\text{ B} = 144\text{ KiB}$；当 `--page-size 32` 时，单个全层 KV 页占用 $4.5\text{ MiB}$。

对比自回归推理两个阶段的线性投影与 MLP 主导算术强度（按 BF16/FP16 权重 $2P$ 字节计）：

**Prefill 阶段**（单请求并行处理 $L_{\text{in}}$ 个输入 token）：权重读取一次即可供全部 $L_{\text{in}}$ 个 token 复用，线性层计算量约 $2 P L_{\text{in}}$ FLOPs（另含 $O(L_{\text{in}}^2)$ 注意力运算）：

$$I_{\text{prefill}} \approx \frac{2 P L_{\text{in}}}{2P + \text{Activations}} \approx L_{\text{in}}$$

只要 $L_{\text{in}} \ge I^*$（例如 H100 上 $L_{\text{in}} \ge 295$、L4 上 $L_{\text{in}} \ge 403$），即便批大小 $B = 1$，Prefill 也已饱和进入**计算受限区**。

**Decode 阶段**（批大小 $B$，平均历史上下文长度 $S$，每步生成 $B$ 个新 token）：线性层仅执行 $2PB$ FLOPs，但每步必须完整流式读取一次权重（$2P$ 字节）与全部 $B$ 个请求的 KV Cache（$B \cdot S \cdot C_{\text{KV}}$ 字节）：

$$I_{\text{decode}}(B, S) \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

### 3. 临界批大小、显存边界与投机解码/并行通信一阶条件

由 $I_{\text{decode}}(B, S)$ 与 Roofline 屋脊点 $I^*$ 可导出决定现代推理系统设计空间的四条核心定量约束：

- **临界批大小**（Critical Batch Size）$B^*$：令 $I_{\text{decode}}(B^*, S) = I^*$，解得进入计算受限区所需的最小并发批大小：

$$B^* = \frac{2 P \cdot I^*}{2P - I^* \cdot S \cdot C_{\text{KV}}} \qquad \left(\text{存在条件：} S \cdot C_{\text{KV}} < \frac{2P}{I^*}\right)$$

- **长上下文渐近带宽天花板**：当上下文增长至 $S \cdot C_{\text{KV}} \ge \frac{2P}{I^*}$ 时，算术强度随批大小单调递增但存在硬上界：

$$\lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2P}{S \cdot C_{\text{KV}}} \le I^*$$

此时即便无限增大批大小，Decode 仍被永久锁死在**显存带宽受限区**——这直接催生了 GQA、MLA（DeepSeek-V3.2）、KV 压缩与稀疏注意力等模型-系统协同创新。

- **显存容量硬边界**：在单卡或并行组可用显存预算 $M_{\text{HBM}}$ 内，并发度 $B$ 与上下文长度 $S$ 受限于：

$$2P + B \cdot S \cdot C_{\text{KV}} + M_{\text{act}} \le M_{\text{HBM}}$$

PagedAttention 消除内外部碎片、Chunked Prefill 压制激活峰值 $M_{\text{act}}$、RadixCache/HiCache 复用与卸载 KV、以及 PD 分离解耦容量与算力配比，本质上都在扩展这一不等式的有效可行域。

- **投机解码与并行通信的一阶条件**：当 Decode 受限于低并发下的显存权重读取（$B \ll B^*$）时，若草稿模型每次提议 $K$ 个 token、单步平均接受概率为 $\alpha \in (0, 1)$，则无损拒绝采样在单次目标模型验证前向中推进的期望 token 数为（见 [L07](lec07-speculative-decoding/) 与 [M4 Track 2](milestone4-advanced/)）：

$$\mathbb{E}[\tau] = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

设草稿模型单步耗时与目标模型单步验证耗时之比为 $c = T_{\text{draft}} / T_{\text{target}}$，则仅当 $\mathbb{E}[\tau] > 1 + K c$ 时投机解码实现端到端 TPOT 加速。在跨卡张量并行（TP 维度 $N_{\text{TP}}$，见 [L02](lec02-parallelism/)）中，每层包含两次 All-Reduce，单步张量并行通信延迟下界近似为：

$$T_{\text{AR}} \approx 2 \cdot \left(\alpha_{\text{lat}} + \frac{2(N_{\text{TP}} - 1)}{N_{\text{TP}}} \cdot \frac{B \cdot d_{\text{model}} \cdot b_{\text{dtype}}}{\beta_{\text{interconnect}}}\right)$$

其中 $\alpha_{\text{lat}}$ 为单次集合通信启动延迟，$\beta_{\text{interconnect}}$ 为单向卡间互联带宽（如 NVLink）。当 $N_{\text{TP}}$ 跨过节点边界导致 $\beta_{\text{interconnect}}$ 骤降时，需转向流水线并行（PP）、专家并行（EP）或 PD 分离架构以维持 Goodput 最优。

---

*© 2026 Stanford University（上游原版课程页面与日程版权归 Stanford CS349D 课程组所有）。*
