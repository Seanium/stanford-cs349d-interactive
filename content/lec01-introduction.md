Stanford CS349D（Spring 2026，*AI Inference Infrastructure*）第 1 讲（Mon Mar 30）聚焦生产级大语言模型（LLM）与 Agentic AI 规模化推理服务的基础设施全景。本讲确立全学期 19 讲研讨与 `CS349D-miniengine` 工程实践的三块基石：S. Keshav 的**三遍论文阅读法**、基于 Roofline 模型的 **LLM 推理第一性原理与全栈优化分类学**（*Efficient LLM Serving Survey*），以及前 LLM 时代追求微秒级可预测尾延迟的确定性推理服务基线（*Clockwork*, OSDI '20）。

## 1. 课程架构、研讨规范与 MiniEngine 工程基线

随着大语言模型（LLM）与 Agentic AI 技术的快速普及，高效且具成本效益的规模化推理（AI inference at scale）已成为 AI 系统领域的核心挑战。CS349D 是一门面向前沿系统研究与端到端工程实现的研究生研讨课，全面剖析生产环境中服务 LLM 所需的技术、系统架构与工程权衡。

### 1.1 教学团队、授课安排与考核构成

依据课程主页（`course_index.html`）公布的 Spring 2026 教学安排，课程运行规范如下：

| 项目 | 具体配置 |
| :--- | :--- |
| **授课时间与地点** | 每周一、周三（Mon/Wed）1:30 PM – 2:50 PM · Stanford [Building 160-124](https://campus-map.stanford.edu/?srch=160-124#) |
| **主讲教师（Instructor）** | [Christos Kozyrakis](https://web.stanford.edu/~kozyraki/) · 答疑：周一 4:30 PM – 5:30 PM，Gates Hall 444 |
| **助教（Teaching Assistants）** | [Zhiqiang Xie](https://zhiqiangxie.com/) · 答疑：周三 3:00 PM – 4:00 PM，Gates 418<br>[Swapnil Gandhi](https://swapnilgandhi.com/) · 答疑：周五 2:00 PM – 3:00 PM，Gates 418 |
| **课堂研讨机制** | 绝大多数讲次围绕必读论文展开课堂讨论；所有学生须在课前阅读论文并在 Gradescope 提交简短论文摘要（Paper Summary）。每讲指派 2 名学生引入论文并主持讨论（Lead & Manage Discussion），另指派 2 名学生负责课堂笔记（Keep Notes）；期间穿插工业界专家特邀讲座（Guest Lectures）。 |
| **暂定评分构成** | **工程作业（Coursework）50%** · **领读一讲（Leading a lecture）25%** · **课堂参与（In-class participation）25%** |

### 1.2 全学期 19 讲路线图与 Lecture 01 文献定位

全学期横跨 10 周（2026 年 3 月 30 日至 6 月 3 日，5 月 25 日 Memorial Day 停课），共计 19 讲、29 篇必读论文（Required）与 19 篇选读论文（Optional），以及 4 个递增式引擎里程碑节点（完整课程日程总表参见[课程总览](../index.html)）：

| 课程模块 | 涵盖讲次与主题 | 核心解决的推理基础设施问题 |
| :--- | :--- | :--- |
| **模块 I：并行、引擎与批处理（L01–L06）** | **L01 导论** · [L02 并行策略](../lec02-parallelism/) · [L03 现代服务引擎](../lec03-serving-engines/) · L04 PA 辅导 1（[M1](../milestone1-batching/)） · [L05 批处理演进](../lec05-batching/) · [L06 PD 分离](../lec06-disaggregation/) | 从多卡并行帕累托前沿、KV 显存分页与前缀复用，到迭代级连续批处理与 Prefill-Decode 物理分离，搭建高吞吐低延迟服务骨架。 |
| **模块 II：解码加速、访存与混合架构（L07–L12）** | [L07 投机解码](../lec07-speculative-decoding/) · [L08 SGLang 特邀报告](../lec08-sglang-guest/)（Ying Sheng, RadixArk） · [L09 上下文管理](../lec09-context-management/) · [L10 高效注意力内核](../lec10-efficient-attention/) · [L11 混合架构与稀疏注意力](../lec11-hybrid-llms/) · [L12 MoE 推理](../lec12-moe-serving/) | 攻克自回归显存带宽墙、超长上下文 KV 传输与分层缓存、IO-Aware 注意力算子内核（FlashAttention 1–4 / FlashInfer）、SSM 混合前缀缓存与万亿稀疏专家调度。 |
| **模块 III：路由、Agent、RL 与多租户（L13–L19）** | L13 PA 辅导 2（[M3](../milestone3-chunked-radix/)） · [L14 路由与负载均衡](../lec14-routing-balancing/) · [L15 Agentic 工作流](../lec15-agentic-workflows/) · [L16 长期记忆与压缩](../lec16-memory/) · [L17 大规模 RL 推理](../lec17-rl-serving/) · [L18 GPU 多租户隔离](../lec18-multitenancy/) · L19 期末项目展示（[M4](../milestone4-advanced/)） | 将推理调度边界从单请求扩展至分布式前缀感知集群、多步 Agent 程序图、离线上下文蒸馏记忆、RL Rollout 混部引擎及微架构级 GPU 操作系统。 |

**Lecture 01 指定的三篇原始文献**：

- **必读（Required）**：S. Keshav, [*How to Read a Paper*](https://dl.acm.org/doi/10.1145/1273445.1273458)（ACM SIGCOMM Computer Communication Review, 2007）——提供在 10 周高强度研讨中系统性消化并批判性剖析前沿系统论文的标准方法论。
- **选读 1（Optional）**：[*Efficient LLM Serving Survey*](https://dl.acm.org/doi/full/10.1145/3754448)（*A Survey on Efficient Inference for Large Language Models*, ACM Computing Surveys, 2025）——建立横跨模型、算子、单机引擎与分布式集群四层级的 LLM 推理优化分类体系。
- **选读 2（Optional）**：Arpan Gujarati et al., [*Serving DNNs like Clockwork: Performance Predictability from the Bottom Up*](https://www.usenix.org/conference/osdi20/presentation/gujarati)（USENIX OSDI '20）——确立前 LLM 时代自底向上消除非确定性以保障尾延迟 SLO 的经典基线，并作为参照系揭示自回归生成打破静态 DNN 假设的深层根源。

### 1.3 CS349D-MiniEngine 实战架构与四大里程碑规范

课程作业的核心是亲手构建一套极简但高性能的 LLM 推理服务引擎（Mini Serving Engine）。课程官网（`course_index.html`）给出了面向全学期的四大递增式设计方向（暂定大纲），强调**在起始框架、压测脚本与共享环境之上持续叠加新特性，且所有特性必须保持向后兼容**：

1. **大纲方向 1**：数据并行与张量并行（Data parallelism and tensor parallelism）——提升吞吐并支持更大参数量模型；
2. **大纲方向 2**：连续批处理与 PagedAttention（Continuous batching and PagedAttention）——消除显存与计算碎片，提升资源利用率；
3. **大纲方向 3**：上下文缓存与分块预填充（Context caching and chunked prefill）——降低首字延迟并消除生成停顿；
4. **大纲方向 4**：高阶特性（Advanced feature）——投机解码、分层上下文缓存、Prefill-Decode 分离或学生自主提案。

在 Spring 2026 实际发布的官方代码库 [`CS349D-miniengine`](https://github.com/stanford-mast/CS349D-miniengine)（受 [`mini-sglang`](https://github.com/sgl-project/mini-sglang) 启发）中，四大里程碑与截止时间进一步落地为：

- **[Milestone 1](../milestone1-batching/)**（L04 Apr 8 辅导 · L07 Apr 20 截止）：源码底座部署与连续批处理（从阻塞式 `baseline` 升级至支持多并发的迭代级 `batched` 调度）。
- **[Milestone 2](../milestone2-paged-kv/)**（L11 May 4 截止）：预分配静态分页显存池 `kv_memory_pool.py`、Packed Varlen Prefill、PagedAttention 解码与 `torch.compile` / CUDA Graphs 编译加速。
- **[Milestone 3](../milestone3-chunked-radix/)**（L13 May 11 辅导 · L15 May 18 截止）：分块预填充（`--prefill-chunk-size`）、基数树前缀缓存 `radix_cache.py` 与 Decode OOM 抢占恢复（Retraction）。
- **[Milestone 4](../milestone4-advanced/)**（L18 Jun 1 截止 · L19 Jun 3 期末展示）：三选一高阶实战赛道（Track 1：GPU+CPU 分层 KV 缓存 HiCache；Track 2：基于 Qwen3-0.6B 或 EAGLE-3 的投机解码；Track 3：自主研究提案）。

`CS349D-miniengine` 对外暴露兼容 OpenAI 的流式 HTTP 接口，并将**调度器线程**（`scheduler.py`）确立为核心优化靶点：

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

其六个核心源码模块职责明确：

| 模块 | 文件路径 | 核心职责 |
| :--- | :--- | :--- |
| **core** | `miniengine/core.py` | 定义基础数据结构：`Request`、`SamplingParams`、`TokenOutput` |
| **model** | `miniengine/model.py` | 纯 PyTorch 手写极简 Qwen3 架构（RMSNorm + GQA + QK-Norm + RoPE + SwiGLU MLP），无 HuggingFace 模型类封装，直接加载 `safetensors` 权重 |
| **engine** | `miniengine/engine.py` | 封装 `model.CausalLM`，负责分词、Prefill，以及单请求与批处理 Decode 前向推进 |
| **sampler** | `miniengine/sampler.py` | 实现 Top-$k$、Top-$p$、温度缩放（Temperature）与重复惩罚（Repetition Penalty）采样 |
| **scheduler** | `miniengine/scheduler.py` | 后台常驻请求调度循环（`WAITING` $\to$ `RUNNING` $\to$ `FINISHED`），**全学期核心优化靶点** |
| **server** | `miniengine/server.py` | 兼容 OpenAI `/v1/chat/completions` 的 FastAPI 服务，支持 SSE 流式输出 |

默认目标模型为 `Qwen/Qwen3-4B-Instruct-2507`（其 `ModelConfig` 关键架构参数：`vocab_size=151936`，`hidden_size=2560`，`intermediate_size=9728`，`num_hidden_layers=36`，`num_attention_heads=32`，`num_key_value_heads=8`，显式指定 `head_dim=128` 而非 `hidden_size // num_heads`）。引擎启动与接口验证命令如下：

```bash
# Install
pip install -e .

# Launch (downloads model on first run)
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# Test with curl
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

引擎配套提供两套正交的端到端基准测试（均向运行中的服务发包），分别卡控**系统性能**与**模型数值精度**：

1. **服务性能压测**（`benchmark/bench_serving.py`）：从 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 采样真实用户提示词并截断/填充至目标长度，按不同并发度扫描并报告 **TTFT p50/p99**、**Completion Latency p50/p99**、**TPOT p50/p99** 与 **Generation Throughput (tok/s)**：

```bash
# Default: 1024 in / 512 out, randomness 0.5, sweep concurrency 1→32
python -m benchmark.bench_serving

# Custom lengths and randomness
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5

# Specific concurrency levels
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50
```

| 参数标志 | 默认值 | 含义说明 |
| :--- | :--- | :--- |
| `--input-len` | `1024` | 目标输入长度（tokens） |
| `--output-len` | `512` | 目标输出长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` 表示全部请求固定为目标长度；`0.0` 表示在 `[1, target]` 均匀采样；`0.5` 表示在 `[target/2, target]` 均匀采样 |
| `--concurrencies` | `1,2,4,8,16,32` | 扫描的并发级别序列 |
| `--num-requests` | 自动：`max(conc*2, 8)` | 每个并发级别发送的总请求数 |

2. **精度回归压测**（`benchmark/bench_accuracy.py`）：在多选题基准 MMLU 与数学推理基准 GSM8K 上校验系统优化是否引入正确性退化：

```bash
# MMLU — 200 questions, fast (short outputs)
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200

# GSM8K — 100 math word problems
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# Filter MMLU by subject
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```

---

## 2. 必读论文精研：S. Keshav《How to Read a Paper》

**核心文献**：S. Keshav (University of Waterloo), *How to Read a Paper*, ACM SIGCOMM Computer Communication Review, Vol. 37, No. 3, July 2007, pp. 83–84 (`DOI: 10.1145/1273445.1273458`).

### 2.1 线性通读的失效与三遍阅读法框架

研究人员出于三类目的需要持续阅读海量文献：**追踪本领域前沿动态**、**为会议或期刊审稿**（Refereeing），以及**开展新方向文献综述**（Literature Survey）。大多数初学者习惯采用从标题到参考文献的“单遍线性逐字通读（Linear Pass）”，在尚未搞清论文解决什么问题、假设是否成立之前，就过早深陷繁琐的公式推导与局部实现细节，不仅时间成本失控，而且读完往往抓不住核心贡献。

Keshav 提出的**三遍阅读法**（The Three-Pass Approach）本质上是一套**带早停门控的分层信息过滤流水线**：每一遍都有明确的时间预算、操作清单与输出物，并在每遍结束时主动决策是否值得进入下一遍。

### 2.2 第一遍（First Pass）：5–10 分钟鸟瞰全局与 Five Cs

第一遍的目标是以最低成本获取论文的宏观鸟瞰视图（Bird's-eye view），严格控制在 **5 至 10 分钟**内，按以下五个步骤执行：

1. **精读标题、摘要与引言**（Title, Abstract, and Introduction）：锁定作者试图解决的核心痛点、高层设计直觉与宣称的关键结果。
2. **仅通览章节与小节标题**（Section and Sub-section Headings）：把握全文论证骨架与模块划分，**刻意忽略正文其余全部内容**（Ignore everything else）。
3. **扫视数学内容的理论基础**（若存在）：快速识别论文依赖的数学工具、排队模型或复杂度框架，跳过逐行代数推导与定理证明。
4. **阅读结论**（Conclusions）：核对作者总结的最终成果、边界条件与局限性。
5. **浏览参考文献列表**（References）：在心中勾选自己已经读过的前置工作，借此判断该论文在学术演进谱系中的坐标。

第一遍结束时，读者必须能够清晰回答所谓的 **Five Cs**（五个 C）：

| 维度 | 原始核心问题 | 在 AI 推理基础设施论文中的专项映射 |
| :--- | :--- | :--- |
| **Category**（类别） | 这是一篇什么类型的论文？测量论文、现有系统分析，还是新原型系统设计？ | 属于底层内核优化（Kernel）、单机引擎设计（Engine）、分布式集群调度（Cluster），还是算法-系统协同（Model-System Co-design）？ |
| **Context**（上下文） | 它与哪些既有工作相关？建立在什么理论与系统基石之上？ | 它依托的基线引擎与原语是什么？例如是否建立在 Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）或 FlashAttention 之上？ |
| **Correctness**（正确性） | 文中的前提假设是否合理有效？ | 硬件拓扑假设（NVLink 900 GB/s vs PCIe/RDMA）、请求负载特征（变长重尾 vs 定长合成）与模型精度约束是否经得起推敲？ |
| **Contributions**（贡献） | 论文的实质性贡献是什么？ | 端到端收益源自真正击穿了某道物理墙（如削减 HBM 读写量、隔离 P/D 干扰、隐藏通信），还是仅源自工程调优或弱基线对比？ |
| **Clarity**（清晰度） | 论文的写作、图表与逻辑组织是否清晰？ | 问题建模、架构图、实验配置与核心权衡是否无歧义且可复现？ |

**决策门控与反向写作启示**：基于 Five Cs，若该论文超出当前兴趣范围、所属方向无需深究或核心前提存在明显硬伤，应在 10 分钟处**果断停止**（Stop）。Keshav 同时指出一个反向推论：审稿人在初筛阶段往往也是这样快速阅读你的投稿——如果审稿人读完 Pass 1 仍无法从标题、摘要、引言和小节标题中明确提炼出你的 Five Cs，论文在第一轮就会被拒稿。

### 2.3 第二遍（Second Pass）：约 1 小时掌握主干与图表审计

决定深入后进入第二遍，耗时约 **1 小时**。此时应更仔细地阅读全文，但**仍然跳过数学定理的逐行证明等底层细节**（Ignore details such as proofs），聚焦三项高信息密度操作：

1. **随手记录页边批注**（Margin Notes）：标出关键论点、系统不变量与存疑之处，留作课堂讨论或向作者发问的弹药。
2. **严格审计全部图表与实验曲线**（Figures, Diagrams, and Graphs）：这是第二遍最具含金量的环节。需逐项核查：
   - 坐标轴物理量、单位以及线性/对数刻度是否标注准确、无视觉误导？
   - 实验结果是否展示误差棒（Error bars）或高分位尾延迟分布，结论是否具备统计显著性？
   - 对比基线是否处于同一技术代际，实验参数是否存在不公平偏袒？
   Keshav 指出，图表与统计严谨度通常是区分草率工作（Sloppy work）与扎实系统工作的最快试金石。
3. **标记关键未读参考文献**：将正文中频繁依赖、自己尚未读过的前置文献加入后续补课清单。

**决策门控与理解受阻时的应对分支**：完成第二遍后，你应当能抓住论文主旨（Main thrust），并用自己的话向同行复述其核心机制与实验证据链——这恰好对应 CS349D 课前提交 Gradescope 摘要并参与课堂讨论的标准深度。如果读完第二遍仍感到吃力，原因通常有三类：作者使用了大量陌生术语和缩写、文中预设了自己尚未掌握的数学/硬件前置知识，或者论文写作本身晦涩混乱。此时有三条处理路径：（a）暂时搁置，除非不懂它就无法推进当前工作；（b）先补读前置背景材料再回头重读；（c）在确有必要时直接硬闯第三遍。

### 2.4 第三遍（Third Pass）：数小时虚拟重实现与深度批判

当你需要对论文进行同行评审、将其核心机制落地到生产系统（如 CS349D 的领读任务与 `CS349D-miniengine` 里程碑实现），或在其基础上开展创新研究时，必须执行第三遍。

第三遍的唯一核心动作是**虚拟重实现论文**（Virtually re-implement the paper）：

- **执行方法**：显式采纳与作者完全一致的初始问题假设，然后脱离原论文实现细节，在脑中、纸面或原型代码中独立重新推导并构建整套系统（Re-create the work）。
- **逐项比对诊断**：将自己重新设计的架构、数据结构、内存布局或证明逻辑，与原论文的实际设计硬碰硬对照。这种对照能极其精准地剥离包装，暴露出：
  - 论文真正不可替代的**本质创新**（True innovations）；
  - 作者轻描淡写甚至刻意回避的**隐含假设**（Hidden assumptions）；
  - 系统在边界条件、扩展性或实验方法上的**隐藏缺陷**（Hidden failings）。
- **未来研究线索与耗时**：在虚拟重实现中顺手记下值得跟进的未来研究方向（Future work ideas）。初学者完成第三遍通常耗时 **4–5 小时**；随着对领域硬件与系统原语的熟练度提升，资深研究者往往在 **1 小时左右**即可完成。

### 2.5 基于三遍法的文献综述三阶段流程

初入一个全新领域（例如系统梳理 AI 推理基础设施）时，Keshav 给出一套与三遍法紧密咬合的三阶段调研流水线：

1. **阶段一：检索核心论文并执行 Pass 1**。通过 Google Scholar、CiteSeer、ACM Digital Library 或 IEEE Xplore 检索关键词，筛选该领域近期的 **3 至 5 篇高影响力论文**。先对它们逐一执行 Pass 1 把握全局，再重点精读它们的**相关工作**（Related Work）小节——通常能直接获得一份浓缩的近期技术脉络，若能借此发现一篇近期权威综述（Survey Paper），前期摸索时间将被大幅压缩。
2. **阶段二：共引图谱扩张与活跃团队追踪**。扫描上述论文的参考文献列表，提取**被多篇论文共同引用的共享文献**（Shared citations）与**高频出现的关键学者**。前者通常是该领域的奠基之作，后者代表主力研究力量。收集这些高频共引论文，并访问关键学者主页查看其最新成果与在研课题。
3. **阶段三：顶会近年会议录扫描**。顺着核心学者近年发文的去向锁定领域**顶级学术会议**（AI 推理系统领域核心顶会为 OSDI、SOSP、NSDI、ASPLOS、ISCA、MLSys、SC、ICML、NeurIPS），直接浏览最近 2–3 年的会议录（Proceedings），捕捞尚未积累高引用量但代表最新演进方向的优质论文。将阶段二与阶段三收集的文献合并，批量执行 Pass 1/Pass 2，并对关键枢纽论文执行 Pass 3。

### 2.6 AI 推理系统专项审稿准则与分级阅读时间模型

将 Keshav 的 *Correctness*、*Pass 2 图表审计*与 *Pass 3 虚拟重实现*具体落到 CS349D 的 48 篇系统论文上，每篇论文必须接受五条硬核检验：

1. **工作负载代表性**（Workloads & Traces）：实验是跑在人工构造的定长请求上，还是基于真实生产轨迹（WildChat、ShareGPT、Azure LLM Inference Trace 或多轮 Agent 工具调用轨迹）？输入长度 $L_{\text{in}}$ 与输出长度 $L_{\text{out}}$ 的分布比例、请求到达模式（泊松到达 vs 突发脉冲 Bursty Traffic）及前缀重叠率是否真实？定长负载上表现优异的静态调度器，在变长重尾流量下往往迅速崩盘。
2. **基线公平性与代际对齐**（Baseline Fairness）：对比基线（vLLM、SGLang、TensorRT-LLM 等）是否与新系统处于同一代际、并开启了同等的标准优化（Continuous Batching、PagedAttention、Chunked Prefill、Prefix Caching、CUDA Graphs、FP8 量化、FlashAttention/FlashInfer）？硬件互联（如 H100 SXM NVLink 900 GB/s vs PCIe）在各对比组间是否严格一致？
3. **尾延迟与 SLO 有效吞吐**（Tail Latency & Goodput）：仅汇报均值延迟或离线最大原始吞吐（Raw Throughput, tokens/s）具有极强误导性。在线交互服务必须同时披露 **p95/p99 TTFT**、**p95/p99 TPOT（及逐 Token 瞬时延迟 ITL）**，以及给定 SLO 约束下的**有效吞吐**（Goodput）。
4. **消融实验归因严谨性**（Ablation Validity）：系统论文常一次性打包“新路由器 + 新显存池 + 定制内核 + 压缩协议”多个耦合模块，必须核验是否提供严格逐项消融（Step-by-step Ablation），防止某个底层算子替换掩盖了核心调度算法其实并无显著增益。
5. **输出质量与数值保真度**（Quality & Numerical Fidelity）：凡引入量化、稀疏注意力、KV 驱逐/压缩或近似解码的系统，仅报 WikiText-2 困惑度远远不够，必须在长上下文精确检索（Needle-in-a-Haystack / RULER）与复杂推理基准（MMLU、GSM8K、LiveCodeBench）上验证精度无实质退化。

<div class="callout" markdown="1">
<strong>定量视角 · 为何 10 周研讨课必须执行分级三遍法</strong>：CS349D 全学期包含 $N_{\text{req}} = 29$ 篇必读论文与 $N_{\text{opt}} = 19$ 篇选读论文，其中约 $N_{\text{deep}} = 6$ 篇直接对应个人领读任务及 MiniEngine 核心实现需完成 Pass 3。取平均耗时 $t_1 = 0.15\text{ h}$（9 分钟）、$t_2 = 1.0\text{ h}$、$t_3 = 4.5\text{ h}$，若对 48 篇无差别精读，总耗时高达 $T_{\text{uniform}} = 48 \times 5.65 = 271.2\text{ h}$（约 27.1 小时/周）；采用分级策略（选读 Pass 1、一般必读 Pass 1+2、核心枢纽 Pass 1+2+3）后，总耗时收敛为：
$$T_{\text{tiered}} = 19 \times 0.15 + 23 \times 1.15 + 6 \times 5.65 = 2.85 + 26.45 + 33.90 = 63.2\text{ h}$$
周均投入降至可执行的 **6.3 小时/周**（节省 **76.7%** 时间），且不牺牲全谱系视野与关键系统的重实现深度。
</div>

---

## 3. LLM 推理的第一性原理：Roofline 模型、显存墙与 Goodput 相变

在进入《Efficient LLM Serving Survey》与《Clockwork》之前，必须先从矩阵维度与硬件带宽约束出发，建立贯穿 CS349D 全课程的定量物理坐标系。

### 3.1 双阶段异构计算特征：Prefill vs Decode

不同于传统判别式模型（ResNet、BERT 分类器）的一次性确定前向传播，自回归生成式 LLM 推理天然分裂为两个物理瓶颈截然相反的计算阶段：

- **Prefill（预填充）阶段**：单次前向并行处理用户输入的全部 $L_{\text{in}}$ 个 Prompt Token，构建所有层的初始 Key-Value Cache（KV Cache）并输出首个生成 Token。大矩阵-矩阵乘法（GEMM）主导计算，表现为**计算受限**（Compute-Bound），其执行时间叠加上队列等待时间决定**首字延迟**（TTFT, Time-to-First-Token）。
- **Decode（解码）阶段**：以自回归方式循环生成输出 Token，每步对批内每个请求仅处理 1 个新 Token（批大小为 $B$ 时每步处理 $B$ 个 Token），同时将新产生的 KV 向量追加到缓存中。每一步都必须从 GPU 高带宽显存（HBM）重新读取全量模型权重及批内所有请求不断增长的历史 KV Cache，计算退化为矩阵-向量乘法（GEMV）或极瘦长 GEMM，表现为典型的**显存带宽受限**（Memory-Bandwidth-Bound），单步耗时决定**每输出 Token 延迟**（TPOT, Time-per-Output-Token）与**逐字间隔延迟**（ITL, Inter-Token Latency）。更致命的是，Decode 总步数 $L_{\text{out}}$ 在采样出结束符 `EOS`（或触达 `max_tokens`）之前完全未知。

### 3.2 GPU Roofline 模型与硬件屋脊点

任意 GPU 内核的理想执行时间受**算力峰值** $\Pi_{\text{peak}}$（FLOP/s）与 **HBM 显存带宽** $\beta_{\text{HBM}}$（Byte/s）共同下界约束：

$$T_{\text{kernel}} \ge \max\!\left(\frac{\text{FLOPs}}{\Pi_{\text{peak}}},\; \frac{\text{Bytes}_{\text{HBM}}}{\beta_{\text{HBM}}}\right)$$

定义算子的**算术强度**（Arithmetic Intensity）为 $I = \text{FLOPs} / \text{Bytes}_{\text{HBM}}$。当计算时间与访存时间恰好相等时的临界算术强度称为硬件**屋脊点**（Ridge Point）：

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}}$$

- 当 $I > I^*$ 时，内核处于**计算受限区**（Compute-Bound），需通过更强算力、低比特 Tensor Core 或算法剪枝/稀疏降低 FLOPs 才能加速；
- 当 $I < I^*$ 时，内核处于**访存带宽受限区**（Memory-Bandwidth-Bound），此时大量 Tensor Core 处于空转等待数据的状态，必须通过**缩减 HBM 读写字节数**（量化、KV 压缩、算子融合）或**提升批内权重复用度**（批处理、投机解码）来提速。

对比两款贯穿 CS349D 论文与实验的典型 GPU 硬件屋脊点（稠密 BF16/FP16 Tensor Core 基准）：

| 参考硬件 | 典型角色 | 稠密 BF16/FP16 算力 $\Pi_{\text{peak}}$ | 显存带宽 $\beta_{\text{HBM}}$ | 屋脊点 $I^* = \Pi_{\text{peak}} / \beta_{\text{HBM}}$ |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H100 SXM5**（80 GB HBM3） | 数据中心论文标准参照 | $989\text{ TFLOPS}$ | $3.35\text{ TB/s}$ | $\approx 295.2\text{ FLOPs/Byte}$ |
| **NVIDIA L4**（24 GB GDDR6） | `CS349D-miniengine` 课程 GCP 实验卡 | $\approx 121\text{ TFLOPS}$ | $300\text{ GB/s}$ | $\approx 403.3\text{ FLOPs/Byte}$ |

可见，无论是顶级数据中心 H100 还是课程实验卡 L4，硬件屋脊点均在 **300–400 FLOPs/Byte** 量级——且随着每一代 GPU 迭代，算力增速持续远高于显存带宽增速，屋脊点不断右移，访存带宽墙只会愈发严峻。

### 3.3 Prefill 与 Decode 算术强度及 KV Cache 体积的严格推导

考虑一个参数量为 $P$、采用 BF16 精度（每个元素 $b_{\text{dtype}} = 2\text{ Bytes}$）的标准稠密 Transformer，包含 $n_{\text{layers}}$ 层、隐藏维度 $d_{\text{model}}$、查询注意力头数 $n_{\text{heads}}$、KV 头数 $n_{\text{kv\_heads}}$ 与单头维度 $d_{\text{head}}$（令总注意力投影维 $d_{\text{attn}} = n_{\text{heads}} d_{\text{head}}$；经典架构中 $d_{\text{attn}} = d_{\text{model}}$，而在 Qwen3-4B 等显式指定 `head_dim` 的现代架构中两者可不同）。

#### （1）线性投影层（Q/K/V/O 与 FFN）的通用公式

当单次前向共输入 $T$ 个 Token 时，对于任意权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 执行 $Y = X W$（$X \in \mathbb{R}^{T \times d_{\text{in}}}$），输出含 $T \cdot d_{\text{out}}$ 个元素，每个元素需做长度为 $d_{\text{in}}$ 的乘加（$1\text{ MAC} = 2\text{ FLOPs}$），故该层计算量为 $2 T d_{\text{in}} d_{\text{out}}$。对全模型总参数量为 $P$ 的全部线性层求和，线性计算总量为：

$$\text{FLOPs}_{\text{linear}}(T) = 2 P T$$

无论 $T$ 取何值，每步前向权重矩阵从 HBM 读入片上仅需一次，字节数为 $b_{\text{dtype}} P = 2P\text{ Bytes}$（激活读写量正比于 $T d_{\text{model}}$，常规尺度下远小于权重体积 $2P$）。

#### （2）Prefill 阶段（单请求 Prompt 长度 $S = L_{\text{in}}$，即 $T = S$）

1. **线性层算术强度**：
   $$I_{\text{prefill, linear}}(S) \approx \frac{2 P S}{2 P + \text{Bytes}_{\text{act}}} \approx S$$
   只要提示词长度 $S \ge 512$，即便批大小仅为 $B = 1$，线性层算术强度也已突破 H100 屋脊点 $295.2$，稳居 **Compute-Bound**。
2. **Self-Attention 二次计算量与 HBM 读写**：
   在每层每个头中，计算注意力得分 $Q K^\top$（$[S, d_{\text{head}}] \times [d_{\text{head}}, S]$，需 $2 d_{\text{head}} S^2\text{ FLOPs}$）与加权求和 $A V$（$[S, S] \times [S, d_{\text{head}}]$，需 $2 d_{\text{head}} S^2\text{ FLOPs}$）。累加 $n_{\text{layers}}$ 层与 $n_{\text{heads}}$ 个头，全稠密矩阵等价计算量为：
   $$\text{FLOPs}_{\text{attn, prefill}}^{\text{full}}(S) = 4 \, n_{\text{layers}} \, d_{\text{attn}} \, S^2$$
   由于解码器采用因果下三角掩码（Causal Mask），上三角区域被跳过，实际有效计算量减半：
   $$\text{FLOPs}_{\text{attn, prefill}}^{\text{causal}}(S) = 2 \, n_{\text{layers}} \, d_{\text{attn}} \, S^2$$
   因此单次 Prefill 总计算量为 $\text{FLOPs}_{\text{prefill}}(S) = 2 P S + 2 n_{\text{layers}} d_{\text{attn}} S^2$。当 $S$ 较小（数千以内）时线性项 $2PS$ 占主导；当 $S$ 跨入数万至数十万长上下文时，二次项 $O(S^2)$ 迅速反超成为 TTFT 瓶颈（直接催生 [Lecture 11](../lec11-hybrid-llms/) 中的 DeepSeek-V3.2 细粒度稀疏注意力 DSA）。同时，朴素注意力实现会将规模为 $O(n_{\text{layers}} n_{\text{heads}} S^2)$ 的中间矩阵写回 HBM，导致严重访存爆炸；而 [Lecture 10](../lec10-efficient-attention/) 的 **FlashAttention** 通过片上 SRAM 分块与 Online Softmax，将注意力 HBM 访存压回 $O(S)$，把 Prefill 彻底锁定在高 MFU 的 Compute-Bound 区。

#### （3）Decode 阶段（批大小 $B$、平均历史长度 $S$、每步每请求生成 1 Token）

在分组查询注意力（GQA）架构下，每新增 1 个 Token，每层须缓存其 $K$ 与 $V$ 两个张量，单 Token 的 **KV Cache 占用字节数**为：

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

代入两个典型模型的精确结构参数（BF16，$b_{\text{dtype}} = 2\text{ B}$）：

- **Llama-3 70B**（$n_{\text{layers}} = 80,\, n_{\text{kv\_heads}} = 8,\, d_{\text{head}} = 128$）：
  $$C_{\text{KV}}(\text{Llama-3 70B}) = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$
- **Qwen3-4B**（`CS349D-miniengine` 默认模型，$n_{\text{layers}} = 36,\, n_{\text{kv\_heads}} = 8,\, d_{\text{head}} = 128$）：
  $$C_{\text{KV}}(\text{Qwen3-4B}) = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$

Decode 每步仅喂入 $T = B$ 个新 Token：线性层计算量为 $2 P B$，但必须重读 $2 P$ 字节全模型权重；注意力层须读取批内 $B$ 个请求各自长达 $S$ 的历史 KV Cache（总字节数 $B \cdot S \cdot C_{\text{KV}}$），而执行新查询向量与历史 $K, V$ 的内积加权计算量仅为 $4 n_{\text{layers}} d_{\text{attn}} B S$（注意其局部算术强度为 $\frac{4 n_{\text{layers}} n_{\text{heads}} d_{\text{head}} B S}{2 n_{\text{layers}} n_{\text{kv\_heads}} d_{\text{head}} b_{\text{dtype}} B S} = \frac{2}{b_{\text{dtype}}} \cdot \frac{n_{\text{heads}}}{n_{\text{kv\_heads}}}$，在 BF16 与 GQA 8:1 下恒定为 $8\text{ FLOPs/Byte}$，与 $B$ 和 $S$ 完全无关，远低于 $I^* \approx 295$！）。

合并线性层与注意力层，**Decode 单步全局算术强度**为：

$$I_{\text{decode}}(B, S) = \frac{2 P B + 4 n_{\text{layers}} d_{\text{attn}} B S}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

该公式直接揭示横亘在全部 LLM 推理基础设施面前的**两堵物理高墙**：

1. **小批权重带宽墙**（当 $B \cdot S \cdot C_{\text{KV}} \ll 2P$）：
   此时 $I_{\text{decode}} \approx B$。当单用户独占交互（$B = 1$）时，$I_{\text{decode}} \approx 1\text{ FLOP/Byte} \ll 295.2$，H100 的理论模型算力利用率（MFU）暴跌至 $\frac{1}{295.2} \approx 0.34\%$——超过 $99.6\%$ 的算力周期在空等 HBM 搬运权重，单步延迟下界被锁死为：
   $$T_{\text{step}}^{\min} \ge \frac{2P}{\beta_{\text{HBM}}}$$
2. **长上下文 KV 带宽与显存容量墙**（当 $B \cdot S \cdot C_{\text{KV}} \gtrsim 2P$）：
   即便假设显存无限并让批大小 $B \to \infty$，算术强度的渐近上限依然被历史 KV 扫描锁死：
   $$\lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2P + 4 n_{\text{layers}} d_{\text{attn}} S}{S \cdot C_{\text{KV}}}$$
   同时，真实 GPU 显存总容量 $M_{\text{HBM}}$ 施加了硬约束 $2P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$，在长上下文场景下将最大并发批大小 $B_{\max}$ 压至个位数，使 Decode 无法单纯靠放大批大小跨入 Compute-Bound。

### 3.4 服务指标体系与 Goodput 断崖相变

对于单个推理请求 $r$（输入 $L_{\text{in}}$ tokens，输出 $L_{\text{out}}$ tokens），端到端延迟拆解为：

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r)$$

$$T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}, \qquad T_{\text{E2E}}(r) = T_{\text{TTFT}}(r) + (L_{\text{out}} - 1) \cdot T_{\text{TPOT}}(r)$$

工程评测中还需将 **TPOT**（单个请求全程解码的平均值）与 **ITL**（相邻两个输出 Token 之间的瞬时时间间隔）加以区分：当一个长 Prefill 插入阻塞正在解码的批次时，请求级平均 TPOT 可能被后续数百步平滑掩盖，但 **p99 ITL** 会瞬间出现数百毫秒的卡顿尖峰，直接破坏流式交互体验。

在给定的服务等级目标 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$ 约束下，衡量集群单位时间内真实商业价值的指标不是离线**原始吞吐**（Raw Throughput），而是**有效吞吐**（Goodput）：

$$\text{Raw Throughput} = \frac{\sum_{r \in \mathcal{R}_{\Delta t}} L_{\text{out}}(r)}{\Delta t} \quad (\text{tokens/s})$$

$$\text{Goodput} = \frac{1}{\Delta t} \sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right] \quad (\text{req/s})$$

**为何盲目拉高 Raw Throughput 会引发 Goodput 断崖归零？**
在访存带宽受限区间，Decode 单步耗时随批大小 $B$ 线性增长：

$$T_{\text{step}}(B) \approx \frac{2P + B \cdot S \cdot C_{\text{KV}}}{\beta_{\text{HBM}}}$$

对应的原始生成吞吐 $\text{Throughput}(B) = \frac{B}{T_{\text{step}}(B)} = \frac{\beta_{\text{HBM}}}{\frac{2P}{B} + S \cdot C_{\text{KV}}}$ 关于 $B$ 严格单调递增；但与此同时，批内所有请求的 $T_{\text{TPOT}}(B) \approx T_{\text{step}}(B)$ 也在严格递增。一旦批大小跨越临界阈值：

$$B > B_{\text{SLO}} = \left\lfloor \frac{\text{SLO}_{\text{TPOT}} \cdot \beta_{\text{HBM}} - 2P}{S \cdot C_{\text{KV}}} \right\rfloor$$

整个批次中所有并发请求的 TPOT 将同时击穿 $\text{SLO}_{\text{TPOT}}$，导致 **Raw Throughput 看似攀升至峰值，Goodput 却在 $B_{\text{SLO}}$ 处发生断崖式归零相变**。另一方面，由排队论可知，当请求到达率 $\lambda$ 逼近系统最大服务率 $\mu$（利用率 $\rho = \lambda / \mu \to 1$）时，平均排队延迟 $T_{\text{queue}} \propto \frac{1}{1-\rho}$ 呈双曲线发散，迅速击穿 $\text{SLO}_{\text{TTFT}}$。因此，现代推理系统的真正优化目标不是追求无约束的最大 tokens/s，而是在严守 p95/p99 TTFT 与 TPOT/ITL 边界的前提下最大化每 GPU 的 **Goodput**。

---

## 4. 选读论文 1 精研：《Efficient LLM Serving Survey》全栈优化分类学

**核心文献**：*A Survey on Efficient Inference for Large Language Models*, ACM Computing Surveys, 2025 (`DOI: 10.1145/3754448`).

为了系统组织过去数年涌现的数百篇 LLM 推理优化工作，该综述围绕突破**算力墙、HBM 带宽墙、显存容量墙与分布式通信墙**，构建了涵盖**模型级、算子内核级、单机引擎级与分布式集群级**的四层全栈分类学（Taxonomy）。

### 4.1 模型级优化（Model-Level Optimizations）

模型级优化从算法表示、参数稀疏度、网络拓扑与动态推理路径入手，直接改写 Roofline 方程中的参数量 $P$、单 Token 缓存体积 $C_{\text{KV}}$ 以及序列计算复杂度 $O(S^2)$：

| 子方向 | 核心技术机制 | 代表方法与 Roofline 系统影响 |
| :--- | :--- | :--- |
| **模型量化**（Quantization） | 将 FP16/BF16 权重、激活或 KV Cache 映射至低比特表示（FP8、INT8、INT4 等），借助缩放因子（Scaling Factor）与零点（Zero-Point）控制量化误差；按是否涉及再训练分为**训练后量化**（PTQ）与**量化感知训练**（QAT）。 | • **仅权重量化**（Weight-Only，如 GPTQ、AWQ）：直接将 Decode 权重搬运量 $2P$ 减半至四分之一，精准突破小批带宽墙。<br>• **权重-激活联合量化**（W8A8 / FP8，如 SmoothQuant）：通过通道平滑转移激活异常值（Outliers），启用低比特 Tensor Core 使 Prefill 算力翻倍。<br>• **KV Cache 量化**：将 FP16 KV 压缩至 FP8/INT8/INT4，线性降低 $C_{\text{KV}}$，同步扩大显存容量上限 $B_{\max}$ 与长序列解码速度。 |
| **模型剪枝**（Pruning） | 裁剪神经网络中冗余权重连接或结构通道以缩减有效参数规模。 | • **非结构化与半结构化剪枝**（如 SparseGPT、Wanda）：免重训练剔除低显著度权重，结合 NVIDIA GPU 硬件 $2:4$ 结构化稀疏加速矩阵乘。<br>• **结构化剪枝**：直接削减注意力头数、FFN 中间维或网络层数，在不依赖专用稀疏内核下直接压缩稠密张量维度。 |
| **知识蒸馏**（Knowledge Distillation） | 借助大型教师模型（Teacher）的软概率分布（Logits）、隐藏层表征或合成数据训练紧凑学生模型（Student）。 | • **白盒与黑盒蒸馏**：将千亿模型推理能力迁移至 4B/8B 高并发模型。<br>• **上下文蒸馏**（Context Distillation）：将静态长文档语料离线压缩为极小尺寸的固定 KV Cache（如 [Lecture 16](../lec16-memory/) 的 Cartridges）。 |
| **高效架构设计**（Efficient Architectures） | 重构注意力与前馈网络计算图，从源头消除 $O(S^2)$ 复杂度与冗余 KV 状态。 | • **KV 共享与低秩压缩注意力**：从多头注意力（MHA）演进至多查询注意力（MQA）、分组查询注意力（GQA），再到 DeepSeek 提出的**多头潜在注意力**（MLA，低秩联合投影大幅压缩 $C_{\text{KV}}$），以及滑动窗口与细粒度稀疏注意力（[Lecture 11](../lec11-hybrid-llms/) 的 DeepSeek-V3.2 DSA）。<br>• **线性复杂度与混合架构**：线性注意力与状态空间模型（SSM / Mamba）以恒定尺寸的循环隐状态替代随长度线性膨胀的 KV Cache。<br>• **混合专家模型**（MoE）：通过 Top-$k$ 门控路由在海量总参数中每 Token 仅稀疏激活极小比例专家，大幅降低单步活跃计算量与访存量（[Lecture 12](../lec12-moe-serving/)）。 |
| **动态推理与投机解码**（Dynamic Inference） | 依据输入难易度动态调节单步算力，或打破逐字串行生成依赖。 | • **早退**（Early Exiting）与 **Token 裁剪**：简单样本在浅层提前退出或剪除冗余输入 Token。<br>• **投机解码**（Speculative Decoding，[Lecture 07](../lec07-speculative-decoding/)）：由轻量草稿模型（Draft Model）或局部预测头连续草拟多个候选 Token，交由目标大模型单次前向并行验证并执行数学无损的拒绝采样（Rejection Sampling），将 $B=1$ 的内存受限 GEMV 转化为近似小批 GEMM 验证。 |

### 4.2 算子与硬件协同层（Kernel-Level & Hardware Co-Design）

算子层在不改变模型数学语义的前提下，通过精细控制 GPU 存储层次（HBM $\leftrightarrow$ L2 $\leftrightarrow$ 片上高速 SRAM / TMEM $\leftrightarrow$ 寄存器）与指令流水线，逼近硬件屋脊线：

1. **IO-Aware 注意力算子融合**（[Lecture 10](../lec10-efficient-attention/) 的 FlashAttention 1–4）：利用分块（Tiling）与 Online Softmax，将 $Q K^\top$、Softmax 与 $A V$ 全部约束在片上 SRAM 内流式完成，彻底消灭 $O(S^2)$ 规模中间矩阵往返 HBM 的读写瓶颈；并针对 Hopper 与 Blackwell（`sm_100`）代际间 Tensor Core 算力翻倍而 SMEM 带宽与 SFU（`exp2`）停滞的**硬件非对称缩放**演化出异步流水与软件多阶逼近融合内核。
2. **变长与分页统一注意力内核**（FlashInfer）：原生支持不规则变长序列（Ragged Tensor）与非连续分页 KV 布局（Paged KV），通过 JIT 模板定制与负载均衡调度统一服务 Prefill、Decode 及混合分块批次。
3. **融合反量化与常驻稀疏内核**：针对权重量化模型设计“HBM 读低比特 $\to$ 寄存器实时反量化 $\to$ Tensor Core 乘加”的融合 GEMM 内核；针对 MoE 提出将通信与专家计算合二为一的单常驻内核（如 [Lecture 12](../lec12-moe-serving/) 的 FlashMoE）。
4. **消除 CPU 端软件发射气泡**：利用 **CUDA Graphs**（以及 `torch.compile`）将 Decode 阶段固定形状的数十至上百个细碎算子录制成单一 GPU 执行图一次性下发，彻底消除 Python 解释器与 CUDA Kernel Launch 带来的微秒级主机侧空泡（直接对应 [Milestone 2](../milestone2-paged-kv/)）。

### 4.3 单机引擎与运行时层（Engine-Level Serving）

单机服务引擎的核心任务是在严格显存容量与延迟约束下，最大化单实例（或单机多卡）的统计复用效率：

1. **显存虚拟化与分层 KV 管理**：
   - **PagedAttention**（vLLM，[Lecture 03](../lec03-serving-engines/) 与 [Milestone 2](../milestone2-paged-kv/)）：借鉴操作系统虚拟内存分页机制，将连续逻辑序列切分为固定大小物理块（Page / Block），通过页表按需动态映射非连续显存，彻底消除传统连续预分配导致的内部过度预留与外部碎片，将显存浪费压缩至单页末尾以内，大幅抬高并发上限 $B_{\max}$。
   - **分层上下文缓存与压缩传输**（[Lecture 09](../lec09-context-management/) 的 Strata、CacheGen 与 [Milestone 4](../milestone4-advanced/) Track 1）：打通 GPU HBM $\leftrightarrow$ CPU DRAM $\leftrightarrow$ NVMe SSD 多级存储池，并通过 GPU 辅助高并发细粒度 I/O 或分布感知量化流式加载长上下文 KV，突破单卡显存容量墙。
2. **迭代级调度与 P/D 干扰消除**：
   - **迭代级连续批处理**（Iteration-Level / Continuous Batching，[Lecture 05](../lec05-batching/) 的 Orca 与 [Milestone 1](../milestone1-batching/)）：打破传统请求级静态批处理必须等批内最长请求结束才能接纳新请求的枷锁，在每个单 Token 迭代边界立即回收已完成的请求并动态并入新到达请求。
   - **分块预填充**（Chunked Prefill，[Lecture 06](../lec06-disaggregation/) 的 Sarathi-Serve 与 [Milestone 3](../milestone3-chunked-radix/)）：为避免长 Prompt 的 Prefill 独占 GPU 数百毫秒造成在跑 Decode 请求发生 Generation Stalls，将长 Prefill 切分为固定 Token 预算的微块，并把低算术强度的 Decode Token 搭便车混批进同一前向步中，利用 Prefill 的富余算力“免费”摊销 Decode 权重读取。
3. **前缀缓存复用**（Prefix Caching）：利用基数树（Radix Tree）管理跨请求的共享提示词前缀（如 SGLang 的 RadixAttention，[Lecture 03](../lec03-serving-engines/)、[Lecture 08](../lec08-sglang-guest/) 与 [Milestone 3](../milestone3-chunked-radix/)），在系统提示词、多轮对话、Few-shot 与树状搜索间零拷贝复用已有 KV 页，直接跳过重复 Prefill 计算。

### 4.4 分布式与集群级服务（Distributed & Cluster-Level Serving）

当单卡显存或单机吞吐无法满足超大模型与高并发流量时，优化边界扩展至整个集群拓扑与多租户编排层：

1. **多维并行与运行时动态切换**（[Lecture 02](../lec02-parallelism/) 与 [Lecture 12](../lec12-moe-serving/)）：统筹编排数据并行（DP）、张量并行（TP）、流水线并行（PP）、序列/上下文并行（SP/CP）与专家并行（EP），从 FlexFlow / Alpa 的静态搜索演进到按序列长度与并发负载动态重切分的弹性并行（LoongServe、Arctic Shift Parallelism、Helix Parallelism）。
2. **Prefill-Decode 物理分离**（PD Disaggregation，[Lecture 06](../lec06-disaggregation/) 的 DistServe、Splitwise、NVIDIA Dynamo 与 [Lecture 09](../lec09-context-management/) 的 Mooncake）：将算力密集的 Prefill 与带宽/容量密集的 Decode 部署到物理隔离的独立节点池，允许两类实例各自配置最优并行度与异构硬件，借助 NVLink 或 RDMA（如 NVIDIA NIXL）高速零拷贝传输 KV Cache，彻底根除两阶段相互干扰。
3. **前缀感知路由、Agent 编排、RL 混部与多租户隔离**：在集群网关层引入基于前缀缓存亲和性的分布式路由（Preble）与多模型成本-准确率路由（LLMSELECTOR，[Lecture 14](../lec14-routing-balancing/)）；在应用层把多步 Agent 程序图提升为一等调度对象以消除程序级队头阻塞（Autellix、Parrot，[Lecture 15](../lec15-agentic-workflows/)）；在大规模强化学习中解耦训练与推理引擎并消除长尾 Rollout 气泡（HybridFlow / veRL、RLHFuse，[Lecture 17](../lec17-rl-serving/)）；在集群底层通过 GPU OS 空间切片与显存气球驱动实现强隔离多租户共置（LithOS、Prism，[Lecture 18](../lec18-multitenancy/)）。

### 4.5 全栈优化分类学与 CS349D 课程坐标总表

| 综述分类层级 | 改写的 Roofline 核心变量 | 代表系统与优化原语 | CS349D 讲次与 MiniEngine 对应 |
| :--- | :--- | :--- | :--- |
| **Model-Level**（模型与算法层） | 缩减参数 $P$、压缩 $C_{\text{KV}}$、将 $O(S^2)$ 降至 $O(S \cdot k)$ | FP8/INT4 量化、$2:4$ 剪枝、GQA/MLA、DSA 稀疏注意力、SSM/Mamba、MoE、投机解码、上下文蒸馏 | [L07](../lec07-speculative-decoding/)、[L11](../lec11-hybrid-llms/)、[L12](../lec12-moe-serving/)、[L16](../lec16-memory/)<br>[M4 Track 2](../milestone4-advanced/) |
| **Kernel-Level**（算子与硬件层） | 消除中间激活 HBM 往返，逼近 $\Pi_{\text{peak}}$ 与 $\beta_{\text{HBM}}$ | FlashAttention 1–4、FlashInfer、FlashMoE、融合反量化 GEMM、CUDA Graphs / `torch.compile` | [L10](../lec10-efficient-attention/)、[L12](../lec12-moe-serving/)<br>[M2](../milestone2-paged-kv/) |
| **Engine-Level**（单机引擎层） | 消除显存碎片抬高 $B_{\max}$、跳过重复 Prefill、混批消泡 | Continuous Batching（Orca）、PagedAttention（vLLM）、RadixAttention（SGLang）、Chunked Prefill（Sarathi）、分层 KV（Strata/CacheGen） | [L03](../lec03-serving-engines/)、[L05](../lec05-batching/)、[L08](../lec08-sglang-guest/)、[L09](../lec09-context-management/)<br>[M1](../milestone1-batching/)、[M2](../milestone2-paged-kv/)、[M3](../milestone3-chunked-radix/)、[M4 Track 1](../milestone4-advanced/) |
| **Cluster-Level**（集群与多租户层） | 聚合多卡带宽 $\beta_{\text{HBM}}$、物理隔离 P/D 干扰、集群级亲和调度 | TP/PP/SP/EP（FlexFlow/Alpa/Arctic/Helix）、PD 分离（DistServe/Dynamo/Mooncake）、前缀路由（Preble）、Agent 调度（Autellix）、GPU OS（LithOS/Prism） | [L02](../lec02-parallelism/)、[L06](../lec06-disaggregation/)、[L14](../lec14-routing-balancing/)–[L18](../lec18-multitenancy/)<br>[M1](../milestone1-batching/)、[M4 Track 3](../milestone4-advanced/) |

---

## 5. 选读论文 2 精研：《Clockwork》自底向上的确定性推理服务基线

**核心文献**：Arpan Gujarati, Reza Karimi, Safya Alzayat, Wei Hao, Antoine Kaufmann, Ymir Vigfusson, Jonathan Mace, *Serving DNNs like Clockwork: Performance Predictability from the Bottom Up*, USENIX OSDI 2020.

### 5.1 尾延迟不可预测的底层病因：合并非确定性干扰

在前 LLM 时代，工业界推理集群常需在有限 GPU 资源上同时托管成百上千个判别式或编码器 DNN 模型（图像分类、目标检测、语音/文本编码器），并在高利用率下严守毫秒级 **SLO**（例如 p99 延迟 $\le 100\text{ ms}$）。然而，既有推理系统（如 TensorFlow Serving、Clipper、Nexus）即使在调度层叠加复杂的排队论预测或动态超时控制，仍频繁遭遇严重的尾延迟失控。

Clockwork 团队对整个 GPU 推理软件栈做深度底层剖析后指出：**单次静态计算图推理本质上是一个高度确定的操作，现实中的长尾抖动并非源自模型本身，而是由底层软硬件栈各层叠加的合并非确定性干扰（Coalesced Interference）所引爆**：

1. **硬件并发争抢与缓存驱逐**（Concurrent Execution & Cache Eviction）：同一张 GPU 上多个推理流或模型并发执行时，SM 计算时间片、L2 Cache 容量、显存控制器与 PCIe 总线发生隐式争用，缓存行被频繁驱逐，导致单次前向耗时方差剧烈放大。
2. **动态内存分配与主机垃圾回收抖动**（Dynamic Allocation & GC Jitter）：深度学习框架在执行期按需调用动态显存/内存分配与释放，引发分配器锁竞争、显存碎片整理以及主机运行时（JVM/Python/C++ 分配器）的随机垃圾回收（GC）停顿，轻则数毫秒、重则数十毫秒毛刺。
3. **不可控动态批处理与多级异步队列**（Uncontrolled Batching & Async Queues）：框架与驱动隐藏的异步任务队列、自适应攒批等待窗及 GPU 上下文切换（Context Switching），将等待延迟与执行延迟深度耦合，使上层调度器彻底丧失对“某批任务在某卡上何时结束”的精确预判能力。

### 5.2 核心设计哲学与两级架构：自底向上的确定性

面对底层不可预测性，传统系统的应对思路是在充满随机噪声的 Worker 之上依赖概率统计边界与大量冗余预留（Over-provisioning）勉强兜底。Clockwork 提出了一条截然相反的系统公理：**从最底层彻底消除一切非确定性来源，把整个分布式 GPU 推理集群打造为一台精密咬合、执行时间精确可控至微秒级的发条时钟（Clockwork）**。

```text
================================================================================
Clockwork (OSDI '20) 两级确定性推理服务架构
================================================================================
  [Requests: Model m, Deadline D_r = t_arrival + SLO]
                         │
                         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ 上层：Centralized Controller（全知集中式全局控制器）                     │
  │  • 实时掌握每张 GPU g 的精确队列到期时间戳 t_avail(g) 与驻留热模型集合   │
  │  • 查表获取离线标定的微秒级紧致耗时边界：T_load(m), T_exec(m, b)         │
  │  • 精确准入判定：t_finish(r,g,b) <= D_r ?                                │
  │      ├── 否 ──▶ Proactive Early Rejection（入队前直接拒收，防违约污染）  │
  │      └── 是 ──▶ 选择热卡优先/最优批合并方案，下发带时间窗的原子命令      │
  └──────────────────────────────────────────────────────────────────────────┘
                         │  (Strict Serial Atomic Command Queue)
                         ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ 底层：Deterministic Worker（无抢占、静态隔离 GPU 执行节点）              │
  │  [Static Pinned Host Memory] ═══(Zero malloc / Zero GC)═══▶ [Static VRAM]│
  │  • 原子命令集：LoadWeights / EvictWeights / Infer (H2D + Kernel + D2H)   │
  │  • 单张 GPU 同一时刻仅独占串行执行 1 条原子命令，严禁并发流竞争 SM/L2    │
  │  • 执行时间抖动收敛至微秒级（相对误差 < 1%–2%），无跨请求持久状态        │
  └──────────────────────────────────────────────────────────────────────────┘
```

#### （1）底层：确定性 Worker 执行层（Deterministic Workers）

Clockwork 在每台 GPU Worker 节点上强制建立三条**确定性执行不变量**：

- **无抢占的独占式串行执行**（Preemption-Free Isolated Execution）：每张 GPU 仅按严格串行队列逐条执行来自控制器的原子命令——核心包括 `LoadWeights`（将模型权重从主机内存经 PCIe 拷入 GPU）、`EvictWeights`、`Infer`（封装输入 H2D 拷贝、固定计算图执行与输出 D2H 拷贝）及对应缓存管理操作。**严禁多个模型或请求在同一 GPU 上并发竞争 SM、L2 Cache 与显存带宽**，彻底消除并发缓存驱逐与驱动上下文切换。
- **全静态预分配内存池**（Static Pre-Allocated Memory）：Worker 在启动初始化阶段一次性划定全部主机锁页内存（Pinned Host Memory）与 GPU 显存，预分配固定尺寸的模型权重缓存槽（Cache Slots）及输入输出与中间激活缓冲区。在线推理全链路**零动态 `malloc/free`、零运行时 GC**。
- **可复现的微秒级执行时间画像**（Microsecond-Level Timing Profiles）：消除一切系统抖动源后，Clockwork 实测证实，对于任意模型 $m$ 与批大小 $b$，其在特定型号 GPU 上的执行时间 $T_{\text{exec}}(m, b)$ 与权重加载耗时 $T_{\text{load}}(m)$ 几乎完全确定——**执行时间抖动收敛至微秒级（相对误差普遍低于 $1\%$–$2\%$）**。模型部署前仅需离线标定各 `(Model, BatchSize)` 组合的紧致时间上界即可。

#### （2）上层：集中式全局控制器（Centralized Controller）

当底层 Worker 的每一步耗时均精确已知且零并发干扰时，全局调度问题便从随机排队估算坍缩为**精确的确定性时间轴编排**：

- **全知全局时间轴跟踪**：单一集中式控制器实时掌握集群内每一张 GPU $g$ 的精确状态——包括当前显存中驻留的热模型集合，以及该 GPU 已排期任务队列全部执行完毕的精确未来时间戳 $t_{\text{avail}}(g)$。
- **精确 SLO 准入控制与批合并**：当携带截止期限 $D_r = t_{\text{arrival}}(r) + \text{SLO}_r$ 的请求 $r$（目标模型 $m$）到达时，控制器在全局视图中枚举将其分配到候选 GPU $g$（复用热权重或从主机内存加载冷权重）并合并成批大小 $b$ 的精确预计完成时间：
  $$t_{\text{finish}}(r, g, b) = \max\!\bigl(t_{\text{now}},\, t_{\text{avail}}(g)\bigr) + T_{\text{load\_if\_cold}}(m, g) + T_{\text{exec}}(m, b)$$
  控制器在满足 $t_{\text{finish}}(r, g, b) \le D_r$ 的所有可行方案中，优先复用已缓存模型的热 GPU 并尽可能合并批量以提升效率，同时在向 Worker 下发命令时附带精确的**最早/最晚允许执行时间窗**。
- **主动早拒绝**（Proactive Early Rejection）：如果在当前负载下集群中没有任何 GPU 能在 $D_r$ 前完成请求 $r$，控制器在请求进入任何 GPU 队列之前即**主动拒绝**（Reject）。这一机制如同防火墙：防止已经注定违约的请求空耗宝贵的 GPU 时间片，避免拖垮队列中所有已承诺的正常请求。
- **高密度多模型整合**（High-Density Consolidation）：依托主机 DRAM $\leftrightarrow$ GPU HBM 的确定性按需权重换入换出与微秒级时间编排，Clockwork 能够在共享 GPU 集群上高密度托管**数千个独立 DNN 模型**（总权重远超集群 HBM 总容量），并在高负载下达成 $99.999\%$ 量级的极高 SLO 满足率。

### 5.3 范式断代：Clockwork 为何无法直接照搬到 LLM，又留下了哪些基因？

将 Clockwork 的**确定性优先**（Determinism-First）架构与现代 LLM 引擎的**动态统计复用**（Dynamic Statistical Multiplexing）架构逐维对照，可以清晰看见 AI 推理系统在 2020 年代经历的范式跃迁：

| 对比维度 | Clockwork（OSDI '20，静态 DNN 时代） | 现代 LLM 推理系统（2022–2026，自回归时代） |
| :--- | :--- | :--- |
| **计算图与执行步数** | 单次前向传播（1-shot），计算耗时由 `(Model, BatchSize)` 静态唯一确定。 | 双阶段异构（1 次 Prefill + $L_{\text{out}}$ 次串行 Decode），总步数由运行期采样动态决定，事前未知。 |
| **状态与显存模型** | 请求间**完全无状态**；启动时静态预分配权重槽与激活缓冲，运行期零动态分配。 | **强有状态**：每个活跃请求长期持有并逐 Token 膨胀 KV Cache，单请求显存跨度达 $100\times$ 以上，必须依赖 PagedAttention 虚拟分页。 |
| **核心尾延迟干扰源** | 并发流争用 SM/L2 Cache、动态内存分配与主机 GC 停顿、驱动上下文切换。 | 队头阻塞（HoL Blocking）、长 Prefill 阻塞在跑 Decode 引发的 Generation Stalls，以及 KV 满载触发的抢占重算（Retraction）。 |
| **SLO 保障核心手段** | 自底向上消除软硬件方差 $\to$ 集中式确定性时间轴准入控制与主动早拒绝。 | 迭代级连续批处理（Orca）、PD 物理分离（DistServe/Dynamo）、Chunked Prefill（Sarathi）、预测式早期拒收（Mooncake）与硬件 TPC 隔离（LithOS）。 |

**三条结构性断层**决定了 Clockwork 无法原样套用于自回归 LLM：
1. **输出步数不可预知**：Decode 步数 $L_{\text{out}}$ 是依赖每步采样概率的随机变量，无法在请求到达时刻给出误差小于 $1\%$ 的总完成时间 $T_{\text{exec}}(m, b)$；
2. **有状态且大幅膨胀的 KV Cache**：静态固定槽位无法在兼顾高利用率的同时服务长度横跨 $100$ 至 $100{,}000$ tokens 的异构上下文；
3. **串行独占摧毁 Decode 利用率**：Clockwork 禁止单卡并发以消除干扰，但 LLM 的 Decode 阶段单请求算术强度仅约 $1\text{ FLOP/Byte}$，若不采用动态迭代级批处理，Tensor Core 利用率将长期停留在 $1\%$ 以下。

然而，Clockwork 确立的核心系统公理——**底层隔离与方差消除是上层 SLO 可预测性的前提**——在现代 LLM 推理基础设施中不断以新形态重现：
- **[Lecture 06](../lec06-disaggregation/) 的 DistServe 与 Splitwise** 将 Prefill 与 Decode 物理分离到不同 GPU 池，消除两阶段混跑引发的延迟抖动，重建各自可预测的延迟分布；
- **[Lecture 09](../lec09-context-management/) 的 Mooncake** 直接继承 Clockwork 的**主动早拒绝**机制，结合队列负载与前缀缓存命中预测，在系统过载时提前拒收注定违约 TTFT/TPOT SLO 的请求；
- **[Lecture 18](../lec18-multitenancy/) 的 LithOS** 则下沉至 GPU 硬件调度最底层，通过内核原子化切分（Kernel Atomizer）与 TPC 空间窃取调度，在多租户 LLM 混部场景中重新夺回微秒级尾延迟确定性。

---

## 6. 本讲核心工程推演与定量核算

以下两项定量推演将本讲的 Roofline 方程、SLO 临界批大小公式与 `CS349D-miniengine` 默认压测负载直接串联，作为进入后续讲次的量化标尺。

{% details 推演 1：Llama-3 70B（4×H100 TP=4）的显存容量墙 vs 带宽墙临界判定 %}

**问题设定**：在 **4 张 NVIDIA H100 SXM5（每卡 80 GiB HBM3）** 上以张量并行 $\text{TP} = 4$ 部署 BF16 精度的 Llama-3 70B（参数量 $P = 70 \times 10^9$，全模型权重 $2P \approx 140\text{ GiB}$，每卡驻留 $35\text{ GiB}$；$n_{\text{layers}} = 80,\, d_{\text{attn}} = d_{\text{model}} = 8{,}192,\, C_{\text{KV}} = 320\text{ KiB/token}$）。假设每卡预留 $10\text{ GiB}$ 给前向激活、CUDA Graphs 与运行时缓冲，则 4 卡可用于存储 KV Cache 的总显存预算为 $M_{\text{KV}} = 4 \times (80 - 35 - 10) = 140\text{ GiB}$。已知单卡屋脊点 $I^* = 295.2\text{ FLOPs/Byte}$，4 卡聚合带宽 $\beta_{\text{total}} = 4 \times 3.35 = 13.4\text{ TB/s}$（暂忽略 TP 通信延迟以求硬件理论上限）。

1. 分别计算平均上下文长度 $S = 1\text{K}$（$1{,}024$ tokens）与 $S = 32\text{K}$（$32{,}768$ tokens）下的显存容量最大批大小 $B_{\max}$；
2. 计算两种场景在 $B = B_{\max}$ 时的 Decode 算术强度 $I_{\text{decode}}(B_{\max}, S)$ 与理论 MFU 上限；
3. 在 $S = 1\text{K}$ 下，分别求解 $\text{SLO}_{\text{TPOT}} = 25\text{ ms}$ 与 $15\text{ ms}$ 时的临界批大小 $B_{\text{SLO}}$，判定瓶颈归属。

**完整推导**：

1. **显存容量上限 $B_{\max}$**：
   - 当 $S = 1{,}024$ tokens 时，单请求 KV 占用为 $1{,}024 \times 320\text{ KiB} = 320\text{ MiB} = 0.3125\text{ GiB}$，故：
     $$B_{\max}(1\text{K}) = \left\lfloor \frac{140\text{ GiB}}{0.3125\text{ GiB}} \right\rfloor = 448$$
   - 当 $S = 32{,}768$ tokens 时，单请求 KV 占用扩大 $32\times$ 至 $10\text{ GiB}$，故：
     $$B_{\max}(32\text{K}) = \left\lfloor \frac{140\text{ GiB}}{10\text{ GiB}} \right\rfloor = 14$$

2. **对应 Decode 算术强度与理论 MFU 上限**：
   在 $B = B_{\max}$ 时，KV Cache 恰好占满 $140\text{ GiB}$，与权重体积 $140\text{ GiB}$ 相等，单步总 HBM 读取量均为 $280\text{ GiB} = 280 \times 1024^3\text{ B} \approx 3.006 \times 10^{11}\text{ B}$。注意注意力项系数为 $4 n_{\text{layers}} d_{\text{attn}} = 4 \times 80 \times 8{,}192 = 2{,}621{,}440$：
   - **$S = 1\text{K},\, B_{\max} = 448$**：
     - 线性层 FLOPs $= 2 \times 70 \times 10^9 \times 448 = 6.272 \times 10^{13}$；
     - 注意力 FLOPs $= 2{,}621{,}440 \times 448 \times 1{,}024 \approx 1.203 \times 10^{12}$（占线性层不到 $2\%$）；
     - 算术强度与理论 MFU 上限：
       $$I_{\text{decode}}(448, 1\text{K}) = \frac{6.392 \times 10^{13}}{3.006 \times 10^{11}} \approx 212.6\text{ FLOPs/Byte}, \qquad \text{MFU}_{\max} = \frac{212.6}{295.2} \approx 72.0\%$$
   - **$S = 32\text{K},\, B_{\max} = 14$**：
     - 线性层 FLOPs $= 2 \times 70 \times 10^9 \times 14 = 1.960 \times 10^{12}$；
     - 注意力 FLOPs $= 2{,}621{,}440 \times 14 \times 32{,}768 \approx 1.203 \times 10^{12}$（已升至线性层的 $61.4\%$）；
     - 算术强度与理论 MFU 上限：
       $$I_{\text{decode}}(14, 32\text{K}) = \frac{3.163 \times 10^{12}}{3.006 \times 10^{11}} \approx 10.5\text{ FLOPs/Byte}, \qquad \text{MFU}_{\max} = \frac{10.5}{295.2} \approx 3.56\%$$
     即便不计显存上限令 $B \to \infty$，在 $32\text{K}$ 上下文下的渐近算术强度天花板仍仅为 $\frac{1.4 \times 10^{11} + 8.59 \times 10^{10}}{10 \times 1024^3} \approx 21.0\text{ FLOPs/Byte}$（不足屋脊点的 $7.2\%$）。

3. **SLO 约束临界批大小 $B_{\text{SLO}}$（$S = 1\text{K}$）**：
   - 当 $\text{SLO}_{\text{TPOT}} = 25\text{ ms}$ 时，4 卡在 $0.025\text{ s}$ 内最多搬运 $13.4\text{ TB/s} \times 0.025\text{ s} = 335\text{ GB} \approx 312.0\text{ GiB}$，扣除权重 $140\text{ GiB}$ 余 $172.0\text{ GiB}$ 给 KV Cache，得：
     $$B_{\text{SLO}}(25\text{ ms}) = \left\lfloor \frac{172.0\text{ GiB}}{0.3125\text{ GiB}} \right\rfloor = 550 > B_{\max}(448)$$
     此时系统**先撞上显存容量墙**，优化优先级应为 PagedAttention、KV 量化或 MLA/GQA 压缩。
   - 当 $\text{SLO}_{\text{TPOT}}$ 收紧至 $15\text{ ms}$ 时，单步带宽预算降为 $13.4 \times 0.015 = 201\text{ GB} \approx 187.2\text{ GiB}$，扣权重仅余 $47.2\text{ GiB}$，得：
     $$B_{\text{SLO}}(15\text{ ms}) = \left\lfloor \frac{47.2\text{ GiB}}{0.3125\text{ GiB}} \right\rfloor = 151 < B_{\max}(448)$$
     此时系统**先撞上 HBM 带宽墙**，必须依靠 FP8/INT4 权重量化、投机解码或扩大 TP/PD 分离来突破单步延迟上限。

{% enddetails %}

{% details 推演 2：MiniEngine 默认变长负载（`--randomness 0.5`）下静态批处理的顺序统计量气泡 %}

**问题设定**：在 `CS349D-miniengine` 的默认基准命令 `python -m benchmark.bench_serving --input-len 1024 --output-len 512 --randomness 0.5` 中，请求输出长度满足 $L_i \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}[256, 512]$。假设采用传统**请求级静态批处理**（批大小 $B = 16$），整批必须等待批内最长请求输出 `EOS` 后才能统一退出并接纳下一批。推导该策略下的平均计算与显存滞留气泡比例（Bubble Ratio），并说明其对 p99 TTFT 的破坏机理。

**完整推导**：

设 $a = 256,\, b = 512$，批内 $B$ 个独立请求中最后完成的步数为最大值顺序统计量 $L_{\max} = \max_{1 \le i \le B} L_i$。对于连续均匀分布 $U[a, b]$，令 $X_i = (L_i - a)/(b - a) \sim U[0, 1]$，则 $F_{\max}(x) = x^B$，其概率密度为 $f_{\max}(x) = B x^{B-1}$，因此期望为：

$$\mathbb{E}[L_{\max}] = a + (b - a)\int_0^1 B x^B\,\mathrm{d}x = a + (b - a)\frac{B}{B + 1}$$

代入 $a = 256,\, b = 512,\, B = 16$：

$$\mathbb{E}[L_{\max}] = 256 + 256 \times \frac{16}{17} \approx 256 + 240.94 = 496.94\text{ 步}$$

而单请求实际有效解码步数均值仅为 $\mathbb{E}[L_i] = \frac{256 + 512}{2} = 384\text{ 步}$。于是，用于空转陪跑已完成请求的**平均槽位与算力浪费比例**为：

$$\eta_{\text{waste}} = 1 - \frac{\mathbb{E}[L_i]}{\mathbb{E}[L_{\max}]} = 1 - \frac{384}{496.94} \approx 22.7\%$$

在更贴近真实分布的 `--randomness 0.0`（$U[1, 512]$）场景下，$\mathbb{E}[L_{\max}] \approx 482$ 步而 $\mathbb{E}[L_i] = 256.5$ 步，气泡比例会直接飙升至 **$46.8\%$**。与此同时，长达近 500 步的整批锁定使新到达的请求无法插队，触发严重的**队头阻塞**（Head-of-Line Blocking），导致 **p99 TTFT** 剧烈恶化——这正是 [Lecture 05](../lec05-batching/)（Orca）与 [Milestone 1](../milestone1-batching/) 引入迭代级连续批处理的直接动机。

{% enddetails %}

<div class="takeaway" markdown="1">
<strong>本章要点</strong>：AI 推理基础设施的全部复杂性，源于自回归生成同时瓦解了前 LLM 确定性服务（Clockwork）的两项基石——**步数静态确定性**与**请求无状态性**。借助 **Keshav 三遍法**穿透论文包装直抵物理约束，并以 **Roofline 算术强度与 Goodput 方程**统摄模型、内核、引擎与集群四层技术栈，即可在后续讲次中精确定位每一项系统创新所击穿的硬件瓶颈。下一章 [Lecture 02：分布式推理并行](../lec02-parallelism/) 将把单卡 Roofline 扩展至多卡互联拓扑，系统推导 TP、PP、SP 与运行时动态并行切换的延迟-吞吐帕累托前沿。
</div>
