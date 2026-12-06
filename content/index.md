**Stanford CS349D（Spring 2026）：AI Inference Infrastructure（AI 推理基础设施）** 是斯坦福大学开设的研究生级前沿系统研讨与工程实战课程。随着大语言模型（LLM）与 Agentic AI 技术的快速普及，**高效、低延迟且具成本效益的大规模推理服务（AI Inference at Scale）** 已成为 AI 基础设施领域最核心的技术挑战。本课程围绕生产级 LLM 推理系统背后的核心算法、硬件架构协同设计与工程决策展开，通过 **19 讲（共 48 篇前沿论文研讨、特邀报告与作业辅导）** 与 **CS349D-MiniEngine 四大递增式实战里程碑**，系统打通从单卡算子内核到千卡集群调度的完整知识谱系。

> **独立分章导览**：本课程总览页集中呈现课程理念、教学安排、全 19 讲 48 篇论文日程索引、MiniEngine 系统架构及 Roofline 第一性原理参考公式。各讲论文精研与实验指导均已独立成页——例如 Lecture 1 必选读论文（*How to Read a Paper*、*Efficient LLM Serving Survey*、*Clockwork*）的完整精讲位于 [Lecture 1：AI 推理基础设施导论、系统综述与 Clockwork](lec01-introduction/)（[交互精学版](guide/lec01-introduction/)）。

---

## 课程基本情况与教学团队（Course Staff & Logistics）

本课程以研究型研讨课（Research Seminar）结合从零构建推理服务引擎（Mini Serving Engine）的形式开展，不设传统纸质教材，所有核心内容依托一线系统顶会论文（OSDI、SOSP、NSDI、ASPLOS、MLSys、ICML、NeurIPS 等）与开源工程代码库推进。

### 教学团队（Course Staff）

| 角色 | 姓名 | 个人主页 | 答疑时间（Office Hours）与地点 |
| :--- | :--- | :--- | :--- |
| **主讲教师（Instructor）** | **Christos Kozyrakis** | [web.stanford.edu/~kozyraki](https://web.stanford.edu/~kozyraki/) | 周一（Mon）4:30 PM – 5:30 PM · Gates Hall 444 |
| **助教（Teaching Assistant）** | **Zhiqiang Xie** | [zhiqiangxie.com](https://zhiqiangxie.com/) | 周三（Wed）3:00 PM – 4:00 PM · Gates 418 |
| **助教（Teaching Assistant）** | **Swapnil Gandhi** | [swapnilgandhi.com](https://swapnilgandhi.com/) | 周五（Fri）2:00 PM – 3:00 PM · Gates 418 |

### 课堂时间与地点（Logistics）

- **授课时间（Lectures）**：每周一、周三（Mon/Wed）**1:30 PM – 2:50 PM**
- **上课地点（Location）**：Stanford **[Building 160, Room 124 (160-124)](https://campus-map.stanford.edu/?srch=160-124#)**
- **开课学期**：Stanford Spring 2026（2026 年 3 月 30 日 – 2026 年 6 月 3 日，共 10 周）

---

## 研讨课组织形式与评分标准（Lectures & Grading）

根据课程官方大纲，CS349D 的课堂教学与考核方式旨在培养学生对前沿系统论文的批判性审视能力与端到端系统构建能力：

- **课前论文精读与摘要提交**：绝大多数讲次用于必读论文（Required Readings）的课堂深度研讨。所有学生须在每节课前完成论文阅读，并在 **Gradescope** 提交一篇简短的论文摘要（Paper Summary）。
- **轮值领读与课堂笔记机制**：每讲指派 **2 名学生**作为主讲人，负责系统性引入当讲论文并主持课堂技术讨论（Introduce the papers and manage the discussion）；另指派 **2 名学生**担任记录员，负责整理高质量的课堂技术笔记（Keep notes）。
- **工业界特邀讲座（Guest Lectures）**：课程期间穿插来自一线 AI 基础设施工业界专家的专题报告（如第 8 讲邀请 RadixArk 创始人 **Ying Sheng** 分享 SGLang 工业级演进架构）。
- **暂定评分构成（Tentative Grading Breakdown）**：
  - **工程作业（Coursework / MiniEngine 里程碑）**：**50%**
  - **领读一讲论文（Leading a lecture）**：**25%**
  - **课堂参与与讨论（In-class participation）**：**25%**

---

## Spring 2026 完整课程日程、48 篇论文与全站章节索引

下表完整收录 Stanford CS349D Spring 2026 官方日程（`schedule.js`）中的 **19 讲全部安排**（含 5 月 25 日 Memorial Day 停课日）、**29 篇必读论文（Required）**、**19 篇选读论文（Optional）**、**4 大 MiniEngine 里程碑截止时间**，以及全站 **20 个独立章节**的完整精译版与交互精学版直达链接。

| 讲次与日期 | 课程主题（Topic） | 必读论文（Required, 29 篇）与选读论文（Optional, 19 篇） | 作业截止（Deadlines） | 本站独立章节（精译版 / 精学版） |
| :--- | :--- | :--- | :--- | :--- |
| **L01** · Mon Mar 30 | **Introduction**（推理导论与论文阅读法） | **必读**：[How to Read a Paper](https://dl.acm.org/doi/10.1145/1273445.1273458)<br>**选读**：[Efficient LLM Serving Survey](https://dl.acm.org/doi/full/10.1145/3754448), [Clockwork](https://www.usenix.org/conference/osdi20/presentation/gujarati) | — | [L01 精译版](lec01-introduction/) · [L01 精学版](guide/lec01-introduction/) |
| **L02** · Wed Apr 1 | **Parallelism**（分布式推理并行） | **必读**：[FlexFlow](https://arxiv.org/abs/1807.05358), [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)<br>**选读**：[LoongServe](https://dl.acm.org/doi/10.1145/3694715.3695948), [Alpa](https://arxiv.org/pdf/2201.12023), [Arctic](https://arxiv.org/abs/2507.11830) | — | [L02 精译版](lec02-parallelism/) · [L02 精学版](guide/lec02-parallelism/) |
| **L03** · Mon Apr 6 | **Serving Engines**（现代推理服务引擎） | **必读**：[PagedAttention](https://arxiv.org/abs/2309.06180), [SGLang](https://arxiv.org/abs/2312.07104) | — | [L03 精译版](lec03-serving-engines/) · [L03 精学版](guide/lec03-serving-engines/) |
| **L04** · Wed Apr 8 | **Programming Assignment Meeting 1**（工程作业辅导课 1） | — | — | [M1 精译版](milestone1-batching/) · [M1 精学版](guide/milestone1-batching/) |
| **L05** · Mon Apr 13 | **Batching**（批处理与迭代级调度） | **必读**：[Orca](https://www.usenix.org/conference/osdi22/presentation/yu), [Clipper](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw) | — | [L05 精译版](lec05-batching/) · [L05 精学版](guide/lec05-batching/) |
| **L06** · Wed Apr 15 | **Disaggregation**（Prefill-Decode 分离与混批） | **必读**：[DistServe](https://arxiv.org/abs/2401.09670), [Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/)<br>**选读**：[SplitWise](https://arxiv.org/abs/2311.18677), [SarathiServe](https://www.usenix.org/conference/osdi24/presentation/agrawal) | — | [L06 精译版](lec06-disaggregation/) · [L06 精学版](guide/lec06-disaggregation/) |
| **L07** · Mon Apr 20 | **Speculative Decoding**（投机解码） | **必读**：[Speculative Decoding](https://arxiv.org/abs/2211.17192), [SpecInfer](https://arxiv.org/abs/2305.09781) | **Milestone 1 due** | [L07 精译版](lec07-speculative-decoding/) · [L07 精学版](guide/lec07-speculative-decoding/)<br>[M1 源码与连续批处理](milestone1-batching/) |
| **L08** · Wed Apr 22 | **Guest Lecture: SGLang**（Ying Sheng, founder of RadixArk） | *工业界特邀讲座（无课前必读论文）* | — | [L08 精译版](lec08-sglang-guest/) · [L08 精学版](guide/lec08-sglang-guest/) |
| **L09** · Mon Apr 27 | **Context Management**（长上下文 KV 缓存管理） | **必读**：[MoonCake](https://arxiv.org/abs/2407.00079), [CacheGen](https://arxiv.org/abs/2310.07240)<br>**选读**：[Strata](https://arxiv.org/abs/2508.18572) | — | [L09 精译版](lec09-context-management/) · [L09 精学版](guide/lec09-context-management/) |
| **L10** · Wed Apr 29 | **Efficient Attention**（高效注意力内核） | **必读**：[FlashAttention](https://arxiv.org/abs/2205.14135), [FlashInfer](https://arxiv.org/abs/2501.01005)<br>**选读**：[FA3](https://arxiv.org/abs/2407.08608), [FA4](https://arxiv.org/abs/2603.05451) | — | [L10 精译版](lec10-efficient-attention/) · [L10 精学版](guide/lec10-efficient-attention/) |
| **L11** · Mon May 4 | **Hybrid LLMs**（混合架构与稀疏注意力） | **必读**：[Marconi](https://mlsys.org/virtual/2025/poster/3260), [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)<br>**选读**：[Mamba](https://arxiv.org/abs/2312.00752) | **Milestone 2 due** | [L11 精译版](lec11-hybrid-llms/) · [L11 精学版](guide/lec11-hybrid-llms/)<br>[M2 Paged KV 与 CUDA Graph](milestone2-paged-kv/) · [M2 精学版](guide/milestone2-paged-kv/) |
| **L12** · Wed May 6 | **Mixture of Experts**（大规模 MoE 推理） | **必读**：[MegaScale-Infer](https://arxiv.org/abs/2504.02263), [Helix Parallelism](https://arxiv.org/abs/2507.07120)<br>**选读**：[Original MoE paper](https://arxiv.org/abs/1701.06538), [FlashMoE](https://arxiv.org/abs/2506.04667) | — | [L12 精译版](lec12-moe-serving/) · [L12 精学版](guide/lec12-moe-serving/) |
| **L13** · Mon May 11 | **Programming Assignment Meeting 2**（工程作业辅导课 2） | — | — | [M3 精译版](milestone3-chunked-radix/) · [M3 精学版](guide/milestone3-chunked-radix/) |
| **L14** · Wed May 13 | **Load Balancing & Routing**（前缀感知路由与负载均衡） | **必读**：[Preble](https://arxiv.org/abs/2407.00023), [LLMSELECTOR](https://arxiv.org/abs/2502.14815) | — | [L14 精译版](lec14-routing-balancing/) · [L14 精学版](guide/lec14-routing-balancing/) |
| **L15** · Mon May 18 | **Agentic Workflows**（Agentic 工作流编排与调度） | **必读**：[Autellix](https://arxiv.org/abs/2502.13965), [Parrot](https://arxiv.org/abs/2405.19888)<br>**选读**：[MetaGPT](https://arxiv.org/abs/2308.00352), [DSPy](https://arxiv.org/abs/2310.03714) | **Milestone 3 due** | [L15 精译版](lec15-agentic-workflows/) · [L15 精学版](guide/lec15-agentic-workflows/)<br>[M3 Chunked & Radix](milestone3-chunked-radix/) · [M3 精学版](guide/milestone3-chunked-radix/) |
| **L16** · Wed May 20 | **Memory**（Agent 长期记忆与上下文压缩） | **必读**：[Cartridges](https://arxiv.org/abs/2506.06266), [mem0](https://arxiv.org/abs/2504.19413)<br>**选读**：[MemGPT](https://arxiv.org/abs/2310.08560), [Agentic Context Engineering](https://arxiv.org/abs/2510.04618) | — | [L16 精译版](lec16-memory/) · [L16 精学版](guide/lec16-memory/) |
| *—* · Mon May 25 | *Memorial Day — No Class*（美国阵亡将士纪念日停课） | — | — | — |
| **L17** · Wed May 27 | **Reinforcement Learning**（大规模 RL 推理底座） | **必读**：[HybridFlow](https://arxiv.org/abs/2409.19256), [RLHFuse](https://arxiv.org/abs/2409.13221)<br>**选读**：[DeepSeek R1 Technical Report](https://arxiv.org/abs/2501.12948) | — | [L17 精译版](lec17-rl-serving/) · [L17 精学版](guide/lec17-rl-serving/) |
| **L18** · Mon Jun 1 | **Multi-tenancy**（GPU 多租户与资源隔离） | **必读**：[LithOS](https://arxiv.org/abs/2504.15465), [Prism](https://arxiv.org/abs/2505.04021)<br>**选读**：[Fork in the Road](https://www.usenix.org/conference/osdi25/presentation/chai-xiaohu) | **Milestone 4 due** | [L18 精译版](lec18-multitenancy/) · [L18 精学版](guide/lec18-multitenancy/)<br>[M4 高阶三选一](milestone4-advanced/) · [M4 精学版](guide/milestone4-advanced/) |
| **L19** · Wed Jun 3 | **Project Presentations**（期末项目展示与答辩） | *学生 M4 高阶特性与自主提案成果展示* | — | [M4 & L19 精译版](milestone4-advanced/) · [M4 & L19 精学版](guide/milestone4-advanced/) |

> **阅读提示**：课程官网脚注注明“Readings may be updated closer to each class date”。上表完整保留了 Spring 2026 最终锁定的全部 19 讲 48 篇论文链接；其中 L04 与 L13 两次编程作业辅导课（Programming Assignment Meetings）及 L19 期末展示分别并入对应的 MiniEngine 里程碑实战章节深入展开。

---

## Coursework：CS349D-MiniEngine 实战体系与四大里程碑

课程实战项目旨在让学生在全面了解 LLM 服务系统原理的同时，亲手从零打磨一个现代推理引擎。课程提供官方基准代码库 **[CS349D-miniengine](https://github.com/stanford-mast/CS349D-miniengine)**（受 [mini-sglang](https://github.com/sgl-project/mini-sglang) 启发），包含起始代码框架、基准测试脚本与共享 GCP GPU 运行环境。学生在 4 个里程碑中基于同一份引擎代码库持续叠加新特性——**所有后续里程碑必须与前置特性保持全量兼容（All features must remain compatible）**，因此工程复杂度随进度逐步升级。

### 官方四大里程碑（Milestones）与专项会议

课程主页初步规划了 4 个演进方向（并行加速、连续批处理与 PagedAttention、上下文缓存与分块预填充、以及投机解码/分层缓存/PD 分离或自主提案），Spring 2026 实际发布的 `CS349D-miniengine` 里程碑任务及配套辅导安排如下：

1. **Milestone 1（L04 PA Meeting 1 辅导 · L07 Apr 20 截止）** — [源码底座与连续批处理](milestone1-batching/)（[精学版](guide/milestone1-batching/)）
   - 完成 GCP L4 GPU VM 环境搭建、`miniengine/` 全模块源码导读，将单请求阻塞式 `baseline` 模式升级为支持多并发请求的 `batched` Padded Continuous Batching 调度与批处理解码。
   - **L04（Programming Assignment Meeting 1）**：重点对齐 MiniEngine 架构边界、OpenAI 流式异步队列语义，以及 `bench_serving.py` / `bench_accuracy.py` 双轨评测流。
2. **Milestone 2（L11 May 4 截止）** — [预分配 Paged KV 池、PagedAttention 与编译加速](milestone2-paged-kv/)（[精学版](guide/milestone2-paged-kv/)）
   - 实现静态显存池 `kv_memory_pool.py`（页大小可配的 Page-Major 布局 `(num_pages, page_size, num_kv_heads, head_dim)` 与 Page 0 Scratch Sink）、Packed Varlen Prefill 与 PagedAttention 解码，并集成 `torch.compile` 与 Extra-credit CUDA Graphs 消除 Python/Kernel 启动开销。
3. **Milestone 3（L13 PA Meeting 2 辅导 · L15 May 18 截止）** — [分块预填充、Radix 缓存与 Retraction](milestone3-chunked-radix/)（[精学版](guide/milestone3-chunked-radix/)）
   - 实现 `--prefill-chunk-size` 分块预填充以压制激活显存峰值并消除 Prefill 对 Decode 的延迟尖峰；实现基于基数树（Radix Tree）与 LRU 淘汰的前缀复用缓存 `radix_cache.py`；并实现 Decode OOM 抢占恢复（Retraction）机制保证高并发稳定性。
   - **L13（Programming Assignment Meeting 2）**：深入剖析 Chunked Prefill 混合批调度边界、Radix 页所有权与引用计数陷阱，以及 `bench_cache.py` 多轮对话/共享前缀命中率调优。
4. **Milestone 4（L18 Jun 1 截止 · L19 Jun 3 展示）** — [高阶三选一与 L19 期末展示](milestone4-advanced/)（[精学版](guide/milestone4-advanced/)）
   - 三选一开放式高阶特性挑战：**Track 1** GPU+CPU 分层 KV 缓存（HiCache）；**Track 2** 基于 Qwen3-0.6B 或 EAGLE-3 的投机解码（Speculative Decoding）；**Track 3** 学生自主提案（如 PD 分离、量化 KV 等研究课题）。
   - **L19（Project Presentations）**：全班现场汇报 Milestone 4 系统设计、精度回归结果（MMLU/GSM8K）与生产级负载性能消融曲线。

### MiniEngine 端到端数据流与完整源码架构表

MiniEngine 默认以 `Qwen/Qwen3-4B-Instruct-2507`（或 `Qwen/Qwen3-8B`）为目标模型，对外提供与 OpenAI `/v1/chat/completions` 兼容的 SSE 流式接口，核心执行链路如下：

```text
Client (curl / benchmark) ──▶ FastAPI HTTP Server (server.py)
                                       │
                                       ▼
                              Scheduler Thread (scheduler.py)  ◀── 核心优化靶点
                                       │
                                       ▼
                Engine (engine.py) ──▶ Qwen3 Model (model.py) + Sampler (sampler.py)
                       │
                       ├──▶ KVMemoryPool (kv_memory_pool.py, M2+)
                       └──▶ RadixCache   (radix_cache.py, M3+)
```

| 模块 / 文件路径 | 核心职责与工程定位 | 对应里程碑 |
| :--- | :--- | :--- |
| `miniengine/__main__.py` | CLI 入口，解析 `--model`、`--mode`（`baseline` / `batched` / `paged`）、`--mem-fraction-static`、`--page-size`、`--torch-compile`、`--cuda-graph` 等运行参数并启动服务 | 全里程碑 |
| `miniengine/core.py` | 定义贯穿全系统的核心数据结构：`RequestStatus`（`WAITING`/`RUNNING`/`FINISHED`）、`SamplingParams`、`Request` 与流式交付单元 `TokenOutput` | M1+ |
| `miniengine/model.py` | 纯 PyTorch 手写裸金属 Qwen3 模型（36 层 TransformerBlock、RMSNorm、GQA + QK-Norm + RoPE、SwiGLU MLP 与 tied LM Head），直接通过 `load_state_dict()` 加载 HuggingFace Safetensors 权重 | M1+ |
| `miniengine/engine.py` | 封装 `CausalLM` 的黑盒执行层：负责模型加载、Chat-Template 分词/解码、Prefill/Decode 前向调度（含 `baseline`/`batched` 独立 KV 与 `paged` 模式下的 `_paged_state` 与 `FlashInferContext` 适配） | M1–M4 |
| `miniengine/sampler.py` | Token 采样模块，实现基于 GPU `(batch=1, vocab)` logits 的 Greedy、Temperature、Top-k、Top-p（Nucleus）与重复惩罚（Repetition Penalty）采样 | M1+ |
| `miniengine/scheduler.py` | 后台调度线程与主调度循环（**全课程核心优化靶点**）：负责准入等待请求、协同执行 Prefill/Decode 步、回收完成请求并向客户端 `token_queue` 推流 | M1–M4 |
| `miniengine/server.py` | 轻量级 OpenAI 兼容 FastAPI HTTP 服务层（`POST /v1/chat/completions`、`GET /v1/models`、`GET /health`），仅负责 HTTP 协议与内部 `Request` 对象的双向转换 | M1+ |
| `miniengine/kv_memory_pool.py` | **M2 静态分页 KV 显存池（`KVMemoryPool`）**：按固定页容量预分配显存张量 `K, V: (num_pages, page_size, num_kv_heads, head_dim)`，保留 Page 0 作为 CUDA Graph 越界写入隔离槽（Scratch Sink） | M2+ |
| `miniengine/radix_cache.py` | **M3 基数树前缀缓存（Radix Tree + LRU）**：按 Token 前缀索引已计算完成的 KV 页并向 `/cache_stats` 汇报 `CacheMetrics`（查询次数、命中 token 数、插入/淘汰页数） | M3+ |
| `benchmark/bench_serving.py` | 性能压测工具：从 [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 采样提示词并截断/填充，支持闭环并发扫描（`--concurrencies 1,2,4,8,16,32`）与开环泊松到达（`--request-rate`），输出 TTFT p50/p99、Completion Latency p50/p99、TPOT p50/p99 与 Generation Throughput (tok/s) | M1–M4 |
| `benchmark/bench_accuracy.py` | 精度回归基准：通过异步 HTTP 请求向运行中的 MiniEngine 发送 **MMLU**（默认 200 题）与 **GSM8K**（默认 100 题数学题）评测集，验证批处理、分页、分块、缓存与投机解码均无精度退化 | M1–M4 |
| `benchmark/bench_cache.py` | 前缀缓存专项基准：提供 `shared`（K 组长公共前缀 + 短独立尾部）与 `multiturn`（多轮对话历史累积前缀）双负载模式，对比 `--disable-radix-cache` 与开启缓存时的 Wall Time、TTFT 与 Hit Rate | M3–M4 |

### MiniEngine 快速启动与基准测试命令

```bash
# 1. 安装依赖（editable 模式）
pip install -e .

# 2. 启动基础服务（首次运行自动下载 Qwen/Qwen3-4B-Instruct-2507 权重）
python -m miniengine --model Qwen/Qwen3-4B-Instruct-2507

# 3. 使用 curl 验证 OpenAI 兼容流式接口
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'

# 4. 性能压测（默认 1024 in / 512 out, randomness 0.5, 扫描并发度 1→32）
python -m benchmark.bench_serving
python -m benchmark.bench_serving --input-len 512 --output-len 256 --randomness 0.5
python -m benchmark.bench_serving --concurrencies 1,4,16 --num-requests 50
# 开环泊松到达压测（例如 8 req/s）
python -m benchmark.bench_serving --request-rate 8 --num-requests 200

# 5. 精度回归校验（MMLU / GSM8K）
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# 6. 前缀缓存专项压测（M3+）
python -m benchmark.bench_cache --workload shared --num-requests 100
python -m benchmark.bench_cache --workload multiturn --num-sessions 16 --turns-per-session 5
```

**`bench_serving.py` 核心参数说明**：

| 参数 | 默认值 | 含义说明 |
| :--- | :--- | :--- |
| `--input-len` | `1024` | 目标输入长度（tokens） |
| `--output-len` | `512` | 目标输出长度（tokens） |
| `--randomness` | `0.5` | 长度随机度：`1.0` 表示固定使用目标长度；`0.0` 表示在 `[1, target]` 内均匀随机；`0.5` 表示在 `[target/2, target]` 内均匀随机 |
| `--concurrencies` | `1,2,4,8,16,32` | 闭环压测并发度扫描序列 |
| `--num-requests` | `max(conc*2, 8)` | 每个并发度下的总请求数 |
| `--request-rate` | 无限（闭环） | 设定有限值时切换为开环泊松到达模式（每秒平均到达请求数） |

---

## 第一性原理参考：推理指标体系与 Roofline 模型

贯穿 CS349D 全部 19 讲论文的核心性能分析框架，建立在**服务等级指标体系（TTFT / TPOT / TBT / Goodput）**与**硬件 Roofline 算术强度模型**这两组基石方程之上。

### 1. 服务延迟与有效吞吐指标（TTFT、TPOT、TBT 与 Goodput）

对于单个输入长度为 $L_{\text{in}}$ tokens、输出长度为 $L_{\text{out}}$ tokens 的自回归请求 $r$：

- **首字延迟（TTFT, Time To First Token）**：从请求进入系统到生成第 1 个输出 token 的耗时，包含排队等待时间与 Prefill 计算时间：

$$T_{\text{TTFT}}(r) = T_{\text{queue}}(r) + T_{\text{prefill}}(r)$$

- **字间延迟（TPOT / TBT, Time Per Output Token / Time Between Tokens）**：衡量流式生成阶段平均或相邻两个输出 token 之间的时间间隔。若令首字之后尚需生成 $L_{\text{out}} - 1$ 个 token，第 $k$ 个输出 token 的生成时间为 $t_k$（$k=1,\dots,L_{\text{out}}$），则：

$$T_{\text{TPOT}}(r) = \frac{T_{\text{E2E}}(r) - T_{\text{TTFT}}(r)}{L_{\text{out}} - 1}, \qquad T_{\text{TBT}, k}(r) = t_k - t_{k-1} \quad (k \ge 2)$$

- **端到端延迟（E2E Latency）**：

$$T_{\text{E2E}}(r) = T_{\text{TTFT}}(r) + \sum_{k=2}^{L_{\text{out}}} T_{\text{TBT}, k}(r) = T_{\text{TTFT}}(r) + (L_{\text{out}} - 1) \cdot T_{\text{TPOT}}(r)$$

- **有效吞吐（Goodput）与 SLA 达成率（SLA Attainment）**：在观测窗口 $\Delta t$ 内到达请求集合 $\mathcal{R}_{\Delta t}$，给定双边服务等级目标 $(\text{SLO}_{\text{TTFT}}, \text{SLO}_{\text{TPOT}})$（部分系统如 DistServe/Splitwise 对逐跳抖动采用 $\max_k T_{\text{TBT}, k} \le \text{SLO}_{\text{TBT}}$ 约束），仅有同时满足所有 SLA 阈值的请求才计入有效吞吐：

$$\text{Goodput} = \frac{1}{\Delta t} \sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]$$

$$\text{SLA Attainment} = \frac{\sum_{r \in \mathcal{R}_{\Delta t}} \mathbb{I}\!\left[T_{\text{TTFT}}(r) \le \text{SLO}_{\text{TTFT}} \;\wedge\; T_{\text{TPOT}}(r) \le \text{SLO}_{\text{TPOT}}\right]}{|\mathcal{R}_{\Delta t}|}$$

### 2. Roofline 屋脊点、KV 体积与 Prefill vs Decode 算术强度

任一 GPU 算子的实际执行速度受限于峰值计算吞吐 $\Pi_{\text{peak}}$（FLOP/s）与高带宽显存带宽 $\beta_{\text{HBM}}$（Byte/s），两者的比值定义为硬件**屋脊点（Ridge Point）**：

$$I^* = \frac{\Pi_{\text{peak}}}{\beta_{\text{HBM}}}$$

以主流数据中心 GPU 与课程实验环境为例：
- **NVIDIA H100 SXM5（BF16 Tensor Core）**：$\Pi_{\text{peak}} \approx 989\text{ TFLOPS}$，$\beta_{\text{HBM}} \approx 3.35\text{ TB/s}$，则硬件屋脊点 $I^*_{\text{H100, BF16}} \approx 295\text{ FLOPs/Byte}$。
- **NVIDIA L4 24GB（GCP MiniEngine 默认实验卡，BF16/FP16 Tensor Core）**：$\Pi_{\text{peak}} \approx 121\text{ TFLOPS}$，$\beta_{\text{GDDR6}} \approx 300\text{ GB/s}$，则硬件屋脊点 $I^*_{\text{L4, FP16}} \approx 403\text{ FLOPs/Byte}$。

对于层数为 $n_{\text{layers}}$、KV 头数为 $n_{\text{kv\_heads}}$、单头维度为 $d_{\text{head}}$、精度字节数为 $b_{\text{dtype}}$（BF16/FP16 为 $2\text{ B}$）的 GQA Transformer（总模型参数量为 $P$），单 token 的 KV Cache 占用为：

$$C_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

比较 **Prefill** 与 **Decode** 两个自回归阶段的线性层（QKV/O 投影与 MLP）主导算术强度 $I = \frac{\text{FLOPs}}{\text{Bytes}}$：

1. **Prefill 阶段（单请求并行处理 $L_{\text{in}}$ 个输入 token）**：
   模型权重（$2P$ 字节）只需从显存读取一次即可复用 $L_{\text{in}}$ 个 token 的矩阵乘计算（线性层约 $2 P L_{\text{in}}$ FLOPs，另含 $O(L_{\text{in}}^2)$ 注意力运算）：

$$I_{\text{prefill}} \approx \frac{2 P L_{\text{in}}}{2P + \text{Activations}} \approx L_{\text{in}}$$

   只要输入序列 $L_{\text{in}} > I^*$（例如 H100 上 $L_{\text{in}} \ge 295$），即使并发度 $B = 1$，Prefill 也处于**计算受限区（Compute-Bound）**。

2. **Decode 阶段（批大小 $B$，平均历史上下文长度 $S$，每步输出 $B$ 个 token）**：
   每一步生成仅处理 $B$ 个新 token（线性层计算量约 $2PB$ FLOPs），但每步都必须重新流式读取完整模型权重（$2P$ 字节）与全部 $B$ 个并发请求的历史 KV Cache（$B \cdot S \cdot C_{\text{KV}}$ 字节）：

$$I_{\text{decode}}(B, S) \approx \frac{2 P B}{2 P + B \cdot S \cdot C_{\text{KV}}}$$

   由此可得两项决定系统上限的关键推论：
   - **临界批大小（Critical Batch Size）$B^*$**：令 $I_{\text{decode}}(B^*, S) = I^*$，解得进入计算受限区所需的最小批大小：

$$B^* = \frac{2 P \cdot I^*}{2P - I^* \cdot S \cdot C_{\text{KV}}} \qquad \left(\text{要求 } S \cdot C_{\text{KV}} < \frac{2P}{I^*}\right)$$

   - **长上下文物理渐近天花板与显存容量边界**：当 $S \cdot C_{\text{KV}} \ge \frac{2P}{I^*}$ 时，无论批大小 $B$ 增大到多少，算术强度渐近上限 $\lim_{B \to \infty} I_{\text{decode}}(B, S) = \frac{2P}{S \cdot C_{\text{KV}}} \le I^*$，Decode 永久被锁死在**显存带宽受限区（Memory-Bandwidth-Bound）**；同时可用显存预算 $M_{\text{HBM}}$ 施加了硬容量约束 $2P + B \cdot S \cdot C_{\text{KV}} \le M_{\text{HBM}}$。这正是贯穿全课程并行策略、PagedAttention、PD 分离、投机解码、KV 压缩、MLA/DSA 与混合架构的核心驱动力。
