# Stanford CS349D (Spring 2026)：AI 推理基础设施（交互精学版）

基于 [Stanford CS349D: AI Inference Infrastructure (Spring 2026)](https://web.stanford.edu/class/cs349d/) 官网日程、全部 19 讲 48 篇必读/选读论文调研以及课程实验仓库 [stanford-mast/CS349D-miniengine](https://github.com/stanford-mast/CS349D-miniengine) 构建的中文交互精学指南。

## 在线阅读

- 交互精学版：https://seanium.github.io/stanford-cs349d-interactive/

## 内容特点

- **全量论文精读与推导**：针对本研讨课无官方讲义与网课的特点，对全部 29 篇必读与 19 篇选读前沿论文（涵盖 2025–2026 最新成果如 NVIDIA Dynamo / NIXL、FlashAttention-4、DeepSeek-V3.2 DSA、Marconi、MegaScale-Infer、Helix Parallelism、FlashMoE、Strata、Autellix、Cartridges、LithOS、Prism 等）逐篇拆解瓶颈、系统架构、数学/带宽模型、实证权衡与研讨问题。
- **MiniEngine 四大作业全解**：完整剖析 `CS349D-miniengine` 9 个核心模块与 3 套评测脚本，逐阶段展开 Milestone 1（Continuous Batching）→ Milestone 2（PagedAttention / FlashInfer）→ Milestone 3（RadixCache & Chunked Prefill）→ Milestone 4（HiCache / Speculative Decoding / 自定义提案）的工程实现与调试要点。
- **9 个内置交互实验室**：课程路线图、并行策略权衡器、PD 分离配比与 NIXL 传输测算、投机解码加速比计算器、分层 KV 缓存延迟对比、注意力与混合模型对比图谱、MoE 并行范式对照、Autellix 程序级调度模拟与 Prism 显存气球模拟器。

## 章节结构

| 章节 | 覆盖讲次 / 作业 | 核心主题 |
| --- | --- | --- |
| Part 0 | L1 & 课程总览 | 19 讲 48 篇论文总索引、论文阅读法与推理 Roofline 速查 |
| Part 1 | L2–L3 & L8 | 推理并行策略（FlexFlow/Scaling/Arctic Shift）与 vLLM/SGLang 引擎 |
| Part 2 | L5–L6 | 批处理演进（Clipper/Orca/Sarathi-Serve）与 PD 分离（DistServe/Dynamo） |
| Part 3 | L7 | 投机解码无损拒绝采样定理、SpecInfer 树验证与 EAGLE-3 |
| Part 4 | L9 | 分层上下文缓存（Mooncake、CacheGen 流压缩与 Strata GPU I/O） |
| Part 5 | L10–L11 | 高效注意力（FA1–4/FlashInfer）与混合模型（Marconi/DeepSeek-V3.2 DSA/Mamba） |
| Part 6 | L12 | 大规模 MoE 推理（MegaScale-Infer、Helix Parallelism 与 FlashMoE） |
| Part 7 | L14–L15 | 集群路由与 Agentic 调度（Preble、LLMSELECTOR、Autellix 与 Parrot） |
| Part 8 | L16–L17 | Agent 长期记忆（Cartridges/Mem0/MemGPT）与 RL 推理底座（veRL/RLHFuse） |
| Part 9 | L18 | GPU OS 与多租户（LithOS、Prism `kvcached` 显存气球与冷启动剖析） |
| Part 10 | Milestones 1–4 | `CS349D-miniengine` 全量源码精读与四大里程碑实现指南 |

## 本地构建

```bash
npm install
node build.mjs
```

生成产物位于 `docs/` 目录。

## 致谢与许可

原课程设计与实验仓库归 Stanford CS349D（Christos Kozyrakis、Zhiqiang Xie、Swapnil Gandhi 及课程团队）及各论文原作者所有，本仓库仅作中文研究综述、推导补充与交互学习呈现，采用 MIT 许可。
