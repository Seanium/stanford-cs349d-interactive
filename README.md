# Stanford CS349D (Spring 2026)：AI 推理基础设施（中文双版本 & 交互实验室）

基于 [Stanford CS349D: AI Inference Infrastructure (Spring 2026)](https://web.stanford.edu/class/cs349d/) 官网日程、全部 19 讲 48 篇必读/选读论文调研以及课程实验仓库 [stanford-mast/CS349D-miniengine](https://github.com/stanford-mast/CS349D-miniengine) 构建的中文双版本学习站。

## 在线阅读

- **交互精学版**：https://seanium.github.io/stanford-cs349d-interactive/guide/
- **完整精译版**：https://seanium.github.io/stanford-cs349d-interactive/

## 内容架构（21 章 / 双版本共 42 页）

- **课程总览（Overview）**：19 讲 & 48 篇论文全景、推理 Roofline 参考卡与交互研究路线图（含 L19 项目展示总览）
- **模块 I · 并行、引擎与批处理（L01–L06）**：L01 导论与论文阅读法、L02 分布式推理并行、L03 PagedAttention & SGLang、L05 连续批处理、L06 PD 分离与混批
- **模块 II · 解码加速、访存与混合架构（L07–L12）**：L07 投机解码与树验证、L08 SGLang/RadixArk 特邀报告、L09 分层上下文缓存、L10 高效注意力内核、L11 混合 LLM 与 DSA、L12 大规模 MoE 推理
- **模块 III · 路由、Agent 与多租户 RL（L14–L18）**：L14 前缀感知路由与负载均衡、L15 Agentic 工作流调度、L16 Agent 记忆系统、L17 RL 推理底座与 veRL、L18 GPU 多租户与资源隔离
- **模块 IV · MiniEngine 四大官方里程碑（M1–M4）**：M1（含 L04 PA 课）底座源码与连续批处理、M2 Paged KV Pool 与 CUDA Graph、M3（含 L13 PA 课）Chunked Prefill & Radix Cache、M4（含 L19 展示）HiCache / 投机解码 / 开放提案

## 本地构建

```bash
npm install
node build.mjs
```

生成静态站点输出至 `docs/`。
