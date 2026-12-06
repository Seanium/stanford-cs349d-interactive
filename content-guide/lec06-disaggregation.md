在 [Lecture 05](../lec05-batching/) 中，Orca 的迭代级连续批处理（Iteration-Level Continuous Batching）消除了静态批处理的尾部填充空洞，却把**计算受限的 Prefill** 与**访存带宽受限的 Decode** 强行绑进同一个 GPU 调度循环，令首字延迟（TTFT）与逐字生成延迟（TPOT）陷入零和博弈。本精学指南对应 Stanford CS349D Spring 2026 第 6 讲（Wed Apr 15: *Disaggregation*），从硬件 Roofline 第一性原理出发，系统拆解两篇必读核心文献——**DistServe**（OSDI 2024，`arXiv:2401.09670`）与 **NVIDIA Dynamo & NIXL**（2025），以及两篇选读基石论文——**Splitwise**（ISCA 2024，`arXiv:2311.18677`）与 **Sarathi-Serve**（OSDI 2024），最终用精确数学不等式界定**同置分块批处理**与**物理 PD 分离**的工程交叉拐点，并衔接 `CS349D-MiniEngine` 的 [Milestone 1](../milestone1-batching/) 与 [Milestone 3](../milestone3-chunked-radix/) 实现。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Roofline 根因与双阶段冲突</div>
    <p>从 H100 算力-带宽拐点 $I_{\text{ridge}} \approx 295$ 与 Decode 注意力强度上界 $2G/b_{\text{elem}}$ 出发，定量刻画 Prefill 与 Decode 的结构性对立。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">DistServe &amp; Splitwise 分离解耦</div>
    <p>拆解双 SLO Goodput 守恒优化、Stage 对齐放置、H100/A100 异构三池化，以及逐层异步流水线隐藏通信的精确带宽阈值 $B_{\text{nic}}^*$。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">NVIDIA Dynamo &amp; NIXL 生产化</div>
    <p>攻克长 CoT 动态负载漂移与千卡故障域：SLA-Driven Planner 动态 Re-role、KV-Aware Router 前缀路由与 NIXL 非阻塞零拷贝直传。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Sarathi-Serve 与架构交叉拐点</div>
    <p>推导 Chunked Prefill 搭便车收益、Token Budget 坍塌阈值 $C_{\max}$ 与 $\frac{K-1}{2}\times$ 历史 KV 重读代价，给出同置 vs 分离的定量判决不等式。</p>
  </div>
</div>

---

## 一、硬件第一性原理：Roofline 剪刀差与双阶段冲突

自回归 Transformer 推理将每条请求分裂为硬件行为截然相反的两个阶段。要看透本讲四篇系统的全部设计权衡，必须从 GPU 的**算力-带宽拐点**（Roofline Ridge Point）与算术强度（Arithmetic Intensity）建立定量基准。

### 1.1 算术强度推导：为什么 Prefill 与 Decode 无法共用最优硬件点

<div class="formula-card">

<div class="box-label">公式推导 · 线性层与注意力层的双阶段 Roofline 算术强度</div>

考虑参数量为 $P$、层数 $n_{\text{layers}}$、隐藏维度 $d_{\text{model}} = H_q d_{\text{head}}$、GQA 分组比 $G = H_q / H_{\text{kv}}$、权重与 KV 均以 BF16（$b_{\text{elem}} = 2\text{ Bytes}$）存储的稠密 Transformer。

**1. 硬件拐点 $I_{\text{ridge}}$**：以 NVIDIA H100 SXM（BF16 Tensor Core 峰值算力 $F_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$）为例，计算与访存耗时相等的临界算术强度为：

$$I_{\text{ridge}}^{\text{H100}} = \frac{F_{\text{peak}}}{B_{\text{HBM}}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Bytes/s}} \approx 295\text{ FLOPs/Byte}$$

（对比 MiniEngine 评测卡 NVIDIA L4：有效 BF16 算力约 $120\text{ TFLOPS}$、显存带宽 $300\text{ GB/s}$，拐点高达 $I_{\text{ridge}}^{\text{L4}} = 400\text{ FLOPs/Byte}$。）

**2. 线性层（QKV / O / FFN）的算术强度**：一次前向迭代处理 $N_{\text{tok}}$ 个活跃 Token 时，矩阵乘法总计算量约 $2 P N_{\text{tok}}\text{ FLOPs}$，从 HBM 读取模型权重字节数约 $2 P\text{ Bytes}$（激活读写远小于权重）。忽略 KV 访存时，线性层算术强度恰好等于当前步的活跃 Token 总数：

$$I_{\text{linear}} \approx \frac{2 P N_{\text{tok}}}{2 P} = N_{\text{tok}}\text{ FLOPs/Byte}$$

- **Prefill 阶段**：单条长度 $L_{\text{in}} \ge 512$ 的 Prompt 即可令 $I_{\text{linear}} = L_{\text{in}} > 295$，算子直接进入 **Compute-Bound**（计算受限）平台，单请求就能打满 Tensor Core。
- **Decode 阶段**：每条请求单步仅生成 $1$ 个新 Token，单请求退化为矩阵-向量乘（GEMV，$I_{\text{linear}} = 1 \ll 295$）。即便扩展并发批大小至 $B_d = 32$，$I_{\text{linear}} = 32$ 仍深陷 **Memory-Bandwidth-Bound**（访存受限）爬坡区。

**3. Decode 注意力算子的永久访存墙**：即便将并发批大小 $B_d$ 推到数百，Decode 阶段的 Self-Attention 也无法跨过拐点。原因是不同并发请求的 KV Cache 彼此独立、无法在请求间复用。对单条上下文长为 $\bar{S}$ 的请求，单层 Attention 计算量（$QK^T$ 与 $AV$）为 $4 H_q d_{\text{head}} \bar{S}\text{ FLOPs}$，而从 HBM 读取该请求该层 K/V 的字节数为 $2 H_{\text{kv}} d_{\text{head}} b_{\text{elem}} \bar{S}\text{ Bytes}$。两者相除，$B_d$ 与 $\bar{S}$ 全部消去：

$$I_{\text{attn}}^{\text{decode}} = \frac{4 H_q d_{\text{head}} \bar{S}}{2 H_{\text{kv}} d_{\text{head}} b_{\text{elem}} \bar{S}} = \frac{2 (H_q / H_{\text{kv}})}{b_{\text{elem}}} = \frac{2 G}{b_{\text{elem}}}\text{ FLOPs/Byte}$$

对于标准 MHA（$G = 1$，BF16），$I_{\text{attn}}^{\text{decode}} = 1\text{ FLOP/Byte}$；即便采用 Llama-3 70B 的 8:1 GQA（$G = 8$，BF16），$I_{\text{attn}}^{\text{decode}}$ 也被硬件物理锁死在 **$8\text{ FLOPs/Byte} \ll 295$**。因此 Decode 阶段对 HBM 带宽与显存容量的渴求是结构性的。

</div>

```text
有效计算吞吐 (TFLOPS, H100 SXM BF16)
  989 ┼───────────────────────────────●───────────  Compute-Bound 饱和平台
      │                             ╱ │ (Prefill: N_tok >= 512, 算力打满)
      │                           ╱   │
      │                         ╱     │
      │                       ╱       │  斜率 = B_HBM = 3.35 TB/s
      │                     ╱         │
      │     ● B_d=32      ╱           │  Memory-Bandwidth-Bound 爬坡区
      │   ● Decode Attn ╱             │  (Decode 线性层 I ≈ B_d, 注意力 I = 2G/b_elem ≤ 8)
    0 └───┴───────────┴───────────────┴──────────► 算术强度 I (FLOPs/Byte)
          8          32             295 (I_ridge)
```

### 1.2 双阶段系统诉求对立与两条演进路线

| 对比维度 | Prefill（预填充阶段） | Decode（自回归解码阶段） |
| :--- | :--- | :--- |
| **硬件瓶颈区间** | Compute-Bound（$N_{\text{tok}} \ge I_{\text{ridge}}$） | Memory-Bandwidth & Capacity-Bound（权重 + KV 访存主导） |
| **核心用户 SLO** | **TTFT**（Time To First Token，首字延迟） | **TPOT**（Time Per Output Token） / **TBT**（Time Between Tokens） |
| **批处理收益** | 单条长 Prompt 已饱和算力，合批主要增加排队等待并拉高 TTFT | 必须扩大并发批大小 $B_d$ 摊薄 $2P$ 权重读取，提高每卡吞吐 |
| **最优并行策略** | **刚好满足 TTFT 的最小 TP** + 高 **DP/PP**（避免多余 AllReduce 税） | 严苛 TPOT 需高 **TP** 聚合多卡 HBM 带宽；宽松 TPOT 偏好高 **DP/PP** |
| **最优硬件形态** | 高 Tensor Core 峰值算力卡（如 H100 / B200） | 高 HBM 带宽/容量性价比与低功耗卡（如 A100 / H20 / 大显存卡） |

在 Orca 与早期 vLLM 的**同置连续批处理**（Colocated Continuous Batching）中，一旦一条长 Prompt 进入当前迭代，单步执行耗时就会从十几毫秒骤增至数百毫秒，冻结同批所有在途 Decode 请求，导致 TPOT 尾延迟违约与 TTFT 排队阻塞形成零和拉扯。针对这一根本矛盾，系统界演化出两条核心技术路线：

1. **物理分离路线**（Disaggregated Serving）：以 **DistServe**（OSDI '24）、**Splitwise**（ISCA '24）与 **NVIDIA Dynamo**（2025）为代表，将 Prefill 与 Decode 拆分到独立的物理 GPU 池，解耦并行策略与硬件选型，并通过高速互联异步迁移 KV Cache；
2. **同置重构路线**（Colocated Stall-Free Scheduling）：以 **Sarathi-Serve**（OSDI '24）为代表，留在单引擎内部，通过分块预填充（Chunked Prefills）与 Token 预算控制压平迭代计算尖峰。

---

## 二、必读论文一：DistServe（OSDI 2024）

**文献出处**：Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu et al. (Peking University / UC San Diego), *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*, USENIX OSDI 2024, `arXiv:2401.09670`.

### 2.1 同置架构的两大结构性病灶

DistServe 首先从系统底层剖析了为何所有同置方案（即便引入分块预填充）在同时面临严格 TTFT 与 TPOT 双重 SLO 时仍会碰壁：

1. **无法根除的跨阶段干扰**（Prefill-Decode Interference）：
   - 在经典连续批处理下，新到来的 Prefill 直接阻塞在途 Decode，制造严重 TPOT 尖峰；
   - 即便切分 Prefill 分块与 Decode 混跑，只要存在 Prefill 分块，单步延迟就会被分块算力抬高，迫使系统在“把分块切极小以保 TPOT（跌出 Compute-Bound 且引发多倍历史 KV 重读）”与“放大分块以保吞吐（劣化 TPOT）”之间妥协，同时两阶段争抢同一块 GPU 的 HBM 带宽与显存池。
2. **资源分配与并行拓扑的强制耦合**（Coupled Parallelism & Resource Allocation）：
   - 设单个实例的并行拓扑为 $\pi = (\text{TP}, \text{PP})$。在 Prefill 侧，提升 $\text{TP}_P$ 可近似线性缩短单条 Prompt 耗时，但超过“刚好达标 $S_{\text{TTFT}}$”的最小 $\text{TP}_P$ 后，继续拉大 $\text{TP}_P$ 会引入每层两次的 AllReduce 通信同步，反而拉低单卡有效吞吐；因此 Prefill 侧偏好**适度 TP + 数据并行（DP）/ 流水线并行（PP）**。
   - 在 Decode 侧，首要约束是 HBM 显存容量与带宽。当 $S_{\text{TPOT}}$ 极其严苛时，需要较高 $\text{TP}_D$ 聚合多卡 HBM 带宽把单步耗时压到阈值以内；而当 $S_{\text{TPOT}}$ 较宽松时，高 $\text{PP}_D$ 或高 $\text{DP}_D$ 既能避免跨卡 AllReduce 同步开销，又能独立扩大总并发批大小。
   - 同置系统强迫 Prefill 与 Decode 共用完全同一套 `(TP, PP)` 与显存切分，注定至少有一侧偏离帕累托最优。

### 2.2 分离架构、双 SLO Goodput 与流守恒解析解

DistServe 将推理集群物理划分为独立管理的 **Prefill 实例池**（P-Instances，数量 $N_P$，单实例并行配置 $\pi_P = (\text{TP}_P, \text{PP}_P)$，占卡数 $g_P(\pi_P) = \text{TP}_P \cdot \text{PP}_P$）与 **Decode 实例池**（D-Instances，数量 $N_D$，单实例配置 $\pi_D = (\text{TP}_D, \text{PP}_D)$，占卡数 $g_D(\pi_D) = \text{TP}_D \cdot \text{PP}_D$）：

```text
客户端请求 r ──▶ 全局调度器
                    │
                    ▼  (选队列最短 / 空闲 P 实例)
           ┌───────────────────────────┐
           │  P-Instance (TP_P, PP_P)  │  计算完整 Prompt Prefill + 生成第 1 个输出 Token
           └───────────────────────────┘
                    │
                    │  高速互联 (机内 NVLink / 跨机 IB RDMA) 异步迁移 KV Cache + Token_1
                    ▼
           ┌───────────────────────────┐
           │  D-Instance (TP_D, PP_D)  │  并入大批量 Decode 循环，逐 Token 生成直至 <EOS>
           └───────────────────────────┘
```

针对传统“无延迟约束裸吞吐”脱离生产 SLA 的缺陷，DistServe 提出以**每卡有效吞吐**（Per-GPU Goodput）作为一等优化目标——在集群至少 $90\%$（可调分位 $p = 0.9$）的请求同时满足 TTFT 与 TPOT 双重 SLO 的前提下，最大化单张 GPU 平均可承载的请求到达率 $\lambda$。

<div class="formula-card">

<div class="box-label">公式推导 · 双 SLO Goodput 优化问题与稳态流守恒闭式解</div>

**1. 原始约束优化问题**：设单个 P 实例在满足 $\mathbb{P}(\text{TTFT} \le S_{\text{TTFT}}) \ge 0.9$ 时的最大稳态处理速率为 $\mu_P(\pi_P)$（单位：$\text{req/s}$），单个 D 实例在满足 $\mathbb{P}(\text{TPOT} \le S_{\text{TPOT}}) \ge 0.9$ 时的最大稳态速率为 $\mu_D(\pi_D)$。优化目标为：

$$\text{Goodput} = \max_{(N_P,\, N_D,\, \pi_P,\, \pi_D)} \left\{ \frac{\lambda}{N_P \cdot g_P(\pi_P) + N_D \cdot g_D(\pi_D)} \;\middle|\; N_P \mu_P(\pi_P) \ge \lambda,\;\; N_D \mu_D(\pi_D) \ge \lambda \right\}$$

**2. 稳态流守恒与连续松弛解耦**：在最优解处，P 池与 D 池不应出现无谓闲置，流量守恒紧约束成立：

$$\lambda = N_P \mu_P(\pi_P) = N_D \mu_D(\pi_D) \implies N_P = \frac{\lambda}{\mu_P(\pi_P)}, \qquad N_D = \frac{\lambda}{\mu_D(\pi_D)}$$

将 $N_P, N_D$ 代入目标函数分母，消去请求到达率 $\lambda$：

$$\text{Goodput}(\pi_P, \pi_D) = \frac{\lambda}{\frac{\lambda}{\mu_P(\pi_P)} g_P(\pi_P) + \frac{\lambda}{\mu_D(\pi_D)} g_D(\pi_D)} = \left(\underbrace{\frac{g_P(\pi_P)}{\mu_P(\pi_P)}}_{\text{单请求 P 侧 GPU-秒}} + \underbrace{\frac{g_D(\pi_D)}{\mu_D(\pi_D)}}_{\text{单请求 D 侧 GPU-秒}}\right)^{-1}$$

**关键系统推论**：
- 当集群互联带宽足够高、通信项不耦合两侧拓扑时，**全局 Goodput 最大化严格等价于分别独立最小化 P 侧单请求 GPU-秒成本 $g_P / \mu_P$ 与 D 侧单请求 GPU-秒成本 $g_D / \mu_D$**！
- 最优 P/D 实例配比由两侧达标速率之比唯一确定，且集群总 GPU 分配比例为：

$$\frac{N_P^*}{N_D^*} = \frac{\mu_D(\pi_D^*)}{\mu_P(\pi_P^*)}, \qquad \frac{\text{GPU}_P^*}{\text{GPU}_D^*} = \frac{N_P^* g_P(\pi_P^*)}{N_D^* g_D(\pi_D^*)} = \frac{g_P(\pi_P^*) / \mu_P(\pi_P^*)}{g_D(\pi_D^*) / \mu_D(\pi_D^*)}$$

</div>

### 2.3 分析型仿真器与带宽感知放置算法

在百卡集群上实机穷举 $(N_P, N_D, \text{TP}_P, \text{PP}_P, \text{TP}_D, \text{PP}_D)$ 与物理拓扑完全不现实。DistServe 构建了**分析型性能仿真器**（Analytical Simulator）与**分级带宽感知放置**（Bandwidth-Aware Placement）算法：

1. **毫秒级分析型仿真器**：将 Transformer 前向拆解为线性 GEMM（FLOPs）、Attention 与权重/KV 访存（Bytes）及集合通信（AllReduce / P2P Send-Recv），结合业务历史输入/输出长度经验分布 $(L_{\text{in}}, L_{\text{out}})$ 与双 SLO 目标 $(S_{\text{TTFT}}, S_{\text{TPOT}})$，快速模拟排队延迟与单步执行时间，离线标定候选配置下的 $\mu_P(\pi_P)$ 与 $\mu_D(\pi_D)$。
2. **按集群互联带宽分类放置**：
   - **高带宽集群（单实例不跨机，或具备全双工高速 RDMA）**：直接利用上述闭式解耦性质，分别求出最优 $\pi_P^*$ 与 $\pi_D^*$，按流守恒配平 $N_P : N_D$，并优先将配对通信的 P/D 实例共置在同一物理节点（走机内 NVLink）或同一交换机域内。
   - **低跨机带宽集群（超大模型如 175B 必须跨节点部署）**：当单个 P 或 D 实例跨多节点时，随意放置会使海量 KV Cache 涌向低速跨机网卡。DistServe 采用**阶段对齐共置**（Stage-Aligned Placement）：将 P 实例的第 $i$ 个流水线阶段（Pipeline Stage $i$）与 D 实例对应的第 $i$ 个流水线阶段放置于**同一物理节点内**。这样，P 实例第 $i$ 阶段生成的层间 KV Cache 直接经由**机内高速 NVLink** 送达同节点 D 实例的第 $i$ 阶段，跨机网卡完全不承载 KV 迁移流量。

```text
【低跨机带宽集群 · DistServe Stage-Aligned Placement 示意图 (2 节点部署 PP=2)】
  Node 0 (机内 900 GB/s NVLink 双向互联):
    [ P-Instance Stage 0 (Layers 0..39) ] ═══ NVLink 直传 Layers 0..39 KV ═══▶ [ D-Instance Stage 0 (Layers 0..39) ]
                  │ (仅传微小激活张量)                                                         │ (仅传微小激活张量)
  ────────────────▼─────────────────────────── 跨机低速网卡 ───────────────────────────────────▼────────────────────
  Node 1 (机内 900 GB/s NVLink 双向互联):
    [ P-Instance Stage 1 (Layers 40..79)] ═══ NVLink 直传 Layers 40..79 KV ══▶ [ D-Instance Stage 1 (Layers 40..79)]
```

### 2.4 KV Cache 跨池迁移体量量化与 OSDI '24 实测

一条长度为 $L_{\text{in}}$ 的 Prompt 在 P 实例完成计算后，需要向 D 实例迁移的 KV Cache 总字节数为：

$$V_{\text{KV}}(L_{\text{in}}) = s_{\text{kv}} \cdot L_{\text{in}}, \qquad s_{\text{kv}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{elem}}$$

以 **Llama-3 70B**（$n_{\text{layers}} = 80,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128$，BF16 $b_{\text{elem}} = 2\text{ B}$）为例：

$$s_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$

当 $L_{\text{in}} = 4096$ 时，单请求全层 KV 体积为 $4096 \times 320\text{ KiB} = 1.25\text{ GiB} \approx 1.342\text{ GB}$：
- 机内单向有效 $450\text{ GB/s}$ NVLink：纯传输耗时约 $1.342 / 450 \approx 2.98\text{ ms}$（按二进制 GiB 换算约 $2.8\text{ ms}$）；
- 跨机单口 $50\text{ GB/s}$ InfiniBand RDMA：约 $26.8\text{ ms}$（4 卡独立网卡聚合 $200\text{ GB/s}$ 降至 $6.7\text{ ms}$）。

**OSDI '24 实测与局限**：
- **实测收益**：在 ShareGPT（对话）、HumanEval（代码补全）与长文摘要等真实负载、多款主流 LLM 上，DistServe 在保证 $>90\%$ 请求同时达标 TTFT 与 TPOT 的条件下，相比 SOTA 同置系统（vLLM 及启用 Chunked Prefill 的方案）实现了高达 **$7.4\times$ 的请求到达率提升**，或在同等流量下支持 **$12.6\times$ 更严苛的延迟 SLO**。
- **架构局限**：DistServe 的最优配比 $(N_P, N_D)$ 依赖离线仿真与静态稳态分布。线上流量一旦在“重 Prefill（长文档 RAG）”与“重 Decode（长思维链推理）”之间大幅漂移，固定池比就会触发严重的**资源搁浅**（Resource Stranding）——一侧排队违约，另一侧大面积空转。

---

## 三、选读论文一：Splitwise（ISCA 2024）

**文献出处**：Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri et al. (Microsoft / University of Washington), *Splitwise: Efficient generative LLM inference using phase splitting*, ISCA 2024, `arXiv:2311.18677`.

与 DistServe 聚焦同构 GPU 集群的双 SLO Goodput 不同，微软提出的 **Splitwise** 将阶段拆分（Phase Splitting）推进到了数据中心基础设施的**总拥有成本与机柜功耗预算**维度（TCO & Power Budget），并系统性地解决了跨机 KV 传输延迟的隐藏问题。

### 3.1 异构三池化架构（Prompt / Token / Mixed）

Splitwise 对微软生产级 LLM 集群进行了细粒度的功耗、显存与计算利用率剖析，得出一条关键硬件发现：即便在最先进的连续批处理下，Decode 阶段对 H100 等旗舰 GPU 昂贵的 Tensor Core 算力与高热设计功耗（TDP）仍处于严重欠利用状态，真正决定 Decode 吞吐的是 HBM 带宽与显存容量。

由此，Splitwise 将数据中心划分为三个协同资源池：
1. **Prompt Pool**（高算力旗舰卡，如 H100）：专攻计算密集型 Prefill，用峰值 Tensor Core 算力压低 TTFT；
2. **Token Pool**（高带宽/能效比低成本卡，如 A100 或带宽优化型加速器）：专攻访存密集型 Decode，省去为闲置算力支付的资本开支与供电配额；
3. **Mixed Pool**（弹性混合池）：同时承担 Prompt 与 Token 任务，充当动态缓冲垫，吸收突发流量峰谷以缓解静默池的局部过载或闲置。

**ISCA '24 实测收益**：在吞吐、硬件成本与机柜功耗三维约束下，Splitwise 相比传统同置部署实现了**降低 $20\%$ 硬件成本的同时提升 $1.4\times$ 吞吐**，或在**相同成本与功耗预算下实现高达 $2.35\times$ 的吞吐提升**。

### 3.2 逐层异步流水线 KV 传输与精确带宽隐藏阈值推导

若等待 P 实例算完模型全部 $n_{\text{layers}}$ 层再统一发送 KV Cache，通信耗时将完整叠加在 TTFT 上。Splitwise（以及后续 NVIDIA NIXL）设计了**逐层异步流水线协议**（Layer-Wise Pipelined KV Transfer）：当 P 实例刚算完第 $l$ 层的 K/V 投影，后台立即经由 InfiniBand / RoCE / NVLink 将第 $l$ 层 KV 异步推送到目标 D 实例，与 P 实例计算第 $l+1$ 层完全并行重叠。

```text
时间轴 ──▶
P-Instance 计算:  [ L1 ] [ L2 ] [ L3 ] ... [ L_n ]
                     │      │      │          │
后台异步 KV 传输:       [ T1 ] [ T2 ] ... [T_{n-1}] [ T_n ]
                        ▲                            ▲
                        └── 前 n-1 层与计算 100% 重叠  └── 关键路径仅暴露最后一层 T_n
```

<div class="formula-card">

<div class="box-label">公式推导 · 逐层流水线 100% 隐藏通信的最小单卡网卡带宽阈值 $B_{\text{nic}}^*$</div>

设模型总参数量 $P$、总层数 $n_{\text{layers}}$、隐藏维度 $d_{\text{model}}$、单 Token 全层 KV 字节数 $s_{\text{kv}}$；Prefill 实例采用 $T$ 卡张量并行（单卡有效算力 $F_{\text{gpu}}$、单卡有效对外互联带宽 $B_{\text{nic}}$），处理长度为 $L_{\text{in}}$ 的 Prompt。

**1. 单层 Prefill 计算耗时 $t_{\text{layer}}^{\text{prefill}}$**：
单层线性层参数约 $P / n_{\text{layers}}$，FLOPs 为 $2(P / n_{\text{layers}}) L_{\text{in}}$；在 FlashAttention 因果下三角掩码（跳过上三角无效计算）下，单层因果注意力计算量约 $2 d_{\text{model}} L_{\text{in}}^2$（注：若按无掩码全矩阵上界估算则为 $4 d_{\text{model}} L_{\text{in}}^2$）。均摊到 $T$ 张卡后：

$$t_{\text{layer}}^{\text{prefill}} \approx \frac{2 (P / n_{\text{layers}}) L_{\text{in}} + 2 d_{\text{model}} L_{\text{in}}^2}{T \cdot F_{\text{gpu}}}$$

**2. 单层 KV 异步传输耗时 $t_{\text{layer}}^{\text{xfer}}$**：
单层 KV 总字节数为 $(s_{\text{kv}} / n_{\text{layers}}) L_{\text{in}}$，在 $T$ 卡张量并行下各卡持有 $1/T$ 份 KV 头分片并经各自独立网卡并发发送（聚合带宽 $T \cdot B_{\text{nic}}$）：

$$t_{\text{layer}}^{\text{xfer}} = \frac{(s_{\text{kv}} / n_{\text{layers}}) L_{\text{in}}}{T \cdot B_{\text{nic}}}$$

**3. 流水线无停顿隐藏条件**：要让第 $l$ 层传输在第 $l+1$ 层计算结束前完成，必须满足 $t_{\text{layer}}^{\text{xfer}} \le t_{\text{layer}}^{\text{prefill}}$：

$$\frac{(s_{\text{kv}} / n_{\text{layers}}) L_{\text{in}}}{T \cdot B_{\text{nic}}} \le \frac{2 (P / n_{\text{layers}}) L_{\text{in}} + 2 d_{\text{model}} L_{\text{in}}^2}{T \cdot F_{\text{gpu}}}$$

两边同乘 $T \cdot n_{\text{layers}} / L_{\text{in}}$，张量并行度 $T$ 与一层因子 $n_{\text{layers}}$ 全部消去，解出**最小单卡有效互联带宽阈值 $B_{\text{nic}}^*$**：

$$B_{\text{nic}} \ge B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 2 n_{\text{layers}} d_{\text{model}} L_{\text{in}}}$$

（若采用全矩阵注意力 $4 d_{\text{model}} L_{\text{in}}^2$ 上界，分母第二项系数为 $4$，数值相差约 $10\%$。）

**4. 关键路径上实际暴露的额外通信延迟**：
对于任意给定的 $t_{\text{layer}}^{\text{xfer}}$ 与 $t_{\text{layer}}^{\text{prefill}}$，流水线在第 $1$ 层之后每层最多累积 $\max(0,\; t_{\text{layer}}^{\text{xfer}} - t_{\text{layer}}^{\text{prefill}})$ 的气泡，加上无法与后续计算重叠的第 $n_{\text{layers}}$ 层，总暴露延迟为：

$$T_{\text{exposed}} = \max\!\left(0,\; (n_{\text{layers}} - 1)\!\left(t_{\text{layer}}^{\text{xfer}} - t_{\text{layer}}^{\text{prefill}}\right)\right) + t_{\text{layer}}^{\text{xfer}}$$

**直觉结论**：对于现代 GQA 70B 模型（$s_{\text{kv}} = 320\text{ KiB/tok}$，$P = 70\text{B}$），即便单卡有效算力高达 $F_{\text{gpu}} = 500\text{ TFLOPS}$，$B_{\text{nic}}^*$ 也仅约 **$1.0\text{ GB/s}$**！只要集群具备标准 InfiniBand（$50\text{ GB/s/卡}$）或机内 NVLink（$450\text{ GB/s/卡}$），$B_{\text{nic}} \gg B_{\text{nic}}^*$，前 $n_{\text{layers}} - 1$ 层的跨机 KV 传输被 **$100\%$ 隐藏**，TTFT 仅多付出最后一层约 $0.3\text{ ms}$ 的尾延迟。

</div>

---

## 四、必读材料二：NVIDIA Dynamo 与 NIXL（2025）

**文献与定位**：NVIDIA Developer Blog (2025), *Introducing NVIDIA Dynamo: A Low-Latency Distributed Inference Framework for Scaling Reasoning AI Models*。开源分布式推理框架，面向超大规模多节点集群（H100 集群与 GB200 NVL72 机柜级 NVLink 域），原生兼容 **TensorRT-LLM**、**vLLM** 与 **SGLang** 后端。

### 4.1 从学术原型到推理大模型生产集群的三大鸿沟

随着 DeepSeek-R1、o1/o3 等**推理大模型**（Reasoning AI Models，单请求思维链 CoT 动辄生成数千至数万 Token）与多步 Agentic 工作流普及，把静态 DistServe 推向千卡集群暴露出三道刚性鸿沟：

1. **动态负载剧烈漂移**：白天业务可能是长文档 RAG（$L_{\text{in}} \gg L_{\text{out}}$），夜间转为长链推理与代码规划（$L_{\text{out}} \gg L_{\text{in}}$）；静态 $N_P : N_D$ 配比必然导致大比例 GPU 搁浅。
2. **前缀缓存局部性被破坏**：多轮 Agent 调用存在大量重叠的系统提示词与工具定义前缀；传统的无状态轮询（Round-Robin）或最短队列路由会把共享前缀的请求打散到不同 P-Worker，摧毁 Radix / Prefix KV Cache 命中率。
3. **NCCL 集合通信原语与推理弹性天然冲突**：NCCL 的 `Communicator` 要求全部 Rank 同步初始化并维持强一致通信状态机。在千卡分离集群中，任意单节点故障或弹性扩缩容都会迫使全局通信域阻塞重建；同时 NCCL 仅覆盖 GPU-to-GPU 路径，无法原生打通 Host DRAM 与 NVMe SSD 分层 KV 存储。

### 4.2 NVIDIA Dynamo 四大核心支柱

```text
                         ┌──────────────────────────────────────────────┐
                         │  SLA-Driven Inference Planner (闭环控制平面)  │
                         │  采集 TTFT / ITL / 队列深度 / (L_in, L_out)   │
                         │  ──▶ 动态扩缩容 & 在线 Re-role (P ◀──▶ D)     │
                         └───────────────────────┬──────────────────────┘
                                                 │ 调度指令 (K8s Grove Operator)
客户端请求 ──▶ ┌─────────────────────────────┐   │
              │  KV-Aware Smart Router      │◀──┼────────── 全局 KVBM 块哈希索引
              │  权衡 前缀命中收益 vs 队列长度 │   │
              └──────────────┬──────────────┘   │
                             ▼                  ▼
         ┌─────────────────────────────────────────┐       ┌──────────────────────────────────┐
         │   Prefill Worker Pool (低 TP + 高 DP)    │       │  Decode Worker Pool (大 Batch)    │
         │   [短 Prompt 可走本地直跑，长 Prompt 卸载]  │       │  [GB200 NVL72 高带宽 TP/EP]      │
         └───────────────────┬─────────────────────┘       └────────────────▲─────────────────┘
                             │                                              │
                             └═══════ NIXL 零拷贝单边异步数据面 ══════════════┘
                                (CUDA IPC / NVLink / GPUDirect RDMA / PCIe / NVMe-oF)
```

#### 支柱一：Disaggregated P/D Serving 与 Worker 生命周期编排
- **独立拓扑与动态卸载阈值**：P-Pool 与 D-Pool 独立配置并行策略（例如在 GB200 NVL72 大 NVLink 域内为 Decode 配置高带宽 TP/EP，而在多节点 H100 上为 Prefill 配置低 TP + 高 DP），并支持**动态路由阈值**——极短 Prompt 直接在本地完成以省去跨池控制与传输开销，长 Prompt 才路由至专用 P-Worker。
- **Kubernetes 原生编排**：配合 **Grove Operator** 实现跨机架与 NVLink 域的拓扑感知成组调度（Gang Scheduling），完整管控 Worker 从冷启动拉取权重、向全局 **KV Block Manager**（KVBM）注册显存池，到负载切换时进入优雅排空（Drain）与角色切换（Re-role）的全生命周期。

#### 支柱二：SLA-Driven Inference Planner（SLA 驱动闭环规划器）
- Planner 作为集群级闭环控制器，持续采集各 Worker 的实时 TTFT、ITL/TPOT 分位数、P/D 队列深度、KV 显存水位以及滑动窗口内的 $(L_{\text{in}}, L_{\text{out}})$ 分布。
- 依托在线排队与性能模型，Planner 实时计算当前流量下的最优 P/D 配比，自动触发实例扩缩容或将闲置 P-Worker 在线 **Re-role** 为 D-Worker（反之亦然），同时引入滑动窗口预测与滞回阈值（Hysteresis）防止瞬时毛刺引起震荡（Thrashing）。

#### 支柱三：KV-Aware Smart Router（KV 感知智能路由器）
- Smart Router 通过全局 KVBM 实时追踪集群内所有 P-Worker 缓存的 KV 块哈希树（Block-Hash / Radix Tree）。
- 当请求 $r$（总输入长度 $L_{\text{in}}(r)$）到达时，设其在候选节点 $w \in \mathcal{W}_P$ 上命中的前缀长度为 $L_{\text{hit}}(r, w)$，路由器求解如下加权目标：

$$w^* = \arg\min_{w \in \mathcal{W}_P} \Big[ \alpha \cdot T_{\text{prefill}}\!\big(L_{\text{in}}(r) - L_{\text{hit}}(r, w)\big) + (1 - \alpha) \cdot T_{\text{queue}}(w) \Big]$$

- **热点自动扩散**：若命中全量前缀，未命中长度为 $0$，可直接跳过 Prefill；若某个极热门系统提示词集中在单一 Worker 导致其队列延迟 $T_{\text{queue}}(w)$ 飙升，权衡系数 $\alpha$ 会自动将后续请求导向次优空闲节点，自然完成热前缀的多副本扩散（关于分布式前缀路由的深入理论将在 [Lecture 14](../lec14-routing-balancing/) 的 *Preble* 中展开）。

#### 支柱四：NIXL（NVIDIA Inference Transfer Library）
**NIXL** 是 Dynamo 专为分布式推理数据面打造的**非阻塞、异步、零拷贝点对点传输库**：
1. **统一多介质传输抽象**：自动探测硬件拓扑并选择线速路径——机内/NVL72 机柜内走 **CUDA IPC / NVLink / NVSwitch**；跨节点走 **GPUDirect RDMA over InfiniBand / RoCE / UCX**；分级卸载与冷存储走 **PCIe**（GPU HBM $\leftrightarrow$ Host DRAM）、**NVMe-oF** 及分布式对象存储。
2. **解耦计算通信与非对称 Scatter-Gather**：完全绕开 CPU 中转与 NCCL 全局集合同步栅栏；针对非对称并行布局（例如从 `TP=2` 的 P-Worker 向 `TP=8` 的 D-Worker 传输 KV），原生提供细粒度页级 **Scatter-Gather**（散聚）异步单边读写。
3. **故障域隔离与计算重叠**：Worker 无需暂停当前前向即可后台推进传输；任意单节点扩缩容或崩溃仅回收对应的点对点内存注册句柄，绝不阻塞集群其余节点。

<div class="intuition-box">

<div class="box-label">交互实验 · DistServe / Dynamo 节点配比漂移与跨池传输测算</div>

下方交互器基于 **Llama-3 70B**（GQA 8:1，BF16，$s_{\text{kv}} = 320\text{ KiB/tok}$）与 8 节点集群的相对算力/带宽需求模型（P 侧相对权重 $L_{\text{in}} / 4000$，D 侧相对权重 $L_{\text{out}} / 600$），实时测算单请求 KV 体积、非流水线传输延迟与建议 `P:D` 节点配比。请按以下两组参数动手观察相变规律：

1. **实验 A（昼夜负载漂移：RAG $\to$ 长链 CoT）**：保持带宽为 `200 GB/s`，先将输入设为 `L_in = 16384`、输出设为 `L_out = 128`（典型企业 RAG），观察建议配比强烈偏向 P 池（`7P : 1D`）；随后切换为 `L_in = 1024`、`L_out = 4096`（典型推理模型长思维链），观察配比剧烈翻转为 `1P : 7D`。这直观说明了为什么静态 DistServe 必然面临资源搁浅，而 Dynamo 的 SLA Planner 不可或缺。
2. **实验 B（跨机互联带宽与流水线必要性）**：固定 `L_in = 8192`、`L_out = 512`（单请求 KV 达 `2560 MB`），将带宽从 `450 GB/s`（NVLink，仅 `5.6 ms`）逐步拉低至 `50 GB/s`（单口 IB，飙升至 `50.0 ms` 触发黄色告警）。一旦非流水线传输超过数十毫秒，必须启用 Splitwise / NIXL 的逐层异步流水线掩盖，否则传输延迟将直接裸露在 TTFT 上。

</div>

<div data-widget="cs349d-pd-goodput"></div>

---

## 五、选读论文二：Sarathi-Serve（OSDI 2024）与核心架构辩论

**文献出处**：Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, Ramachandran Ramjee (Georgia Tech / Microsoft Research India), *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, USENIX OSDI 2024.

在引入跨机 RDMA 传输、KV 路由与动态扩缩容控制面之前，系统架构师必须先回答一个尖锐的基准问题：**如果不做物理分离，仅在单引擎同置（Colocated）架构内重新设计调度器，究竟能把吞吐-延迟权衡推到多远？**

### 5.1 生成停顿（Generation Stalls）与 Chunked Prefills 搭便车机制

Sarathi-Serve 首先指出传统连续批处理在并发流下面临的两难困境：
- **Prefill-Prioritizing**（预填充优先）：新请求一到达即完整执行 Prefill，虽压低排队 TTFT，但长 Prompt 的单次迭代会把在途所有 Decode 请求冻结数百毫秒，引发剧烈且不可预测的**生成停顿**（Generation Stalls），击穿 TBT / TPOT P99 SLO；
- **Decode-Prioritizing**（解码优先）：推迟新请求直至在途 Decode 缩减，既打爆新请求 TTFT，又让 Decode 长期停留在低算力利用率的访存受限区。

Sarathi-Serve 以两项协同机制破解这一困局：

1. **分块预填充**（Chunked Prefills）：将长度为 $L_{\text{in}}$ 的长 Prompt 切分为若干个大小不超过 $C$ 的子块，分散到连续多个迭代步中执行。这不仅把单步计算尖峰平滑成均匀迭代，在多机流水线并行（PP）下还能用**均匀批次**（Uniform Batches）大幅压缩阶段间气泡（Pipeline Bubbles），同时将单步激活显存峰值从 $O(L_{\text{in}})$ 压低至 $O(C)$。
2. **Token 预算无停顿批处理**（Stall-Free Batching with Token Budget $\tau$）：
   - 调度器为每次前向迭代设定严格的总 Token 上限 $\tau$；
   - **第一步**优先装入全部 $B_d$ 条活跃 Decode 请求（消耗 $B_d$ 个预算）；
   - **第二步**若 $\tau - B_d > 0$，从等待或预填充中的 Prompt 截取长度 $C = \min(L_{\text{rem}}, \tau - B_d)$ 的 Prefill Chunk 拼入同一混合批次（Hybrid Batch）。
   - **“搭便车”（Piggybacking）的硬件本质**：独立跑 $B_d$ 个 Decode Token 时，GPU 必须从 HBM 完整读取一遍 $2P$ 字节模型权重，但 Tensor Core 大量空转；将 $C$ 个 Prefill Token 拼入同一批次后，总活跃 Token 数 $B_d + C$ 逼近或跨过 $I_{\text{ridge}}$，**模型权重只需从 HBM 读取一次即可同时完成 Decode 与 Prefill 分块计算**，Decode 近似“免费”搭上了 Prefill 的算力便车，而单步总延迟被严格封顶在 $T_{\text{iter}}(\tau)$ 以内。

**OSDI '24 实测收益**：在严格 TBT 延迟 SLO 约束下，Sarathi-Serve 在单卡 A100 上为 Mistral-7B 提升最高 **$2.6\times$** 有效服务容量，在双卡 A100 上为 Yi-34B 提升 **$3.7\times$**，在多卡流水线并行 Falcon-180B 上提升 **$5.6\times$**。其 **Chunked Prefill + Token Budget** 已被 vLLM V1、SGLang 与 TensorRT-LLM 全面采纳为默认同置调度底座。

### 5.2 核心辩论：同置 Chunked Prefill vs 物理 PD 分离的定量边界

既然 Sarathi-Serve / vLLM V1 已经消除了长 Prefill 停顿且**零跨机 KV 传输、零池化配比搁浅**，生产集群究竟在什么条件下才值得付出工程复杂度切换到 DistServe / Dynamo 物理分离？

先从真实硬件时间轴直观对比三种范式的执行切片：

```text
(1) 传统同置连续批处理 (Orca / 早期 vLLM):
    GPU 0..7: [ Decode B_d ][====== 完整长 Prefill (300ms) ======][ Decode B_d ]
                            |<------- TPOT 严重停顿违约! ------->|

(2) 同置 Chunked Prefill (Sarathi-Serve / vLLM V1, Token Budget = τ):
    GPU 0..7: [D + Chunk1][D + Chunk2][D + Chunk3][D + Chunk4] ...
               └─ 每步 <= T_iter(τ), 但第 k 块须重读前 k-1 块 KV, 且 P/D 绑定同一 (TP, PP)

(3) 物理 PD 分离 + 逐层异步流水线 (DistServe / Splitwise / Dynamo NIXL):
    P-Pool (TP=2, H100):  [ L1 ][ L2 ][ L3 ] ... [ L_n ]  (零 Decode 干扰, 算力全满)
                            │     │     │           │
        NIXL 异步推送 KV ───┴──►──┴──►──┴──► ... ───┴──►  (前 n-1 层与计算 100% 重叠)
                            ▼     ▼     ▼           ▼
    D-Pool (TP=4, 大Batch): [============= 高并发持续 Decode 循环 =============]
```

下面推导 Chunked Prefill 的**双重坍塌阈值**以及两种架构的**精确交叉判决不等式**：

<div class="formula-card">

<div class="box-label">公式推导 · Chunked Prefill 坍塌阈值、KV 历史重读膨胀与最终交叉不等式</div>

**1. 严苛 TPOT 下的分块尺寸坍塌 $C_{\max}$**：
设引擎采用 $T$ 卡张量并行（单卡有效算力 $F_{\text{gpu}}$），当前已有 $B_d$ 条活跃 Decode 请求（纯 Decode 步耗时 $t_{\text{decode}}(B_d)$），业务要求单步延迟不超过 $S_{\text{TPOT}}$。留给 Prefill 分块线性计算的时间余量为 $\Delta t = S_{\text{TPOT}} - t_{\text{decode}}(B_d)$，由此反推单步允许塞入的最大分块尺寸：

$$C_{\max} \approx \left\lfloor \frac{\big(S_{\text{TPOT}} - t_{\text{decode}}(B_d)\big) \cdot T \cdot F_{\text{gpu}}}{2 P} \right\rfloor$$

当 $S_{\text{TPOT}}$ 极严苛（如 $\le 15\text{–}20\text{ ms}$）且在线并发 $B_d$ 较高时，$C_{\max}$ 被迫压缩至 $C_{\max} < I_{\text{ridge}}$（例如 $< 256$ tokens）。此时同置方案同时触发**双重劣化**：每个微小 Chunk 跌出 Compute-Bound 区间导致算力效率下滑，同时分块数 $K$ 暴涨触发严重的 KV 历史重读。

**2. 分块预填充的额外历史 KV 重读量推导**：
长度为 $L_{\text{in}}$ 的 Prompt 被切为 $K = \lceil L_{\text{in}} / C \rceil$ 个分块（为简明计设 $L_{\text{in}} = K C$）。处理第 $k$ 个分块（$k = 1, 2, \dots, K$）时，注意力算子除了计算当前块内自注意力外，必须从 HBM **重新读取**前 $k - 1$ 个已落盘分块的全部历史 KV Cache，共 $(k - 1) C$ 个 Token。累加全部 $K$ 个分块产生的额外 HBM 读取总量：

$$V_{\text{KV}}^{\text{extra}} = \sum_{k=1}^{K} (k - 1) C \cdot s_{\text{kv}} = C \cdot s_{\text{kv}} \sum_{m=0}^{K-1} m = C \cdot s_{\text{kv}} \cdot \frac{K(K - 1)}{2} = \frac{K - 1}{2} \cdot L_{\text{in}} \cdot s_{\text{kv}}$$

- 当 $K = 1$（不分块）时，$V_{\text{KV}}^{\text{extra}} = 0$；
- 当 $K = 16$ 时，$\frac{K-1}{2} = 7.5$——GPU 被迫从 HBM 把整条 Prompt 的历史 KV 额外反复读取 **7.5 遍**！这笔访存耗时 $\Delta T_{\text{reread}} = \frac{K - 1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}}$ 会直接拖慢 TTFT 并挤占同期 Decode 的 HBM 带宽。

**3. 最终交叉判决不等式（PD 分离 vs 同置 Chunked Prefill）**：
综合 PD 分离的暴露通信延迟 $T_{\text{exposed}}$、动态配比失衡带来的资源搁浅损耗 $\Delta T_{\text{strand}}$，对比同置分块的历史 KV 重读耗时与强制共享 `(TP, PP)` 拓扑/显存耦合带来的有效容量折损 $\Delta T_{\text{couple}}$，**物理 PD 分离在每卡 Goodput 上严格胜出同置 Chunked Prefill 的条件为**：

$$T_{\text{exposed}}\!\left(L_{\text{in}}, B_{\text{nic}}\right) + \Delta T_{\text{strand}}(N_P, N_D) \;<\; \frac{K - 1}{2} \cdot \frac{L_{\text{in}} s_{\text{kv}}}{T \cdot B_{\text{HBM}}} + \Delta T_{\text{couple}}\!\left(S_{\text{TTFT}}, S_{\text{TPOT}}\right)$$

</div>

### 5.3 Goodput SLA 可行域图谱与四篇系统全景对照

在 $(S_{\text{TTFT}}, S_{\text{TPOT}})$ 二维约束平面上，同置系统在左下角双严苛区间出现帕累托边界坍塌，而 PD 分离凭借零跨阶段干扰与独立 `(TP, PP)` 显著扩张了可行域：

```text
TPOT 约束 (ms/token, 越向下越严苛)
  ▲
  │   [宽松 SLO 区间] 双方均可轻松达标
  │   (同置 Chunked Prefill 性价比极高，省去 RDMA 与配比控制面复杂度)
  │  ┌──────────────────────────────────────────────────────────
  │  │  Colocated (vLLM V1 / Sarathi-Serve) 可行域边界
  │  │  (受限于并行拓扑耦合 + C_max 缩水导致的 KV 重读膨胀)
  │  ▼
100ms├────────────────────┐
  │                       │╲
  │   【PD 分离专属优势区】│  ╲  DistServe / Dynamo 扩张后的可行域
  │   (双严苛 SLO 区间：  │    ╲ (P/D 独立并行 + 零干扰 + 逐层 NIXL 流水)
  │    7.4× 更高 Goodput /│      ╲
  │    12.6× 更紧 SLO)    │        ╲
 20ms├────────────────────┴─────────┴───────────────────────────►
     0                  200ms        1000ms            TTFT 约束 (ms)
```

#### 四篇核心论文横向全景对照

| 系统 / 论文 | 架构路线 | 核心优化目标 | 并行与硬件编排策略 | KV 传输 / 缓存机制 | 核心权衡与适用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DistServe** (OSDI '24) | 物理 PD 分离 | 给定 $(S_{\text{TTFT}}, S_{\text{TPOT}})$ 最大化**每卡 Goodput**（$7.4\times$ 吞吐 / $12.6\times$ 更紧 SLO） | P/D 独立 `(TP, PP)` 协同搜索与分析仿真器；低跨机带宽下采用 **Stage-Aligned Placement** | 整段或异步 P2P 跨池传输（机内 NVLink / 跨机 IB） | 依赖静态稳态配比，面对昼夜负载漂移易发生资源搁浅 |
| **NVIDIA Dynamo** (2025) | 物理 PD 分离（生产级） | 推理模型（长 CoT）与多轮 Agent 的**低延迟 + 弹性 SLA** | 独立 P/D 池 + **SLA-Driven Planner** 动态 Re-role + K8s Grove 拓扑调度 | **NIXL** 非阻塞零拷贝散聚直传 + **KV-Aware Router**（KVBM 哈希） | 需解决 Re-role 权重冷启动、Drain 排空与缓存雪崩控制 |
| **Splitwise** (ISCA '24) | 物理 PD 分离（异构池） | **吞吐 / TCO 成本 / 机柜功耗**三维联合优化（同预算 $2.35\times$ 吞吐） | Prompt 池（H100）+ Token 池（A100/低功耗卡）+ 弹性 **Mixed Pool** | **逐层异步流水线传输**（Layer $l$ 传输与 Layer $l+1$ 计算重叠） | 依赖高速跨机背板（IB/RoCE），适合大规模异构数据中心 |
| **Sarathi-Serve** (OSDI '24) | 同置混批（Colocated） | 消除 **Generation Stalls**，守住 TBT/TPOT（容量最高 $5.6\times$） | 统一 `(TP, PP)`，Token Budget $\tau$ 搭便车 + 均匀批次消减 PP 气泡 | 零跨机传输，但存在 $\approx \frac{K-1}{2}\times$ 历史 KV HBM 重读 | 小集群/低速网卡首选；极严苛 TPOT 下因 $C_{\max} < I_{\text{ridge}}$ 坍塌 |

#### 工程选型决策矩阵

| 业务与集群特征 | 推荐架构路线 | 核心工程依据 |
| :--- | :--- | :--- |
| **中小集群（1–8 卡单机）**、低速以太网（如 10 GbE） | **同置 Chunked Prefill**（Sarathi-Serve / vLLM V1） | 跨机带宽 $B_{\text{nic}} < B_{\text{nic}}^*$，拆池通信反噬 TTFT；同置零传输且无配比搁浅 |
| **极短输出任务**（$L_{\text{out}} \ll L_{\text{in}}$，如分类、单字段抽取） | **同置 Chunked Prefill** | 搬运海量 KV 仅换取极少解码步，无法摊销传输与控制平面开销 |
| **多节点高速互联（IB / GB200 NVL72）+ 严苛双 SLO** | **物理 PD 分离**（DistServe / NVIDIA Dynamo） | 根除跨阶段干扰并独立优化 P/D 并行度；$B_{\text{nic}} \gg B_{\text{nic}}^*$ 时逐层流水零暴露延迟 |
| **长思维链 CoT 推理 / 多轮共享前缀 Agent 集群** | **NVIDIA Dynamo**（KV-Aware Router + NIXL + Planner） | 长输出完美摊销一次 KV 迁移；前缀路由保命中率；Planner 平滑昼夜漂移 |
| **受限于机柜供电上限与 TCO 成本的超大推理中心** | **Splitwise 异构池化**（H100 P-Pool + A100 D-Pool + Mixed） | 避免昂贵 H100 算力空转在访存受限 Decode 上，兼顾功耗与成本最优 |

<div class="takeaway">

**架构师选型三问检查表**：在决定从单引擎 Chunked Prefill 迁移到物理 PD 分离前，先做三项定量核验：（1）集群跨节点单卡有效带宽是否显著大于 $B_{\text{nic}}^*$（现代 GQA 70B 约 $1\text{ GB/s/卡}$）？（2）业务 TPOT SLO 是否严苛到把分块尺寸 $C_{\max}$ 压穿硬件拐点 $I_{\text{ridge}}$？（3）平均输出长度 $L_{\text{out}}$ 是否足够长以摊销控制面与 KV 迁移开销？三项至少满足两项，物理分离才能稳定跑赢调优良好的同置引擎。

</div>

---

## 六、课程实验 `CS349D-MiniEngine` 衔接与深度推导自测

本讲理论直接映射到课程自研推理引擎 `CS349D-MiniEngine` 的三个演进节点，并为后续 [Lecture 09](../lec09-context-management/)（Mooncake 以 KV Cache 为中心的分离式存储池）与 [Lecture 12](../lec12-moe-serving/)（MegaScale-Infer 注意力/专家解耦）奠定基础：

- **[Milestone 1（连续批处理）](../milestone1-batching/)**：实现迭代级 `step()` 后，只要在压测中混入一条长 Prompt，Phase 1 的完整 Prefill 会把 Phase 2 在途 Decode 延迟瞬间拉高数倍——这正是 Sarathi-Serve 刻画的 **Generation Stall** 与 DistServe 批判的跨阶段干扰。
- **[Milestone 3（Chunked Prefill & Radix Cache）](../milestone3-chunked-radix/)**：通过 `--prefill-chunk-size N` 在单卡 L4（24 GB 显存）上直接落地 Sarathi-Serve 核心原语，将 SwiGLU 中间层与 FP32 RMSNorm 的瞬时激活峰值从 $O(L_{\text{in}})$ 压至 $O(C)$ 以防止 CUDA OOM，同时体验分块预填充与 `radix_cache.py` 页对齐前缀复用之间的协同边界。
- **[Milestone 4（高阶赛道）](../milestone4-advanced/)**：在双卡或多进程环境中，开放赛道（Track 3）可直接基于 ZeroMQ / NCCL / 共享显存原型实现简版 P/D 分离实例池与逐层 KV 迁移流水线。

{% details 思考题 1：Chunked Prefill 的 Token Budget 上限、KV 历史重读与 L4 显存边界（衔接 MiniEngine M3） %}

**题目**：在 `CS349D-MiniEngine` Milestone 3 指定硬件 **NVIDIA L4**（显存 $24\text{ GB}$，带宽 $B_{\text{HBM}} = 300\text{ GB/s}$，有效 BF16 算力 $F_{\text{gpu}} = 120\text{ TFLOPS}$）上部署 BF16 精度 `Qwen/Qwen3-8B`（$P = 8\text{B},\; n_{\text{layers}} = 36,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128$）。现有长度为 $L_{\text{in}} = 8192$ 的 Prompt 到达：

1. 计算单 Token 全层 KV 体积 $s_{\text{kv}}$ 及整条 Prompt 对应的完整 KV 大小；
2. 若在途已有 $B_d = 16$ 条 Decode 请求（纯 Decode 步耗时 $t_{\text{decode}} = 22\text{ ms}$），业务要求 $S_{\text{TPOT}} \le 50\text{ ms}$，估算单步允许塞入的最大 Prefill Chunk 尺寸 $C_{\max}$；
3. 分别计算 `--prefill-chunk-size` 设为 $C = 512$（$K = 16$ 块）与 $C = 2048$（$K = 4$ 块）时额外产生的 KV 历史重读总量与纯 HBM 耗时增量，并说明为何不能把 $C$ 设为极小值（如 `64`）或极大值（如 `8192`）。

**参考解析**：

1. **单 Token KV 与完整 Prompt KV 体积**：

   $$s_{\text{kv}} = 2 \times 36 \times 8 \times 128 \times 2\text{ B} = 147{,}456\text{ B} = 144\text{ KiB/token}$$

   $$V_{\text{KV}}(8192) = 8192 \times 144\text{ KiB} = 1{,}179{,}648\text{ KiB} = 1.125\text{ GiB} \approx 1.208\text{ GB}$$

2. **TPOT 约束下的最大分块尺寸 $C_{\max}$**：
   剩余可用于 Prefill Chunk 线性层计算的时间预算为 $\Delta t = 50 - 22 = 28\text{ ms}$。代入公式：

   $$C_{\max} \approx \left\lfloor \frac{\Delta t \cdot F_{\text{gpu}}}{2 P} \right\rfloor = \left\lfloor \frac{0.028\text{ s} \times 1.2 \times 10^{14}\text{ FLOP/s}}{2 \times 8 \times 10^9\text{ FLOPs/tok}} \right\rfloor = \left\lfloor \frac{3.36 \times 10^{12}}{1.6 \times 10^{10}} \right\rfloor = \mathbf{210\text{ tokens}}$$

   此时 $C_{\max} = 210$ 已远低于 L4 的硬件拐点 $I_{\text{ridge}}^{\text{L4}} = 120\text{ TFLOPS} / 300\text{ GB/s} = 400\text{ FLOPs/Byte}$，算子退回带宽受限区间。

3. **KV 历史重读增量与上下界工程分析**：
   代入 $V_{\text{KV}}^{\text{extra}} = \frac{K - 1}{2} V_{\text{KV}}(L_{\text{in}})$：
   - **$C = 512$**（$K = 16$）：$V_{\text{KV}}^{\text{extra}} = 7.5 \times 1.208\text{ GB} = \mathbf{9.06\text{ GB}}$，纯 HBM 额外耗时 $\frac{9.06}{300} \approx \mathbf{30.2\text{ ms}}$；
   - **$C = 2048$**（$K = 4$）：$V_{\text{KV}}^{\text{extra}} = 1.5 \times 1.208\text{ GB} = \mathbf{1.81\text{ GB}}$，纯 HBM 额外耗时 $\frac{1.81}{300} \approx \mathbf{6.0\text{ ms}}$；
   - **极小 vs 极大边界**：若 $C = 64$（$K = 128$），历史 KV 重读飙升至 $63.5 \times 1.208 \approx 76.7\text{ GB}$（纯读取超 $255\text{ ms}$），且伴随 $128\times$ 的内核启动与调度开销；反之若 $C = 8192$（不分块），不仅会在并发多条长请求时引发 $O(L_{\text{in}})$ 瞬时 SwiGLU/RMSNorm 激活张量击穿 L4 仅剩约 $3\text{ GB}$ 的动态显存余量触发 CUDA OOM，还会制造数百毫秒级 Generation Stall。

{% enddetails %}

{% details 思考题 2：逐层流水线带宽阈值 $B_{\text{nic}}^*$ 与 10 GbE 低速网络反噬定量推导 %}

**题目**：部署 **Llama-3 70B**（$P = 70\text{B},\; n_{\text{layers}} = 80,\; n_{\text{kv\_heads}} = 8,\; d_{\text{head}} = 128,\; d_{\text{model}} = 8192$，BF16 下 $s_{\text{kv}} = 327{,}680\text{ B/tok}$）。Prefill 实例采用 $T = 4$ 张 H100 张量并行（单卡有效算力 $F_{\text{gpu}} = 500\text{ TFLOPS}$），执行因果 FlashAttention Prefill 处理 $L_{\text{in}} = 16{,}384$ 的长 Prompt，并将 KV 迁移至独立的 4 卡 Decode 实例：

1. 若采用**非流水线阻塞传输**（80 层算完统一发送），分别计算单卡 $50\text{ GB/s}$ InfiniBand（4 卡聚合 $200\text{ GB/s}$）与 $450\text{ GB/s}$ NVLink 下的迁移耗时；
2. 若启用 **Splitwise / NIXL 逐层异步流水线**，计算前 79 层被计算 $100\%$ 隐藏所需的**最小单卡有效带宽阈值 $B_{\text{nic}}^*$**，以及 $50\text{ GB/s}$ IB 下关键路径暴露延迟；
3. 若集群退化为整机 4 卡共享一条 $10\text{ GbE}$ 以太网（有效总带宽 $1.0\text{ GB/s}$，单卡 $0.25\text{ GB/s}$），逐层流水线后仍会暴露多少通信延迟？端到端 TTFT 劣化多少倍？

**参考解析**：

1. **非流水线阻塞传输耗时**：
   全层 KV 体积 $V_{\text{KV}} = 16{,}384 \times 327{,}680\text{ B} = 5.0\text{ GiB} \approx \mathbf{5.369\text{ GB}}$。4 卡切分后每卡发送 $1.342\text{ GB}$：
   - **$50\text{ GB/s}$ IB**：$T_{\text{xfer}}^{\text{IB}} = \frac{1.342}{50} \approx \mathbf{26.8\text{ ms}}$；
   - **$450\text{ GB/s}$ NVLink**：$T_{\text{xfer}}^{\text{NVL}} = \frac{1.342}{450} \approx \mathbf{3.0\text{ ms}}$。

2. **逐层流水线带宽下界与 IB 暴露延迟**：
   线性项 $2 P = 1.40 \times 10^{11}\text{ FLOPs/tok}$，因果下三角注意力项 $2 n_{\text{layers}} d_{\text{model}} L_{\text{in}} = 2 \times 80 \times 8192 \times 16384 \approx 2.148 \times 10^{10}\text{ FLOPs/tok}$，合计 $1.6148 \times 10^{11}\text{ FLOPs/tok}$。代入阈值公式：

   $$B_{\text{nic}}^* = \frac{s_{\text{kv}} \cdot F_{\text{gpu}}}{2 P + 2 n_{\text{layers}} d_{\text{model}} L_{\text{in}}} = \frac{3.2768 \times 10^5 \times 5 \times 10^{14}}{1.6148 \times 10^{11}} \approx \mathbf{1.01\text{ GB/s}}$$

   （若按无掩码全矩阵注意力 $4 n_{\text{layers}} d_{\text{model}} L_{\text{in}}$ 计算，分母增至 $1.8295 \times 10^{11}$，$B_{\text{nic}}^* \approx 0.90\text{ GB/s}$。）
   由于 $50\text{ GB/s} \gg 1.01\text{ GB/s}$，前 79 层传输被计算完全掩盖，关键路径仅暴露最后第 80 层：

   $$T_{\text{exposed}}^{\text{IB}} = \frac{26.8\text{ ms}}{80} \approx \mathbf{0.34\text{ ms}}$$

3. **低速 10 GbE 退化反噬**：
   单卡带宽 $0.25\text{ GB/s} < 1.01\text{ GB/s}$，每层传输都慢于计算。总 Prefill 计算耗时：

   $$T_{\text{prefill}} = \frac{1.6148 \times 10^{11} \times 16{,}384}{4 \times 5 \times 10^{14}} \approx \mathbf{1.323\text{ s}} \quad (\text{单层 } t_{\text{layer}}^{\text{prefill}} \approx 16.54\text{ ms})$$

   单卡总传输耗时 $T_{\text{xfer}}^{\text{10GbE}} = \frac{1.3422}{0.25} \approx 5.369\text{ s}$（单层 $t_{\text{layer}}^{\text{xfer}} \approx 67.11\text{ ms}$）。代入暴露公式：

   $$T_{\text{exposed}}^{\text{10GbE}} = 79 \times (67.11 - 16.54) + 67.11 \approx \mathbf{4.06\text{ s}}$$

   总 TTFT 从同置的 $1.323\text{ s}$ 暴涨至 $1.323 + 4.062 = \mathbf{5.385\text{ s}}$（劣化 **$4.07\times$**；注意通信全饱和时总耗时恒等于 $t_{\text{layer}}^{\text{prefill}} + T_{\text{xfer}}$），从第一性原理证明低速网卡集群必须坚持同置 Chunked Prefill。

{% enddetails %}

{% details 思考题 3：DistServe 整数配比优化、资源搁浅损失与 Dynamo Re-role 三大工程陷阱 %}

**题目**：某集群共有 $32$ 个同构 GPU 节点（单 P 实例与单 D 实例各占 $1$ 个节点），部署 NVIDIA Dynamo 服务 Llama-3 70B。白天负载为企业 RAG（$L_{\text{in}} = 8192,\; L_{\text{out}} = 128$），单 P 节点达标速率 $\mu_P = 12\text{ req/s}$，单 D 节点达标速率 $\mu_D = 40\text{ req/s}$；晚间负载切换为长链 CoT 推理（$L_{\text{in}} = 1024,\; L_{\text{out}} = 4096$），单节点达标速率变为 $\mu_P' = 60\text{ req/s}$、$\mu_D' = 4\text{ req/s}$。

1. 依据稳态流守恒约束 $N_P \mu_P \ge \lambda,\; N_D \mu_D \ge \lambda$ 与 $N_P + N_D = 32$，求解白天与晚间的最优整数配比 $(N_P, N_D)$ 及集群最大 Goodput；若沿用白天静态配置硬扛晚间流量，有效 Goodput 暴跌多少？
2. 结合 NVIDIA Dynamo 架构，说明将部分 P 节点在线 Re-role 为 D 节点时，**NIXL** 相比 NCCL 的核心优势，以及控制面必须规避哪三大工程陷阱？

**参考解析**：

1. **最优整数配比与静态搁浅量化**：
   - **白天 RAG 负载**：令 $12 N_P = 40 (32 - N_P) \implies 52 N_P = 1280 \implies N_P \approx 24.62$。检验邻近整数解：
     - $N_P = 24,\; N_D = 8 \implies \min(24 \times 12,\; 8 \times 40) = \min(288,\; 320) = \mathbf{288\text{ req/s}}$；
     - $N_P = 25,\; N_D = 7 \implies \min(25 \times 12,\; 7 \times 40) = \min(300,\; 280) = 280\text{ req/s}$。
     故白天最优配比为 **24P : 8D**，最大 Goodput 为 **288 req/s**。
   - **晚间 CoT 负载**：令 $60 N_P = 4 (32 - N_P) \implies 64 N_P = 128 \implies N_P = 2,\; N_D = 30$。此时最大 Goodput 为 $\min(2 \times 60,\; 30 \times 4) = \mathbf{120\text{ req/s}}$。
   - **静态配比硬扛晚间的损失**：若维持 **24P : 8D** 不变，D 池仅能承载 $8 \times 4 = \mathbf{32\text{ req/s}}$（P 池能力高达 $1440\text{ req/s}$ 却超过 $97\%$ 闲置），相对 Dynamo 动态重平衡（$120\text{ req/s}$）Goodput 暴跌 **$\mathbf{73.3\%}$**（损失 **$3.75\times$**）。

2. **NIXL 优势与动态 Re-role 三大工程陷阱**：
   - **NIXL 优势**：基于无状态点对点内存注册与单边 RDMA / CUDA IPC，节点增删或角色变更不触发 NCCL 全局 Communicator 同步重建；支持非对称并行切片（如 `TP=2` $\to$ `TP=8`）的细粒度 Scatter-Gather 散聚传输，并原生打通 HBM / DRAM / NVMe 分层存储。
   - **控制面三大工程陷阱**：
     1. *权重重切分冷启动*：若 P/D 池采用不同并行度（如 `TP=2` 切为 `TP=8`），Re-role 需重新加载或跨卡 Reshard 数百 GB 模型权重，必须配合 Host DRAM 预置热切片或高速本地缓存压低切换空窗；
     2. *在途排空与前缀缓存雪崩*：切换前须先让节点进入优雅 **Drain** 状态，通知 KV-Aware Router 停止导流并吊销其在全局 KVBM 中的块哈希索引；同时避免一次性下线过多持有热前缀的 P 节点，引发剩余 P 池大面积重算雪崩；
     3. *控制环路震荡（Thrashing）*：SLA Planner 必须结合滑动窗口负载预测、最小驻留时间与滞回阈值（Hysteresis），避免瞬时流量毛刺触发反复来回 Re-role 吞噬有效算力。

{% enddetails %}
