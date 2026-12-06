---
title: Lecture 12 交互精学：MoE 大规模分布式推理的物理瓶颈与四大范式
---

在稠密大模型（Dense Transformer）时代，推理系统的核心挑战围绕“如何消除 Prefill 与 Decode 相互抢占”展开（Lecture 6 PD 分离）；但当模型演进至**稀疏混合专家（Mixture-of-Experts, MoE）**（如 DeepSeek-V3/R1、Qwen3-MoE）后，Decode 阶段内部的硬件矛盾被陡然放大：Attention 需要海量显存与显存带宽来维持历史 KV Cache，而稀疏激活的 MoE FFN 却因为 **Shrinking Batch（批大小萎缩）** 导致算术强度（Arithmetic Intensity）按 $k/E$ 断崖式坍塌。

本精学版带你从 Roofline 硬件第一性原理出发，亲手推导出 **MoE Decode 算术强度坍塌公式**，借助交互面板与硬件级时序图逐层拆解 **GShard/DeepSpeed-MoE $\to$ MegaScale-Infer $\to$ Helix Parallelism $\to$ FlashMoE** 四代范式的演进逻辑，并通过 3 道定量工程演练彻底掌握大规模 MoE 集群架构设计。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">第一性原理 · AI 坍塌</div>
    <p><strong>Shazeer et al. (2017)</strong> 埋下 Shrinking Batch 伏笔：FP16 Decode 下 Dense FFN 算术强度 $\text{AI}\approx B$，而 MoE FFN 坍塌至 $\text{AI}_{\text{FFN}}\approx \frac{B\cdot k}{E}$。</p>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">空间解耦 · Ping-Pong</div>
    <p><strong>MegaScale-Infer</strong> 物理拆分 Attention 池（$M$）与 FFN 池（$N$），汇聚全集群 token 跨越 $B_{\min}$，以微批乒乓流水与 M2N 通信隐藏跨机开销。</p>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">时分重切分 · 百万上下文</div>
    <p><strong>Helix Parallelism</strong> 在同组 $N$ 卡实现 $N=\text{TP}_A\times\text{KV-P}_A=\text{TP}_F\times\text{EP}_F$ 层内瞬时切换，消除 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制。</p>
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">单核融合 · 设备主动通信</div>
    <p><strong>FlashMoE</strong> 将路由、NVSHMEM 一侧 Dispatch/Combine 与 Grouped GEMM 融进单一持久内核，消灭 CPU 发射与同步 `All-to-All` 屏障。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span>核心公式推导：MoE Decode 算术强度坍塌（$\frac{B \cdot k}{E}$ vs. $B$）

2017 年 Shazeer et al.（`arXiv:1701.06538`）在提出 **Noisy Top-$k$ Gating** 与 **Importance / Load $\text{CV}^2$ 双辅助负载均衡损失** 的同时，便在论文第 4.1 节敏锐指出了 **Shrinking Batch Problem**：经过路由分发后，每个专家分得的局部批大小按稀疏度 $k/E$ 骤降。在现代 GPU Tensor Core 上，这一现象直接引发了灾难性的 **Roofline 算术强度坍塌**。

<div markdown="1" class="formula-card">
<div class="box-label">逐步数学推导 · 从 Dense $\text{AI} \approx B$ 到 MoE $\text{AI}_{\text{FFN}} \approx \frac{B \cdot k}{E}$</div>

设单张 GPU 的张量计算峰值为 $F_{\text{peak}}$（FLOP/s），HBM 显存带宽为 $M_{\text{bw}}$（Byte/s），则硬件 Roofline 模型的**拐点算术强度（Ridge Point）**为：

$$I^*_{\text{hw}} = \frac{F_{\text{peak}}}{M_{\text{bw}}} \quad (\text{FLOP/Byte})$$

以 NVIDIA H100 SXM（BF16/FP16）为例：$F_{\text{peak}} = 989\text{ TFLOPS}$、$M_{\text{bw}} = 3.35\text{ TB/s}$，对应 $I^*_{\text{hw}} \approx 295\text{ FLOP/Byte}$。

**Step 1：Dense FFN 的 Decode 算术强度**

考虑单个权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（每参数占 $b_w$ 字节，标准 FP16/BF16 下 $b_w = 2$，FP8 下 $b_w = 1$）。当 Decode 步同时批处理 $B$ 个 token（每激活占 $b_a$ 字节）时：
- **浮点计算量（FLOPs）**：$\text{FLOPs}_{\text{dense}} = 2 B \, d_{\text{in}} d_{\text{out}}$（乘加各算 1 次 FLOP）；
- **HBM 访存量（Bytes）**：$\text{Bytes}_{\text{dense}} = b_w d_{\text{in}} d_{\text{out}} + b_a B (d_{\text{in}} + d_{\text{out}})$。

在 Decode 典型批大小区间 $B \ll \min(d_{\text{in}}, d_{\text{out}})$ 下，读取模型权重占据绝对主导，激活读写可忽略，因此算术强度简化为：

$$\text{AI}_{\text{dense}}(B) = \frac{2 B \, d_{\text{in}} d_{\text{out}}}{b_w d_{\text{in}} d_{\text{out}} + b_a B (d_{\text{in}} + d_{\text{out}})} \approx \frac{2 B}{b_w}$$

当采用标准的 **FP16/BF16（$b_w = 2\text{ Bytes}$）** 权重时，系数恰好相消，得到极简核心规律：

$$\text{AI}_{\text{dense}}(B) \approx B \quad (\text{FLOP/Byte})$$

要让稠密 FFN 摆脱显存墙进入计算受限区（$\text{AI}_{\text{dense}} \ge I^*_{\text{hw}}$），所需的最小批大小为 $B^*_{\text{dense}} = \frac{b_w}{2} I^*_{\text{hw}}$（H100 上约为 $295$ tokens）。

**Step 2：稀疏 MoE FFN 的算术强度坍塌**

现在将稠密 FFN 替换为包含 $E$ 个路由专家、每 token 激活 Top-$k$ 个专家的 MoE 层。假设负载平衡良好，全局批大小 $B$ 产生的 $B \cdot k$ 次专家访问均匀分散到 $E$ 个专家上，则每个专家实际收到的期望 token 数为：

$$B_{\text{exp}} = \frac{B \cdot k}{E}$$

决定硬件命运的物理事实是：**只要某个专家 $e$ 被至少 $1$ 个 token 命中（$B_e \ge 1$），GPU 就必须把该专家的整套权重矩阵从 HBM 完整读取一遍**——计算量缩小为 $k/E$，但单个专家的权重搬运成本却丝毫未减！因此当绝大多数专家均被激活时，MoE FFN 的有效算术强度按稀疏比 $k/E$ 线性坍塌：

$$\text{AI}_{\text{FFN}}(B) \approx \frac{2 B_{\text{exp}}}{b_w} = \frac{2 B}{b_w} \cdot \frac{k}{E} \quad \xrightarrow{\text{FP16 } (b_w=2)} \quad \text{AI}_{\text{FFN}}(B) \approx \frac{B \cdot k}{E}$$

令 $\text{AI}_{\text{FFN}}(B) \ge I^*_{\text{hw}}$，解得 MoE FFN 进入计算受限区所需的**全局最小批大小 $B_{\min}$**：

$$B_{\min} = \frac{E}{k} \, B^*_{\text{dense}} = \frac{E}{k} \cdot \frac{b_w F_{\text{peak}}}{2 M_{\text{bw}}}$$

**震撼数值直观（DeepSeek-V3/R1 级别：$E=256, k=8 \implies E/k = 32$）**：
- 在 H100 SXM（BF16 下 $B^*_{\text{dense}} \approx 295$，或 FP8 下 $F_{\text{peak}}$ 翻倍且 $b_w=1$ 同样得到 $B^*_{\text{dense}} \approx 295$）上：

$$B_{\min} = 32 \times 295 = 9{,}440\text{ tokens}$$

- 如果使用传统同置单副本部署（批大小受 KV Cache 显存限制仅有 $B=128$），每个专家仅分得 $B_{\text{exp}} = 128 \times 8 / 256 = 4$ 个 token，$\text{AI}_{\text{FFN}} = 4\text{ FLOP/Byte}$，Tensor Core 算力利用率低至 $4 / 295 \approx 1.36\%$！

</div>

<div class="callout" markdown="1">
**系统工程核心洞察：同一层内的“冰火两重天”**

在 Decode 的每一层 Transformer 中，Attention 与 MoE FFN 对集群硬件的诉求完全南辕北辙：
- **Attention 是有状态（Stateful）且单请求独立的**：KV Cache 占用与 HBM 读量随 $B \cdot S$ 线性增长，增大批大小 $B$ 不仅**不能**提高 Attention 的算术强度，反而直接触发 HBM 容量爆炸与单步读 KV 延迟恶化。
- **MoE FFN 是无状态（Stateless）且渴望超级汇聚的**：它不依赖请求历史状态，只依赖同时喂给同一专家的 token 数量 $B_{\text{exp}}$。只有跨越 $B_{\min}$ 阈值，MoE 的推理经济性才能真正兑现。
</div>

---

## <span class="step-badge">Step 2</span>交互探索：四大 MoE 推理系统范式全景对比

围绕如何破解上述矛盾，现代分布式 MoE 推理系统演化出四种截然不同的范式：**传统同置（`GShard / DeepSpeed-MoE`）**、**空间解耦（`MegaScale-Infer`）**、**时分重切分（`Helix Parallelism`）** 以及 **单常驻核融合（`FlashMoE`）**。点击下方交互面板中的按钮切换对比：

<div data-widget="cs349d-moe-disagg"></div>

下表从**系统架构维度、并行拓扑、通信原语与硬件瓶颈**四个层面给出四大范式的结构化工程对照：

| 对比维度 | GShard / DeepSpeed-MoE（同置基准） | MegaScale-Infer（空间解耦） | Helix Parallelism（时分重切分） | FlashMoE（单常驻核融合） |
| :--- | :--- | :--- | :--- | :--- |
| **论文 / 年份** | GShard (2020) / DeepSpeed-MoE (2022) | ByteDance (`2504.02263`, 2025.04) | NVIDIA (`2507.07120`, 2025.07) | Aimuyo et al. (`2506.04667`, 2025.06) |
| **GPU 资源组织** | Attention 与 Expert 绑定在同组 GPU | 物理拆分为独立 Attention 池 ($M$) 与 Expert 池 ($N$) | 同一批 $N$ 卡高带宽域，层内按阶段切换切分语义 | 同组 GPU 内部，面向 MoE 层片上微架构融合 |
| **Attention 并行** | 与 FFN 共享 TP / DP（$\text{TP}>H_{\text{kv}}$ 时 KV 复制） | 独立池按 DP / 小 TP 水平扩展，无巨型专家占位 | $\text{TP}_A \times \text{KV-P}_A$ 序列切分 KV，$1\times$ 显存 | 依赖外层系统给定 Attention 布局 |
| **MoE FFN 并行** | 同置 TP+EP，单专家批大小受本地 KV 容量压制 | 独立高 EP+DP 池，汇聚全集群 $M$ 个池的 token | 原地切为 $\text{TP}_F \times \text{EP}_F$ 读取专家权重 | 单个 Persistent Megakernel 融合路由+Grouped GEMM |
| **核心隐藏/加速机制** | 静态 Capacity Factor 同步执行 | **Ping-Pong 微批流水** + 异构 GPU 混部 | **KVP LSE 规约 ($O(1)$ in $S$)** + **HOP-B 批间重叠** | **片上 CTA/Warp 分工** + 瓦片级 Dispatch-Compute-Combine |
| **通信原语** | 传统 NCCL `All-to-All`（Host 同步屏障） | 定制无拷贝点对点 **M2N** RDMA/NVLink 库 | NVLink 域内轻量级 LSE 规约与 All-to-All 重分布 | **设备发起一侧 NVSHMEM / RDMA Put/Get**（零填充） |
| **最佳适用战场** | 中小模型、低并发开发与单机基准 | **中短上下文、超高并发**、追求极限每美元吞吐 | **十万～百万 Token 超长上下文**、严苛实时 TTL | **单机/高速域低延迟 MoE 算子层**（消除软件栈损耗） |

---

## <span class="step-badge">Step 3</span>MegaScale-Infer（ByteDance）：空间解耦与 Ping-Pong 流水线

**MegaScale-Infer**（`arXiv:2504.02263`）在 Lecture 6 PD 分离的基础上更进一步，提出了 **层内 Attention-FFN 空间解耦（Disaggregated Expert Parallelism）**：既然 Attention 池要大容量高带宽存放 KV Cache、FFN 池要大 Batch 高算力执行专家矩阵乘，那就把两者部署在**物理隔离的两组机器池**上！

### 3.1 硬件流水线图解：Ping-Pong Micro-Batch Pipeline

由于 Attention 池与 FFN 池物理分离，每层 Transformer 都必须经历 `Attn -> Dispatch -> FFN -> Combine` 四步闭环。如果对整批 $B$ 串行执行，两侧 GPU 将各自闲置超过 50% 的时间。MegaScale-Infer 将批次 $B$ 切分为两个微批 $\mu_0, \mu_1$（各含 $B/2$ token），让它们在双池之间做**乒乓穿梭**，并配合去除了 GPU-CPU 拷贝与全局屏障的定制 **M2N 通信库**隐藏传输开销：

```text
[Attention 池: M 个节点 (DP 扩展, 高 HBM/\$)]   [双工 M2N RDMA/NVLink]   [FFN/Expert 池: N 个节点 (高 EP+DP, 高 TFLOPS/\$)]
 仅存 Q/K/V/O + KV Cache (单卡并发请求翻倍)      无 GPU-CPU 拷贝/无全局屏障  仅存 MoE Expert 权重, 汇聚全部 M 池 tokens -> 跨越 B_min

时间轴 t
  t0  |==== Attn(μ0) ====|
  t1  |==== Attn(μ1) ====|--- M2N Dispatch(μ0) --->|
  t2  |  (等待 μ0 回传)  |--- M2N Dispatch(μ1) --->|==== FFN Experts(μ0) ====|
  t3  |==== Attn_L+1(μ0)=|<-- M2N Combine(μ0) -----|==== FFN Experts(μ1) ====|
  t4  |==== Attn_L+1(μ1)=|--- M2N Dispatch(μ0) --->|<-- M2N Combine(μ1) -----|
```

### 3.2 定量建模：Ping-Pong 通信隐藏条件与微批数 $m$ 的双边约束

设 $m$ 为切分的微批数量（每微批含 $b = B/m$ 个 token），单微批在 Attention 池与 FFN 池耗时分别为 $T_{\text{attn}}(b)$ 与 $T_{\text{ffn}}(b)$，单向 M2N 传输耗时为 $T_{\text{comm}}(b) = \alpha_{\text{net}} + \frac{V(b)}{\text{BW}_{\text{net}}}$。在全双工网络支持 Dispatch 与 Combine 并发时，稳态下单层总周期为：

$$T_{\text{layer}}(m) = \max\!\Big(m\, T_{\text{attn}}(B/m),\;\; m\, T_{\text{ffn}}(B/m),\;\; T_{\text{attn}}(B/m) + T_{\text{ffn}}(B/m) + 2\, T_{\text{comm}}(B/m)\Big)$$

由此可直接推导出工程调优的三条黄金准则：
1. **异构节点配比 $M:N$ 平衡条件**：调节 Attention 节点数 $M$（可用高显存性价比机型）与 FFN 节点数 $N$（可用高 FP8 算力机型），使得：

$$T_{\text{attn}}(B/m;\, M) \approx T_{\text{ffn}}(B/m;\, N)$$

2. **双微批（$m=2$）隐匿阈值**：当 $m=2$ 时，只要单向传输耗时不超过较慢计算池耗时，即 $T_{\text{comm}}(B/2) \le \max\!\big(T_{\text{attn}}(B/2), T_{\text{ffn}}(B/2)\big)$，跨池网络通信就几乎被 Ping-Pong 流水吸收；若要在理论上完全隐藏双程通信 $2 T_{\text{comm}}$，对于 $m \ge 3$ 需满足 $2 T_{\text{comm}}(B/m) \le (m-2)\,t$。
3. **微批数 $m$ 绝不能过大**：每把全局批次切成 $m$ 份，每个微批送入单个专家的 token 数就同步缩小为 $B_{\text{exp}}(m) = \frac{B \cdot k}{m \cdot E}$。一旦 $m$ 过大令 $B_{\text{exp}}(m) < B^*_{\text{dense}}$，FFN 池会重新跌回 Memory-Bound，导致**每层被迫重复读取专家权重 $m$ 次**！因此工程甜点严格限制在 $2 \le m \le \frac{B \cdot k}{E \cdot B^*_{\text{dense}}}$（通常取 $m=2$ 或 $3$）。

---

## <span class="step-badge">Step 4</span>Helix Parallelism（NVIDIA）：超长上下文下的时分重切分

当推理进入 **100K～1M+ Token 超长上下文实时交互解码**（如 DeepSeek-R1 长思维链、整仓库代码 Agent）且要求严苛的 **Token-to-Token Latency（TTL）** 时，MegaScale-Infer 会遭遇两个掣肘：（1）每层跨机器池往返的网络延迟很难压入极致 TTL 预算；（2）上下文长度 $S$ 急剧拉大 $T_{\text{attn}}$，静态 $M:N$ 配比会迅速失衡。

NVIDIA **Helix Parallelism**（`arXiv:2507.07120`）选择**不拆池**，而是直击传统张量并行（TP）在现代 GQA/MQA/MLA 模型上的 **KV 复制灾难**。

### 4.1 为什么 Attention 痛恨高 TP？$\text{Dup}_{\text{TP}} = \max(1, \text{TP}/H_{\text{kv}})$

设模型共有 $H_q$ 个 Query 头与 $H_{\text{kv}}$ 个 KV 头（对于 DeepSeek-R1 的 MLA 架构，所有注意力头共享单一压缩潜向量 KV，等效 $H_{\text{kv}} = 1$）。若传统 TP 沿着头维度切分，当为了加速 FFN 权重读取而令 $\text{TP} > H_{\text{kv}}$ 时：
- 同一个 KV 头对应的多个 Query 头被拆到 $\text{TP}/H_{\text{kv}}$ 张不同 GPU 上，每张卡为了独立完成本地注意力计算，必须完整保存并读取该 KV 头的全部 $S$ 长度历史序列；
- 全集群实际存储的 KV Cache 膨胀为逻辑总量的 **$\text{TP}/H_{\text{kv}}$ 倍**（在 32 卡上跑 DeepSeek-R1 相当于冗余存储 **32 份**百万 Token KV Cache！），并且 Attention 读取 HBM 的耗时在 $\text{TP} > H_{\text{kv}}$ 后彻底停止扩展！

### 4.2 硬件图解：Helix 同池时分重切分 + HOP-B 批间重叠

Helix 让**完全相同的 $N$ 张全互联 GPU（如 Blackwell NVLink 域）**在每层内部按时间轴完成一次精准的并行拓扑变形：

$$N = \text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$$

同时通过 **HOP-B（Batchwise Overlap）** 将活跃批次拆为微批 $b_0, b_1$，在 Compute Stream 与 Communication Stream 之间把“LSE 规约 + 重切分 All-to-All”彻底隐藏在计算阴影中：

```text
同一组 N 张高带宽互联 GPU (例如 N = 32, Blackwell NVLink 域, 零空闲 GPU, 1x KV 显存效率)

[阶段 A: Attention (TP_A x KV-P_A)]      [层内瞬时重切分 + LSE 规约]      [阶段 B: MoE FFN (TP_F x EP_F)]
 例如 MLA 下 TP_A=1, KV-P_A=32            通信量 O(B*Hq*dh), 与 S 无关!    例如 TP_F=4, EP_F=8 (N = 4 x 8 = 32)
 每卡仅存/读 1/N 长度 KV -> 无复制!                                        原地切分全部专家权重 -> 极低 TTL!

HOP-B 微批异步流水 (Compute Stream vs. Comm Stream):
Compute Stream |== Attn_KVP(b0) ==|== Attn_KVP(b1) ==|== FFN_TPxEP(b0) ==|== FFN_TPxEP(b1) ==|
Comm Stream                       |-- LSE + A2A(b0)->|-- LSE + A2A(b1) ->|-- Combine A2A(b0)->
                                   ^^^^^^^^^^^^^^^^^^^                    ^^^^^^^^^^^^^^^^^^^
                                  (通信完全与 b1/b0 计算重叠隐藏, 保持极低端到端 TTL!)
```

- **Attention 精确性保证（$O(1)$ in $S$ 的通信）**：各个 $\text{KV-P}_A$ Rank $r$ 仅在自己负责的 $S / \text{KV-P}_A$ 序列分片上计算局部输出 $O_r$ 与对数配分标量 $\text{LSE}_r = \log\sum_{j \in \mathcal{S}_r} \exp(q^\top k_j/\sqrt{d_h})$，随后仅规约合并 $\text{LSE}_{\text{global}} = \log\sum_r \exp(\text{LSE}_r)$ 与加权输出 $O_{\text{global}} = \sum_r \exp(\text{LSE}_r - \text{LSE}_{\text{global}}) O_r$。无论上下文长度 $S$ 扩展到 100K 还是 10M，该通信量始终恒定为 $O(B \cdot H_q \cdot d_h)$！
- **Blackwell 实测威力**：在 DeepSeek-R1 多百万 Token 解码中，Helix 在固定批大小下将 **TTL 降低最高 $1.5\times$**，在相同 TTL 预算下支持高达 **$32\times$ 更大的批大小**。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>MegaScale-Infer（空间正交拆池）</h4>
    <ul>
      <li><strong>核心哲学</strong>：将计算与访存图像迥异的 Attention 和 FFN 拆到两套独立硬件池。</li>
      <li><strong>批大小效果</strong>：跨 $M$ 个 Attention 池汇聚海量大 Batch 喂饱 FFN。</li>
      <li><strong>限制</strong>：每层跨节点流量高，不适合超紧 TTL 下的百万上下文，且不支持单池弹性变配比。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Helix Parallelism（同池时间重切分）</h4>
    <ul>
      <li><strong>核心哲学</strong>：同组 GPU 不闲置，在子层边界瞬时改变切分视图。</li>
      <li><strong>显存与延迟效果</strong>：KVP 彻底消除 $\text{TP}/H_{\text{kv}}$ 倍 KV 复制，HOP-B 藏匿重切分通信。</li>
      <li><strong>限制</strong>：依赖域内高带宽互联（NVLink）且无法像空间拆池那样跨模块混配异构 GPU。</li>
    </ul>
  </div>
</div>

---

## <span class="step-badge">Step 5</span>FlashMoE：单常驻 Megakernel 与 NVSHMEM 一侧通信

无论上层集群采用何种调度拓扑，传统基于 PyTorch + NCCL `All-to-All` + Grouped GEMM 的 MoE 算子栈依然受困于三大底层微架构低效：（1）每层十余次 Host CPU 核发射与中间张量反复读写 HBM；（2）Host 发起块同步 `All-to-All` 迫使最快到达的专家也要等待全网最慢尾包；（3）静态 Capacity Factor 预留固定缓冲区带来大量零填充载荷冗余。

**FlashMoE**（`arXiv:2506.04667`）将分布式 MoE 执行栈下沉重构为**完全驻留 GPU 的单一持久巨核（Single Persistent Megakernel）**：

```text
传统分布式 MoE (Host 驱动 + 块同步屏障):
[CPU Launch Router] -> [CPU Launch Permute] -> [NCCL All-to-All + 全部到达屏障!!] -> [Grouped GEMM] -> [NCCL All-to-All]
  (每次核切换落盘 HBM)                          (慢包拖死所有最快专家, Zero-Padding 占满带宽)

FlashMoE (单一常驻 GPU Megakernel + 设备发起一侧 NVSHMEM RMA):
[CPU 仅 Launch 1 次 Persistent Kernel]
  ├── Producer/Comm Warps: 核内 Top-k 路由 -> 仅打包有效 Token (零填充!) -> Device-Initiated NVSHMEM Put
  │                                                                                  │ (某个专家 Tile 一到即触发!)
  └── Compute Warps (Tensor Core): <--- 片上任务队列动态唤醒 <--- Tile-Ready Flag ──┘
        └── 立即执行该 Tile 的 Grouped GEMM -> 算完立刻 NVSHMEM Put 写回 Combine 目标 GPU
```

在 **8 卡 H100 节点（高达 128 专家、16K token）**上，尽管 FlashMoE 运行在 **FP32 精度**而 SOTA 基线使用 **FP16 精度**，它依然实现了最高 **$9\times$ GPU 利用率、$6\times$ 更低延迟、$5.7\times$ 更高吞吐与 $4\times$ 更优计算-通信重叠效率**。

<div class="callout" markdown="1">
**生产级集群组合指南与 MiniEngine 映射**

1. **架构组合并非非此即彼**：
   - 最外层部署 **PD 分离（L06）** 消除 Prefill 对 Decode 的 Generation Stall；
   - 面对**高并发中短上下文、极限追求低成本（\$/Token）**的 Decode 流量池，选用 **MegaScale-Infer 异构空间解耦**，并用 **FlashMoE** 加速 FFN 池机内高速域 EP；
   - 面对**超长上下文（$100\text{K}+\sim 1\text{M}$）、紧实时 TTL** 的交互 Decode 流量池，部署于高带宽 NVLink 域内采用 **Helix 时分重切分 + HOP-B**，并在 $\text{TP}_F \times \text{EP}_F$ 阶段以 **FlashMoE** 压榨最后微秒级 Dispatch/Combine 尾延迟。
2. **映射到 `CS349D-MiniEngine` 代码库**：
   - `miniengine/model.py` 中当前针对 Qwen3-4B（`num_key_value_heads=8`）的稠密 `MLP` 与 `FlashInferContext`（依赖 `kv_indptr`/`kv_indices`），一旦横向扩展至 $\text{TP}>8$ 的 MoE 集群，就会直接暴露 $\text{TP}/8$ 倍 KV 复制问题，需要按 Helix 思路切分 paged 页表并增加 LSE 归约；而 `miniengine/scheduler.py` 的 `_step_paged` 则需要引入双微批配对切分以驱动 Ping-Pong 或 HOP-B 重叠调度。
</div>

---

## <span class="step-badge">Step 6</span>定量实战演练（Worked Quantitative Exercises）

{% details 演练 1：推算 DeepSeek-V3 级 MoE 的临界批大小 $B_{\min}$ 与 MegaScale-Infer 最小节点配比 %}

**题目**：某类 DeepSeek-V3 架构 MoE 模型每层包含 $E = 256$ 个路由专家，每次激活 $k = 8$ 个专家。部署集群采用 NVIDIA H100 SXM（FP8 有效计算峰值按 $F_{\text{eff}} = 1{,}400\text{ TFLOPS}$、HBM3 有效带宽按 $M_{\text{eff}} = 2.8\text{ TB/s}$ 计，权重精度 $b_w = 1\text{ Byte}$）。设线上请求平均序列长度 $S = 8{,}192$ tokens，每 token 跨全模型的 MLA KV Cache 占用为 $70\text{ KB}$；单张 80 GB H100 在扣除模型权重与运行时开销后，用于 KV Cache 的可用显存为 $40\text{ GB}$（传统同置部署）或 $68\text{ GB}$（MegaScale-Infer 纯 Attention 节点）。
1. 求该模型在 H100 FP8 下进入计算受限区所需的**单个专家临界批大小 $B^*_{\text{dense}}$** 与**全局最小批大小 $B_{\min}$**；
2. 采用 MegaScale-Infer 时，至少需要多少张纯 Attention 节点 $M_{\min}$，其汇聚的总批大小才能使 FFN 池跨过 $B_{\min}$？对比传统 8 卡同置副本的 Tensor Core 利用率差距。

**完整解答**：

1. **计算硬件拐点与临界批大小**：
   - 有效 Roofline 拐点：

$$I^*_{\text{eff}} = \frac{1{,}400 \times 10^{12}\text{ FLOP/s}}{2.8 \times 10^{12}\text{ Byte/s}} = 500\text{ FLOP/Byte}$$

   - 当权重为 FP8（$b_w = 1\text{ Byte}$）时，单个专家矩阵达到拐点所需的有效局部批大小为：

$$B^*_{\text{dense}} = \frac{b_w}{2} I^*_{\text{eff}} = \frac{1}{2} \times 500 = 250\text{ tokens}$$

   - 考虑稀疏激活比 $k/E = 8/256 = 1/32$，全局最小汇聚批大小为：

$$B_{\min} = \frac{E}{k} \, B^*_{\text{dense}} = 32 \times 250 = 8{,}000\text{ tokens}$$

2. **计算 Attention 节点容量与所需最小池规模 $M_{\min}$**：
   - 单条 $S=8{,}192$ 请求的 KV Cache 显存占用：

$$M_{\text{req}} = 8{,}192 \times 70\text{ KB} = 573{,}440\text{ KB} \approx 0.547\text{ GiB}$$

   - MegaScale-Infer 纯 Attention 单卡最大并发请求数（$68\text{ GiB}$ 可用 KV）：

$$B_{\text{attn,1GPU}} = \left\lfloor \frac{68}{0.547} \right\rfloor = 124\text{ requests}$$

   - 为汇聚至少 $8{,}000$ 个 token，至少需要的纯 Attention GPU 数量：

$$M_{\min} = \left\lceil \frac{8{,}000}{124} \right\rceil = 65\text{ GPUs}$$

   - **与传统同置部署对比**：传统同置单卡仅剩 $40\text{ GiB}$ 空间，单卡最多容纳 $\lfloor 40 / 0.547 \rfloor = 73$ 请求；即使做成 8 卡机内 EP 实例，总汇聚批大小也仅有 $8 \times 73 = 584$ tokens，单专家平均仅分得 $584 \times 8 / 256 = 18.25$ tokens，远低于 $B^*_{\text{dense}} = 250$，Tensor Core 利用率仅约 $18.25 / 250 = 7.3\%$。这定量揭示了为何 MegaScale-Infer 必须跨几十张 Attention 节点向 FFN 池汇聚流量。

{% enddetails %}

{% details 演练 2：百万 Token 解码账本——传统 $\text{TP}=32$ vs. Helix（$\text{TP}_A \times \text{KV-P}_A = \text{TP}_F \times \text{EP}_F$） %}

**题目**：考虑一个 64 层 GQA 模型（$H_q = 64$，$H_{\text{kv}} = 8$，$d_h = 128$，BF16 精度即 $b_{\text{kv}} = 2\text{ Bytes}$），部署在 $N = 32$ 张全互联 Blackwell 级 GPU 上（单卡 HBM 有效带宽 $8\text{ TB/s}$，域内规约带宽 $400\text{ GB/s}$），服务上下文长度 $S = 1{,}048{,}576$（1M tokens）、批大小 $B = 8$ 的实时 Decode 请求。
1. 对比传统 $\text{TP}=32$ 与 Helix Attention 切分（$\text{TP}_A = 8, \text{KV-P}_A = 4$，满足 $8 \times 4 = 32$）在**单卡 KV 显存占用**与**单层 KV HBM 读取耗时**上的差距；
2. 计算 Helix 单层 LSE 轻量规约的传输数据量，并对比其所节省下来的 HBM 读取时间。

**完整解答**：

1. **KV 显存占用与单层 HBM 读取耗时对比**：
   - 全模型 64 层逻辑总 KV 体积（$B=8, S=2^{20}$）：

$$M_{\text{KV,all}} = 64 \times 2 \times 8 \times 2^{20} \times 8 \times 128 \times 2\text{ Bytes} = 2{,}199\text{ GB} \approx 2{,}048\text{ GiB}\text{（即 }2\text{ TiB）}$$

     其中单层逻辑总 KV 为 $34.36\text{ GB}$（$32\text{ GiB}$）。
   - **传统头切分 $\text{TP} = 32$**：因 $\text{TP}=32 > H_{\text{kv}}=8$，KV 复制倍数为 $\text{Dup}_{\text{TP}} = 32 / 8 = 4\times$。
     - 每卡被迫保存 1 个完整 KV 头（$1/8$ 逻辑总量），全模型单卡 KV 占存高达 $2{,}048 / 8 = 256\text{ GiB}$（直接爆出单卡显存容量上限！）。
     - 每卡每层需读取 KV 体积 $34.36 / 8 = 4.295\text{ GB}$，单层读取耗时 $T_{\text{HBM}}^{\text{TP}} = \frac{4.295\text{ GB}}{8{,}000\text{ GB/s}} \approx 0.537\text{ ms/层}$（64 层仅读 KV 即耗时 $34.4\text{ ms}$）。
   - **Helix KVP（$\text{TP}_A = 8, \text{KV-P}_A = 4$）**：因 $\text{TP}_A = H_{\text{kv}}$，复制倍数降至 **$1\times$**。
     - 单卡仅存全部 KV 的 $1/32$，全模型单卡 KV 显存骤降至 $2{,}048 / 32 = 64\text{ GiB}$（可从容驻留单卡 HBM）。
     - 单卡每层读 KV 降至 $34.36 / 32 = 1.074\text{ GB}$，读取耗时 $T_{\text{HBM}}^{\text{Helix}} = \frac{1.074\text{ GB}}{8{,}000\text{ GB/s}} \approx 0.134\text{ ms/层}$（提速精确 $4\times$，64 层共节省 $25.8\text{ ms}$！）。

2. **Helix LSE 规约通信账本**：
   - 每个 $\text{KV-P}_A = 4$ 通信组共同负责 $H_q / \text{TP}_A = 64 / 8 = 8$ 个 Query 头。每张卡在当前步需规约的局部输出 $O_r$ 维度为 $(B=8, 8\text{ heads}, d_h=128)$（BF16），外加每头每样本 1 个 FP32 $\text{LSE}_r$ 标量：

$$V_{\text{reduce}} = 8 \times 8 \times (128 \times 2 + 4)\text{ Bytes} = 16{,}640\text{ Bytes} \approx 16.64\text{ KB}$$

   - 在 $400\text{ GB/s}$ 互联带宽下，纯传输耗时仅约 $0.04\ \mu\text{s}$；即便加上约 $5\sim 10\ \mu\text{s}$ 的 NVLink 集体通信固定延迟，也比每层节省下来的 $403\ \mu\text{s}$ HBM 读取时间小 1–2 个数量级，并且还能被 HOP-B 微批重叠进一步隐藏！

{% enddetails %}

{% details 演练 3：MegaScale-Infer 微批数 $m$ 的甜点约束推导与 FlashMoE 零填充带宽收益 %}

**题目**：某集群采用 MegaScale-Infer 服务一个 $E = 64, k = 4$ 的 MoE 模型，H100 FP16 下稠密临界批大小 $B^*_{\text{dense}} = 300$，当前跨池汇聚的全局批大小为 $B = 14{,}400$ tokens。
1. 请计算在不使 FFN 池重新跌回 Memory-Bound 的前提下，Ping-Pong 流水线允许切分的**最大微批数 $m_{\max}$**，并定量解释若强行取 $m = 8$ 会发生什么硬件灾难；
2. 若在 FFN 池机内 EP 通信中使用静态 Capacity Factor $\text{CF} = 1.5$ 的传统 `All-to-All`，对比 FlashMoE 消除填充冗余的设备发起一侧 NVSHMEM 传输，有效通信字节量可节省多少比例？

**完整解答**：

1. **微批数 $m$ 的上界与反向惩罚计算**：
   - 切分为 $m$ 个微批后，每个微批进入单个专家的期望 token 数为：

$$B_{\text{exp}}(m) = \frac{B \cdot k}{m \cdot E} = \frac{14{,}400 \times 4}{m \times 64} = \frac{900}{m}$$

   - 为保证每个微批内单专家仍停留在 Compute-Bound 区域，必须满足 $B_{\text{exp}}(m) \ge B^*_{\text{dense}} = 300$：

$$\frac{900}{m} \ge 300 \quad \Longrightarrow \quad m_{\max} = 3$$

   - 结合流水平行隐藏通信所需的下界 $m \ge 2$，最优甜点严格限定在 $m \in \{2, 3\}$。
   - **若强行取 $m = 8$ 的硬件灾难**：此时 $B_{\text{exp}}(8) = 900 / 8 = 112.5 < 300$，单专家退化为 Memory-Bound！单微批计算时间 $T_{\text{ffn}}(B/8)$ 被卡死在完整的专家权重读取时间 $T_{\text{weight-load}}$ 上而不再随 $m$ 缩短。于是单层 8 个微批总耗时暴增为 $8 \times T_{\text{weight-load}}$——相当于**每层被迫把庞大专家权重从 HBM 白白重复读取 $8$ 遍**，同时 M2N 固定网络启动延迟和单微批路由偏斜方差（$\sigma/\mu \propto \sqrt{m}$）也同步放大，系统吞吐直接崩溃！

2. **FlashMoE 零填充网络载荷节省计算**：
   - 真实需要路由的 token 总激活数为 $B \cdot k$；
   - 在传统基于固定 Capacity Factor $\text{CF} = 1.5$ 的静态对称 `All-to-All` 中，系统必须为每个专家预留 $1.5 \times (B \cdot k / E)$ 个槽位，因此网络上实际传输的缓冲载荷正比于 $\text{CF} \cdot B \cdot k = 1.5 \, B \cdot k$（其中 $0.5 \, B \cdot k$ 全为无效零填充）；
   - FlashMoE 采用设备发起的 NVSHMEM 一侧 `Put/Get`，仅打包真实命中的 $B \cdot k$ 条 token 载荷，零填充率为 $0$，因此载荷压缩比例为：

$$\text{节省比例} = \frac{1.5 - 1.0}{1.5} = \frac{1}{3} \approx 33.3\%$$

   - 当模型进一步出现热专家偏斜迫使传统框架将 $\text{CF}$ 调高至 $2.0$ 时，FlashMoE 仅传有效载荷的特性可直接砍掉 **$50\%$ 的冗余互连流量**。

{% enddetails %}

---

<div markdown="1" class="takeaway">
<strong>本讲终极工程法则（Key Takeaways）</strong>
<ol>
  <li><strong>稀疏激活的 Roofline 惩罚</strong>：MoE 将 FFN 达到计算受限区所需的全局批大小放大 $E/k$ 倍（$\text{AI}_{\text{FFN}} \approx \frac{B\cdot k}{E}$ vs. Dense $B$），必须靠跨集群汇聚（MegaScale-Infer）或高并行度切分（Helix）化解。</li>
  <li><strong>时空两条路线各有主战场</strong>：<strong>MegaScale-Infer</strong> 沿空间轴拆解 Attention/FFN 池并支持异构降本，统治中短上下文高吞吐；<strong>Helix Parallelism</strong> 沿时间轴在同池内切换 $\text{TP}_A \times \text{KV-P}_A \leftrightarrow \text{TP}_F \times \text{EP}_F$，统治百万 Token 超长上下文实时解码。</li>
  <li><strong>向微架构底层的最后一公里</strong>：当高层拓扑消除后，<strong>FlashMoE</strong> 证明了以单常驻持久内核配合设备发起一侧 NVSHMEM RMA 消除 CPU Launch 与块同步 `All-to-All` 屏障，仍是释放 GPU 物理上限的决定性一环。</li>
</ol>
</div>
