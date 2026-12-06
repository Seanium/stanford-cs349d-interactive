分布式并行决定了大语言模型推理系统在多卡、多机集群上的**延迟下限（TTFT / TPOT）**与**集群算力利用率上限（MFU / Goodput）**。本精学指南围绕 Stanford CS349D **Lecture 02: Parallelism** 的五篇核心文献（**FlexFlow**、**Efficiently Scaling Transformer Inference**、**Alpa**、**LoongServe**、**Arctic Shift Parallelism**），从硬件屋顶线、Prefill/Decode 四维精确公式推导、Megatron TP 与 Ulysses SP 架构图解，到 TPU 多维切分帕累托前沿与三道全步骤定量自测题，构建可手算、可迁移到生产集群调优的完整工程知识体系。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L2 · 全栈定位与屋顶线物理</div>
    <p>拆解 Prefill（计算受限）与 Decode（HBM 带宽 + ICI 延迟受限）在 FLOPs、访存字节与集合通信量上的本质分叉。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L2 · TP vs Ulysses SP 图解与通信比</div>
    <p>精确推导 AllReduce 与 All-to-All 字节量，理解 GQA 模型下 $14.2\times$ 通信削减与 KV 头物理布局 100% 兼容原理。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L2 · Pope et al. TPU 多维切分前沿</div>
    <p>掌握 Weight-Stationary / Activation-Stationary / 2D Torus 切分、临界批大小 $b^*$ 推导与 MQA 扩展 $32\times$ 上下文。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L2 · 自动搜索与弹性并行演进</div>
    <p>对比 FlexFlow SOAP、Alpa 两层 ILP+DP、LoongServe 弹性序列并行（ESP）与 Arctic 运行时零重排动态切换。</p>
  </div>
</div>

---

## 1. 全栈视角：为什么 Lecture 02 是推理系统的物理基石？

在进入 Lecture 03 的单引擎 KV 分页（PagedAttention / RadixAttention）与 Lecture 06 的 Prefill–Decode 分离之前，架构师必须首先回答一个硬件级问题：**当单个 GPU 放不下模型、或者单卡算力/带宽无法满足 SLA 时，究竟应该如何把张量切分到 $N$ 张加速器上？**

LLM 自回归推理把同一份 Transformer 权重驱动成两个动力学特性完全相反的工作负载：

1. **Prefill（首字计算阶段）**：一次性并行处理输入序列的全部 $B_{\text{tok}} = b \cdot S$ 个 Token。权重从 HBM 读入一次后被 $B_{\text{tok}}$ 个 Token 充分复用，算术强度高达数百至数千 FLOP/Byte——远超 H100/TPU v4 的硬件拐点，属于**计算受限（Compute-Bound）**。此时并行策略的首要敌人是**大规模激活同步通信**（如长序列下的 TP AllReduce）与**流水线气泡**。
2. **Decode（自回归生成阶段）**：每次前向传播仅生成每条请求的 1 个新 Token（$B_{\text{tok}} = b$）。全量模型权重 $P \cdot b_w$ 与不断增长的历史 KV Cache $b \cdot S \cdot c_{\text{kv}}$ 都必须逐层搬运进片上寄存器，算术强度在低并发下接近 $1\text{ FLOP/Byte}$，属于极端**显存带宽受限（Memory-Bandwidth-Bound）**。此时并行策略的首要目标是在满足 TPOT 延迟下限的前提下，通过**聚合多卡 HBM 带宽（TP）**或**跨副本隔离通信（DP）**最大化集群 Goodput。

<div class="callout" markdown="1">
**核心系统定律（Static Parallelism Paradox）**：不存在一种单一的静态并行配置能同时在“低并发短交互”、“高并发大吞吐”以及“超长上下文 Prefill”三种负载下达到最优。整个 Lecture 02 的演进主线，就是先用解析屋顶线刻画这一不可能三角（Pope et al.），再探索从静态搜索（FlexFlow $\to$ Alpa）到运行期弹性重组与动态切换（LoongServe $\to$ Arctic）的破局之道。
</div>

---

## 2. 精确公式推导：Prefill vs Decode 下 TP / SP / DP / PP 四维硬件账本

设模型总参数量为 $P$（线性权重参数占绝大部分，忽略偏置与 Norm），层数为 $L$，隐藏维度 $d = H_q d_h$，Query 头数 $H_q$，KV 头数 $H_{\text{kv}}$，单头维度 $d_h$。权重精度字节宽为 $b_w$（BF16 为 $2\text{ B}$，INT8 为 $1\text{ B}$），激活精度为 $b_a$，KV Cache 精度为 $b_{\text{kv}}$。单 Token 全层 KV Cache 体积为：

$$c_{\text{kv}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}}$$

设节点/组内可用设备数为 $N$（对比在相同 $N$ 张卡上纯跑 **TP=$N$**、**Ulysses SP=$N$**（假设 $N \le H_{\text{kv}}$）、**DP=$N$** 或 **PP=$N$**）。为统一口径，设整个 $N$ 卡组当前一步联合处理 $b$ 条平均上下文长度为 $S$ 的请求：Prefill 步总 Token 数为 $B_{\text{tok}} = b \cdot S$；Decode 步总 Token 数为 $B_{\text{tok}} = b$（每条请求 1 个新 Token）。

### 2.1 四大并行策略单卡开销精确对照表（整模型 $L$ 层 / 每步迭代）

| 度量维度（单卡视角） | **Tensor Parallelism (TP = $N$)** | **Ulysses Sequence Parallelism (SP = $N \le H_{\text{kv}}$)** | **Data Parallelism (DP = $N$)** | **Pipeline Parallelism (PP = $N$, $M$ 微批)** |
| :--- | :--- | :--- | :--- | :--- |
| **单卡权重驻留显存** | $\dfrac{P \cdot b_w}{N}$ | $P \cdot b_w$（完整副本或配合 ZeRO） | $P \cdot b_w$（每卡完整副本） | $\dfrac{P \cdot b_w}{N}$（各阶段 $L/N$ 层） |
| **单卡 KV Cache 驻留** | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$（按头切分，无冗余） | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$（Attention 按头切分，与 TP 同布局！） | $\dfrac{b}{N} \cdot S \cdot c_{\text{kv}}$（各卡独立服务 $b/N$ 条请求） | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$（仅存本阶段 $L/N$ 层 KV） |
| **Prefill 单卡 FLOPs** | $\dfrac{2 P (b S) + 4 L b S^2 d}{N}$ | $\dfrac{2 P (b S) + 4 L b S^2 d}{N}$ | $\dfrac{2 P (b S) + 4 L b S^2 d}{N}$（每卡算 $b/N$ 条序列） | $\dfrac{2 P (b S) + 4 L b S^2 d}{N}$（存在 $\frac{N-1}{M+N-1}$ 气泡） |
| **Decode 单卡 FLOPs** | $\dfrac{2 P b + 4 L b S d}{N}$ | $\dfrac{2 P b + 4 L b S d}{N}$ | $\dfrac{2 P b + 4 L b S d}{N}$ | $\dfrac{2 P b + 4 L b S d}{N}$ |
| **单步 HBM 权重读取** | $\dfrac{P \cdot b_w}{N}$（**聚合 $N\times$ 带宽**） | $P \cdot b_w$（每卡读全量权重） | $P \cdot b_w$（每卡读全量权重） | $\dfrac{P \cdot b_w}{N}$（每阶段仅读 $1/N$ 层权重） |
| **单步 HBM KV 读取** | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ | $\dfrac{b \cdot S \cdot c_{\text{kv}}}{N}$ |
| **整模型单卡通信字节量** | $4 L \cdot \dfrac{N-1}{N} \cdot B_{\text{tok}} d b_a$（$2L$ 次 AllReduce） | $2 L \left(1 + \dfrac{H_{\text{kv}}}{H_q}\right)\dfrac{N-1}{N}\cdot\dfrac{B_{\text{tok}} d b_a}{N}$（$2L$ 次 All-to-All） | **$0$**（推理阶段无梯度同步） | $B_{\text{tok}} d b_a$（跨相邻阶段边界 P2P；每张中间卡收+发各 $B_{\text{tok}} d b_a$） |
| **同步启动延迟次数** | $2 L$ 次跨卡全局集合通信（$\alpha(N)$ 敏感） | $2 L$ 次跨卡 All-to-All（$\alpha(N)$ 敏感） | **$0$ 次** | $N - 1$ 跳串行流水依赖（单请求 Decode 气泡极重） |

### 2.2 逐步数学推导：FLOPs、HBM 访存字节与 NVLink/ICI 通信量

<div markdown="1" class="formula-card">
<div class="box-label">公式推导 A · Transformer 单层与整模型 FLOPs 与 HBM 访存账本</div>

1. **计算量（FLOPs）精确拆解**：
   - 每个线性投影参数（权重元素 $w$）在单次前向中与输入向量执行 1 次乘加（MAC = $2$ FLOPs），因此全部线性层（$QKV$、$O$ 与 FFN $W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$）的总计算量为 $2 P \cdot B_{\text{tok}}$。
   - **Prefill 注意力核心乘加**：对长度为 $S$ 的输入序列，每层计算 $QK^T$（形状 $[S, d_h] \times [d_h, S]$）与 $A V$（$[S, S] \times [S, d_h]$）各需 $2 H_q S^2 d_h = 2 S^2 d$ FLOPs（注：若利用因果下三角掩码可节省约一半有效计算，工程中常以 $4 L b S^2 d$ 作为稠密上界或 $2 L b S^2 d$ 作为因果掩码有效计算）。
   - **Decode 注意力核心乘加**：单步每个请求仅有 $1$ 个新 Query 向量与长度为 $S$ 的历史 KV 做内积与加权求和，每层每请求需要 $2 \cdot (2 S H_q d_h) = 4 S d$ FLOPs，整模型 $L$ 层共 $4 L b S d$ FLOPs。
   - **算术强度对比（以 Llama-3 70B BF16, $P=70\times 10^9, L=80, d=8192, c_{\text{kv}}=320\text{ KiB/tok}$ 为例）**：
     - **Prefill ($b=1, S=4096$)**: 线性计算 $\approx 5.73\times 10^{14}$ FLOPs，HBM 读取权重 $140\text{ GB}$（几乎无历史 KV 读），算术强度 $\approx \mathbf{4096\text{ FLOP/Byte}}$ $\gg$ H100 屋顶线拐点 $295\text{ FLOP/Byte}$；
     - **Decode ($b=1, S=4096$)**: 计算 $\approx 1.43\times 10^{11}$ FLOPs，HBM 需读权重 $140\text{ GB}$ + KV $1.34\text{ GB}$，算术强度 $\approx \mathbf{1.01\text{ FLOP/Byte}} \ll 295\text{ FLOP/Byte}$！

2. **NVLink / ICI 通信量精确拆解（TP vs Ulysses SP）**：
   - **TP ($N$ 卡)**：在 Attention 输出投影 $W_O$（行切分）后需执行 1 次 `AllReduce` 规约长度 $B_{\text{tok}} \times d$ 的激活；在 FFN 下投影 $W_{\text{down}}$（行切分）后需再执行 1 次 `AllReduce`。在带宽最优的 Ring AllReduce 下，每次 `AllReduce` 单卡收发（或单向发送）通信量为 $2 \frac{N-1}{N} \cdot (B_{\text{tok}} d b_a)$（注：Send 与 Recv 在双向全双工 NVLink 上并行发生，单方向发送字节数为 $2\frac{N-1}{N} M$，其中 Scatter-Reduce 占 $\frac{N-1}{N}M$、AllGather 占 $\frac{N-1}{N}M$）。故每层两处同步合计单向传输量：

$$V_{\text{TP}}^{\text{layer}} = 2 \times 2\,\frac{N-1}{N}\,(B_{\text{tok}} d b_a) = 4\,\frac{N-1}{N}\,B_{\text{tok}} d b_a$$

   - **Ulysses SP ($N$ 卡, $N \le H_{\text{kv}}$)**：输入与输出均按 Token 维均分（每卡 $\frac{B_{\text{tok}}}{N}$ 个 Token），因此 $QKV$ 线性投影与整个 FFN 完全在本地执行，**零 AllReduce**。唯一通信发生在 Attention 前后的两次 `All-to-All` 转置：
     - Attention 前：每卡拥有局部 $Q$（体积 $\frac{B_{\text{tok}} d b_a}{N}$）与局部 $K, V$（每者体积为 $\frac{H_{\text{kv}}}{H_q} \cdot \frac{B_{\text{tok}} d b_a}{N}$）。执行按头切分的 `All-to-All` 时，每卡只需将 $\frac{N-1}{N}$ 比例的切片发往其余 $N-1$ 张卡（保留本地 $\frac{1}{N}$ 份），故单向发送字节量为 $\left(1 + 2\frac{H_{\text{kv}}}{H_q}\right)\frac{N-1}{N}\cdot\frac{B_{\text{tok}} d b_a}{N}$；
     - Attention 后：每卡输出局部注意力结果 $O$（体积 $\frac{B_{\text{tok}} d b_a}{N}$），执行反向 `All-to-All` 发回 Token 切片，发送量为 $1 \cdot \frac{N-1}{N}\cdot\frac{B_{\text{tok}} d b_a}{N}$。
     - 两者相加得单层单卡总传输量：

$$V_{\text{Ulysses}}^{\text{layer}} = \left(2 + 2\frac{H_{\text{kv}}}{H_q}\right)\frac{N-1}{N} \cdot \frac{B_{\text{tok}} d b_a}{N}$$

   - **物理比值**：

$$\frac{V_{\text{Ulysses}}^{\text{layer}}}{V_{\text{TP}}^{\text{layer}}} = \frac{1 + H_{\text{kv}}/H_q}{2 N}$$

   当 $N=8$ 且模型采用 GQA（如 Llama-3 70B，$H_{\text{kv}}/H_q = 8/64 = 1/8$）时，该比值为 $\frac{1 + 0.125}{16} = \frac{9}{128} \approx \mathbf{7.03\%}$，即 Ulysses SP 通信字节量比 TP **整整减少 $14.22\times$**！
</div>

下面通过交互式权衡模拟器，实际调节**并发请求数（Concurrency）**与**上下文长度（Context Length）**，直观验证 8×H100 节点上 TP、DP 与 Arctic Shift Parallelism 的最优切换边界：

<div class="interactive-widget" data-widget="cs349d-parallel-tradeoff"></div>

---

## 3. 硬件级图解：Megatron-LM TP vs Arctic Ulysses SP 完整数据流

为什么 Ulysses SP 在长序列 Prefill 上通信量锐减一个数量级，却还能在下一步 Decode 时以**零 KV Cache 重排代价**无缝切回 TP？以下对照图精确追踪两套执行管线在 GPU $0 \dots P-1$ 上的张量形状变化与 KV 存储归属：

```text
================================================================================
方案 A：Megatron-LM Tensor Parallelism (TP = P，设 P <= H_kv)
================================================================================
输入 X [B_tok, d]  (所有 P 张卡完整复制同一份输入激活)
   |
   +---> [Col-Parallel W_QKV] (每卡持 H_q/P 个 Q 头, H_kv/P 个 K/V 头权重)
   |        输出局部 Q_i [B_tok, d/P], K_i, V_i [B_tok, d_kv/P]
   |
   +---> [局部写入 KV Cache] ===> GPU i 本地 HBM 存第 i 组 (H_kv/P) 个 KV 头！
   |
   +---> [Local Self-Attention] (全历史 S 都在本地，头已切分，无需跨卡通信)
   |        输出局部 Attn_i [B_tok, d/P]
   |
   +---> [Row-Parallel W_O] ---> 局部结果 Y_i [B_tok, d]
   |
   +===> ★ 同步点 1：AllReduce(Sum) 跨 P 卡求和  (单向通信 2*(P-1)/P * B_tok*d)
   |
   +---> [Col-Parallel W_up/gate] ---> SwiGLU ---> [Row-Parallel W_down]
   |
   +===> ★ 同步点 2：AllReduce(Sum) 跨 P 卡求和  (单向通信 2*(P-1)/P * B_tok*d)
   |
输出 X' [B_tok, d]  (再次恢复为所有卡完整复制)

================================================================================
方案 B：Arctic Ulysses Sequence Parallelism (SP = P，设 P <= H_kv)
================================================================================
输入 X_i [B_tok/P, d]  (按 Token 维均分！第 i 卡仅持本片 B_tok/P 个 Token)
   |
   +---> [完整本地 W_QKV] (无切分，每卡对自己持有的 B_tok/P Token 直接投影)
   |        局部投影 Q_i [B_tok/P, d], K_i, V_i [B_tok/P, d_kv]
   |
   +===> ★ 同步点 1：All-to-All (Token 维切分 ---> Head 维切分)
   |        每卡收集到完整 B_tok 序列的 [H_q/P 个 Q 头, H_kv/P 个 K/V 头]！
   |        (单向通信仅 (1 + 2*H_kv/H_q) * (P-1)/P * (B_tok*d / P))
   |
   +---> [局部写入 KV Cache] ===> GPU i 本地 HBM 存第 i 组 (H_kv/P) 个 KV 头！
   |        ▲▲▲ 决定性不变量：与方案 A (TP=P) 的 KV 物理显存布局 100% 字节级一致！▲▲▲
   |
   +---> [Local Self-Attention] (完全复用同一个 PagedAttention/FlashAttn 内核)
   |        输出 O_i [B_tok, d/P] (按头切分)
   |
   +===> ★ 同步点 2：All-to-All (Head 维切分 ---> Token 维切分)
   |        恢复为 O_i [B_tok/P, d]  (单向通信仅 (P-1)/P * (B_tok*d / P))
   |
   +---> [完整本地 W_O] ---> [完整本地 FFN (W_up/gate/down)]
   |        ▲▲▲ 全程在本地 B_tok/P Token 上独立算完，ZERO AllReduce！▲▲▲
   |
输出 X'_i [B_tok/P, d]  (Token 维切分直接送下一层，或一步 Gather/Scatter 切回 TP)
```

从数据流图中可以清晰看出两条核心工程规律：
1. **Prefill 与 Decode 的物理切换边界**：在长输入 Prefill（$B_{\text{tok}}$ 极大）时走**方案 B（Ulysses SP）**，将每卡庞大的线性投影与 FFN 激活留在本地、彻底消灭 $2\times$ AllReduce，使通信量随 $1/P$（GQA 下再乘 $(1+H_{\text{kv}}/H_q)/2$）暴降，同时写入本地固定组别的 KV 头；待进入低并发自回归 Decode（每步 $B_{\text{tok}} = b$ 极小、但单卡必须聚合 $P\times$ HBM 权重带宽）时，**原地无缝切回方案 A（TP）**——无需移动 1 字节 KV Cache，直接读取同一 HBM 槽位！
2. **显存与权重约束注意**：纯 Ulysses SP 的 FFN 与 $QKV$ 线性层需要访问完整权重（$P \cdot b_w$），若显存紧张或使用大权重模型，可通过与 ZeRO-3 / 权重量化或节点内 TP+SP 分层（或只保留在 80GB/141GB/192GB 大显存 GPU 上针对中等规模如 8B–70B INT8/FP8 部署）实现完整兼容。

---

## 4. Pope et al. (TPU v4) 多维切分体系与延迟–MFU 帕累托分析

Google Research 在 *Efficiently Scaling Transformer Inference* (MLSys 2023) 中面向 **PaLM 540B** 与 **TPU v4 3D Torus** 给出了推理切分的经典解析模型。

### 4.1 1D Weight-Stationary vs 1D Activation-Stationary vs 2D/3D 多维切分

在 TPU v4 的 $X \times Y \times Z$ 三维环网（3D Torus ICI）上，通信延迟与跳数成正比。考虑矩阵乘 $Y = X W$，其中激活 $X \in \mathbb{R}^{B \times d}$，权重 $W \in \mathbb{R}^{d \times f}$，使用 $N$ 张芯片：

1. **1D Weight-Stationary（权重平稳）**：权重沿列或行切为 $N$ 份常驻 HBM，每层在 1D 长度为 $N$ 的环上收集/规约激活。问题在于 $N$ 增大（如 $N=64, 128$）时，环长 $O(N)$ 导致通信启动延迟 $\alpha(N)$ 暴涨，且每卡需通信完整激活 $O(B d)$。
2. **1D Activation-Stationary（激活平稳）**：激活按批切分留在本地，权重通过 AllGather 拉取。仅在超大 $B$ 使激活远大于权重时才划算，低延迟 Decode 绝对不可取。
3. **2D 权重–激活联合切分（2D Weight-Activation Sharding, $N = X \times Y$）**：
   - 将输入激活切分为 $X_{[B_X, d_Y]}$（沿 $X$ 轴分批/Token，沿 $Y$ 轴分隐藏维），权重切分为 $W_{[d_Y, f_X]}$（同时沿两个物理轴切分！）；
   - 先沿 $Y$ 轴做局部 `AllGather_Y(X)` 得到 $X_{[B_X, d]}$，在本地做矩阵乘得部分和，再沿 $X$ 轴做局部 `ReduceScatter_X` 或权重 `AllGather_X` 得到切分输出 $Y_{[B_X, f_Y]}$；
   - **帕累托级改进**：每次集合通信仅在长度为 $X \approx \sqrt{N}$ 或 $Y \approx \sqrt{N}$ 的短子环上执行，同步跳数从 $O(N)$ 锐减到 **$O(\sqrt{N})$**，单卡通信字节量从 $O(Bd)$ 缩减到 **$O(Bd / \sqrt{N})$**！在 3D Torus 上进一步扩展至 3D 切分，子环长降至 $O(N^{1/3})$。

### 4.2 Decode 阶段延迟–MFU 帕累托前沿与临界批大小推导

设总芯片数 $N = D \cdot T$（$D$ 个 DP 副本，每副本 $T$ 路 TP）。单步 Decode 耗时由 HBM 权重读取、HBM KV 读取、矩阵计算与 ICI 集合通信组成：

$$t_{\text{step}}(b, T) \approx \max\!\left(\frac{2 P b}{T F_{\text{chip}}},\; \frac{P b_w + b S c_{\text{kv}}}{T B_{\text{HBM}}}\right) + t_{\text{comm}}(b, T)$$

<div markdown="1" class="formula-card">
<div class="box-label">公式推导 B · 屋顶线临界批大小 $b^*$ 与帕累托前沿的三大物理规律</div>

令计算耗时等于 HBM 访存总耗时（$\frac{2 P b}{T F_{\text{chip}}} = \frac{P b_w + b S c_{\text{kv}}}{T B_{\text{HBM}}}$），消去 $T$ 后解得每副本临界批大小 $b^*(S)$：

$$b^*(S) = \frac{P \cdot b_w}{\dfrac{2 P B_{\text{HBM}}}{F_{\text{chip}}} - S \cdot c_{\text{kv}}}$$

由此立刻推出三条支配大规模推理架构设计的铁律：

1. **理想权重临界批大小 $b_0^*$（$S$ 极小时）**：

$$b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}}$$

   - 对 **TPU v4 BF16**（$F_{\text{chip}} = 275\text{ TFLOPS}, B_{\text{HBM}} = 1.2\text{ TB/s}, b_w = 2$）：$b_0^* \approx \mathbf{229}$；启用 **INT8 权重量化**（$b_w = 1$）后 $b_0^*$ 减半至 $\mathbf{115}$。
   - 对 **NVIDIA H100 SXM BF16**（$F_{\text{chip}} = 989\text{ TFLOPS}, B_{\text{HBM}} = 3.35\text{ TB/s}, b_w = 2$）：$b_0^* \approx \mathbf{295}$。这解释了为什么近几代 GPU 算力增长快于 HBM 带宽，导致小 Batch Decode 更难吃满 Tensor Core。

2. **长上下文下的“分母崩塌效应”与 MQA/GQA 的必要性**：
   当上下文长度 $S$ 足够大，使得 $S \cdot c_{\text{kv}} \ge \frac{2 P B_{\text{HBM}}}{F_{\text{chip}}}$ 时，分母变为零或负数——**无论批大小 $b$ 增至多大，单步 KV Cache 的 HBM 读取耗时永远大于矩阵乘计算耗时**，系统被永久锁死在内存带宽受限区！
   - 标准 MHA（$H_{\text{kv}} = H_q$）的 $c_{\text{kv}}$ 极大，极早触发分母崩塌与 HBM 容量溢出；
   - **Multi-Query Attention (MQA, $H_{\text{kv}}=1$)**（及现代 **GQA**）将 $c_{\text{kv}}$ 压缩 $H_q\times$（如 PaLM 540B 中 $48\times$），彻底推迟分母崩塌，配合按 Batch 切分避免 $T > H_{\text{kv}}$ 时的 KV 复制，实现高达 **$32\times$ 的上下文长度扩展**。

3. **帕累托最优曲线的选择规则**：
   - **低延迟区（$b \ll b^*$）**：$t_{\text{weight}}(T) \propto 1/T$ 主导。增大 $T$（缩减 $D$）可线性聚合 $T \cdot B_{\text{HBM}}$ 带宽，大幅压低 TPOT，直至 $t_{\text{comm}}(b, T)$ 中的 $\alpha(T)$ 抵消收益（PaLM 540B 配合 INT8 权重量化压低至 **29 ms/token**）。
   - **高 MFU / 高吞吐区（$b \ge b^*$）**：$t_{\text{comp}}(b, T)$ 与 $t_{\text{weight}}$ 均以 $1/T$ 缩放，且多出的 $T$ 路通信反而白白拉长 $t_{\text{step}}$、拉低 $\text{MFU} = \frac{2 P b}{T \cdot F_{\text{chip}} \cdot t_{\text{step}}}$。此时**必须将 $T$ 压缩到刚好能装下权重和 KV 的最小值，把其余芯片全部转为独立零通信的 DP 副本（增大 $D$）**（大 Batch Prefill 达 **76% MFU**）。
</div>

<div class="callout" markdown="1">
**TPU Torus vs GPU NVLink+IB 拓扑迁移警告**：Pope 等人在 TPU v4 上能够把 2D/3D 切分无缝扩展到 64–512 芯片，依靠的是 3D Torus 芯片间高度均匀且低延迟的 ICI 链路。在 **GPU 集群**中，节点内 NVLink（$450\text{ GB/s}$ 单向）与节点间 InfiniBand（$50\text{–}100\text{ GB/s}$）存在近 **5–9 倍带宽断崖**，因此生产环境一般将高同步频次的 TP / Ulysses SP 严格限制在**单节点 NVLink 域内（$T \le 8$）**，跨节点则切换为 PP、DP 或 Prefill–Decode 异构分离（Lecture 06）。
</div>

---

## 5. 自动并行搜索与运行期弹性并行演进全景

从静态离线搜索（FlexFlow、Alpa）到动态运行时自适应（LoongServe、Arctic），四代系统围绕“搜什么空间、如何建模代价、何时决定策略”展开持续演化：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>静态图离线编译：FlexFlow &amp; Alpa</h4>
    <ul>
      <li><strong>FlexFlow (SOAP)</strong>：算子级自由切分 S/O/A/P 四维，依靠一次性算子实测 Profile + 增量关键路径模拟（提速 $1000\times$）驱动 MCMC 搜索，最高加速 $3.8\times$。</li>
      <li><strong>Alpa (ILP + DP)</strong>：针对异构层级集群，下层用 ILP 在高速子网格内求最优混合 DP+TP，上层用 DP 优化流水线阶段切分与 1F1B 气泡。</li>
      <li><strong>推理短板</strong>：假设静态图与固定批形状，未显式建模跨步驻留的 KV Cache 与 Prefill/Decode 阶段异构性。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>推理运行期弹性并行：LoongServe &amp; Arctic</h4>
    <ul>
      <li><strong>LoongServe (ESP)</strong>：迭代级动态调整长上下文请求的序列并行度；KV 切片原地驻留不迁移，Decode 时仅广播微小 $Q_t$ 并规约局部注意力统计量。</li>
      <li><strong>Arctic (Shift Parallelism)</strong>：利用 Ulysses SP 与 TP <strong>KV 物理布局完全一致</strong>的性质，在同一组 GPU 上按瞬时 Batch 在 SP（省 $14.2\times$ 通信）与 TP（低 TPOT）间零成本瞬时切换。</li>
      <li><strong>生产定位</strong>：兼顾 SLA 与吞吐波峰波谷，无需像静态集群那样在低并发延迟与高并发吞吐间做死板折中。</li>
    </ul>
  </div>
</div>

---

## 6. 深度定量与架构思考题（含完整解析）

{% details 自测题 1：8×H100 上 Llama-3 70B 的 TP vs DP 屋顶线临界批大小与显存–带宽拐点 %}
**题目**：考虑在单机 8×H100 SXM（80 GB HBM/卡，单卡 BF16 峰值算力 $F_{\text{chip}} = 989\text{ TFLOPS}$，HBM 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，NVLink 单向聚合带宽 $B_{\text{ICI}} = 450\text{ GB/s}$）上部署 BF16 精度的 70B 模型（$P = 70\times 10^9$，$b_w = b_a = b_{\text{kv}} = 2\text{ B}$，$L = 80$，$d = 8192$，$H_q = 64$，$H_{\text{kv}} = 8$，$d_h = 128$）。

1. 精确计算单 Token 全层 KV Cache 字节数 $c_{\text{kv}}$，以及忽略 KV 读取时的硬件理论临界批大小 $b_0^*$。
2. 当请求平均上下文长度 $S = 4096$ 时，计算单请求 KV 体积，并验证 $b^*(4096)$ 是否存在有限正数解？解释该结果的物理含义；作为对比，当 $S = 512$ 时 $b^*(512)$ 是多少？
3. 在 $S = 4096$ 下，对比 **$T = 8, D = 1$** 与 **$T = 4, D = 2$**（注：为何不能选 $T = 2, D = 4$？）在集群总并发 $B = 4$ 与 $B = 128$ 时的单步 TPOT、集群吞吐（tok/s）与 MFU（忽略同步延迟 $\alpha$ 与轻微计算–访存重叠误差）。

**参考解析**：

1. **单 Token KV 体积与理论临界批大小 $b_0^*$**：
   - 全层 KV Cache 体积：

     $$c_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB} \approx 0.328\text{ MB}$$

   - 忽略 KV 读写的理论临界批大小：

     $$b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}} = \frac{989 \times 10^{12} \times 2}{2 \times 3.35 \times 10^{12}} \approx \mathbf{295.2\text{ tokens/replica}}$$

2. **$S = 4096$ 与 $S = 512$ 下的 $b^*(S)$ 分析**：
   - 屋顶线分母参考量：$\dfrac{2 P B_{\text{HBM}}}{F_{\text{chip}}} = \dfrac{2 \times 70\times 10^9 \times 3.35\times 10^{12}}{989\times 10^{12}} \approx 4.742\times 10^8\text{ B} = 474.2\text{ MB}$。
   - 当 **$S = 4096$**：单请求 KV 体积 $S \cdot c_{\text{kv}} = 4096 \times 327{,}680\text{ B} = 1{,}342{,}177{,}280\text{ B} = \mathbf{1.342\text{ GB}}$（$1.25\text{ GiB}$）。此时分母 $474.2\text{ MB} - 1342\text{ MB} < 0$，**不存在有限正数解 $b^*$**！物理含义：在 BF16 H100 上，每增加 1 个 $S=4096$ 的并发请求，带来 $1.342\text{ GB}$ 的 KV HBM 读取（耗时 $0.401\text{ ms}$）却仅新增 $140\text{ GFLOPs}$ 线性计算（耗时 $0.142\text{ ms}$），**KV 读取增长比计算增长更快**，系统无论 Batch 多大都永久处于 HBM 带宽受限区（除非改用 FP8 KV / 权重量化 / MLA）。
   - 当 **$S = 512$**：$S \cdot c_{\text{kv}} = 512 \times 327{,}680\text{ B} = 167.8\text{ MB} < 474.2\text{ MB}$，故：

     $$b^*(512) = \frac{140 \times 10^9\text{ B}}{474.2\text{ MB} - 167.8\text{ MB}} \approx \mathbf{457\text{ tokens/replica}}$$

3. **$S = 4096$ 下的配置对比**（总权重 $140\text{ GB}$）：
   - 先验证显存可行性：若选 $T=2, D=4$，每卡仅权重即占 $70\text{ GB}$，在 $80\text{ GB}$ H100 上剩余不足 $10\text{ GB}$，连 $B=128$（每副本 $b=32$，每卡 KV 需 $32 \times 1.342 / 2 = 21.5\text{ GB}$）都装不下，故至少需要 $T \ge 4$（单卡权重 $35\text{ GB}$）。
   - **低并发 $B = 4$**：
     - **$T=8, D=1$（每副本 $b=4$）**：$t_{\text{weight}} = \frac{140}{8 \times 3350} = 5.22\text{ ms}$，$t_{\text{kv}} = \frac{4 \times 1.342}{8 \times 3350} = 0.20\text{ ms}$，$t_{\text{comp}} = \frac{2\times 70\times 10^9 \times 4}{8\times 989\times 10^{12}} = 0.07\text{ ms}$，$t_{\text{comm}} = 2\times 80 \times \frac{14}{8} \times \frac{4 \times 8192 \times 2}{450\times 10^9} = 0.04\text{ ms}$（实际以启动延迟为主约 $1\text{–}2\text{ ms}$）。理想 $\text{TPOT} \approx \mathbf{5.46\text{ ms}}$，吞吐 $\approx 733\text{ tok/s}$，$\text{MFU} \approx 1.3\%$。
     - **$T=4, D=2$（每副本 $b=2$）**：$t_{\text{weight}} = \frac{140}{4 \times 3350} = 10.45\text{ ms}$，$t_{\text{kv}} = \frac{2\times 1.342}{4\times 3350} = 0.20\text{ ms}$，$t_{\text{comm}} \approx 0.02\text{ ms}$。$\text{TPOT} \approx \mathbf{10.67\text{ ms}}$，延迟劣化近 $2\times$。低并发必须选 $T=8$。
   - **高并发 $B = 128$**：
     - **$T=8, D=1$（每副本 $b=128$）**：$t_{\text{weight}} = 5.22\text{ ms}$，$t_{\text{kv}} = \frac{128\times 1.342}{8\times 3350} = 6.41\text{ ms}$（KV 访存已反超权重访存！），访存合计 $11.63\text{ ms} > t_{\text{comp}} = 2.26\text{ ms}$；$t_{\text{comm}} = 2\times 80 \times 1.75 \times \frac{128\times 8192\times 2}{450\times 10^9} = 1.30\text{ ms}$。总 $\text{TPOT} \approx \mathbf{12.93\text{ ms}}$，集群总吞吐 $\approx \frac{128}{0.01293} = \mathbf{9{,}900\text{ tok/s}}$，$\text{MFU} = \frac{140\times 10^9 \times 9900}{8\times 989\times 10^{12}} \approx \mathbf{17.5\%}$。
     - **$T=4, D=2$（每副本 $b=64$）**：$t_{\text{weight}} = 10.45\text{ ms}$，$t_{\text{kv}} = \frac{64\times 1.342}{4\times 3350} = 6.41\text{ ms}$，访存合计 $16.86\text{ ms}$；$t_{\text{comm}} = 2\times 80 \times 1.5 \times \frac{64\times 8192\times 2}{450\times 10^9} = 0.56\text{ ms}$。总 $\text{TPOT} \approx \mathbf{17.42\text{ ms}}$，集群吞吐 $\approx \frac{128}{0.01742} = \mathbf{7{,}348\text{ tok/s}}$，$\text{MFU} \approx \mathbf{13.0\%}$。可见在未突破带宽墙且权重仍占较大比例时，$T=8$ 依然兼具更低 TPOT 与更高吞吐；直到权重占比远小于计算（例如小模型或极高算力利用率场景）或通信成为瓶颈时，缩小 $T$ 扩大 $D$ 才会反超。
{% enddetails %}

{% details 自测题 2：64K 长文本 Prefill 下 TP vs Ulysses SP 精确通信量对比与 P > H_kv 破局 %}
**题目**：沿用 Llama-3 70B 参数（$H_q = 64, H_{\text{kv}} = 8, d = 8192, L = 80, b_a = 2\text{ B}$），对单条 $S = 65{,}536$（$64\text{K}$）Token 的长文本执行 Prefill（$B_{\text{tok}} = 65{,}536$）。

1. 在 $P = 8$ 张 H100（NVLink 单向带宽 $B_{\text{ICI}} = 450\text{ GB/s}$）上，分别计算 TP 与 Arctic Ulysses SP 整模型 80 层的单卡通信字节数（GB）及理论纯通信传输时间（ms）。
2. 若希望扩展至跨两台 8 卡节点共 $P = 16$ 张 GPU（此时 $P = 16 > H_{\text{kv}} = 8$），直接运行 Ulysses SP 与 Shift Parallelism 会遇到什么结构性障碍？请给出工程化解方案。

**参考解析**：

1. **80 层单卡通信量与耗时对比**：
   - 先算单层完整激活张量体积：

     $$M = B_{\text{tok}} \cdot d \cdot b_a = 65{,}536 \times 8192 \times 2\text{ B} = 1{,}073{,}741{,}824\text{ B} = 1.0737\text{ GB}\;(= 1.0\text{ GiB})$$

   - **TP ($P=8$)**：每层执行 2 次 Ring AllReduce，80 层总计单卡发送：

     $$V_{\text{TP}}^{\text{total}} = 80 \times 4 \times \frac{7}{8} \times 1.0737\text{ GB} = 280 \times 1.0737\text{ GB} = \mathbf{300.65\text{ GB}}$$

     在 $450\text{ GB/s}$ 互联上，仅通信传输时间就达 $\frac{300.65}{450} \approx \mathbf{668.1\text{ ms}}$（即使计入部分计算重叠，仍严重拖慢 TTFT）。
   - **Ulysses SP ($P=8$)**：由 $H_{\text{kv}}/H_q = 8/64 = 0.125$，80 层总计单卡发送：

     $$V_{\text{Ulysses}}^{\text{total}} = 80 \times \left(2 + 2 \times 0.125\right) \times \frac{7}{8} \times \frac{1.0737\text{ GB}}{8} = 80 \times 2.25 \times \frac{7}{8} \times 0.1342\text{ GB} = \mathbf{21.14\text{ GB}}$$

     验证比值：$\frac{21.14}{300.65} = \frac{9}{128} = \frac{1}{14.22}$。在 $450\text{ GB/s}$ NVLink 上理论通信时间仅为 $\frac{21.14}{450} \approx \mathbf{47.0\text{ ms}}$——直接从 TTFT 中削减了超过 **$621\text{ ms}$** 的通信时间！

2. **$P = 16 > H_{\text{kv}} = 8$ 的结构性障碍与工程解法**：
   - **双重障碍**：
     1. **KV 头无法整除切分导致的显存复制**：Ulysses SP 的 All-to-All 必须将 KV 头切分给 $P$ 张卡；当 $P=16 > H_{\text{kv}}=8$ 时，每 2 张卡被迫复制相同的 1 个 KV 头，使全局 KV Cache 显存占用与读取冗余翻倍；
     2. **跨节点 IB 带宽断崖破坏切换**：节点间 InfiniBand（$50\text{–}100\text{ GB/s}$）比节点内 NVLink 慢 $5\text{–}9\times$，若在 Decode 阶段切回 $16$ 路跨节点 TP，每层两次跨节点 AllReduce 延迟将彻底恶化 TPOT。
   - **工程化解方案**：
     - **混合二维序列并行（2D Hybrid SP = Ulysses $\times$ Ring/Context Parallelism）**：在**节点内 NVLink 域**运行 $P_{\text{u}} = H_{\text{kv}} = 8$ 路 Ulysses SP（零 KV 头冗余，且单机内仍可无缝切换 TP=8），在**节点间 IB 域**沿序列长度再切 $P_{\text{r}} = 2$ 路 Ring Attention（通过 P2P 异步环形传递 KV 块并与 FlashAttention 计算完全流水重叠，将低带宽 IB 通信隐藏在 $O(S^2)$ 注意力计算之下）；
     - 或者对超长上下文 Decode 采用 Lecture 12 的 **Helix Parallelism**（在 Attention 阶段按序列切分 KV、在 FFN 阶段动态重切分为 TP/EP）。
{% enddetails %}

{% details 自测题 3：Pope et al. TPU v4 多轴切分通信缩放、INT8 量化与 MQA 32× 上下文增益 %}
**题目**：参考 Pope et al. (2023) 的 TPU v4 解析模型。设某 TPU v4 切片含 $N = 64$ 颗芯片（单芯 BF16 算力 $F_{\text{chip}} = 275\text{ TFLOPS}$，$B_{\text{HBM}} = 1.2\text{ TB/s}$，ICI 链路单向带宽 $B_{\text{ICI}} = 50\text{ GB/s}$，激活字节宽 $b_a = 2\text{ B}$），部署一个 $P = 540\text{ B}$、$L = 118$、$d = 18{,}432$、$H_q = 48$、$d_h = 256$ 的 PaLM 尺度模型（注：此为近似 PaLM 540B 超参数量级）。

1. 计算在 BF16 权重（$b_w = 2$）与 INT8 权重量化（$b_w = 1$）下，该 TPU v4 芯片的理想屋顶线临界批大小 $b_0^*$ 各为多少？
2. 比较单步 Decode（设批大小 $b = 16$，总 TP 芯片数 $T = 64$）时，**1D 权重平稳切分**与组织为 $8 \times 8$ 网格的 **2D 权重–激活联合切分**在每层激活通信量与同步环路跳数上的量级差异。
3. 已知单芯片可用 HBM 为 $32\text{ GB}$（扣除权重与系统保留后，假设 $64$ 芯片共计剩余 $920\text{ GB}$ HBM 可用于存放 $b = 16$ 条并发请求的 KV Cache）。对比 **MHA（$H_{\text{kv}} = 48$）** 与 **MQA（$H_{\text{kv}} = 1$）**（均采用 BF16 KV，$b_{\text{kv}} = 2\text{ B}$）所能支持的最大上下文长度 $S_{\max}$（假设 MQA 下采用按 Batch/头混合切分，消除了 KV 跨卡复制）。

**参考解析**：

1. **BF16 vs INT8 权重量化下的临界批大小 $b_0^*$**：
   - BF16（$b_w = 2$）：

     $$b_0^*(\text{BF16}) = \frac{275 \times 10^{12} \times 2}{2 \times 1.2 \times 10^{12}} \approx \mathbf{229\text{ tokens/replica}}$$

   - INT8 权重量化（$b_w = 1$）：

     $$b_0^*(\text{INT8}) = \frac{275 \times 10^{12} \times 1}{2 \times 1.2 \times 10^{12}} \approx \mathbf{115\text{ tokens/replica}}$$

   INT8 量化不仅把小 Batch 下受权重支配的 TPOT 削减近一半，同时使到达算力屋顶线拐点所需的并发度门槛减半。

2. **64 芯片 1D 切分 vs $8 \times 8$ 2D 切分的通信量级对比**：
   - **1D TP ($T = 64$)**：每层激活全量字节数 $M_a = b \cdot d \cdot b_a = 16 \times 18{,}432 \times 2\text{ B} \approx 589.8\text{ KB}$。1D 环长 $64$ 跳（跨环最大跳数 $O(T) = 64$），每次 AllReduce 单卡传输 $2 \frac{63}{64} M_a \approx 1.16\text{ MB}$，通信步数多且同步延迟 $\alpha(64)$ 极重。
   - **2D Weight-Activation Sharding ($8 \times 8$)**：激活按 $X=8$ 切分批维、按 $Y=8$ 切分特征维，权重按 $8 \times 8$ 双轴切分。每次集合通信仅在长度为 $\sqrt{64} = 8$ 的短子环上执行，同步环路跳数从 $64$ 骤降 $8\times$ 至 $8$；同时由于待传输的局部激活已经沿另一轴预先缩小为 $1/8$（约 $73.7\text{ KB}$），单卡每层带宽传输量也大致按 $\sqrt{T} = 8\times$ 量级缩减，使小 Batch Decode 下的 ICI 通信瓶颈大幅缓解。

3. **MHA vs MQA 最大上下文长度 $S_{\max}$**：
   - **MHA ($H_{\text{kv}} = 48$) 单 Token 全层 KV 体积**：

     $$c_{\text{kv}}^{\text{MHA}} = 2 \times 118 \times 48 \times 256 \times 2\text{ B} = 5{,}799{,}936\text{ B} \approx 5.80\text{ MB/token}$$

     当 $b = 16$ 时，每步总占用 $16 \times 5{,}799{,}936\text{ B} \approx 92.80\text{ MB/token}$。在 $920\text{ GB}$ 剩余容量下，即使不计 $T=64 > 48$ 带来的头复制损耗，理论最大上下文长度也仅为：

     $$S_{\max}^{\text{MHA}} \le \frac{920 \times 10^9}{92.80 \times 10^6} \approx \mathbf{9{,}914\text{ tokens}}$$

     （若考虑 $T=64 > 48$ 时的 KV 头被迫整卡复制，实际单请求可用长度进一步折半至约 $4\text{K–}5\text{K}$！）
   - **MQA ($H_{\text{kv}} = 1$) 单 Token 全层 KV 体积**：

     $$c_{\text{kv}}^{\text{MQA}} = 2 \times 118 \times 1 \times 256 \times 2\text{ B} = 120{,}832\text{ B} \approx 0.121\text{ MB/token}$$

     当 $b = 16$ 且采用按 Batch 切分（无复制）时，每 Token 长度全集群仅占 $16 \times 120{,}832\text{ B} \approx 1.933\text{ MB}$，理论支持上下文长度飙升至：

     $$S_{\max}^{\text{MQA}} \approx \frac{920 \times 10^9}{1.933 \times 10^6} \approx \mathbf{475{,}867\text{ tokens}}$$

     相比 MHA 实际受复制限制的场景实现了高达 **$32\times$–$48\times$ 的上下文扩展能力**，同时 Decode 阶段每步 KV 读取耗时同步骤降 $48\times$！
{% enddetails %}

---

<div class="takeaway">
<strong>Lecture 02 精学总结</strong>：分布式推理并行的本质是在<strong>计算（FLOPs）、HBM 带宽（权重 + KV）、以及片间互联（通信字节 + $\alpha(T)$ 启动延迟）</strong>之间求解多目标帕累托最优。掌握了 Pope et al. 的屋顶线临界批大小 $b^*(S)$、Ulysses SP 相对 TP 的 $(1 + H_{\text{kv}}/H_q)/(2P)$ 通信缩放率、以及统一 KV 头布局带来的零重排切换能力，你就掌握了从单机多卡扩展到千卡推理集群的核心第一性原理。
</div>
