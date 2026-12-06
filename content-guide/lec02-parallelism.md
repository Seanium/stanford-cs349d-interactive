分布式并行决定了大语言模型推理集群在多卡、多机环境下的延迟下限（TTFT / TPOT）与硬件算力利用率上限（MFU / Goodput）。本精学指南覆盖 Stanford CS349D **Lecture 02: Parallelism**（2026 春季，Christos Kozyrakis 主讲）的全部五篇文献——精读论文 [FlexFlow](https://arxiv.org/abs/1807.05358) 与 [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102)，以及选读论文 [Alpa](https://arxiv.org/pdf/2201.12023)、[LoongServe](https://dl.acm.org/doi/10.1145/3694715.3695948) 与 [Arctic Inference](https://arxiv.org/abs/2507.11830)——从屋顶线物理、四维硬件账本推导、TPU 多维切分帕累托前沿，一直推进到离线自动编译与运行期弹性并行切换。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L2 · 屋顶线物理与四维账本</div>
    <p>精确推导 Prefill 与 Decode 在 FLOPs、HBM 访存、Ring AllReduce 与 All-to-All 通信上的数量级分叉。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L2 · Pope et al. 多维切分与帕累托前沿</div>
    <p>展开临界批大小 $b^*(S)$ 与分母崩塌推导，掌握 2D/3D Torus 切分、INT8 量化与 MQA 扩展 $32\times$ 上下文的硬件逻辑。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L2 · 自动并行搜索：FlexFlow → Alpa</div>
    <p>对比扁平 SOAP 四维空间 + 增量模拟器 MCMC，与面向层级集群的算子内 ILP + 算子间 DP 两层编译范式。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L2 · 弹性与动态切换：LoongServe → Arctic</div>
    <p>拆解变长负载下的零 KV 迁移弹性序列并行（ESP），以及利用统一 KV 头布局在 TP 与 Ulysses SP 间零重排切换。</p>
  </div>
</div>

---

## 1. 硬件屋顶线基石：Prefill 与 Decode 的物理分叉

在讨论单引擎 KV 分页（[Lecture 03](../lec03-serving-engines/)）和集群级阶段分离（[Lecture 06](../lec06-disaggregation/)）之前，推理系统必须先解决一个跨卡基础问题：当单卡显存无法容纳模型，或单卡算力与带宽无法满足延迟 SLA 时，张量与计算应当如何切分到 $N$ 张加速器上？

决定答案的物理标尺是加速器的**屋顶线拐点（Roofline Ridge Point）**，即芯片峰值算力与 HBM 带宽之比：

$$I_{\text{ridge}} = \frac{F_{\text{chip}}}{B_{\text{HBM}}}$$

- **NVIDIA H100 SXM（BF16）**：$F_{\text{chip}} = 989\text{ TFLOPS}$，$B_{\text{HBM}} = 3.35\text{ TB/s}$，拐点 $I_{\text{ridge}} \approx \mathbf{295\text{ FLOPs/Byte}}$。
- **Google TPU v4（BF16）**：$F_{\text{chip}} = 275\text{ TFLOPS}$，$B_{\text{HBM}} = 1.2\text{ TB/s}$，拐点 $I_{\text{ridge}} \approx \mathbf{229\text{ FLOPs/Byte}}$。

同一套稠密 Transformer 权重（参数量 $P$，每参数 $b_w$ 字节）在一次前向中处理 $B_{\text{tok}}$ 个活跃 Token 时，线性投影计算量为 $2 P B_{\text{tok}}$ FLOPs，权重访存量为 $P b_w$ 字节。忽略 KV Cache 时，线性层的算术强度为：

$$I_{\text{linear}} = \frac{2 P B_{\text{tok}}}{P b_w} = \frac{2 B_{\text{tok}}}{b_w}$$

在 BF16（$b_w = 2\text{ B}$）下，$I_{\text{linear}} = B_{\text{tok}}\text{ FLOPs/Byte}$。这直接将自回归推理撕裂成两个动力学性质截然相反的阶段：

1. **Prefill 阶段（计算受限，Compute-Bound）**：一次并行处理全部输入 Token（$B_{\text{tok}} = b \cdot S$）。以 Llama-3 70B BF16（$P = 70\times 10^9$，$L = 80$，$d = 8192$，$H_q = 64$，$H_{\text{kv}} = 8$，$d_h = 128$）单条 $S = 4096$ 请求为例，线性计算达 $5.73\times 10^{14}$ FLOPs，权重读取 $140\text{ GB}$，仅线性部分算术强度即达 **$4096\text{ FLOPs/Byte}$** $\gg 295$。此时压低 TTFT 的核心阻力是**大张量激活同步通信**（如长序列下的 TP AllReduce）与**流水线气泡**。
2. **Decode 阶段（显存带宽 + 互联延迟受限，Memory-Bound）**：每步仅为每条请求生成 1 个新 Token（$B_{\text{tok}} = b$）。仍以 Llama-3 70B 在 $b = 1, S = 4096$ 为例，全模型总计算量约 $1.51\times 10^{11}$ FLOPs（线性 $1.40\times 10^{11}$ + 注意力 $1.07\times 10^{10}$），却必须从 HBM 读入 $140\text{ GB}$ 权重与 $1.34\text{ GB}$ 历史 KV Cache，算术强度跌至 **$1.07\text{ FLOPs/Byte}$** $\ll 295$，Tensor Core 利用率不足 $1\%$。此时压低 TPOT 必须**聚合多卡 HBM 带宽**，而推高集群 Goodput 则要求**压缩跨卡同步通信并扩大并发副本**。

<div class="intuition-box">
<div class="box-label">核心系统定律 · 静态并行悖论（Static Parallelism Paradox）</div>

不存在一种单一的静态并行配置，能够同时在**低并发交互延迟**（需要高路数 TP 聚合 HBM 带宽）、**高并发吞吐**（需要高路数 DP 消除跨卡通信）以及**超长上下文 Prefill**（需要序列并行规避大激活 AllReduce）三种负载下达到最优。整个 Lecture 02 的演进脉络，正是先用解析屋顶线刻画这一帕累托边界（Pope et al.），再推进至离线自动编译（FlexFlow $\to$ Alpa）与运行期弹性重组及无缝切换（LoongServe $\to$ Arctic）。

</div>

---

## 2. 四大并行范式精确硬件账本与公式推导

### 2.1 统一参数口径与单卡四维对照表

设模型总参数量为 $P$（线性权重占主导，忽略 Norm 与偏置），层数 $L$，隐藏维度 $d = H_q d_h$，Query 头数 $H_q$，KV 头数 $H_{\text{kv}}$，单头维度 $d_h$；权重、激活与 KV Cache 的每元素字节宽分别为 $b_w, b_a, b_{\text{kv}}$。单 Token 全层 KV Cache 体积为：

$$c_{\text{kv}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}}$$

设可用加速器数为 $N$，整组在当前步共同处理 $b$ 条平均上下文长度为 $S$ 的请求（Prefill 步 $B_{\text{tok}} = b S$，Decode 步 $B_{\text{tok}} = b$）。在相同 $N$ 张卡上纯运行 **TP**、**Ulysses SP**（设 $N \le H_{\text{kv}}$）、**DP** 或 **PP**（$M$ 个微批）的单卡精确硬件开销如下：

| 单卡度量维度（整模型 $L$ 层 / 每步） | Tensor Parallelism (TP = $N$) | Ulysses Sequence Parallelism (SP = $N \le H_{\text{kv}}$) | Data Parallelism (DP = $N$) | Pipeline Parallelism (PP = $N$, $M$ 微批) |
| :--- | :--- | :--- | :--- | :--- |
| **权重驻留显存** | $\dfrac{P b_w}{N}$ | $P b_w$（完整副本或配合 ZeRO） | $P b_w$（每卡完整副本） | $\dfrac{P b_w}{N}$（各阶段 $L/N$ 层） |
| **KV Cache 驻留显存** | $\dfrac{b S c_{\text{kv}}}{N}$（按头切分，无冗余） | $\dfrac{b S c_{\text{kv}}}{N}$（Attention 按头切分，与 TP 同布局） | $\dfrac{b S c_{\text{kv}}}{N}$（各卡独立存 $b/N$ 请求） | $\dfrac{b S c_{\text{kv}}}{N}$（仅存本阶段 $L/N$ 层） |
| **Prefill 单卡 FLOPs** | $\dfrac{2 P b S + 4 L b S^2 d}{N}$ | $\dfrac{2 P b S + 4 L b S^2 d}{N}$ | $\dfrac{2 P b S + 4 L b S^2 d}{N}$ | $\dfrac{2 P b S + 4 L b S^2 d}{N}$（伴随 $\frac{N-1}{M+N-1}$ 气泡） |
| **Decode 单卡 FLOPs** | $\dfrac{2 P b + 4 L b S d}{N}$ | $\dfrac{2 P b + 4 L b S d}{N}$ | $\dfrac{2 P b + 4 L b S d}{N}$ | $\dfrac{2 P b + 4 L b S d}{N}$ |
| **单步 HBM 权重读取** | $\dfrac{P b_w}{N}$（聚合 $N\times$ 带宽） | $P b_w$（每卡读全量权重） | $P b_w$（每卡读全量权重） | $\dfrac{P b_w}{N}$（仅读本阶段 $L/N$ 层） |
| **单步 HBM KV 读取** | $\dfrac{b S c_{\text{kv}}}{N}$ | $\dfrac{b S c_{\text{kv}}}{N}$ | $\dfrac{b S c_{\text{kv}}}{N}$ | $\dfrac{b S c_{\text{kv}}}{N}$ |
| **单卡总通信字节量** | $4 L \dfrac{N-1}{N} B_{\text{tok}} d b_a$（$2L$ 次 AllReduce） | $2 L\!\left(1 + \dfrac{H_{\text{kv}}}{H_q}\right)\dfrac{N-1}{N}\dfrac{B_{\text{tok}} d b_a}{N}$（$2L$ 次 All-to-All） | **$0$**（推理无梯度同步） | $B_{\text{tok}} d b_a$（每阶段边界 P2P；中间卡收发各一份） |
| **跨卡同步延迟次数** | $2 L$ 次全局集合通信（$\alpha(N)$ 敏感） | $2 L$ 次全局 All-to-All（$\alpha(N)$ 敏感） | **$0$ 次** | $N - 1$ 跳串行流水依赖（单请求气泡重） |

### 2.2 完整数学推导：FLOPs、通信字节量与流水线气泡

<div class="formula-card">
<div class="box-label">公式推导 A · Transformer 计算量、TP vs Ulysses SP 通信比与 PP 气泡率</div>

**1. 线性层与注意力层 FLOPs 拆解**

- **线性投影**：单次乘加（MAC）计 $2$ FLOPs。权重总参数 $P$ 对每个活跃 Token 执行一次乘加，全模型线性投影总计算量为 $2 P B_{\text{tok}}$。
- **Prefill 注意力**：单层单条长度为 $S$ 的序列计算 $Q K^T$（$[S, d_h] \times [d_h, S]$，共 $H_q$ 头）需 $2 H_q S^2 d_h = 2 S^2 d$ FLOPs；计算 $A V$（$[S, S] \times [S, d_h]$）再需 $2 S^2 d$ FLOPs。整模型 $L$ 层共 $4 L b S^2 d$ FLOPs（利用因果下三角掩码可跳过上三角，实际有效计算减半为 $2 L b S^2 d$）。
- **Decode 注意力**：单步每条请求仅有 $1$ 个新 Query 向量与长度 $S$ 的历史 Key/Value 交互，单层计算 $q_t K^T$ 与 $a_t V$ 各需 $2 S H_q d_h = 2 S d$ FLOPs，整模型合计 $4 L b S d$ FLOPs。

**2. TP 的 Ring AllReduce 通信量推导**

在 Megatron-LM 风格的 $N$ 路张量并行中，每层 Transformer 在 Attention 输出投影 $W_O$（行切分）与 FFN 下投影 $W_{\text{down}}$（行切分）后各执行 $1$ 次 `AllReduce`，规约体积 $M = B_{\text{tok}} d b_a$ 的激活张量。在带宽最优的 Ring AllReduce 中，算法分为两步：

1. **Scatter-Reduce**：将 $M$ 分为 $N$ 块，每卡沿环发送 $N-1$ 次、每次 $\frac{M}{N}$，单卡单向发送量 $\frac{N-1}{N} M$；
2. **AllGather**：将规约后的 $N$ 块广播回所有卡，单卡再单向发送 $\frac{N-1}{N} M$。

单次 Ring AllReduce 每卡单向发送 $2\frac{N-1}{N} M$（全双工 NVLink 上收发并行），故每层两处同步合计单卡单向通信量：

$$V_{\text{TP}}^{\text{layer}} = 2 \times 2\,\frac{N-1}{N}\,M = 4\,\frac{N-1}{N}\,B_{\text{tok}} d b_a$$

**3. Ulysses SP 的双 All-to-All 通信量与精确削减比**

在 $N$ 路 Ulysses SP（$N \le H_{\text{kv}}$）中，激活在进入线性层与 FFN 时沿 Token 维均分，每卡仅持有 $\frac{B_{\text{tok}}}{N}$ 个 Token，$W_{QKV}, W_O$ 与 FFN 全程本地计算，**零 AllReduce**。通信仅发生在 Attention 前后的两次矩阵转置（All-to-All）：

- **Attention 前（Token 切分 $\to$ Head 切分）**：每卡本地生成的 $Q$ 体积为 $\frac{M}{N}$，而 GQA 下的 $K$ 与 $V$ 各自体积仅为 $\frac{H_{\text{kv}}}{H_q}\cdot\frac{M}{N}$。执行按头切分的 All-to-All 时，每卡保留本地 $\frac{1}{N}$ 切片，将其余 $\frac{N-1}{N}$ 切片发往另外 $N-1$ 张卡，单卡发送量为：

$$V_{\text{pre-attn}} = \left(1 + 2\frac{H_{\text{kv}}}{H_q}\right)\frac{N-1}{N}\cdot\frac{M}{N}$$

- **Attention 后（Head 切分 $\to$ Token 切分）**：每卡输出局部注意力结果 $O_i$，形状 $[B_{\text{tok}}, d/N]$，体积同样为 $\frac{M}{N}$。保留本地 $\frac{1}{N}$ Token 并将其余 $\frac{N-1}{N}$ 发回对应卡，单卡发送量为：

$$V_{\text{post-attn}} = \frac{N-1}{N}\cdot\frac{M}{N}$$

两项相加得到 Ulysses SP 单层单卡总发送字节量：

$$V_{\text{Ulysses}}^{\text{layer}} = V_{\text{pre-attn}} + V_{\text{post-attn}} = 2\left(1 + \frac{H_{\text{kv}}}{H_q}\right)\frac{N-1}{N}\cdot\frac{B_{\text{tok}} d b_a}{N}$$

将其与 $V_{\text{TP}}^{\text{layer}}$ 作比，公共因子 $\frac{N-1}{N} B_{\text{tok}} d b_a$ 精确消去：

$$\frac{V_{\text{Ulysses}}^{\text{layer}}}{V_{\text{TP}}^{\text{layer}}} = \frac{2\left(1 + H_{\text{kv}}/H_q\right) / N}{4} = \frac{1 + H_{\text{kv}}/H_q}{2 N}$$

- **标准 MHA**（$H_{\text{kv}} = H_q$）：比值为 $\frac{1}{N}$，$N = 8$ 时通信量削减 **$8\times$**；
- **现代 GQA**（如 Llama-3 70B，$H_{\text{kv}}/H_q = 8/64 = 1/8$）：$N = 8$ 时比值为 $\frac{1 + 0.125}{16} = \frac{9}{128} \approx \mathbf{7.03\%}$，通信字节量比 TP **减少 $14.22\times$**。

**4. Pipeline Parallelism 气泡率推导**

将模型均分为 $N$ 个连续层阶段，单微批在每个阶段的执行耗时为 $t_s$。批内切分 $M$ 个微批注入流水线时，首个微批经历 $N - 1$ 步预热进入最后阶段，随后每 $t_s$ 产出 $1$ 个微批，端到端耗时为 $(M + N - 1) t_s$。对比理想无气泡耗时 $M t_s$，流水线空闲气泡占比为：

$$r_{\text{bubble}} = \frac{(M + N - 1)t_s - M t_s}{(M + N - 1)t_s} = \frac{N - 1}{M + N - 1}$$

在低并发单请求 Decode（$M = 1$）下，$r_{\text{bubble}} = \frac{N-1}{N}$（$N = 8$ 时高达 $87.5\%$ 算力空转），无法像 TP 那样聚合多卡 HBM 带宽压低单请求 TPOT；仅当 $M \gg N$ 时气泡才趋近于零。

</div>

### 2.3 交互实验：8×H100 节点并行策略区制跃迁

拖动下方两个滑块，重点观察三处区制边界跃迁：
1. 固定 **Concurrency = 4**，将 **Context Length** 从 `16 K` 拉升至 `32 K` 以上：观察推荐策略如何从纯 `TP=8` 切换为 `Ulysses SP (Prefill) + TP=8 (Decode)`，体会长输入下削减 AllReduce 的必要性；
2. 固定 **Context Length = 16 K**，将 **Concurrency** 依次调至 `8` $\to$ `24` $\to$ `64`：观察系统如何在**低并发高 TP**（聚带宽）、**中等波动流量 Shift Parallelism**（动态切换）与**高并发高 DP**（消通信）之间切换。

<div data-widget="cs349d-parallel-tradeoff"></div>

---

## 3. Pope et al. (MLSys 2023)：多维切分与延迟–MFU 帕累托前沿（Required 2）

**核心文献**：Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury (Google Research), *Efficiently Scaling Transformer Inference*, MLSys 2023 ([arXiv:2211.05102](https://arxiv.org/abs/2211.05102)).

### 3.1 超大规模推理的三重物理壁垒与 TPU v4 多维切分

当模型规模跨入 500B+ 量级（如 **PaLM 540B**，上下文长度 2048+）并要求低延迟交互生成时，推理系统同时撞上三重物理墙：
1. **显存容量墙**：PaLM 540B 仅 BF16 权重即占 $1.08\text{ TB}$，远超单芯 HBM 容量（TPU v4 $32\text{ GB}$、H100 $80\text{ GB}$），长上下文并发 KV Cache 更进一步占用数百 GB；
2. **HBM 带宽墙**：小 Batch Decode 每读 $1\text{ B}$ 权重仅做约 $1\text{–}2$ FLOPs，硬件 MFU 仅 $1\%$–$5\%$；
3. **跨片通信墙**：每层激活同步不仅受限于片间带宽 $B_{\text{ICI}}$，更受限于随芯片环路跳数增长的协议启动延迟 $\alpha(T)$——在极低延迟区间，$\alpha(T)$ 会取代 HBM 读取成为第一瓶颈。

针对具备 3D Torus 片间高速互联（ICI，每链路约 $50\text{ GB/s}$ 双向）的 TPU v4，考虑单层线性变换 $Y = X W$（$X \in \mathbb{R}^{B \times d}$，$W \in \mathbb{R}^{d \times f}$，$N$ 颗芯片），Pope 等人对比了三类张量切分范式：

| 切分范式 | 权重与激活驻留布局 | 每层集合通信形态 | 同步环路跳数 | 单卡激活通信量级 | 核心适用区间 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1D Weight-Stationary**（传统 TP） | 权重沿行/列切为 $N$ 份常驻 HBM；激活全量流转 | 全环 `AllGather` + `ReduceScatter` / `AllReduce` | $O(N)$ | $O(B d)$（不随 $N$ 减小） | 小/中 Batch、单机小规模 $N \le 8$ |
| **1D Activation-Stationary** | 激活按批/序列驻留本地；权重临时拉取 | 全环 `AllGather(W)`（类似 ZeRO-3 / FSDP） | $O(N)$ | 传权重 $O(d f)$ | 极端大 $B_{\text{tok}}$ 使激活体积反超权重 |
| **2D 权重–激活联合切分**（$N = X \times Y$） | 激活切分为 $X_{[B_X, d_Y]}$；权重沿双轴切分为 $W_{[d_Y, f_X]}$ | 沿 $Y$ 轴局部 `AllGather_Y(X)` + 本地 GEMM + 沿 $X$ 轴局部 `ReduceScatter_X` | **$O(\sqrt{N})$** | **$O(B d / \sqrt{N})$** | 大芯片切片（64–512 芯）全向 Torus |
| **3D 多轴切分**（$N = X \times Y \times Z$） | 沿 3D Torus 三条正交物理轴同步切分 | 三条短子环上的局部集合通信 + 双向微块重叠 | **$O(N^{1/3})$** | **$O(B d / N^{2/3})$** | 超大规模 500B+ 模型低延迟极限扩展 |

在 2D 切分中，芯片被组织为 $X \times Y$ 物理网格（$X \approx Y \approx \sqrt{N}$）。输入激活已沿 $X$ 轴分批、沿 $Y$ 轴分特征，权重同步沿双轴切分（每芯仅存 $\frac{1}{XY}$ 权重）。执行乘法时，每次集合通信仅在长度 $\sqrt{N}$ 的行环或列环内完成，不仅将通信跳数从 $O(N)$ 压缩至 $O(\sqrt{N})$，而且被通信的激活子块已预先沿另一轴缩小为 $1/\sqrt{N}$，使 2D/3D 切分在 64–512 芯片上大幅超越 1D TP。

### 3.2 Decode 解析性能模型与临界批大小 $b^*(S)$ 逐步推导

设集群总芯片数 $N = D \cdot T$（$D$ 个零通信 DP 副本，每副本 $T$ 路模型/张量并行），每副本并发批大小为 $b$（集群总并发 $B = D b$），平均上下文长度为 $S$。在 $T \le H_{\text{kv}}$（无 KV 头复制）前提下，单步 Decode 的四项时间分量为：

1. **权重 HBM 读取**：$t_{\text{weight}}(T) = \dfrac{P b_w}{T B_{\text{HBM}}}$
2. **KV Cache HBM 读取**：$t_{\text{kv}}(b, T) = \dfrac{b S c_{\text{kv}}}{T B_{\text{HBM}}}$
3. **矩阵与注意力计算**：$t_{\text{comp}}(b, T) = \dfrac{2 P b + 4 L b S d}{T F_{\text{chip}}} \approx \dfrac{2 P b}{T F_{\text{chip}}}$
4. **跨片集合通信**（以 1D TP 每层两次 AllReduce 为例；2D 切分下带宽项获得 $\sim \sqrt{T}$ 降阶、跳数从 $O(T)$ 降至 $O(\sqrt{T})$）：

$$t_{\text{comm}}^{1\text{D}}(b, T) = 2 L \left(\alpha(T) + \frac{2(T-1)}{T}\cdot\frac{b d b_a}{B_{\text{ICI}}}\right)$$

假设计算与 HBM 访存可并行重叠，而集合通信位于关键路径上，则单步延迟（TPOT）、全集群生成吞吐与 MFU 分别为：

$$t_{\text{step}}(b, T) \approx \max\!\Big(t_{\text{comp}}(b, T),\; t_{\text{weight}}(T) + t_{\text{kv}}(b, T)\Big) + t_{\text{comm}}(b, T)$$

$$\text{Throughput}(b, T) = \frac{D \cdot b}{t_{\text{step}}(b, T)} = \frac{N \cdot b}{T \cdot t_{\text{step}}(b, T)}, \qquad \text{MFU}(b, T) = \frac{2 P \cdot \text{Throughput}(b, T)}{N \cdot F_{\text{chip}}}$$

<div class="formula-card">
<div class="box-label">公式推导 B · 屋顶线临界批大小 $b^*(S)$、分母崩塌长度 $S_{\text{crit}}$ 与帕累托铁律</div>

**步骤 1：建立计算–访存平衡方程**

令线性计算耗时等于 HBM 总读取耗时（权重 + KV Cache）：

$$\frac{2 P b}{T F_{\text{chip}}} = \frac{P b_w + b S c_{\text{kv}}}{T B_{\text{HBM}}}$$

**步骤 2：消去并行度 $T$ 并对 $b$ 移项求解**

两边同乘 $T B_{\text{HBM}}$，注意 $T$ 被完全消去（单副本屋顶线临界批大小仅取决于硬件与模型，与 $T$ 无关）：

$$\frac{2 P B_{\text{HBM}}}{F_{\text{chip}}}\, b = P b_w + S c_{\text{kv}}\, b$$

$$\left(\frac{2 P B_{\text{HBM}}}{F_{\text{chip}}} - S c_{\text{kv}}\right) b = P b_w \implies b^*(S) = \frac{P b_w}{\dfrac{2 P B_{\text{HBM}}}{F_{\text{chip}}} - S c_{\text{kv}}}$$

**步骤 3：导出三条支配推理集群设计的硬规律**

1. **短上下文极限 $b_0^*$（令 $S c_{\text{kv}} \to 0$）**：

$$b_0^* = \frac{P b_w}{2 P B_{\text{HBM}} / F_{\text{chip}}} = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}} = \frac{I_{\text{ridge}} \cdot b_w}{2}$$

- **TPU v4**：BF16（$b_w = 2$）下 $b_0^* \approx \mathbf{229}$；启用 **Weight-Only INT8 量化**（$b_w = 1$）后 $b_0^*$ 减半至 **$\mathbf{115}$**。
- **H100 SXM**：BF16 下 $b_0^* \approx \mathbf{295}$。算力代际增速远超 HBM 带宽，导致小 Batch Decode 愈发难以填满 Tensor Core。

2. **长上下文“分母崩塌临界长度” $S_{\text{crit}}$ 与 MQA/GQA 的硬件必然性**：

令 $b^*(S)$ 分母为零，解出临界上下文长度：

$$S_{\text{crit}} = \frac{2 P B_{\text{HBM}}}{F_{\text{chip}} \cdot c_{\text{kv}}}$$

一旦 $S \ge S_{\text{crit}}$，每新增 $1$ 条并发请求带来的 KV 读取耗时增量 $\frac{S c_{\text{kv}}}{T B_{\text{HBM}}}$ 就超过其计算耗时增量 $\frac{2 P}{T F_{\text{chip}}}$——**无论批大小 $b$ 增大到多少，系统永久锁定在 HBM 带宽受限区**。
- 标准 **MHA**（$H_{\text{kv}} = H_q$）的 $c_{\text{kv}}$ 极大，极早触及 $S_{\text{crit}}$ 并打满 HBM 容量；
- **Multi-Query Attention（MQA，$H_{\text{kv}} = 1$）** 将 $c_{\text{kv}}$ 压缩 $H_q\times$（PaLM 540B 中 $48\times$），直接将 $S_{\text{crit}}$ 推高 $48\times$。配合**按 Batch 维切分 KV + Attention 前后重切分**（避免 $T > H_{\text{kv}} = 1$ 时被迫跨芯片复制 KV），实现高达 **$32\times$ 的上下文长度扩展**。现代开源模型（Llama-3、Qwen2/3、Mistral）普遍采用折中的 **GQA**（$1 < H_{\text{kv}} < H_q$），在训练质量与 $4\times\text{–}8\times$ KV 带宽压缩间取得平衡。

3. **延迟–MFU 帕累托前沿的 $(T, D)$ 选择规则**：

- **低延迟区（$b \ll b^*$）**：$t_{\text{weight}}(T) \propto 1/T$ 主导。应**增大 $T$、缩减 $D$** 聚合多芯 HBM 带宽压低 TPOT，直到通信启动延迟 $\alpha(T)$ 抵消带宽收益。
- **高 MFU / 高吞吐区（$b \ge b^*$）**：计算与访存均按 $1/T$ 缩放，扩大 $T$ 不会增加总算力，却额外付出 $t_{\text{comm}}(b, T)$ 拉低 MFU。此时必须**将 $T$ 压至刚好容纳权重与 KV 的最小值，把其余芯片全部划分为独立零通信的 DP 副本（最大化 $D$）**。

</div>

### 3.3 底层系统协同优化、实证结果与 GPU 拓扑迁移边界

Pope 等人将多维切分与三项底层优化组合，在 **TPU v4** 上部署 **PaLM 540B**（上下文长度 2048），全面超越 FasterTransformer 基准：
1. **Weight-Only INT8 量化**：权重以 INT8 存储与搬运（$b_w = 1$），片上寄存器反量化为 BF16 执行矩阵乘，直接将 $t_{\text{weight}}$ 与 $b_0^*$ 同步减半；
2. **Weight-Stationary / Activation-Stationary 自适应切换**：依据各层矩阵形状与瞬时 Batch 自动选择通信字节更小的一侧做 `AllGather`；
3. **XLA SPMD 微块双向环路计算–通信重叠**：将大型集合通信拆分为沿 Torus 双向链路推进的微块，与矩阵乘流水重叠，在 Prefill 阶段几乎完全掩盖通信开销。

- **极致低延迟前沿**：小 Batch + 多维 2D/3D 切分 + INT8 权重量化，达成 **29 ms/token** 生成延迟；
- **极致高吞吐前沿**：大 Batch Prefill，达成 **76% MFU**。

<div class="callout">

**TPU 3D Torus vs GPU NVLink+IB 拓扑迁移警告**：TPU v4 的 2D/3D 切分之所以能横向扩展至 64–512 芯片，依赖的是片间全向均匀的低延迟 ICI 互联。而在现代 **GPU 集群**中，节点内 NVLink（$450\text{ GB/s}$ 单向）与节点间 InfiniBand（$50\text{–}100\text{ GB/s}$）存在 **$5\text{–}9\times$ 的带宽断崖**。因此 GPU 生产部署通常将高频同步的 TP / Ulysses SP 严格限制在**单节点 NVLink 域内（$T \le 8$）**，跨节点则采用 PP、DP 或 Prefill–Decode 物理分离（详见 [Lecture 06](../lec06-disaggregation/)）。

</div>

---

## 4. 离线自动并行编译演进：FlexFlow（Required 1）与 Alpa（Optional 1）

### 4.1 FlexFlow：SOAP 四维搜索空间、增量模拟器与 MCMC

**核心文献**：Zhihao Jia, Matei Zaharia, Alex Aiken (Stanford University), *Beyond Data and Model Parallelism for Deep Neural Networks*, SysML / MLSys 2019 ([arXiv:1807.05358](https://arxiv.org/abs/1807.05358)).

**问题根因**：早期系统将分布式策略粗暴二分为纯 DP 与手工 MP。纯 DP 在显存受限或小 Batch 时因梯度同步崩溃；手工 MP 对异构算子图极不友好——例如 DLRM 中嵌入表（Embedding）与全连接层（FC）参数巨大、计算量小，而卷积层（Conv）参数小、激活张量大，全图套用同一切分必然导致部分层通信过载、部分层计算闲置。同时，GPU 集群内存在 NVLink（数百 GB/s）、PCIe（$16\text{–}32\text{ GB/s}$）与跨机网络的多级带宽差异，手工启发式难以联合优化切分与放置。

FlexFlow 证明所有手工并行均可统一于单个算子级四维正交空间——**SOAP 搜索空间**：

| 维度 | 英文全称 | 切分对象 | 经典并行语义映射 |
| :--- | :--- | :--- | :--- |
| **S** | **Sample**（样本维） | 输入与输出张量的 Batch 维度 | 数据并行（DP），无跨样本数据依赖 |
| **O** | **Operator**（算子维） | 不同算子或独立分支分配至互斥设备集 | 层间流水线（PP）与多分支图并行（如 Inception、多头并行） |
| **A** | **Attribute**（属性维） | 单样本内部激活维度（空间 $H/W$、序列 $S$、隐维） | 空间切分、序列并行（SP）与激活特征切分 |
| **P** | **Parameter**（参数维） | 可学习权重张量维度（矩阵行/列、卷积通道） | 张量模型并行（TP）；沿规约维切分时自动触发 `AllReduce` / `ReduceScatter` |

当相邻算子 $(o_i \to o_j)$ 选取不同 SOAP 配置 $c_i \neq c_j$ 时，FlexFlow 自动计算张量切片的几何交集并插入最小代价的 **Resharding** 原语（P2P Send/Recv、`AllGather`、`AllReduce`、`All-to-All`），保证与单机串行执行数学等价。

由于全局合法策略数可达 $10^{20}$ 以上，在物理集群上逐一编译实测完全不可行。FlexFlow 构建了提速 **三个数量级（$1000\times$）** 的离散事件执行模拟器，配合 MCMC 引导搜索：

1. **一次性单卡算子实测（One-Time Operator Profiling）**：搜索前针对各类算子的不同切片尺寸在单张物理 GPU 上实测真实内核耗时 $t_{\text{exec}}(u)$，精确捕获 cuBLAS / cuDNN 访存细节而非失真的纯 FLOPs 估算。
2. **设备级任务 DAG 与关键路径增量模拟（Delta Simulation）**：将全局策略 $\mathcal{P} = \{c_i\}$ 展开为设备级任务有向无环图 $G_{\mathcal{P}} = (V_{\mathcal{P}}, E_{\mathcal{P}})$，任务完成时间由关键路径递推给出：

$$T_{\text{end}}(u) = t_{\text{exec}}(u) + \max_{(v, u) \in E_{\mathcal{P}}} \Big(T_{\text{end}}(v) + t_{\text{comm}}(v \to u)\Big), \qquad T(\mathcal{P}) = \max_{u \in V_{\mathcal{P}}} T_{\text{end}}(u)$$

搜索每次仅扰动单个或少数相邻算子，模拟器通过**增量更新**只重算受影响的任务子图，单次评估压缩至**亚毫秒级**。
3. **Metropolis-Hastings MCMC 搜索**：从基准策略（如纯 DP）出发，随机扰动局部配置得到 $\mathcal{P}'$，以如下概率决定是否接受跳转（$\beta > 0$ 为退火逆温参数）：

$$P_{\text{accept}}(\mathcal{P} \to \mathcal{P}') = \min\!\left(1,\; \exp\!\Big(\beta \cdot \big(T(\mathcal{P}) - T(\mathcal{P}')\big)\Big)\right)$$

新策略更快时以概率 $1$ 接受，略慢时按指数衰减概率接受以跳出局部极小。在 6 个真实 DNN 基准（AlexNet、ResNet-101、Inception-v3、RNNLM、NMT、DLRM）与两套异构 GPU 集群上，**即使把搜索耗时全部计入端到端时间，FlexFlow 仍比手工最优基准取得最高 $3.8\times$ 吞吐加速**（例如在 DLRM 上自动发现“嵌入表按 P 维并行 + MLP 按 S 维并行”的混合切分）。

**LLM 推理视角下的四项结构性短板**：FlexFlow 假设整个运行期**张量形状静态固定**（无法表达 Continuous Batching 与变长序列）、**无有状态 KV Cache 容量与复用建模**、仅优化**单一吞吐目标 $T(\mathcal{P})$**（无法刻画 TTFT/TPOT 帕累托权衡），且**未区分 Prefill 与 Decode 异构性**。

### 4.2 Alpa：面向层级集群的算子内 ILP + 算子间 DP 两层编译

**核心文献**：Lianmin Zheng, Zhuohan Li, Hao Zhang, Yonghao Zhuang, Zhifeng Chen, Yanping Huang, Yida Wang, Yuanzhong Xu, Dacheng Zhuo, Eric P. Xing, Joseph E. Gonzalez, Ion Stoica (UC Berkeley / Google), *Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning*, OSDI 2022 ([arXiv:2201.12023](https://arxiv.org/pdf/2201.12023)).

面向千亿参数大模型与多机异构集群，FlexFlow 的扁平 MCMC 面临两大障碍：数千算子带来的**维数灾难**（极难自发收敛出“跨机 PP + 机内 TP”结构），以及**集群带宽层级割裂**（机内 NVLink 与机间 IB 差距近一个数量级）。

Alpa 将并行空间正交解耦为**算子内**（Intra-op）与**算子间**（Inter-op）两层，分别采用精确组合优化求解：

<div class="formula-card">
<div class="box-label">公式推导 C · Alpa 两层优化公式化与 ILP 二次项线性化</div>

**1. 下层 Intra-op Pass：单高速网格内的整数线性规划（ILP）**

在通信带宽均匀的子设备网格（如单台 8×GPU 节点，逻辑形状 $d_1 \times d_2$）内，基于 XLA GSPMD 切分规范统一表达 DP、TP 及其任意组合。对算子 $v \in V_{\text{stage}}$ 的每个合法切分方案 $k$ 引入二元决策变量 $s_{v,k} \in \{0, 1\}$（满足约束 $\sum_k s_{v,k} = 1$）。原始目标函数为计算代价与边界重切分通信代价 $R_{u,v}(k, l)$ 之和：

$$\min_{\{s_{v,k}\}} \sum_{v \in V_{\text{stage}}} \sum_k s_{v,k}\, c_{\text{compute}}(v, k) + \sum_{(u,v) \in E_{\text{stage}}} \sum_{k,l} s_{u,k} s_{v,l}\, R_{u,v}(k, l)$$

**展开二次项线性化步骤**：上式第二项含双线性乘积 $s_{u,k} s_{v,l}$。为转为标准 ILP，对每条边 $(u, v)$ 与策略对 $(k, l)$ 引入辅助二元变量 $e_{u,v,k,l} \in \{0, 1\}$ 替代 $s_{u,k} s_{v,l}$，并施加边缘一致约束：

$$\sum_{l} e_{u,v,k,l} = s_{u,k}, \qquad \sum_{k} e_{u,v,k,l} = s_{v,l}, \qquad e_{u,v,k,l} \in \{0, 1\}$$

当 $s_{u,k} = 1$ 且 $s_{v,l} = 1$ 时，上述约束强制唯一令 $e_{u,v,k,l} = 1$（其余为 $0$），目标函数变为完全线性的标准 ILP，经算子融合缩减图规模后可在**数秒内求得单网格全局最优混合 DP+TP 计划**。

**2. 上层 Inter-op Pass：跨子网格流水线的动态规划（DP）**

将拓扑排序后的算子序列划分为 $S$ 个连续流水阶段，第 $s$ 阶段分配至形状为 $(n_s, m_s)$ 的子网格（$\sum_{s=1}^S n_s m_s = N$），并调用下层 ILP 作为子程序得到显存可行前提下的单步耗时 $t_s = t_{\text{intra}}(i_s, j_s; n_s, m_s)$。在 1F1B 调度（$B_{\text{mb}}$ 个微批）下，端到端流水线延迟为：

$$T_{\text{pipe}} = \sum_{s=1}^{S} t_s + (B_{\text{mb}} - 1) \cdot \max_{1 \le s \le S} t_s$$

直接对含 $\max_s t_s$ 的目标做 DP 不满足最优子结构；Alpa 的经典技巧是**外层枚举瓶颈上界 $t_{\max}$**，将目标转化为“在每个阶段满足 $t_s \le t_{\max}$ 的约束下最小化 $\sum_{s=1}^S t_s$”，从而在多项式时间内用三维状态转移 DP 联合求得最优阶段划分、每阶段 GPU 分配数与子网格形状 $(n_s, m_s)$。

</div>

Alpa 依托 **XLA HLO** 编译各阶段分布式 SPMD 可执行体，并由 **Ray** 运行时编排异步 **Cross-Mesh Resharding** 微批流转。评测显示，Alpa 在 GPT-3 风格 Transformer 上**匹配甚至略超人工极限调优的 Megatron-LM**，在缺乏手工模板的 GShard MoE 与 Wide-ResNet 上取得显著加速。尽管 Alpa 仍面向静态训练图，但其“机内高速域精确切分 + 机间低带宽域流水线”的分层范式直接成为现代推理集群规划器（如 vLLM / Dynamo Planner）的理论底座。

---

## 5. 推理运行期弹性并行：LoongServe（Optional 2）与 Arctic（Optional 3）

离线编译器无法解决在线推理的两个实时变量：**请求长度的极端方差**（百 Token 对话与百万 Token 文档混杂到达）与**并发流量的剧烈波动**（低谷期重延迟、高峰期重吞吐）。

### 5.1 LoongServe：变长长上下文的弹性序列并行（ESP）

**核心文献**：Bingyang Wu, Shengyu Liu, Yinmin Zhong, Peng Sun, Xuanzhe Liu, Xin Jin (Peking University / Shanghai AI Lab), *LoongServe: Efficiently Serving Long-Context Large Language Models with Elastic Sequence Parallelism*, SOSP 2024 ([10.1145/3694715.3695948](https://dl.acm.org/doi/10.1145/3694715.3695948)).

当上下文扩展至 $128\text{K}$–$1\text{M}$ Token，静态并行配置陷入四重死锁：
1. **短请求过度切分（Over-Sharding）**：短请求被强行切至 8–16 卡，GEMM 矩阵过小导致 Tensor Core 闲置，$\alpha(P)$ 延迟吞噬全部收益；
2. **长请求队头阻塞与显存打满**：低并行度实例遭遇单条 $128\text{K}$ Prefill 时，不仅耗时数秒阻塞后续请求，且瞬间耗尽单机 KV 显存；
3. **同请求 Prefill / Decode 并行度错配**：Prefill 需 $P = 8\text{–}16$ 分摊 $O(S^2)$ 计算压低 TTFT，而进入 Decode 后维持高跨度同步纯属浪费；
4. **传统重配置 KV 迁移墙**：若在阶段切换时跨机搬运数百 MB 至数十 GB 历史 KV Cache，迁移耗时直接抵消弹性收益。

LoongServe 提出 **Elastic Sequence Parallelism（ESP）**，通过三项机制彻底解除请求与固定并行度的绑定：

1. **迭代级弹性扩缩（Iteration-Level Elastic Scaling）**：将集群 GPU 视为统一弹性池。长 Prefill 或高并发到达时 **Scale-Up**（动态聚合多个空闲/短请求 GPU 组成高并行序列组压低 TTFT）；Prefill 结束转入 Decode 后立刻 **Scale-Down**，释放多余 GPU 服务其他请求，消除空转气泡。
2. **多主多从分块注意力与 KV 零迁移（Zero-Migration KV Management）**：长请求在 $P_{\text{pre}}$ 张卡上生成分片 KV Cache 后，**所有历史 KV 原地保留在生成卡 HBM 中，零字节跨机迁移**。后续 Decode 每步仅向持有 KV 分片的节点广播极小的当前步 Query 向量 $q_t \in \mathbb{R}^{1 \times d}$（仅数 KB），各持卡节点并行计算本地分片注意力输出与标量归约统计量，再经轻量级全局合并得到精确结果。

<div class="formula-card">
<div class="box-label">公式推导 D · LoongServe 分布式分块注意力精确归约（移 $Q$ 不移 KV）</div>

设某长请求的历史 KV 按序列切分为 $K$ 块分布在不同 GPU 上（第 $k$ 块持有 $K^{(k)}, V^{(k)}$）。Decode 步收到广播的 $q_t$ 后，第 $k$ 张 GPU 在本地独立计算三项轻量结果：

$$m^{(k)} = \max_j \left(\frac{q_t \cdot (K_j^{(k)})^T}{\sqrt{d_h}}\right), \qquad \ell^{(k)} = \sum_j \exp\!\left(\frac{q_t \cdot (K_j^{(k)})^T}{\sqrt{d_h}} - m^{(k)}\right)$$

$$o^{(k)} = \frac{1}{\ell^{(k)}} \sum_j \exp\!\left(\frac{q_t \cdot (K_j^{(k)})^T}{\sqrt{d_h}} - m^{(k)}\right) V_j^{(k)}$$

跨卡仅需规约 $K$ 组 $(o^{(k)}, m^{(k)}, \ell^{(k)})$（通信量仅与 $d$ 成正比、与上下文长度 $S$ 完全无关！）。令全局最大值 $m = \max_k m^{(k)}$，则精确全局注意力输出为：

$$o = \frac{\sum_{k=1}^{K} \ell^{(k)} e^{m^{(k)} - m}\, o^{(k)}}{\sum_{k=1}^{K} \ell^{(k)} e^{m^{(k)} - m}}$$

这种“移动数 KB 级 $q_t$ 与局部统计量，绝不搬运 GB 级历史 KV”的数学等价性，使并行度按迭代任意弹性伸缩成为零迁移操作。

</div>

3. **统一弹性调度器**：实时感知队列中各请求的剩余 Prefill 分块量、KV 显存占用与排队延迟，协同决策每次迭代的 GPU 组分配与 Chunked Prefill 混批策略。在真实混合长度轨迹评测中，LoongServe 大幅压低长尾 TTFT 并实现数倍 Goodput 提升。

### 5.2 Arctic Inference & Shift Parallelism：TP 与 Ulysses SP 零重排动态切换

**核心文献**：Samyam Rajbhandari, Mert Hidayetoglu, Aurick Qiao, Ye Wang, Juncheng Yang, Jeff Rasley, Yuxiong He et al. (Snowflake AI Research), *Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI*, 2025 ([arXiv:2507.11830](https://arxiv.org/abs/2507.11830)).

在企业级在线推理（如 Snowflake Cortex AI）中，同一集群昼夜面临剧烈波动的混合流量：低谷期交互式并发仅 $b = 1\text{–}8$，必须启用高路数 **TP=8** 聚合全机 HBM 带宽压低 TPOT；高峰期高并发或长文档 RAG/Agent 批处理导致 $B_{\text{tok}}$ 暴涨，TP 每层两次 AllReduce 迅速打满 NVLink 带宽。

**Shift Parallelism** 让**同一组 GPU**在每个迭代边界依据瞬时 Batch 形态，在 **Megatron-LM TP** 与 **Arctic Ulysses SP** 之间无感切换。其背后的决定性架构不变量可通过两套硬件数据流的逐层对齐一目了然：

```text
================================================================================
模式 A：Megatron-LM Tensor Parallelism (TP = P，前提 P <= H_kv)
================================================================================
输入 X [B_tok, d]  (所有 P 张 GPU 复制同一份输入激活)
   |
   +---> [Col-Parallel W_QKV]  每卡持有 H_q/P 个 Q 头权重、H_kv/P 个 K/V 头权重
   |        产出局部 Q_i [B_tok, d/P], K_i, V_i [B_tok, d_kv/P]
   |
   +---> [写入本地 KV Cache] ===> GPU i 的 HBM 持久化第 i 组 (H_kv/P) 个 KV 头！
   |
   +---> [Local Self-Attention] (全序列 S 均在本地，按头独立计算，零通信)
   |        产出局部 Attn_i [B_tok, d/P]
   |
   +---> [Row-Parallel W_O] ---> 局部部分和 Y_i [B_tok, d]
   |
   +===> ★ 同步点 1：AllReduce(Sum)   单卡单向通信 2*(P-1)/P * B_tok*d*b_a
   |
   +---> [Col-Parallel W_up/gate] ---> SwiGLU ---> [Row-Parallel W_down]
   |
   +===> ★ 同步点 2：AllReduce(Sum)   单卡单向通信 2*(P-1)/P * B_tok*d*b_a
   |
输出 X' [B_tok, d]  (所有卡再次持有完整一致激活)

================================================================================
模式 B：Arctic Ulysses Sequence Parallelism (SP = P，前提 P <= H_kv)
================================================================================
输入 X_i [B_tok/P, d]  (按 Token 维均分！GPU i 仅持有本片 B_tok/P 个 Token)
   |
   +---> [本地完整 W_QKV]  零切分，每卡直接投影本片 B_tok/P 个 Token
   |        产出 Q_i [B_tok/P, d], K_i, V_i [B_tok/P, d_kv]
   |
   +===> ★ 同步点 1：All-to-All (Token 维切分 ---> Head 维切分)
   |        每卡汇齐完整 B_tok 序列的 [H_q/P 个 Q 头, H_kv/P 个 K/V 头]！
   |        单卡单向通信仅 (1 + 2*H_kv/H_q) * (P-1)/P * (B_tok*d*b_a / P)
   |
   +---> [写入本地 KV Cache] ===> GPU i 的 HBM 持久化第 i 组 (H_kv/P) 个 KV 头！
   |        ▲▲▲ 核心不变量：与模式 A (TP=P) 的 KV 物理显存布局 100% 字节级一致！▲▲▲
   |
   +---> [Local Self-Attention] (直接复用同一个 PagedAttention / FlashAttn 内核)
   |        产出按头切分的局部结果 O_i [B_tok, d/P]
   |
   +===> ★ 同步点 2：All-to-All (Head 维切分 ---> Token 维切分)
   |        恢复为 O_i [B_tok/P, d]  单卡单向通信仅 (P-1)/P * (B_tok*d*b_a / P)
   |
   +---> [本地完整 W_O] ---> [本地完整 FFN (W_up/gate/down)]
   |        ▲▲▲ 全部在本地 B_tok/P Token 上独立算完，ZERO AllReduce！▲▲▲
   |
输出 X'_i [B_tok/P, d]  (Token 维切分直传下一层，或一步 Gather/Scatter 切换至模式 A)
```

<div class="intuition-box">
<div class="box-label">核心架构洞见 · Unified KV Layout（统一 KV 头物理布局）</div>

传统直觉认为“序列并行切分 Token、张量并行切分权重，二者切换必须洗牌搬运海量 KV Cache”。但如上图所示：在执行自注意力的瞬间，Ulysses SP 的前置 All-to-All 已经将张量从 Token 切分转置为**按注意力头切分**——第 $i$ 张 GPU 计算并写入本地 HBM 的恰好也是第 $i$ 组 $\frac{H_{\text{kv}}}{P}$ 个 KV 头，与 $P$ 路 TP 的 KV 槽位**字节级完全一致**！

因此，Shift Parallelism 可以在第 $t$ 步用 Ulysses SP 极速完成长上下文 Prefill（GQA 下削减 **$14.22\times$** 通信量），在第 $t+1$ 步**不搬运 1 字节 KV Cache** 原地切回 TP=8 执行低延迟 Decode。*(工程权重约束：纯 Ulysses SP 的线性层与 FFN 需访问完整权重 $P b_w$，生产中可借助单机大显存 GPU（80GB/141GB/192GB）保留副本、结合权重量化，或以 ZeRO-3 风格在切换时按需收集权重分片。)*

</div>

作为开源 **vLLM 插件**，Arctic Inference 将 **Shift Parallelism** 与三项推理优化深度整合：
- **Speculative Decoding（投机解码）**：结合内置草稿模型在低并发 Decode 阶段进一步击穿 HBM 带宽墙（详见 [Lecture 07](../lec07-speculative-decoding/)）；
- **SwiftKV**：针对 Prefill 深层语义冗余，在微调阶段让后半部分深层重用浅层表示快速生成深层 KV Cache，大幅削减长上下文 Prefill 计算量；
- **极致优化的 Embedding 管线**：剔除非必要的自回归解码头与调度开销。

在 Snowflake Cortex AI 生产基准上，Arctic Inference 全面击败静态延迟优化与静态吞吐优化部署：端到端请求完成速度提升最高 **$3.4\times$**，Token 生成速度提升 **$1.75\times$**，Embedding 推理吞吐高达 **$1.6\text{M tokens/sec/GPU}$**。

---

## 6. 五篇核心论文演进谱系与全栈衔接

<div class="compare-grid">
<div class="compare-card">

#### 离线静态图编译：FlexFlow & Alpa

- **核心范式**：在编译期针对固定计算图形状与硬件拓扑搜索全局并行计划。
- **技术跃迁**：从 FlexFlow 的扁平 SOAP 空间 + 增量模拟器 MCMC（最高 $3.8\times$ 加速），演进到 Alpa 面向层级集群的算子内 ILP + 算子间 DP 两层精确分解。
- **推理边界**：未显式建模跨步驻留的 KV Cache 与 Prefill/Decode 瞬时负载波动，主要奠定静态拓扑规划器的理论方法论。

</div>
<div class="compare-card">

#### 在线屋顶线与弹性并行：Pope / LoongServe / Arctic

- **核心范式**：以屋顶线临界批大小 $b^*(S)$ 与 KV 物理布局不变量为核心，直面自回归推理双阶段冲突。
- **技术跃迁**：Pope et al. 确立多维切分帕累托前沿与 MQA 必然性；LoongServe 以“移 $Q$ 不移 KV”实现迭代级弹性扩缩；Arctic 以统一 KV 头布局实现 TP $\leftrightarrow$ Ulysses SP 零重排动态切换。
- **生产价值**：在非平稳真实流量下打破“延迟 vs 吞吐”静态折中，最大化集群 SLA Goodput。

</div>
</div>

### 五篇核心文献精确横向对照表

| 论文 | 出处与年份 | 并行抽象与决策机制 | 核心通信形态 | 推理定位与关键定量指标 |
| :--- | :--- | :--- | :--- | :--- |
| **[FlexFlow](https://arxiv.org/abs/1807.05358)**（Required 1） | SysML / MLSys 2019 | **SOAP 四维空间** + 离散事件增量模拟器（$1000\times$ 提速）+ MCMC 搜索 | 算子边界自动插入最小代价 Resharding | 自动并行奠基之作；含搜索时间最高提速 **$3.8\times$**；静态图与无 KV 建模限制其直接用于 LLM 服务 |
| **[Scaling Inference](https://arxiv.org/abs/2211.05102)**（Required 2） | MLSys 2023 | **解析屋顶线模型** + TPU v4 1D/2D/3D 多维切分 + MQA + INT8 权重量化 | 3D Torus 子环局部 `AllGather`/`ReduceScatter`（跳数 $O(\sqrt{N})$/$O(N^{1/3})$）+ 微块重叠 | 确立延迟–MFU 帕累托前沿；PaLM 540B（2048 上下文）达 **29 ms/tok** 与 **76% MFU**；MQA 扩展 **$32\times$** 上下文 |
| **[Alpa](https://arxiv.org/pdf/2201.12023)**（Optional 1） | OSDI 2022 | **两层分级编译**：算子内 ILP（单网格 DP+TP）+ 算子间 DP（1F1B 流水线） | 子网格内 SPMD 集合通信 + 跨网格异步 P2P | 克服扁平 MCMC 维数灾难；常规 Transformer 匹配或超越手调 Megatron-LM，奠定分层规划标准 |
| **[LoongServe](https://dl.acm.org/doi/10.1145/3694715.3695948)**（Optional 2） | SOSP 2024 | **弹性序列并行（ESP）**：按请求长度与阶段在迭代级动态 Scale-Up/Down | 广播数 KB 级 $q_t$ + 局部 $(o^{(k)}, m^{(k)}, \ell^{(k)})$ 轻量规约（**KV 零迁移**） | 消除 $128\text{K}$–$1\text{M}$ 变长混合流量下的队头阻塞、GPU 空转与 KV 显存倾斜 |
| **[Arctic Inference](https://arxiv.org/abs/2507.11830)**（Optional 3） | Snowflake 2025 | **Shift Parallelism**：运行时按瞬时 Batch 在 TP 与 Ulysses SP 间无缝切换 | TP 双 AllReduce $\leftrightarrow$ Ulysses 双 All-to-All（GQA 下省 **$14.22\times$** 通信） | 统一 KV 头物理布局零重排切换；端到端提速 **$3.4\times$**、生成 **$1.75\times$**、Embedding **$1.6\text{M tok/s/GPU}$** |

**课程全栈衔接**：本讲承接 [Lecture 01：推理导论与系统综述](../lec01-introduction/) 的性能度量体系，直接对应课程实战作业 [Milestone 1：基础引擎源码与连续批处理](../milestone1-batching/) 中的数据并行与张量并行扩展要求。下一讲 [Lecture 03：现代推理引擎（vLLM 与 SGLang）](../lec03-serving-engines/) 将视角收拢至单引擎内部，拆解 PagedAttention 显存虚拟化与 RadixAttention 前缀复用；而本讲揭示的“Prefill 与 Decode 最优并行度截然相反”的矛盾，将在 [Lecture 06：Prefill–Decode 分离](../lec06-disaggregation/) 中推进为跨节点异构池物理分离，并在 [Lecture 12：大规模 MoE 推理](../lec12-moe-serving/) 中进一步演化为百万 Token 级 Helix 时分重切分。

---

## 7. 工程自测与全步骤定量推导

{% details 自测题 1：8×H100 上 Llama-3 70B 的临界批大小、分母崩塌长度与 TP vs DP 定量对比 %}
**题目**：在单机 8×H100 SXM（单卡 80 GB HBM，BF16 算力 $F_{\text{chip}} = 989\text{ TFLOPS}$，HBM 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，NVLink 单向聚合带宽 $B_{\text{ICI}} = 450\text{ GB/s}$）上部署 BF16 精度 Llama-3 70B（$P = 70\times 10^9$，$b_w = b_a = b_{\text{kv}} = 2\text{ B}$，$L = 80$，$d = 8192$，$H_q = 64$，$H_{\text{kv}} = 8$，$d_h = 128$）。

1. 精确计算单 Token 全层 KV Cache 体积 $c_{\text{kv}}$、忽略 KV 时的理想临界批大小 $b_0^*$，以及导致分母崩塌的临界上下文长度 $S_{\text{crit}}$。
2. 分别检验 $S = 4096$ 与 $S = 512$ 时的 $b^*(S)$，解释其物理含义。
3. 在 $S = 4096$ 下，为何不能选取 $T = 2, D = 4$？定量对比 **$T = 8, D = 1$** 与 **$T = 4, D = 2$** 在集群总并发 $B = 4$ 与 $B = 128$ 下的单步 TPOT、集群吞吐（tok/s）与 MFU（忽略同步固定延迟 $\alpha$ 与计算–访存重叠误差）。

**分步解析**：

1. **$c_{\text{kv}}$、$b_0^*$ 与临界上下文长度 $S_{\text{crit}}$**
   - 单 Token 全层 KV 体积：

     $$c_{\text{kv}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB} \approx 0.3277\text{ MB}$$

   - 理想临界批大小：

     $$b_0^* = \frac{F_{\text{chip}} \cdot b_w}{2 B_{\text{HBM}}} = \frac{989 \times 10^{12} \times 2}{2 \times 3.35 \times 10^{12}} \approx \mathbf{295.2\text{ tokens/replica}}$$

   - 屋顶线分母参考字节量：

     $$\frac{2 P B_{\text{HBM}}}{F_{\text{chip}}} = \frac{2 \times 70\times 10^9 \times 3.35\times 10^{12}}{989\times 10^{12}} \approx 4.742 \times 10^8\text{ B} = 474.2\text{ MB}$$

   - 分母崩塌临界上下文长度：

     $$S_{\text{crit}} = \frac{4.742 \times 10^8\text{ B}}{327{,}680\text{ B/tok}} \approx \mathbf{1{,}447\text{ tokens}}$$

2. **$S = 4096$ 与 $S = 512$ 的 $b^*(S)$ 检验**
   - **$S = 4096 > S_{\text{crit}}$**：单请求 KV 体积 $4096 \times 327{,}680\text{ B} = \mathbf{1.342\text{ GB}}$（$1.25\text{ GiB}$）。分母 $474.2\text{ MB} - 1342\text{ MB} < 0$，**无有限正数解**。每新增 1 条 $4\text{K}$ 并发请求带来 $1.342\text{ GB}$ KV 读取（单卡 $0.401\text{ ms}$）却仅新增 $140\text{ GFLOPs}$ 线性计算（单卡 $0.142\text{ ms}$），KV 读取增速反超计算增速，系统无论 Batch 多大都永久锁定在 HBM 带宽受限区（除非启用 FP8 KV、权重量化或 MLA）。
   - **$S = 512 < S_{\text{crit}}$**：单请求 KV 体积 $512 \times 327{,}680\text{ B} = 167.8\text{ MB}$，故：

     $$b^*(512) = \frac{140 \times 10^9\text{ B}}{474.2\text{ MB} - 167.8\text{ MB}} \approx \mathbf{457\text{ tokens/replica}}$$

3. **$S = 4096$ 下配置对比（全模型 BF16 权重 $140\text{ GB}$）**
   - **显存可行性筛查**：若选 $T = 2, D = 4$，每卡仅权重即占 $70\text{ GB}$，在 $80\text{ GB}$ H100 上剩余不足 $10\text{ GB}$，无法容纳 $B = 128$ 时每卡所需的 $32 \times 1.342 / 2 = 21.5\text{ GB}$ KV Cache，故至少需 $T \ge 4$（每卡权重 $35\text{ GB}$）。
   - **低并发 $B = 4$**：
     - **$T = 8, D = 1$（$b = 4$）**：$t_{\text{weight}} = \frac{140}{8 \times 3350} = 5.224\text{ ms}$，$t_{\text{kv}} = \frac{4 \times 1.342}{8 \times 3350} = 0.200\text{ ms}$，$t_{\text{comp}} = \frac{140\times 10^9 \times 4}{8\times 989\times 10^{12}} = 0.071\text{ ms}$，$t_{\text{comm}} = 80 \times 4 \times \frac{7}{8} \times \frac{4 \times 8192 \times 2}{450\times 10^9} = 0.041\text{ ms}$（实际以 $\alpha(8)$ 启动延迟为主，约 $1\text{–}2\text{ ms}$）。理想 $\text{TPOT} \approx \mathbf{5.47\text{ ms}}$，吞吐 $\approx 732\text{ tok/s}$，$\text{MFU} \approx 1.3\%$。
     - **$T = 4, D = 2$（$b = 2$）**：$t_{\text{weight}} = \frac{140}{4 \times 3350} = 10.448\text{ ms}$，$t_{\text{kv}} = 0.200\text{ ms}$，$t_{\text{comm}} = 80 \times 4 \times \frac{3}{4} \times \frac{2\times 8192\times 2}{450\times 10^9} = 0.017\text{ ms}$。理想 $\text{TPOT} \approx \mathbf{10.67\text{ ms}}$，延迟劣化近 $2\times$，低并发必须选 $T = 8$。
   - **高并发 $B = 128$**：
     - **$T = 8, D = 1$（$b = 128$）**：$t_{\text{weight}} = 5.224\text{ ms}$，$t_{\text{kv}} = \frac{128 \times 1.342}{8 \times 3350} = 6.410\text{ ms}$（KV 访存已反超权重访存），总访存 $11.634\text{ ms} > t_{\text{comp}} = 2.265\text{ ms}$；$t_{\text{comm}} = 280 \times \frac{128 \times 8192 \times 2}{450\times 10^9} = 1.305\text{ ms}$。总 $\text{TPOT} \approx \mathbf{12.94\text{ ms}}$，集群吞吐 $\approx \frac{128}{0.01294} = \mathbf{9{,}892\text{ tok/s}}$，$\text{MFU} = \frac{140\times 10^9 \times 9892}{8\times 989\times 10^{12}} \approx \mathbf{17.5\%}$。
     - **$T = 4, D = 2$（$b = 64$）**：$t_{\text{weight}} = 10.448\text{ ms}$，$t_{\text{kv}} = 6.410\text{ ms}$，总访存 $16.858\text{ ms}$；$t_{\text{comm}} = 240 \times \frac{64 \times 8192 \times 2}{450\times 10^9} = 0.559\text{ ms}$。总 $\text{TPOT} \approx \mathbf{17.42\text{ ms}}$，集群吞吐 $\approx \mathbf{7{,}348\text{ tok/s}}$，$\text{MFU} \approx \mathbf{13.0\%}$。可见在未突破带宽墙且权重读取仍占较大比重时，$T = 8$ 同时占优延迟与吞吐；仅当进入计算受限区（如小模型、权重量化或超高并发）或通信成为主导瓶颈时，缩小 $T$、扩大 $D$ 才会反超。
{% enddetails %}

{% details 自测题 2：64K 长文本 Prefill 下 TP vs Ulysses SP 通信定量对比与跨节点 P > H_kv 破局 %}
**题目**：沿用 Llama-3 70B（$H_q = 64, H_{\text{kv}} = 8, d = 8192, L = 80, b_a = 2\text{ B}$），对单条 $S = 65{,}536$（$64\text{K}$）Token 长文本执行 Prefill（$B_{\text{tok}} = 65{,}536$）。

1. 在单机 $P = 8$ 张 H100（NVLink 单向带宽 $450\text{ GB/s}$）上，分别计算 TP 与 Arctic Ulysses SP 整模型 80 层的单卡通信字节数与理论纯传输耗时。
2. 若横向扩展至两台 8 卡节点共 $P = 16$ 张 GPU（此时 $P = 16 > H_{\text{kv}} = 8$），直接运行 Ulysses SP 与 Shift Parallelism 会撞上哪两重结构性障碍？请给出工程解法。

**分步解析**：

1. **80 层单卡通信字节与理论耗时**
   - 单层完整激活张量体积：

     $$M = B_{\text{tok}} \cdot d \cdot b_a = 65{,}536 \times 8192 \times 2\text{ B} = 1{,}073{,}741{,}824\text{ B} = 1.0737\text{ GB}\;(1.0\text{ GiB})$$

   - **TP（$P = 8$）**：每层两次 Ring AllReduce，80 层单卡总发送量：

     $$V_{\text{TP}}^{\text{total}} = 80 \times 4 \times \frac{7}{8} \times 1.0737\text{ GB} = 280 \times 1.0737\text{ GB} = \mathbf{300.65\text{ GB}}$$

     理论通信传输时间 $\frac{300.65}{450} \approx \mathbf{668.1\text{ ms}}$，严重拉长 TTFT。
   - **Ulysses SP（$P = 8$，$H_{\text{kv}}/H_q = 8/64 = 0.125$）**：80 层单卡总发送量：

     $$V_{\text{Ulysses}}^{\text{total}} = 80 \times 2\left(1 + 0.125\right)\times \frac{7}{8} \times \frac{1.0737\text{ GB}}{8} = 80 \times 2.25 \times \frac{7}{8} \times 0.1342\text{ GB} = \mathbf{21.14\text{ GB}}$$

     比值精确满足 $\frac{21.14}{300.65} = \frac{9}{128} = \frac{1}{14.22}$。理论传输时间骤降至 $\frac{21.14}{450} \approx \mathbf{47.0\text{ ms}}$，直接从 TTFT 中削减超过 **$621\text{ ms}$** 的通信耗时。

2. **$P = 16 > H_{\text{kv}} = 8$ 的双重障碍与工程化解方案**
   - **障碍 1（KV 头复制冗余）**：Ulysses SP 的前置 All-to-All 需将 KV 头均分给 $P$ 张卡；当 $P = 16 > H_{\text{kv}} = 8$ 时，每 $2$ 张卡被迫冗余复制同 $1$ 个 KV 头，全局 KV 显存占用与 HBM 读取翻倍。
   - **障碍 2（跨机 IB 带宽断崖破坏切换）**：节点间 InfiniBand（$50\text{–}100\text{ GB/s}$）比节点内 NVLink 慢 $5\text{–}9\times$，Decode 若切回跨节点 16 路 TP，每层两次跨机 AllReduce 延迟将彻底击穿 TPOT SLA。
   - **工程解法**：
     - **2D 混合序列并行（Ulysses × Ring Attention）**：在**节点内 NVLink 域**运行 $P_u = H_{\text{kv}} = 8$ 路 Ulysses SP（零 KV 冗余，且保留机内无缝切换 TP=8 的能力），在**节点间 IB 域**沿序列长度切 $P_r = 2$ 路 Ring Attention，以 P2P 异步环形传递 KV 块并与 $O(S^2)$ FlashAttention 计算完全流水重叠；
     - 或在超长上下文 Decode 阶段采用 [Lecture 12](../lec12-moe-serving/) 的 **Helix Parallelism**（Attention 阶段按序列切分 KVP 消除 KV 复制，FFN 阶段时分重切分为 TP/EP）。
{% enddetails %}

{% details 自测题 3：Pope et al. TPU v4 多轴切分、INT8 量化与 MQA 上下文扩展核算 %}
**题目**：参考 Pope et al. (2023) 的 TPU v4 硬件参数（$N = 64$ 芯，单芯 BF16 算力 $F_{\text{chip}} = 275\text{ TFLOPS}$，$B_{\text{HBM}} = 1.2\text{ TB/s}$，单链路 ICI 带宽 $50\text{ GB/s}$，$b_a = 2\text{ B}$），部署 PaLM 540B 尺度模型（$P = 540\text{ B}$，$L = 118$，$d = 18{,}432$，$H_q = 48$，$d_h = 256$）。

1. 计算 BF16 权重（$b_w = 2$）与 Weight-Only INT8 量化（$b_w = 1$）下，单芯理论临界批大小 $b_0^*$。
2. 对单步 Decode（$b = 16$，$T = 64$），定量比较 **1D 权重平稳切分**与组织为 $8 \times 8$ 网格的 **2D 权重–激活联合切分**在单层通信字节量与同步环路跳数上的量级差异。
3. 设 $64$ 芯扣除权重与系统预留后剩余 $920\text{ GB}$ 总 HBM 用于存放 $b = 16$ 条并发请求的 BF16 KV Cache（$b_{\text{kv}} = 2\text{ B}$）。对比 **MHA（$H_{\text{kv}} = 48$）** 与 **MQA（$H_{\text{kv}} = 1$，配合按 Batch 切分消除 KV 复制）** 支持的最大上下文长度 $S_{\max}$。

**分步解析**：

1. **BF16 vs INT8 理想临界批大小 $b_0^*$**
   - BF16（$b_w = 2$）：

     $$b_0^*(\text{BF16}) = \frac{275 \times 10^{12} \times 2}{2 \times 1.2 \times 10^{12}} \approx \mathbf{229\text{ tokens/replica}}$$

   - INT8（$b_w = 1$）：

     $$b_0^*(\text{INT8}) = \frac{275 \times 10^{12} \times 1}{2 \times 1.2 \times 10^{12}} \approx \mathbf{115\text{ tokens/replica}}$$

   INT8 权重量化将小 Batch 权重访存耗时与算力饱和并发门槛同步减半。

2. **64 芯 1D 切分 vs $8 \times 8$ 2D 切分通信对比**
   - 单层完整激活体积 $M_a = b \cdot d \cdot b_a = 16 \times 18{,}432 \times 2\text{ B} = 589{,}824\text{ B} \approx 589.8\text{ KB}$。
   - **1D TP（$T = 64$）**：集合通信在 64 芯长环上执行，同步环路跳数 $O(64)$，单次 AllReduce 单卡发送 $2 \times \frac{63}{64} M_a \approx \mathbf{1.16\text{ MB}}$，$\alpha(64)$ 启动延迟成为致命瓶颈。
   - **2D 权重–激活切分（$8 \times 8$ 网格）**：激活沿 $X = 8$ 切批维、沿 $Y = 8$ 切特征维，权重按 $8 \times 8$ 双轴切分。每次集合通信仅在长度 $\sqrt{64} = 8$ 的短子环上完成，**环路跳数骤降 $8\times$ 至 $8$**；同时待传输的局部激活子块体积缩小为 $M_a / 8 \approx 73.7\text{ KB}$，单卡单层带宽传输量按 $\sqrt{T} = 8\times$ 量级缩减。

3. **MHA vs MQA 最大上下文长度 $S_{\max}$**
   - **MHA（$H_{\text{kv}} = 48$）**：

     $$c_{\text{kv}}^{\text{MHA}} = 2 \times 118 \times 48 \times 256 \times 2\text{ B} = 5{,}799{,}936\text{ B} \approx 5.80\text{ MB/tok}$$

     $b = 16$ 时每步长度合计占 $16 \times 5.80\text{ MB} = 92.80\text{ MB/tok}$。即使暂不计 $T = 64 > H_{\text{kv}} = 48$ 引起的头复制冗余，理论上限也仅为：

     $$S_{\max}^{\text{MHA}} \le \frac{920 \times 10^9}{92.80 \times 10^6} \approx \mathbf{9{,}914\text{ tokens}}$$

     计入 $64 > 48$ 导致的跨芯头复制后，实际单请求可用长度进一步折半至约 $4\text{K–}5\text{K}$。
   - **MQA（$H_{\text{kv}} = 1$）**：

     $$c_{\text{kv}}^{\text{MQA}} = 2 \times 118 \times 1 \times 256 \times 2\text{ B} = 120{,}832\text{ B} \approx 0.121\text{ MB/tok}$$

     配合按 Batch 切分消除 KV 跨芯复制后，$b = 16$ 每步仅占 $16 \times 0.1208\text{ MB} = 1.933\text{ MB/tok}$，最大上下文长度跃升至：

     $$S_{\max}^{\text{MQA}} \approx \frac{920 \times 10^9}{1.933 \times 10^6} \approx \mathbf{475{,}867\text{ tokens}}$$

     在工程部署中实现 **$32\times$–$48\times$ 上下文长度扩展**，并将 Decode 单步 KV 读取耗时同步压低 $48\times$。
{% enddetails %}

---

<div class="takeaway">

**Lecture 02 精学核心**：分布式推理并行是在**计算算力**（FLOPs）、**HBM 带宽**（权重 + KV）与**片间互联**（通信字节 + $\alpha(T)$ 延迟）构成的约束面上求解延迟–MFU 帕累托最优。牢牢掌握屋顶线临界批大小 $b^*(S)$ 与分母崩塌长度 $S_{\text{crit}}$、Ulysses SP 相对 TP 的 $\frac{1 + H_{\text{kv}}/H_q}{2N}$ 通信压缩比，以及统一 KV 头物理布局带来的零重排切换不变量，便能自顶向下推导从单机 8 卡到千卡推理集群的并行拓扑决策。

</div>
