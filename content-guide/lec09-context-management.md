本讲对应 Stanford CS349D（Spring 2026）**Lecture 09: Context Management**（2026 年 4 月 27 日，Christos Kozyrakis 主讲），精研两篇必读论文——[Mooncake](https://arxiv.org/abs/2407.00079)（USENIX FAST '25 Best Paper）与 [CacheGen](https://arxiv.org/abs/2310.07240)（ACM SIGCOMM '24）——以及选读论文 [Strata](https://arxiv.org/abs/2508.18572)（SGLang 生产实践），并直接落地至 **CS349D-MiniEngine** [Milestone 4 Track 1](../milestone4-advanced/)（`HiCache`）。当长文档分析、多轮 Agent 轨迹推演与大规模 RAG 将输入长度推升至 $32\text{K}\text{–}1\text{M}$ tokens 时，**KV Cache 取代模型权重成为集群中体积最大、生命周期最复杂的一等状态资产**。本讲承接 [Lecture 03](../lec03-serving-engines/) 的单机分页/前缀树缓存、[Lecture 06](../lec06-disaggregation/) 的 PD 分离与 [Lecture 08](../lec08-sglang-guest/) 的 SGLang 生产架构，自底向上打通“重算 vs. 拉取”带宽交叉定理、集群级 RDMA 分布式 KV 池、面向低速网络的熵压缩流式协议、单机 128B GPU 辅助 I/O 与多轮对话 LRU 悬崖消除。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Part 1 · 带宽交叉第一性原理</div>
    <p>展开因果 Prefill 的 $O(L + L^2)$ 精确算力账本，严格推导无条件胜出临界带宽 $B_{\text{crit}}^{(0)}$ 与交叉上下文长度 $L^*$。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Part 2 · Mooncake（FAST '25 最佳论文）</div>
    <p>复用全集群闲置 DRAM/SSD/RDMA 构建全局 KV 池，以 CPP + 逐层异步传输、Conductor 路由与 Early Rejection 根治过载雪崩。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Part 3 · CacheGen（SIGCOMM '24）</div>
    <p>融合锚点差分方差缩减、分层非对称量化与 GPU 算术编码逼近香农熵，配合 ABR 控制器在波动以太网上压缩体积 $3.5\times\text{–}4.3\times$。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Part 4–5 · Strata 与 MiniEngine HiCache</div>
    <p>以布局解耦与 128B GPU-Assisted I/O 根除分页 PCIe 碎片（TTFT 降 $5\times$），并推导 M4 Track 1 多轮 LRU 悬崖与五大并发陷阱。</p>
  </div>
</div>

---

## <span class="step-badge">Part 1</span> 长上下文三堵物理墙与“重算 vs. 拉取”带宽交叉定理

### 1.1 为什么单机 HBM 缓存会在长上下文负载下失效？

在单卡显存容量严格受限（NVIDIA L4 为 $24\text{ GiB}$、H100 为 $80\text{ GiB}$、H200 为 $141\text{ GiB}$）的物理约束下，仅依赖单机 GPU HBM 的前缀缓存（如 vLLM PagedAttention 与单机版 SGLang RadixAttention）在面对长上下文多轮负载时必然撞上三堵相互交织的系统墙：

1. **容量墙（Capacity Wall）**：以主流 GQA 模型为例，`Llama-3-8B` 单 token 的 BF16 KV Cache 占 $128\text{ KiB}$，`Qwen3-8B` 占 $144\text{ KiB}$，`Llama-3-70B` 占 $320\text{ KiB}$。单条 $128\text{K}$ tokens 的上下文即吞掉 $16\text{–}40\text{ GiB}$ 显存；在多轮并发会话中，历史 KV 很快因工作集溢出而被 LRU 逐出，引发跨轮次命中率悬崖式坍塌并退化为昂贵的 $O(L^2)$ 重复 Prefill。
2. **传输带宽墙（Bandwidth Wall）**：命中 HBM 内的 KV 页几乎零延迟（仅追加页表索引）；但一旦把 KV Cache 卸载（Offload）至主机 CPU DRAM、本地 NVMe SSD 或远端服务器内存，复用缓存便伴随显著的 I/O 与互联延迟。系统必须在两条路径间做定量裁决：
   - **Fetch 路径**：跨互联拉取已缓存的 KV 张量（可选附带 GPU 端解压），耗时随上下文长度 $L$ 呈 $O(L)$ 线性增长；
   - **Recompute 路径**：仅发送体积可忽略的原始文本 token IDs（每 token 仅 $4\text{ B}$），在本地 GPU 上重新执行因果（Causal）Prefill，耗时含 $O(L)$ 线性投影项与 $O(L^2)$ 注意力项。
3. **调度与过载雪崩（Scheduling & Overload Collapse）**：真实生产流量存在剧烈的前缀热度倾斜（Prefix Skew）与流量突发尖峰（Burstiness），且长 Prefill 会严重阻塞在线 Decode 的字间延迟（TBT）。在过载区间内，无准入控制的 FIFO 排队会让所有请求在耗尽 GPU Prefill 算力后因 TTFT 超时而沦为无效吞吐，导致系统 **Goodput 骤降至零**。

Lecture 9 的三篇代表作分别占据集群级、网络传输级与单机分层 I/O 级三个正交系统层面：

| 论文与出处 | 系统层次 | 攻克的核心瓶颈 | 核心架构原语 | 关键实测收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Mooncake** (`arXiv:2407.00079`, FAST '25 Best Paper) | 集群级分离式架构 | 集群 HBM 容量墙、P/D 阶段干扰、热点倾斜、高过载 Goodput 坍塌 | 全局 CPU DRAM/SSD/RDMA 分布式 KV 池、CPP + 逐层异步传输、Conductor、Early Rejection | 仿真 Goodput 最高提升 **+525%**；Kimi 生产流量多承载 **+75%** 请求 |
| **CacheGen** (`arXiv:2310.07240`, SIGCOMM '24) | 网络传输级压缩流协议 | 10–100 Gbps 通用以太网/对象存储下原始 KV 传输慢于本地重算 | 锚点差分编码、分层自适应量化、GPU 并行算术编码、ABR 带宽自适应控制器 | KV 体积缩减 **3.5×–4.3×**；上下文加载与处理总延迟降 **3.2×–3.7×** |
| **Strata** (`arXiv:2508.18572`, 2025, SGLang 生产实践) | 单机分层 I/O 加速引擎 | 分页 KV 导致的 PCIe/SSD 碎片化（Loading-Bound）与延迟命中停顿 | 主机/GPU 布局解耦、128B 粒度 GPU-Assisted I/O 内核、缓存感知重叠调度 | 相比 vLLM+LMCache TTFT 降最高 **5×**；相比 TensorRT-LLM 提速 **3.75×** |

---

### 1.2 推导一：严格导出临界带宽 $B_{\text{crit}}^{(0)}$ 与交叉上下文长度 $L^*$

为了定量判定任意存储介质与互联链路是否值得复用缓存，下面从硬件指令量与字节流第一性原理出发，逐项展开推导。

**第一步：核算单 Token KV 缓存体积 $m_{\text{KV}}$**

设 Transformer 模型共有 $n_{\text{layers}}$ 层，每层拥有 $n_{\text{kv\_heads}}$ 个 Key/Value 注意力头（在 GQA/MQA 下远小于查询头数 $n_q$），单头维度为 $d_{\text{head}}$，KV 存储精度为 $b_{\text{dtype}}$ 字节（BF16/FP16 取 $2\text{ B}$，FP8 取 $1\text{ B}$）。每个 token 在全模型 K 与 V 两个张量上的总字节数为：

$$m_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

代入四类典型模型配置（BF16 精度）：

| 代表模型 | $n_{\text{layers}}$ | $n_{\text{kv\_heads}}$ | $d_{\text{head}}$ | 单 Token KV 体积 $m_{\text{KV}}$ | 单条 $128\text{K}$ 上下文 KV 体积 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3-8B**（GQA-4） | 32 | 8 | 128 | $131{,}072\text{ B} = 128\text{ KiB}$ | $16.0\text{ GiB}$ |
| **Qwen3-8B**（MiniEngine 基准） | 36 | 8 | 128 | $147{,}456\text{ B} = 144\text{ KiB}$ | $18.0\text{ GiB}$ |
| **Llama-3-70B**（GQA-8） | 80 | 8 | 128 | $327{,}680\text{ B} = 320\text{ KiB}$ | $40.0\text{ GiB}$ |
| **同规模 8B MHA**（无 GQA） | 32 | 32 | 128 | $524{,}288\text{ B} = 512\text{ KiB}$ | $64.0\text{ GiB}$ |

**第二步：建立 Fetch 路径延迟模型 $T_{\text{fetch}}$**

对于长度为 $L$ tokens 的命中前缀，原始 KV 总字节数为 $L \cdot m_{\text{KV}}$。设编码压缩倍率为 $r_{\text{comp}} \ge 1$（原生 BF16 为 $r_{\text{comp}} = 1$，CacheGen 可达 $3.5\text{–}4.3$），互联链路的实测有效吞吐为 $B_{\text{link}}^{\text{eff}}$（Byte/s），GPU 端单 token 解压与反量化耗时为 $\tau_{\text{dec}}$（s/token，未压缩时 $\tau_{\text{dec}} = 0$），控制面索引与内核/DMA 启动固定开销为 $t_0$，则 Fetch 路径端到端延迟为：

$$T_{\text{fetch}}(L, B_{\text{link}}^{\text{eff}}, r_{\text{comp}}) = t_0 + \left(\frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}\right) \cdot L$$

**第三步：逐项展开因果 Prefill 重算 FLOPs 与延迟模型 $T_{\text{recompute}}$**

在聚合有效 Prefill 算力为 $F_{\text{eff}}$（FLOP/s，已折算 Tensor Core 实测 MFU 利用率）的 GPU 组上，对长度 $L$ 的序列从头执行因果自回归前向（无历史 KV 复用），计算量由两项构成：

1. **线性投影与 FFN 层（Q/K/V/O 投影与 SwiGLU MLP）**：标准矩阵乘 $Y = XW$ 对每个非嵌入参数贡献 $2$ 次浮点运算（1 次乘法 + 1 次累加）。对 $L$ 个 token 合计：
   $$\text{FLOPs}_{\text{lin}}(L) = 2 N_{\text{params}} \cdot L$$
2. **因果自注意力层（$QK^\top$ 与 $PV$）**：设模型隐藏维 $d_{\text{model}} = n_q \cdot d_{\text{head}}$。在单层内，第 $i$ 个位置（$1 \le i \le L$）的查询向量 $q_i \in \mathbb{R}^{d_{\text{model}}}$ 仅与前 $i$ 个键向量做点积并加权求和对应值向量，单位置乘加次数为 $2 i d_{\text{model}}$（$QK^\top$）$+ 2 i d_{\text{model}}$（$PV$）$= 4 i d_{\text{model}}$。对全序列 $i = 1, \dots, L$ 及全部 $n_{\text{layers}}$ 层求和：
   $$\text{FLOPs}_{\text{attn}}(L) = n_{\text{layers}} \sum_{i=1}^{L} 4 i d_{\text{model}} = 4 n_{\text{layers}} d_{\text{model}} \cdot \frac{L(L + 1)}{2} \approx 2 n_{\text{layers}} d_{\text{model}} \cdot L^2$$

合并线性项与二次项，得到本地重算延迟的精确表达式：

$$T_{\text{recompute}}(L) = \frac{2 N_{\text{params}}}{F_{\text{eff}}} \cdot L + \frac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}} \cdot L^2$$

<div class="formula-card">

<div class="box-label">Theorem 1 · Recompute vs. Fetch 带宽交叉定理（Bandwidth Crossover Theorem）</div>

定义线性计算斜率 $c_{\text{lin}} = \dfrac{2 N_{\text{params}}}{F_{\text{eff}}}$（s/token）与二次注意力斜率 $c_{\text{quad}} = \dfrac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}}$（$\text{s/token}^2$），并记单 token 等效拉取耗时为 $c_{\text{io}} = \dfrac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$。

拉取已缓存 KV 严格快于现场重算（$T_{\text{fetch}}(L) < T_{\text{recompute}}(L)$）的充要条件为：

$$c_{\text{quad}} L^2 + (c_{\text{lin}} - c_{\text{io}}) L - t_0 > 0$$

两边同除 $L > 0$，等价于单 token 平均重算耗时大于平均拉取耗时：

$$c_{\text{lin}} + c_{\text{quad}} L \;>\; \frac{t_0}{L} + \frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$$

由此立即导出决定分层存储架构可行性的三项定量判据：

1. **一般交叉上下文长度 $L^*$（含固定启动开销 $t_0 \ge 0$）**：取二次不等式正根，
   $$L^* = \frac{(c_{\text{io}} - c_{\text{lin}}) + \sqrt{(c_{\text{io}} - c_{\text{lin}})^2 + 4 c_{\text{quad}} t_0}}{2 c_{\text{quad}}}$$
2. **忽略启动开销（$t_0 \to 0$）时的退化闭式解**：
   $$L^* = \max\!\left(0,\; \frac{c_{\text{io}} - c_{\text{lin}}}{c_{\text{quad}}}\right) = \max\!\left(0,\; \frac{\dfrac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}} - c_{\text{lin}}}{c_{\text{quad}}}\right)$$
3. **全长度无条件胜出的临界带宽 $B_{\text{crit}}^{(0)}$**（令 $t_0 \to 0,\; \tau_{\text{dec}} \to 0$ 且要求 $L^* = 0$，即连线性投影都慢于传输）：
   $$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}}}{r_{\text{comp}} \cdot c_{\text{lin}}} = \frac{m_{\text{KV}} \cdot F_{\text{eff}}}{2 N_{\text{params}} \cdot r_{\text{comp}}}$$

</div>

---

### 1.3 七级物理互联与介质横向对标（Llama-3-8B @ H100 基准）

代入 **Llama-3-8B**（$N_{\text{params}} = 8\times 10^9,\; n_{\text{layers}}=32,\; d_{\text{model}}=4096,\; m_{\text{KV}}=131{,}072\text{ B}$）与单卡 H100 有效 Prefill 算力 $F_{\text{eff}} = 450\text{ TFLOP/s}$：

- 线性重算斜率：$c_{\text{lin}} = \dfrac{2 \times 8\times 10^9}{450\times 10^{12}} = 35.56\,\mu\text{s/token}$；
- 二次注意力斜率：$c_{\text{quad}} = \dfrac{2 \times 32 \times 4096}{450\times 10^{12}} = 5.825 \times 10^{-4}\,\mu\text{s/token}^2$；
- 原生 BF16 无压缩临界带宽：$B_{\text{crit}}^{(0)} = \dfrac{131{,}072\text{ B}}{35.56 \times 10^{-6}\text{ s}} \approx \mathbf{3.69\text{ GB/s}}$（同规模 8B MHA 下 $m_{\text{KV}} = 512\text{ KiB}$，临界带宽放大 $4\times$ 至 $\mathbf{14.75\text{ GB/s}}$）。

| 存储 / 互联层级 | 典型有效带宽 $B_{\text{link}}^{\text{eff}}$ | 8B GQA 原生单 token 耗时 | 8B GQA（$B_{\text{crit}}^{(0)} = 3.69\text{ GB/s}$）交叉判定 | 8B MHA（$B_{\text{crit}}^{(0)} = 14.75\text{ GB/s}$）交叉判定 |
| :--- | :--- | :--- | :--- | :--- |
| **NVLink 4.0（机内卡间）** | $\sim 450\text{ GB/s}$ 单向（$900\text{ GB/s}$ 双向聚合） | $0.29\,\mu\text{s}$ | 全长度绝对碾压重算（快 $>120\times$） | 全长度绝对碾压重算（快 $>30\times$） |
| **400Gb / 200Gb IB/RoCE RDMA** | $45 / 25\text{ GB/s}$ | $2.91 / 5.24\,\mu\text{s}$ | 全长度优于重算（Mooncake 跨机基石） | 全长度优于重算（快 $1.7\times\text{–}3.1\times$） |
| **PCIe Gen5 x16（CPU DRAM）** | $\sim 50\text{ GB/s}$ | $2.62\,\mu\text{s}$ | 全长度优于重算（快 $>13\times$） | 全长度优于重算（快 $>3.4\times$） |
| **PCIe Gen4 x16（如 L4 Host）** | $\sim 22\text{ GB/s}$ | $5.96\,\mu\text{s}$ | 全长度优于重算，但受分段拷贝发射开销制约 | 优于重算，要求连续大块高对齐拷贝 |
| **本地 NVMe SSD（顺序大块读）** | $\sim 7\text{ GB/s}$ | $18.7\,\mu\text{s}$ | 优于重算，但必须彻底消除随机小页碎片 | 需 $L > 67.5\text{K}$ 或压缩才能反超重算 |
| **16Gb / 10Gb 以太网或碎片 SSD** | $2.0 / 1.25\text{ GB/s}$ | $65.5 / 104.9\,\mu\text{s}$ | $L^* \approx 51.5\text{K} / 119.0\text{K}$：短于此值拉取反慢 | $L^* \approx 389\text{K} / 659\text{K}$：原生 BF16 几乎不可用 |
| **10Gb 网络 + CacheGen（$r=4\times$）** | 等效 $5.0\text{ GB/s}$ | $26.2\,\mu\text{s}$ (+解码) | 若 $\tau_{\text{dec}} < 9.3\,\mu\text{s}$，则 $L^* \to 0$ 全长度胜出 | $L^*$ 从 $659\text{K}$ 大幅左移至 $\sim 133\text{K}$ |

<div data-widget="cs349d-hicache-tier"></div>

<div class="intuition-box">

<div class="box-label">Hands-On Guide · 交互面板实验步骤与三根系统杠杆映射</div>

**在上方交互组件中依次执行三组参数扫描，直接观察不同物理区间的相变**：

1. **短上下文线性区 vs. 长上下文二次区（固定压缩 `1×`，将 $L$ 从 `4 K` 拖至 `32 K` 再拖至 `128 K`）**：
   - 在 `L = 4 K` 时，重算耗时 `155 ms` 中有 $93.7\%$ 来自线性投影，NVMe SSD 顺序读取 `71 ms` 仅比重算快 $2.2\times$——一旦软件栈分页碎片导致 SSD 有效带宽折损 $3\times$，读取立即输给重算；
   - 拉到 `L = 128 K` 时，KV 体积线性增长 $32\times$ 至 `16.00 GB`（PCIe5 `320 ms`、RDMA `640 ms`、SSD `2286 ms`），而 H100 重算因 $O(L^2)$ 注意力项主导暴增 $94\times$ 至 `14668 ms`，分层拉取的优势随 $L$ 急剧拉大。
2. **压缩倍率的线性杠杆（固定 `L = 128 K`，将压缩倍率从 `1×` 调至 `4×`）**：
   - 传输体积从 `16.00 GB` 降至 `4.00 GB`，NVMe SSD 耗时从 `2286 ms` 压低至 `571 ms`，跨机 RDMA 降至 `160 ms`，使低速介质获得接近上一层硬件总线的延迟表现。
3. **重读交叉不等式，定位三篇论文的正交杠杆**：
   $$c_{\text{lin}} + c_{\text{quad}} L \;>\; \frac{t_0}{L} + \frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$$
   - **Mooncake** 放大集群级物理带宽 $B_{\text{link}}$（借 RDMA Direct 将全集群闲置 DRAM/SSD 聚合成 $25\text{–}50\text{ GB/s}$ 分布式池），并在调度端纳入排队延迟 $T_{\text{queue}}$；
   - **CacheGen** 放大压缩率 $r_{\text{comp}}$（$3.5\times\text{–}4.3\times$）同时压低 GPU 解码开销 $\tau_{\text{dec}}$，使 $10\text{–}25\text{ Gbps}$ 通用以太网强行跨过 $B_{\text{crit}}^{(0)}$；
   - **Strata** 消除软件栈导致的 $t_0$ 膨胀与 $B_{\text{link}}^{\text{eff}} \ll B_{\text{link}}^{\text{peak}}$ 带宽坍塌，将分页 H2D 与 SSD 的有效吞吐拉回硬件物理上限。

</div>

---

## <span class="step-badge">Part 2</span> Mooncake：以 KVCache 为中心的分离式架构（FAST '25 最佳论文）

**必读论文**：Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu（Moonshot AI / Kimi & 清华大学），*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*，USENIX FAST 2025 Best Paper（[`arXiv:2407.00079`](https://arxiv.org/abs/2407.00079)）。

### 2.1 Kimi 真实生产工作负载的四项结构性特征

Mooncake 的架构反演自超长上下文生产服务 **Kimi** 的线上观测数据，揭示了四个被传统短问答基准掩盖的系统约束：

1. **极端输入/输出长度非对称与高前缀复用**：长 PDF 解析、整库代码审计与多轮对话导致输入长度 $L_{\text{in}}$ 常达数万至数十万 tokens，远超单轮生成长度 $L_{\text{out}}$；同一文档或历史会话前缀在短窗口内高频复用。
2. **严格的双向 SLO 与 Goodput 定义**：在线服务必须同时满足首字延迟 $\text{TTFT} \le \text{SLO}_{\text{TTFT}}$ 与字间生成延迟 $\text{TBT} \le \text{SLO}_{\text{TBT}}$；任一指标违约，该请求消耗的全部算力对 **Goodput（合规有效吞吐）** 的贡献即归零。
3. **GPU 服务器内大规模闲置的非 GPU 资源**：8×H800/H100 推理节点普遍标配数 TB **CPU DRAM**、大容量 **NVMe SSD** 与 **200/400 Gbps RDMA 网卡**。在“以计算节点为中心”的传统架构中，这些硬件资源长期处于极低利用率。
4. **热点倾斜与高过载 Goodput 坍塌**：热门文档与公共系统提示词造成严重的节点负载倾斜；当突发流量超过系统 SLO 承载极限时，传统“来者不拒、全部排队”的队列策略会引发全系统违约雪崩。

### 2.2 全局架构拓扑：以 KVCache 为中心的 PD 分离集群

Mooncake 将传统“计算节点附带本地缓存”的拓扑倒转，把全集群闲置 CPU DRAM、NVMe SSD 与 RDMA 织网抽象为统一的 **Mooncake Store** 全局存储平面，并在其上建立物理分离的 Prefill 与 Decode 池：

```text
                       ┌────────────────────────────────────────────────────────┐
                       │                 Conductor（全局调度大脑）                 │
                       │  • 全局 KV Block 位置元数据表（Prefix Hash → Node/Tier）  │
                       │  • 实时队列水位与 TTFT / TBT 预测器                      │
                       │  • Overload-Aware 协同路由 + 热点异步复制触发            │
                       │  • Prediction-based Early Rejection（入口早期拒绝）     │
                       └───────────┬───────────────────────────────┬────────────┘
                                   │ 控制面路由决策                  │
                 ┌─────────────────▼───────────┐     ┌─────────────▼─────────────────┐
                 │      Prefill 节点池 (P)      │     │       Decode 节点池 (D)        │
                 │  • 超长 prompt: CPP 分块流水 │     │  • 专注 Memory-Bandwidth-Bound │
                 │  • 算完第 l 层即后台流式发送  │     │  • 稳态 TBT SLO，免受长 P 阻塞 │
                 │    Layer-wise Prefill Xfer ─┼─────┼─▶ 异步接收 KV 并直接进入 Decode│
                 └──────────────▲──────────────┘     └───────────────▲───────────────┘
                                │ 零拷贝 RDMA Direct (IB / RoCEv2)     │
                 ┌──────────────▼────────────────────────────────────▼───────────────┐
                 │          Mooncake Transfer Engine (Messenger · 零拷贝 RDMA)        │
                 └──────────────▲────────────────────────────────────▲───────────────┘
                                │                                    │
       ┌────────────────────────┴────────────────────────────────────┴────────────────────────┐
       │                 全局分布式 KVCache 存储池（Mooncake Store · 定长 Block 寻址）          │
       │  [ Node 1 CPU DRAM + SSD ]   [ Node 2 CPU DRAM + SSD ]   ...  [ Node N CPU DRAM + SSD ] │
       │           （聚合全集群闲置 TB 级主机内存、NVMe SSD 与 200/400Gbps RDMA 带宽）            │
       └──────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.3 核心执行原语：Transfer Engine、CPP 与逐层异步传输

1. **Mooncake Store 与 Transfer Engine（Messenger）**：将所有 P/D 节点的闲置 CPU DRAM 与 NVMe SSD 按固定 token 长度切分为定长 KV Block，通过前缀哈希构成全局虚拟地址空间，将可用 KV 容量扩大 $1\text{–}2$ 个数量级。Transfer Engine 基于零拷贝 **RDMA Direct**（InfiniBand / RoCEv2）直通跨节点 DRAM $\leftrightarrow$ HBM 与 SSD $\leftrightarrow$ HBM 数据搬运，彻底绕开内核 TCP/IP 协议栈与 CPU 拷贝。
2. **Prefill-Decode 分离与分块流水并行（Chunked Pipeline Parallelism, CPP）**：
   - 物理分离 P/D 池彻底消除长上下文 Prefill 对在线 Decode 批次 TBT 的阻塞干扰（参见 [Lecture 06](../lec06-disaggregation/)）。
   - 当单条超长 prompt（如 $128\text{K+}$ tokens）超出单组 Prefill 节点的显存或单节点 TTFT 预算时，跨节点张量并行（TP）会在每层引入 2 次高昂的跨机 AllReduce（通信量随层数和序列长度线性膨胀且强同步阻塞）。Mooncake 采用 **CPP**：将长 prompt 沿序列维度切分为连续 chunks，跨多个 Prefill 节点以流水线并行方式前向计算，仅在流水段边界传递点对点激活张量，极大降低跨机通信密度。
3. **逐层异步预填充传输（Layer-wise Prefill Transfer）**：
   - 传统 PD 分离必须等 Prefill 全部 $n_{\text{layers}}$ 层计算完毕，再一次性将整份 KV Cache 发往 Decode 节点，P→D 传输延迟完全串联叠加在 TTFT 上。
   - Mooncake 利用 Transformer 逐层前向的数据流特性：**第 $l$ 层刚刚算出 K/V，立即通过后台异步 RDMA 流发往目标 Decode 节点，同时 GPU 立即开始第 $l+1$ 层计算**。

<div class="formula-card">

<div class="box-label">推导二 · 逐层异步预填充传输（Layer-wise Prefill Transfer）的隐藏条件</div>

设单层 Prefill 计算耗时为 $t_{\text{comp}}^{(l)}$，单层 KV Cache 经 RDMA 从 P 节点发往 D 节点的传输耗时为 $t_{\text{xfer}}^{(l)}$（设各层均匀，记为 $t_{\text{comp}}$ 与 $t_{\text{xfer}}$）。

- **串行 P→D 传输总耗时**：
  $$T_{\text{serial}} = n_{\text{layers}} \cdot t_{\text{comp}} + n_{\text{layers}} \cdot t_{\text{xfer}}$$
- **逐层异步流水总耗时**：第 1 层必须先算完才能启动第 1 次传输；随后 $n_{\text{layers}} - 1$ 个节拍中，第 $l+1$ 层计算与第 $l$ 层传输并行推进；最后第 $n_{\text{layers}}$ 层算完后暴露单层尾部传输：
  $$T_{\text{pipe}} = t_{\text{comp}} + (n_{\text{layers}} - 1)\max(t_{\text{comp}},\, t_{\text{xfer}}) + t_{\text{xfer}}$$

当满足隐藏条件 **$t_{\text{xfer}} \le t_{\text{comp}}$**（等价于每层 KV 体积除以 RDMA 带宽不超过每层计算时间，即 $B_{\text{RDMA}} \ge B_{\text{crit}}^{(0)}$ 对任意 $L$ 均成立）时：

$$T_{\text{pipe}} = n_{\text{layers}} \cdot t_{\text{comp}} + \underbrace{t_{\text{xfer}}}_{T_{\text{P}\to\text{D}}^{\text{unhidden}}}$$

**结论**：未隐藏的跨机传输延迟从 $n_{\text{layers}} \cdot t_{\text{xfer}}$ 骤降为单层传输时间 $t_{\text{xfer}}$，**被压缩为原来的 $\dfrac{1}{n_{\text{layers}}}$**（对 80 层 70B 模型隐藏率高达 **$98.75\%$**）。

</div>

---

### 2.4 全局大脑 Conductor：协同路由、热点扩散与 Early Rejection 排队稳定性

Conductor 实时维护全局 KV Block 分布索引表与各 P/D 实例队列水位，对每条到达请求 $r$ 执行三项协同决策：

1. **Overload-Aware 协同路由**：对候选 Prefill 节点 $p \in \mathcal{P}$，记本机命中长度为 $L_{\text{loc}}(p)$、需经 RDMA 从集群其他节点拉取的长度为 $L_{\text{rem}}(p)$、未命中需重算长度为 $L_{\text{miss}}(p) = L - L_{\text{loc}}(p) - L_{\text{rem}}(p)$。Conductor 预测端到端 TTFT 并联合选路：
   $$\widehat{\text{TTFT}}(r, p) = T_{\text{queue}}(p) + \max\!\Big(T_{\text{RDMA}}\big(L_{\text{rem}}(p)\big),\; T_{\text{overlap}}\Big) + T_{\text{prefill}}\!\big(L_{\text{miss}}(p),\, L\big) + T_{\text{P}\to\text{D}}^{\text{unhidden}}(L)$$
   $$p^* = \arg\min_{p \in \mathcal{P}} \widehat{\text{TTFT}}(r, p) \quad \text{s.t.} \quad \widehat{\text{TTFT}}(r, p) \le \text{SLO}_{\text{TTFT}},\;\; \widehat{\text{TBT}}(d^*) \le \text{SLO}_{\text{TBT}}$$
2. **热点异步复制（Asynchronous Hot-Prefix Replication）**：若某热门文档导致持有该 KV 块的节点队列激增，Conductor 将新请求导流至空闲节点跨机拉取远端 KV，同时在后台把该热点块异步复制到空闲节点的 DRAM 中，以零前台阻塞代价迅速摊平负载倾斜。
3. **基于预测的早期拒绝（Prediction-based Early Rejection）**：在分配 GPU 算力和启动 Prefill 之前，若预测任意节点都无法在 SLO 内交付，直接实施准入拦截。

<div class="formula-card">

<div class="box-label">推导三 · 过载区间 FIFO 队列的 Goodput 坍塌与 Early Rejection 稳态钳制</div>

考虑流体排队近似：设请求到达率为 $\lambda$（req/s），集群最大服务吞吐为 $\mu$（req/s），SLO 要求的端到端 TTFT 上限为 $S_{\text{TTFT}}$，单请求纯执行时间为 $T_{\text{exec}} = 1/\mu < S_{\text{TTFT}}$。

1. **无准入保护的过载坍塌（$\lambda > \mu$）**：在时间 $t$ 内，净积压队列长度以速率 $\lambda - \mu > 0$ 线性膨胀：$Q(t) = (\lambda - \mu) t$。在 FIFO 队列中，第 $t$ 秒到达的请求必须等待前方 $Q(t)$ 个请求全部执行完毕，其排队延迟为：
   $$W_q(t) = \frac{Q(t)}{\mu} = \left(\frac{\lambda}{\mu} - 1\right) t$$
   一旦过载持续时间超过临界崩溃点：
   $$t_{\text{collapse}} = \frac{\mu}{\lambda - \mu}\bigl(S_{\text{TTFT}} - T_{\text{exec}}\bigr)$$
   后续到达的**每一个请求**都将满足 $W_q(t) + T_{\text{exec}} > S_{\text{TTFT}}$。GPU 依然 $100\%$ 满负荷消耗算力，但交付出的每一个结果均已超时违约，从而 **$\text{Goodput} \to 0$**。

2. **Prediction-based Early Rejection 稳态边界**：Conductor 在入口处仅放行预测满足 $W_q + T_{\text{exec}} \le S_{\text{TTFT}}$ 的请求，等价于以动态准入概率 $p_{\text{admit}} \le \dfrac{\mu}{\lambda}$ 将进入执行平面的有效到达率钳制在 $\lambda_{\text{admit}} = p_{\text{admit}} \lambda \le \mu$。于是队列长度始终被封顶在 $Q_{\max} \le \mu (S_{\text{TTFT}} - T_{\text{exec}})$，**全系统稳态保住全部 $\mu$ 的有效 Goodput**。

3. **抗锯齿震荡平滑控制**：由于长上下文 Prefill 耗时可达数秒，若直接按瞬时队列深度做硬阈值二值拒绝，系统会在“队列骤空 $\to$ 突发放行超额批次 $\to$ 瞬间过载全拒”之间剧烈震荡。Mooncake 引入基于滑动时间窗口的负载预测与滞回反馈调节，平滑拒绝率波动。

</div>

**实测收益**：在满足严格 SLO 的长上下文仿真基准中，Mooncake 实现最高 **+525% Goodput** 提升；在 Kimi 真实生产流量下，同等硬件与 SLO 约束下多承载 **+75% 的真实用户请求**。

---

## <span class="step-badge">Part 3</span> CacheGen：面向低速与波动网络的 KV 流式压缩协议（SIGCOMM '24）

**必读论文**：Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, Junchen Jiang（芝加哥大学等），*CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving*，ACM SIGCOMM 2024（[`arXiv:2310.07240`](https://arxiv.org/abs/2310.07240)）。

### 3.1 通用压缩器为何失效？

当集群缺乏 200/400 Gbps 无损 RDMA（例如公有云 10–100 Gbps 通用以太网、跨机架共享存储或 S3/OSS 对象存储）时，物理带宽 $B_{\text{link}}$ 跌破临界阈值 $B_{\text{crit}}^{(0)}$，直接传输原始 BF16/FP16 KV Cache 反而慢于本地重算。此时必须把压缩倍率 $r_{\text{comp}}$ 拉升至 $3.5\times\text{–}4.3\times$。然而通用方案存在两条硬约束：

- **通用无损字节压缩器（LZ4 / Zstd）失效**：IEEE 754 FP16 浮点数包含 1 位符号、5 位指数与 10 位尾数；低位尾数呈现接近均匀分布的高熵伪随机比特流，导致字节级词典/游程压缩率普遍 **$< 1.2\times$**。
- **统一低比特量化（FP8 / INT8）受限**：统一 8-bit 量化理论上限仅为 $2\times$；若直接把所有层粗暴压至 4-bit，对量化高度敏感的浅层和 Key 张量会在长上下文细粒度检索任务中引发严重的困惑度劣化与答案崩溃。

### 3.2 推导四：CacheGen 三阶段领域专用张量编码管道

CacheGen 从 KV 张量的统计相关性、层级敏感度非对称性与离散符号尖峰分布出发，构建了三阶段端到端压缩编码管道：

<div class="formula-card">

<div class="box-label">推导四 · 锚点差分方差缩减、层级误差传播与香农熵压缩倍率</div>

**阶段 1：Token 局部相关性 $\to$ 锚点差分编码（Anchor-Token Delta Encoding）**

在固定网络层 $l$、注意力头与特征通道上，将长度为 $L$ 的上下文按步长 $S_{\text{anc}}$（如每 10 个 token）划分。保留每个锚点 $a(t)$ 的原始精度张量，对其余非锚点 token $t$ 仅编码其相对最近前置锚点的残差：

$$\Delta \mathbf{K}_{l,t} = \mathbf{K}_{l,t} - \mathbf{K}_{l, a(t)}, \qquad \Delta \mathbf{V}_{l,t} = \mathbf{V}_{l,t} - \mathbf{V}_{l, a(t)}$$

设同一特征通道上随机变量的边缘均值为 $\mu$、方差为 $\sigma^2$，位置 $t$ 与锚点 $a(t)$ 的皮尔逊相关系数为 $\rho = \text{Corr}(K_{l,t}, K_{l,a(t)}) \in (0, 1)$。展开差分残差的方差：

$$\begin{aligned}
\text{Var}(\Delta K_{l,t}) &= \text{Var}\bigl(K_{l,t} - K_{l,a(t)}\bigr) \\
&= \text{Var}(K_{l,t}) + \text{Var}(K_{l,a(t)}) - 2\,\text{Cov}\bigl(K_{l,t}, K_{l,a(t)}\bigr) \\
&= \sigma^2 + \sigma^2 - 2\rho\sigma^2 = 2\sigma^2(1 - \rho)
\end{aligned}$$

只要 $\rho > 0.5$，差分残差方差严格小于原始张量方差。实证表明同通道相邻位置相关系数 $\rho$ 极高（例如当 $\rho = 0.9$ 时，方差骤降至原始值的 $20\%$、标准差缩小 $\sqrt{5} \approx 2.24\times$），数值剧烈向 $0$ 附近聚拢。

**阶段 2：层级非对称敏感度 $\to$ 分层自适应量化（Layer-wise Adaptive Quantization）**

对第 $l$ 层残差施加步长为 $q_l$ 的均匀标量量化 $Z_l = \mathcal{Q}_l(\Delta) = \text{round}(\Delta / q_l)$，其量化噪声方差近似为 $\sigma_{\epsilon, l}^2 \approx q_l^2 / 12$。考虑网络深度方向的误差传播：

- 浅层（小 $l$）注入的量化扰动 $\epsilon_l$ 会经由后续 $n_{\text{layers}} - l$ 层非线性 Softmax 指数项 $\exp(q^\top k / \sqrt{d_{\text{head}}})$ 与残差块逐层放大；
- 深层（大 $l$）误差仅影响剩余极少数层，对最终输出分布高度鲁棒；
- 此外，Key 直接进入指数打分函数，其敏感度与线性加权的 Value 存在显著差异。

据此，CacheGen 为浅层分配更细密的量化步长 $q_l$（如等效 6–8 bits 动态范围），对中深层逐步放宽步长（等效 2–4 bits），并对 Key 与 Value 分别离线校准量化分箱配置。

**阶段 3：尖峰符号分布 $\to$ GPU 并行算术编码（Arithmetic Coding, AC）**

经差分与分层量化后，整数符号 $Z_l \in \mathcal{Z}_l$ 的经验概率分布 $p_l(z)$ 呈现极端尖峰形态（绝大多数元素集中于 $0$ 或 $\pm 1$）。若仍使用定长 $b_l$ 比特打包，大量高位零填充将白白消耗带宽。CacheGen 按层/通道统计概率累积分布表（CDF），通过定制 CUDA 并行算术编码内核将符号流压缩至逼近香农熵下界：

$$H(Z_l) = -\sum_{z \in \mathcal{Z}_l} p_l(z) \log_2 p_l(z) \quad (\text{bits/element})$$

记原始位宽 $b_{\text{raw}} = 16\text{ bits}$（FP16/BF16），分块并行编码与 CDF 元数据开销为 $\epsilon_{\text{AC}} \approx 0.05\text{–}0.15\text{ bits/element}$，则全模型平均压缩倍率为：

$$r_{\text{comp}} = \frac{16}{\dfrac{1}{n_{\text{layers}}}\sum_{l=1}^{n_{\text{layers}}}\bigl(H(Z_l) + \epsilon_{\text{AC}}\bigr)} \;\approx\; 3.5\times\text{–}4.3\times$$

</div>

### 3.3 带宽自适应流式控制器（ABR-Style Chunk Streaming）

针对网络带宽的实时波动，CacheGen 将高频复用的长上下文切分为 $C$ 个顺序 chunks，并为每个 chunk 离线预编码 $M$ 个不同压缩强度/保真度档位 $\{q_1, q_2, \dots, q_M\}$。运行期控制器在加载第 $c$ 个 chunk 前估计瞬时有效带宽 $\hat{B}_c$，求解以下约束优化问题：

$$\max_{\{a_c\}_{c=1}^C} \sum_{c=1}^C \text{Quality}(c, a_c) \quad \text{s.t.} \quad \sum_{c=1}^C T(c, a_c, \hat{B}_c) \le T_{\text{SLO}}$$

其中每个 chunk 的决策动作空间为 $a_c \in \{\text{Fetch}(q_1), \dots, \text{Fetch}(q_M), \text{Recompute}\}$。控制器在三个带宽区间内无缝切换：

| 实时观测网络状态 $\hat{B}_c$ | 控制器决策动作 $a_c$ | 底层系统权衡 |
| :--- | :--- | :--- |
| **带宽充裕** | 选择高保真、低压缩档位 $\text{Fetch}(q_{\text{high}})$ | 在剩余 SLO 预算内最大化生成质量 |
| **带宽拥塞下降** | 对后续 chunks 切换至高压缩档位 $\text{Fetch}(q_{\text{low}})$ | 用微小质量松弛换取大幅体积缩减，守住总加载 SLO |
| **带宽跌穿临界线** | 放弃拉取 KV 比特流，执行 $\text{Recompute}$ | 仅发送 $4\text{ B/token}$ 的文本 token IDs，本地 GPU 现场重算该 chunk |

且 GPU 端并行算术解码与反量化按 chunk 与网络接收流水线重叠，避免解压耗时串联阻塞。

### 3.4 实测收益与工程适用边界

- **端到端评估**（Llama-2 / Mistral / LongChat 与 LongBench / NarrativeQA 等长上下文基准）：相比未压缩的 KV Cache 复用系统，KV 体积缩减 **$3.5\times\text{–}4.3\times$**，获取并处理上下文的总端到端延迟降低 **$3.2\times\text{–}3.7\times$**，困惑度与下游 F1/准确率几乎无损。
- **两条清晰的适用边界**：
  1. **编码成本摊销前提**：算术编码本身具备不可忽略的计算开销，因此 CacheGen 最适合“一次编码、高频复用”的共享知识库、RAG 语料、长对话冷归档；对于只传输一次的临时 P→D 瞬态 KV，直接传输通常更优。
  2. **超高速互联的边际效应**：在 400 Gbps RDMA（$45\text{ GB/s}$）或机内 NVLink（$450\text{ GB/s}$）场景下，原始传输耗时已压缩至毫秒级，此时 GPU 端解压耗时 $\tau_{\text{dec}}$ 的相对占比反超网络收益，应切回原生传输或极轻量化 FP8 量化。

---

## <span class="step-badge">Part 4</span> Strata：消除单机分层 I/O 碎片与延迟命中停顿（选读论文）

**选读论文**：Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An, Vikram Sharma Mailthody, Scott Mahlke, Christos Kozyrakis 等（Stanford / SGLang 团队，含 CS349D 主讲教授与助教），*Strata: Hierarchical Context Caching for Long Context Language Model Serving*，2025（[`arXiv:2508.18572`](https://arxiv.org/abs/2508.18572)），基于 **SGLang** 构建并已在生产环境部署。

### 4.1 为什么理论 $50\text{ GB/s}$ 的 PCIe 在分页分层缓存中只跑出个位数 GB/s？

即使在单机内部（HBM $\leftrightarrow$ CPU DRAM $\leftrightarrow$ NVMe SSD），PCIe Gen5 x16 理论带宽达 $50\text{–}64\text{ GB/s}$、本地 NVMe SSD 达 $7\text{ GB/s}$，传统基于分页 KV 的分层缓存框架（如 vLLM + LMCache、TensorRT-LLM）在长上下文负载下依然严重陷入**加载受限**（Loading-Bound）状态。Strata 精确诊断出两项底层软件断层：

1. **Paged KV 引发的极端小包 I/O 碎片化（Fragmented I/O）**：
   - 为避免 GPU 显存外部碎片，引擎在 HBM 中采用小粒度非连续分页（`page_size = 16` 或 `32` tokens），且每一层（36–80 层）的 K 与 V 张量各自独立存放。
   - 以 `Qwen3-8B`（36 层、8 KV 头、头维 128、BF16、`page_size = 32`）为例，单页单层单张量（K 或 V）大小仅为 $S_{\text{pkt}} = 32 \times 8 \times 128 \times 2 = \mathbf{64\text{ KiB}}$。回迁一条 $32\text{K}$ 上下文（$1{,}024$ 个离散物理页）将产生高达 $1{,}024 \times 36 \times 2 = \mathbf{73{,}728}$ 次独立小块传输！
   - 设单次 CPU 发起 `cudaMemcpyAsync` 的驱动提交开销为 $t_{\text{launch}} \approx 3\text{–}5\,\mu\text{s}$，物理链路峰值带宽为 $B_{\text{peak}}$，则单包串行化提交下的有效带宽上限被死死钳制在：
     $$B_{\text{eff}} = \frac{S_{\text{pkt}}}{t_{\text{launch}} + S_{\text{pkt}} / B_{\text{peak}}}$$
     代入 $S_{\text{pkt}} = 64\text{ KiB}$、$t_{\text{launch}} = 4\,\mu\text{s}$、$B_{\text{peak}} = 50\text{ GB/s}$：物理线上传输仅需 $1.31\,\mu\text{s}$，驱动提交开销占去 $75\%$，有效带宽暴跌至 $12.3\text{ GB/s}$；若叠加 Python 循环开销，实测有效带宽常跌至 $2\text{–}5\text{ GB/s}$。
2. **缓存无感知调度引发的延迟命中停顿（Delay Hits & GPU Stalls）**：现有调度器往往假设匹配前缀已立即可用，或同步阻塞等待跨层加载完成，导致 GPU Tensor Core 在漫长的 DRAM/SSD 回迁窗口内完全空转。

### 4.2 三种 H2D 分页重载架构硬件流对比

```text
方案 A：传统 CPU 逐页逐层 cudaMemcpyAsync（碎片化驱动发射灾难）
  [CPU DRAM 离散页] ──(数万次 64KiB 小 DMA 提交, 每次 3~5 μs 驱动开销)──▶ [GPU Paged KV]
  瓶颈：CPU 发射开销淹没真实传输时间，PCIe 未决队列浅，有效带宽跌至峰值的 10%–25%

方案 B：中转 Staging Buffer（主机内存带宽与 GPU 显存双倍浪费）
  [CPU 离散页] ─(CPU memcpy Gather)─▶ [Pinned Staging] ─(1次大DMA)─▶ [GPU 临时缓冲] ─(Scatter)─▶ [GPU Paged KV]
  瓶颈：主机 DRAM 读+写带宽 ×2 + 消耗大量 CPU 核 + 额外占用宝贵 GPU HBM 显存

方案 C：Strata 布局解耦 + 128B 粒度 GPU-Assisted I/O（打满 PCIe 物理上限）
  [CPU DRAM / SSD 顺序连续大块] ════(1次 Kernel Launch, GPU 并发 Warps 以 128B 粒度 Zero-Copy Gather)════▶ [GPU Paged KV]
                                    ▲ 128B 严格对齐 GPU L2 Cache Line 与高速 PCIe TLP 载荷边界
                                    ▲ 零 Staging Buffer、零 CPU 拷贝算力、极深 PCIe 未决事务队列（高 MLP）
```

### 4.3 Strata 两大核心系统创新与实测表现

1. **存储布局解耦（Layout Decoupling）+ 128B 粒度 GPU-Assisted I/O**：
   - **布局解耦**：彻底打破“CPU/SSD 端必须镜像 GPU Paged 布局”的惯性思维。主机 DRAM 与 NVMe SSD 采用面向顺序高吞吐优化的**连续大块布局（Contiguous / Large-Block Layout）**，让 SSD 与主机内存通道持续跑满顺序带宽。
   - **GPU-Assisted I/O**：彻底绕开 CPU 侧成千上万次 `cudaMemcpyAsync` 与 Staging Buffer。仅需 **1 次 CUDA Kernel Launch**，动员 GPU 上海量并发线程（Warps）通过零拷贝映射锁页内存（Mapped Pinned Memory）或 GPUDirect 路径，在 **128 字节粒度**（严格对齐 GPU L2 Cache Line 与 PCIe TLP 有效载荷边界）直接跨 PCIe 异步读取主机连续块，并按 `block_table` 一步离散写入 GPU 非连续的 Paged KV 物理槽位。凭借 GPU 极高的内存级并行度（MLP），PCIe 总线维持极深的未决事务队列，零额外显存占用且逼近物理带宽上限。
2. **缓存感知请求调度（Cache-Aware Request Scheduling）**：
   - 调度器精确追踪每条请求在 HBM、CPU DRAM、NVMe SSD 三层的命中分布，联合建模计算时间与跨层异步加载时间。
   - 遇到 **Delay Hit（延迟命中）**（前缀命中但尚在 SSD/DRAM 异步加载途中）时，调度器将加载停顿期与互补的计算密集型任务（无需跨层 I/O 的短 Prefill 或活跃 Decode 批次）精准重叠，同时控制 I/O 搬运内核的 SM 占用率，保护在线 Decode 的 TPOT 尾延迟。

**实测表现**：基于 SGLang 的生产级评测显示，Strata 相比 **vLLM + LMCache** 实现最高 **$5\times$ 的 TTFT 降低**，相比 **NVIDIA TensorRT-LLM** 取得最高 **$3.75\times$ 的端到端加速**，且对无需跨层加载的短上下文请求实现**零性能退化**。

### 4.4 四大上下文缓存架构横向选型矩阵

| 架构 / 系统 | 覆盖尺度 | 核心存储与互联介质 | 在交叉定理中放大的杠杆 | 核心工程原语 | 最佳适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mooncake** | 多机千卡集群 | 全集群闲置 CPU DRAM + SSD + 200/400G RDMA | 集群有效带宽 $B_{\text{link}}$ + 排队控制 $T_{\text{queue}}$ | Mooncake Store、Transfer Engine、CPP + 逐层传输、Conductor、Early Rejection | 超大规模长上下文在线服务（Kimi 级高并发 + 强 SLO 过载防护） |
| **CacheGen** | 跨机架 / 广域网 / 对象存储 | 10–100 Gbps 以太网、S3/OSS | 压缩倍率 $r_{\text{comp}}$（$3.5\times\text{–}4.3\times$） | 锚点差分 + 分层量化 + CUDA 算术编码 + ABR 动态切块重算 | 低速或带宽波动网络下高频复用 RAG 语料与长上下文归档 |
| **Strata** | 单机多级存储 | HBM $\leftrightarrow$ PCIe Gen4/5 DRAM $\leftrightarrow$ NVMe SSD | 消除 $t_0$ 膨胀、恢复 $B_{\text{link}}^{\text{eff}} \to B_{\text{link}}^{\text{peak}}$ | 主机/GPU 布局解耦 + 128B GPU-Assisted I/O + 缓存感知重叠调度 | 榨干单机 PCIe 与本地 NVMe SSD 分层缓存极限（SGLang 生产栈） |
| **MiniEngine HiCache** | 单卡教学与原型 | 单卡 L4 HBM $\leftrightarrow$ Host Pinned DRAM | 扩展容量 $10\times$ 消除 LRU 悬崖 + 独立流重叠 | `HiRadixTree` + `pin_memory=True` + Demote/Promote + `inc_lock_ref` | CS349D Milestone 4 Track 1 端到端掌握分层前缀缓存核心不变量 |

---

## <span class="step-badge">Part 5</span> 课程实战直通：CS349D-MiniEngine Milestone 4 Track 1（HiCache）

Lecture 9 的分层缓存原理直接映射至课程编程作业 **CS349D-MiniEngine** [Milestone 4 Track 1](../milestone4-advanced/)（`HiCache: Hierarchical KV Cache`）。在 [Milestone 2](../milestone2-paged-kv/) 中，我们在 `miniengine/kv_memory_pool.py` 实现了预分配分页池 `KVMemoryPool`（每层 K/V 形状 `(num_pages, page_size, num_kv_heads, head_dim)`，并保留 `SCRATCH_PAGE = 0` 作为 CUDA Graph 哑页）；在 [Milestone 3](../milestone3-chunked-radix/) 中，我们在 `miniengine/radix_cache.py` 实现了纯 GPU HBM 的 `RadixCache`。当运行多轮基准测试 `benchmark/bench_cache.py --workload multiturn` 时，纯 GPU 引擎会触发剧烈的**命中率悬崖（Hit-Rate Cliff）**。

### 5.1 推导五：多轮并发会话的栈复用距离与纯 GPU LRU 循环抖动悬崖

设 `bench_cache.py --workload multiturn` 以轮询方式并发推进 $N_{\text{sessions}}$ 个独立会话，共进行 $T$ 轮对话。每个会话初始长度 $L_0$，每轮新增（用户输入 + 模型生成）共 $\Delta L$ tokens。第 $t$ 轮结束时，单会话累积长度与 KV 显存占用为：

$$L(t) = L_0 + t \cdot \Delta L, \qquad M_{\text{sess}}(t) = L(t) \cdot m_{\text{KV}}$$

全部并发会话的活跃工作集总量为 $W(t) = N_{\text{sessions}} \cdot M_{\text{sess}}(t)$。由于所有会话交替推进，同一个会话 $i$ 在相邻两轮（第 $t-1$ 轮结束到第 $t$ 轮到来）之间，被其余 $N_{\text{sessions}} - 1$ 个会话新写入或访问的独立 KV 总量构成该会话的**栈复用距离（Stack Reuse Distance）**：

$$D(t) \approx (N_{\text{sessions}} - 1) \cdot M_{\text{sess}}(t)$$

<div class="formula-card">

<div class="box-label">Theorem 2 · 纯 GPU LRU 循环抖动悬崖（Cyclic Thrashing Cliff）</div>

设 `KVMemoryPool` 可用容量为 $M_{\text{HBM}}$。在纯 GPU LRU 驱逐策略下，逐轮前缀命中率 $h_{\text{GPU}}(t)$ 在容量墙处发生剧烈相变：

$$h_{\text{GPU}}(t) \approx \begin{cases}
\dfrac{L_{\text{prefix}}(t)}{L_{\text{prefix}}(t) + \Delta L_{\text{in}}} \;\approx\; 80\%\text{–}95\%, & \text{当 } W(t) \le M_{\text{HBM}} \\[14pt]
0\% \text{（仅全局公共系统提示可幸存）}, & \text{当 } D(t) > M_{\text{HBM}}
\end{cases}$$

**系统物理机制**：一旦 $D(t) > M_{\text{HBM}}$，在会话 $i$ 发出第 $t$ 轮请求之前，其余 $N_{\text{sessions}} - 1$ 个会话的新页分配已经沿 LRU 链把会话 $i$ 上一轮的叶节点彻底挤出 HBM；会话 $i$ 被迫从头重算，而其新写入的 KV 页紧接着又把会话 $i+1$ 的历史页挤出 HBM。全系统陷入**周期性相互驱逐（Cyclic Thrashing）**，逐轮命中率从第 1 轮的 $\ge 70\%$ 断崖跌穿至末轮的 $< 20\%$。

</div>

### 5.2 真实课程硬件显存账本（`Qwen/Qwen3-8B` @ NVIDIA L4 24 GiB）

对照官方 Milestone 4 启动命令：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32
```

- **可用 HBM 预算 $M_{\text{HBM}}$**：L4 总显存 $24\text{ GiB}$，`--mem-fraction-static 0.85` 锁定 $20.4\text{ GiB}$；扣除 `Qwen3-8B` BF16 权重（约 $16.4\text{ GiB}$）与运行时激活/CUDA Graph 缓冲后，留给 `KVMemoryPool` 的显存仅约 $M_{\text{HBM}} \approx 3.6\text{ GiB} = 3{,}686.4\text{ MiB}$。
- **页几何参数与容量墙**：`Qwen3-8B` 单 token 占 $m_{\text{KV}} = 144\text{ KiB}$；`--page-size 32` 时单页占 $32 \times 144\text{ KiB} = 4.5\text{ MiB}$。池内共分配 $\lfloor 3{,}686.4 / 4.5 \rfloor = 819$ 页，扣除保留槽位 `KVMemoryPool.SCRATCH_PAGE = 0` 后仅余 **$818$ 个可用页（容量墙仅 $26{,}176$ tokens）**。
- **开启 CPU HiCache 后的容量扩展**：配置 `--cpu-cache-size-gb 32` 后，总有效前缀缓存池跃升至 $3.6 + 32 = 35.6\text{ GiB}$（$\sim 260\text{K}$ tokens），将工作集悬崖门槛右移约 $10\times$，使多轮命中率跨全部轮次保持高位。

{% details Milestone 4 Track 1（HiRadixTree）参考设计不变量与五大高频 Bug 陷阱 %}

在 `miniengine/radix_cache.py`（或新增 `miniengine/hicache.py`）中构建支持 GPU + CPU 双层的 `HiRadixTree` 时，必须严格遵守以下五项工程不变量：

1. **锁页 CPU 池预分配（与 `KVMemoryPool` 形状对称）**：
   - 启动阶段按 `--cpu-cache-size-gb` 预分配每层 `(k_cpu, v_cpu)` 张量，形状严格对齐 `(num_cpu_pages, page_size, num_kv_heads, head_dim)`，且**必须设置 `pin_memory=True`**。
   - **陷阱 1（漏写 `pin_memory=True`）**：若主机张量位于可分页内存，PyTorch 的 `tensor.copy_(..., non_blocking=True)` 会静默退化为**同步阻塞拷贝**（驱动必须先用 CPU 拷贝到内部临时锁页缓冲再触发 DMA），彻底丧失 `--hicache-overlap` 的异步重叠收益。

2. **双地址空间隔离与 Demote / Promote 生命周期**：
   - 扩展 `RadixNode` 记录层级状态（如 `tier: Literal["gpu", "cpu"]` 或分离维护 `gpu_pages` / `cpu_pages`）。**GPU 页号与 CPU 页号属于两套完全独立的空闲链表地址空间**，严禁混用索引。
   - **GPU Evict $\to$ Demote to CPU**：当 GPU 池空闲页不足触发 `evict(n)` 时，选中无锁 LRU GPU 叶节点，向 CPU 池申请等量槽位（若 CPU 池亦满，则先按 LRU 彻底淘汰最老的 CPU 叶节点释放槽位），执行 **D2H 拷贝**迁入 CPU 池，将节点切换为 CPU 层级并把原 GPU 页归还 `KVMemoryPool.free()`。
   - **CPU Hit $\to$ Promote to GPU**：`match_prefix(tokens)` 沿树匹配到 `tier == "cpu"` 节点时，先向 GPU 池申请物理页（空间不足时级联 Demote 其他无锁 GPU 节点），执行 **H2D 拷贝**回迁数据，更新节点为 GPU 层级并归还 CPU 槽位。

3. **并发窗口下的 `inc_lock_ref` / `dec_lock_ref` 防误驱逐**：
   - **陷阱 2（级联驱逐破坏正在晋升的同一条路径）**：若某条长匹配路径包含 4 个节点，前 2 个在 GPU、后 2 个在 CPU，当晋升节点 3 触发 GPU 空间不足并调用 `evict()` 时，若前置节点 1–2 尚未加锁，**`evict()` 极易把刚刚命中的节点 1–2 驱逐回 CPU**！正确做法：在 `match_prefix` 阶段或晋升启动前，立即对**整条已匹配路径自底向上加锁（`inc_lock_ref`）**，并在 H2D 传输与整个 Prefill 周期内持锁，直到请求完成 Prefill 后再统一 `dec_lock_ref`。

4. **独立 CUDA Stream 与 Event 细粒度同步**：
   - **陷阱 3（缺少 Event 同步导致脏读，或滥用全局同步锁死流水线）**：开启 `--hicache-overlap` 后，H2D/D2H 拷贝提交在独立的 `copy_stream`，模型前向运行在 `compute_stream`。每次晋升发起后必须在 `copy_stream` 上 `record()` 一个 `torch.cuda.Event`，并在该请求进入 Attention 内核前由 `compute_stream.wait_event(ev)` 建立跨流依赖；**严禁调用 `torch.cuda.synchronize()`**，否则会强行排空整个 GPU 计算流水线。

5. **页对齐不变式、哑页保护与发射开销瓶颈（直连 Strata）**：
   - **陷阱 4（部分页与 `SCRATCH_PAGE = 0`）**：严格维持 `len(node.key) % page_size == 0` 且 `len(node.pages) == len(node.key) // page_size`，绝不缓存或升降级未填满的尾部不完整页；确保 GPU 池分配与回收逻辑永远不触碰 `KVMemoryPool.SCRATCH_PAGE = 0`。
   - **陷阱 5（Python 逐页逐层 `.copy_()` 发射瓶颈）**：在 `Qwen3-8B`（36 层）上，若写成 `for page in pages: for layer in range(36): dst[page].copy_(src[src_page], non_blocking=True)`，晋升 100 页就会发射 $100 \times 36 \times 2 = 7{,}200$ 次 Python-to-CUDA 驱动调用，耗时可达数十毫秒——造成“多轮命中率成功恢复至 90%，但端到端 TTFT 几乎无改善”。要拿下 Milestone 4 Bonus（真实 $>20\%$ TTFT/吞吐提升），需尽量合并连续块、按层批量打包传输或引入自定义 Gather/Scatter 内核——这也正是 **Strata 论文 128B GPU-Assisted I/O** 的核心工程价值所在。

{% enddetails %}

---

## <span class="step-badge">Part 6</span> 深度定量推演与工程自测

{% details 思考题 1：定量核算 Llama-3-70B 的“重算 vs. 拉取”交叉边界及 CacheGen 逆转效应 %}

**题目**：考虑 **Llama-3-70B**（$N_{\text{params}} = 70\times 10^9$，$n_{\text{layers}}=80$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，$d_{\text{model}}=8192$，BF16）部署在 4×H100 节点（TP=4，聚合有效 Prefill 算力 $F_{\text{eff}} = 1{,}600\text{ TFLOP/s}$）上。
1. 计算单 token KV 体积 $m_{\text{KV}}$ 及无压缩（$r_{\text{comp}}=1$）下的无条件胜出临界带宽 $B_{\text{crit}}^{(0)}$；
2. 若跨节点通用以太网仅提供 $B_{\text{link}} = 2.5\text{ GB/s}$ 有效带宽，在原生 BF16 传输下，前缀长度 $L$ 必须超过多少（$L^*$）时拉取 KV 才快于本地重算？
3. 若启用 CacheGen 实现 $r_{\text{comp}} = 4\times$ 压缩，且 GPU 端并行算术解码 + 反量化耗时为 $\tau_{\text{dec}} = 8\,\mu\text{s/token}$，判断在 $2.5\text{ GB/s}$ 链路上拉取能否全长度胜出？相比从头重算一条 $32\text{K}$ 上下文，端到端节省了多少延迟？

**完整解析**：

1. **单 token KV 体积与临界带宽**：
   $$m_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$
   线性计算斜率与二次注意力斜率分别为：
   $$c_{\text{lin}} = \frac{2 \times 70\times 10^9}{1{,}600\times 10^{12}} = 87.50\,\mu\text{s/token}, \qquad c_{\text{quad}} = \frac{2 \times 80 \times 8192}{1{,}600\times 10^{12}} = 8.192 \times 10^{-4}\,\mu\text{s/token}^2$$
   原生 BF16 无条件胜出的临界带宽为：
   $$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}}}{c_{\text{lin}}} = \frac{327{,}680\text{ B}}{87.50 \times 10^{-6}\text{ s}} \approx \mathbf{3.745\text{ GB/s}}$$
   可见 70B 模型因 GQA-8 大幅压低 KV 头数，尽管参数计算量相对 8B 暴增 $8.75\times$，其无压缩临界带宽仍仅为 $\sim 3.75\text{ GB/s}$。

2. **$B_{\text{link}} = 2.5\text{ GB/s}$ 无压缩时的交叉长度 $L^*$**：
   原生传输单 token 耗时为 $\dfrac{327{,}680}{2.5 \times 10^9} = 131.07\,\mu\text{s/token} > 87.50\,\mu\text{s/token}$。代入交叉长度公式：
   $$L^* = \frac{131.07 - 87.50}{8.192 \times 10^{-4}} \approx \mathbf{53{,}186\text{ tokens}}$$
   对于短于 $\sim 53.2\text{K}$ 的上下文，在 $2.5\text{ GB/s}$ 网络上直接拉取未压缩 KV 反而慢于 4×H100 现场重算。

3. **启用 CacheGen（$r_{\text{comp}} = 4\times,\; \tau_{\text{dec}} = 8\,\mu\text{s/token}$）**：
   压缩后单 token 传输 + 解压总耗时为：
   $$c_{\text{io}} = \frac{131.07}{4} + 8 = 32.77 + 8 = 40.77\,\mu\text{s/token} \;\ll\; c_{\text{lin}} = 87.50\,\mu\text{s/token}$$
   因此 $L^* = 0$，**全长度反超重算**。对 $L = 32{,}768$ tokens 的上下文：
   - 本地重算延迟：$T_{\text{recompute}} = 32768 \times 87.50\,\mu\text{s} + 32768^2 \times 8.192\times 10^{-4}\,\mu\text{s} \approx 2.867\text{ s} + 0.880\text{ s} = \mathbf{3.747\text{ s}}$；
   - CacheGen 拉取 + 解压延迟：$T_{\text{fetch}} = 32768 \times 40.77\,\mu\text{s} \approx \mathbf{1.336\text{ s}}$（若不压缩直接拉取需 $4.295\text{ s}$，比重算还慢 $0.55\text{ s}$）。
   端到端节省 **$2.411\text{ s}$（提速 $2.80\times$）**。

{% enddetails %}

{% details 思考题 2：Mooncake 热点异步复制收益、逐层传输隐藏与 Early Rejection 防线 %}

**题目**：在 Mooncake 集群中，设某 $64\text{K}$-token 热门文档的 KV Cache（8B GQA，$128\text{ KiB/token}$）当前仅驻留在 Prefill 节点 $P_1$ 的本机 DRAM 中。此时突发 $12$ 个引用该文档并各附带 $1\text{K}$ 新问题的请求同时到达，另一 Prefill 节点 $P_2$ 完全空闲。已知 $P_1$ / $P_2$ 执行 $1\text{K}$ 增量 Prefill 均耗时 $40\text{ ms}$，跨机 200Gb RDMA 有效带宽为 $25\text{ GB/s}$。
1. 计算 $P_2$ 从 $P_1$ DRAM 一次性拉取该 $64\text{K}$ KV 所需的传输时间 $T_{\text{RDMA}}$；分析无副本扩散与触发后台异步热点复制两种策略下的总完成时间差异；
2. 若集群此时遭遇流量洪峰（到达率 $\lambda = 30\text{ req/s}$，满足 TTFT SLO 的服务极限为 $\mu_{\text{SLO}} = 20\text{ req/s}$），定量说明为何无 Early Rejection 会导致 Goodput 坍塌，并给出真实生产中防止“重试风暴（Retry Storm）”的三道工程防线。

**完整解析**：

1. **热点拉取与异步复制定量对比**：
   - $64\text{K}$ tokens 的 KV 体积为 $65{,}536 \times 131{,}072\text{ B} = 8\text{ GiB} \approx 8.590\text{ GB}$；
   - 经 $25\text{ GB/s}$ RDMA 传输耗时：$T_{\text{RDMA}} = \dfrac{8.590\text{ GB}}{25\text{ GB/s}} \approx \mathbf{343.6\text{ ms}}$。
   - **无副本扩散（静态单次拉取）**：第 $k$ 个请求留在 $P_1$ 排队的 TTFT 为 $40k\text{ ms}$；若单独派去 $P_2$ 拉取且不缓存，单次 TTFT 为 $343.6 + 40 = 383.6\text{ ms}$，只有 $k \ge 10$ 时单次分流才略合算。
   - **触发后台异步热点复制（Mooncake 真实机制）**：$P_2$ 在第 1 次拉取完成后立即将该 $64\text{K}$ 副本驻留于本机 DRAM。在最初 $343.6\text{ ms}$ 传输窗口内，$P_1$ 串行处理掉前 $8$ 个请求（$320\text{ ms}$）并在 $360\text{ ms}$ 完成第 $9$ 个；$P_2$ 在 $343.6\text{ ms}$ 就绪后，并行处理剩余 $3$ 个请求（耗时 $3 \times 40 = 120\text{ ms}$，至 $463.6\text{ ms}$ 全部结束），快于全挤在 $P_1$ 的 $480\text{ ms}$；若突发规模扩大至 $30$ 个请求，全留在 $P_1$ 需 $1{,}200\text{ ms}$，而双节点并行复制后仅需约 $764\text{ ms}$（总完工时间压缩 $36\%$，后续新一轮流量更可零延迟双倍吞吐分担）。

2. **过载 Goodput 坍塌与重试风暴三道防线**：
   - 当 $\lambda = 30 > \mu_{\text{SLO}} = 20$ 时，队列以 $+10\text{ req/s}$ 净速率线性膨胀，排队等待时间按 $W_q(t) = \frac{30 - 20}{20} t = 0.5 t$ 持续增长。若 $\text{SLO}_{\text{TTFT}} = 2\text{ s}$，仅需约 $4\text{ s}$ 后队尾所有到达请求均必违约，GPU 满载运行却产出 **$\text{Goodput} = 0$**。
   - 启用 Early Rejection 后，Conductor 在准入端主动拒绝每秒约 $10$ 个超载请求，稳态保住全部 $20\text{ req/s}$ 的有效 Goodput。
   - **防止客户端重试风暴三道防线**：
     1. 服务端返回带随机抖动窗口的 `Retry-After` 响应头，强制客户端采用带 Jitter 的指数退避；
     2. API 网关层按租户配额（Token Bucket）与业务优先级（实时交互优先于离线批任务）分级限流；
     3. Conductor 在准入预测阈值上引入滞回区间（Hysteresis）与滑动时间窗口平均，防止系统在临界点剧烈开关震荡。

{% enddetails %}

{% details 思考题 3：Strata 定量剖析——对比逐页 DMA、Staging Buffer 与 128B GPU-Assisted I/O %}

**题目**：在单机 PCIe Gen5 x16 平台（理想单向带宽 $B_{\text{peak}} = 50\text{ GB/s}$，GPU HBM 带宽 $2{,}000\text{ GB/s}$，主机单进程并发 `memcpy` 带宽 $40\text{ GB/s}$）上，运行 `Qwen3-8B`（36 层、8 KV 头、头维 128、BF16、`page_size = 32`）。现需从主机 DRAM 向 GPU Paged KV 池回迁一条长度为 $L = 32{,}768$ tokens（$1{,}024$ 个离散物理页）的缓存前缀。定量核算以下三种方案的总耗时、PCIe 有效带宽与额外 GPU 显存开销：
1. **方案 A（朴素逐页逐层 `cudaMemcpyAsync`）**：设每次 CPU 驱动发射开销为 $t_{\text{launch}} = 4\,\mu\text{s}$；
2. **方案 B（CPU Gather + 整块 DMA + GPU Scatter Staging Buffer）**：不考虑分块流水，先整块拼装再一次性传输与离散写入；
3. **方案 C（Strata 布局解耦 + 128B GPU-Assisted I/O）**：设单次 Kernel Launch 开销 $<10\,\mu\text{s}$，零拷贝并行 Gather 跑出 $92\%$ PCIe 峰值带宽（$46\text{ GB/s}$）。

**完整解析**：

先计算数据几何量：
- 单页单层单张量（K 或 V）字节数：$S_{\text{pkt}} = 32 \times 8 \times 128 \times 2 = 65{,}536\text{ B} = 64\text{ KiB}$；
- 总传输张量块数：$1{,}024\text{ 页} \times 36\text{ 层} \times 2 = 73{,}728$ 块；
- 总 KV 体积：$73{,}728 \times 64\text{ KiB} = 4.5\text{ GiB} \approx 4.832\text{ GB}$；理论 PCIe 极限传输时间为 $\dfrac{4.832\text{ GB}}{50\text{ GB/s}} = \mathbf{96.6\text{ ms}}$。

三种方案定量对照：

1. **方案 A（朴素逐页逐层 `cudaMemcpyAsync`）**：
   - 单块物理线上传输仅需 $\dfrac{65{,}536\text{ B}}{50 \times 10^9\text{ B/s}} = 1.311\,\mu\text{s}$，但 CPU 发射开销高达 $4\,\mu\text{s}$；
   - 仅 CPU 发射耗时就达 $73{,}728 \times 4\,\mu\text{s} = 294.9\text{ ms}$；计入串行提交与传输，端到端耗时约 **$391.5\text{ ms}$**，有效带宽跌至 $\dfrac{65{,}536}{5.311\times 10^{-6}} \approx \mathbf{12.34\text{ GB/s}}$（仅为峰值带宽的 $24.7\%$），额外 GPU 显存为 $0$。

2. **方案 B（整块 Staging Buffer）**：
   - CPU Gather 拼装耗时：$\dfrac{4.832\text{ GB}}{40\text{ GB/s}} = 120.8\text{ ms}$（且在主机 DRAM 上产生 $2\times$ 读写流量共 $9.66\text{ GB}$）；
   - 1 次整块 PCIe DMA：$96.6\text{ ms}$；
   - GPU 端 Scatter 写入 Paged KV（读取 + 写入各 $4.832\text{ GB}$）：$\dfrac{9.664\text{ GB}}{2{,}000\text{ GB/s}} \approx 4.8\text{ ms}$；
   - 总耗时约 **$222.2\text{ ms}$**（等效吞吐 $21.7\text{ GB/s}$），且需在 GPU 上额外占用 **$4.5\text{ GiB}$ 临时 HBM Staging 显存**（在显存紧张的节点上会直接挤占活跃请求 KV 空间）。

3. **方案 C（Strata 布局解耦 + 128B GPU-Assisted I/O）**：
   - 仅 1 次 Kernel Launch（$<0.01\text{ ms}$），GPU 并发 Warps 以 128B 粒度直接从主机连续大块跨越 PCIe 离散写入 GPU Paged KV 槽位；
   - 总耗时 $\dfrac{4.832\text{ GB}}{46\text{ GB/s}} \approx \mathbf{105.0\text{ ms}}$，额外 GPU 显存 **$0\text{ B}$**，CPU 拷贝算力 **$0$**；
   - 相比方案 A 提速 **$3.73\times$**，相比方案 B 提速 **$2.12\times$** 且彻底免除 $4.5\text{ GiB}$ 中转显存与双倍主机内存带宽浪费。

{% enddetails %}

{% details 思考题 4：精算 MiniEngine M4 在 L4 上的悬崖轮次、CPU 容量上限与异步重叠比 %}

**题目**：在 CS349D-MiniEngine Milestone 4 Track 1 中，使用单卡 NVIDIA L4（$24\text{ GiB}$ 显存，有效 Prefill 算力 $F_{\text{eff}} = 60\text{ TFLOP/s}$，PCIe Gen4 x16 理想锁页带宽 $B_{\text{H2D}} = 20\text{ GB/s}$）运行 `Qwen/Qwen3-8B`（$N_{\text{params}} \approx 8.19\times 10^9$，$n_{\text{layers}}=36$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，BF16，`--page-size 32`）。假设 `KVMemoryPool` 分得 $3.6\text{ GiB}$。
1. 在 `bench_cache.py --workload multiturn` 中，设并发会话数 $N_{\text{sessions}} = 20$，每个会话初始 prompt 长度 $512$ tokens，每轮新增（提问 + 回复）共 $\Delta L = 512$ tokens，共测试 $T = 6$ 轮。精确指出纯 GPU 基线从**第几轮**开始全面跌入命中率悬崖？
2. 启用 `--cpu-cache-size-gb 32` 后，CPU 池单独最多可同时完整容纳多少个走完 6 轮的会话？
3. 在开启 `--hicache-overlap` 时，若当前 GPU 正在执行一个长度 $512$ tokens 的 Chunked Prefill，计算其理想计算耗时能否完全覆盖下一条请求 $2{,}048$ tokens 前缀的 H2D 晋升传输时间？若实际代码使用 Python 循环逐页逐层调用 `.copy_()`，发射开销会有多大？

**完整解析**：

1. **纯 GPU 悬崖轮次核算**：
   - `Qwen3-8B` 单 token KV 为 $144\text{ KiB}$，单页（32 tokens）占 $4.5\text{ MiB}$；
   - $M_{\text{HBM}} = 3.6\text{ GiB} = 3{,}686.4\text{ MiB}$，总页数 $\lfloor 3{,}686.4 / 4.5 \rfloor = 819$ 页，扣除 `SCRATCH_PAGE = 0` 余 $818$ 可用页 $= 26{,}176\text{ tokens}$；
   - 第 $t$ 轮结束时单会话累积 $L(t) = 512 t$ tokens，20 个会话总工作集 $W_{\text{tok}}(t) = 10{,}240 t$ tokens：
     - $t = 1$ 结束：$W_{\text{tok}}(1) = 10{,}240 \le 26{,}176 \implies$ 第 2 轮全部命中；
     - $t = 2$ 结束：$W_{\text{tok}}(2) = 20{,}480 \le 26{,}176 \implies$ 第 3 轮前半段命中，但轮内工作集攀升至 $30{,}720 > 26{,}176$，LRU 开始驱逐最早会话；
     - $t = 3$ 结束：单会话栈复用距离 $D_{\text{tok}}(3) = 19 \times 1{,}536 = 29{,}184 > 26{,}176 \implies$ **自第 4 轮起全面跌入循环抖动悬崖**，逐轮命中率骤降至接近 $0\%$。

2. **CPU HiCache 容量上限**：
   - 走完 6 轮的单会话累积 $3{,}072$ tokens $= 96$ 页 $= 432\text{ MiB}$；
   - $32\text{ GiB} = 32{,}768\text{ MiB}$ 的 CPU 池单独可容纳 $\lfloor 32{,}768 / 432 \rfloor = \mathbf{75}$ 个完整 6 轮会话（叠加 GPU 池总共可容纳约 $83$ 个完整会话），轻松覆盖 $20$ 个并发会话并彻底消除悬崖。

3. **异步重叠比与 Python 逐页发射开销**：
   - **理想重叠比**：晋升 $2{,}048$ tokens（64 页）的数据量为 $2{,}048 \times 144\text{ KiB} = 288\text{ MiB} \approx 0.302\text{ GB}$；在 $20\text{ GB/s}$ 连续 PCIe Gen4 带宽下，理论耗时 $T_{\text{H2D}} = \dfrac{0.302}{20} \approx \mathbf{15.1\text{ ms}}$。与此同时，512 tokens 在 L4（$60\text{ TFLOP/s}$）上的线性计算耗时为 $T_{\text{comp}} \approx \dfrac{2 \times 8.19\times 10^9 \times 512}{60\times 10^{12}} \approx \mathbf{139.8\text{ ms}}$。由于 $T_{\text{H2D}} / T_{\text{comp}} \approx 10.8\% \ll 1$，单次 Chunked Prefill 理论上足以将 H2D 晋升延迟 **$100\%$ 完全隐藏**。
   - **Python 发射瓶颈**：若用朴素嵌套循环逐页逐层调用 `.copy_()`，64 页将触发 $64 \times 36 \times 2 = \mathbf{4{,}608}$ 次独立 CUDA memcpy 提交。按每次 $4\text{–}8\,\mu\text{s}$ 估算，仅 CPU 线程发射循环就会阻塞 **$18.4\text{–}36.9\text{ ms}$**，直接吞噬掉理想 PCIe 带宽并阻塞调度循环——这正是需要在工程实现中尽量合并连续块拷贝、并在工业生产中引入 Strata 128B GPU-Assisted I/O 内核的根本原因。

{% enddetails %}

<div class="takeaway">

**Lecture 09 核心工程总览（Key Takeaways）**：

1. **定量第一性原理**：分层缓存绝非“命中即加速”，必须使用带宽交叉不等式 $c_{\text{lin}} + c_{\text{quad}} L > \dfrac{t_0}{L} + \dfrac{m_{\text{KV}}}{r_{\text{comp}} B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$ 严格核算每级介质与互联链路的真实交叉边界 $B_{\text{crit}}^{(0)}$ 与 $L^*$。
2. **三位一体的长上下文基础设施版图**：**Mooncake** 通过复用全集群闲置 DRAM/SSD/RDMA、CPP + 逐层异步传输、Conductor 路由与 Early Rejection 攻克集群容量与过载坍塌；**CacheGen** 通过锚点差分 + 分层量化 + GPU 算术编码与 ABR 控制器突破低速波动网络带宽墙；**Strata** 通过布局解耦 + 128B GPU-Assisted I/O 与缓存感知调度消除单机分页 I/O 碎片。
3. **直通课程实验与后续章节**：在 [Milestone 4 Track 1](../milestone4-advanced/) 中落地 `HiRadixTree` 时，严守“**`pin_memory=True` + 独立 CUDA Stream 与 Event 同步 + 整条匹配路径 `inc_lock_ref` 持锁 + 尽量合并批量拷贝**”四项不变量；解决完 KV Cache 在存储层级间的搬运墙后，下一讲 [Lecture 10: Efficient Attention](../lec10-efficient-attention/) 将深入 GPU 片上 SRAM 与 HBM 边界，拆解 FlashAttention 1–4 与 FlashInfer 如何突破注意力内核自身的访存墙。

</div>
