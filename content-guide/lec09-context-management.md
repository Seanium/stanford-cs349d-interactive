现代大语言模型推理已从单轮短问答全面演进为长文档理解、多轮 Agent 轨迹推演与大规模检索增强生成（RAG），输入上下文长度普遍跨越 $32\text{K}\text{–}1\text{M}$ tokens。在此范式下，**KV Cache 取代模型权重成为集群中体积最大、生命周期最复杂的一等状态资产**：单卡 HBM 仅 $24\text{–}192\text{ GiB}$，仅依赖单机 GPU 显存的前缀缓存（如 vLLM PagedAttention 或 SGLang RadixAttention）一旦遭遇工作集溢出，便会触发缓存淘汰雪崩并退化为昂贵的 $O(L^2)$ 重复 Prefill。Lecture 9（Context Management）系统回答了如何将 KV Cache 扩展至**主机 DRAM、NVMe SSD 与跨节点 RDMA 存储池**，并通过网络流式压缩与 GPU 辅助 I/O 突破带宽墙与存储墙。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">底层物理边界：重算 vs 拉取</div>
    KV 传输耗时呈 $O(L)$，而 Prefill 重算含 $O(L^2)$ 注意力项。只有当等效链路带宽 $r_{\text{comp}} B_{\text{link}}$ 跨过临界阈值（或 $L > L^*$），分层缓存才真正优于现场重算。
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">Mooncake（FAST '25 最佳论文）</div>
    Moonshot AI (Kimi) 生产架构：复用集群闲置 CPU DRAM/SSD/RDMA 构建全局 KV 池，以 Conductor 协同命中与负载，并用 Early Rejection 根治过载雪崩。
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">CacheGen（SIGCOMM '24）</div>
    将 KV Cache 视为面向波动网络的流式张量资产，融合锚点差分编码、分层非对称量化与 GPU 算术编码，压缩体积 $3.5\times\text{–}4.3\times$。
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">Strata &amp; MiniEngine HiCache</div>
    Strata 以布局解耦 + 128B GPU-Assisted I/O 消除分页 H2D 碎片并实现最高 $5\times$ TTFT 加速；直接映射至课程 Milestone 4 Track 1 的多轮悬崖实战。
  </div>
</div>

---

## <span class="step-badge">Step 1</span> “重算 vs 拉取”带宽交叉定理（Bandwidth Crossover Theorem）

在纯 GPU 引擎中，命中 HBM 中的 KV 页几乎零开销（只需追加页表索引）。然而，一旦将 KV Cache 卸载到本机 CPU DRAM、NVMe SSD 或远端服务器内存中，**复用缓存的 I/O 延迟就不再为零**。系统调度器必须在两条执行路径之间做出定量裁决：
- **Fetch 路径**：跨互联拉取已缓存的 KV 张量（必要时附带 GPU 端解压开销），时间复杂度为 $O(L)$；
- **Recompute 路径**：仅发送体积可忽略的文本 token IDs（每 token 仅 $4\text{ B}$），在本地 GPU 上重新执行一次因果（Causal）Prefill，时间复杂度为 $O(L + L^2)$。

### 推导一：严格推导出临界带宽 $B_{\text{crit}}^{(0)}$ 与交叉上下文长度 $L^*$

**第一步：核算单 token KV 缓存体积 $m_{\text{KV}}$**。设模型共有 $n_{\text{layers}}$ 个 Transformer 层，每层有 $n_{\text{kv\_heads}}$ 个 Key/Value 注意力头（在 GQA/MQA 下远小于查询头数 $n_q$），单头维度为 $d_{\text{head}}$，存储精度为 $b_{\text{dtype}}$ 字节（BF16/FP16 取 $2\text{ B}$，FP8 取 $1\text{ B}$）。每个 token 在所有层的 K 与 V 总字节数为：

$$m_{\text{KV}} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv\_heads}} \cdot d_{\text{head}} \cdot b_{\text{dtype}}$$

代入三款课程与工业界代表模型的真实结构参数：
- **Llama-3-8B**（$n_{\text{layers}}=32, n_{\text{kv\_heads}}=8, d_{\text{head}}=128$, BF16）：$m_{\text{KV}} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ B} = 128\text{ KiB/token}$；
- **Qwen3-8B**（CS349D-MiniEngine 基准模型，$n_{\text{layers}}=36, n_{\text{kv\_heads}}=8, d_{\text{head}}=128$, BF16）：$m_{\text{KV}} = 2 \times 36 \times 8 \times 128 \times 2 = 147{,}456\text{ B} = 144\text{ KiB/token}$；
- **Llama-3-70B**（$n_{\text{layers}}=80, n_{\text{kv\_heads}}=8, d_{\text{head}}=128$, BF16）：$m_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ B} = 320\text{ KiB/token}$。

**第二步：建立 Fetch 路径延迟模型 $T_{\text{fetch}}$**。对于长度为 $L$ tokens 的命中前缀，原始 KV 体积为 $L \cdot m_{\text{KV}}$。若采用压缩率为 $r_{\text{comp}} \ge 1$ 的编码（原生 BF16 为 $r_{\text{comp}}=1$，CacheGen 可达 $3.5\text{–}4.3$），经有效带宽为 $B_{\text{link}}$ 的互联链路传输，并在 GPU 端以每 token $\tau_{\text{dec}}$ 秒的速率解压，加上固定控制面/内核启动延迟 $t_0$，则总拉取延迟为：

$$T_{\text{fetch}}(L, B_{\text{link}}, r_{\text{comp}}) = t_0 + \left(\frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}} + \tau_{\text{dec}}\right) \cdot L$$

**第三步：建立因果 Prefill 重算延迟模型 $T_{\text{recompute}}$**。在有效算力为 $F_{\text{eff}}$（FLOP/s，已计入 Tensor Core 实测 MFU 利用率）的 GPU 组上，对长度 $L$ 的前缀从头执行因果自回归前向（假设单向无历史缓存复用）：
1. **线性投影与 MLP 层（QKV/O 投影与 SwiGLU FFN）**：标准矩阵乘 $y = xW$ 对每个参数贡献约 $2$ 次浮点运算（1 乘 + 1 加），$L$ 个 token 共需 $2 N_{\text{params}} L$ FLOPs（严格计为非嵌入参数量，对 8B+ 模型与总参数 $N_{\text{params}}$ 几乎一致）；
2. **因果 Self-Attention 层（$QK^\top$ 与 $PV$）**：每层 $QK^\top$ 完整矩阵为 $L \times L \times d_{\text{model}}$（乘加 $2 L^2 d_{\text{model}}$），因果下三角掩码使有效计算减半至 $L^2 d_{\text{model}}$；同理 $PV$ 加权求和亦占 $L^2 d_{\text{model}}$。汇总 $n_{\text{layers}}$ 层共需 $2 n_{\text{layers}} d_{\text{model}} L^2$ FLOPs。

因此本地重算耗时为：

$$T_{\text{recompute}}(L) = \frac{2 N_{\text{params}}}{F_{\text{eff}}} \cdot L + \frac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}} \cdot L^2$$

<div markdown="1" class="formula-card">
<div class="box-label">核心定理 · Recompute vs Fetch 带宽交叉定理</div>

忽略微小固定启动开销 $t_0$，拉取已缓存 KV 严格快于从头重算（$T_{\text{fetch}} < T_{\text{recompute}}$）的充要条件为：

$$\underbrace{\frac{2 N_{\text{params}}}{F_{\text{eff}}}}_{c_{\text{lin}}} + \underbrace{\frac{2 n_{\text{layers}} d_{\text{model}}}{F_{\text{eff}}}}_{c_{\text{quad}}} \cdot L \;>\; \frac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}} + \tau_{\text{dec}}$$

由此立即得到决定分层存储架构生死的两项定量判据：

1. **全长度无条件胜出的临界带宽 $B_{\text{crit}}^{(0)}$**（令 $L \to 0$ 且 $\tau_{\text{dec}} \approx 0$，即连线性计算项都慢于传输）：

$$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}} \cdot F_{\text{eff}}}{2 N_{\text{params}} \cdot r_{\text{comp}}}$$

2. **当物理链路带宽受限（$B_{\text{link}} < B_{\text{crit}}^{(0)}$）时的交叉上下文长度 $L^*$**（仅当命中前缀超过 $L^*$ 时拉取才反超重算）：

$$L^* = \max\!\left(0,\; \frac{\dfrac{m_{\text{KV}}}{r_{\text{comp}} \cdot B_{\text{link}}} + \tau_{\text{dec}} - c_{\text{lin}}}{c_{\text{quad}}}\right)$$

</div>

### 五级物理互联带宽横向对标（以 Llama-3-8B @ H100 为基准）

代入 Llama-3-8B（$N_{\text{params}} = 8\times 10^9, n_{\text{layers}}=32, d_{\text{model}}=4096, m_{\text{KV}}=131{,}072\text{ B}$）与单卡 H100 有效 Prefill 算力 $F_{\text{eff}} = 450\text{ TFLOP/s}$：
- 线性重算斜率 $c_{\text{lin}} = \frac{2 \times 8\times 10^9}{450\times 10^{12}} = 35.56\ \mu\text{s/token}$；
- 二次注意力斜率 $c_{\text{quad}} = \frac{2 \times 32 \times 4096}{450\times 10^{12}} = 5.825 \times 10^{-4}\ \mu\text{s/token}^2$；
- 原生 BF16 无压缩临界带宽 $B_{\text{crit}}^{(0)} = \frac{131{,}072\text{ B}}{35.56\ \mu\text{s}} \approx 3.69\text{ GB/s}$。

| 存储 / 互联层级 | 典型有效带宽 $B_{\text{link}}$ | 原生 BF16 ($r=1$) 单 token 传输耗时 | 8B GQA ($B_{\text{crit}}^{(0)}=3.69\text{ GB/s}$) 交叉判定 | 7B MHA ($m_{\text{KV}}=512\text{ KiB}$, $B_{\text{crit}}^{(0)}=14.7\text{ GB/s}$) 判定 |
| :--- | :--- | :--- | :--- | :--- |
| **NVLink 4.0（机内卡间）** | $\sim 450\text{ GB/s}$ 双向（单向 $900\text{ GB/s}$ 聚合） | $0.29\ \mu\text{s}$ | **绝对碾压重算**（快 $>120\times$） | 绝对碾压重算（快 $>30\times$） |
| **400Gb / 200Gb IB/RoCE RDMA** | $45 / 25\text{ GB/s}$ | $2.91 / 5.24\ \mu\text{s}$ | **全长度优于重算**（Mooncake 基石） | 400Gb 全长度胜出；200Gb 亦全长度胜出 |
| **PCIe Gen5 x16 (CPU DRAM)** | $\sim 50\text{ GB/s}$ | $2.62\ \mu\text{s}$ | **全长度优于重算**（快 $>13\times$） | 全长度优于重算（快 $>3\times$） |
| **PCIe Gen4 x16（如 L4 Host）** | $\sim 22\text{ GB/s}$ | $5.96\ \mu\text{s}$ | 全长度优于重算，但受限于分段拷贝发射开销 | 优于重算，要求高对齐拷贝 |
| **本地 NVMe SSD（顺序大块读）** | $\sim 7\text{ GB/s}$ | $18.7\ \mu\text{s}$ | 优于重算，但必须彻底消除随机小页 I/O 碎片 | 需 $L > 180\text{K}$ 或压缩才能胜出 |
| **16Gb / 10Gb 以太网或碎片化 SSD** | $2.0 / 1.25\text{ GB/s}$ | $65.5 / 104.9\ \mu\text{s}$ | **$L^* \approx 51.4\text{K} / 119.0\text{K}$**：短于此长度拉取反慢于重算！ | 严重慢于重算，原生 BF16 几乎不可用 |
| **10Gb 网络 + CacheGen ($r=4\times$)** | 等效 $5.0\text{ GB/s}$ | $26.2\ \mu\text{s}$ (+解码) | **若 $\tau_{\text{dec}} < 9\ \mu\text{s}$，则 $L^* \to 0$ 全长度反超重算** | $L^*$ 从数十万大幅左移至可用区间 |

<div data-widget="cs349d-hicache-tier"></div>

<div class="callout" markdown="1">
**系统直觉：三篇论文恰好对应公式中的三个优化杠杆**

把交叉不等式再看一遍：$\;c_{\text{lin}} + c_{\text{quad}} L \;>\; \frac{t_0}{L} + \frac{m_{\text{KV}}}{r_{\text{comp}} B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$。Lecture 9 的三篇代表作各占一根杠杆：
- **Mooncake** 提升集群级的 $B_{\text{link}}$（通过 RDMA Direct 把全集群闲置 DRAM/SSD 连成 $25\text{–}50\text{ GB/s}$ 级分布式池）并在调度端比较“排队 + RDMA”与重算；
- **CacheGen** 放大分子分母中的压缩率 $r_{\text{comp}}$（$3.5\times\text{–}4.3\times$），让 $10\text{–}25\text{ Gbps}$ 通用以太网也能强行跨过 $B_{\text{crit}}^{(0)}$；
- **Strata** 消除软件栈造成的 $t_0$ 暴涨与 $B_{\text{link}}^{\text{eff}} \ll B_{\text{link}}^{\text{peak}}$ 带宽坍塌，把分页 H2D/SSD 的实测有效带宽拉回物理上限。
</div>

---

## <span class="step-badge">Step 2</span> Mooncake：以 KVCache 为中心的分离式架构（FAST '25 最佳论文）

在 Kimi 等真实超长上下文生产集群中，GPU 节点往往配置了数 TB 的闲置 CPU DRAM、高速 NVMe SSD 与 200/400 Gbps RDMA 网卡。Mooncake（`arXiv:2407.00079`）颠覆了“以计算节点为中心、KV 仅作本地附属缓存”的传统范式，重构出**以 KVCache 为中心的分离式架构（KVCache-centric Disaggregated Architecture）**。

### Mooncake 全局织网（Fabric）硬件与调度拓扑

```text
                       ┌────────────────────────────────────────────────────────┐
                       │                 Conductor（全局调度大脑）                 │
                       │  • 全局 KV Block 位置元数据表（Prefix Hash → Node/Tier）  │
                       │  • 实时队列水位与 TTFT/TBT 预测器                        │
                       │  • Overload-Aware 路由 + 热点异步复制触发                │
                       │  • Prediction-based Early Rejection（入口早期拒绝）     │
                       └───────────┬───────────────────────────────┬────────────┘
                                   │ 控制面路由决策                  │
                 ┌─────────────────▼───────────┐     ┌─────────────▼─────────────────┐
                 │      Prefill 节点池 (P)      │     │       Decode 节点池 (D)        │
                 │  • 超长 prompt: CPP 分块流水 │     │  • 专注 Memory-Bandwidth-Bound │
                 │  • 计算第 l 层同时异步流式发送 │     │  • 稳定 TBT SLO，免受长 P 阻塞  │
                 │    Layer-wise Prefill Xfer ─┼─────┼─▶ 异步接收 KV 并直接进入 Decode│
                 └──────────────▲──────────────┘     └───────────────▲───────────────┘
                                │ 零拷贝 RDMA Direct (IB / RoCEv2)     │
                 ┌──────────────▼────────────────────────────────────▼───────────────┐
                 │          Mooncake Transfer Engine (Messenger · 零拷贝 RDMA)        │
                 └──────────────▲────────────────────────────────────▲───────────────┘
                                │                                    │
       ┌────────────────────────┴────────────────────────────────────┴────────────────────────┐
       │                 全局分布式 KVCache 存储池（Mooncake Store · 按定长 Block 寻址）         │
       │  [ Node 1 CPU DRAM + SSD ]   [ Node 2 CPU DRAM + SSD ]   ...  [ Node N CPU DRAM + SSD ] │
       │           （充分榨取全集群 GPU 服务器原本闲置的 TB 级主机内存、SSD 与 RDMA 带宽）            │
       └──────────────────────────────────────────────────────────────────────────────────────┘
```

### 四大核心工程机制深剖

1. **Mooncake Store 与 Transfer Engine（RDMA Direct）**：将所有 P/D 节点的闲置 CPU DRAM 与 NVMe SSD 聚合成统一的全局 KV 池（以定长 KV Block 前缀哈希索引）。Transfer Engine 基于零拷贝 RDMA（InfiniBand / RoCEv2）实现跨节点 DRAM $\leftrightarrow$ HBM、SSD $\leftrightarrow$ HBM 的直通传输，使可用 KV 容量扩展 1–2 个数量级。
2. **分块流水并行（Chunked Pipeline Parallelism, CPP）与逐层异步传输（Layer-wise Prefill Transfer）**：
   - 当遇到 $128\text{K+}$ tokens 的超长提示词时，单组 Prefill 节点显存或 TTFT 预算不足。Mooncake 避免使用跨机通信极重的张量并行（TP），而是采用 **CPP** 将长 prompt 切分为连续 chunks 在多个 Prefill 节点间流水执行；
   - 在计算过程中，**第 $l$ 层的 K/V 一旦算出，立即通过后台 RDMA 流异步发往目标 Decode 节点**，同时 GPU 立即计算第 $l+1$ 层（Layer-wise Prefill Transfer），将 P→D 传输延迟几乎完全隐藏在多层计算之中。
3. **Conductor 协同路由与热点扩散（Hot-Prefix Asynchronous Replication）**：
   - 仅按前缀命中路由会导致热门文档所在节点队列爆炸；Conductor 同时评估**本机命中 $L_{\text{loc}}(p)$、远端 RDMA 拉取耗时 $T_{\text{RDMA}}(L_{\text{rem}}(p))$、剩余未命中计算 $T_{\text{prefill}}(L_{\text{miss}}(p))$ 与队列等待 $T_{\text{queue}}(p)$**，以最小化预测端到端 $\widehat{\text{TTFT}}(r, p)$ 为目标选路。
   - 若某热点前缀导致局部拥塞，Conductor 将后续请求导流至空闲节点拉取远端 KV，并在后台异步复制该热点块到新节点 DRAM，以极低代价消除倾斜。
4. **基于预测的早期拒绝（Prediction-based Early Rejection）**：
   - 排队论灾难：当到达率 $\lambda$ 超过系统在 SLO 约束下的最大服务率 $\mu_{\text{SLO}}$ 时，无拒绝的 FIFO 队列会让队列延迟 $W_q \to \infty$，导致**所有请求**都在消耗完宝贵 Prefill 算力后因 TTFT 超时而沦为无效吞吐（Goodput $\to 0$）。
   - Mooncake 在请求进入 Prefill 之前即执行 SLO 可行性预测，对注定违约的请求直接实施**Early Rejection**，将到达系统的有效负载精准钳制在 $\lambda_{\text{admit}} \le \mu_{\text{SLO}}$ 附近，并配合基于时间窗口的动态反馈控制平滑拒绝率震荡——这使 Mooncake 在仿真场景最高获得 **+525% Goodput**，并在 Kimi 真实生产流量下多承载 **+75% 的请求**。

---

## <span class="step-badge">Step 3</span> CacheGen：压缩编码、熵极限与带宽自适应流式传输（SIGCOMM '24）

当集群间或客户端-缓存服务器之间仅有 $10\text{–}100\text{ Gbps}$ 通用以太网或跨机架存储时，物理带宽 $B_{\text{link}}$ 低于临界门槛 $B_{\text{crit}}^{(0)}$。CacheGen（`arXiv:2310.07240`）通过提升压缩比 $r_{\text{comp}}$ 到 $3.5\times\text{–}4.3\times$ 来强行翻越重算门槛，并设计了带宽自适应流式协议。

### 推导二：CacheGen 的三阶段信息论压缩管道

**为什么通用无损压缩（Zstd/LZ4）与统一量化（FP8）不够用？**
- FP16 浮点格式（1 位符号 + 5 位指数 + 10 位尾数）中，低位尾数呈高度均匀伪随机分布，导致字节级无损压缩率 $< 1.2\times$；
- 统一 INT8/FP8 量化封顶只有 $2\times$ 压缩，且对敏感的浅层和 Key 矩阵容易在长上下文检索时引起精度劣化。

CacheGen 的领域专用编码器依次执行三步变换：

1. **Token 局部相关性 $\to$ 锚点差分编码（Anchor-Token Delta Encoding）**：
   将长度为 $L$ 的上下文按步长 $S_{\text{anc}}$（如每 10 个 token 设一个锚点）划分。保留锚点 $a(t)$ 的原始精度张量，对其余 token 仅记录差值：

   $$\Delta \mathbf{K}_{l,t} = \mathbf{K}_{l,t} - \mathbf{K}_{l, a(t)}, \qquad \Delta \mathbf{V}_{l,t} = \mathbf{V}_{l,t} - \mathbf{V}_{l, a(t)}$$

   设相邻位置相关系数为 $\rho \in (0, 1)$，原始信号方差为 $\sigma^2$。差分后张量方差缩减为：

   $$\text{Var}(\Delta \mathbf{K}_{l,t}) = 2\sigma^2 (1 - \rho)$$

   实证表明同一注意力头、同一特征通道上 $\rho$ 极高，差分残差剧烈向 $0$ 收敛，有效动态范围大幅缩小。

2. **层级敏感度非对称性 $\to$ 分层自适应量化（Layer-wise Adaptive Quantization）**：
   对任意单层 $l$ 施以步长为 $q_l$ 的均匀标量量化 $\mathcal{Q}_l(\Delta) = \text{round}(\Delta / q_l)$。浅层（靠近第 1 层）的量化误差 $\epsilon_l$ 会经由后续 $n_{\text{layers}} - l$ 层的非线性 Attention 指数项与残差连接逐级放大；而深层误差仅影响有限层数。据此，CacheGen 对浅层分配更多比特（更小量化步长 $q_l$，例如每通道 6–8 bits 等效动态范围），对中深层逐步放宽步长（等效 2–4 bits），且分别校准 Key 与 Value 张量的量化敏感度。

3. **尖峰符号分布 $\to$ GPU 并行算术编码（Arithmetic Coding, AC）**：
   差分 + 分层量化后，整数符号 $Z_l = \mathcal{Q}_l(\Delta)$ 的经验概率分布 $p_l(z)$ 呈极度尖峰（绝大部分为 $0, \pm 1$）。若仍按定长 $b_l$ 比特存储，将白白浪费大量高位零填充。CacheGen 统计各层/通道的概率质量函数（CDF 表），通过自定义 CUDA 算术编码内核把符号流逼近香农熵极限：

   $$H(Z_l) = -\sum_{z \in \mathcal{Z}_l} p_l(z) \log_2 p_l(z) \quad (\text{bits/element})$$

   全模型平均压缩倍率即可精确表示为（其中 $b_{\text{raw}} = 16\text{ bits}$，$\epsilon_{\text{AC}} \approx 0.05\text{–}0.15\text{ bits}$ 为分块编码与 CDF 头开销）：

   $$r_{\text{comp}} = \frac{16}{\dfrac{1}{n_{\text{layers}}}\sum_{l=1}^{n_{\text{layers}}} \big(H(Z_l) + \epsilon_{\text{AC}}\big)} \;\approx\; 3.5\times\text{–}4.3\times$$

### 带宽自适应流式控制器（ABR-Style Chunk Streaming）

长上下文被切分为 $C$ 个顺序 chunks，每个 chunk 预先离线生成 $M$ 个压缩等级 $\{q_1, \dots, q_M\}$。运行期控制器在加载第 $c$ 个 chunk 前观测瞬时带宽 $\hat{B}_c$，求解以下约束优化：

$$\max_{\{a_c\}_{c=1}^C} \sum_{c=1}^C \text{Quality}(c, a_c) \quad \text{s.t.} \quad \sum_{c=1}^C T(c, a_c, \hat{B}_c) \le T_{\text{SLO}}$$

其中动作空间 $a_c \in \{\text{Fetch}(q_1), \dots, \text{Fetch}(q_M), \text{Recompute}\}$。当带宽充裕时拉取高保真档位；当带宽骤降时切换为高压缩档位；当带宽跌穿最低极限（即使最高压缩比仍慢于 GPU 重算）时，果断**放弃拉取 KV，改为发送文本 token IDs 并现场重算该 chunk**。

---

## <span class="step-badge">Step 4</span> Strata：消除单机分层 I/O 碎片与延迟命中停顿（Optional）

在单机多级存储（HBM $\leftrightarrow$ CPU DRAM $\leftrightarrow$ NVMe SSD）中，即便 PCIe Gen5 理论带宽高达 $50\text{–}64\text{ GB/s}$、NVMe SSD 达 $7\text{ GB/s}$，传统基于分页 KV 的分层缓存（如 vLLM+LMCache）在实测中往往只能跑出几 GB/s 的有效吞吐，使 GPU 严重陷入**加载受限（Loading-Bound）**。Strata（`arXiv:2508.18572`）从底层硬件总线与调度层根除了这一断层。

### 三种 H2D 分页重载架构硬件流对比

```text
方案 A：传统 CPU 逐页 cudaMemcpyAsync（碎片化驱动灾难）
  [CPU DRAM 离散页] ──(数万次 64KiB 小 DMA 提交, 每次 3~5 μs CPU 驱动开销)──▶ [GPU Paged KV]
  结果：CPU 发射开销完全淹没传输时间，PCIe 队列浅，实测带宽暴跌！

方案 B：CPU/GPU 中转 Staging Buffer（带宽与显存双倍浪费）
  [CPU DRAM 离散页] ─(CPU memcpy Gather)─▶ [Pinned Staging] ─(1次大DMA)─▶ [GPU 临时显存] ─(Kernel Scatter)─▶ [GPU Paged KV]
  结果：主机内存带宽×2 + 消耗 CPU 核 + 额外占用宝贵 GPU 显存！

方案 C：Strata 布局解耦 + 128B GPU-Assisted I/O（直接打满 PCIe 物理上限）
  [CPU DRAM / SSD 连续大块存储] ════════(1次 Kernel Launch, GPU 并发 Warps 以 128B 粒度直接 Zero-Copy Gather)════════▶ [GPU Paged KV]
                                         ▲ 精准对齐 GPU L2 Cache Line (128B) 与 PCIe TLP 载荷
                                         ▲ 零 Staging Buffer、零 CPU 拷贝、极深未决 PCIe 事务队列
```

Strata 的第二根支柱是**缓存感知请求调度（Cache-Aware Request Scheduling）**：
- 调度器追踪请求在 HBM / CPU DRAM / NVMe SSD 上的分层命中状态，联合预测计算时间与异步加载时间；
- 当请求遭遇**延迟命中（Delay Hit）**（前缀已命中但尚在从 SSD/DRAM 回迁途中）时，调度器将加载停顿期与互补的计算密集型工作（如短上下文 Prefill 或活跃 Decode 批次）重叠，同时精细控制 GPU-Assisted I/O 内核的 SM 占用来避免挤占在线 Decode 的 TPOT。这使 Strata 在 SGLang 上实现最高 **$5\times$ 低于 vLLM+LMCache 的 TTFT** 与 **$3.75\times$ 快于 TensorRT-LLM**，且对短请求零退化。

---

## <span class="step-badge">Step 5</span> CS349D-MiniEngine Milestone 4 Track 1 (HiCache) 实战剖析

Lecture 9 的分层缓存原理与工程权衡直接落地在课程编程作业 **CS349D-MiniEngine Milestone 4 Track 1（HiCache）** 中。在 Milestone 3 中，我们在 `miniengine/radix_cache.py` 中实现了纯 GPU HBM 的 `RadixCache`；当运行多轮基准测试 `benchmark/bench_cache.py --workload multiturn` 时，引擎会暴露出剧烈的**命中率悬崖（Hit-Rate Cliff）**。

### 推导三：多轮对话工作集与 LRU 循环抖动悬崖

设 `bench_cache.py --workload multiturn` 以轮询方式并发推进 $N_{\text{sessions}}$ 个会话，共进行 $T$ 轮对话。第 $t$ 轮结束时，单个会话累积长度为 $L(t) = L_0 + t \cdot \Delta L$（其中每轮包含用户输入与模型输出），单个会话的 KV 显存占用为 $M_{\text{sess}}(t) = L(t) \cdot m_{\text{KV}}$。所有会话的总活跃工作集为 $W(t) = N_{\text{sessions}} \cdot M_{\text{sess}}(t)$。

由于所有会话交替执行，同一个会话相邻两轮之间的**栈复用距离（Stack Distance）**近似等于其余 $N_{\text{sessions}} - 1$ 个会话在上一轮到本轮之间新写入/访问的 KV 总量：

$$D(t) \approx (N_{\text{sessions}} - 1) \cdot M_{\text{sess}}(t)$$

<div markdown="1" class="formula-card">
<div class="box-label">核心定理 · 纯 GPU LRU 循环抖动悬崖（Cyclic Thrashing Cliff）</div>

设 `KVMemoryPool` 的可用容量为 $M_{\text{HBM}}$。在纯 GPU LRU 驱逐策略下，逐轮前缀命中率呈现非线性相变：

$$h_{\text{GPU}}(t) \approx \begin{cases} \dfrac{L_{\text{prefix}}(t)}{L_{\text{prefix}}(t) + \Delta L_{\text{in}}} \approx 80\%\text{–}95\%, & \text{当 } W(t) \le M_{\text{HBM}} \\[12pt] 0\% \text{（仅公共系统提示部分可幸存）}, & \text{当 } D(t) > M_{\text{HBM}} \end{cases}$$

**物理本质**：一旦 $D(t) > M_{\text{HBM}}$，在会话 $i$ 发出第 $t$ 轮请求前，其余 $N_{\text{sessions}} - 1$ 个会话的新页分配已经沿着 LRU 链把会话 $i$ 第 $t-1$ 轮的叶节点彻底挤出 HBM！于是会话 $i$ 被迫全量重算，而其重新写入的 KV 页紧接着又挤出下一个会话的历史页——**全系统陷入周期性相互驱逐**，命中率瞬间跌穿地板。

</div>

#### 代入真实课程硬件参数（`Qwen/Qwen3-8B` @ NVIDIA L4 24 GiB）

在官方 Milestone 4 启动命令下：

```bash
python -m miniengine --model Qwen/Qwen3-8B --mode paged \
    --mem-fraction-static 0.85 --page-size 32 \
    --prefill-chunk-size 512 --cpu-cache-size-gb 32
```

- **可用 HBM 容量 $M_{\text{HBM}}$**：L4 总显存 $24\text{ GiB}$，`--mem-fraction-static 0.85` 锁定 $20.4\text{ GiB}$；扣除 `Qwen3-8B` BF16 权重（约 $16.4\text{ GiB}$）与激活/CUDA Graph 缓冲后，留给 `KVMemoryPool` 的预算约 $M_{\text{HBM}} \approx 3.6\text{ GiB}$；
- **页几何参数**：`Qwen3-8B`（36 层、8 个 KV 头、头维 128、BF16）单 token 占 $m_{\text{KV}} = 144\text{ KiB}$；`--page-size 32` 时单页占 $32 \times 144\text{ KiB} = 4.5\text{ MiB}$。故 $3.6\text{ GiB}$ 池共含约 $819$ 页，扣除保留槽位 `KVMemoryPool.SCRATCH_PAGE = 0` 后仅余 $818$ 个可用页（**容量墙仅约 $26{,}176$ tokens**）；
- **添加 CPU HiCache 后**：开启 `--cpu-cache-size-gb 32` 后，有效前缀缓存容量暴增至 $3.6 + 32 = 35.6\text{ GiB}$（$\sim 260\text{K}$ tokens），将工作集悬崖门槛右移约 $10\times$，使多轮命中率稳定保持在高位。

{% details Milestone 4 Track 1 (`HiRadixTree`) 参考架构拆解与五大高频 Bug 陷阱 %}

在 `miniengine/radix_cache.py`（或新增 `miniengine/hicache.py`）中扩展 `HiRadixTree` 时，必须严守以下数据流与并发不变式：

1. **锁页 CPU 池预分配（与 `KVMemoryPool` 对齐）**：
   - 在初始化阶段根据 `--cpu-cache-size-gb` 分配与 `KVMemoryPool` 形状完全对称的 CPU 张量：`shape = (num_cpu_pages, page_size, num_kv_heads, head_dim)`，每层一组 `(k_cpu, v_cpu)`，且**必须设置 `pin_memory=True`**。
   - **Bug 陷阱 1（忘记 `pin_memory=True`）**：若未锁页，PyTorch 的 `tensor.copy_(..., non_blocking=True)` 会静默退化为**同步阻塞拷贝**（先由 CPU 拷贝到驱动内部临时锁页缓冲区再启动 DMA），彻底丧失 `--hicache-overlap` 的异步重叠效果！
2. **节点层级标记与页槽生命周期（Demote / Promote）**：
   - 扩展 `RadixNode` 增加 `tier: Literal["gpu", "cpu"]`（或分离 `gpu_pages` / `cpu_pages` 字段）。切记：**GPU 页与 CPU 页的整数 ID 属于两套独立地址空间**，严禁混用同一空闲链表。
   - **GPU Evict $\to$ Demote to CPU**：当 GPU 池空闲页不足调用 `evict(n)` 时，选中无锁 LRU GPU 节点，向 CPU 池申请等量槽位（若 CPU 池也满，则先 LRU 淘汰最老的 CPU 节点直接释放），执行 **D2H 拷贝**将 KV 迁入 CPU 槽位，再更新节点为 CPU 层级并把原 GPU 页归还 `KVMemoryPool.free()`。
   - **CPU Hit $\to$ Promote to GPU**：`match_prefix(tokens)` 沿树匹配到 `tier == "cpu"` 的节点时，先向 GPU 池申请物理页（必要时先触发其他无关无锁 GPU 节点的级联 Demote），执行 **H2D 拷贝**将数据回迁，再更新节点为 GPU 层级并归还 CPU 槽位。
3. **并发窗口下的 `inc_lock_ref` / `dec_lock_ref` 与 CUDA Event 同步**：
   - **Bug 陷阱 2（级联驱逐破坏正在晋升的路径）**：当某条长达 $2{,}048$ tokens 的路径包含 4 个节点、其中前 2 个在 GPU、后 2 个在 CPU 时，如果先晋升节点 3 触发 GPU 空间不足而调用 `evict`，**极易把刚刚匹配到的节点 1 或节点 2 驱逐回 CPU**！正确做法：在 `match_prefix` 阶段或晋升启动前，立即对**整条已匹配路径自底向上加锁（`inc_lock_ref`）**，并在传输完成后的整个 Prefill 周期内持锁，直到批处理结束再 `dec_lock_ref`。
   - **Bug 陷阱 3（缺少跨 Stream Event 同步导致 Attention 读到未就绪脏页）**：开启 `--hicache-overlap` 后，H2D 拷贝发射在独立的 `copy_stream` 上，而模型前向计算运行在默认 `compute_stream` 上。必须在发起 H2D 拷贝后在 `copy_stream` 上 `record()` 一个 `torch.cuda.Event`，并在该请求正式进入 Attention 内核前由 `compute_stream.wait_event(ev)` 等待拷贝完成。切忌直接调用 `torch.cuda.synchronize()`（那会锁死整个 GPU 流水线）。
4. **部分页（Partial-Page）与 `SCRATCH_PAGE` 约束**：
   - **Bug 陷阱 4**：保持 Milestone 3 的页对齐不变式——`len(node.key)` 必须严格是 `page_size` 的整数倍，严禁缓存或升降级未填满的尾部不完整页；同时确认 CPU/GPU 池分配与回收逻辑永远跳过 `KVMemoryPool.SCRATCH_PAGE = 0`。
5. **从 HiCache 直面 Strata 痛点**：
   - **Bug 陷阱 5（L4 上 Python 逐页逐层拷贝导致的发射瓶颈）**：在 `Qwen3-8B`（36 层）上，如果采用 `for page in pages: for layer in range(36): dst[page].copy_(src[src_page], non_blocking=True)`，晋升 100 页就会触发 $100 \times 36 \times 2 = 7{,}200$ 次 Python-to-CUDA 驱动调用，耗时可达数十毫秒，导致“命中率回到 90%，但 TTFT 几乎未变”。工程优化上可将同层连续/批量页打包或使用 Triton/CUDA Gather-Scatter 内核——这也正是 **Strata 论文 128B GPU-Assisted I/O** 在工业界存在的根本意义。

{% enddetails %}

<div class="callout" markdown="1">
**四大架构横向定位速查**

- **追求多机万亿参数集群级共享与过载保护** $\to$ **Mooncake**（全球分布式 DRAM/SSD 池 + RDMA Direct + Conductor + Early Rejection）；
- **跨低速以太网/对象存储分发高复用上下文** $\to$ **CacheGen**（锚点差分 + 分层量化 + GPU 算术编码 + 自适应切块重算）；
- **榨干单机 PCIe Gen4/Gen5 与 NVMe SSD 分层 I/O 极限** $\to$ **Strata**（布局解耦 + 128B GPU-Assisted I/O + 缓存感知重叠调度）；
- **单卡入门复现分层前缀缓存生命周期** $\to$ **MiniEngine HiCache**（`HiRadixTree` + `pin_memory=True` + 独立 CUDA Stream + 锁引用计数）。
</div>

---

## <span class="step-badge">Step 6</span> 深度定量推演与自测思考题

{% details 思考题 1：定量核算 Llama-3-70B 的“重算 vs 拉取”交叉边界及 CacheGen 逆转效应 %}

**题目**：考虑 **Llama-3-70B**（$N_{\text{params}} = 70\times 10^9$，$n_{\text{layers}}=80$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，$d_{\text{model}}=8192$，BF16）部署在 4×H100 节点（TP=4，聚合有效 Prefill 算力 $F_{\text{eff}} = 1{,}600\text{ TFLOP/s}$）上。
1. 计算单 token KV 缓存体积 $m_{\text{KV}}$ 及无压缩（$r_{\text{comp}}=1$）下的无条件胜出临界带宽 $B_{\text{crit}}^{(0)}$；
2. 若跨节点通用网络仅能提供 $B_{\text{link}} = 2.5\text{ GB/s}$ 有效带宽，在原生 BF16 传输下，前缀长度 $L$ 必须大于多少（$L^*$）时拉取 KV 才比本地重算快？
3. 若启用 CacheGen 实现 $r_{\text{comp}} = 4\times$ 压缩，且 GPU 端并行算术解码 + 反量化耗时为 $\tau_{\text{dec}} = 8\ \mu\text{s/token}$，判断此时在 $2.5\text{ GB/s}$ 链路上拉取能否全长度胜出？相比从头重算一个 $32\text{K}$ 上下文，端到端节省了多少延迟？

**完整解析**：

1. **单 token KV 体积与临界带宽**：
   $$m_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/token}$$
   线性计算斜率与二次注意力斜率分别为：
   $$c_{\text{lin}} = \frac{2 \times 70\times 10^9}{1{,}600\times 10^{12}} = 87.50\ \mu\text{s/token}, \qquad c_{\text{quad}} = \frac{2 \times 80 \times 8192}{1{,}600\times 10^{12}} = 8.192 \times 10^{-4}\ \mu\text{s/token}^2$$
   从而原生 BF16 无条件胜出的临界带宽为：
   $$B_{\text{crit}}^{(0)} = \frac{m_{\text{KV}}}{c_{\text{lin}}} = \frac{327{,}680\text{ B}}{87.50 \times 10^{-6}\text{ s}} \approx 3.745\text{ GB/s}$$
   （可见 70B 模型因 GQA 分组压缩了 KV 头数，尽管参数计算量相比 8B 暴增 $8.75\times$，其无压缩临界带宽仍仅为 $\sim 3.75\text{ GB/s}$。）

2. **$B_{\text{link}} = 2.5\text{ GB/s}$ 无压缩时的交叉长度 $L^*$**：
   原生传输单 token 耗时为 $\frac{327{,}680}{2.5 \times 10^9} = 131.07\ \mu\text{s/token} > 87.50\ \mu\text{s/token}$。代入交叉长度公式：
   $$L^* = \frac{131.07 - 87.50}{8.192 \times 10^{-4}} \approx 53{,}186\text{ tokens}$$
   即对于短于 $\sim 53.2\text{K}$ 的提示词，在 $2.5\text{ GB/s}$ 网络上直接拉取未压缩 KV 反而慢于 4×H100 现场重算！

3. **启用 CacheGen（$r_{\text{comp}} = 4\times, \tau_{\text{dec}} = 8\ \mu\text{s/token}$）**：
   压缩后单 token 传输 + 解压总耗时为：
   $$\frac{131.07}{4} + 8 = 32.77 + 8 = 40.77\ \mu\text{s/token} \;\ll\; c_{\text{lin}} = 87.50\ \mu\text{s/token}$$
   因此交叉长度 $L^* = 0$，**全长度胜出**！对于 $L = 32{,}768$ tokens 的上下文：
   - 重算延迟：$T_{\text{recompute}} = 32768 \times 87.50\ \mu\text{s} + 32768^2 \times 8.192\times 10^{-4}\ \mu\text{s} \approx 2.867\text{ s} + 0.880\text{ s} = 3.747\text{ s}$；
   - CacheGen 拉取 + 解压延迟：$T_{\text{fetch}} = 32768 \times 40.77\ \mu\text{s} \approx 1.336\text{ s}$（若不做压缩直接拉取则需 $4.295\text{ s}$，比重算还慢 $0.55\text{ s}$！）。端到端直接节省 **$2.41\text{ s}$（提速 $2.8\times$）**。

{% enddetails %}

{% details 思考题 2：Mooncake Conductor 热点分流、逐层传输重叠与 Early Rejection 排队稳定性 %}

**题目**：在 Mooncake 集群中，设某 $64\text{K}$-token 热门文档的 KV Cache（8B GQA, $128\text{ KiB/token}$）当前仅驻留在 Prefill 节点 $P_1$ 的本机 DRAM 中。此时突发 $12$ 个引用该文档并各附带 $1\text{K}$ 新问题的请求同时到达，且另一 Prefill 节点 $P_2$ 完全空闲。已知 $P_1$ / $P_2$ 执行 $1\text{K}$ 增量 Prefill 均耗时 $40\text{ ms}$，跨机 200Gb RDMA 有效带宽为 $25\text{ GB/s}$。
1. 计算 $P_2$ 从 $P_1$ DRAM 一次性拉取该 $64\text{K}$ KV 所需的传输时间 $T_{\text{RDMA}}$；并分析若不复制热点，第 $k$ 个请求何时应该分流去 $P_2$？若触发 Mooncake 的后台异步热点复制，总体完成 12 个请求的最短时间相比全留在 $P_1$ 缩短了多少？
2. 若集群此时遇到流量洪峰（到达率 $\lambda = 30\text{ req/s}$，满足 TTFT SLO 的服务极限为 $\mu_{\text{SLO}} = 20\text{ req/s}$），解释为何“不启用 Early Rejection”会导致 Goodput 坍塌，以及在真实生产中如何防止客户端对被拒请求的“重试风暴（Retry Storm）”。

**完整解析**：

1. **热点拉取与异步复制的调度计算**：
   - $64\text{K}$ tokens 的 KV 体积为 $65{,}536 \times 131{,}072\text{ B} = 8\text{ GiB} \approx 8.590\text{ GB}$。
   - 经 $25\text{ GB/s}$ RDMA 传输耗时：$T_{\text{RDMA}} = \frac{8.590\text{ GB}}{25\text{ GB/s}} \approx 343.6\text{ ms}$。
   - **静态对比（无副本扩散）**：若第 $k$ 个请求留在 $P_1$ 排队，其 TTFT 为 $40k\text{ ms}$；若单独让 $P_2$ 拉取且不缓存，单次 TTFT 为 $343.6 + 40 = 383.6\text{ ms}$，看似 $k \ge 10$ 才合算。
   - **动态复制收益（Mooncake 真实机制）**：$P_2$ 在第 1 次拉取完成后即把该 $64\text{K}$ 副本驻留于自身 DRAM！在最初的 $343.6\text{ ms}$ 传输窗口内，$P_1$ 可串行消化掉 $\lfloor 343.6 / 40 \rfloor = 8$ 个请求（$320\text{ ms}$ 完成 8 个，第 9 个于 $360\text{ ms}$ 完成）；此时 $P_2$ 恰好在 $343.6\text{ ms}$ 拉取就绪，紧接着并行处理剩余 3 个请求（只需 $3 \times 40 = 120\text{ ms}$，至 $463.6\text{ ms}$ 全部结束）——总批次完成时间从全挤在 $P_1$ 的 $12 \times 40 = 480\text{ ms}$ 压缩（在更长队列如 30 个请求时，从 $1{,}200\text{ ms}$ 直接腰斩至约 $770\text{ ms}$），且随后到达的新一轮突发流量可直接在 $P_1/P_2$ 间零延迟双倍负载均衡。
2. **过载 Goodput 坍塌与重试风暴防护**：
   - 当 $\lambda = 30 > \mu_{\text{SLO}} = 20$ 时，未完成队列以每秒 $+10$ 个请求的速度线性增长。不久后，排在队尾的每一个请求其排队等待时间 $W_q$ 都将远超 $\text{SLO}_{\text{TTFT}}$；GPU 依然满负荷执行 Prefill，但交付给用户的每个结果都已超时违约，从而 **$\text{Goodput} \to 0$**。
   - 启用 Early Rejection 后，Conductor 在准入端主动拒绝每秒约 $10$ 个超出 SLO 预测的请求，将进入系统的负载压回 $\le 20\text{ req/s}$，稳稳保住全部 $20\text{ req/s}$ 的有效 Goodput。
   - **防重试风暴三道防线**：(i) 服务端返回带随机抖动建议的 `Retry-After` 头，客户端实施带 Jitter 的指数退避；(ii) API 网关层按租户配额（Token Bucket）和业务优先级（交互式对话优先于离线批处理）分级限流；(iii) Conductor 内部在预测阈值上引入滞回区间（Hysteresis）与滑动平均窗口，避免吞吐在临界点剧烈震荡。

{% enddetails %}

{% details 思考题 3：精确测算 MiniEngine M4 在 L4 GPU 上的悬崖轮次、异步重叠率与 Strata I/O 对比 %}

**题目**：在 CS349D-MiniEngine Milestone 4 Track 1 中，使用单卡 NVIDIA L4（$24\text{ GiB}$ 显存，有效 Prefill 算力 $F_{\text{eff}} = 60\text{ TFLOP/s}$，PCIe Gen4 x16 理想锁页带宽 $B_{\text{H2D}} = 20\text{ GB/s}$）运行 `Qwen/Qwen3-8B`（$N_{\text{params}} \approx 8.19\times 10^9$，$n_{\text{layers}}=36$，$n_{\text{kv\_heads}}=8$，$d_{\text{head}}=128$，BF16，`--page-size 32`）。假设 `KVMemoryPool` 分得 $3.6\text{ GiB}$。
1. 在 `bench_cache.py --workload multiturn` 中，设并发会话数 $N_{\text{sessions}} = 20$，每个会话初始 prompt 长度 $512$ tokens，每轮新增（用户提问 + 模型生成）共 $\Delta L = 512$ tokens，共测试 $T = 6$ 轮。请精确指出纯 GPU 基线从**第几轮**开始跌入命中率悬崖？
2. 启用 `--cpu-cache-size-gb 32` 后，CPU 池至多可同时完整容纳多少个走完 6 轮的会话？
3. 在开启 `--hicache-overlap` 时，若当前 GPU 正在执行一个长度为 $512$ tokens 的 Chunked Prefill，计算其理想计算耗时是否能完全覆盖下一个请求 $2{,}048$ tokens 前缀的 H2D 晋升传输时间？同时解释为什么实际使用 `torch.Tensor.copy_` 逐页逐层发射可能依然变慢，而 Strata 如何化解该问题？

**完整解析**：

1. **纯 GPU 悬崖轮次精确核算**：
   - `Qwen3-8B` 单 token KV 为 $144\text{ KiB}$，单页（32 tokens）占 $4.5\text{ MiB}$。
   - $M_{\text{HBM}} = 3.6\text{ GiB} = 3{,}686.4\text{ MiB}$，总页数 $\lfloor 3686.4 / 4.5 \rfloor = 819$ 页，扣除 `SCRATCH_PAGE=0` 后可用容量为 $818$ 页 $= 26{,}176\text{ tokens}$。
   - 第 $t$ 轮结束时单会话累积 $L(t) = 512 \cdot t$ tokens，$20$ 个会话总工作集为 $W_{\text{tok}}(t) = 20 \times 512 \cdot t = 10{,}240 \cdot t$ tokens：
     - $t=1$ 结束：$W_{\text{tok}}(1) = 10{,}240 \le 26{,}176$ $\implies$ 第 2 轮**全部命中**；
     - $t=2$ 结束：$W_{\text{tok}}(2) = 20{,}480 \le 26{,}176$ $\implies$ 第 3 轮初始全部命中，但在第 3 轮推进期间工作集爬升至 $30{,}720 > 26{,}176$，LRU 开始驱逐最早会话的页；
     - $t=3$ 结束：单会话复用距离 $D_{\text{tok}} = 19 \times 1{,}536 = 29{,}184 > 26{,}176$ $\implies$ **自第 4 轮起全面跌入循环抖动悬崖**，逐轮命中率骤降至接近 $0\%$！
2. **CPU HiCache 容量上限**：
   - 6 轮结束时单会话占 $3{,}072$ tokens $= 96$ 页 $= 432\text{ MiB}$。
   - $32\text{ GiB} = 32{,}768\text{ MiB}$ 的 CPU 池即可单独容纳 $\lfloor 32{,}768 / 432 \rfloor = 75$ 个完整 6 轮会话（叠加 GPU 池总共可容纳约 $83$ 个会话），轻松覆盖 $20$ 个会话并彻底消除悬崖。
3. **异步重叠比与碎片发射瓶颈**：
   - **理论重叠比**：$2{,}048$ tokens 晋升体积为 $2{,}048 \times 144\text{ KiB} = 288\text{ MiB} \approx 0.302\text{ GB}$。在 $20\text{ GB/s}$ 连续 PCIe 带宽下，理论耗时 $T_{\text{H2D}} = 0.302 / 20 \approx 15.1\text{ ms}$。另一方面，512 tokens 在 L4（$60\text{ TFLOP/s}$）上的线性计算耗时约为 $T_{\text{comp}} \approx \frac{2 \times 8.19\times 10^9 \times 512}{60\times 10^{12}} \approx 139.8\text{ ms}$。可见 $T_{\text{H2D}} \ll T_{\text{comp}}$，**理论上**单次 Chunked Prefill 足以将 H2D 延迟 $100\%$ 隐藏！
   - **工程现实与 Strata 方案**：$2{,}048$ tokens 对应 $64$ 个离散分页；若用 Python 循环逐页逐层调用 `.copy_()`，共需发射 $64 \times 36 \times 2 = 4{,}608$ 次独立 CUDA memcpy！按每次驱动提交 $4\text{–}8\ \mu\text{s}$ 估算，CPU 主线程仅在循环发射 API 上就会卡死 $18\text{–}37\text{ ms}$，既阻塞调度器又打不满 PCIe。**Strata** 则将主机侧存为连续块并仅用 **1 次 CUDA Kernel Launch** 驱动上千个线程以 128B 粒度并行完成跨 PCIe Gather 写入，把控制开销压至数微秒并彻底释放 PCIe 理论带宽。

{% enddetails %}

<div class="takeaway" markdown="1">
**Lecture 9 核心工程总览（Key Takeaways）**：
1. **定量第一性原理**：分层缓存绝非“命中就一定快”，必须用 $c_{\text{lin}} + c_{\text{quad}} L > \frac{t_0}{L} + \frac{m_{\text{KV}}}{r_{\text{comp}} B_{\text{link}}^{\text{eff}}} + \tau_{\text{dec}}$ 严格校验每层介质与互联链路的真实 Crossover 边界。
2. **三位一体的长上下文系统版图**：**Mooncake** 通过复用全集群闲置 DRAM/SSD/RDMA、Conductor 联合调度与 Early Rejection 攻克集群级容量与过载雪崩；**CacheGen** 通过锚点差分 + 分层量化 + GPU 算术编码与 ABR 控制器突破低速网络带宽墙；**Strata** 通过布局解耦 + 128B GPU-Assisted I/O 与缓存感知调度消除单机分层分页 I/O 碎片。
3. **直通课程实验**：在 CS349D-MiniEngine Milestone 4 Track 1 中实现 `HiRadixTree` 时，牢记“**锁页内存 `pin_memory=True` + 独立流 Event 同步 + 整条匹配路径 `inc_lock_ref` 持锁 + 尽量合并批量拷贝减少发射开销**”四大核心工程铁律。
</div>
